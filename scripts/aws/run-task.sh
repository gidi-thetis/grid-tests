#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/benchmark.env"

DEPLOYMENT_FILE="$SCRIPT_DIR/deployment.json"
if [[ ! -f "$DEPLOYMENT_FILE" ]]; then
  echo "Missing $DEPLOYMENT_FILE. Run aws/deploy.sh first." >&2
  exit 1
fi

DEFAULT_VPC_ID="$(python3 - <<'PY' "$DEPLOYMENT_FILE"
import json, sys
print(json.load(open(sys.argv[1]))["defaultVpcId"])
PY
)"
SECURITY_GROUP_ID="$(python3 - <<'PY' "$DEPLOYMENT_FILE"
import json, sys
print(json.load(open(sys.argv[1]))["securityGroupId"])
PY
)"

SUBNET_IDS="$(aws ec2 describe-subnets \
  --region "$AWS_REGION" \
  --filters "Name=vpc-id,Values=$DEFAULT_VPC_ID" "Name=map-public-ip-on-launch,Values=true" \
  --query 'Subnets[].SubnetId' \
  --output text | tr '\t' ',')"

if [[ -z "$SUBNET_IDS" ]]; then
  echo "No public subnets found in default VPC $DEFAULT_VPC_ID." >&2
  exit 1
fi

RUN_ID="${BENCHMARK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"

overrides="$(python3 - <<'PY' "$RUN_ID" "$S3_INPUT_PREFIX" "$S3_OUTPUT_PREFIX" "$FORECAST_HOURS" "$BENCHMARK_PRODUCTS" "$BENCHMARK_MODES" "$DATA_TILE_WEBP_QUALITY" "$DATA_TILE_WEBP_METHOD" "$DATA_TILE_WORKERS" "$UPLOAD_SCOPE"
import json, sys
names = [
    "BENCHMARK_RUN_ID",
    "S3_INPUT_PREFIX",
    "S3_OUTPUT_PREFIX",
    "FORECAST_HOURS",
    "BENCHMARK_PRODUCTS",
    "BENCHMARK_MODES",
    "DATA_TILE_WEBP_QUALITY",
    "DATA_TILE_WEBP_METHOD",
    "DATA_TILE_WORKERS",
    "UPLOAD_SCOPE",
]
print(json.dumps({
    "containerOverrides": [{
        "name": "benchmark",
        "environment": [
            {"name": name, "value": value}
            for name, value in zip(names, sys.argv[1:])
        ],
    }]
}))
PY
)"

task_arn="$(aws ecs run-task \
  --region "$AWS_REGION" \
  --cluster "$ECS_CLUSTER" \
  --task-definition "$ECS_TASK_FAMILY" \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[$SUBNET_IDS],securityGroups=[$SECURITY_GROUP_ID],assignPublicIp=ENABLED}" \
  --overrides "$overrides" \
  --query 'tasks[0].taskArn' \
  --output text)"

echo "Started task: $task_arn"
echo "Run ID: $RUN_ID"
echo "Reports will upload to: ${S3_OUTPUT_PREFIX%/}/$RUN_ID/reports/"
echo
echo "Watch logs:"
echo "aws logs tail '$LOG_GROUP' --region '$AWS_REGION' --follow"
echo
echo "Wait for completion:"
echo "aws ecs wait tasks-stopped --region '$AWS_REGION' --cluster '$ECS_CLUSTER' --tasks '$task_arn'"
