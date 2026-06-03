#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/benchmark.env"

AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
ECR_URI="$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY"

input_no_scheme="${S3_INPUT_PREFIX#s3://}"
INPUT_BUCKET="${input_no_scheme%%/*}"
INPUT_PREFIX="${input_no_scheme#*/}"
INPUT_PREFIX="${INPUT_PREFIX%/}"

output_no_scheme="${S3_OUTPUT_PREFIX#s3://}"
OUTPUT_BUCKET="${output_no_scheme%%/*}"
OUTPUT_PREFIX="${output_no_scheme#*/}"
OUTPUT_PREFIX="${OUTPUT_PREFIX%/}"

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

echo "Deploying grib benchmark to $AWS_REGION in account $AWS_ACCOUNT_ID"

aws ecr describe-repositories \
  --region "$AWS_REGION" \
  --repository-names "$ECR_REPOSITORY" >/dev/null 2>&1 \
  || aws ecr create-repository --region "$AWS_REGION" --repository-name "$ECR_REPOSITORY" >/dev/null

aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$ECR_URI"

docker build -f "$REPO_ROOT/Dockerfile.aws-benchmark" -t "$ECR_REPOSITORY:latest" "$REPO_ROOT"
docker tag "$ECR_REPOSITORY:latest" "$ECR_URI:latest"
docker push "$ECR_URI:latest"

cat > "$tmp_dir/task-trust.json" <<'JSON'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": {"Service": "ecs-tasks.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }
  ]
}
JSON

ensure_role() {
  local role_name="$1"
  if ! aws iam get-role --role-name "$role_name" >/dev/null 2>&1; then
    aws iam create-role \
      --role-name "$role_name" \
      --assume-role-policy-document "file://$tmp_dir/task-trust.json" >/dev/null
  fi
}

ensure_role "$TASK_EXECUTION_ROLE_NAME"
ensure_role "$TASK_ROLE_NAME"

aws iam attach-role-policy \
  --role-name "$TASK_EXECUTION_ROLE_NAME" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy >/dev/null

cat > "$tmp_dir/task-policy.json" <<JSON
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListInputPrefix",
      "Effect": "Allow",
      "Action": ["s3:ListBucket"],
      "Resource": "arn:aws:s3:::$INPUT_BUCKET",
      "Condition": {
        "StringLike": {
          "s3:prefix": ["$INPUT_PREFIX/*"]
        }
      }
    },
    {
      "Sid": "ReadInputPrefix",
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": "arn:aws:s3:::$INPUT_BUCKET/$INPUT_PREFIX/*"
    },
    {
      "Sid": "WriteBenchmarkReports",
      "Effect": "Allow",
      "Action": ["s3:PutObject", "s3:AbortMultipartUpload"],
      "Resource": "arn:aws:s3:::$OUTPUT_BUCKET/$OUTPUT_PREFIX/*"
    }
  ]
}
JSON

aws iam put-role-policy \
  --role-name "$TASK_ROLE_NAME" \
  --policy-name grib-tile-benchmark-s3 \
  --policy-document "file://$tmp_dir/task-policy.json" >/dev/null

aws logs create-log-group --region "$AWS_REGION" --log-group-name "$LOG_GROUP" >/dev/null 2>&1 || true
aws logs put-retention-policy \
  --region "$AWS_REGION" \
  --log-group-name "$LOG_GROUP" \
  --retention-in-days "$LOG_RETENTION_DAYS" >/dev/null

aws ecs describe-clusters \
  --region "$AWS_REGION" \
  --clusters "$ECS_CLUSTER" \
  --query 'clusters[0].status' \
  --output text >/dev/null 2>&1 \
  || aws ecs create-cluster --region "$AWS_REGION" --cluster-name "$ECS_CLUSTER" >/dev/null

DEFAULT_VPC_ID="$(aws ec2 describe-vpcs \
  --region "$AWS_REGION" \
  --filters Name=isDefault,Values=true \
  --query 'Vpcs[0].VpcId' \
  --output text)"

if [[ "$DEFAULT_VPC_ID" == "None" || -z "$DEFAULT_VPC_ID" ]]; then
  echo "No default VPC found in $AWS_REGION. Create one or edit aws/benchmark.env and scripts for custom networking." >&2
  exit 1
fi

SECURITY_GROUP_ID="$(aws ec2 describe-security-groups \
  --region "$AWS_REGION" \
  --filters "Name=vpc-id,Values=$DEFAULT_VPC_ID" "Name=group-name,Values=$SECURITY_GROUP_NAME" \
  --query 'SecurityGroups[0].GroupId' \
  --output text)"

if [[ "$SECURITY_GROUP_ID" == "None" || -z "$SECURITY_GROUP_ID" ]]; then
  SECURITY_GROUP_ID="$(aws ec2 create-security-group \
    --region "$AWS_REGION" \
    --vpc-id "$DEFAULT_VPC_ID" \
    --group-name "$SECURITY_GROUP_NAME" \
    --description "Outbound-only security group for GRIB tile benchmark" \
    --query GroupId \
    --output text)"
fi

TASK_EXECUTION_ROLE_ARN="$(aws iam get-role --role-name "$TASK_EXECUTION_ROLE_NAME" --query 'Role.Arn' --output text)"
TASK_ROLE_ARN="$(aws iam get-role --role-name "$TASK_ROLE_NAME" --query 'Role.Arn' --output text)"

cat > "$tmp_dir/task-definition.json" <<JSON
{
  "family": "$ECS_TASK_FAMILY",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "$FARGATE_CPU",
  "memory": "$FARGATE_MEMORY",
  "executionRoleArn": "$TASK_EXECUTION_ROLE_ARN",
  "taskRoleArn": "$TASK_ROLE_ARN",
  "ephemeralStorage": {"sizeInGiB": 100},
  "runtimePlatform": {
    "cpuArchitecture": "X86_64",
    "operatingSystemFamily": "LINUX"
  },
  "containerDefinitions": [
    {
      "name": "benchmark",
      "image": "$ECR_URI:latest",
      "essential": true,
      "environment": [
        {"name": "AWS_REGION", "value": "$AWS_REGION"},
        {"name": "S3_INPUT_PREFIX", "value": "$S3_INPUT_PREFIX"},
        {"name": "S3_OUTPUT_PREFIX", "value": "$S3_OUTPUT_PREFIX"},
        {"name": "FORECAST_HOURS", "value": "$FORECAST_HOURS"},
        {"name": "BENCHMARK_PRODUCTS", "value": "$BENCHMARK_PRODUCTS"},
        {"name": "BENCHMARK_MODES", "value": "$BENCHMARK_MODES"},
        {"name": "DATA_TILE_WEBP_QUALITY", "value": "$DATA_TILE_WEBP_QUALITY"},
        {"name": "DATA_TILE_WEBP_METHOD", "value": "$DATA_TILE_WEBP_METHOD"},
        {"name": "DATA_TILE_WORKERS", "value": "$DATA_TILE_WORKERS"},
        {"name": "UPLOAD_SCOPE", "value": "$UPLOAD_SCOPE"}
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "$LOG_GROUP",
          "awslogs-region": "$AWS_REGION",
          "awslogs-stream-prefix": "benchmark"
        }
      }
    }
  ]
}
JSON

aws ecs register-task-definition \
  --region "$AWS_REGION" \
  --cli-input-json "file://$tmp_dir/task-definition.json" >/dev/null

cat > "$SCRIPT_DIR/deployment.json" <<JSON
{
  "awsRegion": "$AWS_REGION",
  "accountId": "$AWS_ACCOUNT_ID",
  "ecrUri": "$ECR_URI:latest",
  "ecsCluster": "$ECS_CLUSTER",
  "taskFamily": "$ECS_TASK_FAMILY",
  "defaultVpcId": "$DEFAULT_VPC_ID",
  "securityGroupId": "$SECURITY_GROUP_ID",
  "logGroup": "$LOG_GROUP"
}
JSON

echo "Deployment complete."
echo "Wrote $SCRIPT_DIR/deployment.json"
echo "Run: $SCRIPT_DIR/run-task.sh"
