#!/usr/bin/env bash
# Tear down the CloudFront + OAC + bucket-policy setup created to serve
# fastgrib tiles from s3://temp-weather-render-bucket/fastgrib-tiles/.
#
# Run when you're done with the viewer. Idempotent-ish: safe to re-run.

set -euo pipefail

DISTRIBUTION_ID="${DISTRIBUTION_ID:-E2MGETVZGMIN9J}"
OAC_ID="${OAC_ID:-E16FECEJLRZ6E3}"
BUCKET="${BUCKET:-temp-weather-render-bucket}"
SID_TO_REMOVE="${SID_TO_REMOVE:-AllowFastgribCloudFrontOAC}"

echo "step 1: disable distribution $DISTRIBUTION_ID"
aws cloudfront get-distribution-config --id "$DISTRIBUTION_ID" \
  > /tmp/cf-current.json
ETAG=$(python3 -c "import json; print(json.load(open('/tmp/cf-current.json'))['ETag'])")
python3 - <<PY
import json
with open("/tmp/cf-current.json") as f:
    body = json.load(f)
config = body["DistributionConfig"]
config["Enabled"] = False
with open("/tmp/cf-disabled.json", "w") as f:
    json.dump(config, f)
PY
aws cloudfront update-distribution \
  --id "$DISTRIBUTION_ID" \
  --distribution-config file:///tmp/cf-disabled.json \
  --if-match "$ETAG" > /dev/null
echo "  distribution disabled. Waiting for Deployed status..."
for i in $(seq 1 30); do
  st=$(aws cloudfront get-distribution --id "$DISTRIBUTION_ID" --query 'Distribution.Status' --output text)
  echo "    $i: $st"
  if [ "$st" = "Deployed" ]; then break; fi
  sleep 30
done

echo "step 2: delete distribution"
NEW_ETAG=$(aws cloudfront get-distribution --id "$DISTRIBUTION_ID" --query 'ETag' --output text)
aws cloudfront delete-distribution --id "$DISTRIBUTION_ID" --if-match "$NEW_ETAG"
echo "  deleted"

echo "step 3: delete OAC $OAC_ID"
OAC_ETAG=$(aws cloudfront get-origin-access-control --id "$OAC_ID" --query 'ETag' --output text 2>/dev/null || echo "")
if [ -n "$OAC_ETAG" ]; then
  aws cloudfront delete-origin-access-control --id "$OAC_ID" --if-match "$OAC_ETAG"
  echo "  deleted"
else
  echo "  OAC already gone, skipping"
fi

echo "step 4: remove CloudFront statement from bucket policy"
aws s3api get-bucket-policy --bucket "$BUCKET" --query 'Policy' --output text > /tmp/bucket-policy-current.json
python3 - <<PY
import json
with open("/tmp/bucket-policy-current.json") as f:
    policy = json.load(f)
before = len(policy["Statement"])
policy["Statement"] = [s for s in policy["Statement"] if s.get("Sid") != "$SID_TO_REMOVE"]
print(f"  statements: {before} -> {len(policy['Statement'])}")
with open("/tmp/bucket-policy-new.json", "w") as f:
    json.dump(policy, f)
PY
aws s3api put-bucket-policy --bucket "$BUCKET" --policy file:///tmp/bucket-policy-new.json
echo "  updated"

echo
echo "teardown complete."
echo
echo "NOT touched (do it manually if you want):"
echo "  - S3 objects under fastgrib-tiles/ (5040 tile files, ~6.5 MB)"
echo "  - Bucket CORS '*' entry we added"
echo "  - ECS task definitions / IAM roles / log group / ECR image"
