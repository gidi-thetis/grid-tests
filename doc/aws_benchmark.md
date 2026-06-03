# AWS GRIB Tile Benchmark

This Docker image downloads cached GRIB forecast-hour folders from S3, runs the
wave/wind/current tile benchmark in lossy and lossless WebP modes, writes
ultra-verbose timing JSON/CSV reports, and uploads the full run directory back
to S3.

## Image Build

```bash
docker build -f Dockerfile.aws-benchmark -t grib-tile-benchmark:latest .
```

## Push To ECR

```bash
AWS_REGION=us-east-1
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_REPO=grib-tile-benchmark

aws ecr create-repository --repository-name "$ECR_REPO" --region "$AWS_REGION" || true
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"

docker tag grib-tile-benchmark:latest "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPO:latest"
docker push "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPO:latest"
```

## Required Runtime Environment

Set these when running the container:

- `S3_INPUT_PREFIX`: S3 prefix containing `f000/`, `f001/`, ... folders with `.grib2` files.
- `S3_OUTPUT_PREFIX`: S3 prefix where benchmark artifacts should be uploaded.

Optional:

- `FORECAST_HOURS`: comma-separated hours, default `f000,f001,f002,f003,f004`.
- `BENCHMARK_PRODUCTS`: default `wave,wind,current`.
- `BENCHMARK_MODES`: default `lossy,lossless`.
- `DATA_TILE_WEBP_QUALITY`: default `70` for lossy mode.
- `DATA_TILE_WEBP_METHOD`: default `0`.
- `DATA_TILE_WORKERS`: defaults to container CPU count.
- `BENCHMARK_RUN_ID`: defaults to UTC timestamp.

## Local Smoke Run

This assumes local AWS credentials can read/write the configured buckets.

```bash
docker run --rm \
  -e AWS_REGION=us-east-1 \
  -e S3_INPUT_PREFIX=s3://your-input-bucket/path/to/2026-06-02_00_00_00 \
  -e S3_OUTPUT_PREFIX=s3://your-output-bucket/grib-benchmarks \
  -e FORECAST_HOURS=f000,f001,f002,f003,f004 \
  grib-tile-benchmark:latest
```

For a no-upload/no-download local container smoke test, mount existing files:

```bash
docker run --rm \
  -v "$PWD/s3_downloads/2026-06-02_00_00_00:/tmp/grib-benchmark/smoke/grib-cache:ro" \
  -e BENCHMARK_RUN_ID=smoke \
  grib-tile-benchmark:latest \
  --skip-download --skip-upload --hours f000
```

## Output Artifacts

The uploaded S3 layout is:

```text
<S3_OUTPUT_PREFIX>/<RUN_ID>/
  grib-cache/
  outputs/
    wave_lossy/
    wave_lossless/
    wind_lossy/
    wind_lossless/
    current_lossy/
    current_lossless/
  reports/
    benchmark_manifest.json
    stage_summary.csv
```

`benchmark_manifest.json` includes:

- host/runtime information,
- download timing and cache size,
- per product/mode elapsed time,
- per-stage timings and percentages,
- tile counts and byte sizes by zoom level,
- command elapsed time.

`stage_summary.csv` is the compact analysis table.

## Minimal IAM Policy

Attach this to the ECS task role, Batch job role, or EC2 instance role. Replace
bucket and prefix names.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ReadInputGribs",
      "Effect": "Allow",
      "Action": ["s3:ListBucket"],
      "Resource": "arn:aws:s3:::YOUR_INPUT_BUCKET",
      "Condition": {
        "StringLike": {
          "s3:prefix": ["YOUR/INPUT/PREFIX/*"]
        }
      }
    },
    {
      "Sid": "GetInputGribs",
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": "arn:aws:s3:::YOUR_INPUT_BUCKET/YOUR/INPUT/PREFIX/*"
    },
    {
      "Sid": "WriteBenchmarkOutputs",
      "Effect": "Allow",
      "Action": ["s3:PutObject", "s3:AbortMultipartUpload"],
      "Resource": "arn:aws:s3:::YOUR_OUTPUT_BUCKET/YOUR/OUTPUT/PREFIX/*"
    }
  ]
}
```

The principal that pushes the image to ECR also needs normal ECR push
permissions. The runtime role only needs ECR pull permissions if the compute
service does not provide them separately.

## On-Demand Execution Options

Good AWS targets:

- AWS Batch on EC2 or Fargate for repeatable benchmark jobs.
- ECS `run-task` for simple on-demand execution.
- EC2 direct Docker run if you want full control over instance type.

For timing benchmarks, prefer EC2-backed Batch/ECS so the CPU model and vCPU
count are explicit and repeatable.

## Configured ECS Fargate Deployment

This repo also includes AWS CLI scripts configured for the selected deployment:

- Region: `eu-central-1`
- Compute: ECS Fargate
- Task size: `8 vCPU / 32 GB`
- Input: `s3://thetis-ai-spire-weather-realtime-bucket/weather_data/2026-06-01_18_00_00/`
- Output reports: `s3://spire-weather-history-bucket/grib-benchmarks/<RUN_ID>/reports/`
- Default hours: `f000-f004`
- Products/modes: `wave,wind,current` x `lossy,lossless`
- Upload scope: reports only
- Logs: `/ecs/grib-tile-benchmark`, 7-day retention

Deploy all infrastructure and push the image:

```bash
./aws/deploy.sh
```

Run a benchmark on demand:

```bash
./aws/run-task.sh
```

Override a run without editing files:

```bash
BENCHMARK_RUN_ID=test-001 FORECAST_HOURS=f000 ./aws/run-task.sh
```

The scripts use the local default AWS CLI profile/environment.
