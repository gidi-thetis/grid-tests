#!/usr/bin/env bash
# ECS entrypoint: fetch GRIBs from S3 (flat layout), reshape into f<NNN>/
# subdirectories the pipeline expects, run fastgrib-tiles, upload outputs.
set -euo pipefail

: "${INPUT_S3_URI:?required, e.g. s3://bucket/weather_data/2026-06-01_12_00_00/}"
: "${OUTPUT_S3_URI:?required, e.g. s3://bucket/prefix/run-id/}"
MAX_HOURS="${MAX_HOURS:-5}"
ZOOM_LEVELS="${ZOOM_LEVELS:-2,3,4}"
DEVICE="${DEVICE:-cpu}"

SCRATCH=/scratch
CACHE_DIR="$SCRATCH/cache"
OUTPUT_DIR="$SCRATCH/tiles"
mkdir -p "$CACHE_DIR" "$OUTPUT_DIR"

printf -v hour_pattern 'f%03d' 0
include_args=()
for h in $(seq 0 $((MAX_HOURS - 1))); do
  printf -v tag 'f%03d' "$h"
  include_args+=(--include "*${tag}.grib2")
done
echo "fetching ${MAX_HOURS} forecast hours from $INPUT_S3_URI"
aws s3 cp --quiet --recursive --exclude "*" "${include_args[@]}" "$INPUT_S3_URI" "$CACHE_DIR/flat/"

shopt -s nullglob
files=("$CACHE_DIR"/flat/*.grib2)
if [ ${#files[@]} -eq 0 ]; then
  echo "no .grib2 files fetched from $INPUT_S3_URI" >&2
  exit 1
fi
echo "fetched ${#files[@]} GRIB files; reshaping into f<NNN>/ layout"

for src in "${files[@]}"; do
  name="$(basename "$src")"
  hour="$(echo "$name" | grep -oE 'f[0-9]{3}' | head -1)"
  if [ -z "$hour" ]; then
    echo "skip (no fNNN tag): $name" >&2
    continue
  fi
  mkdir -p "$CACHE_DIR/$hour"
  mv "$src" "$CACHE_DIR/$hour/$name"
done
rmdir "$CACHE_DIR/flat" 2>/dev/null || true

echo "running fastgrib-tiles --max-hours $MAX_HOURS --device $DEVICE --zoom-levels $ZOOM_LEVELS"
fastgrib-tiles \
  --base-cache-dir "$CACHE_DIR" \
  --max-hours "$MAX_HOURS" \
  --device "$DEVICE" \
  --zoom-levels "$ZOOM_LEVELS" \
  -o "$OUTPUT_DIR" \
  --summary "$OUTPUT_DIR/summary.json"

tile_count=$(find "$OUTPUT_DIR" -name '*.webp' | wc -l | tr -d ' ')
echo "produced $tile_count tiles; uploading to $OUTPUT_S3_URI"
aws s3 cp --quiet --recursive "$OUTPUT_DIR" "$OUTPUT_S3_URI"

echo "summary:"
cat "$OUTPUT_DIR/summary.json" | python -c "
import json, sys
s = json.load(sys.stdin)
print(f'  elapsed: {s[\"elapsedSeconds\"]:.3f}s (drain {s[\"drainSeconds\"]:.3f}s)')
print(f'  device:  {s[\"device\"]}')
print(f'  hours:   {len(s[\"hours\"])}')
for h in s['hourResults']:
    print(f'    {h[\"hour\"]}: decode={h[\"decode\"][\"elapsedSeconds\"]:.3f}s pack={sum(p[\"packSeconds\"] for p in h[\"products\"].values()):.3f}s')
"
echo "done"
