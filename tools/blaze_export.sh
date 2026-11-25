#!/bin/sh
# Download MediaPipe's pose_landmarker_<v>.task (cached; Apache-2.0 per the BlazePose GHUM 3D model card) and export the
# landmark net's spec + f32 weights + TFLite parity refs to <outdir> (default ../out/blaze). Weights never go in git.
#   blaze_export.sh [variants, default "lite full heavy"] [outdir]. Hard cap 10 min per variant; '==' progress.
set -eu
T=$(cd "$(dirname "$0")" && pwd); test -f "$T/blaze_export.py" || exit 9
OUT=${2:-$(cd "$T/.." && pwd)/out/blaze}; mkdir -p "$OUT"
CACHE=${JOB_CACHE:-$T/.cache}/models; mkdir -p "$CACHE"
for v in ${1:-lite full heavy}; do
  URL=https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_$v/float16/latest/pose_landmarker_$v.task
  TASK=$CACHE/pose_landmarker_$v.task
  if [ ! -f "$TASK" ]; then echo "== $(date -u +%H:%M:%S) download $v"; timeout 180 curl -sSfL -o "$TASK.part" "$URL"; mv "$TASK.part" "$TASK"; fi
  echo "== $(date -u +%H:%M:%S) blaze export $v ($(wc -c < "$TASK") bytes, sha256 $(sha256sum "$TASK" 2>/dev/null | cut -c1-64 || shasum -a 256 "$TASK" | cut -c1-64))"
  rc=0; timeout -k 20 600 uv run -q --python 3.11 --with ai-edge-litert==1.2.0 --with tflite==2.18.0 --with "numpy<2" \
    python -I "$T/blaze_export.py" "$TASK" "$OUT" "$v" > "$OUT/export_$v.log" 2>&1 || rc=$?
  grep -v Warning "$OUT/export_$v.log" | grep -v warnings.warn; [ $rc = 0 ] || exit $rc
done
