#!/bin/sh
# PROTOTYPE (weights licence under review: never commit or ship them). Download MediaPipe's face_landmarker.task (cached),
# export the face landmark net's spec + f32 weights + TFLite parity refs to ../out/face. Hard cap 10 min; '==' progress.
set -eu
T=$(cd "$(dirname "$0")" && pwd); test -f "$T/face_export.py" || exit 9
D=$(cd "$T/.." && pwd); mkdir -p "$D/out/face"
CACHE=${JOB_CACHE:-$T/.cache}/models; mkdir -p "$CACHE"
URL=https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
TASK=${FACE_TASK:-$CACHE/face_landmarker.task}
if [ ! -f "$TASK" ]; then echo "== $(date -u +%H:%M:%S) download"; timeout 120 curl -sSfL -o "$TASK.part" "$URL"; mv "$TASK.part" "$TASK"; fi
echo "== $(date -u +%H:%M:%S) face export ($(wc -c < "$TASK") bytes)"
rc=0; timeout -k 20 600 uv run -q --python 3.11 --with ai-edge-litert==1.2.0 --with tflite==2.18.0 --with "numpy<2" \
  python -I "$T/face_export.py" "$TASK" "$D/out/face" > "$D/out/face_export.log" 2>&1 || rc=$?
cat "$D/out/face_export.log"; exit $rc
