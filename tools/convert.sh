#!/bin/sh
# MoveNet MultiPose (Apache-2.0) TFLite -> ONNX (dev tool, Linux or macOS), then list its ops and IO, for the burn port.
#   (called by tools/export.sh)
# Hard cap 25 min; progress '==' lines.
set -eu
main() {
  B=$(cd "$(dirname "$0")" && pwd); test -f "$B/convert.py" || exit 9
  CACHE=${JOB_CACHE:-$B/.cache}; OUT=$B/out; mkdir -p "$CACHE/models" "$OUT"
  echo "== $(date -u +%H:%M:%S) convert"
  TF=tensorflow-cpu; [ "$(uname -s)" = Darwin ] && TF=tensorflow  # no tensorflow-cpu wheel for macOS
  timeout -k 20 1500 uv run -q --python 3.11 --with "$TF==2.15.1" --with tf2onnx==1.16.1 --with onnx==1.16.2 \
    --with onnxruntime==1.19.2 --with "numpy<2" python -I "$B/convert.py" "$CACHE/models" "$OUT" > "$OUT/convert.log" 2>&1 || rc=$?; cat "$OUT/convert.log"; [ "${rc:-0}" = 0 ] || exit "$rc"
  echo "== $(date -u +%H:%M:%S) done"
}
main "$@"
