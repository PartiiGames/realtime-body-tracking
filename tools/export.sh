#!/bin/sh
# Farm: convert MoveNet MultiPose (Apache-2.0) to ONNX (cached), then export the addon's spec, weights and references.
# Writes ../out/mp (beside the crate's farm_test.sh, so mono-run copies it). Hard caps 25 + 10 min.
set -eu
T=$(cd "$(dirname "$0")" && pwd); test -f "$T/export.py" || exit 9
D=$(cd "$T/.." && pwd); mkdir -p "$D/out/mp"
sh "$T/convert.sh"
echo "== $(date -u +%H:%M:%S) export"
rc=0; timeout -k 20 600 uv run -q --python 3.11 --with onnx==1.16.2 --with onnxruntime==1.19.2 --with "numpy<2" \
  python -I "$T/export.py" "$T/out/movenet-multipose.onnx" "$D/out/mp" > "$D/out/export.log" 2>&1 || rc=$?
cat "$D/out/export.log"; exit $rc
