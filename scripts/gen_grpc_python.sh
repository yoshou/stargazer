#!/usr/bin/env bash
# gen_grpc_python.sh
# Generate Python gRPC stubs from pipeline_control.proto and sensor.proto.
# Usage: bash scripts/gen_grpc_python.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROTO_DIR="$SCRIPT_DIR/../protos"
OUT_DIR="$SCRIPT_DIR/_grpc_stubs"

mkdir -p "$OUT_DIR"
touch "$OUT_DIR/__init__.py"

python3 -m grpc_tools.protoc \
  -I"$PROTO_DIR" \
  --python_out="$OUT_DIR" \
  --grpc_python_out="$OUT_DIR" \
  "$PROTO_DIR/pipeline_control.proto" \
  "$PROTO_DIR/sensor.proto"

echo "Generated stubs in $OUT_DIR"
