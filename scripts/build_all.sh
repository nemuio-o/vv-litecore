#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${NATIVE_CPU:-0}" == "1" ]]; then
  export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
  echo "[build_all] Enabling -C target-cpu=native"
fi

echo "[build_all] Building bot_stream and dic_v2_tool..."
(
  cd "$ROOT/voicevox_core"
  cargo build -p voicevox_core --features load-onnxruntime --release --example bot_stream --example dic_v2_tool
)

echo "[build_all] Staging Open JTalk dictionary v3..."
"$PYTHON_BIN" "$ROOT/tools/build_openjtalk_dic_v2.py"

echo "[build_all] Compiling Open JTalk dictionary v3 -> $ROOT/dl/open_jtalk_dic_v3..."
mkdir -p "$ROOT/dl"
"$ROOT/voicevox_core/target/release/examples/dic_v2_tool" build \
  "$ROOT/tools/_dic_v2_stage" \
  "$ROOT/dl/open_jtalk_dic_v3"

echo "[build_all] Done!"
echo "  Binary: $ROOT/voicevox_core/target/release/examples/bot_stream"
echo "  Dict  : $ROOT/dl/open_jtalk_dic_v3"
