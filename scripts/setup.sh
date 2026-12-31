#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SAMPLE_RATE="${SAMPLE_RATE:-24000}"
RUNS="${RUNS:-3}"

if [[ "${PORTABLE:-0}" == "1" ]]; then
  echo "[setup] Portable redistribution build (-C target-cpu=native disabled)"
  NATIVE_CPU=0 "$ROOT/scripts/build_all.sh"
else
  echo "[setup] Local-PC max speed build (-C target-cpu=native enabled; set PORTABLE=1 for redistribution)"
  NATIVE_CPU=1 "$ROOT/scripts/build_all.sh"
fi

if [[ "${SKIP_TUNE:-0}" == "1" ]]; then
  echo "[setup] Skipping autotune (SKIP_TUNE=1)"
  exit 0
fi

ORT_LIB="${VV_ORT_LIB:-}"
if [[ -z "$ORT_LIB" ]]; then
  for cand in "$ROOT"/dl/product/voicevox_core/onnxruntime/lib/libvoicevox_onnxruntime.*; do
    if [[ -f "$cand" ]]; then
      ORT_LIB="$cand"
      break
    fi
  done
fi

VVM_PATH="${VV_VVM_PATH:-}"
if [[ -z "$VVM_PATH" && -f "$ROOT/dl/product/voicevox_core/models/vvms/0.vvm" ]]; then
  VVM_PATH="$ROOT/dl/product/voicevox_core/models/vvms/0.vvm"
fi

if [[ -n "$ORT_LIB" && -n "$VVM_PATH" && -f "$ORT_LIB" && -f "$VVM_PATH" ]]; then
  echo "[setup] Running CPU auto-tuner to generate vv-ttfa.env..."
  "$PYTHON_BIN" "$ROOT/tools/autotune.py" \
    --ort "$ORT_LIB" \
    --vvm "$VVM_PATH" \
    --dict-dir "$ROOT/dl/open_jtalk_dic_v3" \
    --sample-rate "$SAMPLE_RATE" \
    --runs "$RUNS"
else
  echo ""
  echo "[setup] Build and dictionary are ready! ORT/VVM not found yet, so autotune was skipped."
  echo "Place OS-matching libvoicevox_onnxruntime and 0.vvm under dl/product/voicevox_core/... (see README.md), then run:"
  echo "  $PYTHON_BIN tools/autotune.py --ort <PATH_TO_ORT> --vvm <PATH_TO_VVM> --dict-dir dl/open_jtalk_dic_v3"
fi
