#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SAMPLE_RATE="${SAMPLE_RATE:-24000}"
MODELS_PATTERN="${MODELS_PATTERN:-0.vvm}"
RUNS="${RUNS:-3}"
DEVICE="${DEVICE:-cpu}"
PROFILE="${PROFILE:-auto}"
GPU_DEVICE_ID="${GPU_DEVICE_ID:-}"
FAST_TUNE="${FAST_TUNE:-0}"
TRY_TRT="${TRY_TRT:-0}"
VV_VERSION="0.17.1"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$DEVICE" in
  auto)
    if [[ "$OS" == "Linux" ]] && command -v nvidia-smi >/dev/null 2>&1; then
      DL_DEVICE="cuda"
      echo "[setup] NVIDIA GPU detected via nvidia-smi -> selecting CUDA backend."
    else
      DL_DEVICE="cpu"
    fi
    ;;
  cpu|cuda)
    if [[ "$OS" == "Darwin" && "$DEVICE" == "cuda" ]]; then
      echo "[setup] CUDA is not supported on macOS; falling back to cpu." >&2
      DL_DEVICE="cpu"
    else
      DL_DEVICE="$DEVICE"
    fi
    ;;
  *)
    echo "[setup] Invalid DEVICE=$DEVICE (expected: auto, cpu, or cuda)" >&2
    exit 1
    ;;
esac

if [[ "$DL_DEVICE" == "cpu" ]]; then
  TUNE_DEVICE="cpu"
  GPU_BACKEND="auto"
else
  TUNE_DEVICE="auto"
  GPU_BACKEND="cuda"
fi

RELEASE_BIN="$ROOT/bot_stream"
SOURCE_BIN="$ROOT/voicevox_core/target/release/examples/bot_stream"
DIC_DIR="$ROOT/dl/open_jtalk_dic_v3"

# 1. Detect prebuilt Release archive layout vs source clone layout
if [[ -x "$RELEASE_BIN" && -f "$DIC_DIR/sys.dic" ]]; then
  BIN_PATH="$RELEASE_BIN"
  echo "[setup] Prebuilt Release package detected (skipping Rust/CMake build)."
elif [[ -x "$SOURCE_BIN" && -f "$DIC_DIR/sys.dic" ]]; then
  BIN_PATH="$SOURCE_BIN"
  echo "[setup] Existing source build and dic_v3 detected."
else
  if [[ "${PORTABLE:-0}" == "1" ]]; then
    echo "[setup] Portable redistribution build (-C target-cpu=native disabled)"
    NATIVE_CPU=0 "$ROOT/scripts/build_all.sh"
  else
    echo "[setup] Local-PC max speed build (-C target-cpu=native enabled; set PORTABLE=1 for redistribution)"
    NATIVE_CPU=1 "$ROOT/scripts/build_all.sh"
  fi
  BIN_PATH="$SOURCE_BIN"
fi

# 2. Resolve or download official VOICEVOX ONNX Runtime & VVM model
find_ort() {
  for cand in "$ROOT"/dl/product/voicevox_core/onnxruntime/lib/libvoicevox_onnxruntime.*; do
    if [[ -f "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

ORT_LIB="${VV_ORT_LIB:-$(find_ort || true)}"
VVM_PATH="${VV_VVM_PATH:-}"
if [[ -z "$VVM_PATH" && -f "$ROOT/dl/product/voicevox_core/models/vvms/$MODELS_PATTERN" ]]; then
  VVM_PATH="$ROOT/dl/product/voicevox_core/models/vvms/$MODELS_PATTERN"
fi

if [[ ( -z "$ORT_LIB" || ! -f "$ORT_LIB" || -z "$VVM_PATH" || ! -f "$VVM_PATH" ) && "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
  case "${OS}:${ARCH}" in
    Linux:x86_64)  DL_ASSET="download-linux-x64" ;;
    Linux:aarch64) DL_ASSET="download-linux-arm64" ;;
    Darwin:arm64)  DL_ASSET="download-osx-arm64" ;;
    Darwin:x86_64) DL_ASSET="download-osx-x64" ;;
    *)
      echo "[setup] Unsupported OS/arch for auto-download: ${OS}:${ARCH}. Please download ORT/VVM manually." >&2
      DL_ASSET=""
      ;;
  esac
  if [[ -n "$DL_ASSET" ]]; then
    echo ""
    echo "[setup] Downloading official VOICEVOX ONNX Runtime & VVM ($VV_VERSION / $DL_ASSET, devices=$DL_DEVICE)..."
    echo "[setup] Note: ORT and VVM files are governed by VOICEVOX's own terms of use."
    DL_DIR="$ROOT/dl/_downloader"
    DL_OUT="$ROOT/dl/product/voicevox_core"
    mkdir -p "$DL_DIR" "$DL_OUT"
    DL_BIN="$DL_DIR/$DL_ASSET"
    if [[ ! -x "$DL_BIN" ]]; then
      curl -sSfL "https://github.com/VOICEVOX/voicevox_core/releases/download/${VV_VERSION}/${DL_ASSET}" -o "$DL_BIN"
      chmod +x "$DL_BIN"
    fi
    "$DL_BIN" --only onnxruntime --only models --models-pattern "$MODELS_PATTERN" --devices "$DL_DEVICE" --output "$DL_OUT"
    ORT_LIB="$(find_ort || true)"
    if [[ -f "$DL_OUT/models/vvms/$MODELS_PATTERN" ]]; then
      VVM_PATH="$DL_OUT/models/vvms/$MODELS_PATTERN"
    fi
  fi
fi

if [[ "${SKIP_TUNE:-0}" == "1" ]]; then
  echo "[setup] Skipping autotune (SKIP_TUNE=1)"
  exit 0
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[setup] $PYTHON_BIN not found; skipping auto-tune (bot_stream still auto-detects thread count)."
  exit 0
fi

if [[ -n "$ORT_LIB" && -f "$ORT_LIB" && -n "$VVM_PATH" && -f "$VVM_PATH" ]]; then
  echo "[setup] Running auto-tuner (device=$TUNE_DEVICE, backend=$GPU_BACKEND, profile=$PROFILE) to generate vv-ttfa.env..."
  TUNE_ARGS=(
    "$ROOT/tools/autotune.py"
    --bin "$BIN_PATH"
    --ort "$ORT_LIB"
    --vvm "$VVM_PATH"
    --dict-dir "$DIC_DIR"
    --device "$TUNE_DEVICE"
    --gpu-backend "$GPU_BACKEND"
    --profile "$PROFILE"
    --sample-rate "$SAMPLE_RATE"
    --runs "$RUNS"
  )
  if [[ -n "$GPU_DEVICE_ID" ]]; then
    TUNE_ARGS+=(--gpu-device-id "$GPU_DEVICE_ID")
  fi
  if [[ "$DL_DEVICE" != "cpu" && "$FAST_TUNE" != "1" ]]; then
    TUNE_ARGS+=(--gpu-deep)
  fi
  if [[ "$TRY_TRT" == "1" ]]; then
    TUNE_ARGS+=(--try-trt)
  fi
  "$PYTHON_BIN" "${TUNE_ARGS[@]}"
  echo ""
  echo "[setup] Ready! Example:"
  echo "  \"$BIN_PATH\" --text \"こんにちは、テストです。\" --out out.wav"
else
  echo ""
  echo "[setup] ORT/VVM not found, so autotune was skipped."
  echo "Place OS-matching libvoicevox_onnxruntime and $MODELS_PATTERN under dl/product/voicevox_core/... or set VV_ORT_LIB / VV_VVM_PATH."
fi
