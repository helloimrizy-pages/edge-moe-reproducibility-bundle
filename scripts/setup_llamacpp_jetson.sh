#!/usr/bin/env bash
# scripts/setup_llamacpp_jetson.sh
#
# Build llama.cpp on NVIDIA Jetson Orin Nano 8GB with CUDA acceleration.
# CUDA arch 87 is the Ampere variant on Orin Nano. Without GGML_CUDA=ON the
# binary falls back to CPU-only on the Cortex-A78AE cores, which is much
# slower than the Ampere GPU and would invalidate the comparison.
#
# Usage:
#   ./scripts/setup_llamacpp_jetson.sh
#   LLAMACPP_TAG=b4404 ./scripts/setup_llamacpp_jetson.sh

set -euo pipefail

REPO_URL="${LLAMACPP_REPO_URL:-https://github.com/ggerganov/llama.cpp.git}"
LLAMACPP_TAG="${LLAMACPP_TAG:-b4404}"
TARGET_DIR="${LLAMACPP_DIR:-llama.cpp}"
CUDA_ARCH="${CUDA_ARCH:-87}"   # Ampere on Orin Nano

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: this script is intended for Linux (Jetson)." >&2
  echo "For macOS, use scripts/setup_llamacpp_m2.sh." >&2
  exit 1
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found. Make sure CUDA toolkit (matching JetPack) is" >&2
  echo "       installed and on PATH:" >&2
  echo "         export PATH=/usr/local/cuda/bin:\$PATH" >&2
  echo "         export LD_LIBRARY_PATH=/usr/local/cuda/lib64:\$LD_LIBRARY_PATH" >&2
  exit 1
fi

if ! command -v cmake >/dev/null 2>&1; then
  echo "ERROR: cmake not found. Install with: sudo apt install -y cmake build-essential" >&2
  exit 1
fi

# Sanity-check power mode. We do not change it here; that is a deliberate
# manual step to make the configuration explicit in operator memory and in
# the recorded hardware spec.
if command -v nvpmodel >/dev/null 2>&1; then
  CURRENT_MODE="$(sudo nvpmodel -q | grep -E '^NV Power Mode' || true)"
  echo "[setup_llamacpp_jetson] Current power mode: ${CURRENT_MODE:-unknown}"
  echo "[setup_llamacpp_jetson] (For headline runs: sudo nvpmodel -m 0 && sudo jetson_clocks)"
fi

echo "[setup_llamacpp_jetson] Target tag: $LLAMACPP_TAG"
echo "[setup_llamacpp_jetson] CUDA arch:  $CUDA_ARCH"
echo "[setup_llamacpp_jetson] Target dir: $TARGET_DIR"

if [[ ! -d "$TARGET_DIR" ]]; then
  echo "[setup_llamacpp_jetson] Cloning $REPO_URL ..."
  git clone "$REPO_URL" "$TARGET_DIR"
fi

cd "$TARGET_DIR"
git fetch --tags
git checkout "$LLAMACPP_TAG"
echo "[setup_llamacpp_jetson] Checked out: $(git describe --tags --always)"

rm -rf build
cmake -S . -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCMAKE_BUILD_TYPE=Release

# Limit parallelism on the 8GB Jetson; full -j can OOM the linker.
JOBS="${BUILD_JOBS:-4}"
cmake --build build --config Release -j "$JOBS"

if [[ ! -x build/bin/llama-cli ]]; then
  echo "ERROR: build/bin/llama-cli not found after build." >&2
  exit 1
fi

echo "[setup_llamacpp_jetson] Build complete:"
echo "  $(pwd)/build/bin/llama-cli"
echo "[setup_llamacpp_jetson] Smoke test (quick version banner):"
./build/bin/llama-cli --version || true

cat <<EOF

[setup_llamacpp_jetson] DONE.

Next steps:
  1. Set the device to MAXN performance mode (do this BEFORE running benchmarks):
       sudo nvpmodel -m 0
       sudo jetson_clocks
  2. Verify tegrastats works:
       tegrastats --interval 100 | head -n3
       (press Ctrl-C to stop)
  3. Update HARDWARE.md "Jetson / llama.cpp build" section:
       - tag: $LLAMACPP_TAG
       - CUDA arch: $CUDA_ARCH
       - nvcc / gcc versions
  4. Transfer the GGUF models from M2 (or download afresh):
       python scripts/download_models.py --models-config configs/models.yaml
  5. Run the smoke test:
       ./scripts/run_all_experiments.sh --device jetson --smoke
EOF
