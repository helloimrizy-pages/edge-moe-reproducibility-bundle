#!/usr/bin/env bash
# scripts/setup_llamacpp_m2.sh
#
# Build llama.cpp on Apple Silicon (M2 Pro target) with Metal acceleration.
# Pinned to a recent stable tag for reproducibility.
#
# Usage:
#   ./scripts/setup_llamacpp_m2.sh           # build at default tag
#   LLAMACPP_TAG=b4404 ./scripts/setup_llamacpp_m2.sh
#
# After a successful build, record the tag and `clang --version` in
# HARDWARE.md.  (See HARDWARE.md at the bundle root.)

set -euo pipefail

REPO_URL="${LLAMACPP_REPO_URL:-https://github.com/ggerganov/llama.cpp.git}"
LLAMACPP_TAG="${LLAMACPP_TAG:-b4404}"   # stable tag from late 2024 / early 2025
TARGET_DIR="${LLAMACPP_DIR:-llama.cpp}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: this script is intended for macOS (M2 Pro)." >&2
  echo "For Jetson, use scripts/setup_llamacpp_jetson.sh." >&2
  exit 1
fi

if ! command -v clang >/dev/null 2>&1; then
  echo "ERROR: clang not found. Install Xcode command-line tools first:" >&2
  echo "  xcode-select --install" >&2
  exit 1
fi

if ! command -v cmake >/dev/null 2>&1; then
  echo "ERROR: cmake not found. Install with: brew install cmake" >&2
  exit 1
fi

echo "[setup_llamacpp_m2] Target tag: $LLAMACPP_TAG"
echo "[setup_llamacpp_m2] Target dir: $TARGET_DIR"

if [[ ! -d "$TARGET_DIR" ]]; then
  echo "[setup_llamacpp_m2] Cloning $REPO_URL ..."
  git clone "$REPO_URL" "$TARGET_DIR"
fi

cd "$TARGET_DIR"
git fetch --tags
git checkout "$LLAMACPP_TAG"
echo "[setup_llamacpp_m2] Checked out: $(git describe --tags --always)"

rm -rf build
cmake -S . -B build \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release -j

if [[ ! -x build/bin/llama-cli ]]; then
  echo "ERROR: build/bin/llama-cli not found after build." >&2
  exit 1
fi

echo "[setup_llamacpp_m2] Build complete:"
echo "  $(pwd)/build/bin/llama-cli"
echo "[setup_llamacpp_m2] Smoke test (quick version banner):"
./build/bin/llama-cli --version || true

cat <<EOF

[setup_llamacpp_m2] DONE.

Next steps:
  1. Update HARDWARE.md "M2 Pro / llama.cpp build" section:
       - tag: $LLAMACPP_TAG
       - clang: \$(clang --version | head -n1)
  2. Download models:
       python scripts/download_models.py --models-config configs/models.yaml
  3. Run the smoke test:
       ./scripts/run_all_experiments.sh --device m2 --smoke
EOF
