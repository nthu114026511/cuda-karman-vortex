#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.local-cuda/usr/lib/nvidia-cuda-toolkit/bin/nvcc" ]]; then
    export PATH="$ROOT/.local-cuda/usr/lib/nvidia-cuda-toolkit/bin:$ROOT/.local-cuda/usr/bin:$PATH"
fi

BUILD_DIR="${BUILD_DIR:-build}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
TARGET="${TARGET:-fluid}"
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-89}"

echo "Checking dependencies..."
command -v cmake >/dev/null || { echo "cmake not found" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "CUDA Toolkit not found: nvcc missing" >&2; exit 1; }
command -v git >/dev/null || { echo "git not found" >&2; exit 1; }

HOST_CC="${HOST_CC:-}"
HOST_CXX="${HOST_CXX:-}"
if [[ -z "$HOST_CC" ]]; then
    HOST_CC="$(command -v gcc || true)"
fi
if [[ -z "$HOST_CXX" ]]; then
    HOST_CXX="$(command -v g++ || true)"
fi
[[ -n "$HOST_CC" ]] || { echo "gcc not found" >&2; exit 1; }
[[ -n "$HOST_CXX" ]] || { echo "g++ not found" >&2; exit 1; }

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCMAKE_C_COMPILER="$HOST_CC" \
    -DCMAKE_CXX_COMPILER="$HOST_CXX" \
    -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
    -DCMAKE_CUDA_FLAGS="--allow-unsupported-compiler"

cmake --build "$BUILD_DIR" --target "$TARGET" --parallel

echo "Build complete: ./$BUILD_DIR/$TARGET"
echo "Run: ./$BUILD_DIR/$TARGET"
