#!/usr/bin/env bash
# Build the Qwen3-Omni text and speech tools, backend and libraries into a separate directory.
set -euo pipefail
if [[ $# != 1 || $1 == --help ]]; then
    echo 'Usage: BSP=... JPEG_ROOT=... [CROSS_COMPILE=aarch64-none-linux-gnu-] [JOBS=12] bash build-arm.sh OUT'
    [[ $# == 1 ]] && exit 0
    exit 2
fi
: "${BSP:?Set BSP to the AX8860 BSP prefix with include/ and lib/}"
: "${JPEG_ROOT:?Set JPEG_ROOT to a PIC static libjpeg-turbo 3.1.1 installation}"
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$1"
out=$(cd "$1" && pwd -P)
bsp=$(cd "$BSP" && pwd -P)
jpeg=$(cd "$JPEG_ROOT" && pwd -P)
cross=${CROSS_COMPILE:-aarch64-none-linux-gnu-}
arch=armv8.2-a+dotprod+fp16
cmake -S "$root" -B "$out" -G Ninja \
    -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER="${cross}gcc" -DCMAKE_CXX_COMPILER="${cross}g++" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-march=$arch" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$out/bin" -DCMAKE_SKIP_RPATH=ON \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$bsp/lib:$out/bin" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH="$arch" -DGGML_OPENMP=OFF \
    -DGGML_CCACHE=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
    -DGGML_AXERA=ON -DGGML_AXERA_BSP_DIR="$bsp" -DMTMD_OMNI_JPEG_ROOT="$jpeg"
cmake --build "$out" -j "${JOBS:-12}" --target \
    omni-text llama-completion llama-bench llama-mtmd-cli llama-perplexity llama-server
# The source build includes the optional layer-23 capture hook used for speech.
# Both loaders need a private backend search path in a development installation.
BSP="$bsp" CROSS_COMPILE="$cross" SPEECH_BACKEND_DIR="$out/bin" \
    bash "$root/tools/omni/qwen3-omni/speech/build.sh" "$out/bin" "$out/bin"
cp -L "$("${cross}g++" -print-file-name=libgomp.so.1)" "$out/bin/libgomp.so.1"
# Keep the development tree compatible with the deployment layout and check.sh.
install -Dm644 "$out/bin/libggml-axera.so.0" "$out/speech/lib/libggml-axera.so.0"
