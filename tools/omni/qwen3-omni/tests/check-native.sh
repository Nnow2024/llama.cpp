#!/usr/bin/env bash
# Run against a separate CMake build with shared libraries. No engine initialization.
set -euo pipefail
if (( $# < 2 )); then
    echo 'Usage: JPEG_ROOT=... bash check-native.sh BUILD frame1080.jpg [more supported JPEGs] [--fallback other images]' >&2
    exit 2
fi
: "${JPEG_ROOT:?Set JPEG_ROOT to a static libjpeg-turbo 3.1.1 installation}"
tests=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$tests/../../../.." && pwd -P)
out=$(cd "$1" && pwd -P)
shift
bin=$out/bin
cxx=${CXX:-g++}
"$cxx" -std=c++17 -O2 -UNDEBUG -I"$root/ggml/include" -I"$root/ggml/src/ggml-axera/models/moe_gqa" \
    "$tests/test-input.cpp" -L"$bin" -Wl,-rpath-link,"$bin" -lggml-cpu -lggml-base -o "$out/test-omni-input"
"$cxx" -std=c++17 -O2 -UNDEBUG -pthread -DMTMD_OMNI_JPEG -I"$root/tools/mtmd" -I"$root/vendor" \
    -I"$JPEG_ROOT/include" "$tests/test-jpeg.cpp" "$JPEG_ROOT/lib/libturbojpeg.a" -o "$out/test-omni-jpeg"
if [[ -n ${QEMU:-} ]]; then
    target=("$QEMU" -cpu max -L "$("$cxx" -print-sysroot)" -E "LD_LIBRARY_PATH=$bin")
else
    target=()
    export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
"${target[@]}" "$out/test-omni-input"
"${target[@]}" "$out/test-omni-jpeg" "$@"
