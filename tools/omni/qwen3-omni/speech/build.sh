#!/usr/bin/env bash
# Link both speech entry points with the same CPU libraries and capture-capable NPU backend.
set -euo pipefail
if [[ $# != 2 || $1 == --help ]]; then
    echo 'Usage: BSP=... CROSS_COMPILE=... bash build.sh LIB_DIR OUT_DIR'
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi
: "${BSP:?Set BSP to a AX8860 SDK containing include/ and lib/}"
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
libs=$(cd "$1" && pwd -P)
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
arch=armv8.2-a+dotprod+fp16
cross=${CROSS_COMPILE:-aarch64-none-linux-gnu-}
flags=(-O3 -g0 -std=c++17 -march="$arch" -DAX_TARGET -fopenmp -pthread -Wall -Wextra -Werror
       -fno-math-errno -fno-strict-aliasing -ffile-prefix-map="$root"=.
       -I"$root/vendor" -I"$root/include" -I"$root/ggml/include" -I"$root/tools/mtmd" -I"$BSP/include")
backend=${SPEECH_BACKEND_DIR:-$libs}
link=(-L"$backend" -L"$libs" -L"$BSP/lib" -Wl,-rpath-link,"$backend:$libs:$BSP/lib"
      -l:libmtmd.so.0 -l:libllama.so.0 -l:libggml.so.0 -l:libggml-base.so.0
      -l:libggml-axera.so.0 -lax_engine -lax_sys)
"${cross}g++" "${flags[@]}" "$here/live.cpp" "${link[@]}" -o "$out/omni-speech"
"${cross}g++" "${flags[@]}" -DOMNI_SPEECH_ACCELERATED "$here/live.cpp" "${link[@]}" -o "$out/omni-speech-npu"
