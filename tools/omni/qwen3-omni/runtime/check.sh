#!/bin/sh
# Verify a complete download without opening the NPU or starting a server.
set -eu
H=$(CDPATH='' cd -P "$(dirname "$0")" && pwd)
cd "$H"
case "$# ${1:-}" in
    '0 '|'1 --files-only') ;;
    '1 --help'|'1 -h') echo 'Usage: sh check.sh [--files-only]'; exit 0 ;;
    *) echo 'Usage: sh check.sh [--files-only]' >&2; exit 2 ;;
esac
sha256sum --quiet -c SHA256SUMS
echo 'PASS package SHA-256'
if [ "${1:-}" = --files-only ] || [ "$(uname -m)" != aarch64 ]; then
    exit 0
fi
export LD_LIBRARY_PATH="$H/bin:/opt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
common=$LD_LIBRARY_PATH
for app in bin/llama-* bin/omni-text bin/omni-speech bin/omni-speech-npu; do
    case $app in
        bin/omni-speech*) backend=$H/speech/lib; LD_LIBRARY_PATH="$backend:$common" ;;
        *) backend=$H/bin; LD_LIBRARY_PATH=$common ;;
    esac
    [ -x "$app" ] || chmod u+x "$app"
    info=$(ldd -r "$app" 2>&1) || { echo "$info" >&2; exit 1; }
    if printf '%s\n' "$info" | grep -Eq 'not found|undefined symbol'; then
        echo "$info" >&2
        exit 1
    fi
    printf '%s\n' "$info" | grep -F "$backend/libggml-axera.so.0" >/dev/null || exit 1
    echo "PASS linked $app"
done
