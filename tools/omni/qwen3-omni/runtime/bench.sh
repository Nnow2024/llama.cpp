#!/bin/sh
# Each timed case uses an independent standard llama.cpp process.
set -eu
umask 077
H=$(CDPATH='' cd -P "$(dirname "$0")" && pwd)
case ${1:-} in
    --help|-h) echo 'Usage: BENCH_ONLY=all|speed|text|media|mem|short|p1k|p4k sh bench.sh'; exit 0 ;;
esac
[ "$#" -eq 0 ] || { echo 'Use BENCH_ONLY to select a suite' >&2; exit 2; }
only=${BENCH_ONLY:-all}
case $only in
    all|speed|text|media|mem|short|p1k|p4k) ;;
    *) echo 'BENCH_ONLY must be all, speed, text, media, mem, short, p1k or p4k' >&2; exit 2 ;;
esac
[ "${CTX:-4096}" = 4096 ] && [ "${MAXCTX:-4096}" = 4096 ] || { echo 'Only 4096 context is supported' >&2; exit 2; }
export LC_ALL=C LLAMA_ARG_LOG_VERBOSITY=4 GGML_AXERA_PREFILL_TRACE=1
device=${OMNI_DEVICE:-AXERA}
logs=${BENCH_DIR:-$H/bench-logs}
mkdir -p "$logs"
D=$(mktemp -d "$logs/run.XXXXXXXX")
IMG=${IMAGE:-$H/bus.jpg}
IMG2=${IMAGE2:-$H/bus640x480.jpg}
AUD=${AUDIO:-$H/speech.mp3}
port=${PORT:-18340}
record() { printf '%s\n' "$*"; printf '%s\n' "$*" >> "$D/results.txt"; }
fail() { record "BENCH_FAILED $*"; exit 1; }
record "BENCH_META package=$H logs=$D device=$device context=4096 mode=$only"
record "BENCH_META completion_sha256=$(sha256sum "$H/bin/llama-completion" | cut -d' ' -f1)"
record "BENCH_META kernels_manifest_sha256=$(sha256sum "${GGML_AXERA_KERNEL_DIR:-$H/kernels}/manifest.json" | cut -d' ' -f1)"
if [ "$device" = AXERA ]; then
    [ -c /dev/axdev/ax_npu ] || fail 'AX8860 NPU unavailable'
    if command -v fuser >/dev/null && fuser /dev/axdev/ax_npu >/dev/null 2>&1; then fail 'NPU is busy'; fi
fi
check_backend() {
    if [ "$device" = AXERA ]; then
        grep -q 'axera prefill: cell=' "$1" || fail "No AXERA Prefill trace in $1"
    fi
}
measure() {
    tag=$1; expect=$2; shift 2
    log=$D/$tag.log
    record "BENCH_START tag=$tag"
    start=$(date +%s)
    sh "$H/run.sh" "$@" >"$log" 2>&1 || fail "tag=$tag rc=$? log=$log"
    elapsed=$(( $(date +%s) - start ))
    check_backend "$log"
    if [ "$device" = AXERA ] && [ "$expect" != 0 ]; then
        case $expect in 5) width=256 ;; 953) width=1024 ;; 3907) width=4096 ;; esac
        grep -q "axera prefill: cell=0 rows=$expect width=$width calls=8 " "$log" || fail "Unexpected graph for $tag. See $log"
    fi
    if [ "$tag" = warmup ]; then record 'BENCH_WARMUP rc=0'; return; fi
    metrics=$(awk -v expected="$expect" -v label="$tag" '
        function number(s) { return s ~ /^[0-9]+([.][0-9]+)?$/ && s+0 > 0 }
        /: +load time +=/ {split($0,a,"="); split(a[2],v," "); load=v[1]}
        /: +prompt eval time +=/ {
            split($0,a,"="); split(a[2],v," "); ms=v[1]; nt=v[4]; pt=$(NF-3)
        }
        /: +eval time +=/ {dt=$(NF-3)}
        /mtmd media in batch: .*encoded in .* ms, llm in .* ms/ {enc=$(NF-5); llm=$(NF-1)}
        END {
            if (!number(nt) || !number(pt) || !number(ms) || !number(load)) exit 1
            if (expected && (nt != expected || !number(dt))) exit 1
            if (!expected && (!number(enc) || !number(llm))) exit 1
            printf "prompt_tokens=%s prompt_ms=%s prompt_tok_s=%s decode_tok_s=%s load_ms=%s",nt,ms,pt,number(dt)?dt:"NA",load
            if (!expected) printf " encoder_ms=%s llm_ms=%s",enc,llm
            if (label=="image_bus" || label=="image_640x480") printf " image_ms=%s",enc
            if (label=="audio") printf " audio_ms=%s",enc
        }' "$log") || fail "tag=$tag missing timings or token mismatch log=$log"
    record "RESULT tag=$tag c=4096 $metrics elapsed_s=$elapsed rc=0"
}
cmm_kib() {
    awk -F'used=' '/total size=/ && NF>1 {print $2+0; found=1; exit} END {if(!found) exit 1}' /proc/ax_proc/mem_cmm_info
}
stop_server() {
    if [ -n "${pid:-}" ]; then
        kill -TERM "$pid" 2>/dev/null || :
        wait "$pid" || :
        pid=''
    fi
}
measure_mem() {
    [ "$device" = AXERA ] || fail 'CMM requires the AX8860 board. Select BENCH_ONLY=speed for CPU checks.'
    command -v curl >/dev/null || fail 'Install curl to run the memory test'
    before=$(cmm_kib) || fail 'CMM summary unavailable'
    case $port in ''|*[!0-9]*) fail 'Invalid PORT' ;; esac
    url=http://127.0.0.1:$port
    if curl -s --noproxy '*' --max-time 2 "$url/health" -o /dev/null; then fail 'PORT already in use'; fi
    record "BENCH_START tag=mem port=$port"
    pid=''
    trap stop_server EXIT
    trap 'exit 130' INT TERM HUP
    HOST=127.0.0.1 sh "$H/run.sh" -s "$port" >"$D/server.log" 2>&1 &
    pid=$!
    i=0
    until curl -fs --noproxy '*' --max-time 3 "$url/health" | grep -q '"ok"'; do
        kill -0 "$pid" 2>/dev/null && [ "$i" -lt 600 ] || fail "Server not ready. See $D/server.log"
        sleep 1; i=$((i+1))
    done
    kill -0 "$pid" 2>/dev/null || fail 'Server exited early'
    curl -fsS --noproxy '*' --max-time 300 "$url/completion" -H 'Content-Type: application/json' \
        -d '{"prompt":"The capital of France is","n_predict":1,"temperature":0}' -o "$D/infer.json" || fail 'Inference failed'
    check_backend "$D/server.log"
    after=$(cmm_kib) || fail 'CMM summary unavailable'
    rss=$(awk '/VmRSS:/ {print $2}' "/proc/$pid/status")
    record "CMM c=4096 cmm_used_mb=$((after / 1024)) cmm_delta_mb=$(((after-before)/1024)) rss_kb=$rss infer_http=200"
    stop_server
    record "CMM_AFTER c=4096 cmm_used_kib=$(cmm_kib)"
}
case $only in
    all|speed|text) measure warmup 3907 -f "$H/p4k.txt" 8 ;;
esac
case $only in all|speed|text|short) measure short5_c4096 5 -f "$H/p_short.txt" 128 ;; esac
case $only in all|speed|text|p1k) measure p1k_c4096 953 -f "$H/p1k.txt" 128 ;; esac
case $only in all|speed|text|p4k) measure p4k_c4096 3907 -f "$H/p4k.txt" 128 ;; esac
case $only in
    all|speed|media)
        measure image_bus 0 -i "$IMG" '请用中文描述这张图片。' 64
        measure image_640x480 0 -i "$IMG2" '请用中文描述这张图片。' 64
        measure audio 0 -a "$AUD" '请用中文简要描述你听到的内容。' 64
        measure image_audio 0 -i "$IMG2" -a "$AUD" '请分别描述画面和声音。' 64 ;;
esac
case $only in all|mem) measure_mem ;; esac
record BENCH_DONE
