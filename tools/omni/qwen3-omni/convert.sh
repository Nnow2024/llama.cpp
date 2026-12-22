#!/usr/bin/env bash
# Export the Thinker and joint audio/vision projector from a local HF snapshot.
set -euo pipefail
if [[ $# == 1 && $1 == --help ]]; then
    echo 'Usage: [PYTHON=python3] bash convert.sh HF_DIRECTORY NEW_OUTPUT_DIRECTORY'
    exit 0
fi
if [[ $# != 2 ]]; then
    echo 'Usage: bash convert.sh HF_DIRECTORY NEW_OUTPUT_DIRECTORY' >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
model=$(cd "$1" && pwd -P)
python=${PYTHON:-python3}
export PYTHONPATH="$root/gguf-py${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
# Check local inputs and quantizer dependencies before converting the large tensors.
"$python" -B - "$model" <<'PY'
import json
import sys
from pathlib import Path
from sgl_kernel_axera.quantization import quantize_nvfp4

model = Path(sys.argv[1])
config = json.loads((model / 'config.json').read_text())
if config['model_type'] != 'qwen3_omni_moe' or config['thinker_config']['vision_config']['deepstack_visual_indexes'] != [8, 16, 24]:
    raise SystemExit('expected Qwen3-Omni MoE with three DeepStack levels')
index = json.loads((model / 'model.safetensors.index.json').read_text())
for name in sorted(set(index['weight_map'].values())):
    if not (model / name).is_file():
        raise SystemExit(f'missing checkpoint shard: {name}')
PY
mkdir -- "$2"
out=$(cd "$2" && pwd -P)
mkdir "$out/intermediate"
"$python" -B "$root/convert_hf_to_gguf.py" "$model" --mmproj --outtype bf16 \
    --outfile "$out/mmproj-Qwen3-Omni-30B-A3B-BF16.gguf"
"$python" -B "$root/convert_hf_to_gguf.py" "$model" --outtype bf16 \
    --outfile "$out/intermediate/thinker-bf16.gguf"
"$python" -B "$root/tools/axera/q3vl30_nvfp4_gguf.py" "$out/intermediate/thinker-bf16.gguf" \
    "$out/Qwen3-Omni-30B-A3B-NVFP4.gguf" --report "$out/intermediate/quantization.json"
(cd "$out" && sha256sum ./*.gguf)
