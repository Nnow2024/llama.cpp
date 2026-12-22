# Qwen3-Omni speech weights for AX8860

`export_weights.py` builds the 27 files used by the default M17 speech path.
The optional M19 path reuses these weights. Graph binaries and graph layouts
come from the matching ax-dsl-kernels build. The exporter runs offline on a
Linux x86-64 host with no board, SDK, compiled graphs or prior speech archive.

## Inputs

- Set `HF_SNAPSHOT` to the local `Qwen/Qwen3-Omni-30B-A3B-Instruct` snapshot at
  revision `26291f793822fb6be9555850f06dfe95f2d7e695`. Keep `config.json`,
  `model.safetensors.index.json` and the original shards together. The index
  selects the Talker, Code Predictor, Code2Wav and Thinker embedding tensors.
- Set `MODEL` to the directory containing the converted Thinker GGUF. Verify the
  complete GGUF digest below. The exporter reads the Q8_0 embedding offset and
  length from its header. A different GGUF can have the same tensor layout.
- Use the llama.cpp conversion environment with this tree's `gguf-py`. The
  reference versions are Python 3.13.15, PyTorch 2.13.0+cpu, NumPy 2.5.0 and
  safetensors 0.8.0. Keep the CPU PyTorch version fixed for the sampling tables.
  Allow 8 GB of free space on the destination filesystem.

## Export

Run from the llama.cpp repository root. Use a new output directory under an
existing parent. If the model already has a `speech/` directory, select a
separate new path for `NEW_SPEECH` and merge the verified files by relative path
when assembling the package.

~~~sh
set -eu
weights="$PWD/tools/omni/qwen3-omni/speech/weights"
export PYTHONPATH="$PWD/gguf-py" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
thinker="$MODEL/Qwen3-Omni-30B-A3B-NVFP4.gguf"
NEW_SPEECH="${NEW_SPEECH:-$MODEL/speech}"
printf '%s  %s\n' c505075530200778864c30e72364f99a31fdb7a6d5ae11afb3df0aebd2327338 "$thinker" | sha256sum -c -
python3 -B "$weights/export_weights.py" --hf "$HF_SNAPSHOT" \
    --thinker "$thinker" --output "$NEW_SPEECH"
(cd "$NEW_SPEECH" && sha256sum -c "$weights/weights.sha256")
~~~

To check the graph contracts during export, append `--layouts "$SPEECH_GRAPHS"`
to the Python command. Point `SPEECH_GRAPHS` at the directory containing
`m14/layout.json` and `cp/layout.json`. The exporter checks the 2,048-row Talker
and head input order, shapes, types, total parameter size and all predictor
member records. It leaves both layouts untouched. It checks every output
against `weights.sha256` before renaming the temporary directory into place.

## Model directory

Keep both GGUFs at the model root. All paths in this table and the `cp/...`
paths in the predictor layout are relative to `speech/`.

| Files | Bytes | Contents |
|---|---:|---|
| `m14/weights/00.bin` through `19.bin` | 6,328,422,400 | 20 Talker blocks, 128 routed experts per block |
| `m14/weights/head.bin` | 6,295,552 | FP32 final norm and BF16 semantic head |
| `cp/params.bin` | 283,165,696 | Five predictor layers, 15 heads and 15 embedding tables |
| `cp/controls.bin` | 9,216 | FP32 rotary and attention tables for 16 positions |
| `semantic.f32` | 7,385,088 | 601 rows of 3,072 exponential variates |
| `residual.f32` | 73,728,000 | 600 frames of 15 rows of 2,048 variates |
| `speech.bf16` | 463,515,010 | Code2Wav, projection matrices, biases and embeddings |
| `speech.json` | 34,654 | 240 tensor descriptors, Thinker embedding location, frame limit and seed |

The three TTS rows use the original BF16 Thinker embeddings in BOS, EOS, PAD
order. Ordinary prompt tokens use the GGUF at runtime. Matrices for the CPU
kernel use tiles of 16 output channels where indicated by `blocked`. Both
sampling tables share a seed-42 CPU generator. The exporter draws one semantic
row, then 15 residual rows per frame, followed by the final semantic row.

## Offline checks

Run the unit tests in the same environment, without model files.

~~~sh
python3 -B -m unittest discover -s "$weights" -v
~~~

The reference host passed all 11 tests. Full exports with and without the two
layout files matched all 27 M17 SHA-256 digests, totaling 7,162,555,616 bytes.
These checks cover file reproduction only. Device inference and performance
require separate validation.
