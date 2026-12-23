# Qwen3-Omni speech output on AX8860

Use the [parent build guide](../README.md) for the Thinker, converter and
AArch64 toolchain. The same model folder supports text alone and text with
speech. The launcher selects the native engine before it loads any weights.

## Generate an answer

Reserve all four cores and enter the verified model folder. Run one command
at a time. A dry run prints the resolved input plan without using the SDK.

~~~sh
sh run.sh --speech --dry-run --bench short voice
sh run.sh --speech -a speech30.wav '请用一句简短的中文概括这段录音的主要内容。' 128
sh run.sh --speech --bench short voice
sh run.sh --speech --accelerated --bench short voice joint
~~~

The last command opts into an experiment. Its strict FP32 routing check is
still open. The default uses a sequential Talker on the NPU, NPU Code
Predictor and CPU Code2Wav. The experimental engine batches Talker Prefill
and offloads Code2Wav operations to the NPU. Both use the same Chelsie voice,
seed 42 sampling tables, weights, media frontend and Thinker.

## Execution and limits

1. `runtime/speak.py` in the parent directory selects at most one audio file
   and one image, followed by any text. It resolves media paths before changing
   the working directory to `speech/` in the extracted package. It verifies
   the fast checksum list and checks the device before starting a guarded run.
2. `thinker17.hpp` selects text tokens and captures the rows for media at block
   23 through `ggml_backend_axera_set_omni_cb`. The remaining prompt tokens
   use the Thinker embedding in the root GGUF. `condition.hpp` projects the
   conditioning input as soon as the first answer token is available.
3. `live.cpp` interleaves text and acoustic generation. The calling thread
   serializes SDK submissions. The Talker emits a semantic code. The predictor
   adds fifteen residual codes for each frame. No audio file is fed back as
   the answer. The first PCM packet targets two frames, followed by packets
   of up to eight. The final packet can be shorter. The WAV is finalized at
   the end. No playback device is required.
4. The driver checks each result before accepting the next request. For the
   standard 600-frame `short`, `voice` and `joint` cases it compares tokens,
   prefix length and all acoustic IDs with fixed references. Normalized PCM
   RMS error must be below 0.0001 and SNR above 55 dB. Other cases still have
   structural, waveform, clock and stop checks. `speech/fixtures/` contains
   comparison data used after inference.

The text limit is 2 to 512 tokens with a default of 64. The Talker prefix is
six rows longer than the packed prompt, including media and chat controls. It
must be shorter than 2,048 rows. The acoustic budget is the lesser of
`--frames` (1 to 600, default 600) and the remaining context. A limit or context
stop can truncate the spoken answer. Inspect both stop reasons in the JSON.

The driver writes files under `runs/speech-*/`. Each request gets a text
file, a raw little-endian PCM16 file, a 24 kHz mono WAV and a JSON timeline.
The CSV and summary distinguish first text token, first available PCM, first
non-silent packet and completion. Model startup is separate. End-to-end RTF
is the request duration divided by the actual output audio duration. The
synthesis interval starts after the first text token and includes overlapping
text generation. Queue stalls are estimates for virtual playback buffers.
These counters do not measure a physical audio device or certify real-time use.

## Build and assemble

- Export the 27 [speech weight files](weights/README.md) from the same
  snapshot as both GGUFs. Place the files at their paths under `speech/`.
- Use the matching ax-dsl-kernels model folder for the three default graphs
  in `m14/` and `cp/`, plus the optional `batch/` and `wave/` graphs and their
  layouts. The integrated distribution includes all four directories.
- `build-arm.sh` in the parent directory builds both speech programs and
  installs the capture-capable backend in the development tree's `bin/` and
  `speech/lib/`. The measured distribution preserves its original text backend
  in `bin/` and selects the capture-capable copy first for speech. Keep the
  two search paths separate.

To link just the speech binaries against an existing verified model, set `BSP`
and `CROSS_COMPILE` as in the parent guide. Run at the llama.cpp root with
absolute paths for `MODEL` and a new `OUT`.

~~~sh
export SPEECH_BACKEND_DIR="$MODEL/speech/lib"
bash tools/omni/qwen3-omni/speech/build.sh "$MODEL/bin" "$OUT"
~~~

`OMNI_SPEECH_ACCELERATED` selects the experimental implementation at compile
time. A host diagnostic build omits `AX_TARGET` and uses CPU support libraries.
It reports `host-cpu` in place of `ax8860`. Run the parent unit tests and
check the graph digests separately. Keep new binaries outside a signed-off
folder until their own hardware checks and checksum inventory are complete.
