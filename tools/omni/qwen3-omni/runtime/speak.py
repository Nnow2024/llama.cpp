"""Qwen3-Omni single-request text and speech runner. Python standard library only."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

from idle import check
from wave_metrics import live_metrics, check_reference
from batch_metrics import expand, print_summary
from speech_metrics import require, validate, summary
from telemetry import collect, samples_for

ROOT = Path(__file__).resolve().parent


def custom(text, audio, image, limit):
    require(2 <= limit <= 512, "text limit must be in [2,512]")
    require(not any(s in text for s in ("<|", "<__media__>", "\x00")), "unexpected ChatML marker")
    media = []
    modalities = []
    for path, kind in ((audio, "audio"), (image, "image")):
        if path:
            require(Path(path).is_file(), f"cannot open {path}")
            media.append(str(Path(path).resolve()))
            modalities.append(kind)
    if text.strip():
        modalities.append("text")
    require(modalities, "empty request")
    prompt = "<|im_start|>user\n" + "<__media__>" * len(media) + text + "<|im_end|>\n<|im_start|>assistant\n"
    return dict(prompt=prompt, media=media, modalities=modalities, limit=limit, task="custom")


def plan(cases, names, warmups, passes, max_frames):
    require(0 <= warmups <= 5 and 1 <= passes <= 30 and 1 <= max_frames <= 600, "invalid benchmark counts")
    require(names and len(names) == len(set(names)) and set(names) <= set(cases), "unknown or duplicate case")
    result = []
    for name in names:
        for i in range(warmups + passes):
            result.append(
                dict(
                    cases[name],
                    name=name,
                    run=f"{len(result):03d}-{name}",
                    warmup=i < warmups,
                    pass_id=i - warmups + 1,
                    max_frames=max_frames,
                )
            )
    return result


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def report(folder, rows):
    save(folder / "rows.json", rows)
    stats = summary(rows)
    save(folder / "summary.json", stats)
    if rows and "batch_calls" in rows[0]:
        print_summary(stats)
    flat = []
    for row in rows:
        item = {k: v for k, v in row.items() if k != "system"}
        for name in (
            "cpu_pct",
            "npu_pct",
            "core0_pct",
            "core1_pct",
            "core2_pct",
            "core3_pct",
            "hottest_C",
            "linux_used_GiB",
            "cmm_used_GiB",
            "power_W",
        ):
            for col in ("avg", "peak", "n"):
                item[name + "_" + col] = (
                    row.get("system", {}).get(name, {}).get(col, 0 if col == "n" else "N/A")
                )
        flat.append(item)
    with (folder / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=flat[0])
        writer.writeheader()
        writer.writerows(flat)
    print("Measured medians in ms. RTF includes the real output duration. Warmups excluded.")
    print(
        "case            n     TTFT     PCM1   signal   done    RTF speechRTF stalls@160    CPU avg/peak   NPU avg/peak"
    )
    for key, s in stats.items():

        def usage(k):
            u = s["system"].get(k)
            return f"{u['avg']:.1f}/{u['peak']:.1f}" if u else "N/A"

        sig = "N/A" if s["first_signal_ms"] is None else f"{s['first_signal_ms']:.1f}"
        print(
            f"{key:14} {s['n']:2d} {s['ttft_ms']:8.1f} {s['first_pcm_ms']:8.1f} {sig:>8} {s['done_ms']:7.0f} "
            f"{s['end_to_end_rtf']:6.2f} {s['synthesis_rtf']:9.2f} {s['play160_stalls']:10g} "
            f"{usage('cpu_pct'):>15} {usage('npu_pct'):>14}"
        )
    print(
        "CPU and NPU are system-wide percentages. Per-core, CMM, Linux memory and temperature are in metrics.csv. Power N/A."
    )


def seal(folder):
    with (folder / "SHA256SUMS").open("w") as dest:
        for path in sorted(folder.iterdir()):
            if path.name == "SHA256SUMS" or not path.is_file():
                continue
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for data in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(data)
            dest.write(digest.hexdigest() + "  " + path.name + "\n")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=folder, check=True)


def execute(base, requests, accelerated=False, host=None):
    mode = "host-cpu" if host else "ax8860"
    env = dict(
        os.environ,
        HOME=str(base),
        TMPDIR=str(base),
        LLAMA_MTMD_MEDIA_IN_BATCH="1",
        LLAMA_MTMD_EMBED_CACHE_MIB="0",
        LLAMA_MTMD_IMAGE_CACHE="0",
        MTMD_OMNI_IMAGE_FAST="exact",
        MTMD_OMNI_AUDIO_FAST="1",
        OMP_NUM_THREADS="8",
        OMP_WAIT_POLICY="PASSIVE",
    )
    if host:
        program, env["LD_LIBRARY_PATH"] = host
    else:
        program = base / "bin" / ("omni-speech-npu" if accelerated else "omni-speech")
        if not os.access(program, os.X_OK):
            program.chmod(program.stat().st_mode | 0o100)
        env.update(
            GGML_AXERA_KERNEL_DIR=str(base / "kernels"),
            GGML_AXERA_SYNC="1",
            LD_LIBRARY_PATH=f"{base}/speech/lib:{base}/bin:/opt/lib",
        )
        subprocess.run(["sha256sum", "--quiet", "-c", "program.sha256"], cwd=base, check=True)
        check()
    (base / "runs").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="speech-npu-" if accelerated else "speech-", dir=base / "runs"))
    print("Results", folder, flush=True)
    save(folder / "plan.json", requests)
    save(folder / "engine.json", dict(mode=mode, accelerated=accelerated))
    stop = threading.Event()
    samples = []
    thread = threading.Thread(target=collect, args=(stop, samples, not host))
    rows = []
    thread.start()
    try:
        with (folder / "stdout.log").open("wb") as log, (folder / "stderr.log").open("wb") as err:
            with subprocess.Popen(
                [program, "--guard", folder / "plan.json", folder],
                cwd=base / "speech",
                env=env,
                stdout=subprocess.PIPE,
                stdin=subprocess.PIPE,
                stderr=err,
            ) as proc:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if not line.startswith(b"{"):
                        continue
                    evt = json.loads(line)
                    print(line.decode().strip(), flush=True)
                    if evt["event"] != "done":
                        continue
                    idx = len(rows)
                    spec = requests[idx]
                    require(spec["run"] == evt["run"], "out of order completion")
                    data = json.loads((folder / (evt["run"] + ".json")).read_text())
                    require(data["input"] == spec, "request mismatch")
                    row = validate(data, folder, mode)
                    row["accelerated"] = accelerated
                    require(("wave_packets" in data["speech"]) == accelerated, "unexpected speech engine")
                    if accelerated:
                        row.update(expand(data["speech"]))
                        row.update(live_metrics(data, folder, base / "speech"))
                    elif not host:
                        check_reference(data, folder, base / "speech")
                    require(row["first_signal_ms"] is not None, "no significant signal, stopping")
                    begin = data["monotonic_s"]
                    row["system"] = samples_for(list(samples), begin, begin + row["done_ms"] / 1000)
                    rows.append(row)
                    print(data["thinker"]["answer"], flush=True)
                    print("Text", folder / (spec["run"] + ".txt"), flush=True)
                    print("WAV", folder / (spec["run"] + ".wav"), flush=True)
                    if row["text_stop"] == "limit" or row["speech_stop"] != "eos":
                        print(
                            "Output reached a configured limit",
                            row["text_stop"],
                            row["speech_stop"],
                            flush=True,
                        )
                    err.flush()
                    diagnostics = (folder / "stderr.log").read_text(errors="replace").lower()
                    require(
                        not any(
                            k in diagnostics
                            for k in (
                                "npu_task_status",
                                "sdk status",
                                "timed out",
                                "device error",
                                "run failed",
                                "run_sync failed",
                            )
                        ),
                        "device error logged",
                    )
                    # The next request starts only after the preceding one has been validated.
                    proc.stdin.write(b"next\n")
                    proc.stdin.flush()
                status = proc.wait()
        require(
            status == 0 and len(rows) == len(requests),
            f"inference stopped ({status}), see {folder}/stderr.log",
        )
    finally:
        stop.set()
        thread.join()
        save(folder / "samples.json", samples)
        if rows:
            report(folder, rows)
        seal(folder)
    if not host:
        time.sleep(2)
        check()
    return folder


def main():
    parser = argparse.ArgumentParser(
        description="Generate one text answer and a 24 kHz mono WAV.", allow_abbrev=False
    )
    parser.add_argument("-a", "--audio", type=Path, action="append", help="one input recording")
    parser.add_argument("-i", "--image", type=Path, action="append", help="one input image")
    parser.add_argument(
        "--accelerated", action="store_true", help="experimental batched Talker and NPU Code2Wav"
    )
    parser.add_argument("--frames", type=int, default=600, help="maximum acoustic frames, 1 to 600")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the request plan, without opening the device"
    )
    parser.add_argument(
        "--bench", action="store_true", help="run named speech examples instead of a custom prompt"
    )
    parser.add_argument("--passes", type=int, help="measured passes per benchmark case, default 1")
    parser.add_argument("--warmups", type=int, help="warmups per benchmark case, default 0")
    parser.add_argument(
        "items",
        nargs="*",
        metavar="ARG",
        help="[QUESTION] [2..512 tokens, default 64] or case names with --bench",
    )
    args = parser.parse_intermixed_args()
    if args.accelerated:
        print(
            "Warning: experimental NPU speech. The strict FP32 routing comparison remains open.",
            file=sys.stderr,
        )
    if args.bench:
        require(not args.audio and not args.image, "--bench takes case names only")
        cases = json.loads((ROOT / "speech/cases.json").read_text())
        names = args.items or ["short"]
        # The native engine runs in speech/, while the fixed media are shared with text.
        for spec in cases.values():
            spec["media"] = [str(ROOT / p) for p in spec["media"]]
        requests = plan(
            cases,
            names,
            0 if args.warmups is None else args.warmups,
            1 if args.passes is None else args.passes,
            args.frames,
        )
    else:
        require(args.passes is None and args.warmups is None, "--passes and --warmups require --bench")
        require(len(args.items) <= 2, "expected [QUESTION] [MAX_TOKENS]")
        require(
            len(args.audio or []) <= 1 and len(args.image or []) <= 1,
            "use one audio file and one image at most",
        )
        query = args.items[0] if args.items else ""
        limit = int(args.items[1]) if len(args.items) == 2 else 64
        spec = custom(
            query, args.audio[0] if args.audio else None, args.image[0] if args.image else None, limit
        )
        requests = plan({"custom": spec}, ["custom"], 0, 1, args.frames)
    if args.dry_run:
        print(json.dumps(requests, ensure_ascii=False, indent=2))
        return
    execute(ROOT, requests, args.accelerated)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print("Speech stopped:", e, file=sys.stderr)
        raise SystemExit(1)
