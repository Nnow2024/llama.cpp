"""Validate single-clock outputs and derive listener-visible metrics using only Python stdlib."""

from array import array
from collections import defaultdict
import hashlib
import math
import statistics
import wave


def require(ok, message):
    if not ok:
        raise ValueError(message)


def samples_per(n):
    if n == 0:
        return 0
    count = 4 * n
    for stride in (8, 5, 4, 3):
        count = (count - 1) * stride
    return count


def queue_report(chunks, buffer_ms):
    """Virtual 24 kHz output queue, started after the requested buffer or at the tail."""
    require(chunks and buffer_ms >= 0, "empty playback")
    start = finish = None
    buffered = 0.0
    last = -1.0
    stalls = []
    for i, block in enumerate(chunks):
        ready = block["ready_ms"]
        require(
            ready >= max(0, last) and block["samples"] > 0 and math.isfinite(ready), "invalid playback order"
        )
        last = ready
        dt = block["samples"] / 24.0
        if start is None:
            buffered += dt
            if buffered >= buffer_ms or i + 1 == len(chunks):
                start = ready
                finish = start + buffered
        else:
            if ready - finish > 1e-6:
                stalls.append(ready - finish)
            finish = max(finish, ready) + dt
    return dict(
        buffer_ms=buffer_ms,
        start_ms=start,
        finish_ms=finish,
        stalls=len(stalls),
        stall_ms=sum(stalls),
        max_stall_ms=max(stalls, default=0.0),
    )


def summarize_system(windows):
    result = {}
    for key in sorted({k for row in windows for k in row}):
        valid = [row[key] for row in windows if key in row and row[key]["n"] > 0]
        duration = sum(p["seconds"] for p in valid)
        if duration:
            result[key] = dict(
                avg=sum(p["avg"] * p["seconds"] for p in valid) / duration,
                peak=max(p["peak"] for p in valid),
                n=sum(p["n"] for p in valid),
                seconds=duration,
            )
    return result


def validate(d, root, mode):
    require(d["version"] == 1 and d["mode"] == mode and mode in ("ax8860", "host-cpu"), "measurement origin")
    t, s, spec = d["thinker"], d["speech"], d["input"]
    name = d["run"]
    require(
        name == spec["run"]
        and d["case"] == spec["name"]
        and name
        and all(c.isalnum() or c in "-_" for c in name),
        "run name",
    )
    require(
        t["input_rows"] == sum(chunk["rows"] for chunk in t["chunks"])
        and t["media_rows"] == len(t["media_positions"]) == sum(c["rows"] for c in t["chunks"] if c["type"]),
        "media capture incomplete",
    )
    require(
        t["answer"] and t["answer"] == (root / (name + ".txt")).read_bytes().decode("utf8", "replace"),
        "text stream",
    )
    require(
        t["stop"] in ("eog", "limit")
        and len(t["tokens"]) == len(t["token_ready_ms"]) >= 2
        and t["token_ready_ms"] == sorted(t["token_ready_ms"])
        and 0 < t["ttft_ms"] == t["token_ready_ms"][0]
        and t["text_done_ms"] == t["token_ready_ms"][-1] <= d["done_ms"],
        "token events",
    )
    require(
        (t["stop"] == "limit" and len(t["tokens"]) == spec["limit"])
        or (t["stop"] == "eog" and t["tokens"][-1] in (151643, 151645)),
        "text termination",
    )
    n = s["frames"]
    ready = s["frame_ready_ms"]
    require(
        0 < n == len(s["codes"]) == len(ready) == len(s["frame_times"])
        and s["prefix"] == t["input_rows"] + 6
        and s["prefix"] + n <= 2048
        and s["budget"] == min(2048 - s["prefix"], spec["max_frames"]),
        "acoustic length",
    )
    require(
        all(len(c) == 16 and all(type(x) is int and 0 <= x < 2048 for x in c) for c in s["codes"]),
        "acoustic IDs",
    )
    require(
        s["stop"] in ("eos", "limit", "context")
        and (
            (s["stop"] == "eos" and s["last_semantic"] == 2150) or (s["stop"] != "eos" and n == s["budget"])
        ),
        "speech termination",
    )
    require(
        t["ttft_ms"] <= s["start_ms"] <= t["token_ready_ms"][1]
        and s["start_ms"]
        <= s["conditioning_done_ms"]
        <= s["prefill_done_ms"]
        <= s["first_frame_ms"]
        == ready[0]
        and ready == sorted(ready)
        and ready[-1] <= s["generation_end_ms"] <= d["done_ms"],
        "pipeline timeline",
    )
    for i, (a, f) in enumerate(zip(ready, s["frame_times"])):
        require(
            a <= f["done_ms"] <= (ready[i + 1] if i + 1 < n else s["generation_end_ms"])
            and min(f["semantic_ms"], f["predictor_ms"], f["talker_ms"]) >= 0,
            "acoustic timeline",
        )
    chunks = s["chunks"]
    require(
        chunks
        and s["first_pcm_ms"] == chunks[0]["ready_ms"]
        and s["last_pcm_ms"] == chunks[-1]["ready_ms"] <= d["done_ms"],
        "PCM timing",
    )
    pcm = (root / (name + ".pcm")).read_bytes()
    require(
        s["sample_rate"] == 24000
        and len(pcm) == 2 * s["samples"] == 2 * samples_per(n)
        and math.isclose(s["duration_s"], s["samples"] / 24000),
        "PCM duration",
    )
    with wave.open(str(root / (name + ".wav")), "rb") as f:
        require(
            f.getnchannels() == 1
            and f.getframerate() == 24000
            and f.getsampwidth() == 2
            and f.readframes(f.getnframes()) == pcm,
            "WAV mismatch",
        )
    samples = array("h", pcm)
    current = 0
    for i, block in enumerate(chunks):
        end = block["end_frame"]
        require(
            block["start_frame"] == current
            and end == min(current + (8 if i else 2), n)
            and block["samples"] == samples_per(end) - samples_per(current)
            and ready[end - 1] <= block["ready_ms"]
            and block["codec_and_sink_ms"] > 0,
            "PCM block continuity",
        )
        activation = max(map(abs, samples[samples_per(current) : samples_per(end)]))
        # Rounding to signed PCM16 can map samples just below or above -60 dBFS to 33.
        if s["first_signal_ms"] is None or s["first_signal_ms"] > block["ready_ms"]:
            require(activation <= 33, "missing audible block")
        if s["first_signal_ms"] == block["ready_ms"]:
            require(activation >= 33, "incorrect first audible block")
        current = end
    require(
        current == n
        and (s["first_signal_ms"] is None or s["first_signal_ms"] in [c["ready_ms"] for c in chunks]),
        "signal timing",
    )
    require(0 <= s["rms"] <= s["peak"] <= 1 and 0 <= s["clipped_fraction"] <= 1, "waveform range")
    require(
        math.isclose(s["end_to_end_rtf"], d["done_ms"] / 1000 / s["duration_s"])
        and math.isclose(s["synthesis_rtf"], (d["done_ms"] - s["start_ms"]) / 1000 / s["duration_s"]),
        "RTF mismatch",
    )
    times = [c["ready_ms"] for c in chunks]
    row = dict(
        mode=mode,
        case=d["case"],
        run=name,
        warmup=spec.get("warmup", False),
        pass_id=spec.get("pass_id", 0),
        text_stop=t["stop"],
        speech_stop=s["stop"],
        input_rows=t["input_rows"],
        media_rows=t["media_rows"],
        text_tokens=len(t["tokens"]) - int(t["stop"] == "eog"),
        startup_ms=d["startup_ms"],
        done_ms=d["done_ms"],
        talker_prefill_ms=s["prefill_ms"],
        talker_rows=s["prefix"],
        max_ready_gap_ms=max((b - a for a, b in zip(times, times[1:])), default=0.0),
        acoustic_ms_per_frame=(s["generation_end_ms"] - s["prefill_done_ms"]) / n,
        pcm_sha256=hashlib.sha256(pcm).hexdigest(),
    )
    for k in (
        "bitmap_ms",
        "tokenize_ms",
        "audio_ms",
        "image_ms",
        "prefill_ms",
        "ttft_ms",
        "decode_ms",
        "decode_tps",
        "text_done_ms",
    ):
        row[k] = t[k]
    for k in (
        "conditioning_ms",
        "interleaved_text_ms",
        "first_frame_ms",
        "first_pcm_ms",
        "first_signal_ms",
        "last_pcm_ms",
        "codec_and_sink_ms",
        "frames",
        "samples",
        "duration_s",
        "peak",
        "rms",
        "clipped_fraction",
        "synthesis_rtf",
        "end_to_end_rtf",
    ):
        row[k] = s[k]
    for target in (0, 160, 320):
        for key, value in queue_report(chunks, target).items():
            if key != "buffer_ms":
                row[f"play{target}_{key}"] = value
    return row


def summary(rows):
    cases = defaultdict(list)
    for row in rows:
        if not row["warmup"]:
            cases[row["case"]].append(row)
    result = {}
    for case, group in cases.items():
        require(len({v["mode"] for v in group}) == 1, "mixed origins")
        stats = dict(
            n=len(group),
            mode=group[0]["mode"],
            system=summarize_system([v.get("system", {}) for v in group]),
            distinct_pcm=len({v["pcm_sha256"] for v in group}),
            speech_eos=sum(v["speech_stop"] == "eos" for v in group),
            text_eog=sum(v["text_stop"] == "eog" for v in group),
        )
        for k, value in group[0].items():
            if k != "pass_id" and (type(value) in (int, float) or value is None):
                values = [v[k] for v in group if v[k] is not None]
                stats[k] = statistics.median(values) if values else None
        result[case] = stats
    return result
