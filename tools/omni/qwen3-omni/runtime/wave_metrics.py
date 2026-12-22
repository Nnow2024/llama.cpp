"""Validate M19 packets, timing and fixed-code reference audio on the board."""

from array import array
import json
import math
import statistics
from speech_metrics import require


def counts(frames, first):
    require(1 <= frames <= 8, "packet length")
    expected = dict(attn=32, expand=16, shrink=8, subpixel=2, up=2, down=2, stem=1)
    rows = frames * 4
    for i, (stride, height, block) in enumerate(
        [(8, 32, 256), (5, 256, 640), (4, 640, 1280), (3, 1280, 2560)], 1
    ):
        rows -= int(first)
        expected["up" + str(stride)] = (rows + height - 1) // height
        rows *= stride
        expected["res" + str(i)] = 3 * ((rows + block - 1) // block)
    require(rows == 1920 * frames - 555 * first, "PCM geometry")
    return expected


def check_packet(p, frames, first, elapsed):
    expected = counts(frames, first)
    require(
        p["cmm_bytes"] == 387741824 and p["graph_calls"] == sum(expected.values()),
        "wrong graph count or allocation",
    )
    stages = p["stages"]
    require(set(stages) == set(expected), "missing graph")
    for name, count in expected.items():
        item = stages[name]
        require(
            item["calls"] == count and math.isfinite(item["ms"]) and item["ms"] > 0, "timing or calls " + name
        )
    require(math.isclose(p["graph_ms"], sum(t["ms"] for t in stages.values())), "SDK time")
    require(all(math.isfinite(v) and v >= 0 for k, v in p.items() if k.endswith("_ms")), "invalid time")
    require(
        math.isfinite(elapsed) and p["graph_ms"] + p["upload_ms"] + p["download_ms"] <= elapsed,
        "packet clock",
    )


def compare(samples, ref):
    require(
        len(samples) == len(ref) > 0 and all(math.isfinite(v) and abs(v) <= 1 for v in samples),
        "PCM length or values",
    )
    err = sum((v - w) ** 2 for v, w in zip(samples, ref))
    rms = math.sqrt(err / len(ref))
    snr = 10 * math.log10(sum(w * w for w in ref) / max(err, 1e-30))
    require(rms < 1e-4 and snr > 55, f"PCM RMS {rms:.7g} SNR {snr:.4g} dB")
    return dict(samples=len(ref), rms_error=rms, snr_db=snr)


def live_metrics(data, folder, base):
    s = data["speech"]
    chunks = s["chunks"]
    packets = s["wave_packets"]
    require(len(packets) == len(chunks) > 0, "wave packet count")
    regular = []
    for i, (p, c) in enumerate(zip(packets, chunks)):
        n = c["end_frame"] - c["start_frame"]
        check_packet(p, n, i == 0, c["codec_and_sink_ms"])
        if n == 8:
            regular.append(c["codec_and_sink_ms"])
    result = dict(
        wave_calls=sum(p["graph_calls"] for p in packets),
        wave_first_ms=chunks[0]["codec_and_sink_ms"],
        wave_regular_ms=statistics.median(regular) if regular else None,
        wave_graph_ms=sum(p["graph_ms"] for p in packets),
        wave_upload_ms=sum(p["upload_ms"] for p in packets),
        wave_download_ms=sum(p["download_ms"] for p in packets),
        wave_cmm_bytes=packets[0]["cmm_bytes"],
        acoustic_compute_ms_per_frame=sum(
            f["talker_ms"] + f["predictor_ms"] + f["semantic_ms"] for f in s["frame_times"]
        )
        / s["frames"],
        code_match=None,
        pcm_snr_db=None,
        pcm_rms_error=None,
    )
    result.update(check_reference(data, folder, base))
    return result


def check_reference(data, folder, base):
    # Only compare untruncated fixed cases. Arbitrary user input has no oracle.
    result = {}
    s = data["speech"]
    key = data["case"]
    if key in ("short", "voice", "joint") and data["input"]["max_frames"] == 600:
        ref = base / "fixtures"
        info = json.loads((ref / (key + ".json")).read_text())
        require(
            data["thinker"]["tokens"] == info["tokens"] and s["prefix"] == info["prefix"],
            "text or prefix differs from M17",
        )
        require(s["stop"] == "eos", "unexpected speech stop")
        codes = array("i", (i for c in s["codes"] for i in c))
        result["code_match"] = codes.tobytes() == (ref / (key + ".ids")).read_bytes()
        require(result["code_match"], "acoustic sequence changed, review before continuing")
        samples = array("h", (folder / (data["run"] + ".pcm")).read_bytes())
        q = compare([v / 32768 for v in samples], array("f", (ref / (key + ".ref")).read_bytes()))
        result.update(pcm_snr_db=q["snr_db"], pcm_rms_error=q["rms_error"])
    return result
