"""Board-side validation for an M18 batched Talker. Standard library only."""

import math

WIDTHS = (128, 512, 1024, 2048)


def dimensions(n):
    if type(n) is not int or not 0 < n < 2048:
        raise ValueError("bad Talker prefix length")
    tiles = (n + 63) // 64
    counts = [0] * len(WIDTHS)
    for end in range(64, tiles * 64 + 1, 64):
        counts[next(i for i, width in enumerate(WIDTHS) if end <= width)] += 1
    return tiles, counts


def expand(speech):
    n = speech["prefix"]
    tiles, counts = dimensions(n)
    info = speech["batch_prefill"]
    if info["version"] != 1 or info["scratch_bytes"] <= 0:
        raise ValueError("M18 geometry missing")
    stages = info["stages"]
    expected = {key: 20 * tiles for key in ("qkv", "post", "combine")}
    expected.update({"attention" + str(w): 20 * c for w, c in zip(WIDTHS, counts)})
    expected["head"] = 1
    expert = stages["expert"]["calls"]
    if not 20 * ((6 * n + 127) // 128) <= expert <= 20 * ((6 * n + 128 * 31 + 127) // 128):
        raise ValueError("expert count outside schedule bounds")
    expected["expert"] = expert
    if set(stages) != set(expected) or info["graph_calls"] != sum(expected.values()):
        raise ValueError("inconsistent Talker graph count")
    result = dict(
        batch_calls=info["graph_calls"],
        batch_expert_calls=expert,
        batch_scratch_bytes=info["scratch_bytes"],
        batch_attention_ms=0.0,
    )
    graph_ms = 0.0
    for name, count in expected.items():
        row = stages[name]
        duration = row["ms"]
        if (
            type(row["calls"]) is not int
            or row["calls"] != count
            or not math.isfinite(duration)
            or duration < 0
            or (duration > 0) != (count > 0)
        ):
            raise ValueError("bad M18 stage counters for " + name)
        result["batch_" + name + "_ms"] = duration
        if name.startswith("attention"):
            result["batch_attention_ms"] += duration
        graph_ms += duration
    result["batch_graph_ms"] = graph_ms
    occupied = graph_ms
    for key in ("upload_ms", "schedule_ms", "kv_copy_ms"):
        value = info[key]
        if not math.isfinite(value) or value < 0:
            raise ValueError("bad M18 host time for " + key)
        result["batch_" + key] = value
        occupied += value
    remainder = speech["prefill_ms"] - occupied
    if not math.isfinite(remainder) or remainder < 0:
        raise ValueError("M18 accounted time exceeds prefix time")
    result["batch_remaining_ms"] = remainder
    return result


def print_summary(stats):
    print("Talker prefill medians in ms, excluding interleaved Thinker work and reset")
    print(
        "case           rows   calls    total      QKV     attn     post   expert  combine    route   KVcopy"
    )
    for key, s in stats.items():
        stages = ("qkv", "attention", "post", "expert", "combine", "schedule", "kv_copy")
        print(
            f"{key:14} {s['talker_rows']:4g} {s['batch_calls']:7g} {s['talker_prefill_ms']:8.2f} "
            + " ".join(f"{s['batch_' + k + '_ms']:8.2f}" for k in stages)
        )
