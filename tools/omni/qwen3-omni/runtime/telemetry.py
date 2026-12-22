"""System-wide AX8860 driver ticks and host resource samples."""

import math
from pathlib import Path
import time


def parse_npu(text):
    rows = [line.split() for line in text.splitlines()[1:] if line.strip()]
    if len(rows) != 8 or any(len(r) != 6 for r in rows):
        raise ValueError("expected 8 virtual cores")
    slots = {(int(c), int(v)): int(u.rstrip("%")) for _, c, v, _, _, u in rows}
    times = {(int(r[3]), int(r[4])) for r in rows}
    if set(slots) != {(i, j) for i in range(4) for j in range(2)} or len(times) != 1:
        raise ValueError("incomplete hardware tick")
    tick, period = times.pop()
    if period <= 0 or any(not 0 <= v <= 100 for v in slots.values()):
        raise ValueError("invalid occupancy")
    cores = [(slots[i, 0] + slots[i, 1]) / 2 for i in range(4)]
    return dict(
        tick=tick,
        period_us=period,
        npu_pct=sum(cores) / 4,
        **{f"core{i}_pct": x for i, x in enumerate(cores)},
    )


def samples_for(rows, start, end):
    result = {}
    metrics = ["cpu_pct", "npu_pct", "hottest_C", "linux_used_GiB", "cmm_used_GiB"] + [
        f"core{i}_pct" for i in range(4)
    ]
    for key in metrics:
        values = []
        for prev, row in zip(rows, rows[1:]):
            if key not in row or row["at"] > end:
                continue
            period = row["period_us"] / 1e6 if key.startswith(("npu", "core")) else 0
            # A new tick began somewhere between the two polls. Exclude any interval
            # that could contain loading, warmup, or the preceding request.
            if prev["at"] - period < start:
                continue
            values.append((row[key], period or row["at"] - prev["at"]))
        if values:
            total = math.fsum(w for _, w in values)
            result[key] = dict(
                avg=math.fsum(v * w for v, w in values) / total,
                peak=max(v for v, _ in values),
                n=len(values),
                seconds=total,
            )
    return result


def cpu_ticks():
    with open("/proc/stat") as f:
        ticks = list(map(int, f.readline().split()[1:9]))
    return sum(ticks), ticks[3] + ticks[4]


def collect(stop, rows, board=True):
    top = next(Path("/proc/ax_proc").glob("*/top")) if board else None
    temps = [
        z / "temp"
        for z in Path("/sys/class/thermal").glob("thermal_zone*")
        if (z / "type").read_text().strip().startswith("thermal_npu")
    ]
    if not board:
        temps = []
    prev = cpu_ticks()
    tick = None
    next_cmm = 0
    while not stop.is_set():
        row = dict(at=time.monotonic())
        current = cpu_ticks()
        total, idle = current[0] - prev[0], current[1] - prev[1]
        if total > 0 and 0 <= idle <= total:
            row["cpu_pct"] = 100 * (total - idle) / total
        prev = current
        try:
            usage = parse_npu(top.read_text()) if board else None
            if usage and usage["tick"] != tick:
                row.update(usage)
                tick = usage["tick"]
        except (OSError, ValueError):
            pass
        try:
            mem = {
                line.split(":")[0]: int(line.split()[1])
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line
            }
            row["linux_used_GiB"] = (mem["MemTotal"] - mem["MemAvailable"]) / 2**20
            if temps:
                row["hottest_C"] = max(int(t.read_text()) for t in temps) / 1000
            if board and row["at"] >= next_cmm:
                next_cmm = row["at"] + 1
                footer = Path("/proc/ax_proc/mem_cmm_info").read_text().partition("---CMM_USE_INFO:")[2]
                row["cmm_used_GiB"] = int(footer.partition(",used=")[2].partition("KB")[0]) / 2**20
        except (OSError, ValueError, KeyError):
            pass
        rows.append(row)
        stop.wait(0.1)
