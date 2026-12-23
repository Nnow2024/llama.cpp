"""Read-only AX8860 preflight. Never terminate another task or try to reset a device."""

from pathlib import Path
import re
import subprocess


def check(proc=Path("/proc/ax_proc"), devices=Path("/dev/axdev")):
    (top,) = proc.glob("*/top")
    node = devices / ("ax_" + top.parent.name)
    version = (top.parent / "version").read_text()
    if (
        "AX8860" not in version
        or "4 core(s)" not in version
        or (top.parent / "enable").read_text().strip() != "1"
    ):
        raise RuntimeError("expected enabled four-core AX8860")
    if not node.is_char_device():
        raise RuntimeError("missing engine node")
    state = subprocess.run(["fuser", str(node)], capture_output=True)
    if state.returncode != 1 or state.stdout.strip() or state.stderr.strip():
        raise RuntimeError("NPU in use or unavailable")
    rows = [r.split() for r in top.read_text().splitlines()[1:]]
    if len(rows) != 8 or any(len(row) < 6 or row[5] != "0%" for row in rows):
        raise RuntimeError("NPU is not idle")
    match = re.search(r"remain=(\d+)KB", (proc / "mem_cmm_info").read_text())
    # Keep the free-memory thresholds used for the validated Text R1 runs.
    if not match or int(match[1]) < 32 * 1024 * 1024:
        raise RuntimeError("less than 32 GiB free CMM or unknown CMM size")
    available = re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())
    if not available or int(available[1]) < 4 * 1024 * 1024:
        raise RuntimeError("less than 4 GiB of available Linux memory")
    print("idle, free CMM KiB", int(match[1]), flush=True)


if __name__ == "__main__":
    check()
