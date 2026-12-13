"""Watch MP-M5's production engine and keep a record of when it was last busy.

It only reads: production's log, `ps` for the process that listens on production's port,
and the GPU's utilisation. It never connects to the port.

    python3 prod_watch.py --state <dir>

Every 2 s it appends to `<dir>/prod-events.jsonl` each new log line that is not an idle
`pressure_trim` (a request finishing, a shed, a cancel, a session postcommit), and each
interval in which production used more than `--busy-cpu` percent of one core. It rewrites
`<dir>/prod-state.json` with the time of the last such event, so a test run can tell how
long production has been idle: no request, shed or cancel line, and production's CPU at or
under 15%. Idle `pressure_trim` lines are counted but do not reset the idle clock.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

LOG = Path.home() / ".mtplx/logs/launchd-serve-qwen4.out.log"
PORT = 8003
TRIM = re.compile(r'"action": "pressure_trim"')


def production_pid() -> int | None:
    out = subprocess.run(["lsof", "-t", f"-iTCP:{PORT}", "-sTCP:LISTEN"], capture_output=True,
                         text=True, check=False).stdout.split()
    return int(out[0]) if out else None


def cpu_seconds(pid: int) -> float | None:
    """Cumulative CPU time of `pid` (user + system), from ps's TIME column."""
    out = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True,
                         check=False).stdout.strip()
    if not out:
        return None
    parts = out.replace("-", ":").split(":")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def gpu_util() -> int | None:
    out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
                         capture_output=True, text=True, check=False).stdout
    found = re.findall(r'"Device Utilization %"=(\d+)', out)
    return max(map(int, found)) if found else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--busy-cpu", type=float, default=15.0)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    events = (args.state / "prod-events.jsonl").open("a")
    state_path = args.state / "prod-state.json"
    offset = LOG.stat().st_size
    started = time.time()
    state = {"watch_started": started, "last_event": None, "last_event_kind": None,
             "last_trim": None, "trims": 0, "pid": None}
    last_cpu = last_t = None
    busy_before = False
    while True:
        now = time.time()
        pid = production_pid()
        state["pid"] = pid
        size = LOG.stat().st_size
        if size < offset:  # rotated
            offset = 0
        if size > offset:
            with LOG.open("rb") as log:
                log.seek(offset)
                chunk = log.read(size - offset)
            offset = size
            for raw in chunk.decode(errors="replace").splitlines():
                if not raw.strip():
                    continue
                if TRIM.search(raw):
                    state["last_trim"] = now
                    state["trims"] += 1
                    continue
                kind = "line"
                if '"mtplx_openai_generation"' in raw:
                    kind = "request"
                elif "shed" in raw:
                    kind = "shed"
                elif "cancel" in raw:
                    kind = "cancel"
                state["last_event"], state["last_event_kind"] = now, kind
                events.write(json.dumps({"t": now, "kind": kind, "line": raw[:200]}) + "\n")
        cpu = cpu_seconds(pid) if pid else None
        if cpu is not None and last_cpu is not None and now > last_t:
            pct = 100.0 * (cpu - last_cpu) / (now - last_t)
            state["cpu_pct"] = round(pct, 1)
            busy = pct > args.busy_cpu
            # A request keeps production busy; an idle pressure_trim is a blip. So busy
            # counts after two intervals in a row, and not within 6 s of a trim line.
            after_trim = state["last_trim"] is not None and now - state["last_trim"] < 6
            if busy and busy_before and not after_trim:
                state["last_event"], state["last_event_kind"] = now, f"cpu {pct:.0f}%"
                events.write(json.dumps({"t": now, "kind": "cpu", "pct": round(pct, 1)}) + "\n")
            elif busy:
                events.write(json.dumps({"t": now, "kind": "cpu-blip", "pct": round(pct, 1),
                                         "after_trim": after_trim}) + "\n")
            busy_before = busy
        last_cpu, last_t = cpu, now
        state["gpu"] = gpu_util()
        state["updated"] = now
        state_path.with_suffix(".tmp").write_text(json.dumps(state))
        state_path.with_suffix(".tmp").replace(state_path)
        events.flush()
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
