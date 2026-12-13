"""Per-step GPU busy time and idle gaps from a Metal System Trace, and the Rust engine
thread's host time per step from a samply profile, over each request `replay_window.py
--trace` sent.

    python3 trace_split.py <trace dir>        # holds metal.trace, requests.jsonl[, samply.json.gz]

For each request it reads the decode window (first token to last) and the prefill window
(sent to first token):
- GPU: the union of the server process's command-buffer intervals (`metal-gpu-intervals`,
  depth 0, matched by the pid in `server.pid`), the idle time left, and the gaps between
  consecutive command buffers by size. Checked on a probe trace (2026-12-12): one row per
  MLX command buffer, `start` and `duration` in ns from the trace's start, which the TOC
  gives to the millisecond.
- Steps: AR has one per token after the first; a speculative mode has one per verify
  round, as the server counted it (`verify_calls`, which both servers report). Gaps of a
  millisecond or more are reported per step: each round's host turn. `round_gaps` (gaps
  of at least `--round-gap-us`) is kept as a diagnostic only; it over-counts rounds.
- Host (samply, Rust only): the `mtplx-engine` thread's samples in the window, each
  weighted by its overlap with the window, classed by the innermost Rust frame: MLX's
  encode and commit (`async_eval`), the rest of a blocking `eval`, or graph build and
  host logic. Waiting on the GPU (`mlx::core::Event::wait`) gets a `:wait` suffix; the
  Metal System Trace's own instrumentation (`__kdebug_trace64`) is `trace_overhead`.
Writes `<dir>/split.json` and prints one line per request.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import datetime
import gzip
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


def export(trace: Path, xpath: str) -> ET.Element:
    xml = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", xpath],
                         capture_output=True, check=True).stdout
    return ET.fromstring(xml)


def trace_start(trace: Path) -> float:
    toc = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc"],
                         capture_output=True, check=True, text=True).stdout
    text = re.search(r"<start-date>([^<]+)</start-date>", toc).group(1)
    return datetime.datetime.fromisoformat(text).timestamp()


def table(trace: Path, schema: str) -> list[dict]:
    root = export(trace, f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]')
    seen: dict[str, dict] = {}

    def value(el):
        if "ref" in el.attrib:
            return seen.get(el.attrib["ref"], {"v": None, "fmt": None})
        out = {"v": (el.text or "").strip() or None, "fmt": el.attrib.get("fmt")}
        if out["v"] is None and len(el):
            out["v"] = [value(child) for child in el]
        if "id" in el.attrib:
            seen[el.attrib["id"]] = out
        return out

    rows = []
    for node in root.iter("node"):
        cols = [c.findtext("mnemonic") for c in node.iter("col")]
        for row in node.iter("row"):
            rows.append(dict(zip(cols, [value(child) for child in row])))
    return rows


def ns(cell) -> int:
    return int(cell["v"]) if cell and isinstance(cell.get("v"), str) else 0


def fmt(cell) -> str:
    return (cell or {}).get("fmt") or ""


def gpu_intervals(trace: Path, process: str) -> list[tuple[int, int]]:
    rows = table(trace, "metal-gpu-intervals")
    out = []
    for r in rows:
        if fmt(r.get("event-depth")) not in ("0", "") and (r.get("event-depth") or {}).get("v") != "0":
            continue
        if process not in fmt(r.get("process")):
            continue
        out.append((ns(r["start"]), ns(r["duration"])))
    return sorted(out)


def window_stats(intervals: list[tuple[int, int]], lo: int, hi: int, round_gap_ns: int) -> dict:
    spans = [(max(s, lo), min(s + d, hi)) for s, d in intervals if s < hi and s + d > lo]
    spans.sort()
    busy, end, gaps = 0, None, []
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for a, b in merged:
        busy += b - a
        if end is not None:
            gaps.append(a - end)
        end = b
    lead = (merged[0][0] - lo) if merged else hi - lo
    tail = (hi - merged[-1][1]) if merged else 0
    buckets = collections.Counter()
    sums = collections.Counter()
    for g in gaps:
        key = ("<20us" if g < 20_000 else "20-150us" if g < 150_000 else
               "150us-1ms" if g < 1_000_000 else ">=1ms")
        buckets[key] += 1
        sums[key] += g
    return {
        "window_ms": round((hi - lo) / 1e6, 3),
        "gpu_busy_ms": round(busy / 1e6, 3),
        "gpu_idle_ms": round((hi - lo - busy) / 1e6, 3),
        "command_buffers": len(spans),
        "gaps": {k: {"n": buckets[k], "ms": round(sums[k] / 1e6, 3)} for k in sorted(buckets)},
        "round_gaps": sum(1 for g in gaps if g >= round_gap_ns),
        "edge_ms": round((lead + tail) / 1e6, 3),
    }


# ------------------------------------------------------------------ samply

# Classed by the innermost Rust frame on the stack (checked on cc06420d's first profile,
# 2026-12-13): MLX's encode and commit run inside `async_eval`; a blocking `eval` (or a read
# that evaluates) encodes what is left and waits for the GPU; any other Rust frame is graph
# build and host logic. The Metal System Trace's own instrumentation (`__kdebug_trace64`)
# is counted apart, so it can be taken off.
RUST = re.compile(r"mtplx|mlx_rs")
CLASSES = (
    ("async_eval", re.compile(r"transforms::async_eval")),
    ("eval", re.compile(r"transforms::eval|Array>::eval|Array>::item|as_slice")),
)
WAIT = re.compile(r"wait|psynch|semaphore|synchronize|waitUntil|cvwait|__ulock|kevent")
# MLX waits for the GPU in `Event::wait`, which ends in an IOSurface call into IOKit, not a
# leaf named for waiting: any stack through it is a wait.
WAITING = re.compile(r"mlx::core::Event::wait|mlx::core::array::wait")
TRACE = re.compile(r"__kdebug_trace")


def samply_split(prof_path: Path, windows: list[tuple[float, float]]) -> list[dict]:
    prof = json.load(gzip.open(prof_path))
    syms_path = prof_path.with_name(prof_path.name.replace(".json.gz", ".json.syms.json"))
    syms = json.load(open(syms_path))
    strings = syms["string_table"]
    tables = {}
    for d in syms["data"]:
        st = sorted(d.get("symbol_table", []), key=lambda e: e["rva"])
        tables[d["debug_name"]] = ([e["rva"] for e in st], st)
    libs = prof["libs"]
    start_ms = prof["meta"]["startTime"]

    def name(thread, frame):
        ft, rt = thread["frameTable"], thread["resourceTable"]
        func = ft["func"][frame]
        res = thread["funcTable"]["resource"][func]
        addr = ft["address"][frame]
        if res is None or res < 0:
            return "?"
        lib = libs[rt["lib"][res]]["name"]
        rvas, st = tables.get(lib, ([], []))
        i = bisect.bisect_right(rvas, addr) - 1
        if i >= 0 and addr < st[i]["rva"] + st[i]["size"]:
            return strings[st[i]["symbol"]]
        return f"{lib}!0x{addr:x}"

    def stacks(th) -> dict:
        stt, cache = th["stackTable"], {}
        for stack in th["samples"]["stack"]:
            if stack is not None and stack not in cache:
                names, s = [], stack
                while s is not None:
                    names.append(name(th, stt["frame"][s]))
                    s = stt["prefix"][s]
                cache[stack] = names
        return cache

    # The engine thread: the server names it `mtplx-engine`; otherwise the thread with most
    # samples inside the model's forward.
    named = [th for th in prof["threads"] if th.get("name") == "mtplx-engine"]
    if named:
        th = named[0]
        cache = stacks(th)
    else:
        best = None
        for cand in prof["threads"]:
            cache = stacks(cand)
            hits = sum(1 for s in cand["samples"]["stack"] if s is not None
                       and any("forward" in n and "mtplx_qwen4" in n for n in cache[s]))
            if best is None or (hits, cand["samples"]["length"]) > best[0]:
                best = ((hits, cand["samples"]["length"]), cand, cache)
        _, th, cache = best
    sm = th["samples"]
    times, t = [], start_ms
    for delta in sm["timeDeltas"]:
        t += delta
        times.append(t)
    out = []
    for lo, hi in windows:
        lo_ms, hi_ms = lo * 1000, hi * 1000
        totals = collections.Counter()
        for k in range(sm["length"]):
            if sm["stack"][k] is None:
                continue
            # A sample stands for the time to the next one, clipped to the window: a sample
            # just before the thread went idle must not carry the idle stretch.
            end = times[k + 1] if k + 1 < len(times) else times[k]
            weight = min(end, hi_ms) - max(times[k], lo_ms)
            if weight <= 0:
                continue
            names = cache.get(sm["stack"][k], [])
            leaf = names[0] if names else ""
            rust = next((n for n in names if RUST.search(n)), None)
            kind = "other" if rust is None else "build"
            for label, pattern in CLASSES:
                if rust is not None and pattern.search(rust):
                    kind = label
                    break
            if TRACE.search(leaf):
                kind = "trace_overhead"
            elif WAIT.search(leaf) or any(WAITING.search(n) for n in names):
                kind = f"{kind}:wait"
            totals[kind] += weight
        out.append({k: round(v, 2) for k, v in totals.most_common()})
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path)
    parser.add_argument("--process", default="")
    parser.add_argument("--round-gap-us", type=float, default=150)
    args = parser.parse_args()
    trace = args.dir / "metal.trace"
    requests = [json.loads(line) for line in open(args.dir / "requests.jsonl")]
    t0 = trace_start(trace)
    # xctrace names a process "python (4833)"; production's Python (keepalive on) shares
    # the name, so match the server's pid as the runner wrote it.
    pid_file = args.dir / "server.pid"
    process = args.process or (f"({pid_file.read_text().strip()})" if pid_file.exists() else
                               "mtplx-rs" if requests[0]["unit"].startswith("rs_") else "python")
    intervals = gpu_intervals(trace, process)
    prof = args.dir / "samply.json.gz"
    host = samply_split(prof, [(r["t_first"], r["t_last"]) for r in requests]) if prof.exists() else None
    out = []
    for i, r in enumerate(requests):
        rec = {k: r[k] for k in ("unit", "prompt", "mode", "prompt_tokens", "completion_tokens",
                                 "ttft_s", "decode_ms_per_token", "acceptance")}
        rec["native_round_pct"] = r["stats"].get("native_round_pct")
        lo = int((r["t_first"] - t0) * 1e9)
        hi = int((r["t_last"] - t0) * 1e9)
        rec["decode"] = window_stats(intervals, lo, hi, int(args.round_gap_us * 1000))
        rec["prefill"] = window_stats(intervals, int((r["t_sent"] - t0) * 1e9), lo,
                                      int(args.round_gap_us * 1000))
        # A step is a verify round as the server counted it (both servers report
        # `verify_calls`), or one token after the first in AR. Gaps of a millisecond or more
        # are each round's host turn: read the result, build and encode the next round.
        other = r.get("stats_other") or {}
        calls = (other.get("speculation") or {}).get("verify_calls", other.get("verify_calls"))
        steps = r["completion_tokens"] - 1 if r["mode"] == "ar" else calls
        rec["steps"] = steps
        if steps:
            big = rec["decode"]["gaps"].get(">=1ms", {"n": 0, "ms": 0})
            rec["per_step_ms"] = {
                "step": round(rec["decode"]["window_ms"] / steps, 3),
                "gpu_busy": round(rec["decode"]["gpu_busy_ms"] / steps, 3),
                "gpu_idle": round(rec["decode"]["gpu_idle_ms"] / steps, 3),
                "gaps_ge_1ms": round(big["ms"] / steps, 3),
                "gaps_ge_1ms_per_step": round(big["n"] / steps, 2),
                "command_buffers": round(rec["decode"]["command_buffers"] / steps, 1),
            }
            if host:
                rec["host_per_step_ms"] = {k: round(v / steps, 3) for k, v in host[i].items()}
        out.append(rec)
        print(json.dumps(rec))
    (args.dir / "split.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
