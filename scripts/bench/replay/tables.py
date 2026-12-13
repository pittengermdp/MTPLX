"""Summarise `replay_window.py`'s results: medians per arm, mode and prompt, and what the
replay buys Python (engine on against off) per workload.

    python3 tables.py <out dir> [<out dir> ...] [--compile-log=<compile-samples.log>]

Reads results.jsonl, notes.jsonl and traces/*/split.json. A request that overlaps a second
in which `compile_sampler.sh` saw a compiler or cargo command is left out (and named on
stderr), so those can be rerun.

Prints a Markdown table per mode and writes `summary.json` into the first directory. A unit
named in `notes.jsonl` with `"drop": true` is left out (a build ran beside it, say).
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

# unit -> arm. The Rust AR arm runs the port's head binary.
ARMS = {
    "py_on_mtp": "py_on", "py_on_block": "py_on", "py_off_mtp": "py_off", "py_off_block": "py_off",
    "py_stock_on_mtp": "py_stock_on", "py_stock_on_block": "py_stock_on",
    "py_stock_off_mtp": "py_stock_off", "py_stock_off_block": "py_stock_off",
    "rs_ar": "rs_head", "rs_head_mtp3": "rs_head", "rs_head_block8": "rs_head",
    "rs_mtp3": "rs_rowstable", "rs_block8": "rs_rowstable",
}
PROMPTS = ["short"] + [f"long-{n}{s}" for n in (1536, 8192, 22528) for s in ("", "-warm", "-steady")]


def med(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def acceptance(row: dict) -> float | None:
    drafted = row["stats"].get("drafted_tokens")
    accepted = row.get("stats_other", {}).get("accepted_drafts")
    if drafted and accepted is not None:
        return accepted / drafted
    return row.get("acceptance")  # Rust: /health's last_acceptance_rate after the request


def compile_seconds(paths: list[Path]) -> list[float]:
    """Epoch seconds at which `compile_sampler.sh` saw a compiler or cargo command."""
    out = []
    for path in paths:
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    out.append(float(line.split()[0]))
                except (IndexError, ValueError):
                    pass
    return sorted(out)


def overlaps(row: dict, seconds: list[float]) -> bool:
    import bisect
    k = bisect.bisect_left(seconds, row["t_sent"] - 1)
    return k < len(seconds) and seconds[k] <= row["t_last"] + 1


def load(dirs: list[Path], samples: list[Path] | None = None) -> list[dict]:
    seconds = compile_seconds(samples or [])
    rows = []
    for out in dirs:
        dropped = set()
        notes = out / "notes.jsonl"
        if notes.exists():
            for line in notes.read_text().splitlines():
                note = json.loads(line)
                if note.get("drop"):
                    dropped.add((note["unit"], note["round"]))
        for line in (out / "results.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["compile_overlap"] = overlaps(row, seconds)
            if (row["unit"], row["round"]) not in dropped and not row["compile_overlap"]:
                rows.append(row)
            elif row["compile_overlap"]:
                print(f"left out (compile running): {row['unit']} r{row['round']} "
                      f"{row['prompt']} {row['mode']}", file=sys.stderr)
    return rows


def summarise(rows: list[dict]) -> dict:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(ARMS.get(r["unit"], r["unit"]), r["mode"], r["prompt"])].append(r)
    summary: dict = {}
    for (arm, mode, prompt), runs in sorted(groups.items()):
        ms = [r["decode_ms_per_token"] for r in runs]
        summary.setdefault(mode, {}).setdefault(prompt, {})[arm] = {
            "n": len(runs),
            "decode_ms": med(ms),
            "decode_ms_range": [min(ms), max(ms)],
            "ttft_s": med(r["ttft_s"] for r in runs),
            "native_round_pct": med(r["stats"].get("native_round_pct") for r in runs),
            "acceptance": med(acceptance(r) for r in runs),
            "prompt_tokens": med(r["prompt_tokens"] for r in runs),
            "load1": med(r.get("load1") for r in runs),
        }
    for prompts in summary.values():
        for arms in prompts.values():
            on, off = arms.get("py_on"), arms.get("py_off")
            if on and off and on["decode_ms"] and off["decode_ms"]:
                saved = off["decode_ms"] - on["decode_ms"]
                arms["replay_saves"] = {
                    "decode_ms": round(saved, 3),
                    "pct_of_off": round(100 * saved / off["decode_ms"], 1),
                    "ttft_s": round(off["ttft_s"] - on["ttft_s"], 3),
                }
    return summary


def cell(rec: dict | None, key: str = "decode_ms", digits: int = 2) -> str:
    if not rec or rec.get(key) is None:
        return "—"
    value = f"{rec[key]:.{digits}f}"
    if key == "decode_ms" and rec["n"] > 1:
        low, high = rec["decode_ms_range"]
        value += f" ({low:.{digits}f}–{high:.{digits}f})"
    return value


def markdown(summary: dict) -> str:
    lines = []
    for mode, prompts in summary.items():
        lines += [f"\n{mode}: ms/token, median (range); n = runs per arm", "",
                  "| prompt | n | Python, engine on | Python, engine off | replay saves | native % | "
                  "TTFT on / off, s | Rust head | Rust row-stable | acceptance on / off / Rust |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for prompt in sorted(prompts, key=lambda p: PROMPTS.index(p) if p in PROMPTS else 99):
            arms = prompts[prompt]
            on, off, saves = arms.get("py_on"), arms.get("py_off"), arms.get("replay_saves")
            n = max((rec["n"] for k, rec in arms.items() if k != "replay_saves"), default=0)
            saved = f"{saves['decode_ms']:.2f} ({saves['pct_of_off']:.0f}%)" if saves else "—"
            ttft = f"{cell(on, 'ttft_s')} / {cell(off, 'ttft_s')}"
            rust = arms.get("rs_rowstable") or arms.get("rs_head")
            accept = ("—" if mode == "ar" else
                      " / ".join(cell(r, "acceptance") for r in (on, off, rust)))
            lines.append(f"| {prompt} | {n} | {cell(on)} | {cell(off)} | {saved} | "
                         f"{cell(on, 'native_round_pct', 0)} | {ttft} | {cell(arms.get('rs_head'))} | "
                         f"{cell(arms.get('rs_rowstable'))} | {accept} |")
    return "\n".join(lines)


def main() -> int:
    args = sys.argv[1:]
    samples = [Path(a.split("=", 1)[1]) for a in args if a.startswith("--compile-log=")]
    dirs = [Path(a) for a in args if not a.startswith("--")]
    summary = summarise(load(dirs, samples))
    (dirs[0] / "summary.json").write_text(json.dumps(summary, indent=1))
    print(markdown(summary))
    for out in dirs:
        for path in sorted(out.glob("traces/*/split.json")):
            print(f"\n== {path.parent.name}")
            for rec in json.loads(path.read_text()):
                print(json.dumps({k: rec.get(k) for k in ("prompt", "mode", "steps", "per_step_ms",
                                                          "gpu_busy_per_step_ms", "gpu_idle_per_step_ms",
                                                          "host_per_step_ms", "native_round_pct")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
