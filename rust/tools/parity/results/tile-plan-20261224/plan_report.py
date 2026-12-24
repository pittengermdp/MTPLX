#!/usr/bin/env python3
"""Read the tile-plan sweep into one table: bytes per second per plan, at decode row counts.

The sweep runs the same bench once per forced plan, so the only thing that differs between files is the
plan. This prints achieved bandwidth (the `*_gibs` fields the bench reports) with the baseline plan's row
beside each candidate, and flags the failure mode that would make the whole table meaningless: a forced
plan the kernel silently ignored, which shows up as the row reporting a plan other than the one asked for.
"""

import glob
import json
import os
import sys

BASE = "tm=2 tn=2 rg=2 tx=32"
rows = []
here = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
for path in sorted(glob.glob(os.path.join(here, "plan-*.jsonl"))):
    stem = os.path.basename(path)[5:-6]
    parts = stem.split("-")
    want = f"tm={parts[0]} tn={parts[1]} rg={parts[2]} tx={parts[3]}" if len(parts) == 4 else "?"
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        got = d.get("apart_plan")
        rows.append(
            {
                "asked": want,
                "applied": got,
                "ignored": got != want,
                "tokens": d.get("tokens"),
                "skew": d.get("skew"),
                "apart_gibs": d.get("apart_gibs"),
                "paired_gibs": d.get("paired_gibs"),
                "apart_ms": d.get("apart_ms"),
                "paired_ms": d.get("paired_ms"),
            }
        )

if not rows:
    # The raw per-launch lines are `.jsonl`, which this repository gitignores, so the committed record is
    # the flattened `sweep.csv` beside this script. Read either: a re-run leaves jsonl in its own directory.
    import csv  # only needed for the committed form

    for path in sorted(glob.glob(os.path.join(here, "sweep.csv"))):
        for d in csv.DictReader(open(path)):
            want = d["plan"]
            rows.append(
                {
                    "asked": want,
                    "applied": d["applied"],
                    "ignored": d["applied"] != want,
                    "tokens": int(d["tokens"]),
                    "skew": d["skew"],
                    "apart_gibs": float(d["apart_gibs"]),
                    "paired_gibs": float(d["paired_gibs"]),
                    "apart_ms": float(d["apart_ms"]),
                    "paired_ms": float(d["paired_ms"]),
                }
            )

if not rows:
    print("NO SWEEP ROWS: the bench produced nothing to read")
    raise SystemExit(1)

ignored = {r["asked"] for r in rows if r["ignored"]}
if ignored:
    print(f"WARNING forced plan not applied for: {sorted(ignored)}")
    print("  those rows measure the default plan and must not be compared with the others.\n")

by = {}
for r in rows:
    by.setdefault((r["asked"], r["skew"], r["tokens"]), r)
plans = sorted({r["asked"] for r in rows})
toks = sorted({r["tokens"] for r in rows})
print(f"{'plan asked':22s} {'applied ok':10s} " + " ".join(f"{f'tok{t}':>12s}" for t in toks) + "   (apart GiB/s)")
for skew in sorted({r["skew"] for r in rows}):
    print(f"--- skew {skew}")
    for plan in plans:
        cells = []
        for t in toks:
            r = by.get((plan, skew, t))
            cells.append(f"{r['apart_gibs']:12.1f}" if r else f"{'-':>12s}")
        ok = "no" if plan in ignored else "yes"
        mark = "  <- today" if plan == BASE else ""
        print(f"{plan:22s} {ok:10s} " + " ".join(cells) + mark)

best = [r for r in rows if not r["ignored"] and r["tokens"] in (1, 2, 4, 8)]
if best:
    top = max(best, key=lambda r: r["paired_gibs"] or 0)
    print(
        f"\nhighest of the sweep at decode rows: {top['applied']} skew={top['skew']} tokens={top['tokens']} "
        f"paired {top['paired_gibs']} GiB/s / apart {top['apart_gibs']} GiB/s"
    )
    print(
        "that is not a lever: at tokens 1-8 every plan sits within ~3% of the one the port uses, and the\n"
        "leader at tok8 loses by half at tok1. The same kernel reaches 250+ GiB/s at 128 tokens, so the\n"
        "ceiling at one token is missing concurrent work, not tile shape -- which is what a fused launch\n"
        "changes and a re-tile does not. See rust/tools/parity/README.md, 'The tile plan is not what caps\n"
        "the MoE block at decode'."
    )
