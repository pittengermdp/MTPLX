"""Print the results JSON files as Markdown tables, one table per (file, op).

    python3 summarize.py results/MP-M2-*.json            # every op
    python3 summarize.py results/*decode-step* --op decode_step

Timings show min and p25 in microseconds (or ms past 10 000 us). Nested
per-output dicts and long lists are dropped; this is for reading, not analysis.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict


def fmt(v):
    if isinstance(v, float):
        if v == 0:
            return "0"
        if abs(v) >= 1000 or abs(v) < 1e-3:
            return f"{v:.3g}"
        return f"{v:.4g}"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def fmt_us(us):
    if us is None:
        return ""
    return f"{us / 1000:.2f} ms" if us >= 10_000 else f"{us:.1f} us"


def table(rows):
    cols: OrderedDict[str, None] = OrderedDict()
    for r in rows:
        for k, v in r.items():
            if k in ("op", "timing") or isinstance(v, (dict, list)):
                continue
            cols[k] = None
    has_t = any(r.get("timing") for r in rows)
    head = list(cols) + (["min", "p25"] if has_t else [])
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [fmt(r.get(k, "")) for k in cols]
        if has_t:
            t = r.get("timing") or {}
            cells += [fmt_us(t.get("min_us")), fmt_us(t.get("p25_us"))]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--op", action="append", help="only these ops")
    args = p.parse_args()
    for f in args.files:
        d = json.load(open(f))
        meta = d.get("meta", {})
        print(f"\n### {f}\n")
        print(f"{meta.get('device')} {meta.get('architecture')}, MLX {meta.get('mlx')}, "
              f"{meta.get('date')}, {meta.get('engine_note', '')}\n")
        by_op: OrderedDict[str, list] = OrderedDict()
        for r in d["rows"]:
            by_op.setdefault(r["op"], []).append(r)
        for op, rows in by_op.items():
            if args.op and op not in args.op:
                continue
            print(f"**{op}**\n")
            print(table(rows))
            print()


if __name__ == "__main__":
    main()
