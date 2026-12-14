#!/usr/bin/env python3
"""Compare matched block-selection dumps.

The two inputs:
- Python's, from ``selection_dump_ref.py``;
- the port's, from ``MTPLX_QWEN4_QSA_SELECTION_DUMP``.

    "$PY" rust/tools/parity/compare_selection.py <python-dir> <rust-dir> [--json out.json]

How calls are matched: each side's ``sel_*.safetensors`` files are read in
call order and keyed by ``(run, start, total, call)``.
- A run begins wherever a chunk's start falls below the previous call's: the
  next prompt.
- ``call`` counts the attention layers of one chunk.

What it measures, for each call both sides made:
- the rows whose selected blocks are identical, comparing the valid slots as
  a set, so slot order and padding do not count;
- each row's overlap, ``|A ∩ B| / max(|A|, |B|)``.

It prints one line per chunk and a total. It also lists the calls only one
side made: there the two sides' sparse-lane gates disagreed.

Needs mlx and numpy: the runtime venv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

Key = tuple[int, int, int, int]


def calls(directory: Path) -> dict[Key, Path]:
    """Each file of ``directory`` under its ``(run, start, total, call)``."""

    keyed: dict[Key, Path] = {}
    run, previous_start, previous_chunk, call = 0, None, None, 0
    for path in sorted(directory.glob("sel_*.safetensors")):
        _, metadata = mx.load(str(path), return_metadata=True)
        start, total = int(metadata["start"]), int(metadata["total"])
        if previous_start is not None and start < previous_start:
            run += 1
        chunk = (run, start, total)
        call = call + 1 if chunk == previous_chunk else 0
        previous_start, previous_chunk = start, chunk
        keyed[(run, start, total, call)] = path
    return keyed


def membership(path: Path, blocks: int) -> np.ndarray:
    """``[rows, blocks]``: which blocks each row selected (its valid slots)."""

    arrays = mx.load(str(path))
    ids = np.array(arrays["ids"]).astype(np.int64)
    valid = np.array(arrays["valid"]).astype(bool)
    selected = np.zeros((ids.shape[0], max(blocks, int(ids.max(initial=0)) + 1)), dtype=bool)
    rows, slots = np.nonzero(valid)
    selected[rows, ids[rows, slots]] = True
    return selected


def compare(python: Path, rust: Path, total: int) -> dict:
    blocks = total // 4
    a, b = membership(python, blocks), membership(rust, blocks)
    if a.shape[0] != b.shape[0]:
        return {"error": f"rows differ: python {a.shape[0]}, rust {b.shape[0]}"}
    width = max(a.shape[1], b.shape[1])
    a = np.pad(a, ((0, 0), (0, width - a.shape[1])))
    b = np.pad(b, ((0, 0), (0, width - b.shape[1])))
    shared = (a & b).sum(1)
    larger = np.maximum(np.maximum(a.sum(1), b.sum(1)), 1)
    overlap = shared / larger
    return {
        "rows": int(a.shape[0]),
        "identical_rows": int((a == b).all(1).sum()),
        "count_mismatches": int((a.sum(1) != b.sum(1)).sum()),
        "overlap_sum": float(overlap.sum()),
        "overlap_min": float(overlap.min(initial=1.0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("python", type=Path)
    parser.add_argument("rust", type=Path)
    parser.add_argument("--json", type=Path, help="write every call's numbers here")
    args = parser.parse_args()

    py, rs = calls(args.python), calls(args.rust)
    matched = sorted(set(py) & set(rs))
    results = {}
    for key in matched:
        results[key] = compare(py[key], rs[key], key[2])

    errors = {key: r["error"] for key, r in results.items() if "error" in r}
    good = {key: r for key, r in results.items() if "error" not in r}
    chunks: dict[tuple[int, int, int], list[dict]] = {}
    for key, result in good.items():
        chunks.setdefault(key[:3], []).append(result)

    print(f"{'run':>3} {'start':>7} {'total':>7} {'calls':>5} {'identical rows':>15} {'mean overlap':>12} {'min overlap':>11}")
    for (run, start, total), rs_list in sorted(chunks.items()):
        rows = sum(r["rows"] for r in rs_list)
        same = sum(r["identical_rows"] for r in rs_list)
        mean = sum(r["overlap_sum"] for r in rs_list) / rows
        low = min(r["overlap_min"] for r in rs_list)
        print(f"{run:>3} {start:>7} {total:>7} {len(rs_list):>5} {same / rows:>14.4%} {mean:>12.6f} {low:>11.6f}")
    if good:
        rows = sum(r["rows"] for r in good.values())
        same = sum(r["identical_rows"] for r in good.values())
        mean = sum(r["overlap_sum"] for r in good.values()) / rows
        low = min(r["overlap_min"] for r in good.values())
        print(f"all: {len(good)} calls, {rows} rows, identical {same / rows:.4%}, mean overlap {mean:.6f}, min overlap {low:.6f}")
    for key, error in errors.items():
        print(f"call {key}: {error}")
    only_py, only_rs = sorted(set(py) - set(rs)), sorted(set(rs) - set(py))
    if only_py or only_rs:
        print(f"calls only Python made: {len(only_py)} {only_py[:8]}")
        print(f"calls only the port made: {len(only_rs)} {only_rs[:8]}")

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "calls": [{"run": k[0], "start": k[1], "total": k[2], "call": k[3], **r} for k, r in results.items()],
                    "only_python": [list(k) for k in only_py],
                    "only_rust": [list(k) for k in only_rs],
                },
                indent=1,
            )
            + "\n"
        )
    return 0 if good else 2


if __name__ == "__main__":
    raise SystemExit(main())
