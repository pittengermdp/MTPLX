"""Line up the verify rounds of two traced speculative runs.

Reads a Python run (``reference.py --trace --mtp-depth N``, which records every trunk
forward as ``forwards``) and a Rust run (``mtplx-rs parity --trace --mtp-depth N``,
which records each emitted token's verify row as ``trace`` and each round's verify
input as ``speculation.verify_inputs``), and prints per case:

* each run against the one-token decode (``--ar``, a traced AR results file): for how
  many tokens it emits the same ids, how many of those rows are bit-equal to the
  one-row forward's, and the largest logit difference over the shared top-5 ids;
* the rounds of the two runs side by side: from the first round whose verify input
  differs, or whose emitted rows differ in any shared top-5 logit, the two inputs and
  the largest difference.

The trunk forwards of a Python run are split into prefill (the rows that cover the
prompt) and verify rounds; a round emits its rows up to and including the first one
whose argmax is not the next draft, as both decoders accept.

Usage::

    python rust/tools/parity/compare_rounds.py --ar py-stock.json \
        --python py-mtp3-trace.json --rust rs-mtp3-trace.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def _cases(path: Path) -> dict[str, dict[str, Any]]:
    results = json.loads(path.read_text())["results"]
    return {r["name"]: r for r in results if r.get("output_ids")}


def _logit(row: Row, token: int) -> float | None:
    ids = row["top_ids"]
    return row["top_logits"][ids.index(token)] if token in ids else None


def _gap(a: Row, b: Row) -> float:
    """Largest logit difference over the ids both top-5 lists hold."""
    shared = [t for t in a["top_ids"] if t in b["top_ids"]]
    if not shared:
        return float("inf")
    return max(abs(_logit(a, t) - _logit(b, t)) for t in shared)  # type: ignore[operator]


def _accepted(drafts: list[int], rows: list[Row]) -> int:
    count = 0
    for draft, row in zip(drafts, rows):
        if row["top_ids"][0] != draft:
            break
        count += 1
    return count


def python_rounds(case: dict[str, Any]) -> tuple[Row, list[tuple[list[int], list[Row]]]]:
    """The prefill's last row and each verify round's input and rows."""
    forwards = case["forwards"]
    covered = index = 0
    while covered < len(case["prompt_ids"]):
        covered += len(forwards[index]["input_ids"])
        index += 1
    first = forwards[index - 1]["rows"][-1]
    return first, [(f["input_ids"], f["rows"]) for f in forwards[index:]]


def python_trace(case: dict[str, Any]) -> list[Row]:
    first, rounds = python_rounds(case)
    trace = [first]
    for ids, rows in rounds:
        trace.extend(rows[: _accepted(ids[1:], rows) + 1])
    return trace[: len(case["output_ids"])]


def against_ar(name: str, case: dict[str, Any], trace: list[Row], ar: dict[str, Any]) -> str:
    ids, ar_ids = case["output_ids"], ar["output_ids"]
    split = next((i for i, (a, b) in enumerate(zip(ar_ids, ids)) if a != b), None)
    shared = split if split is not None else min(len(ar_ids), len(ids))
    gaps = [_gap(ar["trace"][i], trace[i]) for i in range(shared)]
    exact = sum(gap == 0 for gap in gaps)
    worst = max(gaps, default=0.0)
    where = f"parts at token {split}" if split is not None else "never parts"
    return (
        f"  {name}: same ids as one-token for {shared} tokens ({where}); "
        f"rows bit-equal {exact}/{shared}; largest logit gap {worst}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ar", type=Path, required=True, help="traced one-token results")
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--rust", type=Path, required=True)
    args = parser.parse_args()
    ar, py, rs = _cases(args.ar), _cases(args.python), _cases(args.rust)
    for name in py:
        if name not in rs:
            continue
        p, r = py[name], rs[name]
        print(f"== {name}")
        if name in ar and ar[name].get("trace"):
            print(against_ar("python", p, python_trace(p), ar[name]))
            print(against_ar("rust  ", r, r["trace"], ar[name]))
        first, rounds = python_rounds(p)
        rust_inputs = r["speculation"]["verify_inputs"]
        trace = r["trace"]
        print(f"  first token (prefill's last row): logit gap {_gap(first, trace[0])}")
        position = 1
        for number, ((ids, rows), rust_ids) in enumerate(zip(rounds, rust_inputs)):
            emitted = _accepted(rust_ids[1:], trace[position:]) + 1
            gaps = [
                _gap(rows[j], trace[position + j])
                for j in range(min(emitted, len(rows)))
                if position + j < len(trace)
            ]
            worst = max(gaps, default=0.0)
            if ids != rust_ids or worst > 0:
                print(
                    f"  round {number} at token {position}: inputs "
                    f"{'equal' if ids == rust_ids else 'differ'} "
                    f"(python {ids}, rust {rust_ids}); largest logit gap {worst}"
                )
            if ids != rust_ids:
                break
            position += emitted
        else:
            print(f"  every verify input agrees up to token {position}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
