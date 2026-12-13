#!/usr/bin/env python3
"""Record the stock graph's answers to the live check's prompts.

The Python server's recordings (`fixtures/python`) were made on the server's own
route (`prefill_route: "contiguous_dense_decode"`, the MTP head loaded), whose
bfloat16 rounding differs from the stock graph that `rust/tools/parity/reference.py`
runs and that the Rust port matches exactly (phase 2). `check_live.py` accepts a
text or a first-token logprob row that equals either the server's recording or
the stock graph's, which this script records in two steps:

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    "$PY" -I rust/tools/contract/stock_reference.py cases --pack "$P" --out "$O/cases.json"
    ( set -a; . rust/tools/parity/stock.env; set +a
      PYTHONPATH=$PWD "$PY" rust/tools/parity/reference.py --pack "$P" \\
          --cases "$O/cases.json" --out "$O/py-stock.json" --max-tokens 256 --trace )
    "$PY" -I rust/tools/contract/stock_reference.py condense --pack "$P" \\
        --reference "$O/py-stock.json" --out rust/tools/contract/stock-reference.json

`cases` writes one case per recording that has prompt ids: a chat-shaped case's
`raw.prompt_ids`, or a completions prompt (ids as sent, or a string encoded
without special tokens, kept only when its length is the recording's
`usage.prompt_tokens`). `condense` keeps, per case, the prompt and output ids, the
text as Python's `/v1/completions` decodes it (special tokens kept, stop ids
dropped), the finish reason and the first step's top-5 ids and logits. The
second step loads the model: run it on MP-M5 under the model-load lock.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parents[2] / "crates/mtplx-server/tests/fixtures/python"


def tokenizer(pack: Path) -> Any:
    from tokenizers import Tokenizer

    for path in (pack / "tokenizer.json", pack / "tokenizer-compat" / "tokenizer.json"):
        if path.is_file():
            return Tokenizer.from_file(str(path))
    raise SystemExit(f"no tokenizer.json under {pack}")


def prompt_ids(fixture: dict[str, Any], tok: Any) -> list[int] | None:
    raw = fixture.get("raw") or {}
    if "prompt_ids" in raw:
        return list(raw["prompt_ids"])
    request = fixture.get("request") or {}
    if request.get("path") != "/v1/completions":
        return None
    prompt = (request.get("body") or {}).get("prompt")
    if isinstance(prompt, list) and prompt and all(isinstance(i, int) for i in prompt):
        return list(prompt)
    if not isinstance(prompt, str):
        return None
    ids = tok.encode(prompt, add_special_tokens=False).ids
    usage = ((fixture.get("response") or {}).get("body") or {}).get("usage") or {}
    return ids if usage.get("prompt_tokens") == len(ids) else None


def cases(args: argparse.Namespace) -> int:
    tok = tokenizer(args.pack)
    out = []
    for path in sorted(args.fixtures.glob("*.json")):
        fixture = json.loads(path.read_text())
        if not isinstance(fixture, dict) or "name" not in fixture or fixture.get("raw_from"):
            continue
        raw = fixture.get("raw") or {}
        asked = ((fixture.get("request") or {}).get("body") or {}).get("logprobs")
        if raw.get("text") is None and asked in (None, False):
            continue
        ids = prompt_ids(fixture, tok)
        if ids is None:
            print(f"skipped {fixture['name']}: no prompt ids")
            continue
        out.append({"name": fixture["name"], "model": True, "prompt_ids": ids})
    args.out.write_text(json.dumps({"cases": out}, indent=1) + "\n")
    print(f"{len(out)} cases written to {args.out}")
    return 0


def condense(args: argparse.Namespace) -> int:
    tok = tokenizer(args.pack)
    document = json.loads(args.reference.read_text())
    stops = set(document.get("stop_token_ids") or [])
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    results = []
    for entry in document["results"]:
        output = [i for i in entry.get("output_ids") or [] if i not in stops]
        trace = entry.get("trace") or []
        results.append(
            {
                "name": entry["name"],
                "prompt_ids": entry["prompt_ids"],
                "output_ids": entry.get("output_ids") or [],
                "text": tok.decode(output, skip_special_tokens=False),
                "finish_reason": entry.get("finish_reason"),
                "first_top": trace[0] if trace else None,
            }
        )
    condensed = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python_commit": commit,
        "pack": args.pack.name,
        "graph": "stock (rust/tools/parity/stock.env), AR, greedy",
        "stop_token_ids": sorted(stops),
        "results": results,
    }
    args.out.write_text(json.dumps(condensed, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(results)} cases condensed into {args.out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("cases", help="write reference.py's case file from the recordings")
    make.add_argument("--pack", required=True, type=Path)
    make.add_argument("--fixtures", type=Path, default=FIXTURES)
    make.add_argument("--out", required=True, type=Path)
    keep = sub.add_parser("condense", help="keep what check_live.py compares")
    keep.add_argument("--pack", required=True, type=Path)
    keep.add_argument("--reference", required=True, type=Path)
    keep.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    return cases(args) if args.command == "cases" else condense(args)


if __name__ == "__main__":
    raise SystemExit(main())
