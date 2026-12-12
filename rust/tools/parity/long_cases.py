"""Write long-prompt parity cases (4K, 8K and 22K tokens by default) for QSA.

Each case is one user message: a ledger of numbered records, each pairing a
room (no room twice) with a code, then a question about three rooms spread
through it (one early, one in the middle, one late). Past about 2,051 tokens
the QSA indexers select key blocks, so answering needs them to find the
records. The records are seeded, so every run writes the same cases. With
``--pack`` the ledger is sized with the pack's tokenizer; without it, at 4
characters a token.

    python long_cases.py --out long-cases.json [--pack <pack>] [--tokens 4096 8192 22528]

The file has the schema of cases.json, for reference.py --cases and then
``mtplx-rs parity`` and ``mtplx-rs concurrency --prompts``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Callable

ROOMS = (
    "amber", "basalt", "cedar", "delta", "ember", "fjord", "garnet", "harbor",
    "indigo", "juniper", "kestrel", "lagoon", "marble", "nimbus", "onyx", "prairie",
    "quartz", "russet", "sierra", "tundra", "umber", "vellum", "willow", "zephyr",
)
WORDS = (
    "anchor", "beacon", "cobalt", "drift", "falcon", "glacier", "hollow", "ivory",
    "lantern", "meadow", "nectar", "orchid", "pepper", "quiver", "ripple", "saffron",
    "thistle", "violet", "walnut", "yonder",
)


def _counter(pack: Path | None) -> Callable[[str], int]:
    if pack is not None:
        from tokenizers import Tokenizer

        # The places `load_tokenizer` (mtplx-engine) looks, in its order.
        paths = (pack / "tokenizer.json", pack / "tokenizer-compat" / "tokenizer.json")
        path = next((p for p in paths if p.exists()), paths[0])
        tokenizer = Tokenizer.from_file(str(path))
        return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    return lambda text: len(text) // 4


def _case(tokens: int, count: Callable[[str], int], seed: int) -> dict:
    rng = random.Random(seed)
    lines: list[str] = []
    rooms: list[str] = []
    codes: list[str] = []
    used: set[str] = set()
    question = ""
    while True:
        index = len(lines) + 1
        room = f"{rng.choice(ROOMS)}-{rng.randrange(100, 1000)}"
        if room in used:
            continue
        used.add(room)
        code = f"{rng.choice(WORDS)}-{rng.randrange(1000, 10000)}"
        rooms.append(room)
        codes.append(code)
        lines.append(f"Record {index:05d}: the code for room {room} is {code}.")
        picks = (len(lines) // 10, len(lines) // 2, len(lines) - len(lines) // 10 - 1)
        question = (
            "Above is a ledger of room codes. What are the codes for rooms "
            + ", ".join(rooms[p] for p in picks)
            + "? Answer with the three codes only."
        )
        text = "\n".join(lines) + "\n\n" + question
        if count(text) >= tokens:
            return {
                "name": f"ledger-{tokens}",
                "model": True,
                "messages": [{"role": "user", "content": text}],
                "expected": [codes[p] for p in picks],
            }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192, 22528])
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    count = _counter(args.pack)
    cases = [_case(tokens, count, args.seed + tokens) for tokens in args.tokens]
    args.out.write_text(json.dumps({"cases": cases}, indent=1) + "\n")
    for case in cases:
        print(case["name"], count(case["messages"][0]["content"]), "tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
