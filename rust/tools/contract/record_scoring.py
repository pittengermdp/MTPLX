#!/usr/bin/env python3
"""Record Python's prompt-scoring answers without a model.

Prompt scoring (`/v1/completions` with `echo`, `logprobs` and `max_tokens` 0)
is answered by `_prompt_scoring_response` in `mtplx/server/openai.py`. This
script calls that function directly with a stub server state: the pack's
tokenizer, loaded the way the runtime loads it, and a stand-in for
`score_prompt_with_memory_policy` that returns fixed scores. No model is
loaded and no server runs, so it needs no MP-M5 window.

What it pins: the response body built from given scores (the row rules, the
U+FFFD collisions, code-point offsets, the key order) and the function's two
400s. What it does not: the scores themselves, which the engine's own
real-model test and the live checks cover.

Run it with the MTPLX runtime venv's Python, from the repository root:

    PYTHONPATH=$PWD "$PY" -I rust/tools/contract/record_scoring.py \
        --pack "$P" --out rust/crates/mtplx-server/tests/fixtures/scoring

Each case becomes `<out>/<name>.json`:

- `request`: the `/v1/completions` body that asks for this scoring;
- `scores`: the engine scores the stub returned, in the Rust engine's
  `PromptScores` shape (`rows` of `logprob` and `top` `[id, logprob]` pairs,
  `chunk_rows`, `seconds`);
- `response`: the status and Python's body, or for a 400 the `detail` its
  `HTTPException` carries (the error envelope is pinned by the recorded
  `cmpl-negative-logprobs` case).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

CHUNK_ROWS = 256
SECONDS = 0.042
MODEL_ID = "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"


def f32(value: float) -> np.float32:
    return np.float32(value)


def gpt2_char(byte: int) -> str:
    """GPT-2's bytes_to_unicode: the character a byte-level vocabulary writes."""

    def printable(b: int) -> bool:
        return 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255

    if printable(byte):
        return chr(byte)
    return chr(256 + sum(1 for b in range(byte) if not printable(b)))


class Runtime:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer


class State:
    """The attributes `_prompt_scoring_response` reads or writes."""

    def __init__(self, tokenizer: Any) -> None:
        self.runtime = Runtime(tokenizer)
        self.lock = threading.Lock()
        self.last_request_at = 0.0
        self.requests_completed = 0

    def begin_foreground(self) -> None:
        pass

    def end_foreground(self) -> None:
        pass


def encode(tokenizer: Any, text: str) -> list[int]:
    return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def byte_id(tokenizer: Any, byte: int) -> int:
    token = gpt2_char(byte)
    token_id = tokenizer.convert_tokens_to_ids(token)
    if not isinstance(token_id, int) or tokenizer.decode([token_id]) != "�":
        raise SystemExit(f"byte {byte:#x} has no lone-byte token that decodes to U+FFFD")
    return token_id


def cases(tokenizer: Any) -> list[dict[str, Any]]:
    """Each case: name, prompt ids, top_k, and the stub's per-position rows
    as (actual logprob, [(id, logprob), ...]) or None for a 400 case."""
    hello = encode(tokenizer, "Hello world! How are you today?")
    arith = encode(tokenizer, "2 + 2 = 4")
    multibyte = encode(tokenizer, "naïve café, 日本語 and 🙂 emoji")
    ffd_a, ffd_b = byte_id(tokenizer, 0xF0), byte_id(tokenizer, 0xE6)
    filler = encode(tokenizer, " the")[0]
    comma = encode(tokenizer, ",")[0]

    def rows_for(ids: list[int], top_k: int, seed: int) -> list[tuple[float, list[tuple[int, float]]]]:
        rng = np.random.default_rng(seed)
        rows = []
        for position in range(len(ids) - 1):
            actual = ids[position + 1]
            values = np.sort(rng.uniform(-9.0, -0.05, size=top_k).astype(np.float32))[::-1]
            alternatives = [int(i) for i in rng.choice(50_000, size=top_k, replace=False) + 100]
            top = list(zip(alternatives, (float(v) for v in values)))
            # Alternate the actual token inside the top (at rank 1) and
            # outside it.
            if top_k > 1 and position % 2 == 0:
                top[1] = (actual, top[1][1])
                actual_value = top[1][1]
            else:
                actual_value = float(f32(float(values[-1]) - 1.375 if top_k else -3.3125))
            rows.append((actual_value, top))
        return rows

    collide_prompt = [hello[0], ffd_a, filler, ffd_b]
    collide_rows = [
        # The actual token (ffd_a) is ranked third; ffd_b, ranked first,
        # decodes to the same text, so it keeps the key's place and the
        # actual value is written over it.
        (-2.5, [(ffd_b, -0.5), (comma, -1.25), (ffd_a, -2.5)]),
        (-0.75, [(filler, -0.75), (ffd_a, -1.0), (ffd_b, -1.0)]),
        # The actual token (ffd_b) is outside the top, but ffd_a holds its
        # text, so the actual value is written over ffd_a's in place.
        (-6.0, [(ffd_a, -0.25), (comma, -3.0)]),
    ]
    ties_prompt = arith[:4]
    ties_rows = [
        (-1.0, [(comma, -1.0), (filler, -1.0), (ties_prompt[1], -1.0)]),
        (-2.0, [(filler, -2.0), (comma, -2.0), (ffd_a, -2.0)]),
        (-0.5, [(ties_prompt[3], -0.5), (comma, -0.5), (filler, -0.5)]),
    ]
    long_prompt = (hello * (8193 // len(hello) + 1))[:8193]
    return [
        {"name": "score-one-token", "prompt": hello[:1], "top_k": 5, "rows": []},
        {"name": "score-k0", "prompt": hello, "top_k": 0, "rows": rows_for(hello, 0, 1)},
        {"name": "score-k3", "prompt": arith, "top_k": 3, "rows": rows_for(arith, 3, 2)},
        {"name": "score-k5-text", "prompt": hello, "top_k": 5, "rows": rows_for(hello, 5, 3)},
        {"name": "score-multibyte", "prompt": multibyte, "top_k": 2, "rows": rows_for(multibyte, 2, 4)},
        {"name": "score-collide", "prompt": collide_prompt, "top_k": 3, "rows": collide_rows},
        {"name": "score-ties", "prompt": ties_prompt, "top_k": 3, "rows": ties_rows},
        {"name": "score-k129", "prompt": hello, "top_k": 129, "rows": None},
        {"name": "score-too-long", "prompt": long_prompt, "top_k": 5, "rows": None},
    ]


def record(srv: Any, tokenizer: Any, case: dict[str, Any]) -> dict[str, Any]:
    from starlette.exceptions import HTTPException

    rows = case["rows"] or []
    scored = {
        "positions": [[(int(i), f32(v)) for i, v in top] for _, top in rows],
        "token_logprobs": [f32(v) for v, _ in rows],
        "prompt_tokens": len(case["prompt"]),
        "elapsed_s": SECONDS,
        "prefill_chunk_tokens": CHUNK_ROWS,
    }

    def stub(state: Any, prompt_ids: list[int], *, top_k: int, request_observability: Any = None) -> dict[str, Any]:
        assert list(prompt_ids) == case["prompt"] and top_k == case["top_k"]
        return scored

    srv.score_prompt_with_memory_policy = stub
    request = {"prompt": case["prompt"], "echo": True, "logprobs": case["top_k"], "max_tokens": 0}
    out: dict[str, Any] = {
        "name": case["name"],
        "request": {"method": "POST", "path": "/v1/completions", "body": request},
    }
    if case["rows"] is not None:
        out["scores"] = {
            "rows": [
                {"logprob": float(f32(v)), "top": [[int(i), float(f32(lp))] for i, lp in top]}
                for v, top in rows
            ],
            "chunk_rows": CHUNK_ROWS,
            "seconds": SECONDS,
        }
    try:
        response = asyncio.run(
            srv._prompt_scoring_response(
                State(tokenizer),
                prompt_ids=list(case["prompt"]),
                top_k=case["top_k"],
                model=MODEL_ID,
                response_id="cmpl-recorded",
                created=1765000000,
            )
        )
    except HTTPException as error:
        out["response"] = {"status": error.status_code, "detail": error.detail}
        return out
    out["response"] = {"status": response.status_code, "body": json.loads(response.body)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for name in ("MTPLX_PROMPT_LOGPROBS_MAX", "MTPLX_PROMPT_SCORE_MAX_TOKENS"):
        os.environ.pop(name, None)

    import mtplx
    from mtplx import runtime
    from mtplx.server import openai as srv

    config = json.loads((args.pack / "config.json").read_text(encoding="utf-8"))
    tokenizer = runtime._load_tokenizer_resilient(args.pack, config)
    args.out.mkdir(parents=True, exist_ok=True)
    names = []
    for case in cases(tokenizer):
        fixture = record(srv, tokenizer, case)
        path = args.out / f"{case['name']}.json"
        path.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        names.append(case["name"])
        print(f"{case['name']}: {fixture['response']['status']}")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    source = (
        "this checkout"
        if Path(mtplx.__file__).resolve().is_relative_to(Path.cwd().resolve())
        else "installed"
    )
    index = {
        "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python_commit": commit,
        # With -I the runtime venv's installed package answers, which may not
        # be the checkout's commit: record which one ran.
        "python_package": f"mtplx {getattr(mtplx, '__version__', '?')} ({source})",
        "pack": args.pack.name,
        "cases": names,
    }
    (args.out / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
