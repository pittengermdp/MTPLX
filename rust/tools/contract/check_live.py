#!/usr/bin/env python3
"""Check a live `mtplx-rs serve` against the texts Python generated.

Every fixture with a `raw` block holds a case's prompt ids and the text the
Python server's `/v1/completions` generated from them at temperature 0 (AR, the
stock arm; see README.md). This sends the same ids, budget and temperature to the
Rust server's `/v1/completions` and compares the texts. A completions case whose
`raw` is its own answer is sent as recorded. A mismatch is reported
with the first character where they part and the text around it.

Run it on MP-M5 under the model-load lock, against a Rust server started for the
purpose on a spare port, never a production port (it refuses 8000 and 8003):

    rust/target/release/mtplx-rs serve --pack "$P" --port 8097 &
    python3 -I rust/tools/contract/check_live.py --base-url http://127.0.0.1:8097

`--json` prints the per-case results as JSON. Exits 0 when every text matches.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parents[2] / "crates/mtplx-server/tests/fixtures/python"
PRODUCTION_PORTS = {8000, 8003}


def budget(chat_request: dict[str, Any], completion_tokens: int | None) -> int:
    for key in ("max_completion_tokens", "max_tokens", "max_output_tokens"):
        if isinstance(chat_request.get(key), int):
            return int(chat_request[key])
    return int(completion_tokens or 1)


def complete(base: urllib.parse.SplitResult, body: dict[str, Any]) -> dict[str, Any]:
    conn = http.client.HTTPConnection(base.hostname, base.port, timeout=900)
    try:
        conn.request("POST", "/v1/completions", json.dumps(body), {"content-type": "application/json"})
        response = conn.getresponse()
        payload = json.loads(response.read() or b"null")
    finally:
        conn.close()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {json.dumps(payload)[:300]}")
    return payload


def parted_at(left: str, right: str) -> int | None:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--only", nargs="*", default=None, help="case names to check")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    base = urllib.parse.urlsplit(args.base_url)
    if base.port in PRODUCTION_PORTS or base.port is None:
        print(f"refusing {args.base_url}: use a spare port, never 8000 or 8003", file=sys.stderr)
        return 2

    results = []
    for path in sorted(args.fixtures.glob("*.json")):
        fixture = json.loads(path.read_text())
        raw = fixture.get("raw") if isinstance(fixture, dict) else None
        if not raw or raw.get("text") is None:
            continue
        name = fixture["name"]
        if args.only is not None and name not in args.only:
            continue
        if "prompt_ids" in raw:
            body = {
                "prompt": raw["prompt_ids"],
                "max_tokens": budget(raw["chat_request"], raw.get("completion_tokens")),
                "temperature": 0,
            }
        else:
            # A completions case whose raw text is its own answer: send its
            # request as it was, without logprobs (they wait on the engine).
            body = {k: v for k, v in fixture["request"]["body"].items() if k != "logprobs"}
            body["stream"] = False
        started = time.perf_counter()
        answer = complete(base, body)
        seconds = time.perf_counter() - started
        choice = answer["choices"][0]
        python_text, rust_text = raw["text"], choice.get("text") or ""
        at = parted_at(python_text, rust_text)
        result = {
            "case": name,
            "match": at is None,
            "python_tokens": raw.get("completion_tokens"),
            "rust_tokens": (answer.get("usage") or {}).get("completion_tokens"),
            "python_finish": raw.get("finish_reason"),
            "rust_finish": choice.get("finish_reason"),
            "seconds": round(seconds, 2),
        }
        if at is not None:
            result["parted_at_char"] = at
            result["python_around"] = python_text[max(0, at - 40) : at + 40]
            result["rust_around"] = rust_text[max(0, at - 40) : at + 40]
        results.append(result)
        if not args.json:
            verdict = "same" if at is None else f"parts at char {at} of {len(python_text)}"
            print(
                f"{name:<32} {verdict:<28} tokens {result['python_tokens']}/{result['rust_tokens']}"
                f" finish {result['python_finish']}/{result['rust_finish']} {seconds:.1f}s",
                flush=True,
            )

    matched = sum(1 for r in results if r["match"])
    if args.json:
        print(json.dumps({"matched": matched, "cases": len(results), "results": results}, indent=2))
    else:
        print(f"\n{matched} of {len(results)} texts match Python's")
        for r in results:
            if not r["match"]:
                print(f"\n{r['case']} at char {r['parted_at_char']}:")
                print(f"  python: {r['python_around']!r}")
                print(f"  rust:   {r['rust_around']!r}")
    return 0 if results and matched == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
