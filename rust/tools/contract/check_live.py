#!/usr/bin/env python3
"""Check a live `mtplx-rs serve` against the texts Python generated.

Every fixture with a `raw` block holds a case's prompt ids and the text the
Python server's `/v1/completions` generated from them at temperature 0 (AR, the
stock arm; see README.md). This sends the same ids, budget and temperature to the
Rust server's `/v1/completions` and compares the texts. A completions case whose
`raw` is its own answer is sent as recorded. A mismatch is reported
with the first character where they part and the text around it.

The cases that asked for first-token logprobs are sent as recorded, to their
own route, and their sampled token, alternatives and logprobs are compared with
Python's: the same tokens, each value within `--logprob-tolerance`.

The server recorded on its own route (`contiguous_dense_decode`, the MTP head
loaded), whose bfloat16 rounding differs from the stock graph the port matches
(`rust/tools/parity/reference.py`, phase 2). So a case also passes when it
matches the stock graph's answer in `stock-reference.json` (written by
`stock_reference.py`): the same text (a prefix of it when Rust stopped at its
budget or a stop string), or, for logprobs, the same gaps from the top token as
the stock graph's top logits (a logprob gap is a logit gap), within the same
tolerance. Such a case is reported as `same as stock`.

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
STOCK = Path(__file__).resolve().parent / "stock-reference.json"
PRODUCTION_PORTS = {8000, 8003}


def budget(chat_request: dict[str, Any], completion_tokens: int | None) -> int:
    for key in ("max_completion_tokens", "max_tokens", "max_output_tokens"):
        if isinstance(chat_request.get(key), int):
            return int(chat_request[key])
    return int(completion_tokens or 1)


def complete(base: urllib.parse.SplitResult, body: dict[str, Any]) -> dict[str, Any]:
    return post(base, "/v1/completions", body)


def post(base: urllib.parse.SplitResult, path: str, body: dict[str, Any]) -> dict[str, Any]:
    conn = http.client.HTTPConnection(base.hostname, base.port, timeout=900)
    try:
        conn.request("POST", path, json.dumps(body), {"content-type": "application/json"})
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


def logprob_pairs(logprobs: dict[str, Any]) -> tuple[str, float, list[tuple[str, float]]]:
    """The sampled token, its logprob and the alternatives of a chat or a
    completions `choices[0].logprobs`."""
    if "content" in logprobs:
        sampled = logprobs["content"][0]
        top = [(entry["token"], entry["logprob"]) for entry in sampled["top_logprobs"]]
        return sampled["token"], sampled["logprob"], top
    return logprobs["tokens"][0], logprobs["token_logprobs"][0], list(logprobs["top_logprobs"][0].items())


def stock_gaps_match(
    stock: dict[str, Any] | None, got: dict[str, Any], top: list[tuple[str, float]], tolerance: float
) -> bool | None:
    """Whether a logprob row has the stock graph's gaps from its top token
    (and its sampled id, where the route reports ids), or None without a record."""
    first = (stock or {}).get("first_top")
    if not first or not top:
        return None
    ids, logits = first["top_ids"], first["top_logits"]
    ours = sorted((value for _, value in top), reverse=True)
    if len(ours) > len(logits):
        return None
    theirs = [logit - logits[0] for logit in logits[: len(ours)]]
    gaps = [value - ours[0] for value in ours]
    sampled = (got.get("token_ids") or [None])[0]
    same_id = sampled is None or sampled == ids[0]
    return same_id and all(abs(a - b) <= tolerance for a, b in zip(gaps, theirs))


def stock_text_matches(stock: dict[str, Any] | None, text: str, finish: str | None, cut: bool) -> bool | None:
    """Whether a text is the stock graph's, or a prefix of it when generation
    was cut short (budget or stop string), or None without a record."""
    if stock is None:
        return None
    if text == stock["text"]:
        return True
    return (cut or finish == "length") and stock["text"].startswith(text)


def check_logprobs(
    base: urllib.parse.SplitResult,
    fixture: dict[str, Any],
    tolerance: float,
    stock: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Send a recorded first-token logprobs case as it was and compare the
    numbers, or None when the case is not one."""
    request, response = fixture.get("request"), fixture.get("response")
    if not request or not response:
        return None
    body = request.get("body") or {}
    asked = body.get("logprobs")
    if response.get("status") != 200 or asked is None or asked is False:
        return None
    expected = response["body"]["choices"][0].get("logprobs")
    if not expected:
        return None
    started = time.perf_counter()
    answer = post(base, request["path"], body)
    seconds = time.perf_counter() - started
    got = answer["choices"][0].get("logprobs") or {}
    p_token, p_value, p_top = logprob_pairs(expected)
    r_token, r_value, r_top = logprob_pairs(got) if got else ("", float("nan"), [])
    p_by, r_by = dict(p_top), dict(r_top)
    diffs = [abs(p_value - r_value)] + [abs(v - r_by[t]) for t, v in p_top if t in r_by]
    worst = max(diffs) if diffs else float("nan")
    same_tokens = p_token == r_token and set(p_by) == set(r_by)
    server = same_tokens and worst <= tolerance
    as_stock = stock_gaps_match(stock, got, r_top or [(r_token, r_value)], tolerance)
    return {
        "case": fixture["name"],
        "kind": "logprobs",
        "match": server or bool(as_stock),
        "server_match": server,
        "stock_match": as_stock,
        "python_token": p_token,
        "rust_token": r_token,
        "python_top": [t for t, _ in p_top],
        "rust_top": [t for t, _ in r_top],
        "max_abs_diff": worst,
        "seconds": round(seconds, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--only", nargs="*", default=None, help="case names to check")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--logprob-tolerance", type=float, default=2e-3)
    parser.add_argument(
        "--stock", type=Path, default=STOCK, help="the stock graph's answers (stock_reference.py)"
    )
    args = parser.parse_args()
    stock_cases: dict[str, dict[str, Any]] = {}
    if args.stock.is_file():
        stock_cases = {c["name"]: c for c in json.loads(args.stock.read_text())["results"]}

    base = urllib.parse.urlsplit(args.base_url)
    if base.port in PRODUCTION_PORTS or base.port is None:
        print(f"refusing {args.base_url}: use a spare port, never 8000 or 8003", file=sys.stderr)
        return 2

    results = []
    for path in sorted(args.fixtures.glob("*.json")):
        fixture = json.loads(path.read_text())
        if not isinstance(fixture, dict) or (args.only is not None and fixture.get("name") not in args.only):
            continue
        stock = stock_cases.get(fixture.get("name", ""))
        checked = check_logprobs(base, fixture, args.logprob_tolerance, stock)
        if checked is not None:
            results.append(checked)
            if not args.json:
                verdict = (
                    "same"
                    if checked["server_match"]
                    else "same as stock"
                    if checked["match"]
                    else "differs"
                )
                print(
                    f"{checked['case']:<32} logprobs {verdict:<19} token {checked['python_token']!r}/"
                    f"{checked['rust_token']!r} max |diff| {checked['max_abs_diff']:.2e}",
                    flush=True,
                )
        raw = fixture.get("raw")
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
            # request as it was, without logprobs (checked above).
            body = {k: v for k, v in fixture["request"]["body"].items() if k != "logprobs"}
            body["stream"] = False
        started = time.perf_counter()
        answer = complete(base, body)
        seconds = time.perf_counter() - started
        choice = answer["choices"][0]
        python_text, rust_text = raw["text"], choice.get("text") or ""
        at = parted_at(python_text, rust_text)
        as_stock = stock_text_matches(stock, rust_text, choice.get("finish_reason"), bool(body.get("stop")))
        result = {
            "case": name,
            "match": at is None or bool(as_stock),
            "server_match": at is None,
            "stock_match": as_stock,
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
            verdict = (
                "same"
                if at is None
                else "same as stock"
                if as_stock
                else f"parts at char {at} of {len(python_text)}"
            )
            print(
                f"{name:<32} {verdict:<28} tokens {result['python_tokens']}/{result['rust_tokens']}"
                f" finish {result['python_finish']}/{result['rust_finish']} {seconds:.1f}s",
                flush=True,
            )

    matched = sum(1 for r in results if r["match"])
    if args.json:
        print(json.dumps({"matched": matched, "cases": len(results), "results": results}, indent=2))
    else:
        as_stock = sum(1 for r in results if r["match"] and not r["server_match"])
        print(f"\n{matched} of {len(results)} checks match Python's ({as_stock} of them the stock graph's)")
        for r in results:
            if r.get("kind") == "logprobs" and not r["match"]:
                print(f"\n{r['case']} logprobs: python {r['python_top']} rust {r['rust_top']}")
            elif not r["match"]:
                print(f"\n{r['case']} at char {r['parted_at_char']}:")
                print(f"  python: {r['python_around']!r}")
                print(f"  rust:   {r['rust_around']!r}")
    return 0 if results and matched == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
