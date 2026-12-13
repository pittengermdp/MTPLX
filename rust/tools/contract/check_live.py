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

`--admin` checks the session admin routes instead: listing, clearing an unknown
and a known session, the routes during a running stream, clearing the cache, the
SSD stats and the SSD archive, against the keys in `admin-shapes.json`. Start
the server with its session bank (the default) and, to cover the SSD routes,
`--ssd-session-cache on --session-bank-dir` on a scratch directory: the archive
step moves that directory's store aside.

`--json` prints the per-case results as JSON. Exits 0 when every text matches.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parents[2] / "crates/mtplx-server/tests/fixtures/python"
STOCK = Path(__file__).resolve().parent / "stock-reference.json"
SHAPES = Path(__file__).resolve().parent / "admin-shapes.json"
PRODUCTION_PORTS = {8000, 8003}
ADMIN_SESSION = "check-live-admin"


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


def request(
    base: urllib.parse.SplitResult,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    """One request to the server: its status and its parsed JSON body, or
    None for an empty body. Raises whatever http.client raises."""
    send = dict(headers or {})
    payload = None
    if body is not None:
        payload = json.dumps(body)
        send.setdefault("content-type", "application/json")
    conn = http.client.HTTPConnection(base.hostname, base.port, timeout=900)
    try:
        conn.request(method, path, payload, send)
        response = conn.getresponse()
        raw = response.read()
    finally:
        conn.close()
    return response.status, json.loads(raw) if raw else None


def json_type(value: Any) -> str:
    """The JSON type name of a parsed value (bool tested before int:
    Python's booleans are ints)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "unknown"


def shape_errors(value: Any, shape: dict[str, str]) -> list[str]:
    """Every `pointer: type` of a shape against a parsed body: resolve the
    JSON pointer (list indexes allowed) and report `"<pointer>: missing"` or
    `"<pointer>: <actual> not <expected>"` when the value is absent or its
    JSON type is not one of the expected ones, which `|` joins several."""
    missing = object()
    errors = []
    for pointer, expected in shape.items():
        node = value
        for part in pointer.split("/")[1:]:
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                node = missing
                break
        if node is missing:
            errors.append(f"{pointer}: missing")
        else:
            actual = json_type(node)
            if actual not in expected.split("|"):
                errors.append(f"{pointer}: {actual} not {expected}")
    return errors


def field(body: Any, key: str) -> Any:
    """The value a parsed body names, or None when the body or the key is absent."""
    return body.get(key) if isinstance(body, dict) else None


def rows_of(body: Any, *keys: str) -> list[Any]:
    """The list a body names by a chain of keys, or [] when any link is absent."""
    node = body
    for key in keys:
        node = node.get(key) if isinstance(node, dict) else None
    return node if isinstance(node, list) else []


def positive(value: Any) -> bool:
    """Whether a parsed JSON number is greater than zero."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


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


def step_sessions(base: urllib.parse.SplitResult, shapes: dict[str, Any], python: dict[str, Any]) -> list[str]:
    """GET /admin/sessions: the body, the bank and every row against their
    shapes, and the three top-level keys typed as Python's recorded answer."""
    status, body = request(base, "GET", "/admin/sessions")
    if status != 200:
        return [f"GET /admin/sessions: HTTP {status}"]
    if not isinstance(body, dict):
        return [f"GET /admin/sessions: not an object: {body!r}"]
    errors = shape_errors(body, shapes["sessions"])
    for key in ("sessions", "count", "session_bank"):
        got, want = json_type(body.get(key)), json_type(python.get(key))
        if got != want:
            errors.append(f"/{key}: {got} not python {want}")
    bank = body.get("session_bank")
    if isinstance(bank, dict):
        errors.extend(shape_errors(bank, shapes["session_bank"]))
        prefixes = bank.get("prefixes")
        if isinstance(prefixes, list):
            for index, row in enumerate(prefixes):
                errors.extend(f"prefixes/{index}/{e.lstrip('/')}" for e in shape_errors(row, shapes["prefix_row"]))
    rows = body.get("sessions")
    if isinstance(rows, list):
        for index, row in enumerate(rows):
            errors.extend(f"sessions/{index}/{e.lstrip('/')}" for e in shape_errors(row, shapes["session_row"]))
    diagnostic = body.get("last_prefix_diagnostic")
    if diagnostic is not None:
        errors.extend(shape_errors(diagnostic, shapes["prefix_diagnostic"]))
    return errors


def step_clear_unknown(base: urllib.parse.SplitResult, python: dict[str, Any]) -> list[str]:
    """POST /admin/sessions/unknown/clear answers exactly what Python answered."""
    status, body = request(base, "POST", "/admin/sessions/unknown/clear")
    if status != 200:
        return [f"POST /admin/sessions/unknown/clear: HTTP {status}"]
    if body != python:
        return [f"python {python} | rust {body}"]
    return []


def step_clear_known(base: urllib.parse.SplitResult, shapes: dict[str, Any]) -> list[str]:
    """A chat under the admin session id fills the bank, the routes list the
    session and its prefix, and clearing removes both."""
    errors: list[str] = []
    chat = {
        "model": "x",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 8,
        "temperature": 0,
        "stream": False,
    }
    status, _ = request(base, "POST", "/v1/chat/completions", chat, {"x-mtplx-session-id": ADMIN_SESSION})
    if status != 200:
        return [f"POST /v1/chat/completions: HTTP {status}"]
    status, body = request(base, "GET", "/admin/sessions")
    if status != 200:
        return errors + [f"GET /admin/sessions: HTTP {status}"]
    row = next(
        (r for r in rows_of(body, "sessions") if isinstance(r, dict) and r.get("session_id") == ADMIN_SESSION), None
    )
    if row is None:
        errors.append("no session row")
    elif not (positive(row.get("bytes")) and positive(row.get("prefix_len"))):
        errors.append("session row holds no bytes")
    prefixes = rows_of(body, "session_bank", "prefixes")
    if not any(isinstance(p, dict) and p.get("session_id") == ADMIN_SESSION for p in prefixes):
        errors.append("no prefix row")
    status, cleared = request(base, "POST", f"/admin/sessions/{ADMIN_SESSION}/clear")
    if status != 200:
        return errors + [f"POST /admin/sessions/{ADMIN_SESSION}/clear: HTTP {status}"]
    errors.extend(shape_errors(cleared, shapes["clear_known"]))
    if field(cleared, "existed") is not True:
        errors.append(f"existed: {field(cleared, 'existed')!r} not true")
    bank_cleared = field(cleared, "bank_entries_cleared")
    if not (isinstance(bank_cleared, int) and not isinstance(bank_cleared, bool) and bank_cleared >= 1):
        errors.append(f"bank_entries_cleared: {bank_cleared!r} not at least 1")
    status, body = request(base, "GET", "/admin/sessions")
    if status != 200:
        return errors + [f"GET /admin/sessions: HTTP {status}"]
    if any(isinstance(r, dict) and r.get("session_id") == ADMIN_SESSION for r in rows_of(body, "sessions")):
        errors.append("session row still listed")
    if any(
        isinstance(p, dict) and p.get("session_id") == ADMIN_SESSION for p in rows_of(body, "session_bank", "prefixes")
    ):
        errors.append("prefix row still listed")
    return errors


def step_mid_stream(base: urllib.parse.SplitResult) -> list[str]:
    """The admin routes must not disturb a generation that is streaming: the
    streamed text has to equal the same request's solo text."""
    errors: list[str] = []
    asked = {
        "model": "x",
        "messages": [{"role": "user", "content": "Count from 1 to 40, one number per line."}],
        "max_tokens": 160,
        "temperature": 0,
    }
    status, answer = request(
        base, "POST", "/v1/chat/completions", {**asked, "stream": False}, {"x-mtplx-cache-mode": "bypass"}
    )
    if status != 200:
        return [f"POST /v1/chat/completions: HTTP {status}"]
    answer_body = answer if isinstance(answer, dict) else {}
    choices = answer_body.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else {}
    solo = field(field(first, "message"), "content")
    if not isinstance(solo, str):
        return [f"the solo answer has no content: {answer!r}"]
    first_token = threading.Event()
    parts: list[str] = []
    thread_errors: list[str] = []

    def stream() -> None:
        try:
            conn = http.client.HTTPConnection(base.hostname, base.port, timeout=900)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps({**asked, "stream": True}),
                    {"content-type": "application/json", "x-mtplx-cache-mode": "bypass"},
                )
                response = conn.getresponse()
                if response.status != 200:
                    thread_errors.append(f"the stream answered HTTP {response.status}")
                    return
                while True:
                    line = response.readline()
                    if not line:
                        break
                    text = line.decode("utf-8", "replace").strip()
                    if not text.startswith("data:"):
                        continue
                    data = text[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    chunk_choices = chunk.get("choices")
                    chunk_first = chunk_choices[0] if isinstance(chunk_choices, list) and chunk_choices else {}
                    delta = field(field(chunk_first, "delta"), "content")
                    if isinstance(delta, str) and delta:
                        parts.append(delta)
                        first_token.set()
            finally:
                conn.close()
        except Exception as exc:
            thread_errors.append(str(exc))
        finally:
            first_token.set()

    thread = threading.Thread(target=stream, daemon=True)
    thread.start()
    if not first_token.wait(300):
        errors.append("the stream sent no content within 300 s")
    for method, path in (
        ("POST", f"/admin/sessions/{ADMIN_SESSION}/clear"),
        ("POST", "/admin/cache/clear"),
        ("GET", "/admin/cache/ssd"),
        ("GET", "/admin/sessions"),
    ):
        try:
            status, _ = request(base, method, path)
        except Exception as exc:
            errors.append(f"{method} {path}: {exc}")
            continue
        if status != 200:
            errors.append(f"{method} {path}: HTTP {status}")
    thread.join(300)
    if thread.is_alive():
        errors.append("the stream was still running after 300 s")
    errors.extend(thread_errors)
    streamed = "".join(parts)
    if streamed != solo:
        at = next((i for i, (a, b) in enumerate(zip(solo, streamed)) if a != b), min(len(solo), len(streamed)))
        errors.append(
            f"the stream differs at character {at}: solo {solo[max(0, at - 40):at + 40]!r}"
            f" | streamed {streamed[max(0, at - 40):at + 40]!r}"
        )
    return errors


def step_cache_clear(base: urllib.parse.SplitResult, shapes: dict[str, Any]) -> list[str]:
    """POST /admin/cache/clear: the answer's shape, then an empty session list
    and an empty bank."""
    status, body = request(base, "POST", "/admin/cache/clear")
    if status != 200:
        return [f"POST /admin/cache/clear: HTTP {status}"]
    errors = shape_errors(body, shapes["cache_clear"])
    status, body = request(base, "GET", "/admin/sessions")
    if status != 200:
        return errors + [f"GET /admin/sessions: HTTP {status}"]
    entries = field(field(body, "session_bank"), "entries")
    if entries != 0:
        errors.append(f"session_bank.entries: {entries!r} not 0")
    sessions = field(body, "sessions")
    if sessions != []:
        errors.append(f"sessions: {sessions!r} not empty")
    return errors


def step_ssd(base: urllib.parse.SplitResult, shapes: dict[str, Any], state: dict[str, bool]) -> list[str]:
    """GET /admin/cache/ssd: the stats when the cache is on, the enabled flag
    when it is off; the answer is remembered for the archive step."""
    status, body = request(base, "GET", "/admin/cache/ssd")
    if status != 200:
        return [f"GET /admin/cache/ssd: HTTP {status}"]
    enabled = isinstance(body, dict) and body.get("enabled") is True
    state["ssd_enabled"] = enabled
    return shape_errors(body, shapes["ssd_enabled"] if enabled else shapes["ssd_disabled"])


def step_archive(base: urllib.parse.SplitResult, shapes: dict[str, Any], state: dict[str, bool]) -> list[str]:
    """POST /admin/cache/ssd/archive: the store archived when the SSD cache is
    on, a refusal with a reason when it is off."""
    status, body = request(base, "POST", "/admin/cache/ssd/archive")
    if status != 200:
        return [f"POST /admin/cache/ssd/archive: HTTP {status}"]
    if state["ssd_enabled"]:
        errors = shape_errors(body, shapes["archive_done"])
        if field(body, "archived") is not True:
            errors.append(f"archived: {field(body, 'archived')!r} not true")
        return errors
    errors = shape_errors(body, shapes["archive_refused"])
    if field(body, "reason") != "ssd_cache_disabled":
        errors.append(f"reason: {field(body, 'reason')!r} not 'ssd_cache_disabled'")
    return errors


def check_admin(base: urllib.parse.SplitResult, args: argparse.Namespace) -> int:
    """Run the admin steps against a server that keeps a session bank, one
    step per route group, comparing every answer with admin-shapes.json and
    the recorded Python answers. A step whose request raises records the
    exception text as its error and the run continues."""
    shapes = json.loads(SHAPES.read_text())["shapes"]
    python_sessions = json.loads((FIXTURES / "admin-sessions.json").read_text())["response"]["body"]
    python_clear_unknown = json.loads((FIXTURES / "admin-session-clear-unknown.json").read_text())["response"]["body"]
    state = {"ssd_enabled": False}
    results: list[dict[str, Any]] = []
    for name, step in (
        ("sessions", lambda: step_sessions(base, shapes, python_sessions)),
        ("clear-unknown", lambda: step_clear_unknown(base, python_clear_unknown)),
        ("clear-known", lambda: step_clear_known(base, shapes)),
        ("mid-stream", lambda: step_mid_stream(base)),
        ("cache-clear", lambda: step_cache_clear(base, shapes)),
        ("ssd", lambda: step_ssd(base, shapes, state)),
        ("archive", lambda: step_archive(base, shapes, state)),
    ):
        try:
            errors = step()
        except Exception as exc:
            errors = [str(exc)]
        results.append({"step": name, "ok": not errors, "errors": errors})
        if not args.json:
            print(f"{name:<28} {'ok' if not errors else 'FAILS'}", flush=True)
            for error in errors:
                print(f"  {error}", flush=True)
    passed = sum(1 for result in results if result["ok"])
    if args.json:
        print(json.dumps({"passed": passed, "steps": len(results), "results": results}, indent=2))
    else:
        print(f"\n{passed} of {len(results)} admin steps pass")
    return 0 if passed == len(results) else 1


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
    parser.add_argument(
        "--admin",
        action="store_true",
        help="check the session admin routes instead of the texts (the server must keep a session bank)",
    )
    args = parser.parse_args()
    stock_cases: dict[str, dict[str, Any]] = {}
    if args.stock.is_file():
        stock_cases = {c["name"]: c for c in json.loads(args.stock.read_text())["results"]}

    base = urllib.parse.urlsplit(args.base_url)
    if base.port in PRODUCTION_PORTS or base.port is None:
        print(f"refusing {args.base_url}: use a spare port, never 8000 or 8003", file=sys.stderr)
        return 2
    if args.admin:
        return check_admin(base, args)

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
