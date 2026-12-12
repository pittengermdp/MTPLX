#!/usr/bin/env python3
"""Run a scripted multi-turn conversation against an OpenAI-compatible MTPLX
server and record what its session bank did on every turn.

The same script runs against the Python server (started for the test on its
own port, never 8000 or 8003) and the Rust port's ``mtplx-rs serve``; then
``--compare`` lines the two records up. What must agree is whether each turn
hit, the miss reason, and the kind of session source (named, inferred, new):
session ids of unnamed sessions are random, and the Rust port resumes only at
positions where a cold prefill also ends a forward (2048-token chunks and the
prompt's body), so its ``cached_tokens`` is at most Python's.

The system prompt is long (``--system-file``, cut to ``--system-words``
words) so the conversation shares more than one 2048-token chunk.

Usage:
  bank_reasons.py --base-url http://127.0.0.1:8123 --system-file F --out python.json
  bank_reasons.py --base-url http://127.0.0.1:8096 --system-file F --out rust.json
  bank_reasons.py --compare python.json rust.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

FIELDS = (
    "session_cache_hit",
    "cache_miss_reason",
    "cached_tokens",
    "new_prefill_tokens",
    "cache_source",
    "session_restore_mode",
    "session_id",
    "request_session_source",
)
BLOCKED_PORTS = {8000, 8003}
NO_THINKING = {"enable_thinking": False}


def post(base: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    """POST a chat completion; a streamed one returns its last data chunk
    (the one carrying ``finish_reason``) with the text joined."""
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **headers},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            status = response.status
            if not body.get("stream"):
                payload = json.loads(response.read())
                payload["_status"] = status
                payload["_seconds"] = time.monotonic() - started
                return payload
            text, last = [], None
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text.append(delta.get("content") or "")
                    if choice.get("finish_reason"):
                        last = chunk
            last = last or {}
            last["_text"] = "".join(text)
            last["_status"] = status
            last["_seconds"] = time.monotonic() - started
            return last
    except urllib.error.HTTPError as error:
        return {"_status": error.code, "_error": error.read().decode(errors="replace")}


def reply_text(payload: dict[str, Any]) -> str:
    if "_text" in payload:
        return payload["_text"]
    choices = payload.get("choices") or [{}]
    return (choices[0].get("message") or {}).get("content") or ""


def source_kind(source: str | None) -> str | None:
    """Named (header, metadata, body field), inferred, or new."""
    if source is None:
        return None
    if source.startswith(("header.", "metadata.")) or source in {
        "user",
        "chat_id",
        "conversation_id",
    }:
        return f"named:{source}"
    if source == "new":
        return "new"
    return f"inferred:{source}"


def run(base: str, system: str, max_tokens: int) -> list[dict[str, Any]]:
    port = int(base.rsplit(":", 1)[-1].split("/")[0]) if ":" in base.split("//")[-1] else 80
    if port in BLOCKED_PORTS:
        sys.exit(f"refusing port {port}: production engines serve it")
    other_system = "You are a terse assistant who answers in one sentence."
    u1 = "Summarize the first section of the document above in three bullet points."
    u2 = "Now name the two most important risks it mentions."
    u4 = "Which of those risks would you address first, and why?"
    records: list[dict[str, Any]] = []

    def turn(
        name: str,
        messages: list[dict[str, str]],
        headers: dict[str, str] | None = None,
        tokens: int | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        body = {
            "model": "mtplx",
            "messages": messages,
            "max_tokens": tokens or max_tokens,
            "temperature": 0,
            "stream": stream,
            "chat_template_kwargs": NO_THINKING,
        }
        sent = {"x-mtplx-request-id": f"bank-reasons-{name}", **(headers or {})}
        payload = post(base, body, sent)
        stats = payload.get("mtplx_stats") or {}
        usage = payload.get("usage") or {}
        record = {
            "turn": name,
            "status": payload.get("_status"),
            "seconds": round(payload.get("_seconds") or 0.0, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "usage_cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            ),
            **{field: stats.get(field) for field in FIELDS},
            "source_kind": source_kind(stats.get("request_session_source")),
            "error": payload.get("_error"),
            "reply": reply_text(payload),
        }
        records.append(record)
        print(
            f"{name:<26} status={record['status']} hit={record['session_cache_hit']} "
            f"reason={record['cache_miss_reason']} cached={record['cached_tokens']} "
            f"source={record['request_session_source']}",
            flush=True,
        )
        return record

    named = {"x-mtplx-session-id": "bank-reasons-a"}
    base_messages = [{"role": "system", "content": system}, {"role": "user", "content": u1}]
    first = turn("named-first", base_messages, named)
    a1 = first["reply"]
    second_messages = base_messages + [
        {"role": "assistant", "content": a1},
        {"role": "user", "content": u2},
    ]
    second = turn("named-next", second_messages, named)
    turn("named-asked-again", second_messages, named)
    turn(
        "other-session-unrelated",
        [{"role": "system", "content": other_system}, {"role": "user", "content": "What is 2 + 2?"}],
        {"x-mtplx-session-id": "bank-reasons-b"},
    )
    turn(
        "background-title",
        [
            {"role": "system", "content": "Write a five-word title for this chat."},
            {"role": "user", "content": u1},
        ],
        {"x-openwebui-task": "title_generation"},
        tokens=32,
    )
    turn("cache-bypass", second_messages, {**named, "x-mtplx-cache-mode": "bypass"})
    third_messages = second_messages + [
        {"role": "assistant", "content": second["reply"]},
        {"role": "user", "content": u4},
    ]
    turn("unnamed-continues", third_messages)
    turn(
        "named-diverges-early",
        [{"role": "system", "content": other_system + " " + system}, {"role": "user", "content": u1}],
        named,
    )
    turn("named-next-streamed", third_messages, named, stream=True)
    return records


def compared(key: str, value: Any) -> Any:
    """What must agree: an inferred source only as its kind, since which rule
    inferred it depends on the tokens each server committed."""
    if key == "source_kind" and isinstance(value, str) and value.startswith("inferred:"):
        return "inferred"
    return value


def compare(left_path: str, right_path: str) -> int:
    with open(left_path) as handle:
        left = json.load(handle)
    with open(right_path) as handle:
        right = json.load(handle)
    keys = ("session_cache_hit", "cache_miss_reason", "source_kind", "status")
    differences = 0
    print(f"{'turn':<26} " + " ".join(f"{k:<34}" for k in keys))
    for a, b in zip(left["turns"], right["turns"]):
        cells = []
        for key in keys:
            same = compared(key, a.get(key)) == compared(key, b.get(key))
            differences += 0 if same else 1
            mark = "" if same else " !="
            cells.append(f"{str(a.get(key))[:15]:<15}/{str(b.get(key))[:15]:<15}{mark:<3}")
        print(f"{a['turn']:<26} " + " ".join(cells))
        print(
            f"{'':<26} cached {a.get('cached_tokens')} / {b.get('cached_tokens')}, "
            f"prompt {a.get('prompt_tokens')} / {b.get('prompt_tokens')}, "
            f"source {a.get('source_kind')} / {b.get('source_kind')}"
        )
    if len(left["turns"]) != len(right["turns"]):
        differences += 1
        print("the records have different numbers of turns")
    print(f"{differences} difference(s)")
    return 1 if differences else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url")
    parser.add_argument("--system-file")
    parser.add_argument("--system-words", type=int, default=2600)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--label", default="")
    parser.add_argument("--out")
    parser.add_argument("--compare", nargs=2, metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not (args.base_url and args.system_file and args.out):
        parser.error("--base-url, --system-file and --out are required to run")
    with open(args.system_file) as handle:
        words = handle.read().split()
    system = " ".join(words[: args.system_words])
    turns = run(args.base_url.rstrip("/"), system, args.max_tokens)
    with open(args.out, "w") as handle:
        json.dump({"label": args.label, "base_url": args.base_url, "turns": turns}, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
