#!/usr/bin/env python3
"""One TTFT measurement against one build, then exit.

Short-lived on purpose: the long-lived bench driver processes on this machine have been SIGKILLed between
84 and 94 s after start for an unidentified reason, so this script measures exactly one arm at one prompt
size and writes one JSON file. A whole sweep is a sequence of these, and a kill costs one cell.

    ttft_one.py --binary PATH --port N --words W --out FILE [--max-tokens T]

TTFT is the first server-sent event that carries text. The port opens its stream with a role-only chunk
roughly 3 ms in, so "first line" measures the header rather than the model -- that mistake made an earlier
version of this script report 0.003 s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

FILLER = "the quick brown fox jumps over a lazy dog while farmers count grain "


def request_json(path: str, port: int, body: dict | None = None, timeout: int = 600):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def wait_ready(port: int, limit_s: int) -> dict:
    deadline = time.time() + limit_s
    while time.time() < deadline:
        try:
            health = json.loads(request_json("/health", port, timeout=3))
            if health.get("ok"):
                return health
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"server on {port} never reported ok within {limit_s} s")


def stream_request(port: int, body: dict):
    """Issue one streaming completion; return (started, first_text_time, pieces).

    TTFT is the first chunk that carries text. The port emits a role-only chunk roughly 3 ms in, so timing
    to the first line measures the header rather than the model -- that mistake reported 0.0034 s here.
    `reasoning_content` counts as text: this model streams it, and reading only `content` yields zero
    characters, which then hashes identically in both arms.
    """
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    pieces: list[str] = []
    first = None
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            line = line.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            delta = ((json.loads(payload).get("choices") or [{}])[0]).get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content") or ""
            if piece and first is None:
                first = time.perf_counter()
            pieces.append(piece)
    return started, first, pieces


def main() -> int:
    # The window stops a cell with SIGTERM, whose default skips the `finally` below: the server this cell
    # had started stayed up with its model loaded after the window gave the lock back. Leave by raising
    # instead, so the server is stopped.
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--words", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--ready-limit-s", type=int, default=240)
    args = ap.parse_args()

    proc = subprocess.Popen(
        [args.binary, "serve", "--pack", args.pack, "--port", str(args.port),
         "--block-width", "0", "--no-session-bank"],
        stdout=subprocess.DEVNULL,
        stderr=open(Path(args.out).with_suffix(".server.log"), "w"),
    )
    result: dict = {"binary": str(args.binary), "port": args.port, "words": args.words}
    try:
        health = wait_ready(args.port, args.ready_limit_s)
        # The served model name is the pack directory, not a short label. Hardcoding a label makes every
        # request return no text, and the digest comparison then matches on the empty string.
        body = {
            "model": health.get("model"),
            "messages": [{"role": "user", "content": " ".join((FILLER * (args.words // 10 + 1)).split()[: args.words])}],
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
        # One untimed request per server before anything is measured. Every cell starts its own `serve`
        # process, and the first request through a fresh one carries per-process work -- Metal pipeline JIT,
        # weight page-in -- that has nothing to do with the tiling under test. The first run of this window
        # showed the size of it: the same arm measured 4.36 s and then 0.64 s, and the resulting 3.72 s
        # within-arm spread swamped the 0.09 s difference being looked for.
        try:
            stream_request(args.port, {**body, "max_tokens": 1})
        except Exception as error:  # noqa: BLE001 - a failed warm-up must not lose the cell
            result["warmup_error"] = f"{type(error).__name__}: {error}"
        started, first, text = stream_request(args.port, body)
        result["ttft_s"] = round(first - started, 4) if first else None
        result["total_s"] = round(time.perf_counter() - started, 4)
        joined = "".join(text)
        result["chars"] = len(joined)
        result["sha"] = hashlib.sha256(joined.encode()).hexdigest()[:12]
        # An empty response is a failed measurement, never a tie: two empty arms hash identically.
        result["usable"] = bool(first) and len(joined) > 0
        body["stream"] = False
        raw = json.loads(request_json("/v1/chat/completions", args.port, body))
        # The served counters live under `timings`, not `mtplx_stats`: on this server `mtplx_stats` carries
        # request knobs (`temperature`, `top_p`, `speculation`). The first version asked for
        # `prefill_logit_forwards`, `logit_forwards` and `draft_n`, which do not exist, so every cell
        # recorded an empty stats_subset and no served artifact ever captured the structure it was
        # attributing a regression to.
        timings = raw.get("timings") or {}
        stats = raw.get("mtplx_stats") or {}
        result["prompt_tokens"] = (raw.get("usage") or {}).get("prompt_tokens")
        result["timings_subset"] = {
            key: timings.get(key)
            for key in ("prompt_n", "predicted_n", "prompt_ms", "predicted_ms", "draft_n",
                        "draft_n_accepted")
            if key in timings
        }
        result["speculation"] = stats.get("speculation")
    except Exception as error:  # noqa: BLE001 - the reason belongs in the artifact, not a traceback
        result["error"] = f"{type(error).__name__}: {error}"
        result["usable"] = False
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except Exception:
            proc.kill()
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return 0 if result.get("usable") else 1


if __name__ == "__main__":
    sys.exit(main())
