#!/usr/bin/env python3
"""Read a live server's actual draft width, acceptance and decode rate.

Why this exists rather than a code read. The port's own `serve --help` says "8 is the Python
server's width on M5-class Macs, 4 on others", while `mtplx.block_draft.depth.depth_policy_summary(8)`
run under production's environment returns `default_linear_width: 4` with `candidates: [4, 8]` and
`mode: "adaptive"`. Both are descriptions of intent, and adaptive means the width is chosen at run
time per context bucket, so neither is a measurement of what a given request actually drafted. The
served counters are: `mtplx_stats.block_draft_width` reports the width the round used.

Printed side by side because the two runtimes put the same counters in different places -- the Rust
server on `server_timings` as `draft_n`/`draft_n_accepted`, Python on `mtplx_stats` as
`drafted_tokens`/`accepted_drafts` -- and reading only one silently reports the other as absent.

Nothing here loads a model or takes a window lock; it only speaks HTTP to a port that is already
serving. Point it at 8003 for production and at a test port for the port.

    python3 scripts/bench/qwen4_port/probe_served_width.py --port 8003
    python3 scripts/bench/qwen4_port/probe_served_width.py --port 8096 --label rs
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request

# A prompt long enough to land in a real context bucket but cheap enough to repeat. Kept
# separate from the parity cases so this is measuring served behaviour, not the trace corpus.
PROMPT = (
    "List five short, distinct facts about GPU memory bandwidth in one line each. "
    "Do not explain them further."
)

SPEC_KEYS = ("block_draft_width", "drafted_tokens", "accepted_drafts", "draft_n",
             "draft_n_accepted")


def request_once(port: int, *, sampling: str, max_tokens: int) -> dict:
    messages = [{"role": "user", "content": PROMPT}]
    body: dict = {"messages": messages, "stream": True, "max_tokens": max_tokens}
    if sampling == "sampled":
        body.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20})
    else:
        body["temperature"] = 0
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    timings: dict = {}
    stats: dict = {}
    completion = 0
    decode_seconds = 0.0
    first_token_at = None
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content") or ""
            if piece:
                completion += 1
                if first_token_at is None:
                    first_token_at = time.perf_counter() - started
            # Both servers attach their records to the final chunk; keep whichever shape appears.
            for key in ("server_timings", "mtplx_stats"):
                found = chunk.get(key)
                if isinstance(found, dict):
                    (timings if key == "server_timings" else stats).update(found)
    elapsed = time.perf_counter() - started
    decode = elapsed - first_token_at if first_token_at is not None else 0.0
    return {
        "completion_pieces": completion,
        "seconds": elapsed,
        "decode_s": decode,
        "timings": timings,
        "stats": stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--sampling",
        choices=("sampled", "greedy", "both"),
        default="both",
        help="sampled is the served class the throughput table has never measured",
    )
    args = parser.parse_args()
    label = args.label or f":{args.port}"
    modes = ("sampled", "greedy") if args.sampling == "both" else (args.sampling,)

    print(f"--- {label} on port {args.port} ---")
    print(f"{'sampling':9s} {'width':>6s} {'drafted':>8s} {'accepted':>9s} {'accept':>7s} "
          f"{'tokens':>7s} {'ms/token':>9s}")
    rows = []
    for mode in modes:
        widths: list = []
        drafted: list = []
        accepted: list = []
        ms_per_token: list = []
        for _ in range(args.requests):
            got = request_once(args.port, sampling=mode, max_tokens=args.max_tokens)
            merged = {**got["stats"], **got["timings"]}
            width = merged.get("block_draft_width")
            if width is not None:
                widths.append(int(width))
            d = merged.get("drafted_tokens", merged.get("draft_n"))
            a = merged.get("accepted_drafts", merged.get("draft_n_accepted"))
            if d is not None:
                drafted.append(int(d))
            if a is not None:
                accepted.append(int(a))
            if got["completion_pieces"] and got["decode_s"] > 0:
                ms_per_token.append(1000.0 * got["decode_s"] / got["completion_pieces"])
        med = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
        width = med(widths)
        dsum, asum = sum(drafted), sum(accepted)
        accept = f"{asum / dsum:.3f}" if dsum else "-"
        mst = med(ms_per_token)
        print(f"{mode:9s} {str(width):>6s} {str(dsum):>8s} {str(asum):>9s} {accept:>7s} "
              f"{len(ms_per_token):>7d} {f'{mst:.3f}' if mst else '-':>9s}")
        rows.append({
            "port": args.port, "label": label, "sampling": mode, "widths": widths,
            "drafted": drafted, "accepted": accepted,
            "ms_per_token": ms_per_token,
        })
    print(json.dumps({"rows": rows}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
