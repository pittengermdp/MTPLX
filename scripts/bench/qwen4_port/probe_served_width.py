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

# Roughly one token per word for this filler, and deterministic: the probe compares engines on the
# same bytes, so a prompt that drifted between runs would move acceptance as well as timing.
_FILLER = (
    "The measured decode rate depended on the resident weight budget, the drafter width, the "
    "acceptance depth and the size of the retained key-value context, which together explain most "
    "of the variation seen between otherwise identical requests. "
)


def long_prompt(words: int) -> str:
    """A prompt of roughly `words` words, ending on the short instruction.

    Exists because every throughput number in the plan was measured on ~40-token prompts while the
    served log shows requests of 116,508 to 122,895 tokens, and the measured per-row attention cost
    is 1.224 ms at 2,048 tokens against 0.265 ms at 128. A block width chosen on short prompts may
    be the wrong choice at the shape that is actually served.
    """
    # Slice by word, not by character: cutting the assembled text at N characters yields roughly
    # N/6.7 words, so a "--prompt-words 8000" request would have run ~1,200 words under a label
    # claiming 8,000.
    units = _FILLER.split()
    repeated = units * (max(1, words) // len(units) + 1)
    body = " ".join(repeated[:words])
    return body + "\n\n" + PROMPT

SPEC_KEYS = ("block_draft_width", "drafted_tokens", "accepted_drafts", "draft_n",
             "draft_n_accepted")

# The round's phases, under each server's own name for them. Python puts them flat on
# `mtplx_stats` as `draft_time_s` / `accept_time_s`; the port nests its whole SpecStats under
# `mtplx_stats.speculation` with its own field names, and added `chain_seconds` on 2026-12-20
# because the greedy-versus-sampled difference had no owner without it. Reading one layout alone
# reports the other server's phases as absent -- which is exactly how the port's counters first
# read as unavailable on 2026-12-19.
PHASES = {
    "draft": ("draft_time_s", ("speculation", "draft_seconds")),
    "verify": ("accept_time_s", ("speculation", "verify_seconds")),
    "chain": (None, ("speculation", "chain_seconds")),
}


def phase_ms(stats: dict, timings: dict, rounds: int) -> dict:
    """Milliseconds a round spent in each phase, from whichever server answered."""
    merged = {**stats, **timings}
    nested = merged.get("speculation") or {}
    out = {}
    for label, (flat, deep) in PHASES.items():
        value = None
        if flat is not None and isinstance(merged.get(flat), (int, float)):
            value = float(merged[flat])
        elif isinstance(nested, dict):
            here = nested.get(deep[1])
            if isinstance(here, (int, float)):
                value = float(here)
        out[label] = round(1000.0 * value / rounds, 3) if value is not None and rounds else None
    return out


def round_count(stats: dict) -> int:
    """How many drafted rounds those seconds were accumulated over.

    Python's `drafted_by_depth[0]` counts rounds; the port's SpecStats counts `verify_calls`,
    which is one per round that verified. Neither is derivable from `drafted_tokens`, which is a
    token count and divides the wrong way.
    """
    nested = stats.get("speculation") or {}
    by_depth = stats.get("drafted_by_depth") or (nested.get("drafted_by_depth") if isinstance(nested, dict) else None)
    if isinstance(by_depth, list) and by_depth:
        return int(by_depth[0])
    for source in (stats, nested if isinstance(nested, dict) else {}):
        value = source.get("verify_calls")
        if isinstance(value, int) and value:
            return value
    return 0


def request_once(port: int, *, sampling: str, max_tokens: int, words: int = 0) -> dict:
    content = long_prompt(words) if words else PROMPT
    messages = [{"role": "user", "content": content}]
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
        "--prompt-words",
        type=int,
        default=0,
        help="pad the prompt to roughly this many words (0 keeps the short one). The block "
        "width chosen on a 40-token prompt may not be the best one at served context lengths.",
    )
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
    # The column is named for its formula, not "accept": mtplx_stats supports two ratios and a
    # bare percentage has already been read as the wrong one in this repo's plans.
    print(f"{'sampling':9s} {'width':>6s} {'drafted':>8s} {'accepted':>9s} "
          f"{'acc/drf':>8s} {'tokens':>7s} {'ms/token':>9s}")
    rows = []
    for mode in modes:
        widths: list = []
        depths: list = []
        drafted: list = []
        accepted: list = []
        ms_per_token: list = []
        phase_rows = []
        for _ in range(args.requests):
            got = request_once(
                args.port, sampling=mode, max_tokens=args.max_tokens, words=args.prompt_words
            )
            # The port nests its whole SpecStats under mtplx_stats.speculation, so a flat
            # merge loses block_draft_width / drafted_tokens and the row prints empty
            # columns while the phase columns still fill -- which reads as "no counters"
            # rather than "wrong shape". Python keeps them flat, so both are consulted.
            nested = got["stats"].get("speculation") or {}
            merged = {**nested, **got["stats"], **got["timings"]}
            counted = round_count(got["stats"])
            phase_rows.append({"rounds": counted, **phase_ms(got["stats"], got["timings"], counted)})
            # Do not fall back from width to depth: they are different quantities (width 6
            # verifies 7 rows; SpecStats.depth is "most drafts per round" = 6-1 = 5). A fallback
            # silently printed 5 under a column headed "width", which is the exact
            # label-is-not-configuration error this probe exists to avoid. Report both.
            width = merged.get("block_draft_width")
            depth = merged.get("depth")
            if width is not None:
                widths.append(int(width))
            d = merged.get("drafted_tokens", merged.get("draft_n"))
            a = merged.get("accepted_drafts", merged.get("draft_n_accepted"))
            if d is not None:
                drafted.append(int(d))
            if a is not None:
                accepted.append(int(a))
            if depth is not None:
                depths.append(int(depth))
            if got["completion_pieces"] and got["decode_s"] > 0:
                ms_per_token.append(1000.0 * got["decode_s"] / got["completion_pieces"])
        rounds = sum(row.get("rounds", 0) for row in phase_rows)
        split = {}
        # `phase` and not `label`: this loop's variable shadowed the arm's display name on its
        # first run, so every row printed `"label": "chain"` -- the last key of PHASES.
        for phase in PHASES:
            values = [row[phase] for row in phase_rows if row.get(phase) is not None]
            split[phase] = round(statistics.median(values), 3) if values else None
        med = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
        width = med(widths)
        dsum, asum = sum(drafted), sum(accepted)
        accept = f"{asum / dsum:.3f}" if dsum else "-"
        mst = med(ms_per_token)
        def show(value):
            return "-" if value is None else f"{value:.3f}"
        print(f"{mode:9s} {str(width):>6s} {str(dsum):>8s} {str(asum):>9s} {accept:>8s} "
              f"{len(ms_per_token):>7d} {f'{mst:.3f}' if mst else '-':>9s}  "
              f"ms/round draft={show(split['draft'])} verify={show(split['verify'])} "
              f"chain={show(split['chain'])} rounds={rounds}")
        rows.append({
            "port": args.port, "label": label, "sampling": mode, "widths": widths,
            "depths": depths,
            "drafted": drafted, "accepted": accepted,
            "ms_per_token": ms_per_token,
            "phase_rows": phase_rows,
        })
    print(json.dumps({"rows": rows}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
