#!/usr/bin/env python3
"""Time a short request that arrives while another request runs.

Works against any OpenAI-compatible server that streams (``mtplx-rs serve``,
Python's ``mtplx serve``), so both are measured the same way on the same
prompts. Three scenarios, each repeated:

- ``alone``: the short request with nothing else running.
- ``prefill``: a long prompt is sent, and the short request ``--delay-ms``
  later, while the long one is still reading its prompt. Each long prompt opens
  with a line no other run shares, so a prefix cache cannot skip its prefill.
- ``decode``: a request that generates ``--decode-tokens`` tokens is sent, and
  the short request once that one has streamed ``--decode-lead`` tokens.

For each it reports the short request's time to first token and total time,
and for ``decode`` the longest gap between the running request's tokens while
the short one was served. Greedy decoding throughout. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
import uuid

FILLER = (
    "The committee reviewed the quarterly figures line by line, noting where the "
    "estimates had drifted from the outcomes and why. "
)


def stream(url, model, prompt, max_tokens, on_token=None):
    """Send one streaming chat request; return its timings and token count."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    ).encode()
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    sent = time.monotonic()
    first = None
    stamps = []
    with urllib.request.urlopen(request, timeout=600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.monotonic()
                if first is None:
                    first = now
                stamps.append(now)
                if on_token is not None:
                    on_token(len(stamps))
    done = time.monotonic()
    return {
        "first_token_ms": None if first is None else (first - sent) * 1000,
        "total_ms": (done - sent) * 1000,
        "chunks": len(stamps),
        "sent": sent,
        "done": done,
        "stamps": stamps,
    }


def model_id(url):
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as response:
        return json.load(response)["data"][0]["id"]


def run_alone(args, model):
    return {"short": stream(args.url, model, args.short_prompt, args.short_tokens)}


def run_prefill(args, model):
    result = {}
    # A first line no other run shares, so a server's prefix cache (Python's
    # SessionBank) cannot skip this prompt's prefill on a repeat.
    long_prompt = (
        f"Review batch {uuid.uuid4().hex[:12]}.\n"
        + FILLER * args.long_repeats
        + "\nSummarize the review in one line."
    )

    def long_request():
        try:
            result["long"] = stream(args.url, model, long_prompt, args.short_tokens)
        except Exception as error:  # noqa: BLE001 - reported on the main thread
            result["error"] = error

    worker = threading.Thread(target=long_request)
    worker.start()
    time.sleep(args.delay_ms / 1000)
    result["short"] = stream(args.url, model, args.short_prompt, args.short_tokens)
    worker.join()
    if "error" in result:
        raise result["error"]
    return result


def run_decode(args, model):
    result = {}
    lead = threading.Event()

    def on_token(count):
        if count >= args.decode_lead:
            lead.set()

    def long_request():
        try:
            result["long"] = stream(
                args.url,
                model,
                "Write a long story about a lighthouse keeper.",
                args.decode_tokens,
                on_token,
            )
        except Exception as error:  # noqa: BLE001 - reported on the main thread
            result["error"] = error
        finally:
            # A long request that ends early or fails must not leave the
            # main thread waiting for its lead.
            lead.set()

    worker = threading.Thread(target=long_request)
    worker.start()
    lead.wait()
    if "error" in result:
        worker.join()
        raise result["error"]
    result["short"] = stream(args.url, model, args.short_prompt, args.short_tokens)
    worker.join()
    if "error" in result:
        raise result["error"]
    short = result["short"]
    during = [
        later - earlier
        for earlier, later in zip(result["long"]["stamps"], result["long"]["stamps"][1:])
        if later >= short["sent"] and earlier <= short["done"]
    ]
    result["long_max_gap_ms"] = max(during) * 1000 if during else None
    return result


SCENARIOS = {"alone": run_alone, "prefill": run_prefill, "decode": run_decode}


def summarize(name, runs):
    def median(values):
        values = [v for v in values if v is not None]
        return statistics.median(values) if values else None

    summary = {
        "scenario": name,
        "runs": len(runs),
        "short_first_token_ms": median(r["short"]["first_token_ms"] for r in runs),
        "short_total_ms": median(r["short"]["total_ms"] for r in runs),
    }
    if name == "prefill":
        summary["long_first_token_ms"] = median(r["long"]["first_token_ms"] for r in runs)
    if name == "decode":
        summary["long_max_gap_ms"] = median(r.get("long_max_gap_ms") for r in runs)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8091")
    parser.add_argument("--model", help="model id; default the server's first")
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--short-prompt", default="What is the capital of France?")
    parser.add_argument("--short-tokens", type=int, default=16)
    parser.add_argument(
        "--long-repeats",
        type=int,
        default=60,
        help="filler sentences in the long prompt (60 is about 1,500 tokens)",
    )
    parser.add_argument("--delay-ms", type=float, default=50)
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--decode-lead", type=int, default=16)
    parser.add_argument("--label", default="", help="a name for this server in the output")
    parser.add_argument("--out", help="write every run and the summary here as JSON")
    args = parser.parse_args()

    model = args.model or model_id(args.url)
    # One unmeasured request, so the first measured one pays no warm-up.
    stream(args.url, model, args.short_prompt, args.short_tokens)
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    report = {"label": args.label, "url": args.url, "model": model, "scenarios": []}
    for name in names:
        runs = [SCENARIOS[name](args, model) for _ in range(args.repeats)]
        summary = summarize(name, runs)
        for run in runs:
            for side in ("short", "long"):
                if side in run:
                    run[side].pop("stamps")
        report["scenarios"].append({"summary": summary, "runs": runs})
        print(json.dumps(summary), flush=True)
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
