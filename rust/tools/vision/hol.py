#!/usr/bin/env python3
"""What an image request costs text streams already decoding (head-of-line).

Three phases on one server, each the same mix: ``--streams`` greedy text
requests stream, and once one of them has streamed ``--lead`` tokens an image
request is sent.

- ``cold``: the first image the server sees (the tower loads, then runs);
- ``warm``: a new image (the tower runs; its weights are resident);
- ``cached``: the first image again (rows from the row cache; prefill only).

For each phase it records every text chunk's arrival time and reports, over
the streams, the longest gap between chunks while the image request was being
admitted (from its send to its first token, plus half a second), against the
median and the longest gap before it was sent, and the image request's time to
first token. Thinking off; with ``--python-ar`` every request asks Python's
server for one-token decoding. Standard library only.

    python rust/tools/vision/hol.py --base-url http://127.0.0.1:8097 \\
        --images <make_image_set.py dir> --out hol.json [--python-ar]
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PHASES = [("cold", "photo.png"), ("warm", "chart.png"), ("cached", "photo.png")]
TOPICS = [
    "the history of the printing press",
    "how bridges carry loads",
    "the water cycle",
    "the invention of the telescope",
    "how vaccines train the immune system",
    "the history of cartography",
]


def _model_id(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=60) as response:
        return json.loads(response.read())["data"][0]["id"]


def _stream(base_url: str, body: dict, on_text, timeout: float) -> None:
    """POST a streaming chat request; call on_text(time) per chunk with text."""

    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                event = json.loads(data)
            except ValueError:
                continue
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    on_text(time.perf_counter())


def _body(args: argparse.Namespace, model: str, content, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
    }
    if args.python_ar:
        body["generation_mode"] = "ar"
    return body


def _phase(args: argparse.Namespace, model: str, index: int, name: str, image: str) -> dict:
    times: list[list[float]] = [[] for _ in range(args.streams)]
    errors: list[str] = []

    def run_stream(k: int) -> None:
        topic = TOPICS[(index * args.streams + k) % len(TOPICS)]
        prompt = f"Phase {name}, stream {k}: write a long, detailed essay about {topic}."
        try:
            _stream(args.base_url, _body(args, model, prompt, args.stream_tokens),
                    times[k].append, args.timeout)
        except (urllib.error.URLError, OSError, ValueError) as error:
            errors.append(f"stream {k}: {error}")

    threads = [threading.Thread(target=run_stream, args=(k,), daemon=True) for k in range(args.streams)]
    for thread in threads:
        thread.start()
    deadline = time.perf_counter() + args.timeout
    while max(len(t) for t in times) < args.lead and time.perf_counter() < deadline:
        if not any(thread.is_alive() for thread in threads):
            break
        time.sleep(0.01)
    url = "data:image/png;base64," + base64.b64encode((args.images / image).read_bytes()).decode()
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Describe this image in one sentence."},
    ]
    image_times: list[float] = []
    sent = time.perf_counter()
    try:
        _stream(args.base_url, _body(args, model, content, 16), image_times.append, args.timeout)
    except (urllib.error.URLError, OSError, ValueError) as error:
        errors.append(f"image: {error}")
    done = time.perf_counter()
    first = image_times[0] if image_times else done
    for thread in threads:
        thread.join(args.timeout)
    window_end = first + 0.5
    baseline: list[float] = []
    during: list[float] = []
    per_stream = []
    for k, ts in enumerate(times):
        gaps = [(a, b) for a, b in zip(ts, ts[1:])]
        before = [b - a for a, b in gaps if b <= sent]
        inside = [b - a for a, b in gaps if b > sent and a < window_end]
        baseline += before
        during += inside
        per_stream.append({
            "stream": k,
            "chunks": len(ts),
            "chunks_before_image": sum(1 for t in ts if t <= sent),
            "max_gap_before_s": max(before, default=None),
            "max_gap_during_s": max(inside, default=None),
        })
    result = {
        "phase": name,
        "image": image,
        "image_ttft_s": round(first - sent, 4),
        "image_total_s": round(done - sent, 4),
        "baseline_gap_median_s": round(statistics.median(baseline), 4) if baseline else None,
        "baseline_gap_max_s": round(max(baseline), 4) if baseline else None,
        "max_gap_during_image_s": round(max(during), 4) if during else None,
        "streams": per_stream,
        "errors": errors,
    }
    print(
        f"{name}: image ttft {result['image_ttft_s']}s; text gap during admission max "
        f"{result['max_gap_during_image_s']}s vs before: median {result['baseline_gap_median_s']}s, "
        f"max {result['baseline_gap_max_s']}s; streams decoding when sent "
        f"{sum(1 for s in per_stream if s['chunks_before_image'] > 0)} of {args.streams}"
        + (f"; errors {errors}" if errors else ""),
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--streams", type=int, default=3)
    parser.add_argument("--lead", type=int, default=24)
    parser.add_argument("--stream-tokens", type=int, default=320)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--python-ar", action="store_true")
    args = parser.parse_args()
    model = _model_id(args.base_url)
    phases = [_phase(args, model, i, name, image) for i, (name, image) in enumerate(PHASES)]
    args.out.write_text(json.dumps({"base_url": args.base_url, "phases": phases}, indent=1) + "\n")
    return 0 if all(not p["errors"] for p in phases) else 1


if __name__ == "__main__":
    sys.exit(main())
