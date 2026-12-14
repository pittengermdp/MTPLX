#!/usr/bin/env python3
"""Send a fixed set of image chat requests to a server and record the answers.

Greedy (temperature 0), thinking off, one request at a time, so two servers
given the same set can be compared answer by answer: Python's ``mtplx serve``
(``--python-ar`` asks it for one-token decoding, the reference arm) and
``mtplx-rs serve`` (one-token, or MTP with ``--mtp-depth``).

    python rust/tools/vision/image_chat.py --base-url http://127.0.0.1:8097 \\
        --images <dir> --out answers.json [--python-ar]
    python rust/tools/vision/image_chat.py --compare reference.json candidate.json

``--images`` names the directory ``make_image_set.py`` writes. Standard
library only.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# (name, image files, question); an empty file list is a text-only control.
REQUESTS = [
    ("photo", ["photo.png"], "Describe this image in detail."),
    ("chart", ["chart.png"], "Which quarter had the highest sales, and by how much?"),
    ("small", ["rgb.png"], "What colors do you see in this image?"),
    ("oriented", ["orient6.jpg"], "What is in this picture?"),
    ("cmyk", ["cmyk.jpg"], "Describe the colors in this image."),
    ("two", ["photo.png", "chart.png"], "Compare these two images."),
    ("text", [], "Name three primary colors and say one thing about each."),
]

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif"}


def _content(images: Path, files: list[str], question: str) -> list[dict] | str:
    if not files:
        return question
    parts: list[dict] = []
    for name in files:
        data = base64.b64encode((images / name).read_bytes()).decode()
        url = f"data:{MIME[Path(name).suffix.lower()]};base64,{data}"
        parts.append({"type": "image_url", "image_url": {"url": url}})
    parts.append({"type": "text", "text": question})
    return parts


def _post(base_url: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _model_id(base_url: str, timeout: float) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=timeout) as response:
        return json.loads(response.read())["data"][0]["id"]


def run(args: argparse.Namespace) -> int:
    model = args.model or _model_id(args.base_url, args.timeout)
    answers = []
    for name, files, question in REQUESTS:
        body: dict = {
            "model": model,
            "messages": [{"role": "user", "content": _content(args.images, files, question)}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        if args.python_ar:
            body["generation_mode"] = "ar"
        started = time.perf_counter()
        try:
            answer = _post(args.base_url, body, args.timeout)
        except (urllib.error.URLError, OSError, ValueError) as error:
            answers.append({"name": name, "error": str(error)})
            print(f"{name}: ERROR {error}", flush=True)
            continue
        choice = answer["choices"][0]
        record = {
            "name": name,
            "images": files,
            "content": choice["message"].get("content"),
            "reasoning": choice["message"].get("reasoning_content"),
            "finish_reason": choice.get("finish_reason"),
            "usage": answer.get("usage"),
            "seconds": round(time.perf_counter() - started, 3),
        }
        answers.append(record)
        usage = record["usage"] or {}
        print(
            f"{name}: {usage.get('prompt_tokens')} prompt, {usage.get('completion_tokens')} out, "
            f"{record['finish_reason']}, {record['seconds']}s: {str(record['content'])[:80]!r}",
            flush=True,
        )
    args.out.write_text(
        json.dumps({"base_url": args.base_url, "model": model, "answers": answers}, indent=1) + "\n"
    )
    return 0 if all("error" not in a for a in answers) else 1


def compare(reference: Path, candidate: Path) -> int:
    ref = {a["name"]: a for a in json.loads(reference.read_text())["answers"]}
    cand = {a["name"]: a for a in json.loads(candidate.read_text())["answers"]}
    same = 0
    for name, want in ref.items():
        got = cand.get(name)
        keys = ("content", "finish_reason")
        if got is None or "error" in got or "error" in want:
            print(f"{name}: missing or failed ({(got or {}).get('error') or want.get('error')})")
            continue
        usage_want = (want.get("usage") or {})
        usage_got = (got.get("usage") or {})
        counts = all(
            usage_want.get(k) == usage_got.get(k) for k in ("prompt_tokens", "completion_tokens")
        )
        if all(want.get(k) == got.get(k) for k in keys) and counts:
            same += 1
            print(f"{name}: identical ({usage_got.get('completion_tokens')} tokens, {got['finish_reason']})")
        else:
            a, b = str(want.get("content")), str(got.get("content"))
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(
                f"{name}: DIFFERENT prompt {usage_want.get('prompt_tokens')}/{usage_got.get('prompt_tokens')}, "
                f"out {usage_want.get('completion_tokens')}/{usage_got.get('completion_tokens')}, "
                f"first text difference at char {at}: {a[at:at + 40]!r} vs {b[at:at + 40]!r}"
            )
    print(f"{same} of {len(ref)} answers identical")
    return 0 if same == len(ref) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", help="the model id to send (default: the server's first)")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--python-ar", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("REFERENCE", "CANDIDATE"))
    args = parser.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not (args.base_url and args.images and args.out):
        parser.error("--base-url, --images and --out are required to run the set")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
