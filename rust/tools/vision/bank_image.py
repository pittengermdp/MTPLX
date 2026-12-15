#!/usr/bin/env python3
"""Check the session bank's image keys on a running server.

Five greedy chat requests (temperature 0, thinking off), each in a named
session (``x-mtplx-session-id``), on the image set ``make_image_set.py``
writes:

- ``small-1``, ``small-2``: ``rgb.png`` and a question, twice in one session.
  The second must restore past the image (a hit): the bank keys the image by
  its content, so the same image matches.
- ``cmyk``: ``cmyk.jpg`` with the same question in a new session. Its grid
  gives as many pads as ``rgb.png``'s, so its token ids equal ``small-1``'s;
  only the keyed view tells the images apart, and it must miss.
- ``photo-1``, ``photo-2``: ``photo.png`` twice in a third session; the second
  must hit.

``--compare`` checks a banked run against a run on a server without a bank
(``--no-session-bank``): every answer identical, and the hits and the miss
above.

    python rust/tools/vision/bank_image.py --base-url http://127.0.0.1:8097 \\
        --images <dir> --out banked.json
    python rust/tools/vision/bank_image.py --compare banked.json cold.json

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from image_chat import _content, _model_id

QUESTION = "What colors do you see in this image?"
PHOTO = "Describe this image in detail."

# (name, session, image file, question)
STEPS = [
    ("small-1", "vbank-small", "rgb.png", QUESTION),
    ("small-2", "vbank-small", "rgb.png", QUESTION),
    ("cmyk", "vbank-cmyk", "cmyk.jpg", QUESTION),
    ("photo-1", "vbank-photo", "photo.png", PHOTO),
    ("photo-2", "vbank-photo", "photo.png", PHOTO),
]
# The steps that must restore past their image, and the one that must miss.
HITS = ("small-2", "photo-2")
MISSES = ("cmyk",)

STATS = ("session_cache_hit", "cache_miss_reason", "cached_tokens", "new_prefill_tokens")


def _post(base_url: str, body: dict, session: str, timeout: float) -> dict:
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-mtplx-session-id": session},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def run(args: argparse.Namespace) -> int:
    model = _model_id(args.base_url, args.timeout)
    answers = []
    for name, session, image, question in STEPS:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": _content(args.images, [image], question)}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        try:
            answer = _post(args.base_url, body, session, args.timeout)
        except (urllib.error.URLError, OSError, ValueError) as error:
            answers.append({"name": name, "error": str(error)})
            print(f"{name}: ERROR {error}", flush=True)
            continue
        choice = answer["choices"][0]
        stats = answer.get("mtplx_stats") or {}
        record = {
            "name": name,
            "session": session,
            "image": image,
            "content": choice["message"].get("content"),
            "finish_reason": choice.get("finish_reason"),
            "usage": answer.get("usage"),
            "bank": {key: stats.get(key) for key in STATS},
        }
        answers.append(record)
        print(
            f"{name}: {(record['usage'] or {}).get('prompt_tokens')} prompt, bank "
            f"{record['bank']}: {str(record['content'])[:60]!r}",
            flush=True,
        )
    args.out.write_text(
        json.dumps({"base_url": args.base_url, "model": model, "answers": answers}, indent=1) + "\n"
    )
    return 0 if all("error" not in a for a in answers) else 1


def compare(banked: Path, cold: Path) -> int:
    ran = {a["name"]: a for a in json.loads(banked.read_text())["answers"]}
    want = {a["name"]: a for a in json.loads(cold.read_text())["answers"]}
    failures = 0
    for name, _, _, _ in STEPS:
        got, ref = ran.get(name), want.get(name)
        if got is None or ref is None or "error" in got or "error" in ref:
            print(f"{name}: missing or failed")
            failures += 1
            continue
        bank = got["bank"]
        same = (got["content"], got["finish_reason"]) == (ref["content"], ref["finish_reason"])
        hit = bank.get("session_cache_hit") is True
        verdict = []
        if not same:
            verdict.append("answer differs from the cold run")
        if name in HITS and not hit:
            verdict.append("no restore")
        if name in MISSES and hit:
            verdict.append("restored another image's rows")
        failures += bool(verdict)
        print(
            f"{name}: {'; '.join(verdict) or 'ok'} (hit {bank.get('session_cache_hit')}, "
            f"cached {bank.get('cached_tokens')} of "
            f"{(got.get('usage') or {}).get('prompt_tokens')}, miss reason "
            f"{bank.get('cache_miss_reason')})"
        )
    print(f"{len(STEPS) - failures} of {len(STEPS)} steps as expected")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BANKED", "COLD"))
    args = parser.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not (args.base_url and args.images and args.out):
        parser.error("--base-url, --images and --out are required to run the steps")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
