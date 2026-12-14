"""Record Python's encoding of image conversations for the Rust encoder test.

Writes `rust/tools/vision/encode-image-ref.json`: for each case its messages,
the ids `encode_qwen4_chat` gives (one `<|image_pad|>` per image, between
`<|vision_start|>` and `<|vision_end|>`), and the order the server's
`_qwen4_extract_images_ordered` collects the images in (as indices into the
case's image URLs), which is the order their pads take tower rows.

Run with the runtime venv from the repository root:

    PYTHONPATH=. "$PY" -B rust/tools/vision/make_encode_image_ref.py
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from mtplx.runtime import _load_tokenizer_resilient, load_config
from mtplx.server.openai import _qwen4_extract_images_ordered
from mtplx.tokenizers.qwen4_encoder import encode_qwen4_chat

PACK = Path(
    os.environ.get(
        "MTPLX_PARITY_PACK",
        os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"),
    )
)


def url(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode(name.encode()).decode()


def cases() -> list[dict]:
    a, b, c = url("image-a"), url("image-b"), url("image-c")
    return [
        {
            "name": "one-image",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this picture?"},
                        {"type": "image_url", "image_url": {"url": a}},
                    ],
                }
            ],
            "urls": [a],
        },
        {
            "name": "two-images-plain-keys",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": a},
                        "Compare it with",
                        {"image_url": b},
                    ],
                },
            ],
            "urls": [a, b],
        },
        {
            "name": "tool-results-out-of-order",
            "messages": [
                {"role": "user", "content": "Take both screenshots."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_a", "type": "function", "function": {"name": "shot", "arguments": "{}"}},
                        {"id": "call_b", "type": "function", "function": {"name": "shot", "arguments": "{}"}},
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_b",
                    "content": [{"type": "image_url", "image_url": {"url": b}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_a",
                    "content": [{"type": "image_url", "image_url": {"url": a}}],
                },
                {"role": "user", "content": [{"type": "input_image", "image_url": c}, "and this"]},
            ],
            "urls": [a, b, c],
        },
    ]


def main() -> None:
    tokenizer = _load_tokenizer_resilient(PACK, load_config(PACK))
    results = []
    for case in cases():
        encoded = encode_qwen4_chat(case["messages"], tokenizer)
        _, images = _qwen4_extract_images_ordered(case["messages"])
        payloads = [base64.b64decode(u.partition(",")[2]) for u in case["urls"]]
        results.append(
            {
                "name": case["name"],
                "messages": case["messages"],
                "urls": case["urls"],
                "prompt_ids": [int(i) for i in encoded.token_ids],
                "image_order": [payloads.index(raw) for raw in images],
            }
        )
    out = Path("rust/tools/vision/encode-image-ref.json")
    out.write_text(json.dumps({"results": results}, indent=1) + "\n")
    print(f"wrote {len(results)} cases to {out}")


if __name__ == "__main__":
    main()
