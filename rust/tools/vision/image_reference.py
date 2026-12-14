#!/usr/bin/env python3
"""Python reference for the image answers: Python's model on image_chat.py's requests.

The text checks' protocol (``rust/tools/parity/reference.py``) on image prompts.
Each of ``image_chat.REQUESTS`` is encoded with ``encode_qwen4_chat`` (thinking
off, as the chat route encodes it), its images run through the server's own
``_materialize_vision_splice`` (decode, preprocess, the tower, pad expansion and
the M-RoPE table), and ``generate_ar`` decodes ``--max-tokens`` greedy tokens
with that splice. ``--mtp-depth N`` decodes through ``generate_mtpk`` instead,
with reference.py's arguments (``--eager-verify-gates`` as there).

Python's server answers an image request only in MTP generation mode, and its
served verify computes the hyper-connection gates unlike the one-token forward
(see reference.py), so a server-to-server comparison cannot be exact; this calls
the generation functions directly, as the text reference does.

Writes the reference's schema (``results``: prompt ids before expansion, the
expanded length, output ids, text) and, under ``answers``, image_chat.py's, so
``image_chat.py --compare <this> <a server's answers>`` checks text, finish
reason and token counts. ``--encode-only`` loads no model: it records the
prompt ids, each image's grid and pad count and the expanded length (CPU only).

    PYTHONPATH=$PWD "$PY" -B rust/tools/vision/image_reference.py --pack <pack> \\
        --images <dir> --out <out.json> [--max-tokens 64] [--encode-only]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import image_chat


def _parity_reference() -> Any:
    """``rust/tools/parity/reference.py``, for its eager verify gates and reports."""
    path = Path(__file__).resolve().parent.parent / "parity" / "reference.py"
    spec = importlib.util.spec_from_file_location("parity_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encode(tokenizer: Any, messages: list[dict]) -> list[int]:
    from mtplx.tokenizers.qwen4_encoder import encode_qwen4_chat

    return [int(i) for i in encode_qwen4_chat(messages, tokenizer, enable_thinking=False).token_ids]


def _grids_only(pack: Path, images: list[bytes]) -> list[dict]:
    """Each image's grid and pad count, from decoding and preprocessing alone."""
    from mtplx.vision.processing import decode_image, image_pad_token_count, preprocess_images

    config = json.loads((pack / "preprocessor_config.json").read_text(encoding="utf-8"))
    out = []
    for raw in images:
        _, grids = preprocess_images([decode_image(raw)], config)
        out.append({"grid": [int(x) for x in grids[0]], "pads": int(image_pad_token_count(grids[0]))})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--mtp-depth", type=int, default=0)
    parser.add_argument("--eager-verify-gates", action="store_true")
    args = parser.parse_args()

    from mtplx.server.openai import (
        _expand_image_pads,
        _materialize_vision_splice,
        _qwen4_extract_images_ordered,
    )
    from mtplx.vision import vision_spec_for_model_dir

    reference = _parity_reference()
    if args.eager_verify_gates:
        reference._use_eager_verify_gates()
    spec = vision_spec_for_model_dir(str(args.pack))
    if spec is None:
        parser.error(f"{args.pack} has no vision tower")

    runtime = None
    reports: dict[str, Any] = {}
    if args.encode_only:
        tokenizer = reference._load_tokenizer(args.pack)
    else:
        from mtplx.runtime import load

        started = time.perf_counter()
        # Python splices image rows only through the MTP-patched runtime
        # (forward_ar refuses input embeddings otherwise), so both arms load
        # it; the one-token arm then decodes without the head.
        runtime = load(args.pack, mtp=True)
        print(f"loaded in {time.perf_counter() - started:.1f}s", file=sys.stderr)
        tokenizer = runtime.tokenizer
        reports = reference._installed_reports(runtime)
        if args.eager_verify_gates:
            reports["eager_verify_gates"] = "qwen4_exp._verify_inject and _verify_silu_div run eagerly"
    # What _materialize_vision_splice reads of the server's state: the pack
    # (for the vision spec) and the runtime.
    state = types.SimpleNamespace(args=types.SimpleNamespace(model=str(args.pack)), runtime=runtime)

    results: list[dict[str, Any]] = []
    answers: list[dict[str, Any]] = []
    for name, files, question in image_chat.REQUESTS:
        messages = [{"role": "user", "content": image_chat._content(args.images, files, question)}]
        prompt_ids = _encode(tokenizer, messages)
        _, images = _qwen4_extract_images_ordered(messages)
        entry: dict[str, Any] = {"name": name, "images": files, "prompt_ids": prompt_ids}
        if runtime is None:
            grids = _grids_only(args.pack, list(images))
            expanded = _expand_image_pads(
                prompt_ids,
                image_pad_id=int(spec.image_token_id),
                pad_counts=[g["pads"] for g in grids],
            )
            entry.update(image_grids=grids, expanded_len=len(expanded))
            print(f"{name}: {len(prompt_ids)} ids, {len(expanded)} expanded", file=sys.stderr)
            results.append(entry)
            continue

        from mtplx.generation import generate_ar, generate_mtpk
        from mtplx.sampling import SamplerConfig

        splice = None
        expanded = prompt_ids
        if images:
            expanded, splice = _materialize_vision_splice(state, list(images), prompt_ids)
            entry["image_grids"] = [
                {"grid": [int(x) for x in grid], "pads": int(pads)}
                for grid, pads in zip(splice.image_grids, splice.pad_counts)
            ]
            entry["mrope_delta"] = int(splice.mrope_delta)
        sampler = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
        started = time.perf_counter()
        if args.mtp_depth:
            out = generate_mtpk(
                runtime,
                list(expanded),
                max_tokens=args.max_tokens,
                sampler=sampler,
                speculative_depth=args.mtp_depth,
                seed=0,
                stop_token_ids=None,
                mtp_hidden_variant="post_norm",
                mtp_cache_policy="persistent",
                mtp_history_policy="committed",
                verify_strategy="batched",
                speculation_mode="mtp",
                vision_splice=splice,
            )
        else:
            out = generate_ar(
                runtime,
                list(expanded),
                max_tokens=args.max_tokens,
                sampler=sampler,
                seed=0,
                stop_token_ids=None,
                vision_splice=splice,
            )
        entry.update(
            expanded_len=len(expanded),
            output_ids=[int(t) for t in out.tokens],
            text=out.text,
            finish_reason=out.finish_reason,
            seconds=round(time.perf_counter() - started, 3),
        )
        results.append(entry)
        answers.append(
            {
                "name": name,
                "content": out.text,
                "reasoning": None,
                "finish_reason": out.finish_reason,
                "usage": {"prompt_tokens": len(expanded), "completion_tokens": len(out.tokens)},
            }
        )
        print(f"{name}: {len(expanded)} prompt, {len(out.tokens)} out: {out.text[:60]!r}", file=sys.stderr)

    document = {
        "environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("MTPLX_")},
        "installed": reports,
        "pack": str(args.pack),
        "mode": f"generate_mtpk depth {args.mtp_depth}" if args.mtp_depth else "generate_ar",
        "results": results,
        "answers": answers,
    }
    args.out.write_text(json.dumps(document, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
