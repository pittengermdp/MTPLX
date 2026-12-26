"""Python's block drafter kernels (``mtplx/block_draft/kernels.py``) as text and as bits, for the Rust port.

Writes ``block-draft-ref.json`` beside this script and the Metal files under
``rust/crates/mtplx-qwen4/src/block_kernels/``. Nothing here loads a model or reads a pack. It needs the MTPLX
runtime venv's MLX, a GPU with tensor units (M5) and this checkout on ``PYTHONPATH``:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/block_draft_ref.py

``--check`` writes nothing and exits 1 when Python's kernels no longer match what is on disk.

**The text is Python's but for named changes** (``CHANGES``), each applied exactly as often as it says, so a change of
Python's text fails here instead of passing by. Python compiles one text per row count and per ring capacity; the
port's ring grows with its history, so its kernels read those two sizes from the arrays. The attention keeps its
tensor-unit branch only: the port runs MLX's attention on a GPU without them.

**The bits are the launches' outputs** at the shipped drafter's shapes, on seeded inputs the Rust test draws again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.block_draft import kernels as k

HERE = Path(__file__).resolve().parent
OUT = HERE / "block-draft-ref.json"
KERNELS = HERE.parents[1] / "crates/mtplx-qwen4/src/block_kernels"

HEADS, KV_HEADS, HEAD_DIM, HIDDEN = 16, 2, 128, 2048
KERNEL, GROUP, WINDOW = 2, 16, 2048
EPS, BASE = 1e-6, 1e7
BF16 = mx.bfloat16

#: What a tile of 32 and of 64 query rows makes of the attention's sizes.
HOLES = {
    "TILE": (32, 64),
    "THREADS": (128, 256),
    "SIMDGROUPS": (4, 8),
    "STAGED": (4096, 8192),
    "BYTES": (20992, 25600),
    "STRIDE": (8, 16),
    "PASSES": (4, 2),
}

#: ``(from, to, times)`` by file.
CHANGES = {
    "attend.metal": [("size_t(RING_CAP) * 128u", "size_t(ring_k_shape[2]) * 128u", 1)],
    "query_key_value.metal": [("uint(BLOCK_SIZE)", "uint(qkv_shape[1])", 1), ("BLOCK_SIZE", "rows", 1)],
    "key_value.metal": [("uint(ROWS)", "uint(kv_shape[1])", 3), ("ROWS", "rows", 2)],
    "convolve.metal": [("uint(ROWS)", "uint(x_shape[1])", 1), ("ROWS", "rows", 1)],
}


def attention() -> str:
    scale = f"{HEAD_DIM**-0.5 * k._RING_GQA_LOG2E:.9e}f"
    texts = [k._build_ring_gqa_split_source(scale, bm=bm, split_out=True) for bm in HOLES["TILE"]]
    texts = [re.sub(r"#if MTPLX_RING_GQA_HAS_MPP\n(.*)#else\n.*#endif\n", r"\1", t, flags=re.DOTALL) for t in texts]
    small, large = (re.split(r"(\d+)", text) for text in texts)
    assert len(small) == len(large)
    named = {pair: f"@{name}@" for name, pair in HOLES.items()}
    out = "".join(a if a == b else named[int(a), int(b)] for a, b in zip(small, large))
    for index, text in enumerate(texts):
        filled = out
        for name, pair in HOLES.items():
            filled = filled.replace(f"@{name}@", str(pair[index]))
        assert filled == text, "the template does not give back Python's text"
    return out


def attention_header() -> str:
    helpers = k._ring_gqa_split_header(True).split("using namespace metal;\n", 1)[1]
    includes = "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    return f"{includes}using namespace metal;\n{helpers}"


def files() -> dict[str, str]:
    plain, summed = k._GATED_CONV_TAIL_PLAIN.strip("\n"), k._GATED_CONV_TAIL_RES.strip("\n")
    tail = f"    if (ADDS) {{\n    {summed}\n    }} else {{\n    {plain}\n    }}\n"
    texts = {
        "attend.metal": attention(),
        "attend.h.metal": attention_header(),
        "combine.metal": k._RING_GQA_COMBINE_SRC,
        "combine.h.metal": k._RING_GQA_COMBINE_HEADER.split("using namespace metal;\n", 1)[1],
        "query_key_value.metal": k._QKV_SPLIT_NORM_ROPE_SRC,
        "key_value.metal": k._KV_SPLIT_NORM_ROPE_SRC,
        "convolve.metal": k._GATED_CONV_BODY + tail,
    }
    for name, changes in CHANGES.items():
        for old, new, times in changes:
            if texts[name].count(old) != times:
                raise SystemExit(f"{name}: {texts[name].count(old)} of {old!r}, not {times}")
            texts[name] = texts[name].replace(old, new)
    return {name: text.strip("\n") + "\n" for name, text in texts.items()}


def normal(shape: tuple[int, ...], seed: int) -> mx.array:
    return mx.random.normal(shape, dtype=mx.float32, key=mx.random.key(seed)).astype(BF16)


def digest(x: mx.array) -> str:
    raw = mx.view(x, mx.uint16)
    mx.eval(raw)
    return hashlib.sha256(np.ascontiguousarray(np.array(raw)).tobytes()).hexdigest()


def scalar(value: int) -> mx.array:
    return mx.array([value], dtype=mx.int32)


def attention_case(rows: int, held: int, capacity: int, seed: int) -> dict:
    out = k.ring_gqa_attention(
        normal((1, rows, HEADS, HEAD_DIM), seed),
        normal((1, KV_HEADS, capacity, HEAD_DIM), seed + 1), normal((1, KV_HEADS, capacity, HEAD_DIM), seed + 2),
        normal((1, rows, KV_HEADS, HEAD_DIM), seed + 3), normal((1, rows, KV_HEADS, HEAD_DIM), seed + 4),
        scalar(0), scalar(held), scalar(held), window=WINDOW, causal=True,
    )
    return dict(rows=rows, held=held, capacity=capacity, seed=seed, out=digest(out))


def split_case(rows: int, position: int, seed: int) -> dict:
    norms = normal((HEAD_DIM,), seed + 1), normal((HEAD_DIM,), seed + 2)
    shape = dict(num_kv_heads=KV_HEADS, head_dim=HEAD_DIM, rms_eps=EPS, rope_base=BASE)
    qkv = k.qkv_split_norm_rope(
        normal((1, rows, (HEADS + 2 * KV_HEADS) * HEAD_DIM), seed), *norms, scalar(position), num_heads=HEADS, **shape
    )
    kv = k.kv_split_norm_rope(
        normal((1, rows, 2 * KV_HEADS * HEAD_DIM), seed + 3), norms[1], scalar(position), **shape
    )
    return dict(rows=rows, position=position, seed=seed, qkv=[digest(x) for x in qkv], kv=[digest(x) for x in kv])


def convolution_case(rows: int, side: int, adds: bool, seed: int) -> dict:
    out = k.gated_conv_causal(
        normal((1, rows, HIDDEN), seed), normal((2, KERNEL, HIDDEN), seed + 1),
        normal((rows, 2, KERNEL, HIDDEN // GROUP), seed + 2), side=side, kernel_size=KERNEL, group_size=GROUP,
        residual=normal((1, rows, HIDDEN), seed + 3) if adds else None,
    )
    return dict(rows=rows, side=side, adds=adds, seed=seed, out=digest(out))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with what is on disk; write nothing")
    args = parser.parse_args()
    assert k.ring_gqa_split_enabled(), "a GPU with tensor units"

    texts = files()
    # Python splits a tile's keys by the ring's capacity and window: a capacity of a window or more splits as the
    # port does. Histories: none, inside a tile, inside the window, past it.
    record = dict(
        attention=[
            attention_case(rows, held, capacity, 100 * index + 7)
            for index, (rows, held, capacity) in enumerate(
                (rows, held, capacity)
                for rows in (4, 6, 8)
                for held, capacity in ((0, 2048), (19, 2048), (1500, 2048), (2047, 2304), (5000, 5120))
            )
        ],
        split=[split_case(rows, position, 5000 + 10 * rows) for rows, position in ((1, 0), (4, 77), (8, 90_000))],
        convolution=[
            convolution_case(rows, side, adds, 6000 + 10 * rows + side)
            for rows, side, adds in ((1, 0, False), (4, 0, False), (4, 1, True), (8, 1, True))
        ],
    )
    text = json.dumps(record, indent=1, sort_keys=True) + "\n"
    if args.check:
        stale = [name for name, want in texts.items() if (KERNELS / name).read_text() != want]
        if OUT.read_text() != text:
            stale.append(OUT.name)
        print("stale: " + ", ".join(stale) if stale else "Python's kernels match what is on disk")
        return 1 if stale else 0
    KERNELS.mkdir(parents=True, exist_ok=True)
    for name, want in texts.items():
        (KERNELS / name).write_text(want)
    OUT.write_text(text)
    print(f"wrote {len(texts)} kernels and {sum(map(len, record.values()))} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
