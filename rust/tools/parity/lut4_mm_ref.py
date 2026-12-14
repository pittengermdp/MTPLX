"""Python's float32 ``lut4_lm`` reference on seeded inputs, for the Rust port's.

Writes ``lut4-mm-ref.json`` beside this script; ``cargo test -p mtplx-mlx lut4``
reads it. Nothing here loads a model or reads a pack. It needs the MTPLX runtime
venv's MLX and this checkout on ``PYTHONPATH``:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/lut4_mm_ref.py

Each case draws a projection of ``EXPERTS`` experts (packed codes, float16
scales, int8 signs), bf16 inputs and expert indices from MLX's seeded generator
(the Rust test draws the same bits), runs ``_lut4_indexed_mm_ref``
(``mtplx/models/qwen4_exp.py:3248``) and records:

- the SHA-256 of every input, as little-endian bytes in row-major order,
  floating types widened to float32 (exact for float16 and bfloat16), integers
  at their own width;
- every output's bf16 bits, four hex digits each, in row-major order.

The cases are shaped like the routed-pair calls of Python's stock arm, at gate
and up's width (2,048 inputs) and down's (512): one token (8 pairs), MTP3 (32)
and a block-8 batch (72, sorted by expert, as ``SwitchGLU`` sorts from 64
pairs), plus a rotation without signs, no rotation and groups of 64. The sorted
case reads its rows through a row map where the stock arm passes copied rows
without one; the rotation works row by row and each expert multiplies the same
rows, so both give the same bits. The outputs are narrowed to 32 or 64 to keep
the file small.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.models.qwen4_exp import _lut4_indexed_mm_ref

EXPERTS = 16
TOP_K = 8

# rows: "token" (TOP_K pairs per input row, pair p reads row p // TOP_K),
# "sorted" (the same pairs sorted by expert, then pair), or "pair" (one input
# row per pair, down's form, no row map).
CASES = [
    dict(name="gate-one-token", inputs=2048, outputs=32, group_size=32,
         hadamard_block=32, signs=True, pairs=8, rows="token", seed=100),
    dict(name="gate-mtp3", inputs=2048, outputs=32, group_size=32,
         hadamard_block=32, signs=True, pairs=32, rows="token", seed=200),
    dict(name="gate-block8-sorted", inputs=2048, outputs=32, group_size=32,
         hadamard_block=32, signs=True, pairs=72, rows="sorted", seed=300),
    dict(name="down-one-token", inputs=512, outputs=64, group_size=32,
         hadamard_block=32, signs=True, pairs=8, rows="pair", seed=400),
    dict(name="down-block8", inputs=512, outputs=64, group_size=32,
         hadamard_block=32, signs=True, pairs=72, rows="pair", seed=500),
    dict(name="gate-signless", inputs=2048, outputs=32, group_size=32,
         hadamard_block=32, signs=False, pairs=8, rows="token", seed=600),
    dict(name="gate-unrotated", inputs=2048, outputs=32, group_size=32,
         hadamard_block=0, signs=False, pairs=8, rows="token", seed=700),
    dict(name="down-group64", inputs=512, outputs=64, group_size=64,
         hadamard_block=32, signs=True, pairs=8, rows="pair", seed=800),
]


def digest(x: mx.array) -> str:
    if x.dtype in (mx.bfloat16, mx.float16, mx.float32):
        x = x.astype(mx.float32)
    mx.eval(x)
    return hashlib.sha256(np.ascontiguousarray(np.array(x)).tobytes()).hexdigest()


def key(seed: int) -> mx.array:
    return mx.random.key(seed)


def draw(case: dict) -> tuple[mx.array, ...]:
    seed, inputs, outputs = case["seed"], case["inputs"], case["outputs"]
    pairs = case["pairs"]
    nibbles = mx.random.randint(
        0, 16, (EXPERTS, outputs, inputs // 8, 8), dtype=mx.uint32, key=key(seed)
    )
    weight = (nibbles << mx.arange(0, 32, 4, dtype=mx.uint32)).sum(axis=-1)
    scales = mx.random.uniform(
        0.01, 0.04, (EXPERTS, outputs, inputs // case["group_size"]), key=key(seed + 1)
    ).astype(mx.float16)
    signs = (mx.random.randint(0, 2, (inputs,), key=key(seed + 2)) * 2 - 1).astype(mx.int8)
    rows = pairs if case["rows"] == "pair" else pairs // TOP_K
    x = mx.random.normal((rows, inputs), key=key(seed + 3)).astype(mx.bfloat16)
    indices = mx.random.randint(0, EXPERTS, (pairs,), key=key(seed + 4))
    return weight, scales, signs, x, indices


def run_case(case: dict) -> dict:
    weight, scales, signs, x, indices = draw(case)
    drawn = [int(v) for v in indices.tolist()]
    pairs = list(range(case["pairs"]))
    if case["rows"] == "pair":
        idx, row_map = drawn, None
    elif case["rows"] == "token":
        idx, row_map = drawn, [p // TOP_K for p in pairs]
    else:
        order = sorted(pairs, key=lambda p: (drawn[p], p))
        idx, row_map = [drawn[p] for p in order], [p // TOP_K for p in order]
    out = _lut4_indexed_mm_ref(
        x,
        weight,
        scales,
        mx.array(idx, dtype=mx.int32),
        group_size=case["group_size"],
        signs=signs if case["signs"] else None,
        hadamard_block=case["hadamard_block"],
        sign_mode="pre",
        row_map=None if row_map is None else mx.array(row_map, dtype=mx.int32),
    )
    assert out.dtype == mx.bfloat16 and out.shape == (case["pairs"], case["outputs"])
    bits = (np.array(out.astype(mx.float32)).view(np.uint32) >> 16).astype(np.uint16)
    return {
        **case,
        "digests": {
            "weight": digest(weight),
            "scales": digest(scales),
            "signs": digest(signs),
            "x": digest(x),
            "indices": digest(indices),
        },
        "out": "".join(f"{b:04x}" for b in bits.ravel()),
    }


def main() -> None:
    result = {
        "mlx": mx.__version__,
        "experts": EXPERTS,
        "top_k": TOP_K,
        "cases": [run_case(case) for case in CASES],
    }
    path = Path(__file__).with_name("lut4-mm-ref.json")
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {path}: {len(CASES)} cases on MLX {mx.__version__}")


if __name__ == "__main__":
    main()
