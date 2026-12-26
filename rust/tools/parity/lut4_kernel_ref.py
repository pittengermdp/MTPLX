"""Python's ``lut4_lm`` kernels on seeded inputs, for the Rust port's.

Writes ``lut4-kernel-ref.json`` beside this script; ``cargo test -p mtplx-mlx
lut4`` reads it. Nothing here loads a model or reads a pack. It needs the
MTPLX runtime venv's MLX, a GPU with tensor units (M5), and this checkout on
``PYTHONPATH``:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/lut4_kernel_ref.py

Each case builds a ``Lut4SwitchLinear`` of ``EXPERTS`` experts (packed
codes, float16 scales, int8 signs) and draws inputs and router indices from
MLX's seeded generator, as ``lut4_mm_ref.py`` does (the Rust test draws the
same bits). It then calls the module as ``SwitchGLU`` calls it, which on this
GPU runs the stock arm's kernels: the FWHT32 kernel and the tile kernel of
``prefill_moe_tiles``, through ``down`` or ``switch_down``. It records:

- the SHA-256 of every input, as little-endian bytes in row-major order,
  floating types widened to float32 (exact for float16 and bfloat16), integers
  at their own width;
- the SHA-256 of the output's 16-bit values in row-major order, and the first
  64 of them as four hex digits each;
- the tile plan Python's ``plan`` picks for the call;
- the SHA-256 of the Metal text the kernels are built from: the tile
  kernel's header (MLX's headers as ``moe_sorted_gather_nax._mlx_headers``
  assembles them, then ``_LUT4_HEADER``), its body, and the FWHT32 kernel's
  body.

The calls have three forms:

- ``token``: gate and up, unsorted. ``x`` is ``[T, 1, 1, in]`` and the indices
  ``[T, 8]``; pair ``p`` reads token ``p // 8`` through a row map (``sort_rows``).
- ``pair``: down, unsorted. ``x`` is ``[T, 8, 1, in]``, one row per pair.
- ``sorted``: from 64 pairs. The token rows are copied in expert order, as
  ``SwitchGLU``'s ``_gather_sort`` copies them, and read without a map
  (``switch_down``).

The widths are the gate and up width (2,048 inputs, outputs narrowed to 128)
and down's (512 inputs, outputs narrowed to 256). The pair counts are 8, 32,
72, 3,064 and 3,072, either side of where ``plan`` widens the tiles: 48 pairs
an expert, 3,072 over 64 experts. Further cases cover no signs, no rotation,
groups of 64, and float16 rows, which take the kernel's half-precision decode.

The ``e256`` cases are at the pack's own shapes: 256 experts, gate and up
2,048 to 512, down 512 to 2,048, from one token to 16,384 pairs, either side of
12,288 (48 pairs an expert). Their codes are drawn as two 16-bit halves (a
4-bit draw of 134 MB of codes would need 1 GB), and their weight and scales
digests cover the first ``digest_head`` values only.

This is Python's arm under ``stock.env``, the port's parity reference:
``MTPLX_FUSED_GATE_UP=0`` and ``MTPLX_PREFILL_MOE_FUSED_OUT_H32=0``. For a
``lut4_lm`` pack production fuses gate and up into one paired launch and
the down rotation into the launch before it, which these cases do not run.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx import nax_detect
from mtplx.kernels import library_headers, moe_sorted_gather_nax, prefill_moe_tiles
from mtplx.models.qwen4_exp import Lut4SwitchLinear

EXPERTS = 64
TOP_K = 8
GATE = dict(inputs=2048, outputs=128)
DOWN = dict(inputs=512, outputs=256)
HEAD = 1 << 20
GATE_E256 = dict(inputs=2048, outputs=512, experts=256, draw="halves", digest_head=HEAD)
DOWN_E256 = dict(inputs=512, outputs=2048, experts=256, draw="halves", digest_head=HEAD)

CASES = [
    dict(name="gate-one-token", **GATE, tokens=1, form="token", seed=1100),
    dict(name="gate-mtp3", **GATE, tokens=4, form="token", seed=1200),
    dict(name="gate-block8-sorted", **GATE, tokens=9, form="sorted", seed=1300),
    dict(name="down-one-token", **DOWN, tokens=1, form="pair", seed=1400),
    dict(name="down-mtp3", **DOWN, tokens=4, form="pair", seed=1500),
    dict(name="down-block8-sorted", **DOWN, tokens=9, form="sorted", seed=1600),
    dict(name="gate-3064-sorted", **GATE, tokens=383, form="sorted", seed=1700),
    dict(name="gate-3072-sorted", **GATE, tokens=384, form="sorted", seed=1800),
    dict(name="down-3072-sorted", **DOWN, tokens=384, form="sorted", seed=1900),
    dict(name="gate-3072-unsorted", **GATE, tokens=384, form="token", seed=2000),
    dict(name="gate-signless", **GATE, tokens=4, form="token", seed=2100, signs=False),
    dict(name="gate-unrotated", **GATE, tokens=4, form="token", seed=2200,
         hadamard_block=0, signs=False),
    dict(name="down-group64", **DOWN, tokens=4, form="pair", seed=2300, group_size=64),
    dict(name="gate-f16", **GATE, tokens=4, form="token", seed=2400, dtype="float16"),
    dict(name="gate-e256-one-token", **GATE_E256, tokens=1, form="token", seed=3100),
    dict(name="down-e256-mtp3", **DOWN_E256, tokens=4, form="pair", seed=3200),
    dict(name="gate-e256-block8-sorted", **GATE_E256, tokens=9, form="sorted", seed=3300),
    dict(name="gate-e256-12280-sorted", **GATE_E256, tokens=1535, form="sorted", seed=3400),
    dict(name="gate-e256-12288-sorted", **GATE_E256, tokens=1536, form="sorted", seed=3500),
    dict(name="down-e256-16384-unsorted", **DOWN_E256, tokens=2048, form="pair", seed=3600),
]
DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16}


def digest(x: mx.array, head: int | None = None) -> str:
    if head is not None:
        x = x.flatten()[:head]
    if x.dtype in (mx.bfloat16, mx.float16, mx.float32):
        x = x.astype(mx.float32)
    mx.eval(x)
    return hashlib.sha256(np.ascontiguousarray(np.array(x)).tobytes()).hexdigest()


def bits16(x: mx.array) -> np.ndarray:
    """The 16-bit values of a bf16 or f16 array, row-major."""

    if x.dtype == mx.bfloat16:
        return (np.array(x.astype(mx.float32)).view(np.uint32) >> 16).astype(np.uint16).ravel()
    assert x.dtype == mx.float16
    return np.ascontiguousarray(np.array(x)).view(np.uint16).ravel()


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def key(seed: int) -> mx.array:
    return mx.random.key(seed)


def draw(case: dict):
    seed, inputs, outputs = case["seed"], case["inputs"], case["outputs"]
    group = case.get("group_size", 32)
    experts = case.get("experts", EXPERTS)
    if case.get("draw") == "halves":
        shape = (experts, outputs, inputs // 8)
        low = mx.random.randint(0, 1 << 16, shape, dtype=mx.uint32, key=key(seed))
        high = mx.random.randint(0, 1 << 16, shape, dtype=mx.uint32, key=key(seed + 5))
        weight = low | (high << 16)
    else:
        nibbles = mx.random.randint(
            0, 16, (experts, outputs, inputs // 8, 8), dtype=mx.uint32, key=key(seed)
        )
        weight = (nibbles << mx.arange(0, 32, 4, dtype=mx.uint32)).sum(axis=-1)
    scales = mx.random.uniform(
        0.01, 0.04, (experts, outputs, inputs // group), key=key(seed + 1)
    ).astype(mx.float16)
    signs = (mx.random.randint(0, 2, (inputs,), key=key(seed + 2)) * 2 - 1).astype(mx.int8)
    rows = case["tokens"] * (TOP_K if case["form"] == "pair" else 1)
    dtype = DTYPES[case.get("dtype", "bfloat16")]
    x = mx.random.normal((rows, inputs), key=key(seed + 3)).astype(dtype)
    indices = mx.random.randint(
        0, experts, (case["tokens"], TOP_K), key=key(seed + 4)
    ).astype(mx.uint32)
    return weight, scales, signs, x, indices


def run_case(case: dict) -> dict:
    weight, scales, signs, x, indices = draw(case)
    hb = case.get("hadamard_block", 32)
    with_signs = case.get("signs", True)
    experts = case.get("experts", EXPERTS)
    head = case.get("digest_head")
    module = Lut4SwitchLinear(
        case["inputs"],
        case["outputs"],
        experts,
        group_size=case.get("group_size", 32),
        hadamard_block=hb,
        has_signs=with_signs,
        lut4_weight=weight,
        scales=scales,
        hadamard_in_signs=signs if with_signs else None,
    )
    tokens, inputs = case["tokens"], case["inputs"]
    calls = prefill_moe_tiles.stats()["down_calls"]
    if case["form"] == "token":
        out = module(x.reshape(tokens, 1, 1, inputs), indices)
        want_shape = (tokens, TOP_K, 1, case["outputs"])
    elif case["form"] == "pair":
        out = module(x.reshape(tokens, TOP_K, 1, inputs), indices)
        want_shape = (tokens, TOP_K, 1, case["outputs"])
    else:
        flat = indices.flatten()
        order = mx.argsort(flat)
        rows = x.reshape(tokens, 1, inputs)[order // TOP_K]
        out = module(rows, flat[order], sorted_indices=True)
        want_shape = (tokens * TOP_K, 1, case["outputs"])
    mx.eval(out)
    assert prefill_moe_tiles.stats()["down_calls"] == calls + 1, "the kernels did not run"
    assert out.shape == want_shape and out.dtype == x.dtype, (out.shape, out.dtype)
    values = bits16(out)
    tiling = prefill_moe_tiles.plan(tokens * TOP_K, experts, paired=False, bits=4)
    return {
        **case,
        "plan": list(tiling[:3]) + [int(tiling.db), tiling.tx],
        "digests": {
            "weight": digest(weight, head),
            "scales": digest(scales, head),
            "signs": digest(signs),
            "x": digest(x),
            "indices": digest(indices),
        },
        "out_shape": list(out.shape),
        "out_sha256": hashlib.sha256(values.astype("<u2").tobytes()).hexdigest(),
        "out_head": "".join(f"{v:04x}" for v in values[:64]),
    }


def main() -> None:
    assert nax_detect.nax_available(), "the tile kernel recorded here needs tensor units"
    for name in (
        prefill_moe_tiles.ENV_PLAN,
        prefill_moe_tiles.ENV_PLAN_DOWN,
        prefill_moe_tiles.ENV_PLAN_GATEUP,
        prefill_moe_tiles.ENV_ONE_EXPERT_VIEW,
    ):
        assert not os.environ.get(name), f"unset {name} to record the default launch"
    headers = moe_sorted_gather_nax._mlx_headers()
    assert headers is not None
    result = {
        "mlx": mx.__version__,
        "experts": EXPERTS,
        "top_k": TOP_K,
        "metal": {
            "tile_header": text_digest(headers + "\n" + prefill_moe_tiles._LUT4_HEADER),
            # What Python wraps around integral_constant.h for Metal before 3.2 (macOS 14).
            "header_shim": {
                "before": library_headers._METAL_31_REMOVE_ADDRSPACE_PRE,
                "after": library_headers._METAL_31_REMOVE_ADDRSPACE_POST,
            },
            "tile_source": text_digest(prefill_moe_tiles._SOURCE_DIRECT_STATIC),
            "lut4_header": text_digest(prefill_moe_tiles._LUT4_HEADER),
            "fwht32_source": text_digest(prefill_moe_tiles._FWHT32_VEC_SRC),
        },
        "cases": [run_case(case) for case in CASES],
    }
    path = Path(__file__).with_name("lut4-kernel-ref.json")
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {path}: {len(CASES)} cases on MLX {mx.__version__}")


if __name__ == "__main__":
    main()
