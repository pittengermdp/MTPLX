"""Python's S-Mode dense prefill W4A8 lane on seeded inputs, for the Rust port's tests.

Writes ``prefill-w4a8-ref.json`` beside this script; ``cargo test -p mtplx-qwen4
prefill_w4a8`` reads it. Nothing here loads a model. It needs the MTPLX runtime
venv's MLX 0.32.2 and this checkout on ``PYTHONPATH``, on a GPU with tensor
units (the kernels' ``mpp`` build, as S-Mode runs them on an M5):

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/prefill_w4a8_ref.py

The lane is ``prefill_w4a8_linear`` of ``mtplx/smode/prefill_w4a8.py``, called
as ``_SModeRequestSession.prefill_w4a8_scope`` (``mtplx/generation.py``) calls
it from a patched ``QuantizedLinear``: ``xor_recentered=False`` (MLX's unsigned
codes), the bits and group size of the pack, the split-K Python selects. Three
kernels: the per-row INT8 activation quantizer, the W4A8/W8A8 GEMM and, where
split-K is above one, the split-K reduction. For each kernel it builds, the
file holds its name, input and output names, row-contiguity flag and the
SHA-256 of its header and source. For each case it holds the launches (grid,
threadgroup, output shapes and dtypes), the SHA-256 of every input (drawn from
MLX's seeded generator, the weights quantized with ``mx.quantize``; the Rust
test draws the same bits) and of each stage's output: the activation codes and
scales, the GEMM's output (the projection at split-K 1, the float32 partials
above), the reduction's, and the projection. Each array is hashed as its
little-endian bytes in row-major order, floating types widened to float32
(exact for bfloat16 and float16), int8 as one byte each. It also holds
``select_w4a8_split_k`` over a table of shapes, on one die and two.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx import nax_detect
from mtplx.engine.contracts import ChipTier, ComputeMode
from mtplx.smode import prefill_w4a8 as w4a8
from mtplx.smode.profile import build_smode_profile

# The dense projections Python's scope patches on Qwen4-35B-A3B (every one
# 8-bit, group 64, bf16 scales; q/k/v are fused into ``qkv_fused`` at load and
# the MoE block has no dense gate/up/down): (name, N, K).
MODEL_SHAPES = [
    ("in_proj_qkv", 8192, 2048),
    ("in_proj_z", 4096, 2048),
    ("out_proj", 2048, 4096),  # linear_attn.out_proj and self_attn.o_proj
]

# Rows of a prefill forward: the 16-row floor, the 22 rows a 2,071-token
# prompt leaves after one 2,048-row chunk (the last token held back), 100,
# 511 (the widest forward the lane serves while the dequantize-and-GEMM lane
# takes 512 rows and up) and a full chunk (``MTPLX_QWEN4_PREFILL_DQ_GEMM=0``).
MODEL_ROWS = [16, 22, 100, 511, 2048]

# (name, N, K, bits, group, rows, dtype, nan_row, zero_row): the kernels'
# other forms. 4-bit weights at group 64 and 32, float16 and float32
# activations, and rows holding a NaN or only zeros, through the reduction
# (split-K 2) and through the GEMM's own epilogue (split-K 1).
EXTRA_CASES = [
    ("w4_g64", 2048, 4096, 4, 64, 16, "bfloat16", None, None),
    ("w4_g32", 2048, 4096, 4, 32, 100, "bfloat16", None, None),
    ("f16", 4096, 2048, 8, 64, 16, "float16", None, None),
    ("f32", 4096, 2048, 8, 64, 100, "float32", None, None),
    ("nan_splitk", 4096, 2048, 8, 64, 22, "bfloat16", 3, 5),
    ("nan_direct", 2048, 4096, 8, 64, 100, "bfloat16", 3, 5),
]

SPLIT_K_ROWS = [1, 16, 22, 31, 32, 33, 64, 100, 128, 200, 511, 512, 2048]
SPLIT_K_N = [32, 256, 512, 2048, 4096, 5120, 8192]
SPLIT_K_K = [256, 512, 2048, 4096]


def digest(x: mx.array) -> str:
    if x.dtype in (mx.bfloat16, mx.float16, mx.float32):
        x = x.astype(mx.float32)
    mx.eval(x)
    return hashlib.sha256(np.ascontiguousarray(np.array(x)).tobytes()).hexdigest()


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def normal(shape, seed: int, dtype: str) -> mx.array:
    x = mx.random.normal(shape, key=mx.random.key(seed))
    return x.astype(getattr(mx, dtype))


KERNELS: dict[str, dict] = {}
LAUNCHES: list[dict] = []
_real_metal_kernel = mx.fast.metal_kernel


def _recording_metal_kernel(**kw):
    KERNELS[kw["name"]] = {
        "input_names": list(kw["input_names"]),
        "output_names": list(kw["output_names"]),
        "ensure_row_contiguous": bool(kw.get("ensure_row_contiguous", True)),
        "header_sha256": text_digest(kw.get("header", "")),
        "source_sha256": text_digest(kw["source"]),
    }
    kernel = _real_metal_kernel(**kw)
    name = kw["name"]

    def launch(**call):
        outputs = kernel(**call)
        LAUNCHES.append(
            {
                "name": name,
                "grid": list(call["grid"]),
                "threadgroup": list(call["threadgroup"]),
                "template": [[k, int(v)] for k, v in call.get("template", [])],
                "output_shapes": [list(s) for s in call["output_shapes"]],
                "output_dtypes": [str(d).removeprefix("mlx.core.") for d in call["output_dtypes"]],
                "outputs": outputs,
            }
        )
        return outputs

    return launch


def profile():
    return build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen4_moe",
        has_qsa=True,
        indexer_n_heads=4,
        prefill_w4a8_min_prompt_len=2048,
    )


IO_CODES = {"float16": 0, "bfloat16": 1, "float32": 2}


def run_case(
    name: str,
    n: int,
    k: int,
    bits: int,
    group: int,
    rows: int,
    dtype: str,
    nan_row: int | None,
    zero_row: int | None,
    seed: int,
) -> dict:
    x_seed, w_seed = seed, seed + 1
    x = normal((rows, k), x_seed, dtype)
    if nan_row is not None:
        row = mx.arange(rows)[:, None] == nan_row
        x = mx.where(row, mx.array(float("nan"), dtype=x.dtype), x)
    if zero_row is not None:
        row = mx.arange(rows)[:, None] == zero_row
        x = mx.where(row, mx.array(0.0, dtype=x.dtype), x)
    weight = normal((n, k), w_seed, "bfloat16")
    w_q, scales, biases = mx.quantize(weight, group_size=group, bits=bits)
    mx.eval(x, w_q, scales, biases)
    prof = profile()
    split_k = w4a8.select_w4a8_split_k(
        rows, n, k, group, chip_tier=prof.chip_tier, is_dual_die=prof.is_dual_die
    )
    LAUNCHES.clear()
    y = w4a8.prefill_w4a8_linear(
        x,
        w_q,
        scales,
        biases,
        prof,
        phase=w4a8.ExecutionPhase.PREFILL,
        request_prompt_len=2071,
        w_bits=bits,
        group_size=group,
        xor_recentered=False,
    )
    mx.eval(y)
    io = IO_CODES[dtype]
    stages: dict[str, str] = {}
    launches = []
    for launch in LAUNCHES:
        outs = launch.pop("outputs")
        launches.append(launch)
        if launch["name"].startswith("mtplx_smode_quant_act_int8"):
            stages["act_q"] = digest(outs[0])
            stages["act_scales"] = digest(outs[1])
        elif launch["name"].startswith("mtplx_smode_w4a8_prefill"):
            if split_k == 1:
                done = outs[0] if io == 2 else outs[1].view(getattr(mx, dtype))
                stages["gemm"] = digest(done)
            else:
                stages["gemm"] = digest(outs[2])
        elif launch["name"].startswith("mtplx_smode_w4a8_splitk_reduce"):
            done = outs[0] if io == 2 else outs[1].view(getattr(mx, dtype))
            stages["reduce"] = digest(done)
    stages["y"] = digest(y)
    assert len(launches) == (2 if split_k == 1 else 3), [l["name"] for l in launches]
    return {
        "name": name,
        "n": n,
        "k": k,
        "bits": bits,
        "group_size": group,
        "rows": rows,
        "dtype": dtype,
        "nan_row": nan_row,
        "zero_row": zero_row,
        "x_seed": x_seed,
        "w_seed": w_seed,
        "split_k": split_k,
        "launches": launches,
        "inputs": {
            "x": digest(x),
            "weight": digest(w_q.view(mx.int32)),
            "scales": digest(scales),
            "biases": digest(biases),
        },
        "outputs": stages,
    }


def split_k_table() -> list[list[int]]:
    table = []
    for dual in (False, True):
        for m in SPLIT_K_ROWS:
            for n in SPLIT_K_N:
                for k in SPLIT_K_K:
                    for group in (32, 64):
                        split = w4a8.select_w4a8_split_k(
                            m, n, k, group, chip_tier=ChipTier.M5_NAX, is_dual_die=dual
                        )
                        table.append([m, n, k, group, int(dual), split])
    return table


def main() -> None:
    assert nax_detect.nax_available(), "record on a GPU with tensor units (the mpp kernels)"
    mx.fast.metal_kernel = _recording_metal_kernel
    w4a8.reset_prefill_w4a8_caches()
    cases = []
    seed = 700
    for name, n, k in MODEL_SHAPES:
        for rows in MODEL_ROWS:
            cases.append(run_case(name, n, k, 8, 64, rows, "bfloat16", None, None, seed))
            seed += 2
    for case in EXTRA_CASES:
        cases.append(run_case(*case, seed))
        seed += 2
    prof = profile()
    out = {
        "mlx": mx.__version__,
        "gpu_architecture": nax_detect.gpu_architecture(),
        "chip_tier": prof.chip_tier.wire_name,
        "is_dual_die": bool(prof.is_dual_die),
        "kernels": KERNELS,
        "cases": cases,
        "split_k": split_k_table(),
    }
    path = Path(__file__).with_name("prefill-w4a8-ref.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(
        f"wrote {path}: {len(KERNELS)} kernels, {len(cases)} cases, "
        f"{len(out['split_k'])} split-K entries"
    )


if __name__ == "__main__":
    main()
