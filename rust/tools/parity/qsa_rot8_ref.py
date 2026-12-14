"""Python's S-Mode rotated INT8 QSA indexer on seeded inputs, for the Rust port's tests.

Writes ``qsa-rot8-ref.json`` beside this script; ``cargo test -p mtplx-qwen4
rot8`` reads it. Nothing here loads a model. It needs the MTPLX runtime venv's
MLX 0.32.2 and this checkout on ``PYTHONPATH``, on a GPU with tensor units
(the header is the M5 build of ``mtplx_v3_common.h``):

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/qsa_rot8_ref.py

The lane is ``mtplx/smode/qsa_index_rot8.py`` (``QsaRot8Mirror``) as
``mtplx/kernels/v3_qsa_index.py`` drives it (``QsaRot8IndexAdapter``,
``qsa_rot8_causal_max_blocks``). For each kernel it builds, the file holds its
name, input and output names, row-contiguity flag and the SHA-256 of its header
and source. For each mirror case (``blocks`` pooled keys of width ``dim``) and
each score case (``rows`` queries of ``heads`` heads at ``pos_start`` against
``logical`` blocks), it holds the SHA-256 of every input, drawn from MLX's
seeded generator (the Rust test draws the same bits), and of every output. Each
array is hashed as its little-endian bytes in row-major order, floating types
widened to float32 (exact for bfloat16 and float16), int8 as one byte each. It
also holds ``measure_qsa_rot8_quality``'s receipts, the lane's own quality
check (top-k overlap and KL against the float32 scores).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.engine.contracts import ComputeMode
from mtplx.kernels import v3_qsa_index as v3
from mtplx.smode import qsa_index_rot8 as rot8
from mtplx.smode.profile import build_smode_profile

RATIO = 4

# (blocks, dim, dtype, nan_block): the indexer's width (128) at a decode-sized
# context, Qwen4 Dense's 256, a float32 input, a block holding a NaN, and a
# context past one grid row (32,768 blocks) so the 2D tiling runs.
MIRROR_CASES = [
    (1500, 128, "bfloat16", None),
    (777, 256, "bfloat16", None),
    (600, 128, "float32", None),
    (640, 128, "bfloat16", 7),
    (40000, 128, "bfloat16", None),
]

# (rows, heads, dim, pos_start, logical, int8_dot): Qwen4-35B-A3B's indexer
# (4 heads of 128) at a one-token decode, an MTP3 and a block-8 verify, an
# odd row count, a context where early rows see fewer complete blocks than
# the cache holds, and 22.5K; both dot products; and Qwen4 Dense's 16 heads
# of 256 (two head chunks of 16 would need more; one chunk of 16 here).
SCORE_CASES = [
    (1, 4, 128, 22576, 5644, 1),
    (1, 4, 128, 22576, 5644, 0),
    (4, 4, 128, 8220, 2056, 1),
    (8, 4, 128, 8216, 2056, 0),
    (33, 4, 128, 2100, 533, 1),
    (3, 4, 128, 4100, 1026, 1),
    (2, 16, 256, 3000, 750, 0),
    (2, 16, 256, 3000, 750, 1),
]

# (rows, heads, dim, blocks): the receipts' inputs.
RECEIPT_CASES = [
    (4, 4, 128, 5644),
    (16, 4, 128, 2056),
]


def digest(x: mx.array) -> str:
    if x.dtype in (mx.bfloat16, mx.float16, mx.float32):
        x = x.astype(mx.float32)
    elif x.dtype == mx.bool_:
        x = x.astype(mx.uint8)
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
        LAUNCHES.append(
            {
                "name": name,
                "grid": list(call["grid"]),
                "threadgroup": list(call["threadgroup"]),
                "template": [[k, int(v)] for k, v in call.get("template", [])],
            }
        )
        return kernel(**call)

    return launch


def profile():
    return build_smode_profile(
        ComputeMode.SMODE_STANDARD,
        model_type="qwen4_moe",
        has_qsa=True,
        indexer_n_heads=4,
    )


def mirror_case(blocks: int, dim: int, dtype: str, nan_block: int | None) -> dict:
    pooled = normal((blocks, dim), 11, dtype)
    if nan_block is not None:
        row = mx.arange(blocks)[:, None] == nan_block
        pooled = mx.where(row, mx.array(float("nan"), dtype=pooled.dtype), pooled)
    mirror = rot8.QsaRot8Mirror(profile(), head_dim=dim)
    LAUNCHES.clear()
    mirror.append(pooled)
    mx.eval(mirror.k_rot_i8, mirror.k_scales_f16)
    (launch,) = LAUNCHES
    return {
        "blocks": blocks,
        "dim": dim,
        "dtype": dtype,
        "nan_block": nan_block,
        "grid": launch["grid"],
        "threadgroup": launch["threadgroup"],
        "inputs": {"pooled": digest(pooled)},
        "outputs": {
            "k_rot_i8": digest(mirror.k_rot_i8),
            "k_scales_f16": digest(mirror.k_scales_f16),
        },
    }


def score_case(rows: int, heads: int, dim: int, pos_start: int, logical: int, int8_dot: int) -> dict:
    pooled = normal((1, logical, dim), 12, "bfloat16")
    q = normal((1, rows, heads, dim), 13, "bfloat16")
    adapter = v3.QsaRot8IndexAdapter(head_dim=dim, profile=profile(), indexer_n_heads=heads)
    adapter.sync_from_pooled(pooled, logical_blocks=logical)
    cmb = v3.qsa_rot8_causal_max_blocks(
        rows, pos_start=pos_start, compress_ratio=RATIO, logical_blocks=logical
    )
    LAUNCHES.clear()
    scores = adapter.score(
        q,
        pos_start=pos_start,
        compress_ratio=RATIO,
        logical_blocks=logical,
        use_int8_dot=bool(int8_dot),
    )
    mx.eval(scores)
    (launch,) = LAUNCHES
    return {
        "rows": rows,
        "heads": heads,
        "dim": dim,
        "pos_start": pos_start,
        "logical": logical,
        "int8_dot": int8_dot,
        "grid": launch["grid"],
        "threadgroup": launch["threadgroup"],
        "template": launch["template"],
        "inputs": {"pooled": digest(pooled), "q": digest(q)},
        "outputs": {"causal_max_block": digest(cmb), "scores": digest(scores)},
    }


def receipt_case(rows: int, heads: int, dim: int, blocks: int) -> dict:
    q = normal((rows, heads, dim), 21, "bfloat16")
    pooled = normal((blocks, dim), 22, "bfloat16")
    receipt = rot8.measure_qsa_rot8_quality(q, pooled, profile())
    reference = rot8.qsa_fp32_reference_scores(q, pooled)
    return {
        "rows": rows,
        "heads": heads,
        "dim": dim,
        "blocks": blocks,
        "inputs": {"q": digest(q), "pooled": digest(pooled)},
        "reference_scores": digest(reference),
        "receipt": receipt.to_dict(),
    }


def main() -> None:
    mx.fast.metal_kernel = _recording_metal_kernel
    rot8.reset_qsa_rot8_caches()
    mirrors = [mirror_case(*case) for case in MIRROR_CASES]
    scores = [score_case(*case) for case in SCORE_CASES]
    receipts = [receipt_case(*case) for case in RECEIPT_CASES]
    out = {
        "mlx": mx.__version__,
        "kernels": KERNELS,
        "mirror_cases": mirrors,
        "score_cases": scores,
        "receipt_cases": receipts,
    }
    path = Path(__file__).with_name("qsa-rot8-ref.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {path}: {len(KERNELS)} kernels, {len(mirrors)} mirror, "
          f"{len(scores)} score, {len(receipts)} receipt cases")
    assert math.isfinite(receipts[0]["receipt"]["attention_kl_nats"])


if __name__ == "__main__":
    main()
