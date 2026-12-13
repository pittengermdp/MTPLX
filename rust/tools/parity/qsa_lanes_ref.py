"""Python's sparse prefill lane on seeded inputs, for the Rust port's kernel tests.

Writes ``qsa-lanes-ref.json`` beside this script; ``cargo test -p mtplx-qwen4
qsa_lanes`` reads it. Nothing here loads a model. It needs a tensor-unit GPU
(M5), the MTPLX runtime venv's MLX 0.32.2 and this checkout on ``PYTHONPATH``:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/qsa_lanes_ref.py

For each kernel the lane builds, the file holds its name, input and output
names, row-contiguity flag and the SHA-256 of its header and source as Python
generates them. For each case (a forward of ``rows`` rows at ``pos_start`` over
``total`` tokens) it holds the SHA-256 of every input, drawn from MLX's seeded
generator (the Rust test draws the same bits), and of every stage's output:
the block scores, the top-k selection, the pair merge and the attention. Each
array is hashed as its little-endian bytes in row-major order, floating types
widened to float32 (exact for bfloat16), booleans as one byte. The merge's
entries past each pair's count are never written by the kernel, so they are
zeroed before hashing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.kernels import qsa_indexer_prefill as prefill
from mtplx.kernels import qsa_nax_half2 as half2

HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
INDEX_HEADS = 4
INDEX_DIM = 128
RATIO = 4
TOPK = 512
SCALE = HEAD_DIM**-0.5
STEP = 256

# (pos_start, rows, total): a context just past the budget (early rows see
# fewer than 512 blocks), an odd row count (the last pair has one row), the
# reuse kernel's 8- and 4-tile variants, and a production-shaped wide chunk.
CASES = [
    (2000, 128, 2128),
    (4097, 127, 4224),
    (14848, 2048, 16896),
    (16768, 128, 16896),
    (18432, 4096, 22528),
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


def normal(shape, seed: int) -> mx.array:
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


def capacity(total: int) -> int:
    return ((total + STEP - 1) // STEP) * STEP


KERNELS: dict[str, dict] = {}
_real_metal_kernel = mx.fast.metal_kernel


def _recording_metal_kernel(**kw):
    KERNELS.setdefault(
        kw["name"],
        {
            "input_names": list(kw["input_names"]),
            "output_names": list(kw["output_names"]),
            "ensure_row_contiguous": bool(kw.get("ensure_row_contiguous", True)),
            "header_sha256": text_digest(kw.get("header", "")),
            "source_sha256": text_digest(kw["source"]),
        },
    )
    return _real_metal_kernel(**kw)


def run_case(pos_start: int, rows: int, total: int) -> dict:
    blocks = total // RATIO
    cap = capacity(total)
    q_index = normal((1, rows, INDEX_HEADS, INDEX_DIM), 1)
    pooled = normal((1, blocks, INDEX_DIM), 2)
    q = normal((1, HEADS, rows, HEAD_DIM), 3)
    k = normal((1, KV_HEADS, cap, HEAD_DIM), 4)
    v = normal((1, KV_HEADS, cap, HEAD_DIM), 5)

    key_tiles = prefill.choose_reuse_key_tiles(rows, blocks)
    scores = prefill.qsa_indexer_prefill_scores_mpp_reuse(q_index, pooled)
    ids, valid, adjusted = prefill.qsa_indexer_prefill_topk_metal(
        scores,
        pos_start=pos_start,
        total_tokens=total,
        logical_blocks=blocks,
        block_topk=TOPK,
        compress_ratio=RATIO,
        mode="blocks",
        topk_kernel="simd",
    )

    pair_rows = (rows + 1) // 2
    max_u = max(1, min(TOPK * 2, (cap + 3) // 4))
    m_params = mx.array([pos_start, total, cap, max_u], dtype=mx.int32)
    entries, counts = half2._dsplit4_merge2_kernel()(
        inputs=[ids.reshape(1, rows, TOPK), valid.reshape(1, rows, TOPK), m_params],
        grid=(pair_rows * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, pair_rows, max_u), (1, pair_rows)],
        output_dtypes=[mx.uint32, mx.int32],
    )
    written = mx.arange(max_u)[None, None, :] < counts[:, :, None]
    entries = mx.where(written, entries, mx.zeros_like(entries))

    before = half2.stats().get("nax_dsplit4_pair_calls", 0)
    out = half2.qsa_nax_half2(
        q,
        k,
        v,
        ids,
        valid,
        pos_start=pos_start,
        total_tokens=total,
        scale=SCALE,
        compress_ratio=RATIO,
        paired=True,
    )
    if half2.stats().get("nax_dsplit4_pair_calls", 0) != before + 1:
        raise SystemExit(f"case {(pos_start, rows, total)}: the dsplit4 pair kernel did not serve")

    # The tile kernel the reuse kernel is proven against, for the record.
    tile_scores = prefill.qsa_indexer_prefill_scores_mpp(q_index, pooled)
    return {
        "pos_start": pos_start,
        "rows": rows,
        "total": total,
        "blocks": blocks,
        "capacity": cap,
        "key_tiles": key_tiles,
        "inputs": {
            "q_index": digest(q_index),
            "pooled": digest(pooled),
            "q": digest(q),
            "k": digest(k),
            "v": digest(v),
        },
        "outputs": {
            "scores": digest(scores),
            "block_ids": digest(ids),
            "block_valid": digest(valid),
            "adjusted_scores": digest(adjusted),
            "u_entries": digest(entries),
            "u_counts": digest(counts),
            "attention": digest(out),
        },
        "tile_scores_equal": bool(mx.array_equal(tile_scores, scores).item()),
    }


def main() -> None:
    if not half2.available() or not prefill.qsa_indexer_select_nax_available():
        raise SystemExit("needs a tensor-unit (NAX) GPU")
    mx.fast.metal_kernel = _recording_metal_kernel
    prefill.mx.fast.metal_kernel = _recording_metal_kernel
    half2.mx.fast.metal_kernel = _recording_metal_kernel
    cases = [run_case(*case) for case in CASES]
    for key_tiles in (4, 8, 16):
        prefill._prefill_mpp_score_reuse_kernel(8, key_tiles, False, True)
    # The tile kernel each case's reuse scores are checked against is not part
    # of the lane.
    KERNELS.pop("mtplx_qsa_prefill_mpp_scores_general", None)
    reference = {
        "mlx": mx.__version__,
        "kernels": dict(sorted(KERNELS.items())),
        "cases": cases,
    }
    path = Path(__file__).with_name("qsa-lanes-ref.json")
    path.write_text(json.dumps(reference, indent=1) + "\n")
    print(f"wrote {path}: {len(KERNELS)} kernels, {len(cases)} cases")


if __name__ == "__main__":
    main()
