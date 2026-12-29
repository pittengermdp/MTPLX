"""Python production's V3 QSA index selector outputs on seeded inputs, for the Rust port's tests.

Writes ``qsa-v3-ref.json`` beside this script; ``cargo test -p mtplx-qwen4
v3_qsa`` reads it. Nothing here loads a model. It needs the MTPLX runtime
venv's MLX 0.32.2 and this checkout on ``PYTHONPATH``, on a GPU with tensor
units:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/qsa_v3_ref.py

Production Python defaults ``MTPLX_V3_QSA_INDEX=1`` and uses the V3 selector
for 2,052-4,095-token dense prefill masks (``mode="dense_mask"``) and for
rows-gather verify token lists (``mode="row_tokens"``). The V3 implementation
is a pure-Metal tiled scorer and hierarchical top-k in
``mtplx/kernels/v3_qsa_index.py``. Its ``qsa_block_set_parity`` contract is
exact selected-block-set equality with the FP32 oracle, including ties; what
the Rust port needs from it is therefore the output convention:

* the selected blocks are the eager/oracle selection (Rust's existing eager
  chain matches the oracle);
* ``row_tokens`` lists the selected blocks in **ascending block-id order**
  (valid blocks first, then invalid slots as token 0 / valid false), then the
  open tail;
* ``dense_mask`` marks the same blocks' tokens, the open tail and the causal
  edge.

Each case uses deterministic exact-bfloat16 inputs (multiples of 1/16, so the
oracle and V3's accumulations are exact) chosen to exercise: a small K with
full token lists, an early row with invalid top-k slots, and production
K=512 rows in the 3,523-token and 2,052..4,095-token windows. The file records
the V3 ``block_ids``/``block_valid`` for one row, the SHA-256 of the row's
``row_tokens`` (int32 token ids then int32 validity flags, little-endian) and
``dense_mask`` (uint8 booleans), and the oracle parity receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.kernels import v3_qsa_index as v3

RATIO = 4
INDEX_HEADS = 4
HEAD_DIM = 128

# (name, pos_start, rows, blocks, block_topk, checked_row)
CASES = [
    ("smallk-513", 2048, 4, 513, 8, 0),
    ("early-8", 0, 8, 880, 512, 7),
    ("verify-3523", 3520, 8, 880, 512, 0),
    ("prefill-3523-row63", 3460, 64, 880, 512, 63),
]


def exact_bf16(shape: tuple[int, ...], seed: int, mul: int, mod: int, offset: int) -> mx.array:
    n = 1
    for dim in shape:
        n *= dim
    values = np.array(
        [(((i * mul + seed * offset) % mod) - (mod // 2)) / 16.0 for i in range(n)],
        dtype=np.float32,
    ).reshape(shape)
    return mx.array(values, dtype=mx.bfloat16)


def token_digest(ids: mx.array, valid: mx.array) -> str:
    ids_np = np.asarray(ids.tolist(), dtype="<i4")
    valid_np = np.asarray(valid.tolist(), dtype="<i4")
    h = hashlib.sha256()
    h.update(ids_np.tobytes())
    h.update(valid_np.tobytes())
    return h.hexdigest()


def mask_digest(mask: mx.array) -> str:
    return hashlib.sha256(np.asarray(mask.tolist(), dtype=np.uint8).tobytes()).hexdigest()


def case(name: str, start: int, rows: int, blocks: int, topk: int, row: int) -> dict:
    seed = (start + rows + blocks + topk) % 997
    q = exact_bf16((1, rows, INDEX_HEADS, HEAD_DIM), seed, 37, 33, 11)
    pooled = exact_bf16((1, blocks, HEAD_DIM), seed, 53, 41, 7)
    total = start + rows
    scores = v3.qsa_score_v3(
        q, pooled, pos_start=start, compress_ratio=RATIO, logical_blocks=blocks
    )
    ids, valid, _ = v3.qsa_topk_v3(
        scores,
        pos_start=start,
        block_topk=topk,
        compress_ratio=RATIO,
        logical_blocks=blocks,
    )
    oracle_ids, oracle_valid, _ = v3.qsa_oracle_fp32(
        q,
        pooled,
        pos_start=start,
        total_tokens=total,
        block_topk=topk,
        compress_ratio=RATIO,
        logical_blocks=blocks,
    )
    parity = v3.qsa_block_set_parity(ids, valid, oracle_ids, oracle_valid)
    tokens, token_ok = v3.qsa_index_select(
        q,
        pooled,
        pos_start=start,
        total_tokens=total,
        block_topk=topk,
        compress_ratio=RATIO,
        logical_blocks=blocks,
        mode="row_tokens",
    )
    dense = v3.qsa_index_select(
        q,
        pooled,
        pos_start=start,
        total_tokens=total,
        block_topk=topk,
        compress_ratio=RATIO,
        logical_blocks=blocks,
        mode="dense_mask",
    )
    mx.eval(ids, valid, oracle_ids, oracle_valid, tokens, token_ok, dense)

    id_row = ids[row].tolist()
    valid_row = [bool(v) for v in valid[row].tolist()]
    tok_row = tokens[row].tolist()
    tok_ok_row = token_ok[row].tolist()
    mask_row = dense[0, 0, row].tolist()
    valid_ids = [int(b) for b, ok in zip(id_row, valid_row) if ok]
    invalid_ids = [int(b) for b, ok in zip(id_row, valid_row) if not ok]
    assert valid_ids == sorted(valid_ids), f"{name}: V3 valid blocks not ascending"
    assert all(b == 0 for b in invalid_ids), f"{name}: V3 invalid slots not zero"
    assert parity["exact_set_match"], f"{name}: V3 block set != oracle: {parity}"
    return {
        "name": name,
        "start": start,
        "rows": rows,
        "blocks": blocks,
        "topk": topk,
        "ratio": RATIO,
        "row": row,
        "seed": seed,
        "index_heads": INDEX_HEADS,
        "head_dim": HEAD_DIM,
        "block_ids": id_row,
        "block_valid": valid_row,
        "valid_blocks": len(valid_ids),
        "token_count": len(tok_row),
        "token_sha256": token_digest(
            mx.array([tok_row], dtype=mx.int32), mx.array([tok_ok_row], dtype=mx.int32)
        ),
        "dense_mask_sha256": mask_digest(mx.array(mask_row, dtype=mx.uint8)),
        "dense_mask_true_count": int(sum(bool(v) for v in mask_row)),
        "oracle_exact_set": bool(parity["exact_set_match"]),
        "oracle_min_jaccard": float(parity["min_jaccard"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("qsa-v3-ref.json"))
    args = parser.parse_args()
    payload = {
        "generator": "rust/tools/parity/qsa_v3_ref.py",
        "source": "mtplx/kernels/v3_qsa_index.py (Python 3.0 overlay)",
        "note": (
            "V3 selected block sets equal the FP32 oracle exactly; row_tokens "
            "lists blocks ascending and dense_mask marks the same tokens. "
            "Full V3 score/top-k Metal kernels are not ported; Rust's existing "
            "eager/oracle selection supplies the set and this fixture pins the "
            "V3 output order and epilogues."
        ),
        "cases": [case(*entry) for entry in CASES],
    }
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    for entry in payload["cases"]:
        print(
            entry["name"],
            "valid",
            entry["valid_blocks"],
            "tokens",
            entry["token_count"],
            "oracle",
            entry["oracle_exact_set"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
