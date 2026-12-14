"""Python's S-Mode symmetric INT8 QSA KV cache on seeded inputs, for the Rust port's tests.

Writes ``qsa-kv-int8-ref.json`` beside this script; ``cargo test -p mtplx-qwen4
kv_int8`` reads it. Nothing here loads a model. It needs the MTPLX runtime
venv's MLX 0.32.2 and this checkout on ``PYTHONPATH``, on a GPU with tensor
units (the attend kernels are the Metal 4 MPP builds):

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/qsa_kv_int8_ref.py

With ``--write-sources DIR`` it also writes the kernel sources and header
pieces the port vendors (``rust/crates/mtplx-qwen4/src/kv_int8/``), byte for
byte as Python's builders make them.

The lane is ``mtplx/kernels/kv_int8_nax_attend.py`` as
``mtplx/models/qwen4_exp.py`` calls it for a cache holding a
``SymInt8KVBank`` (``mtplx/kernels/qsa_kv_int8_cache.py``): the quantizer of
the cache's rows, the dense reader (``kv_int8_nax_attend`` with
``kv_len=pos_start``, ``kv_len_bias=S``, ``causal=S > 1``,
``anchor_pos=pos_start``) and the token-list reader
(``kv_int8_nax_attend_tokens`` over the rows-gather lists of
``_select_eager``), each with and without the fused output gate, for the
Quality pack's attention (16 query heads, 2 KV heads of 256, bfloat16). The
offsets are host integers, as an eager call passes them. For each kernel it
builds, the file holds its name, input and output names, row-contiguity flag
and the SHA-256 of its header and source; for each launch, its kernel, grid,
threadgroup, output shapes and ``params`` words; for each case, the SHA-256 of
every input (drawn from MLX's seeded generator, which the Rust test draws
again) and output. Each array is hashed as its little-endian bytes in
row-major order, floating types widened to float32 (exact for bfloat16), int8
one byte, bool as uint8. It also holds the pure geometry (split counts, row
tiles, chunk sizes) over a sweep of lengths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.kernels import kv_int8_nax_attend as kv
from mtplx.kernels import v3_affine_panel as v3

HKV = 2
HQ = 16
D = 256
SCALE = D**-0.5
RATIO = 4
TOPK = 512

# (tokens, layout, seed, poison): rows as the attention hands them over (a
# [1, T, Hkv, D] tensor transposed to [1, Hkv, T, D]), a slice of a KV buffer
# (strided along tokens, at an offset), one append row, odd counts, one past a
# step, and rows holding a NaN, an infinity and zeros.
QUANT_CASES = [
    (1, "rows", 101, False),
    (7, "rows", 102, False),
    (256, "rows", 103, False),
    (1027, "rows", 104, False),
    (5000, "rows", 105, False),
    (300, "buffer", 106, False),
    (9, "rows", 107, True),
]

# (rows, pos_start, capacity, gate, seed): the dense reader at a short context
# (one split: the direct kernels), about 4K and 22.5K tokens (split and
# combined), for decode and every verify width it serves, with and without the
# fused gate; and a short context in a bank past 8,192 rows (the non-temporal
# loads with the direct kernels).
DENSE_CASES = [
    (rows, pos, cap, gate, 200 + 10 * i + rows + gate)
    for i, (pos, cap) in enumerate([(99, 512), (4096, 4608), (22528, 23040)])
    for rows in (1, 2, 4, 8, 16)
    for gate in (0, 1)
] + [
    (1, 99, 8448, 1, 290),
    (8, 99, 8448, 0, 291),
]

# (rows, pos_start, capacity, gate, seed, splits): the token-list reader over
# the rows-gather lists of seeded block scores: decode and verify widths at
# about 4K and 22.5K tokens, rows next to the budget (fewer visible blocks than
# the top-k: invalid slots), with and without the gate; and verifies given the
# split count of a one-row call (the port's row-stable form).
TOKEN_CASES = [
    (rows, pos, cap, gate, 400 + 10 * i + gate, None)
    for i, (rows, pos, cap) in enumerate(
        [
            (1, 4100, 4608),
            (1, 22540, 23040),
            (2, 4100, 4608),
            (4, 4100, 4608),
            (4, 22528, 23040),
            (8, 4100, 4608),
            (8, 22528, 23040),
            (16, 22528, 23040),
            (16, 2040, 2304),
            (8, 2046, 2304),
        ]
    )
    for gate in (0, 1)
] + [
    (8, 22528, 23040, 1, 501, "decode"),
    (4, 4100, 4608, 0, 502, "decode"),
]

GEOMETRY_LENGTHS = [
    1, 31, 32, 100, 128, 129, 160, 200, 224, 225, 256, 1000, 2052, 4096, 4097,
    4100, 8192, 8448, 22544, 23040, 40000, 100000,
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


def normal(shape, seed: int, dtype=mx.bfloat16) -> mx.array:
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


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
    input_names = list(kw["input_names"])

    def launch(**call):
        params = None
        if "params" in input_names:
            words = call["inputs"][input_names.index("params")]
            mx.eval(words)
            params = [int(w) for w in np.array(words).tolist()]
        LAUNCHES.append(
            {
                "name": name,
                "grid": list(call["grid"]),
                "threadgroup": list(call["threadgroup"]),
                "template": [[k, int(v)] for k, v in call.get("template", [])],
                "output_shapes": [list(s) for s in call["output_shapes"]],
                "params": params,
            }
        )
        return kernel(**call)

    return launch


def reset_kernel_caches() -> None:
    for factory in (
        kv._quant_kv_kernel,
        kv._quant_q_kernel,
        kv._combine_kernel,
        kv._attend_kernel,
        kv._tok_attend_kernel,
    ):
        factory.cache_clear()


def rows_layout(tokens: int, seed: int) -> mx.array:
    """[1, Hkv, T, D], a transposed view of [1, T, Hkv, D] (the attention's)."""
    return normal((1, tokens, HKV, D), seed).transpose(0, 2, 1, 3)


def poisoned(x: mx.array, head: int, tok: int, dim: int | None, value: float) -> mx.array:
    h = mx.arange(x.shape[1]).reshape(1, -1, 1, 1) == head
    t = mx.arange(x.shape[2]).reshape(1, 1, -1, 1) == tok
    hit = h & t
    if dim is not None:
        hit = hit & (mx.arange(x.shape[3]).reshape(1, 1, 1, -1) == dim)
    return mx.where(hit, mx.array(value, dtype=x.dtype), x)


def quant_inputs(tokens: int, layout: str, seed: int, poison: bool):
    if layout == "rows":
        k = rows_layout(tokens, seed)
        v = rows_layout(tokens, seed + 1000)
    else:
        buffer_k = normal((1, HKV, tokens + 100, D), seed)
        buffer_v = normal((1, HKV, tokens + 100, D), seed + 1000)
        k = buffer_k[:, :, 37 : 37 + tokens, :]
        v = buffer_v[:, :, 37 : 37 + tokens, :]
    if poison:
        k = poisoned(k, 1, 3, 5, float("nan"))
        v = poisoned(v, 0, 4, 7, float("inf"))
        k = poisoned(k, 0, 2, None, 0.0)
    return k, v


def quant_case(tokens: int, layout: str, seed: int, poison: bool) -> dict:
    k, v = quant_inputs(tokens, layout, seed, poison)
    LAUNCHES.clear()
    k_i8, k_sc, v_i8, v_sc = kv.quantize_kv_sym_int8(k, v)
    mx.eval(k_i8, k_sc, v_i8, v_sc)
    (launch,) = LAUNCHES
    return {
        "tokens": tokens,
        "layout": layout,
        "seed": seed,
        "poison": poison,
        "launch": launch,
        "inputs": {"k": digest(k), "v": digest(v)},
        "outputs": {
            "k_i8": digest(k_i8),
            "k_sc": digest(k_sc),
            "v_i8": digest(v_i8),
            "v_sc": digest(v_sc),
        },
    }


def bank(capacity: int, seed: int):
    k = rows_layout(capacity, seed)
    v = rows_layout(capacity, seed + 1000)
    leaves = kv.quantize_kv_sym_int8(k, v)
    mx.eval(*leaves)
    return k, v, leaves


def queries(rows: int, seed: int):
    q = normal((1, rows, HQ, D), seed + 1).transpose(0, 2, 1, 3)
    gate = normal((1, rows, HQ, 2 * D), seed + 2)[..., D:]
    return q, gate


def dense_case(rows: int, pos: int, cap: int, gate_on: int, seed: int) -> dict:
    k, v, leaves = bank(cap, seed)
    q, gate = queries(rows, seed)
    LAUNCHES.clear()
    out = kv.kv_int8_nax_attend(
        q,
        *leaves,
        scale=SCALE,
        kv_len=pos,
        kv_len_bias=rows,
        causal=rows > 1,
        anchor_pos=pos,
        gate=gate if gate_on else None,
    )
    mx.eval(out)
    geometry = kv.dispatch_geometry(hq=HQ, hkv=HKV, q_len=rows, head_dim=D, kv_len=pos + rows)
    return {
        "rows": rows,
        "pos_start": pos,
        "capacity": cap,
        "gate": gate_on,
        "seed": seed,
        "num_splits": geometry["num_splits"],
        "bm": geometry["bm"],
        "launches": list(LAUNCHES),
        "inputs": {
            "k": digest(k),
            "v": digest(v),
            "q": digest(q),
            "gate": digest(gate),
        },
        "bank": {
            "k_i8": digest(leaves[0]),
            "k_sc": digest(leaves[1]),
            "v_i8": digest(leaves[2]),
            "v_sc": digest(leaves[3]),
        },
        "outputs": {"out": digest(out)},
    }


def gather_rows_lists(scores: mx.array, pos: int, rows: int):
    """``_select_eager``'s top-k and rows-gather lists over ``scores`` ([S, nb])."""
    nb_total = int(scores.shape[1])
    k_eff = min(TOPK, nb_total)
    qpos = pos + mx.arange(rows, dtype=mx.int32)
    nb_q = (qpos + 1) // RATIO
    blk = mx.arange(nb_total, dtype=mx.int32)
    valid = blk[None, :] < nb_q[:, None]
    neg = mx.array(-mx.inf, dtype=mx.float32)
    masked = mx.where(valid, scores, neg)
    masked = masked - blk.astype(mx.float32)[None, :] * 1e-12
    top_idx = mx.argpartition(masked, kth=nb_total - k_eff, axis=-1)[:, nb_total - k_eff :]
    # The rows-gather lane of _select_eager, verbatim.
    blk_ok = mx.take_along_axis(valid, top_idx.astype(mx.int64), axis=-1)
    tok_blocks = (
        top_idx.astype(mx.int32)[:, :, None] * RATIO + mx.arange(RATIO, dtype=mx.int32)
    ).reshape(rows, -1)
    blocks_ok = mx.repeat(blk_ok, RATIO, axis=1)
    tail_tok = nb_q[:, None] * RATIO + mx.arange(RATIO, dtype=mx.int32)
    tail_ok = tail_tok <= qpos[:, None]
    token_idx = mx.concatenate([tok_blocks, tail_tok], axis=1)
    token_ok = mx.concatenate([blocks_ok, tail_ok], axis=1)
    token_idx = mx.where(token_ok, token_idx, mx.array(0, dtype=mx.int32))
    return top_idx, token_idx, token_ok


def token_case(rows: int, pos: int, cap: int, gate_on: int, seed: int, splits) -> dict:
    k, v, leaves = bank(cap, seed)
    q, gate = queries(rows, seed)
    nb_total = (pos + rows) // RATIO
    scores = normal((rows, nb_total), seed + 3, mx.float32)
    top_idx, tok_idx, tok_ok = gather_rows_lists(scores, pos, rows)
    width = int(tok_idx.shape[1])
    forced = None
    if splits == "decode":
        forced = kv.tok_dispatch_geometry(hq=HQ, hkv=HKV, q_len=1, head_dim=D, k_sel=width)[
            "num_splits"
        ]
    LAUNCHES.clear()
    out = kv.kv_int8_nax_attend_tokens(
        q,
        *leaves,
        tok_idx,
        tok_ok,
        scale=SCALE,
        kv_len=pos,
        kv_len_bias=rows,
        gate=gate if gate_on else None,
        num_splits=forced,
    )
    mx.eval(out)
    geometry = kv.tok_dispatch_geometry(
        hq=HQ, hkv=HKV, q_len=rows, head_dim=D, k_sel=width, num_splits=forced
    )
    return {
        "rows": rows,
        "pos_start": pos,
        "capacity": cap,
        "gate": gate_on,
        "seed": seed,
        "splits": forced,
        "num_splits": geometry["num_splits"],
        "width": width,
        "launches": list(LAUNCHES),
        "inputs": {
            "k": digest(k),
            "v": digest(v),
            "q": digest(q),
            "gate": digest(gate),
            "scores": digest(scores),
        },
        "lists": {
            "top_idx": digest(top_idx),
            "tok_idx": digest(tok_idx),
            "tok_ok": digest(tok_ok),
        },
        "outputs": {"out": digest(out)},
    }


def geometry_table() -> dict:
    splits = []
    for n in GEOMETRY_LENGTHS:
        for row_tiles in (1, 2, 4):
            splits.append(
                {
                    "kv_len": n,
                    "row_tiles": row_tiles,
                    "num_splits": kv.choose_num_splits(n, HKV, row_tiles),
                }
            )
    dense = []
    tokens = []
    for rows in range(1, 17):
        for n in GEOMETRY_LENGTHS:
            g = kv.dispatch_geometry(hq=HQ, hkv=HKV, q_len=rows, head_dim=D, kv_len=n)
            dense.append(
                {
                    key: g[key]
                    for key in (
                        "q_len",
                        "eff_tokens",
                        "fused_m",
                        "padded_m",
                        "bm",
                        "row_tiles",
                        "num_splits",
                        "chunk_tokens",
                    )
                }
            )
        for width in (4, 8, 1028, 2052):
            g = kv.tok_dispatch_geometry(hq=HQ, hkv=HKV, q_len=rows, head_dim=D, k_sel=width)
            tokens.append(
                {
                    key: g[key]
                    for key in (
                        "q_len",
                        "k_sel",
                        "fused_m",
                        "padded_m",
                        "num_splits",
                        "chunk_tokens",
                    )
                }
            )
    return {"splits": splits, "dense": dense, "tokens": tokens}


def vendored_pieces() -> dict[str, str]:
    """The kernel sources and header pieces the port vendors, by file name."""
    common = v3._load_v3_common_header()
    preamble = v3._v3_preamble(use_mpp=True, dtype=mx.bfloat16)
    assert preamble.startswith(common)
    pieces = {
        "preamble_bf16.h.metal": preamble[len(common) :],
        "strided.h.metal": kv._STRIDED_AND_NT_HDR,
        "tok_helpers.h.metal": kv._TOK_ATTEND_HELPERS_HDR,
        "quant_kv.metal": kv._build_quant_kv_source(D, strided=True),
        "quant_q.metal": kv._build_quant_q_source(D),
        "combine.metal": kv._build_combine_source(D),
        "combine_gate.metal": kv._build_combine_source(D, use_gate=True),
    }
    forms = ((True, False, "split"), (False, False, "direct"), (False, True, "direct_gate"))
    for bm in (32, 64):
        for split, gate, tag in forms:
            pieces[f"attend_bm{bm}_{tag}.metal"] = kv._build_attend_source(
                head_dim=D, bm=bm, use_sparse=False, use_tree=False, split_out=split, use_gate=gate
            )
    # A token list is 512 blocks of 4 and a 4-token tail (2,052 slots), which
    # every row count up to 16 splits: the direct token kernels are not reached.
    pieces["tok_split.metal"] = kv._build_tok_attend_source(
        head_dim=D, split_out=True, inline_q=True, strided_sel=True
    )
    return pieces


# (kind, rows, pos_start, capacity, seed): the serving bank's calls pass the
# offset as an array (the dynamic-length kernels, split from the capacity);
# the port passes it as an integer. Whether the two agree, for the hand-over.
DYNAMIC_CHECKS = [
    ("dense", 4, 99, 103, 700),
    ("dense", 4, 99, 512, 701),
    ("dense", 1, 1500, 1536, 702),
    ("dense", 8, 1500, 1536, 703),
    ("tokens", 1, 4100, 4352, 704),
    ("tokens", 4, 4100, 4104, 705),
    ("tokens", 4, 4100, 4352, 706),
]


def dynamic_check(kind: str, rows: int, pos: int, cap: int, seed: int) -> dict:
    _, _, leaves = bank(cap, seed)
    q, gate = queries(rows, seed)
    pos_arr = mx.array(pos, dtype=mx.int32)
    outs = {}
    for form, offset in (("static", pos), ("dynamic", pos_arr)):
        LAUNCHES.clear()
        if kind == "dense":
            out = kv.kv_int8_nax_attend(
                q, *leaves, scale=SCALE, kv_len=offset, kv_len_bias=rows,
                causal=rows > 1, anchor_pos=offset, gate=gate,
            )
        else:
            nb_total = (pos + rows) // RATIO
            scores = normal((rows, nb_total), seed + 3, mx.float32)
            _, tok_idx, tok_ok = gather_rows_lists(scores, pos, rows)
            out = kv.kv_int8_nax_attend_tokens(
                q, *leaves, tok_idx, tok_ok, scale=SCALE, kv_len=offset,
                kv_len_bias=rows, gate=gate,
            )
        mx.eval(out)
        outs[form] = {
            "digest": digest(out),
            "kernels": [launch["name"] for launch in LAUNCHES],
            "grids": [launch["grid"] for launch in LAUNCHES],
        }
    return {
        "kind": kind,
        "rows": rows,
        "pos_start": pos,
        "capacity": cap,
        "static": outs["static"],
        "dynamic": outs["dynamic"],
        "equal": outs["static"]["digest"] == outs["dynamic"]["digest"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-sources", type=Path, default=None)
    args = parser.parse_args()
    for name in ("MTPLX_KV_I8_NONTEMPORAL", "MTPLX_KV_I8_INLINE_Q", "MTPLX_FORCE_GPU_FAMILY_FALLBACK"):
        os.environ.pop(name, None)
    pieces = vendored_pieces()
    if args.write_sources is not None:
        args.write_sources.mkdir(parents=True, exist_ok=True)
        for name, text in pieces.items():
            (args.write_sources / name).write_text(text)
        print(f"wrote {len(pieces)} pieces to {args.write_sources}")
    mx.fast.metal_kernel = _recording_metal_kernel
    reset_kernel_caches()
    quants = [quant_case(*case) for case in QUANT_CASES]
    dense = [dense_case(*case) for case in DENSE_CASES]
    tokens = [token_case(*case) for case in TOKEN_CASES]
    kernels = dict(KERNELS)
    dynamic = [dynamic_check(*case) for case in DYNAMIC_CHECKS]
    out = {
        "mlx": mx.__version__,
        "scale": SCALE,
        "common_header_sha256": text_digest(v3._load_v3_common_header()),
        "pieces_sha256": {name: text_digest(text) for name, text in pieces.items()},
        "kernels": kernels,
        "dynamic_checks": dynamic,
        "geometry": geometry_table(),
        "quant_cases": quants,
        "dense_cases": dense,
        "token_cases": tokens,
    }
    path = Path(__file__).with_name("qsa-kv-int8-ref.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(
        f"wrote {path}: {len(kernels)} kernels, {len(quants)} quant, {len(dense)} dense, "
        f"{len(tokens)} token cases; dynamic equal: {[c['equal'] for c in dynamic]}"
    )


if __name__ == "__main__":
    main()
