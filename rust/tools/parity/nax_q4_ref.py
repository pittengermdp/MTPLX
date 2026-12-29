"""Production's 4-bit NAX verify matmul on integer-derived inputs, for the Rust port.

Writes ``nax-q4-ref.json`` beside this script. Nothing here loads a model: it
reads the Qwen4-35B-A3B Optimized-Speed block drafter's ``config.json`` and the
JSON header of its safetensors file, plus the target pack's ``config.json``,
for the route-predicate table, and it calls ``nax_q4_matmul`` on synthetic
arrays. It needs the MTPLX runtime venv's MLX 0.32.2 and the live overlay:

    PYTHONPATH=~/.mtplx/overlay-hol/pkg \
      "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
      rust/tools/parity/nax_q4_ref.py

The lane is ``mtplx/kernels/nax_verify_qmm.py``: ``nax_q4_matmul``, the
Metal 4 NAX ``matmul2d`` kernel plus, where ``split_k > 1``, its float32
partial reduction. Each case records the selector's tile geometry, the actual
launches (grid, threadgroup, template, output shapes/dtypes, kernel name), the
SHA-256 of raw output storage words (little-endian uint16 for bf16/fp16, raw
float32 partials for split-K), a float32-widened digest for neighbours that use
that convention, and raw 16-bit samples at flat row-major indices. Inputs are
hashed too, so the Rust test can first prove its integer generator matches.

Generator (all arithmetic unsigned 64-bit; ``A*i+C`` stays below 2**64 for
every fixture size; floating values are exact binary fractions with <= 5
significant bits so float32 -> bfloat16/float16 casts are lossless):

- ``x`` (shape ``[M, K]``, flat index ``i = m*K + k``):
  ``x[i] = (((i * 1103515245 + 12345) >> 16) & 0xFF) / 128.0 - 1.0``
  (values ``k/128 - 1`` for k in 0..255, i.e. ``[-1.0, 0.9921875]``).
- weight nibbles (flat nibble index ``j = n*K + k``):
  ``nibble(j) = ((j * 1664525 + 1013904223) >> 24) & 0xF``.
  The packed ``weight`` is uint32 ``[N, K/8]``; word ``w`` holds nibbles
  ``k = 8*w .. 8*w+7`` at bits ``4*t`` for t = 0..7 (LSB first, MLX's affine
  packing), i.e. ``weight[n,w] = sum_t nibble(n*K + 8*w + t) << (4*t)``.
- scales (``[N, K/group_size]``, group index ``g = n*(K/group_size) + gi``):
  ``scale = (16 + (((g * 22695477 + 1) >> 16) & 0xF)) / 1024.0``
  (0.015625 .. 0.0302734375, exact in bf16 and fp16).
- biases (same ``g``):
  ``bias = ((((g * 69069 + 1) >> 20) & 0xF) - 8) / 512.0``
  (-0.015625 .. 0.013671875, exact in bf16 and fp16).

The dequantized weights are multiples of 2**-10 with <= 9 significant bits,
so the kernel's internal fp16 unpack ``nibble*scale + bias`` is exact too;
``|x| <= 1``, ``|w| < 0.468`` and ``K <= 10240`` keep every dot far inside
float16 range, with no NaN/Inf possible.

Routing predicates are evaluated under the default environment (the script
clears ambient MTPLX routing overrides and records them). The Qwen4
Optimized-Speed pack is fixed-M4 geometry; its server defaults stamp FR-Spec
(``builtin:qwen38-code-64k``, 65,536 ids) and ``MTPLX_FRSPEC_PACK_BITS=4``, so
the effective production draft head is a compact 65,536 x 2,048 4-bit/g64
head, not the 248,320-row full-vocab head named by the block drafter config.
Both the compact head and the full-vocab fallbacks are evaluated below.

This host's default tile selection never returns ``split_k > 1`` (M5 Max has
40 GPU cores, below the 65-core single-SG threshold, and no Apple11/M6+ narrow
tiles), so split-K cases run with production's explicit
``MTPLX_NAX_NARROW_TILES=1`` switch and with ``tile_override``; both paths are
recorded separately.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import struct
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mtplx import nax_detect
from mtplx.kernels import nax_verify_qmm as nq

FORMAT = "mtplx-nax-q4-parity-v1"
OUT_PATH = Path(__file__).with_name("nax-q4-ref.json")
PACK_NAME = "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
PACK_DIR = Path.home() / ".mtplx" / "models" / PACK_NAME
BLOCK_DRAFTER_DIR = PACK_DIR / "block_drafter"

DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16}
DT_TAGS = {"bfloat16": "bf16", "float16": "fp16"}

# Integer-derived generator constants (see module docstring).
A_X, C_X = 1103515245, 12345
A_W, C_W = 1664525, 1013904223
A_S, C_S = 22695477, 1
A_B, C_B = 69069, 1

# Switches that affect nax_q4 routing, tile selection, kernel names, or the
# draft-head shape. Ambient values are cleared for deterministic default runs.
TRACKED_ENV = [
    "MTPLX_NAX_VERIFY_QMM",
    "MTPLX_NAX_VERIFY_MIN_ROWS",
    "MTPLX_NAX_VERIFY_MAX_ROWS",
    "MTPLX_NAX_VERIFY_MIN_N",
    "MTPLX_NAX_VERIFY_INT8",
    "MTPLX_NAX_NARROW_TILES",
    "MTPLX_NAX_Q4_DUAL_DIE_TILE",
    "MTPLX_NAX_Q4_NONTEMPORAL",
    "MTPLX_NAX_Q4_LOSSLESS",
    "MTPLX_SMODE_Q4_VERIFY_PACKS",
    "MTPLX_BLOCK_DRAFTER_BITS",
    "MTPLX_BLOCK_DRAFTER_GROUP_SIZE",
    "MTPLX_BLOCK_DRAFTER_H32",
    "MTPLX_BLOCK_DRAFTER_FUSED_KERNELS",
    "MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS",
    "MTPLX_BLOCK_DRAFTER_COMPACT_HEAD",
    "MTPLX_BLOCK_DRAFTER_VERIFY_NATIVE",
    "MTPLX_BLOCK_DRAFTER_VERIFY_COMPILED",
    "MTPLX_FRSPEC_DRAFT",
    "MTPLX_FRSPEC_VOCAB",
    "MTPLX_FRSPEC_PACK_BITS",
    "MTPLX_FRSPEC_REQUANT",
]

DEFAULT_SHAPES = [
    ("kv_fused", 512, 2048),
    ("tail_n1000", 1000, 2048),
    ("n1024", 1024, 2048),
    ("q_o_proj", 2048, 2048),
    ("down_proj", 2048, 6144),
    ("fc", 2048, 10240),
    ("qkv_fused", 2560, 2048),
    ("n4096", 4096, 2048),
    ("gate_up_slice", 6144, 2048),
    ("n8192", 8192, 2048),
    ("gu_fused", 12288, 2048),
    ("compact_head_64k", 65536, 2048),
    ("full_vocab_head_248k", 248320, 2048),
]

NARROW_SHAPES = [
    ("split8_kv", 512, 4096),
    ("split8_tail_1000", 1000, 4096),
    ("split8_tail_1001_scalar_reduce", 1001, 4096),
    ("split8_boundary_1023", 1023, 4096),
    ("narrow_boundary_1024", 1024, 4096),
    ("split4_down", 2048, 6144),
    ("split4_fc_2560", 2560, 10240),
    ("split4_upper_4096", 4096, 4096),
    ("narrow_wide_8192", 8192, 2048),
    ("narrow_wide_12288", 12288, 2048),
    ("narrow_wide_65536", 65536, 2048),
]


# ---------------------------------------------------------------------------
# Hashing helpers: raw little-endian storage words, row-major.
# ---------------------------------------------------------------------------


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def raw_words(x: mx.array) -> np.ndarray:
    """Return contiguous storage words as a numpy array (uint16/uint32)."""
    mx.eval(x)
    dtype = x.dtype
    if dtype in (mx.bfloat16, mx.float16):
        return np.ascontiguousarray(np.array(x.view(mx.uint16)))
    if dtype in (mx.float32, mx.uint32):
        return np.ascontiguousarray(np.array(x.view(mx.uint32)))
    if dtype == mx.int32:
        return np.ascontiguousarray(np.array(x))
    raise TypeError(f"unsupported array dtype for raw digest: {dtype}")


def array_raw_digest(x: mx.array) -> str:
    """SHA-256 of raw storage words, row-major, little-endian bytes."""
    words = raw_words(x)
    if x.dtype in (mx.bfloat16, mx.float16):
        data = words.astype("<u2", copy=False).tobytes()
    elif x.dtype in (mx.float32, mx.uint32):
        data = words.astype("<u4", copy=False).tobytes()
    else:
        data = words.astype("<i4", copy=False).tobytes()
    return sha256_hex(data)


def array_f32_digest(x: mx.array) -> str:
    """SHA-256 of row-major little-endian float32 values (exact widening)."""
    arr = np.ascontiguousarray(np.array(x.astype(mx.float32)))
    return sha256_hex(arr.astype("<f4", copy=False).tobytes())


def raw_u16(x: mx.array) -> np.ndarray:
    return np.array(x.view(mx.uint16)).reshape(-1)


# ---------------------------------------------------------------------------
# Integer-derived generator (documented in the module docstring).
# ---------------------------------------------------------------------------


def make_x(m: int, k: int, dtype: str) -> mx.array:
    i = np.arange(m * k, dtype=np.uint64)
    h = i * np.uint64(A_X) + np.uint64(C_X)
    byte = ((h >> np.uint64(16)) & np.uint64(0xFF)).astype(np.float32)
    vals = ((byte / np.float32(128.0)) - np.float32(1.0)).reshape(m, k).astype(np.float32)
    arr = mx.array(vals, dtype=mx.float32).astype(DTYPES[dtype])
    got = np.array(arr.astype(mx.float32)).reshape(m, k)
    assert np.array_equal(got, vals), "x cast was not exact; generator changed"
    return arr


def make_weight(n: int, k: int) -> mx.array:
    words_per_row = k // 8
    out = np.empty((n, words_per_row), dtype=np.uint32)
    chunk_rows = max(1, (1 << 20) // words_per_row)
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        nw = (r1 - r0) * words_per_row
        word_idx = np.arange(nw, dtype=np.uint64) + np.uint64(r0 * words_per_row)
        words = np.zeros(nw, dtype=np.uint32)
        for t in range(8):
            nib_idx = (word_idx << np.uint64(3)) + np.uint64(t)
            h = nib_idx * np.uint64(A_W) + np.uint64(C_W)
            nib = ((h >> np.uint64(24)) & np.uint64(0xF)).astype(np.uint32)
            words |= np.left_shift(nib, np.uint32(4 * t))
        out[r0:r1] = words.reshape(r1 - r0, words_per_row)
    return mx.array(out, dtype=mx.uint32)


def make_scales_biases_f32(n: int, k: int, group_size: int) -> tuple[np.ndarray, np.ndarray]:
    groups = k // group_size
    g = np.arange(n * groups, dtype=np.uint64)
    hs = g * np.uint64(A_S) + np.uint64(C_S)
    scale = (
        (np.uint64(16) + ((hs >> np.uint64(16)) & np.uint64(0xF))).astype(np.float32)
        / np.float32(1024.0)
    ).reshape(n, groups)
    hb = g * np.uint64(A_B) + np.uint64(C_B)
    bias = (
        (((hb >> np.uint64(20)) & np.uint64(0xF)).astype(np.float32) - np.float32(8.0))
        / np.float32(512.0)
    ).reshape(n, groups)
    return np.ascontiguousarray(scale, dtype=np.float32), np.ascontiguousarray(bias, dtype=np.float32)


def cast_f32_exact(arr_f32: np.ndarray, dtype: str) -> mx.array:
    arr = mx.array(arr_f32, dtype=mx.float32).astype(DTYPES[dtype])
    got = np.array(arr.astype(mx.float32)).reshape(arr_f32.shape)
    assert np.array_equal(got, arr_f32), f"{dtype} cast was not exact for generated values"
    return arr


def generator_selftest() -> None:
    """Check the vectorized generator against the literal formulas on tiny cases."""

    def u64(v: int) -> int:
        return v & 0xFFFFFFFFFFFFFFFF

    x_ref = [((((u64(i * A_X + C_X)) >> 16) & 0xFF) / 128.0) - 1.0 for i in range(8)]
    x_got = np.array(make_x(2, 4, "bfloat16").astype(mx.float32)).reshape(-1)[:8].tolist()
    assert x_got == x_ref, (x_got, x_ref)

    n_ref = [((u64(j * A_W + C_W)) >> 24) & 0xF for j in range(8)]
    w_np = np.array(make_weight(1, 64))
    word = int(w_np[0, 0])
    nibbles = [(word >> (4 * t)) & 0xF for t in range(8)]
    assert nibbles == n_ref, (nibbles, n_ref)

    s_ref = (16 + (((u64(0 * A_S + C_S)) >> 16) & 0xF)) / 1024.0
    b_ref = (((((u64(0 * A_B + C_B)) >> 20) & 0xF)) - 8) / 512.0
    sf, bf = make_scales_biases_f32(1, 64, 64)
    assert float(sf[0, 0]) == s_ref and float(bf[0, 0]) == b_ref


# ---------------------------------------------------------------------------
# Kernel launch recorder. Captures production's names, grids, threadgroups,
# output shapes/dtypes and raw output digests for every Metal launch.
# ---------------------------------------------------------------------------

_KERNELS: dict[str, dict[str, Any]] = {}
_LAUNCHES: list[dict[str, Any]] = []
_REAL_METAL_KERNEL = None


def install_launch_recorder() -> None:
    global _REAL_METAL_KERNEL
    if _REAL_METAL_KERNEL is not None:
        return
    _REAL_METAL_KERNEL = mx.fast.metal_kernel

    def factory(**kw: Any):
        name = str(kw["name"])
        header = kw.get("header", "") or ""
        source = kw["source"]
        _KERNELS[name] = {
            "input_names": list(kw["input_names"]),
            "output_names": list(kw["output_names"]),
            "ensure_row_contiguous": bool(kw.get("ensure_row_contiguous", True)),
            "header_sha256": sha256_hex(header.encode()),
            "source_sha256": sha256_hex(source.encode()),
        }
        kernel = _REAL_METAL_KERNEL(**kw)

        def launch(**call: Any):
            outputs = kernel(**call)
            digests = [array_raw_digest(o) for o in outputs]
            shapes = [list(map(int, s)) for s in call["output_shapes"]]
            dtypes = [str(d).removeprefix("mlx.core.") for d in call["output_dtypes"]]
            _LAUNCHES.append(
                {
                    "name": name,
                    "grid": [int(v) for v in call["grid"]],
                    "threadgroup": [int(v) for v in call["threadgroup"]],
                    "template": [[str(k), int(v)] for k, v in call.get("template", [])],
                    "output_shapes": shapes,
                    "output_dtypes": dtypes,
                    "output_sha256": digests,
                    "_outputs": outputs,
                }
            )
            return outputs

        return launch

    mx.fast.metal_kernel = factory


def launch_public(l: dict[str, Any]) -> dict[str, Any]:
    return {
        key: l[key]
        for key in (
            "name",
            "grid",
            "threadgroup",
            "template",
            "output_shapes",
            "output_dtypes",
            "output_sha256",
        )
    }


# ---------------------------------------------------------------------------
# Environment handling.
# ---------------------------------------------------------------------------

_CLEARED_AMBIENT: dict[str, str] = {}


def clean_routing_env() -> None:
    for name in TRACKED_ENV:
        if name in os.environ:
            _CLEARED_AMBIENT[name] = os.environ.pop(name)


@contextmanager
def env_scope(values: dict[str, Any]):
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# Geometry.
# ---------------------------------------------------------------------------


def expected_kernel_name(
    dtype: str,
    group_size: int,
    bm: int,
    n_sgs: int,
    sg_n: int,
    split_k: int,
    nontemporal_w: bool,
    k_spread: bool,
    single_m_tile: bool,
) -> str:
    dt_tag = DT_TAGS[dtype]
    nt_tag = "nt" if nontemporal_w else "ca"
    sp_tag = "sp" if k_spread else "ls"
    mt_tag = "m1" if single_m_tile else "mg"
    return (
        f"mtplx_nax_q4_{dt_tag}_g{group_size}_bm{bm}_s{n_sgs}x{sg_n}"
        f"_sk{split_k}_{nt_tag}_{sp_tag}_{mt_tag}"
    )


def reduce_geometry(dtype: str, split_k: int, m: int, n: int) -> dict[str, Any]:
    dt_tag = DT_TAGS[dtype]
    total = m * n
    use_vec4 = (total % 4) == 0
    work = (total // 4) if use_vec4 else total
    rtgs = (work + nq._Q4_REDUCE_THREADS - 1) // nq._Q4_REDUCE_THREADS
    grid = [rtgs * nq._Q4_REDUCE_THREADS, 1, 1]
    name = (
        f"mtplx_nax_q4_reduce_{dt_tag}_sk{split_k}_"
        + ("v4" if use_vec4 else "s1")
    )
    return {
        "name": name,
        "vec4": use_vec4,
        "grid": grid,
        "threadgroup": [nq._Q4_REDUCE_THREADS, 1, 1],
        "output_shape": [m, n],
        "output_dtype": dtype,
    }


def geometry_for(
    m: int,
    n: int,
    k: int,
    dtype: str,
    group_size: int,
    selector: tuple[int, int, int, int],
    override: tuple[int, int, int] | None,
    nontemporal_w: bool,
    k_spread: bool,
) -> dict[str, Any]:
    sel_bm, sel_n_sgs, sel_sg_n, sel_sk = selector
    if override is None:
        bm, n_sgs, sg_n, split_k = selector
    else:
        bm = sel_bm
        n_sgs, sg_n, split_k = (int(override[0]), int(override[1]), int(override[2]))
    bn = n_sgs * sg_n
    threads = n_sgs * 32
    w_passes = sg_n // 16
    w_bufs = 2 if bn <= 64 else 1
    tg_bytes = n_sgs * w_bufs * sg_n * 64 * 2
    gy = (m + bm - 1) // bm
    single_m_tile = gy == 1
    grid = [((n + bn - 1) // bn) * threads, gy, split_k]
    out_shape = [split_k, m, n] if split_k > 1 else [m, n]
    out_dtype = "float32" if split_k > 1 else dtype
    return {
        "bm": bm,
        "n_sgs": n_sgs,
        "sg_n": sg_n,
        "split_k": split_k,
        "bn": bn,
        "threads": threads,
        "w_passes": w_passes,
        "w_bufs": w_bufs,
        "tg_bytes": tg_bytes,
        "single_m_tile": single_m_tile,
        "grid": grid,
        "nontemporal_w": nontemporal_w,
        "k_spread": k_spread,
        "kernel": expected_kernel_name(
            dtype,
            group_size,
            bm,
            n_sgs,
            sg_n,
            split_k,
            nontemporal_w,
            k_spread,
            single_m_tile,
        ),
        "out_shape": out_shape,
        "out_dtype": out_dtype,
        "reduction_ran": split_k > 1,
    }


# ---------------------------------------------------------------------------
# Case matrix.
# ---------------------------------------------------------------------------


def variant(m: int, dtype: str = "bfloat16", group_size: int = 64, **kw: Any) -> dict[str, Any]:
    return {"m": m, "dtype": dtype, "group_size": group_size, **kw}


def group(
    label: str,
    n: int,
    k: int,
    variants: list[dict[str, Any]],
    *,
    env: dict[str, str] | None = None,
    section: str = "default_env",
) -> dict[str, Any]:
    return {
        "label": label,
        "n": n,
        "k": k,
        "variants": variants,
        "env": dict(env or {}),
        "section": section,
    }


def build_groups() -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []

    def core(label: str, n: int, k: int, extra: list[dict[str, Any]] | None = None) -> None:
        groups.append(group(label, n, k, [variant(m) for m in (5, 6, 7, 8)] + list(extra or [])))

    core(
        "kv_fused_512x2048",
        512,
        2048,
        [
            variant(m) for m in (1, 2, 3, 4)
        ]
        + [
            variant(5, group_size=32),
            variant(8, group_size=32),
            variant(5, dtype="float16"),
            variant(7, dtype="float16"),
            variant(5, dtype="float16", group_size=32),
        ],
    )
    core("n1024x2048", 1024, 2048)
    core(
        "q_o_2048x2048",
        2048,
        2048,
        [
            variant(5, group_size=32),
            variant(8, group_size=32),
            variant(5, dtype="float16"),
            variant(8, dtype="float16"),
            variant(5, dtype="float16", group_size=32),
        ],
    )
    core(
        "down_2048x6144",
        2048,
        6144,
        [variant(5, group_size=32), variant(5, dtype="float16")],
    )
    core(
        "fc_2048x10240",
        2048,
        10240,
        [
            variant(5, group_size=32),
            variant(5, dtype="float16"),
            variant(5, dtype="float16", group_size=32),
        ],
    )
    core(
        "qkv_fused_2560x2048",
        2560,
        2048,
        [
            variant(5, group_size=32),
            variant(8, group_size=32),
            variant(5, dtype="float16"),
            variant(8, dtype="float16"),
            variant(5, dtype="float16", group_size=32),
        ],
    )
    core("n4096x2048", 4096, 2048)
    core("gate_up_slice_6144x2048", 6144, 2048, [variant(5, group_size=32)])
    core("n8192x2048", 8192, 2048)
    core(
        "gu_fused_12288x2048",
        12288,
        2048,
        [
            variant(m) for m in (1, 2, 3, 4)
        ]
        + [
            variant(9),
            variant(16),
            variant(5, group_size=32),
            variant(8, group_size=32),
            variant(5, dtype="float16"),
            variant(8, dtype="float16"),
            variant(5, dtype="float16", group_size=32),
        ],
    )
    core(
        "compact_head_65536x2048",
        65536,
        2048,
        [variant(5, dtype="float16")],
    )
    groups.append(
        group(
            "tail_n1000x2048",
            1000,
            2048,
            [
                variant(5),
                variant(8),
                variant(5, group_size=32),
                variant(5, dtype="float16"),
            ],
        )
    )
    groups.append(
        group("tiny_tail_n64x128", 64, 128, [variant(2, full_output=True)])
    )

    narrow_env = {"MTPLX_NAX_NARROW_TILES": "1"}
    groups.append(
        group(
            "split8_kv_512x4096",
            512,
            4096,
            [variant(5), variant(8), variant(5, dtype="float16"), variant(5, group_size=32)],
            env=narrow_env,
            section="narrow_forced_env",
        )
    )
    groups.append(
        group(
            "split8_tail_n1000x4096",
            1000,
            4096,
            [variant(5)],
            env=narrow_env,
            section="narrow_forced_env",
        )
    )
    groups.append(
        group(
            "split8_tail_n1001x4096",
            1001,
            4096,
            [variant(5)],
            env=narrow_env,
            section="narrow_forced_env",
        )
    )
    groups.append(
        group(
            "split8_boundary_n1023x4096",
            1023,
            4096,
            [variant(5)],
            env=narrow_env,
            section="narrow_forced_env",
        )
    )
    groups.append(
        group(
            "narrow_boundary_n1024x4096",
            1024,
            4096,
            [variant(5)],
            env=narrow_env,
            section="narrow_forced_env",
        )
    )
    groups.append(
        group(
            "split4_down_2048x6144",
            2048,
            6144,
            [variant(5), variant(8), variant(5, dtype="float16"), variant(5, group_size=32)],
            env=narrow_env,
            section="narrow_forced_env",
        )
    )
    groups.append(
        group(
            "split4_fc_2560x10240",
            2560,
            10240,
            [variant(5)],
            env=narrow_env,
            section="narrow_forced_env",
        )
    )
    groups.append(
        group(
            "split4_upper_n4096x4096",
            4096,
            4096,
            [variant(5)],
            env=narrow_env,
            section="narrow_forced_env",
        )
    )

    groups.append(
        group(
            "override_split8_kv_512x4096",
            512,
            4096,
            [variant(5, tile_override=(4, 32, 8))],
            section="tile_override",
        )
    )
    groups.append(
        group(
            "override_split8_tail_n1000x4096",
            1000,
            4096,
            [variant(5, tile_override=(4, 32, 8))],
            section="tile_override",
        )
    )
    groups.append(
        group(
            "override_split8_tail_n1001x4096",
            1001,
            4096,
            [variant(5, tile_override=(4, 32, 8))],
            section="tile_override",
        )
    )
    groups.append(
        group(
            "override_split4_down_2048x6144",
            2048,
            6144,
            [variant(6, tile_override=(4, 32, 4))],
            section="tile_override",
        )
    )
    groups.append(
        group(
            "override_bn64_fullvocab_m4",
            12288,
            2048,
            [variant(4, tile_override=(2, 32, 1), nontemporal_w=True, k_spread=False)],
            section="tile_override",
        )
    )
    groups.append(
        group(
            "fullvocab_head_variant_m5",
            12288,
            2048,
            [variant(5, nontemporal_w=True, k_spread=False)],
            section="explicit_kwargs",
        )
    )
    return groups


def case_name(g: dict[str, Any], v: dict[str, Any]) -> str:
    parts = [
        g["label"],
        f"M{v['m']}",
        DT_TAGS[v["dtype"]],
        f"g{v['group_size']}",
    ]
    if g["env"]:
        parts.append("narrow")
    if v.get("tile_override") is not None:
        parts.append("ovr" + "x".join(str(int(x)) for x in v["tile_override"]))
    if v.get("nontemporal_w") is not None or v.get("k_spread") is not None:
        ntw = v.get("nontemporal_w")
        ks = v.get("k_spread")
        if ntw is not None:
            parts.append("nt" if ntw else "ca")
        if ks is not None:
            parts.append("sp" if ks else "ls")
    return "-".join(parts)


def output_sample_indices(m: int, n: int) -> list[int]:
    raw = [0, 1, 7, n // 2, n - 1, (m // 2) * n + n // 3, (m * n) // 2, m * n - 1]
    out: list[int] = []
    for idx in raw:
        if 0 <= idx < m * n and idx not in out:
            out.append(idx)
    return out


def run_group(g: dict[str, Any]) -> list[dict[str, Any]]:
    n, k = int(g["n"]), int(g["k"])
    weight = make_weight(n, k)
    mx.eval(weight)
    weight_digest = array_raw_digest(weight)
    word0 = int(np.array(weight[0:1, 0:1]).reshape(-1)[0])
    weight_first_nibbles = [(word0 >> (4 * t)) & 0xF for t in range(8)]

    sb_f32_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    cast_cache: dict[tuple[int, str], tuple[mx.array, mx.array]] = {}
    cases: list[dict[str, Any]] = []
    for v in g["variants"]:
        m = int(v["m"])
        dtype = str(v["dtype"])
        gs = int(v["group_size"])
        override = v.get("tile_override")
        override_tuple = tuple(int(x) for x in override) if override is not None else None
        with env_scope(g["env"]):
            if gs not in sb_f32_cache:
                sb_f32_cache[gs] = make_scales_biases_f32(n, k, gs)
            if (gs, dtype) not in cast_cache:
                s_f32, b_f32 = sb_f32_cache[gs]
                cast_cache[(gs, dtype)] = (
                    cast_f32_exact(s_f32, dtype),
                    cast_f32_exact(b_f32, dtype),
                )
            scales, biases = cast_cache[(gs, dtype)]
            x = make_x(m, k, dtype)
            mx.eval(x, weight, scales, biases)

            selector = nq._select_q4_tile(m, n, k)
            nt_arg = v.get("nontemporal_w")
            eff_nt = (
                nq.resolve_q4_nontemporal(n, k)
                if nt_arg is None
                else bool(nt_arg)
            )
            ks_arg = v.get("k_spread")
            eff_spread = (n < 131072) if ks_arg is None else bool(ks_arg)
            geom = geometry_for(
                m,
                n,
                k,
                dtype,
                gs,
                selector,
                override_tuple,
                bool(eff_nt),
                bool(eff_spread),
            )

            _LAUNCHES.clear()
            out = nq.nax_q4_matmul(
                x,
                weight,
                scales,
                biases,
                group_size=gs,
                nontemporal_w=nt_arg,
                tile_override=override_tuple,
                k_spread=ks_arg,
            )
            mx.eval(out)

            dt_tag = DT_TAGS[dtype]
            reduction = {"ran": False}
            if geom["split_k"] > 1:
                red = reduce_geometry(dtype, geom["split_k"], m, n)
                assert len(_LAUNCHES) == 2, (len(_LAUNCHES), case_name(g, v))
                main_l, red_l = _LAUNCHES
                assert main_l["name"] == geom["kernel"], (main_l["name"], geom["kernel"])
                assert main_l["grid"] == geom["grid"], (main_l["grid"], geom["grid"])
                assert main_l["threadgroup"] == [geom["threads"], 1, 1]
                assert main_l["template"] == [["M", m], ["K", k], ["N", n]]
                assert main_l["output_shapes"] == [[geom["split_k"], m, n]]
                assert main_l["output_dtypes"] == ["float32"]
                assert red_l["name"] == red["name"], (red_l["name"], red["name"])
                assert red_l["grid"] == red["grid"], (red_l["grid"], red["grid"])
                assert red_l["threadgroup"] == red["threadgroup"]
                assert red_l["template"] == [["M", m], ["N", n]]
                assert red_l["output_shapes"] == [[m, n]]
                assert red_l["output_dtypes"] == [dtype]
                assert out.shape == (m, n) and out.dtype == DTYPES[dtype]
                out_sha = array_raw_digest(out)
                assert red_l["output_sha256"][0] == out_sha
                reduction = {
                    "ran": True,
                    "kernel": red["name"],
                    "vec4": red["vec4"],
                    "grid": red["grid"],
                    "threadgroup": red["threadgroup"],
                    "partials": {
                        "shape": [geom["split_k"], m, n],
                        "dtype": "float32",
                        "sha256": main_l["output_sha256"][0],
                    },
                    "output_shape": [m, n],
                    "output_dtype": dtype,
                    "output_sha256": red_l["output_sha256"][0],
                }
            else:
                assert len(_LAUNCHES) == 1, (len(_LAUNCHES), case_name(g, v))
                main_l = _LAUNCHES[0]
                assert main_l["name"] == geom["kernel"], (main_l["name"], geom["kernel"])
                assert main_l["grid"] == geom["grid"], (main_l["grid"], geom["grid"])
                assert main_l["threadgroup"] == [geom["threads"], 1, 1]
                assert main_l["template"] == [["M", m], ["K", k], ["N", n]]
                assert main_l["output_shapes"] == [[m, n]]
                assert main_l["output_dtypes"] == [dtype]
                assert out.shape == (m, n) and out.dtype == DTYPES[dtype]
                out_sha = array_raw_digest(out)
                assert main_l["output_sha256"][0] == out_sha

            out_f32 = np.array(out.astype(mx.float32)).reshape(-1)
            assert np.isfinite(out_f32).all(), f"non-finite output in {case_name(g, v)}"
            out_bits = raw_u16(out)
            samples = [
                {
                    "index": int(idx),
                    "bits": f"0x{int(out_bits[idx]):04x}",
                    "value": float(out_f32[idx]),
                }
                for idx in output_sample_indices(m, n)
            ]

            s_f32, b_f32 = sb_f32_cache[gs]
            x_first = np.array(x.astype(mx.float32)).reshape(-1)[:4].tolist()
            s_first = [float(val) for val in s_f32.reshape(-1)[:4]]
            b_first = [float(val) for val in b_f32.reshape(-1)[:4]]
            explicit_kwargs = {}
            if nt_arg is not None:
                explicit_kwargs["nontemporal_w"] = bool(nt_arg)
            if ks_arg is not None:
                explicit_kwargs["k_spread"] = bool(ks_arg)

            case: dict[str, Any] = {
                "name": case_name(g, v),
                "section": g["section"],
                "label": g["label"],
                "M": m,
                "K": k,
                "N": n,
                "dtype": dtype,
                "group_size": gs,
                "env": dict(g["env"]),
                "tile_override": list(override_tuple) if override_tuple is not None else None,
                "kwargs": explicit_kwargs,
                "selector": {
                    "bm": selector[0],
                    "n_sgs": selector[1],
                    "sg_n": selector[2],
                    "split_k": selector[3],
                },
                "geometry": geom,
                "launches": [launch_public(l) for l in _LAUNCHES],
                "reduction": reduction,
                "inputs": {
                    "digests": {
                        "x": array_raw_digest(x),
                        "weight": weight_digest,
                        "scales": array_raw_digest(scales),
                        "biases": array_raw_digest(biases),
                    },
                    "first": {
                        "x": [float(val) for val in x_first],
                        "weight_nibbles": weight_first_nibbles,
                        "scales": s_first,
                        "biases": b_first,
                    },
                },
                "output": {
                    "dtype": dtype,
                    "shape": [m, n],
                    "sha256_raw": out_sha,
                    "sha256_f32": array_f32_digest(out),
                    "samples": samples,
                },
            }
            if v.get("full_output"):
                full_bits = "".join(f"{int(b):04x}" for b in out_bits)
                assert len(full_bits) == 4 * m * n
                rebuilt = b"".join(
                    int(full_bits[4 * i : 4 * i + 4], 16).to_bytes(2, "little")
                    for i in range(m * n)
                )
                assert sha256_hex(rebuilt) == out_sha
                case["output"]["full_bits"] = full_bits
            cases.append(case)
    return cases


# ---------------------------------------------------------------------------
# Route predicates and pack metadata.
# ---------------------------------------------------------------------------


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        n = struct.unpack("<Q", raw_len)[0]
        header = json.loads(fh.read(n))
    return header


def _probe_arrays(
    n: int,
    k: int,
    group_size: int = 64,
    dtype: str = "bfloat16",
    rows: int = 8,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    x = mx.zeros((rows, k), dtype=DTYPES[dtype])
    w = mx.zeros((n, k // 8), dtype=mx.uint32)
    s = mx.zeros((n, k // group_size), dtype=DTYPES[dtype])
    b = mx.zeros((n, k // group_size), dtype=DTYPES[dtype])
    return x, w, s, b


def evaluate_route(
    n: int,
    k: int,
    *,
    group_size: int = 64,
    dtype: str = "bfloat16",
    m_values: range = range(1, 9),
) -> dict[str, Any]:
    """Replicate block_draft runtime `_quantized_linear_call` route logic."""
    x, w, s, b = _probe_arrays(n, k, group_size, dtype, rows=8)
    env_pinned = (
        "MTPLX_NAX_VERIFY_MIN_N" in os.environ
        or "MTPLX_NAX_VERIFY_MIN_ROWS" in os.environ
    )
    table: dict[str, Any] = {
        "dtype": dtype,
        "group_size": group_size,
        "env_pinned": env_pinned,
        "m": [],
        "drafter_nax_q4_wins": [],
        "nax_q4_supported_default": [],
        "effective_min_n": [],
        "effective_min_rows": [],
        "runtime_nax_q4_supported": [],
        "route": [],
    }
    for m in m_values:
        xm = x[:m]
        wins = bool(nq.drafter_nax_q4_wins(m, k, n, dtype=DTYPES[dtype]))
        raw = bool(
            nq.nax_q4_supported(
                xm, w, s, b, group_size=group_size, bits=4, mode="affine"
            )
        )
        eff_min_n: int | None = None
        eff_min_rows: int | None = None
        if not env_pinned:
            if wins:
                eff_min_n = n
            else:
                eff_min_rows = max(5, m + 1)
        supported = bool(
            nq.nax_q4_supported(
                xm,
                w,
                s,
                b,
                group_size=group_size,
                bits=4,
                mode="affine",
                min_n=eff_min_n,
                min_rows=eff_min_rows,
            )
        )
        table["m"].append(int(m))
        table["drafter_nax_q4_wins"].append(wins)
        table["nax_q4_supported_default"].append(raw)
        table["effective_min_n"].append(eff_min_n)
        table["effective_min_rows"].append(eff_min_rows)
        table["runtime_nax_q4_supported"].append(supported)
        table["route"].append(
            "nax_q4_matmul" if supported else "fallback:mx.quantized_matmul"
        )
    table["route_M5_to_M8"] = {
        str(m): table["route"][i] for i, m in enumerate(table["m"]) if 5 <= m <= 8
    }
    table["wins_M5_to_M8"] = {
        str(m): table["drafter_nax_q4_wins"][i]
        for i, m in enumerate(table["m"])
        if 5 <= m <= 8
    }
    return table


def evaluate_draft_head_route(n: int, k: int) -> dict[str, Any]:
    """`_QuantizedDraftTargetHead.logits`: nax_q4_supported(min_rows=5), no wins gate."""
    x, w, s, b = _probe_arrays(n, k, 64, "bfloat16", rows=8)
    min_rows = 5 if "MTPLX_NAX_VERIFY_MIN_ROWS" not in os.environ else None
    table: dict[str, Any] = {
        "m": [],
        "drafter_nax_q4_wins": [],
        "nax_q4_supported_min_rows_5": [],
        "nax_q4_supported_default": [],
        "route": [],
    }
    for m in range(1, 9):
        xm = x[:m]
        wins = bool(nq.drafter_nax_q4_wins(m, k, n, dtype=mx.bfloat16))
        supported_min_rows = bool(
            nq.nax_q4_supported(
                xm,
                w,
                s,
                b,
                group_size=64,
                bits=4,
                mode="affine",
                min_rows=min_rows,
            )
        )
        supported_default = bool(
            nq.nax_q4_supported(xm, w, s, b, group_size=64, bits=4, mode="affine")
        )
        table["m"].append(m)
        table["drafter_nax_q4_wins"].append(wins)
        table["nax_q4_supported_min_rows_5"].append(supported_min_rows)
        table["nax_q4_supported_default"].append(supported_default)
        table["route"].append(
            "nax_q4_matmul" if supported_min_rows else "fallback (target head)"
        )
    return table


def build_routing() -> dict[str, Any]:
    cfg = json.loads((BLOCK_DRAFTER_DIR / "config.json").read_text())
    header = _read_safetensors_header(BLOCK_DRAFTER_DIR / "model.safetensors")
    shapes = {
        key: tuple(int(v) for v in entry["shape"])
        for key, entry in header.items()
        if key != "__metadata__"
    }
    tensor_dtypes = {
        key: str(entry.get("dtype"))
        for key, entry in header.items()
        if key != "__metadata__"
    }
    target_cfg = json.loads((PACK_DIR / "config.json").read_text())
    text_cfg = target_cfg["text_config"]
    quant_cfg = target_cfg["quantization"]
    lm_layout = quant_cfg["language_model.lm_head"]

    n_layers = int(cfg["num_hidden_layers"])
    layer_suffixes = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    ]
    per_layer: dict[str, tuple[int, int]] = {}
    for suffix in layer_suffixes:
        vals = [shapes[f"layers.{i}.{suffix}"] for i in range(n_layers)]
        assert len(set(vals)) == 1, f"layer shapes differ for {suffix}: {vals}"
        per_layer[suffix] = vals[0]

    fc = shapes["fc.weight"]
    q = per_layer["self_attn.q_proj.weight"]
    kp = per_layer["self_attn.k_proj.weight"]
    vp = per_layer["self_attn.v_proj.weight"]
    o = per_layer["self_attn.o_proj.weight"]
    gate = per_layer["mlp.gate_proj.weight"]
    up = per_layer["mlp.up_proj.weight"]
    down = per_layer["mlp.down_proj.weight"]
    attn_conv = shapes["layers.0.attention_conv.kernel_projection.weight"]
    mlp_conv = shapes["layers.0.mlp_conv.kernel_projection.weight"]
    selector = shapes["candidate_selector.hidden_projection.weight"]

    # Assert the measured pack geometry the fixture is shaped around.
    assert n_layers == 5 and int(cfg["hidden_size"]) == 2048
    assert int(cfg["block_size"]) == 8
    assert int(cfg["num_attention_heads"]) == 16
    assert int(cfg["num_key_value_heads"]) == 2 and int(cfg["head_dim"]) == 128
    assert (fc, q, kp, vp, o, gate, up, down) == (
        (2048, 10240),
        (2048, 2048),
        (256, 2048),
        (256, 2048),
        (2048, 2048),
        (6144, 2048),
        (6144, 2048),
        (2048, 6144),
    ), "block drafter projection geometry changed"

    vocab = int(text_cfg["vocab_size"])
    hidden = int(text_cfg["hidden_size"])
    assert vocab == 248320 and hidden == 2048
    assert int(cfg["vocab_size"]) == vocab and int(cfg["draft_vocab_size"]) == vocab
    lm_bits, lm_gs, lm_mode = (
        int(lm_layout["bits"]),
        int(lm_layout["group_size"]),
        str(lm_layout["mode"]),
    )

    # FR-Spec / draft-head production defaults.
    from mtplx.backends import family_settings as _fs
    from mtplx.backends import fences as _fences
    from mtplx.frspec_draft import native_head_layout_supported
    from mtplx.qwen4_fixed_verify import is_qwen4_fixed_verify_config

    plan = _fences.plan(target_cfg)
    draft_vocab_serves = bool(plan is not None and plan.serves(_fences.DRAFT_VOCABULARY))
    fixed_verify_serves = bool(plan is not None and plan.serves(_fences.FIXED_VERIFY))
    fixed_m4 = bool(is_qwen4_fixed_verify_config(target_cfg))
    lm_head_native = bool(native_head_layout_supported(lm_bits, lm_gs, lm_mode))
    tie = bool(text_cfg.get("tie_word_embeddings"))
    fast_lane_stamp = _fs.fast_lane_env_stamp(
        "qwen4_moe", capabilities=(_fs.TENSOR_UNIT_GPU,)
    )
    frspec_pack_bits = fast_lane_stamp.get("MTPLX_FRSPEC_PACK_BITS")
    assert draft_vocab_serves and fixed_m4 and lm_head_native and not tie
    assert frspec_pack_bits == "4", f"unexpected FR-Spec pack bits stamp {frspec_pack_bits!r}"

    vocab_path = (
        Path(nq.__file__).resolve().parent.parent
        / "data"
        / "qwen38_code_ranked_64k.npy"
    )
    ids = np.load(vocab_path, allow_pickle=False).reshape(-1)
    compact_n = int(ids.shape[0])
    assert compact_n == 65536
    compact = {
        "N": compact_n,
        "K": hidden,
        "bits": 4,
        "group_size": 64,
        "mode": "affine",
        "dtype": "bfloat16",
        "propose_rows": int(cfg["block_size"]) - 1,
    }

    quant_counts: dict[str, int] = {}
    affine_4bit = 0
    for path, entry in quant_cfg.items():
        if path in ("bits", "group_size", "mode"):
            continue
        if not isinstance(entry, dict):
            continue
        key = f"q{entry.get('bits')}_g{entry.get('group_size')}_{entry.get('mode')}"
        quant_counts[key] = quant_counts.get(key, 0) + 1
        if (
            entry.get("bits") == 4
            and entry.get("mode") == "affine"
            and path.startswith("language_model.")
        ):
            affine_4bit += 1
    assert affine_4bit == 0, f"main model config has {affine_4bit} affine 4-bit modules"

    # The pack also ships a separate Qwen4 MTP layer sidecar (not used by the
    # DFlash block drafter). Its per-module quantization is inferred from the
    # packed tensor shapes at load: attention/router/shared projections are
    # 8-bit/g64, routed switch_mlp experts are 4-bit/g32 affine (scales+biases,
    # no Hadamard signs).
    mtp_path = PACK_DIR / "mtp.safetensors"
    mtp_sidecar: dict[str, Any] = {
        "file": "mtp.safetensors",
        "present": mtp_path.is_file(),
        "used_by_block_drafter": False,
        "note": (
            "separate Qwen4 MTP layer sidecar; not part of the block drafter path "
            "and not evaluated for nax_q4 routes here. Shapes: routed switch_mlp "
            "experts are 4-bit/g32 affine (gate/up 2048->512, down 512->2048 per "
            "expert), while attention, router and shared experts are 8-bit/g64."
        ),
    }
    if mtp_path.is_file():
        mtp_header = _read_safetensors_header(mtp_path)
        mtp_tensors = {k: v for k, v in mtp_header.items() if k != "__metadata__"}
        mtp_sidecar["tensor_count"] = len(mtp_tensors)
        mtp_sidecar["has_hadamard_sign_tensors"] = any(
            "sign" in k or "lut4" in k for k in mtp_tensors
        )

    def nk(shape: tuple[int, ...]) -> tuple[int, int]:
        return int(shape[0]), int(shape[1])

    core_q4 = {"bits": 4, "group_size": 64, "mode": "affine", "has_biases": True}
    projections: list[dict[str, Any]] = []

    def add_route(
        name: str,
        source: list[str],
        n: int,
        k: int,
        *,
        quantized: dict[str, Any] | None,
        q4_eligible: bool,
        runtime_role: str,
        route: dict[str, Any] | None = None,
        route_note: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "name": name,
            "source": source,
            "N": int(n),
            "K": int(k),
            "quantized": quantized,
            "q4_eligible": bool(q4_eligible),
            "runtime_role": runtime_role,
        }
        if route is not None:
            entry["route_evaluation"] = route
        if route_note is not None:
            entry["route_note"] = route_note
        if extra:
            entry.update(extra)
        projections.append(entry)

    add_route(
        "fc",
        ["fc.weight"],
        nk(fc)[0],
        nk(fc)[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="observe/prefix projection (`drafter.fc`), never fused",
        route=evaluate_route(nk(fc)[0], nk(fc)[1]),
    )
    add_route(
        "fused_qkv",
        ["layers.*.self_attn.q_proj", "layers.*.self_attn.k_proj", "layers.*.self_attn.v_proj"],
        q[0] + kp[0] + vp[0],
        q[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="propose fast path: `_run_layer_fast` projects q+k+v in one call",
        route=evaluate_route(q[0] + kp[0] + vp[0], q[1]),
        extra={"source_shapes": [list(q), list(kp), list(vp)]},
    )
    add_route(
        "fused_kv",
        ["layers.*.self_attn.k_proj", "layers.*.self_attn.v_proj"],
        kp[0] + vp[0],
        kp[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="observe/prefix fast path: `_quantized_linear_call(fused_kv, context)`",
        route=evaluate_route(kp[0] + vp[0], kp[1]),
        extra={"source_shapes": [list(kp), list(vp)]},
    )
    add_route(
        "q_proj",
        ["layers.*.self_attn.q_proj"],
        nk(q)[0],
        nk(q)[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="slice of fused_qkv; called when fused kernels are disabled or on non-fast paths",
        route=evaluate_route(nk(q)[0], nk(q)[1]),
    )
    add_route(
        "k_proj",
        ["layers.*.self_attn.k_proj"],
        nk(kp)[0],
        nk(kp)[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="slice of fused_kv; called when fused kernels are disabled or on non-fast paths",
        route=evaluate_route(nk(kp)[0], nk(kp)[1]),
    )
    add_route(
        "v_proj",
        ["layers.*.self_attn.v_proj"],
        nk(vp)[0],
        nk(vp)[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="slice of fused_kv; called when fused kernels are disabled or on non-fast paths",
        route=evaluate_route(nk(vp)[0], nk(vp)[1]),
    )
    add_route(
        "o_proj",
        ["layers.*.self_attn.o_proj"],
        nk(o)[0],
        nk(o)[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="propose fast path after attention",
        route=evaluate_route(nk(o)[0], nk(o)[1]),
    )
    add_route(
        "gate_proj",
        ["layers.*.mlp.gate_proj"],
        nk(gate)[0],
        nk(gate)[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="slice of fused_gu; called when fused kernels are disabled or on non-fast paths",
        route=evaluate_route(nk(gate)[0], nk(gate)[1]),
    )
    add_route(
        "up_proj",
        ["layers.*.mlp.up_proj"],
        nk(up)[0],
        nk(up)[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="slice of fused_gu; called when fused kernels are disabled or on non-fast paths",
        route=evaluate_route(nk(up)[0], nk(up)[1]),
    )
    add_route(
        "fused_gu",
        ["layers.*.mlp.gate_proj", "layers.*.mlp.up_proj"],
        gate[0] + up[0],
        gate[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="propose fast path: one `_quantized_linear_call(fused_gu, mlp_in)` then split",
        route=evaluate_route(gate[0] + up[0], gate[1]),
        extra={"source_shapes": [list(gate), list(up)]},
    )
    add_route(
        "down_proj",
        ["layers.*.mlp.down_proj"],
        nk(down)[0],
        nk(down)[1],
        quantized=core_q4,
        q4_eligible=True,
        runtime_role="propose fast path after SwiGLU",
        route=evaluate_route(nk(down)[0], nk(down)[1]),
    )
    add_route(
        "attention_conv.kernel_projection",
        ["layers.*.attention_conv.kernel_projection.weight"],
        nk(attn_conv)[0],
        nk(attn_conv)[1],
        quantized=None,
        q4_eligible=False,
        runtime_role="gated-conv kernel projection; `attention_conv` is in `_EXCLUDED_PATH_PARTS`",
        route_note="not quantized (kept BF16 nn.Linear); never reaches nax_q4",
    )
    add_route(
        "mlp_conv.kernel_projection",
        ["layers.*.mlp_conv.kernel_projection.weight"],
        nk(mlp_conv)[0],
        nk(mlp_conv)[1],
        quantized=None,
        q4_eligible=False,
        runtime_role="gated-conv kernel projection; `mlp_conv` is in `_EXCLUDED_PATH_PARTS`",
        route_note="not quantized (kept BF16 nn.Linear); never reaches nax_q4",
    )
    add_route(
        "candidate_selector.hidden_projection",
        ["candidate_selector.hidden_projection.weight"],
        nk(selector)[0],
        nk(selector)[1],
        quantized=None,
        q4_eligible=False,
        runtime_role="selector is high precision by default (`quantize_selector=False`)",
        route_note="not quantized (BF16); never reaches nax_q4",
    )
    add_route(
        "compact_draft_head_64k",
        ["FR-Spec pruned target lm_head rows: builtin:qwen38-code-64k (65,536 ids)"],
        compact_n,
        hidden,
        quantized={"bits": 4, "group_size": 64, "mode": "affine", "has_biases": True},
        q4_eligible=True,
        runtime_role=(
            "propose scoring calls `_quantized_linear_call(compact_head, rows_for_compact)`; "
            "`rows = x[0, 1:]` = block_size-1 = 7 for block 8"
        ),
        route=evaluate_route(compact_n, hidden),
        route_note=(
            "effective production default when FR-Spec is installed: fast-lane stamp sets "
            "MTPLX_FRSPEC_PACK_BITS=4, server stamps MTPLX_FRSPEC_DRAFT=1 and "
            "MTPLX_FRSPEC_VOCAB=builtin:qwen38-code-64k; if requantization to 4-bit fails, "
            "the compact head stays 8-bit/g64 and does NOT take nax_q4"
        ),
        extra={"actual_propose_rows_M": compact["propose_rows"]},
    )
    add_route(
        "full_vocab_q4_draft_head_248k_hypothetical",
        ["full-vocab target lm_head copy rebuilt as 4-bit/g64 (MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS=4)"],
        vocab,
        hidden,
        quantized={"bits": 4, "group_size": 64, "mode": "affine", "has_biases": True},
        q4_eligible=True,
        runtime_role="`_QuantizedDraftTargetHead.logits` when no compact head is present",
        route=evaluate_route(vocab, hidden),
        route_note=(
            "not built by default (`reuse_only=True`); the head path uses "
            "nax_q4_supported(min_rows=5) without drafter_nax_q4_wins; see draft_head"
        ),
        extra={"head_logits_route": evaluate_draft_head_route(vocab, hidden)},
    )
    add_route(
        "target_lm_head_q8_248k",
        ["language_model.lm_head"],
        vocab,
        hidden,
        quantized={"bits": lm_bits, "group_size": lm_gs, "mode": lm_mode, "has_biases": True},
        q4_eligible=False,
        runtime_role=(
            "default TargetHead when FR-Spec/compact head is off and no q4 draft copy is built: "
            "`lm_head(rows)` uses 8-bit g64"
        ),
        route_note="8-bit affine (mx.quantized_matmul/qmm8); not a 4-bit nax_q4 route",
    )

    draft_head = {
        "block_drafter_config": {
            "path": "~/.mtplx/models/" + PACK_NAME + "/block_drafter/config.json",
            "sha256": sha256_hex((BLOCK_DRAFTER_DIR / "config.json").read_bytes()),
            "model_type": cfg.get("model_type"),
            "architectures": cfg.get("architectures"),
            "hidden_size": int(cfg["hidden_size"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "num_hidden_layers": n_layers,
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["head_dim"]),
            "vocab_size": vocab,
            "draft_vocab_size": int(cfg["draft_vocab_size"]),
            "block_size": int(cfg["block_size"]),
            "target_layer_ids": (cfg.get("dflash_config") or {}).get("target_layer_ids"),
            "has_compact_head_fields": False,
        },
        "block_drafter_projections": {
            "fc": {"N": nk(fc)[0], "K": nk(fc)[1], "tensor": "fc.weight", "dtype": tensor_dtypes["fc.weight"]},
            "q_proj": {"N": nk(q)[0], "K": nk(q)[1]},
            "k_proj": {"N": nk(kp)[0], "K": nk(kp)[1]},
            "v_proj": {"N": nk(vp)[0], "K": nk(vp)[1]},
            "o_proj": {"N": nk(o)[0], "K": nk(o)[1]},
            "gate_proj": {"N": nk(gate)[0], "K": nk(gate)[1]},
            "up_proj": {"N": nk(up)[0], "K": nk(up)[1]},
            "gate_up_fused": {"N": gate[0] + up[0], "K": gate[1]},
            "down_proj": {"N": nk(down)[0], "K": nk(down)[1]},
        },
        "target_model": {
            "model_type": text_cfg.get("model_type"),
            "hidden_size": hidden,
            "head_dim": int(text_cfg["head_dim"]),
            "num_hidden_layers": int(text_cfg["num_hidden_layers"]),
            "vocab_size": vocab,
            "tie_word_embeddings": tie,
            "quantization_scope": "config['quantization'] (520 main-model layer modules + lm_head + embed_tokens)",
            "quantization_counts": quant_counts,
            "affine_4bit_modules": affine_4bit,
            "mtp_sidecar": mtp_sidecar,
            "nax_q4_default_routes": (
                "none on the main target model: its modules are 8-bit affine or 4-bit lut4_lm "
                "(not affine); target nax_q4 needs S-Mode Q4 shadow packs or another 4-bit "
                "affine pack. The separate MTP layer sidecar is not on the block-drafter path."
            ),
        },
        "frspec": {
            "enabled_by_default_in_server": bool(fixed_m4 and draft_vocab_serves and lm_head_native and not tie),
            "fixed_m4_config": fixed_m4,
            "fixed_verify_fence_serves": fixed_verify_serves,
            "draft_vocabulary_fence_serves": draft_vocab_serves,
            "lm_head_layout": [lm_bits, lm_gs, lm_mode],
            "lm_head_native_layout_supported": lm_head_native,
            "tie_word_embeddings": tie,
            "server_default_overrides_when_load_mtp": {
                "MTPLX_FRSPEC_DRAFT": "1",
                "MTPLX_FRSPEC_VOCAB": "builtin:qwen38-code-64k",
                "MTPLX_FRSPEC_PACK_BITS": str(frspec_pack_bits),
            },
            "fast_lane_stamp_frspec_keys": {
                key: value
                for key, value in fast_lane_stamp.items()
                if "FRSPEC" in key
            },
            "builtin_vocab": {
                "name": "builtin:qwen38-code-64k",
                "file": "mtplx/data/qwen38_code_ranked_64k.npy",
                "n": compact_n,
                "sha256": sha256_hex(vocab_path.read_bytes()),
                "ids_min": int(ids.min()),
                "ids_max": int(ids.max()),
            },
        },
        "production_default": {
            "compact_head": compact,
            "requantized_from": {"bits": lm_bits, "group_size": lm_gs, "mode": lm_mode},
            "requantized_to": {"bits": 4, "group_size": 64, "mode": "affine"},
            "note": (
                "compact head is installed at model construction, pruned from the target "
                "lm_head and requantized to 4-bit/g64 because the fixed-M4 server defaults stamp "
                "MTPLX_FRSPEC_PACK_BITS=4; propose scoring calls it with M=7 rows for block_size=8"
            ),
        },
        "fallbacks": {
            "no_frspec_no_q4_copy": {
                "head": "TargetHead -> target language_model.lm_head",
                "N": vocab,
                "K": hidden,
                "quantized": {"bits": lm_bits, "group_size": lm_gs, "mode": lm_mode},
                "q4_route": False,
                "note": "FR-Spec off / compact head disabled; target 8-bit full-vocab head",
            },
            "explicit_q4_full_vocab_copy": {
                "head": "_QuantizedDraftTargetHead -> _get_or_build_q4_draft_lm_head",
                "trigger": "MTPLX_BLOCK_DRAFTER_DRAFT_HEAD_BITS=4 (or a cached/S-mode 4-bit pack)",
                "N": vocab,
                "K": hidden,
                "quantized": {"bits": 4, "group_size": 64, "mode": "affine"},
                "q4_route_M5_to_M8": True,
                "note": (
                    "reuse_only=True by default so no copy is built; when built, "
                    "_QuantizedDraftTargetHead.logits calls nax_q4_supported(min_rows=5) and then "
                    "nax_q4_matmul; nax_q4_supported default min_n=8192 is satisfied by N=248,320"
                ),
            },
            "compact_requant_failure": {
                "head": "pruned compact head kept at original 8-bit/g64",
                "N": compact_n,
                "K": hidden,
                "quantized": {"bits": 8, "group_size": 64, "mode": "affine"},
                "q4_route": False,
                "note": "install_frspec_draft_head logs requantization_failed and retains pack precision",
            },
        },
        "compact_or_full_vocab": (
            "block_drafter/config.json names a full 248,320-vocab head and ships no compact rows; "
            "production serving's fixed-M4 defaults stamp FR-Spec builtin:qwen38-code-64k and "
            "MTPLX_FRSPEC_PACK_BITS=4, so the effective head is compact N=65,536 at 4-bit/g64 "
            "(requantized from the target Q8/g64 lm_head). With FR-Spec off it falls back to the "
            "full-vocab 8-bit target head (or a full-vocab 4-bit copy when explicitly requested)."
        ),
    }

    return {
        "draft_head": draft_head,
        "projections": projections,
        "notes": [
            "Route table replicates `block_draft/runtime.py::_quantized_linear_call`: when "
            "`drafter_nax_q4_wins` is True, `min_n=out_n` is passed to `nax_q4_supported`; when "
            "False, `min_rows=max(5, rows+1)` is passed so M<=4 and losing shapes stay on qmm4.",
            "`nax_q4_supported`'s default `min_n` is 8192, so raw support is False for N<8192 "
            "even when the runtime overrides min_n for winning drafter projections.",
            "`_QuantizedDraftTargetHead.logits` (full-vocab q4 copy path) uses "
            "`nax_q4_supported(..., min_rows=5)` with no min_n override and no wins fence.",
            "The main target config['quantization'] has 421 Q8/g64 affine modules and 101 "
            "Q4/g32 lut4_lm routed-expert modules; zero affine 4-bit modules there, so nax_q4 "
            "is not used on the main target model by default. The separate mtp.safetensors "
            "sidecar has affine 4-bit/g32 routed experts and 8-bit/g64 attention/router/shared "
            "projections, but it is not part of the block-drafter path.",
        ],
    }


# ---------------------------------------------------------------------------
# Tile selection tables.
# ---------------------------------------------------------------------------


SELECTION_M = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16]


def selection_table(shapes: list[tuple[str, int, int]], *, narrow: bool) -> list[dict[str, Any]]:
    env = {"MTPLX_NAX_NARROW_TILES": "1"} if narrow else {}
    rows: list[dict[str, Any]] = []
    with env_scope(env):
        for label, n, k in shapes:
            for m in SELECTION_M:
                bm, n_sgs, sg_n, split_k = nq._select_q4_tile(m, n, k)
                nt = bool(nq.resolve_q4_nontemporal(n, k))
                k_spread = n < 131072
                bn = n_sgs * sg_n
                threads = n_sgs * 32
                gy = (m + bm - 1) // bm
                grid = [((n + bn - 1) // bn) * threads, gy, split_k]
                rows.append(
                    {
                        "label": label,
                        "M": m,
                        "K": k,
                        "N": n,
                        "bm": bm,
                        "n_sgs": n_sgs,
                        "sg_n": sg_n,
                        "split_k": split_k,
                        "bn": bn,
                        "threads": threads,
                        "grid": grid,
                        "single_m_tile": gy == 1,
                        "nontemporal_w": nt,
                        "k_spread": k_spread,
                    }
                )
    return rows


def main() -> None:
    started = time.perf_counter()
    clean_routing_env()
    generator_selftest()

    from mtplx.kernels.nax_q8_matmul import gpu_core_count

    # Build the routing/selection tables before installing the Metal launch
    # recorder: importing the pack-contract helpers pulls in mlx_lm's module-level
    # gated_delta kernel factories, which are not part of this fixture.
    routing = build_routing()
    tile_selection = {
        "default_env": selection_table(DEFAULT_SHAPES, narrow=False),
        "narrow_forced_env": selection_table(NARROW_SHAPES, narrow=True),
        "note": (
            "M values 1..9 and 16; split_k>1 only appears when narrow tiles are forced "
            "(MTPLX_NAX_NARROW_TILES=1) and M<=8; bm=16 for M>=9 disables narrow_8, so "
            "M=9..16 keep the default 4x32 tiles and split_k=1."
        ),
    }
    install_launch_recorder()

    groups = build_groups()
    cases: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for g in groups:
        t0 = time.perf_counter()
        group_cases = run_group(g)
        for case in group_cases:
            assert case["name"] not in seen_names, f"duplicate case name {case['name']}"
            seen_names.add(case["name"])
        cases.extend(group_cases)
        print(
            f"  {g['label']}: {len(group_cases)} cases ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    doc: dict[str, Any] = {
        "format": FORMAT,
        "description": (
            "Production nax_q4_matmul outputs, tile geometry, launches, route predicates and "
            "draft-head shape for the Rust port. Integer-derived inputs; no model weights loaded."
        ),
        "written_by": "rust/tools/parity/nax_q4_ref.py",
        "hash_conventions": {
            "row_major": True,
            "output_sha256_raw": (
                "SHA-256 over concatenated little-endian storage words in row-major order: "
                "uint16 for bfloat16/float16, uint32 for float32 (split-K partials). Equals "
                "raw contiguous buffer bytes on little-endian hosts."
            ),
            "output_sha256_f32": (
                "SHA-256 over row-major little-endian float32 values after exact widening of "
                "bfloat16/float16 to float32 (for fixtures using that convention)."
            ),
            "input_digests": (
                "same raw convention: x/scales/biases in target dtype (uint16 words), weight "
                "as little-endian uint32 packed words [N, K/8]."
            ),
            "samples": (
                "flat row-major output index; bits = raw 16-bit storage word printed 0x%04x; "
                "value = exact float32-widened value as JSON number."
            ),
        },
        "production": {
            "module": "~/.mtplx/overlay-hol/pkg/mtplx/kernels/nax_verify_qmm.py",
            "module_sha256": sha256_hex(Path(nq.__file__).resolve().read_bytes()),
            "function": "nax_q4_matmul",
        },
        "environment": {
            "python": {
                "version": platform.python_version(),
                "implementation": platform.python_implementation(),
            },
            "mlx": mx.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "gpu": {
                "architecture": nax_detect.gpu_architecture(),
                "cores": int(gpu_core_count()),
                "nax_available": bool(nax_detect.nax_available()),
                "bf16_hardware_supported": bool(nq.bf16_hardware_supported()),
                "narrow_tile_available": bool(nq.nax_narrow_tile_available()),
                "nax_verify_enabled": bool(nq.nax_verify_enabled()),
                "metal_available": bool(mx.metal.is_available()),
                "default_device": str(mx.default_device()),
            },
            "resolved": {
                "min_rows": int(nq.resolved_min_rows()),
                "max_rows": int(nq.resolved_max_rows()),
                "min_n": int(nq.resolved_min_n()),
                "supported_groups": list(nq.SUPPORTED_GROUPS),
                "supported_dtypes": ["bfloat16", "float16"],
            },
            "switches": {
                "tracked": TRACKED_ENV,
                "ambient_overrides_cleared": dict(sorted(_CLEARED_AMBIENT.items())),
                "default_env_values": {name: None for name in TRACKED_ENV},
                "narrow_forced_env": {"MTPLX_NAX_NARROW_TILES": "1"},
                "explicit_kwargs_section": {
                    "nontemporal_w": True,
                    "k_spread": False,
                },
                "tile_override_section": "tile_override=(n_sgs, sg_n, split_k)",
            },
        },
        "generator": {
            "x": {
                "shape": "[M, K]",
                "flat_index": "i = m*K + k, m in [0,M), k in [0,K)",
                "formula": "x[i] = (((i * 1103515245 + 12345) >> 16) & 0xFF) / 128.0 - 1.0",
                "arithmetic": "unsigned 64-bit; no wrap for fixture sizes",
                "range": [-1.0, 0.9921875],
            },
            "weight": {
                "shape": "[N, K/8] uint32 packed",
                "flat_nibble_index": "j = n*K + k, n in [0,N), k in [0,K)",
                "formula": "nibble(j) = ((j * 1664525 + 1013904223) >> 24) & 0xF",
                "packing": (
                    "weight[n,w] = sum_{t=0..7} nibble(n*K + 8*w + t) << (4*t); "
                    "nibble k=8*w+t sits at bits 4*t of word w (LSB first)"
                ),
            },
            "scales": {
                "shape": "[N, K/group_size] target dtype",
                "flat_group_index": "g = n*(K/group_size) + gi",
                "formula": "scale = (16 + (((g * 22695477 + 1) >> 16) & 0xF)) / 1024.0",
                "range": [0.015625, 0.0302734375],
            },
            "biases": {
                "shape": "[N, K/group_size] target dtype",
                "flat_group_index": "same g as scales",
                "formula": "bias = ((((g * 69069 + 1) >> 20) & 0xF) - 8) / 512.0",
                "range": [-0.015625, 0.013671875],
            },
            "conversions": (
                "All floating values are exact binary fractions with <=5 significant bits; "
                "float32 -> bfloat16/float16 casts are exact. Rust can build them directly in "
                "the target dtype (or from float32 with the same exact values)."
            ),
            "safety": (
                "|x| <= 1; decoded |w| <= 15*31/1024 + 8/512 < 0.468; |dot| <= K*0.468 < 4800 "
                "for K<=10240, far below float16 65504; no NaN/Inf possible; dequantized weights "
                "are exact in fp16 (multiples of 2^-10 with <=9 significant bits)."
            ),
            "constants": {
                "x": {"A": A_X, "C": C_X, "shift": 16, "mask": 255},
                "weight": {"A": A_W, "C": C_W, "shift": 24, "mask": 15},
                "scales": {"A": A_S, "C": C_S, "shift": 16, "mask": 15},
                "biases": {"A": A_B, "C": C_B, "shift": 20, "mask": 15},
            },
            "self_test_passed": True,
        },
        "routing": routing,
        "tile_selection": tile_selection,
        "cases": cases,
        "kernels": {
            name: _KERNELS[name]
            for name in sorted(_KERNELS)
            if name.startswith("mtplx_nax_q4_")
        },
        "notes": [
            "Defaults on this M5 Max (applegpu_g17s, 40 GPU cores, no narrow tiles): "
            "`_select_q4_tile` returns `(8,4,32,1)` for M<=8 and N<131072, `(16,4,32,1)` for "
            "M=9..16, `(8,4,32,1)` for N=65536, and `(8,2,32,1)` for M<=4 with N>=131072. "
            "Default `split_k` is always 1 on this host.",
            "Narrow fork uses 8x16 tiles: M<=8 has `narrow_8=True`, giving split_k=8 for "
            "N<1024 & K>=4096 and split_k=4 for 2048<=N<=4096 & K>=4096; M>=9 uses bm=16 so "
            "`narrow_8` is False and split_k stays 1.",
            "N=1024 is the exact split-K boundary: with narrow tiles forced, N=1023 -> "
            "split_k=8 but N=1024 -> split_k=1.",
            "The 1001-row tail with M=5 (total 5005 not divisible by 4) selects the scalar "
            "reduction kernel `..._s1`; 1000 and 512 select the vec4 reduction `..._v4`.",
            "`resolve_q4_nontemporal` enables `nt` for N>=65536 (compact head 65536 and "
            "full-vocab head 248320); `k_spread` is True for N<131072 (`sp`) and False for "
            "N>=131072 (`ls`, full-vocab head 248320).",
            "N=248320 matmul cases are omitted to keep memory light; its selector row, "
            "`ls`/`nt` kernel variant, and full-vocab head routes are covered by the "
            "tile_selection table and by the 12288-wide explicit-kwargs/tile_override cases.",
            "Tiny N=64 case stores full output bits (2 rows x 64 columns) for an easy "
            "elementwise parity check; it is the only case with `full_bits`.",
        ],
    }

    OUT_PATH.write_text(json.dumps(doc, indent=1) + "\n")
    nax_kernels = [n for n in _KERNELS if n.startswith("mtplx_nax_q4_")]
    print(
        f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes, "
        f"{len(cases)} cases, {len(nax_kernels)} kernels, "
        f"{time.perf_counter() - started:.1f}s)"
    )


if __name__ == "__main__":
    main()
