#!/usr/bin/env python3
"""Production 3.0's shared-expert gate/up width at prefill row counts.

Mechanism behind the README's "MTPLX_FUSED_GATE_UP=1 changes a prefill body of
more than 32 rows (unchanged at 32, changed at 33)":

* Python's `_fuse_gate_up_sanitize` fuses the shared expert's gate_proj and
  up_proj into one `_FusedGateUpMLP` (`gu_weight` = `[gate; up]`).  On the
  Optimized-Speed pack that is an affine 8-bit g64 projection of **1024**
  output rows (2 * 512), against two **512**-row projections when unfused.
* MLX 0.32.2's affine `quantized_matmul` rounds by output width for row counts
  **33..512**: one 1024-row call and two 512-row calls agree at <=32 rows and
  again from 513 rows on, and differ between.  (An MLX width effect, not a
  pairing effect: the routed gate/up tile kernel is bit-inert.)
* The Rust port's M5 glue left `Fusion::MoeJoin` off and ran the shared
  expert as two 512-row projections, i.e. Python's *unfused* arm; on a prompt
  whose prefill chunk has 33..512 rows (autumn's 34/35) that is the wrong arm.
* Joining the router (256 rows) with the shared gate/up (1024) into 1280 rows
  is a third rounding: it differs from the separate 256-row router up to 1024
  rows.

This script records the equality table and output digests on this MLX for
deterministic integer-derived inputs, so the mechanism is reproducible without
loading a model.  `moe::tests::fused_shared_gate_up_matches_pythons_width_boundaries`
pins the same boundary in Rust.

Run with the runtime venv's Python (no overlay needed, tiny GPU work):

    "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
        rust/tools/parity/fused_gateup_prefill_ref.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform

import mlx.core as mx
import numpy as np

HIDDEN = 2048
SHARED_INTERMEDIATE = 512
ROUTER_OUT = 256
ROWS = [1, 8, 32, 33, 34, 35, 48, 64, 128, 256, 511, 512, 513, 600, 1024, 1025, 1280, 2048, 3523]


def codes(out: int, inputs: int) -> np.ndarray:
    """Packed 8-bit affine codes as uint32 [out, inputs/4]."""
    r = np.arange(out, dtype=np.uint32)[:, None]
    c = np.arange(inputs // 4, dtype=np.uint32)[None, :]
    b0 = (r * 37 + c * 11 + 3) % 256
    b1 = (r * 17 + c * 29 + 5) % 256
    b2 = (r * 7 + c * 43 + 9) % 256
    b3 = (r * 53 + c * 3 + 13) % 256
    return (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).astype(np.uint32)


def scales(out: int, inputs: int, group: int = 64) -> np.ndarray:
    """Exact binary fractions in bf16: 2^-7 .. 7 * 2^-7."""
    r = np.arange(out, dtype=np.uint32)[:, None]
    g = np.arange(inputs // group, dtype=np.uint32)[None, :]
    return ((1 + ((r * 5 + g * 3 + 1) % 7)) * (1.0 / 128.0)).astype(np.float32)


def biases(out: int, inputs: int, group: int = 64) -> np.ndarray:
    """Exact binary fractions: -4 .. 3 * 2^-8."""
    r = np.arange(out, dtype=np.uint32)[:, None]
    g = np.arange(inputs // group, dtype=np.uint32)[None, :]
    # Signed arithmetic before the float cast: uint32 - 4 underflows.
    return ((np.arange(out, dtype=np.int64)[:, None] * 3
             + np.arange(inputs // group, dtype=np.int64)[None, :] * 7 + 2) % 8 - 4
            ).astype(np.float32) / 256.0


def activation(rows: int) -> np.ndarray:
    r = np.arange(rows, dtype=np.uint32)[:, None]
    c = np.arange(HIDDEN, dtype=np.uint32)[None, :]
    return ((np.arange(rows, dtype=np.int64)[:, None] * 13
             + np.arange(HIDDEN, dtype=np.int64)[None, :] * 7) % 17 - 8
            ).astype(np.float32) / 64.0


def as_bf16(values: np.ndarray) -> mx.array:
    return mx.array(values, dtype=mx.float32).astype(mx.bfloat16)


def qmm(x: mx.array, packed: np.ndarray, scale: np.ndarray, bias: np.ndarray) -> mx.array:
    """The plain quantized matmul: Python's router and a joined projection."""
    weight = mx.array(packed, dtype=mx.uint32)
    s = as_bf16(scale)
    b = as_bf16(bias)
    return mx.quantized_matmul(x, weight, s, b, transpose=True, group_size=64, bits=8, mode="affine")


def project(x: mx.array, packed: np.ndarray, scale: np.ndarray, bias: np.ndarray, rows: int) -> mx.array:
    """Python's `_projection` for the shared expert: DQ-GEMM from 512 rows."""
    weight = mx.array(packed, dtype=mx.uint32)
    s = as_bf16(scale)
    b = as_bf16(bias)
    if rows >= 512:
        dense = mx.dequantize(weight, s, b, group_size=64, bits=8, mode="affine")
        return mx.matmul(x, dense.T)
    return mx.quantized_matmul(x, weight, s, b, transpose=True, group_size=64, bits=8, mode="affine")


def digest(array: mx.array) -> str:
    raw = np.asarray(array.astype(mx.bfloat16).view(mx.uint16)).tobytes()
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    router = (codes(ROUTER_OUT, HIDDEN), scales(ROUTER_OUT, HIDDEN), biases(ROUTER_OUT, HIDDEN))
    gate = (codes(SHARED_INTERMEDIATE, HIDDEN), scales(SHARED_INTERMEDIATE, HIDDEN), biases(SHARED_INTERMEDIATE, HIDDEN))
    up = (codes(SHARED_INTERMEDIATE, HIDDEN), scales(SHARED_INTERMEDIATE, HIDDEN), biases(SHARED_INTERMEDIATE, HIDDEN))
    fused = (
        np.concatenate([gate[0], up[0]], axis=0),
        np.concatenate([gate[1], up[1]], axis=0),
        np.concatenate([gate[2], up[2]], axis=0),
    )
    joined = (
        np.concatenate([router[0], fused[0]], axis=0),
        np.concatenate([router[1], fused[1]], axis=0),
        np.concatenate([router[2], fused[2]], axis=0),
    )
    out = {
        "python": platform.python_version(),
        "mlx": mx.__version__,
        "device": str(mx.default_device()),
        "pack": "Optimized-Speed shared-expert geometry",
        "shapes": {
            "hidden": HIDDEN,
            "shared_intermediate": SHARED_INTERMEDIATE,
            "router_out": ROUTER_OUT,
            "fused_gu_out": 2 * SHARED_INTERMEDIATE,
            "joined_out": ROUTER_OUT + 2 * SHARED_INTERMEDIATE,
            "bits": 8,
            "group_size": 64,
        },
        "formulas": {
            "weight_codes": "bytes of uint32: b0=(r*37+c*11+3)%256, b1=(r*17+c*29+5)%256, b2=(r*7+c*43+9)%256, b3=(r*53+c*3+13)%256; r=out row, c=packed word",
            "scales": "(1 + ((r*5 + g*3 + 1) % 7)) / 128, g=group",
            "biases": "(((r*3 + g*7 + 2) % 8) - 4) / 256",
            "x": "(((r*13 + c*7) % 17) - 8) / 64, r=row, c=input column",
            "dq_gemm": "shared gate/up projections use mx.dequantize + mx.matmul at rows >= 512 (Python _projection / _linear); the router and the hypothetical joined projection stay plain quantized_matmul (Python self.gate is not _projection)",
        },
        "rows": {},
    }
    for rows in ROWS:
        x = as_bf16(activation(rows))
        # Plain quantized matmuls (what the Rust port's QuantizedLinear::forward
        # runs for these widths) and Python's production `_projection` calls
        # (DQ-GEMM at rows >= 512 for the shared gate/up; the router stays qmm).
        q_r = qmm(x, *router)
        q_g = qmm(x, *gate)
        q_u = qmm(x, *up)
        q_f = qmm(x, *fused)
        q_j = qmm(x, *joined)
        p_g = project(x, *gate, rows)
        p_u = project(x, *up, rows)
        p_f = project(x, *fused, rows)
        mx.eval(q_r, q_g, q_u, q_f, q_j, p_g, p_u, p_f)

        def eq(a: mx.array, b: mx.array) -> bool:
            return bool(mx.array_equal(a, b).item())

        # Production's fused shared gate/up vs the unfused arm (two 512-row calls).
        fused_vs_separate = eq(p_f, mx.concatenate([p_g, p_u], axis=-1))
        # The router remains its own 256-row call in production; joining it with
        # the shared gate/up (Rust's MoeJoin) changes its bits up to 1024 rows.
        router_separate = eq(q_r, q_j[..., :ROUTER_OUT])
        gu_in_joined = eq(p_f, q_j[..., ROUTER_OUT:])
        entry = {
            "fused_1024_equals_separate_2x512": fused_vs_separate,
            "separate_router_equals_joined_router": router_separate,
            "fused_gu_equals_joined_gu_slice": gu_in_joined,
            "digest": {
                "qmm": {
                    "router_256": digest(q_r),
                    "separate_gate_512": digest(q_g),
                    "separate_up_512": digest(q_u),
                    "fused_gu_1024": digest(q_f),
                    "joined_1280": digest(q_j),
                },
                "production": {
                    "router_256": digest(q_r),
                    "separate_gate_512": digest(p_g),
                    "separate_up_512": digest(p_u),
                    "fused_gu_1024": digest(p_f),
                    "joined_1280": digest(q_j),
                },
            },
        }
        out["rows"][str(rows)] = entry
        print(
            f"rows={rows:5d} fused1024==sep2x512:{fused_vs_separate} "
            f"router256==joined_router:{router_separate} fused==joined_gu:{gu_in_joined}"
        )
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fused-gateup-prefill-ref.json")
    with open(path, "w") as handle:
        json.dump(out, handle, indent=1)
        handle.write("\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
