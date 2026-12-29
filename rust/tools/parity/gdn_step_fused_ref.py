#!/usr/bin/env python3
"""Python 3.0's one-dispatch GDN decode step (`gdn_step_fused.fused_gdn_step`).

`MTPLX_FUSED_GDN_STEP=1` serves every S = 1 GDN forward (target-only AR and
the first decode token) through this kernel, whose arithmetic is not the
stock chain's (its own ``metal::exp``/``metal::log`` and reduction order; the
shipped Python test allows 5e-3 relative error against the chain).  The port's
`gdn_step.rs` is the stock-exact port of Python's *verify-row* kernel
`gdn_rows_fused.py`, so it cannot serve S = 1 production parity.  This fixture
records Python's exact bits for deterministic integer-derived inputs on the
Qwen4-35B geometry (C=8192, QK=2048, Hk=16, Hv=32, HD=128, K=4, sigmoid gate),
for `cargo test -p mtplx-qwen4 gdn_step_fused`.

Run with the runtime venv's Python and the overlay on PYTHONPATH:

    PYTHONPATH=~/.mtplx/overlay-hol/pkg \
    "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
        rust/tools/parity/gdn_step_fused_ref.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform

import mlx.core as mx
import numpy as np

from mtplx.kernels import gdn_step_fused

C = 8192
QK = 2048
HK = 16
HV = 32
HD = 128
KSIZE = 4
VAL = HV * HD


def bf16_int(n: int, mul: int, add: int, mod: int, shift: int, denom: float) -> mx.array:
    i = np.arange(n, dtype=np.int64)
    values = (((i * mul + add) % mod) - shift).astype(np.float32) / denom
    return mx.array(values, dtype=mx.float32).astype(mx.bfloat16)


def f32_int(n: int, mul: int, add: int, mod: int, shift: int, denom: float) -> mx.array:
    i = np.arange(n, dtype=np.int64)
    values = (((i * mul + add) % mod) - shift).astype(np.float32) / denom
    return mx.array(values, dtype=mx.float32)


def digest(array: mx.array) -> str:
    arr = array
    if arr.dtype == mx.bfloat16:
        raw = np.asarray(arr.astype(mx.bfloat16).view(mx.uint16)).tobytes()
    elif arr.dtype == mx.float32:
        raw = np.asarray(arr.astype(mx.float32)).tobytes()
    else:
        raw = np.asarray(arr).tobytes()
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    qkv = bf16_int(C, 13, 7, 33, 16, 128.0)
    z = bf16_int(VAL, 11, 3, 31, 15, 64.0)
    a = bf16_int(HV, 7, 1, 13, 6, 32.0)
    b = bf16_int(HV, 5, 2, 11, 5, 32.0)
    conv_state = bf16_int(3 * C, 5, 3, 17, 8, 128.0).reshape(3, C)
    conv_w = bf16_int(C * KSIZE, 3, 1, 11, 5, 32.0).reshape(C, KSIZE)
    a_log = bf16_int(HV, 5, 1, 7, 3, 4.0)
    dt_bias = bf16_int(HV, 3, 1, 9, 4, 16.0)
    delta_state = f32_int(HV * HD * HD, 17, 5, 23, 11, 256.0).reshape(HV, HD, HD)
    norm_w = bf16_int(HD, 3, 1, 5, 2, 16.0) + mx.ones((HD,), dtype=mx.bfloat16)

    y, ns, nds = gdn_step_fused.fused_gdn_step(
        qkv,
        z,
        a,
        b,
        conv_state,
        conv_w,
        a_log,
        dt_bias,
        delta_state,
        norm_w,
        num_k_heads=HK,
        output_gate_type="sigmoid",
    )
    mx.eval(y, ns, nds)
    out = {
        "python": platform.python_version(),
        "mlx": mx.__version__,
        "geometry": {"C": C, "QK": QK, "Hk": HK, "Hv": HV, "HD": HD, "K": KSIZE, "gate": "sigmoid"},
        "formulas": {
            "qkv": "(((i*13+7)%33)-16)/128 bf16",
            "z": "(((i*11+3)%31)-15)/64 bf16",
            "a": "(((i*7+1)%13)-6)/32 bf16",
            "b": "(((i*5+2)%11)-5)/32 bf16",
            "conv_state": "(((i*5+3)%17)-8)/128 bf16, shape (3,C)",
            "conv_w": "(((i*3+1)%11)-5)/32 bf16, shape (C,4)",
            "a_log": "(((i*5+1)%7)-3)/4 bf16",
            "dt_bias": "(((i*3+1)%9)-4)/16 bf16",
            "delta_state": "(((i*17+5)%23)-11)/256 f32, shape (Hv,HD,HD)",
            "norm_w": "1 + (((i*3+1)%5)-2)/16 bf16",
        },
        "digest": {
            "y": digest(y),
            "conv_state": digest(ns),
            "delta_state": digest(nds),
        },
        "first": {
            "y_head": [float(v) for v in np.asarray(y.astype(mx.float32))[:8]],
            "conv_head": [float(v) for v in np.asarray(ns.astype(mx.float32).reshape(-1))[:8]],
            "state_head": [float(v) for v in np.asarray(nds.astype(mx.float32).reshape(-1))[:8]],
        },
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdn-step-fused-ref.json")
    with open(path, "w") as handle:
        json.dump(out, handle, indent=1)
        handle.write("\n")
    print(f"wrote {path}: y={out['digest']['y'][:16]} conv={out['digest']['conv_state'][:16]} state={out['digest']['delta_state'][:16]}")


if __name__ == "__main__":
    main()
