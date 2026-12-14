"""Python's S-Mode 8-bit hyper-connection verify read on seeded inputs, for the Rust port's tests.

Writes ``hc-verify-q8-ref.json`` beside this script; ``cargo test -p mtplx-qwen4
hc_q8`` reads it. Nothing here loads a model. It needs the MTPLX runtime venv's
MLX 0.32.2 and this checkout on ``PYTHONPATH``, on a GPU with tensor units (rows
7 to 16 take the NAX kernels there):

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/hc_verify_q8_ref.py

The lane is ``mtplx/kernels/hc_verify_read_q8.py``: ``prepare_q8_verify_pack``
(``[down; inject]`` and ``up`` through ``mx.quantize``, 8 bits in groups of 64),
``hc_verify_read_q8`` (a layer's read) and ``hc_final_mix_q8`` (the final
mixer's), each with and without the pending write ``(block_out, inject)`` folded
in. The weights are Qwen4-35B-A3B's shapes (4 streams of 2048, a 256-wide down
projection), drawn the way the Rust tests draw them (``glue::tests::norm`` and
``scaled``). For each kernel built the file holds its name, input and output
names, row-contiguity flag and the SHA-256 of its header and source; for each
case (rows, pending, read or mix, and whether the NAX kernels were on) the
route, every launch (kernel, grid, threadgroup, template, output shapes and
dtypes) and the SHA-256 of every input and output. Rows 2 to 16 are recorded
with the default routing, and rows 7 to 16 again with ``MTPLX_HC_Q8_NAX=0``:
the portable kernels a GPU without tensor units takes there. Each array is
hashed as its little-endian bytes in row-major order, floating types widened
to float32 (exact for bfloat16), uint32 as is.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from mtplx.kernels import hc_verify_read_q8 as q8

HC = 4
HIDDEN = 2048
LOWRANK = 256
EPS = 1e-6

# Every width a verify forward takes, which is every route on a GPU with tensor
# units: 2 rows (two launches), 3 to 6 (the portable three), 7 and 8 (the NAX
# up), 9 to 16 (the NAX four); 4 is an MTP3 verify, 16 the widest.
ROWS = list(range(2, 17))

# The route overrides; the reference is the default routing, so none may be set.
ROUTE_SWITCHES = (
    q8.ENV_2LAUNCH,
    q8.ENV_NAX,
    q8.ENV_NAX_MIN_ROWS,
    q8.ENV_NR2_MAX_ROWS,
    "MTPLX_QWEN4_HC_VERIFY_Q8_NR",
    "MTPLX_FORCE_GPU_FAMILY_FALLBACK",
)


def digest(x: mx.array) -> str:
    if x.dtype in (mx.bfloat16, mx.float16, mx.float32):
        x = x.astype(mx.float32)
    mx.eval(x)
    return hashlib.sha256(np.ascontiguousarray(np.array(x)).tobytes()).hexdigest()


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def bf16_normal(shape, seed: int) -> mx.array:
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


def scaled(shape, seed: int, scale: float) -> mx.array:
    """``glue::tests::scaled``: ``scale * normal`` through float32, bfloat16."""
    return (bf16_normal(shape, seed) * mx.array(scale, dtype=mx.float32)).astype(mx.bfloat16)


def norm(width: int, seed: int) -> mx.array:
    """``glue::tests::norm``: ``1 + 0.25 * normal`` through float32, bfloat16."""
    return (
        bf16_normal((width,), seed) * mx.array(0.25, dtype=mx.float32)
        + mx.array(1.0, dtype=mx.float32)
    ).astype(mx.bfloat16)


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
                "template": [[k, str(v)] for k, v in call.get("template", [])],
                "output_shapes": [list(s) for s in call["output_shapes"]],
                "output_dtypes": [str(d) for d in call["output_dtypes"]],
                "init_value": call.get("init_value"),
            }
        )
        return kernel(**call)

    return launch


def weights() -> dict[str, mx.array]:
    hcd = HC * HIDDEN
    return {
        "gamma": norm(hcd, 1),
        "down": scaled((LOWRANK, hcd), 2, 0.02),
        "inject": scaled((HC, hcd), 3, 0.02),
        "up": scaled((hcd, LOWRANK), 4, 0.05),
    }


def module(w: dict[str, mx.array], with_inject: bool) -> SimpleNamespace:
    mod = SimpleNamespace(
        hc_count=HC,
        hidden_size=HIDDEN,
        input_mix_weight_down=SimpleNamespace(weight=w["down"]),
        input_mix_weight_up=SimpleNamespace(weight=w["up"]),
    )
    if with_inject:
        mod.block_inject_weight = SimpleNamespace(weight=w["inject"])
    return mod


PACK_NAMES = ("w1_q", "w1_s", "w1_b", "w2_q", "w2_s", "w2_b")


def route_name(rows: int) -> str:
    fused, nax, nax_up = q8._resolve_q8_route(rows)
    if fused:
        return "fused"
    if nax:
        return "nax"
    return "nax_up" if nax_up else "portable"


def case(rows: int, pending: bool, kind: str, w, packs, nax: bool) -> dict:
    hcd = HC * HIDDEN
    hyper = bf16_normal((rows, hcd), 100 + rows)
    block = bf16_normal((rows, HIDDEN), 200 + rows)
    inject_in = norm(rows * HC, 300 + rows).reshape(rows, HC)
    kwargs = {"hc": HC, "hidden": HIDDEN, "lowrank": LOWRANK, "eps": EPS}
    pending_kwargs = (
        {"pending_block_out": block, "pending_inject": inject_in} if pending else {}
    )
    LAUNCHES.clear()
    outputs: dict[str, str] = {}
    if kind == "read":
        mixed, stream, inject = q8.hc_verify_read_q8(
            hyper, w["gamma"], packs["read"], **kwargs, **pending_kwargs
        )
        mx.eval(mixed, stream, inject)
        outputs["mixed"] = digest(mixed)
        outputs["inject"] = digest(inject)
        if pending:
            outputs["written"] = digest(stream)
        else:
            assert stream is hyper
    else:
        # The final mixer's read through its own pack (down only), through
        # _run_verify_q8 for the written stream hc_final_mix_q8 discards.
        mixed, stream, inject = q8._run_verify_q8(
            hyper,
            w["gamma"],
            packs["mix"],
            pending_block_out=pending_kwargs.get("pending_block_out"),
            pending_inject=pending_kwargs.get("pending_inject"),
            has_inject=False,
            **kwargs,
        )
        assert inject is None
        mx.eval(mixed, stream)
        outputs["mixed"] = digest(mixed)
        if pending:
            outputs["written"] = digest(stream)
    launches = list(LAUNCHES)
    if kind == "mix":
        LAUNCHES.clear()
        want = q8.hc_final_mix_q8(hyper, w["gamma"], packs["mix"], **kwargs, **pending_kwargs)
        assert digest(want) == outputs["mixed"]
    LAUNCHES.clear()
    inputs = {"hyper": digest(hyper)}
    if pending:
        inputs["block_out"] = digest(block)
        inputs["inject_in"] = digest(inject_in)
    return {
        "rows": rows,
        "pending": pending,
        "kind": kind,
        "nax": nax,
        "route": route_name(rows),
        "dispatches": q8.hc_verify_q8_dispatch_count(rows),
        "launches": launches,
        "inputs": inputs,
        "outputs": outputs,
    }


def main() -> None:
    for name in ROUTE_SWITCHES:
        os.environ.pop(name, None)
    if not q8.hc_verify_q8_nax_enabled():
        raise SystemExit("record on a GPU with tensor units (rows 7 to 16 take the NAX kernels)")
    mx.fast.metal_kernel = _recording_metal_kernel
    w = weights()
    packs = {
        "read": q8.prepare_q8_verify_pack(module(w, True)),
        "mix": q8.prepare_q8_verify_pack(module(w, False)),
    }
    cases = [
        case(rows, pending, kind, w, packs, nax=True)
        for rows in ROWS
        for kind in ("read", "mix")
        for pending in (False, True)
    ]
    # The routing of a GPU without tensor units (M1 to M4): the portable three
    # from 3 rows on. Rows 2 to 6 route as above; 7 to 16 take other kernels.
    os.environ[q8.ENV_NAX] = "0"
    try:
        cases += [
            case(rows, pending, kind, w, packs, nax=False)
            for rows in ROWS
            if rows >= q8.DEFAULT_NAX_UP_MIN_ROWS
            for kind in ("read", "mix")
            for pending in (False, True)
        ]
    finally:
        os.environ.pop(q8.ENV_NAX, None)
    out = {
        "mlx": mx.__version__,
        "nax": bool(q8.hc_verify_q8_nax_enabled()),
        "geometry": {"hc": HC, "hidden": HIDDEN, "lowrank": LOWRANK, "eps": EPS},
        "weights": {name: digest(array) for name, array in w.items()},
        "packs": {
            kind: {name: digest(array) for name, array in zip(PACK_NAMES, pack)}
            for kind, pack in packs.items()
        },
        "kernels": KERNELS,
        "cases": cases,
    }
    path = Path(__file__).with_name("hc-verify-q8-ref.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {path}: {len(KERNELS)} kernels, {len(cases)} cases, nax {out['nax']}")


if __name__ == "__main__":
    main()
