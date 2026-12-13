"""Python's GDN recurrence lanes on seeded inputs, for the Rust port's kernel tests.

Writes ``gdn-recurrence-ref.json`` beside this script; ``cargo test -p mtplx-qwen4
recurrence`` reads it. Nothing here loads a model. It needs a tensor-unit GPU
(M5), the MTPLX runtime venv's MLX 0.32.2 and this checkout on ``PYTHONPATH``:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/gdn_recurrence_ref.py

The lanes are the two production runs on a prefill forward (phase 5 items 1 and
2): the chunked-WY recurrence on NAX (``mtplx/kernels/gdn_chunked_wy_nax.py``,
two kernels) and the 32-column ``wide`` recurrence
(``mtplx/kernels/gdn_recurrence_wide.py``). For each kernel the file holds its
name, input and output names, row-contiguity flag and the SHA-256 of its header
and source as Python builds them. For each case it holds the SHA-256 of every
input, drawn from MLX's seeded generator (the Rust test draws the same bits),
of the gates as production computes them (``sigmoid(b)``, the compiled log-space
gate WY-NAX takes and mlx-lm's compiled ``compute_g`` the other lanes take),
and of every output: WY-NAX's precompute stage and its scan, and ``wide``. Each
array is hashed as its little-endian bytes in row-major order, floating types
widened to float32 (exact for bfloat16 and float16).

The precompute kernel leaves the top-right 32x32 block of every 64x64 tile of
``m_out`` and ``t_out`` unwritten (the scan never reads it), so that block holds
whatever the buffer held before; both sides zero it before hashing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.gated_delta import compute_g

from mtplx.kernels import gdn_chunked_wy_nax as wy
from mtplx.kernels import gdn_recurrence_wide as wide

KEY_HEADS = 16
KEY_DIM = 128
VALUE_HEADS = 32
VALUE_DIM = 128

# (name, rows, state, a_log_offset, lanes). ``state`` draws a carried
# recurrent state (a later prefill chunk) instead of zeros. ``a_log_offset``
# shifts ``A_log``: at 6 the log-space gates fall far below WY-NAX's -80 reset
# floor. The rows cover both lanes' floors (128 and 256), a ragged last
# 64-row WY chunk, the port's and production's chunk widths (2,048 and 4,096)
# and the 2,047-row last chunk of the long parity cases.
CASES = [
    ("wy-canary", 128, False, 0.0, ("wy", "wide")),
    ("wy-floor", 256, True, 0.0, ("wy", "wide")),
    ("wy-ragged", 300, True, 0.0, ("wy", "wide")),
    ("wy-reset", 320, True, 6.0, ("wy",)),
    ("wy-2047", 2047, True, 0.0, ("wy",)),
    ("wy-2048", 2048, True, 0.0, ("wy",)),
    ("wy-4096", 4096, True, 0.0, ("wy",)),
    ("wide-200", 200, True, 0.0, ("wide",)),
    ("wide-255", 255, False, 0.0, ("wide",)),
]


def digest(x: mx.array) -> str:
    if x.dtype in (mx.bfloat16, mx.float16, mx.float32):
        x = x.astype(mx.float32)
    mx.eval(x)
    return hashlib.sha256(np.ascontiguousarray(np.array(x)).tobytes()).hexdigest()


def written(tile: mx.array) -> mx.array:
    """A ``[..., 64, 64]`` precompute tile with its unwritten top-right 32x32
    block zeroed."""

    rows = mx.arange(wy.CHUNK_SIZE)[:, None]
    cols = mx.arange(wy.CHUNK_SIZE)[None, :]
    unwritten = (rows < wy.CHUNK_SIZE // 2) & (cols >= wy.CHUNK_SIZE // 2)
    return mx.where(unwritten, mx.zeros((), dtype=tile.dtype), tile)


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def normal(shape, seed: int, scale: float, dtype) -> mx.array:
    return (mx.random.normal(shape, key=mx.random.key(seed)) * scale).astype(dtype)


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


def inputs(rows: int, seed: int, carried: bool, a_log_offset: float) -> dict[str, mx.array]:
    """The case's seeded inputs, in the order the Rust test draws them."""

    base = seed * 16
    out = {
        "q": normal((1, rows, KEY_HEADS, KEY_DIM), base + 1, KEY_DIM**-1.0, mx.bfloat16),
        "k": normal((1, rows, KEY_HEADS, KEY_DIM), base + 2, KEY_DIM**-0.5, mx.bfloat16),
        "v": normal((1, rows, VALUE_HEADS, VALUE_DIM), base + 3, 0.5, mx.bfloat16),
        "a": normal((1, rows, VALUE_HEADS), base + 4, 1.0, mx.bfloat16),
        "b": normal((1, rows, VALUE_HEADS), base + 5, 1.0, mx.bfloat16),
        "a_log": (
            mx.random.normal((VALUE_HEADS,), key=mx.random.key(base + 6)) * 0.5 + a_log_offset
        ).astype(mx.bfloat16),
        "dt_bias": normal((VALUE_HEADS,), base + 7, 0.5, mx.bfloat16),
    }
    shape = (1, VALUE_HEADS, VALUE_DIM, KEY_DIM)
    out["state"] = (
        normal(shape, base + 8, 0.01, mx.float32) if carried else mx.zeros(shape, dtype=mx.float32)
    )
    return out


def wy_stages(q, k, v, beta, log_g, state) -> dict[str, mx.array]:
    """``launch_chunked_wy_nax`` with ``is_log_g=True``, keeping the precompute
    stage's outputs as well."""

    rows = int(k.shape[1])
    num_chunks = (rows + wy.CHUNK_SIZE - 1) // wy.CHUNK_SIZE
    bhv = VALUE_HEADS
    t_arr = mx.array(rows, dtype=mx.int32)
    names = ["m_out", "t_out", "d_state", "d_tail", "d_chunk", "mt_scales", "kq_scales"]
    stage = wy._precompute_kernel()(
        inputs=[q, k, log_g, beta, t_arr],
        template=[
            ("InT", q.dtype),
            ("GateT", log_g.dtype),
            ("BetaT", beta.dtype),
            ("Dk", KEY_DIM),
            ("Hk", KEY_HEADS),
            ("Hv", VALUE_HEADS),
            ("IS_LOG_G", True),
        ],
        grid=(wy._THREADS, num_chunks, KEY_HEADS),
        threadgroup=(wy._THREADS, 1, 1),
        output_shapes=[
            (bhv, num_chunks, wy.CHUNK_SIZE, wy.CHUNK_SIZE),
            (bhv, num_chunks, wy.CHUNK_SIZE, wy.CHUNK_SIZE),
            (bhv, rows),
            (bhv, rows),
            (bhv, num_chunks),
            (bhv, num_chunks, 2),
            (KEY_HEADS, num_chunks, 2),
        ],
        output_dtypes=[
            mx.float16, mx.float16, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32
        ],
    )
    out = dict(zip(names, stage))
    out["m_out"] = written(out["m_out"])
    out["t_out"] = written(out["t_out"])
    y, state_out = wy.launch_chunked_wy_nax(q, k, v, beta, log_g, state, is_log_g=True)
    out["y"] = y
    out["state_out"] = state_out
    return out


def run_case(index: int, name: str, rows: int, carried: bool, a_log_offset: float, lanes) -> dict:
    x = inputs(rows, index + 1, carried, a_log_offset)
    beta = mx.sigmoid(x["b"])
    log_g = wide._compute_log_g(x["a_log"], x["a"], x["dt_bias"])
    g = compute_g(x["a_log"], x["a"], x["dt_bias"])
    record = {
        "name": name,
        "seed": index + 1,
        "rows": rows,
        "carried_state": carried,
        "a_log_offset": a_log_offset,
        "inputs": {key: digest(value) for key, value in x.items()},
        "gates": {"beta": digest(beta), "log_g": digest(log_g), "g": digest(g)},
    }
    if "wy" in lanes:
        stages = wy_stages(x["q"], x["k"], x["v"], beta, log_g, x["state"])
        record["wy"] = {key: digest(value) for key, value in stages.items()}
    if "wide" in lanes:
        y, state_out = wide._launch(x["q"], x["k"], x["v"], g, beta, x["state"])
        record["wide"] = {"y": digest(y), "state_out": digest(state_out)}
    return record


def main() -> None:
    from mtplx.nax_detect import nax_available

    if not nax_available():
        raise SystemExit("WY-NAX needs a tensor-unit GPU (M5) on macOS 26.2 or later")
    mx.fast.metal_kernel = _recording_metal_kernel
    wy._precompute_kernel.cache_clear()
    wy._scan_kernel.cache_clear()
    wide._kernel.cache_clear()
    cases = [run_case(i, *case) for i, case in enumerate(CASES)]
    mx.fast.metal_kernel = _real_metal_kernel
    out = {
        "mlx": mx.__version__,
        "geometry": {
            "key_heads": KEY_HEADS,
            "key_dim": KEY_DIM,
            "value_heads": VALUE_HEADS,
            "value_dim": VALUE_DIM,
        },
        "kernels": KERNELS,
        "cases": cases,
    }
    path = Path(__file__).with_name("gdn-recurrence-ref.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}: {len(KERNELS)} kernels, {len(cases)} cases")


if __name__ == "__main__":
    main()
