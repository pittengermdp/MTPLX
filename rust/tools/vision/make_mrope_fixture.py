"""Record Python's M-RoPE tables for the Rust port's parity test.

Writes `rust/crates/mtplx-qwen4/tests/fixtures-mrope/`: `cases.json` and,
per case, the float32 cos and sin tables Python builds for an image
request's rows. The request is synthetic: five text rows, one image of a
4 x 6 merged grid at (t, h, w) positions, and a text tail, with the delta
`build_mrope_positions` would give it. The rotary setup is the Qwen4 pack's
(theta 1e7, 64 rotated dimensions, `mrope_section` [11, 11, 10],
interleaved).

Cases:
- `chunk`: `_vision_chunk_cos_sin(table, delta, start, rows, ...)`, the trunk
  attention's tables, for chunks inside the table, straddling its end, and
  past it.
- `points`: `_vision_position_cos_sin(positions, ...)` inside the request's
  `vision_rope` scope, the QSA indexer's per-row tables (queries and pooled
  block starts).

Run with the runtime venv from the repository root:

    PYTHONPATH=. "$PY" -B rust/tools/vision/make_mrope_fixture.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from mtplx.attention_context import vision_rope
from mtplx.models.qwen4_exp import (
    _build_mrope_axes,
    _rope_inv_freq_and_scaling,
    _vision_chunk_cos_sin,
    _vision_position_cos_sin,
)

ROTARY_DIM = 64
THETA = 10_000_000.0
SECTION = [11, 11, 10]
TEXT_BEFORE = 5
GRID_H = 4
GRID_W = 6
TEXT_AFTER = 3


def request_table() -> tuple[list[list[int]], int]:
    """The (t, h, w) rows of the synthetic prompt and its delta."""

    rows: list[list[int]] = [[p, p, p] for p in range(TEXT_BEFORE)]
    base = TEXT_BEFORE
    for h in range(GRID_H):
        for w in range(GRID_W):
            rows.append([base, base + h, base + w])
    after = base + max(GRID_H, GRID_W)
    for i in range(TEXT_AFTER):
        rows.append([after + i] * 3)
    next_position = after + TEXT_AFTER
    return rows, next_position - len(rows)


def write_pair(out: Path, name: str, cos: mx.array, sin: mx.array) -> dict:
    mx.eval(cos, sin)
    entry = {"shape": list(cos.shape)}
    for kind, table in (("cos", cos), ("sin", sin)):
        data = np.asarray(table.astype(mx.float32)).astype("<f4").tobytes()
        (out / f"{name}.{kind}.f32").write_bytes(data)
        entry[f"{kind}_sha256"] = hashlib.sha256(data).hexdigest()
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("rust/crates/mtplx-qwen4/tests/fixtures-mrope"),
    )
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    text_args = SimpleNamespace(
        rotary_dim=ROTARY_DIM,
        rope_parameters={"rope_theta": THETA, "rope_type": "default"},
        rope_theta=THETA,
    )
    inv_freq, scaling = _rope_inv_freq_and_scaling(text_args)
    axes_list = _build_mrope_axes(SECTION, True, rotary_pairs=ROTARY_DIM // 2)
    axes = mx.array(axes_list, dtype=mx.int32)
    rows, delta = request_table()
    table = mx.array(rows, dtype=mx.int32).transpose(1, 0)
    table_len = len(rows)

    cases: list[dict] = []
    chunks = {
        "chunk-whole": (0, table_len),
        "chunk-inside": (3, 10),
        "chunk-straddle": (table_len - 4, 9),
        "chunk-past": (table_len + 5, 6),
    }
    for name, (start, count) in chunks.items():
        cos, sin = _vision_chunk_cos_sin(
            table, delta, start, count, inv_freq, axes, scaling
        )
        entry = write_pair(out, name, cos, sin)
        entry.update({"name": name, "kind": "chunk", "start": start, "rows": count})
        cases.append(entry)

    points = {
        "points-queries": list(range(table_len - 6, table_len + 4)),
        "points-blocks": [0, 4, 8, 12, 16, 20, 24, 28, 32, 36],
    }
    with vision_rope(table, delta):
        for name, positions in points.items():
            cos, sin = _vision_position_cos_sin(
                mx.array(positions, dtype=mx.int32), inv_freq, axes, scaling
            )
            entry = write_pair(out, name, cos, sin)
            entry.update({"name": name, "kind": "points", "positions": positions})
            cases.append(entry)

    manifest = {
        "rotary_dim": ROTARY_DIM,
        "rope_theta": THETA,
        "mrope_section": SECTION,
        "mrope_interleaved": True,
        "axes": axes_list,
        "table": rows,
        "delta": delta,
        "mlx": mx.__version__,
        "cases": cases,
    }
    (out / "cases.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(cases)} cases to {out} (delta {delta}, table {table_len})")


if __name__ == "__main__":
    main()
