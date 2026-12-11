"""Compare per-forward layer dumps of the Python reference and the Rust port.

    python compare_dumps.py <python-dump-dir> <rust-dump-dir>

For each ``forward_NNN.safetensors`` in both directories, prints every array
the two share, in forward order, with its shape and how far apart the two are:
``exact`` when bit-identical, else the largest absolute difference, the
largest difference relative to the reference's largest magnitude, and the
share of elements that differ.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _order(key: str) -> tuple[int, str]:
    if key == "input_ids":
        return (0, key)
    if key == "layer_in_0":
        return (1, key)
    match = re.match(r"layer_(\d+)$", key)
    if match:
        return (2 + int(match.group(1)), key)
    return (10_000, key)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    import mlx.core as mx

    reference, candidate = Path(sys.argv[1]), Path(sys.argv[2])
    worst = 0
    for path in sorted(reference.glob("forward_*.safetensors")):
        other = candidate / path.name
        if not other.exists():
            print(f"{path.name}: missing on the Rust side")
            continue
        a, b = mx.load(str(path)), mx.load(str(other))
        print(f"== {path.name}")
        only = sorted(set(a) ^ set(b))
        if only:
            print(f"   only on one side: {only}")
        for key in sorted(set(a) & set(b), key=_order):
            x, y = a[key], b[key]
            if x.size != y.size:
                print(f"   {key:12} shape {tuple(x.shape)} vs {tuple(y.shape)}")
                worst = max(worst, 2)
                continue
            x = x.reshape(-1)
            y = y.reshape(-1)
            if x.dtype != y.dtype:
                note = f" (dtype {x.dtype} vs {y.dtype})"
            else:
                note = ""
            if mx.array_equal(x, y).item():
                print(f"   {key:12} {str(tuple(a[key].shape)):18} exact{note}")
                continue
            xf, yf = x.astype(mx.float32), y.astype(mx.float32)
            diff = mx.abs(xf - yf)
            scale = mx.max(mx.abs(xf)).item() or 1.0
            share = mx.mean((x != y).astype(mx.float32)).item()
            print(
                f"   {key:12} {str(tuple(a[key].shape)):18} max|d| {mx.max(diff).item():.4g}"
                f"  rel {mx.max(diff).item() / scale:.3g}  differ {share:.2%}{note}"
            )
            worst = max(worst, 1)
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
