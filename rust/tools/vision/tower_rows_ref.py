#!/usr/bin/env python3
"""Record the real pack's tower rows for images, as Python's server makes them.

For each image, what ``_vision_rows_for_image`` does for a Qwen3-VL pack:
``decode_image``, ``preprocess_images`` with the pack's
``preprocessor_config.json``, then the tower ``load_vision_tower`` loads. It
writes the float32 patches the tower read, the bf16 rows it returned and
``cases.json`` for ``tests/real_tower.rs`` in mtplx-vision, which feeds the
same patches to the Rust tower and compares the rows byte for byte.

    PYTHONPATH=$PWD python rust/tools/vision/tower_rows_ref.py \\
        --pack <pack> --out <dir> image.png photo.jpg ...

Loads the tower only (no language model). Run it under the MP-M5 lock: the
rows depend on the GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.vision import load_vision_tower
from mtplx.vision.processing import (
    decode_image,
    image_pad_token_count,
    preprocess_images,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()

    config = json.loads((args.pack / "preprocessor_config.json").read_text())
    tower = load_vision_tower(str(args.pack))
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for path in args.images:
        raw = path.read_bytes()
        pixel_values, grids = preprocess_images([decode_image(raw)], config)
        rows, _deepstack = tower(pixel_values, grids)
        mx.eval(rows)
        grid = [int(x) for x in grids[0]]
        patches = np.ascontiguousarray(np.asarray(pixel_values, dtype=np.float32))
        bits = np.array(rows.view(mx.uint16))
        name = path.stem
        (args.out / f"{name}.f32").write_bytes(patches.tobytes())
        (args.out / f"{name}.bf16").write_bytes(bits.tobytes())
        cases.append(
            {
                "name": name,
                "image": str(path),
                "grid": grid,
                "pads": int(image_pad_token_count(grids[0])),
                "patches": f"{name}.f32",
                "patches_shape": list(patches.shape),
                "patches_sha256": hashlib.sha256(patches.tobytes()).hexdigest(),
                "rows": f"{name}.bf16",
                "rows_shape": list(rows.shape),
                "rows_dtype": str(rows.dtype),
                "rows_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
            }
        )
        print(f"{name}: grid {grid}, rows {list(rows.shape)} {rows.dtype}")
    (args.out / "cases.json").write_text(
        json.dumps({"pack": str(args.pack), "cases": cases}, indent=1, sort_keys=True) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
