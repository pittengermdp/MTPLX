"""Write the vision tower's parity fixture for mtplx-vision's tests.

A two-block tower with two 72-wide heads, its weights drawn from MLX's random
generator with fixed keys, is saved as a pack, loaded by the Python runtime's
own loader (``Qwen3VLVisionTower.from_model_dir``) and run on a few grids. The
fixture records how the weights and inputs were drawn and the rows Python's
tower returned; the Rust test draws the same weights and inputs with the same
keys and must return the same bits. No weights are stored.

Run from the repository root with the runtime venv and this checkout on the
path:

    PYTHONPATH=$PWD "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" -B \
        rust/tools/vision/make_tower_fixture.py \
        --out rust/crates/mtplx-vision/tests/fixtures-tower
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.vision.qwen3_vl_tower import Qwen3VLVisionTower

WEIGHT_SEED = 20261214
INPUT_SEED = 20261215

VISION_CONFIG = {
    "model_type": "qwen3_5",
    "depth": 2,
    "hidden_size": 144,
    "intermediate_size": 176,
    "out_hidden_size": 64,
    "num_heads": 2,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 64,
    "deepstack_visual_indexes": [],
}

# (name, grids): one image; two images in one call; a two-frame grid; an image
# wider than the 8 x 8 position table on both sides.
CASES = [
    ("one", [[1, 6, 4]]),
    ("two", [[1, 4, 6], [1, 2, 2]]),
    ("frames", [[2, 4, 4]]),
    ("large", [[1, 20, 14]]),
]


def tensor_shapes() -> list[tuple[str, list[int]]]:
    c = VISION_CONFIG
    hidden = c["hidden_size"]
    inter = c["intermediate_size"]
    merged = hidden * c["spatial_merge_size"] ** 2
    shapes = {
        # PyTorch's layout, as the pack ships it.
        "patch_embed.proj.weight": [
            hidden,
            c["in_channels"],
            c["temporal_patch_size"],
            c["patch_size"],
            c["patch_size"],
        ],
        "patch_embed.proj.bias": [hidden],
        "pos_embed.weight": [c["num_position_embeddings"], hidden],
        "merger.norm.weight": [hidden],
        "merger.norm.bias": [hidden],
        "merger.linear_fc1.weight": [merged, merged],
        "merger.linear_fc1.bias": [merged],
        "merger.linear_fc2.weight": [c["out_hidden_size"], merged],
        "merger.linear_fc2.bias": [c["out_hidden_size"]],
    }
    for i in range(c["depth"]):
        p = f"blocks.{i}"
        shapes.update(
            {
                f"{p}.norm1.weight": [hidden],
                f"{p}.norm1.bias": [hidden],
                f"{p}.norm2.weight": [hidden],
                f"{p}.norm2.bias": [hidden],
                f"{p}.attn.qkv.weight": [3 * hidden, hidden],
                f"{p}.attn.qkv.bias": [3 * hidden],
                f"{p}.attn.proj.weight": [hidden, hidden],
                f"{p}.attn.proj.bias": [hidden],
                f"{p}.mlp.linear_fc1.weight": [inter, hidden],
                f"{p}.mlp.linear_fc1.bias": [inter],
                f"{p}.mlp.linear_fc2.weight": [hidden, inter],
                f"{p}.mlp.linear_fc2.bias": [hidden],
            }
        )
    return sorted(shapes.items())


def kind_of(name: str, shape: list[int]) -> str:
    if len(shape) == 1:
        return "norm" if name.endswith(".weight") else "bias"
    return "matrix"


def draw(index: int, shape: list[int], kind: str) -> mx.array:
    """One tensor: normal draws from key WEIGHT_SEED + index, scaled by kind,
    in bf16. The Rust test repeats these ops."""

    n = mx.random.normal(shape, key=mx.random.key(WEIGHT_SEED + index))
    if kind == "norm":
        value = n * 0.1 + 1.0
    elif kind == "bias":
        value = n * 0.02
    else:
        value = n * 0.05
    return value.astype(mx.bfloat16)


def draw_input(index: int, rows: int, width: int) -> mx.array:
    return mx.random.uniform(-1.0, 1.0, (rows, width), key=mx.random.key(INPUT_SEED + index))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out: Path = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    tensors = []
    weights = {}
    for index, (name, shape) in enumerate(tensor_shapes()):
        kind = kind_of(name, shape)
        tensors.append({"name": name, "shape": shape, "kind": kind})
        weights["vision_tower." + name] = draw(index, shape, kind)

    c = VISION_CONFIG
    width = c["in_channels"] * c["temporal_patch_size"] * c["patch_size"] ** 2
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp)
        mx.save_safetensors(str(pack / "model-vision.safetensors"), weights, {"format": "mlx"})
        (pack / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "model-vision.safetensors" for k in weights}})
        )
        (pack / "config.json").write_text(json.dumps({"vision_config": VISION_CONFIG}))
        tower = Qwen3VLVisionTower.from_model_dir(pack)
        for index, (name, grids) in enumerate(CASES):
            rows = sum(t * h * w for t, h, w in grids)
            pixel_values = draw_input(index, rows, width)
            merged, _ = tower(pixel_values, grids)
            mx.eval(merged)
            raw = np.array(merged.view(mx.uint16)).astype("<u2").tobytes()
            file = f"{name}.bf16"
            (out / file).write_bytes(raw)
            cases.append(
                {
                    "name": name,
                    "grids": grids,
                    "input_index": index,
                    "rows": rows,
                    "output": file,
                    "output_shape": list(merged.shape),
                    "output_dtype": str(merged.dtype),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )

    fixture = {
        "generator": "rust/tools/vision/make_tower_fixture.py",
        "mlx": mx.__version__,
        "weight_seed": WEIGHT_SEED,
        "input_seed": INPUT_SEED,
        "input_low": -1.0,
        "input_high": 1.0,
        "scales": {"norm": [0.1, 1.0], "bias": [0.02, 0.0], "matrix": [0.05, 0.0]},
        "vision_config": VISION_CONFIG,
        "tensors": tensors,
        "cases": cases,
    }
    with (out / "cases.json").open("w") as f:
        json.dump(fixture, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
