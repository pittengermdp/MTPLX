"""Cut a pack down to its first N decoder layers, for parity runs that fit in
memory next to a production engine.

The slice keeps the embedding, the final hyper-connection mixer, the LM head
and layers ``0..N-1`` in one new shard, and links every other file of the pack
(the n-gram table, the tokenizer, the vision and MTP shards) back to the
original. ``config.json`` gets ``num_hidden_layers = N`` and the first N
``layer_types``. A 4-layer slice of Qwen4-35B-A3B holds every layer kind
(GDN, the PLE layer, full attention) in a 4.8 GB shard.

    python slice_pack.py --pack <pack> --layers 4 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LAYER = re.compile(r"^language_model\.model\.layers\.(\d+)\.")
SHARD = "model-00001-of-00001.safetensors"


def _keep(key: str, layers: int) -> bool:
    if not key.startswith("language_model."):
        return False
    match = LAYER.match(key)
    return match is None or int(match.group(1)) < layers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--layers", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import mlx.core as mx

    pack: Path = args.pack.resolve()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((pack / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]

    kept = sorted(key for key in weight_map if _keep(key, args.layers))
    shards = sorted({weight_map[key] for key in kept})
    arrays: dict[str, mx.array] = {}
    for shard in shards:
        loaded = mx.load(str(pack / shard))
        arrays.update({key: loaded[key] for key in kept if weight_map[key] == shard})
    mx.save_safetensors(str(out / SHARD), arrays, metadata={"format": "mlx"})
    print(f"wrote {len(arrays)} tensors from {shards}", file=sys.stderr)

    new_map = {key: SHARD for key in kept}
    new_map.update({key: shard for key, shard in weight_map.items() if not key.startswith("language_model.")})
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": index.get("metadata", {}), "weight_map": new_map}, indent=1)
    )

    config = json.loads((pack / "config.json").read_text())
    text = config["text_config"]
    text["num_hidden_layers"] = args.layers
    text["layer_types"] = text["layer_types"][: args.layers]
    (out / "config.json").write_text(json.dumps(config, indent=2))

    for entry in pack.iterdir():
        if entry.name in {"config.json", "model.safetensors.index.json"}:
            continue
        if re.match(r"model-\d+-of-\d+\.safetensors$", entry.name) or entry.name.startswith("."):
            continue
        link = out / entry.name
        if not link.exists():
            link.symlink_to(entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
