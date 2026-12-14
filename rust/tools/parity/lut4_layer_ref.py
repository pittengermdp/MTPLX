"""Python's ``lut4_lm`` kernels on one layer of the Optimized-Speed pack.

The kernel gate of the plan's LUT4 step 4. Writes ``lut4-layer-ref.json`` beside
this script, or to ``--out``; ``cargo test --release -p mtplx-qwen4 --test lut4_layer
-- --ignored`` reads it. It reads the layer's nine expert tensors (453 MB for layer 1)
from the pack and copies none of them anywhere. Run it on an M5 (tensor units)
inside an MP-M5 window, under the model-load lock (the parity README says how),
with this checkout on ``PYTHONPATH``:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/lut4_layer_ref.py \\
        --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed

For each of the layer's three ``lut4_lm`` projections it builds the
``Lut4SwitchLinear`` the pack's quantization entry describes. It calls the
projection as ``SwitchGLU`` does, which on this GPU runs the stock arm's kernels
(the FWHT32 kernel, then the tile kernel of ``prefill_moe_tiles``):

- ``unsorted``: gate and up over token rows ``[T, 1, 1, 2048]`` through a row
  map; down over pair rows ``[T, 8, 1, 512]``.
- ``sorted``: the rows copied in expert order (gate and up: token ``p // 8``
  for pair ``p``; down: pair ``p``) and read without a map.

The calls have 1, 4, 8, 9, 64, 1,535, 1,536 and 2,048 tokens: 8 to 16,384
pairs, either side of 12,288, where ``plan`` widens the tiles. Each takes the
first ``T`` tokens of one seeded draw, so a pair's output is comparable across
calls:

- the token rows: ``normal`` ``[2048, 2048]`` in bf16;
- down's pair rows: ``normal`` ``[16384, 512]`` in bf16;
- the router's choice: the first 8 of an ``argsort`` of ``uniform`` noise
  ``[2048, 256]``, so a token's 8 experts are distinct, as a router's are.

It records:

- each tensor's SHA-256 over its raw little-endian bytes, and the inputs'
  (the rows' bf16 bits, the indices' uint32 bytes);
- per call: the tile plan, the output shape, the SHA-256 of the output's bf16
  bits in row-major order, and the first 64 of them;
- Python's float32 reference ``_lut4_indexed_mm_ref`` on the CPU, unsorted at 1,
  4 and 9 tokens: its bits, and Python's first-use canary measures of the
  kernel against it (cosine and relative L2 over every output).

It fails, after writing the file, when Python's own kernels miss what the Rust test
requires of the port's: a non-finite output, a pair whose output depends on the call (its
width, or sorting), or a kernel outside the canary's bf16 thresholds against the reference.
A failure there is Python's, not the port's.

This is Python's arm under ``stock.env``: ``MTPLX_FUSED_GATE_UP=0``,
``MTPLX_PREFILL_MOE_FUSED_OUT_H32=0``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx import nax_detect
from mtplx.kernels import prefill_moe_tiles
from mtplx.models.qwen4_exp import Lut4SwitchLinear, _lut4_indexed_mm_ref

TOP_K = 8
TOKENS = [1, 4, 8, 9, 64, 1535, 1536, 2048]
REFERENCE_TOKENS = [1, 4, 9]
PROJECTIONS = ["gate_proj", "up_proj", "down_proj"]
PARTS = ["lut4_weight", "scales", "hadamard_in_signs"]
SEED = 4100
# Python's first-use canary for bf16 rows (``prefill_moe_tiles._checked_lut4``).
MIN_COS = 0.9995
MAX_REL_L2 = 0.03


def raw_digest(x: mx.array) -> str:
    mx.eval(x)
    return hashlib.sha256(np.ascontiguousarray(np.array(x)).tobytes()).hexdigest()


def bits_digest(x: mx.array) -> str:
    return hashlib.sha256(bits16(x).astype("<u2").tobytes()).hexdigest()


def bits16(x: mx.array) -> np.ndarray:
    assert x.dtype == mx.bfloat16, x.dtype
    return (np.array(x.astype(mx.float32)).view(np.uint32) >> 16).astype(np.uint16).ravel()


def key(seed: int) -> mx.array:
    return mx.random.key(seed)


def draw(experts: int) -> tuple[mx.array, mx.array, mx.array]:
    tokens = max(TOKENS)
    x_tokens = mx.random.normal((tokens, 2048), key=key(SEED)).astype(mx.bfloat16)
    x_pairs = mx.random.normal((tokens * TOP_K, 512), key=key(SEED + 1)).astype(mx.bfloat16)
    noise = mx.random.uniform(0.0, 1.0, (tokens, experts), key=key(SEED + 2))
    indices = mx.argsort(noise, axis=-1)[:, :TOP_K].astype(mx.uint32)
    mx.eval(x_tokens, x_pairs, indices)
    return x_tokens, x_pairs, indices


def layer_tensors(pack: Path, layer: int) -> dict[str, mx.array]:
    index = json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp"
    names = [f"{prefix}.{p}.{part}" for p in PROJECTIONS for part in PARTS]
    shards = sorted({index[name] for name in names})
    tensors: dict[str, mx.array] = {}
    for shard in shards:
        # mx.load reads a tensor's bytes when it is evaluated: only these nine.
        loaded = mx.load(str(pack / shard))
        tensors.update({n: loaded[n] for n in names if index[n] == shard})
        del loaded
    mx.eval(list(tensors.values()))
    return tensors


def entry(config: dict, layer: int, projection: str) -> dict:
    name = f"language_model.model.layers.{layer}.mlp.switch_mlp.{projection}"
    e = config["quantization"][name]
    assert e.get("mode") == "lut4_lm", e
    assert e.get("sign_mode", "pre") == "pre" and e.get("bits", 4) == 4, e
    return e


def output_record(out: mx.array) -> dict:
    values = bits16(out)
    finite = bool(np.all((values & 0x7F80) != 0x7F80))
    return {
        "out_shape": list(out.shape),
        "out_sha256": bits_digest(out),
        "out_head": "".join(f"{v:04x}" for v in values[:64]),
        "finite": finite,
    }


def canary(got: mx.array, want: mx.array) -> dict:
    g = np.array(got.astype(mx.float32), dtype=np.float64).ravel()
    w = np.array(want.astype(mx.float32), dtype=np.float64).ravel()
    wn, gn = np.linalg.norm(w), np.linalg.norm(g)
    return {"cos": float(g @ w / (wn * gn)), "rel_l2": float(np.linalg.norm(g - w) / wn)}


def run_projection(module: Lut4SwitchLinear, projection: str, inputs: tuple) -> tuple[list, list]:
    x_tokens, x_pairs, indices = inputs
    down = projection == "down_proj"
    experts = int(module.lut4_weight.shape[0])
    width = int(x_pairs.shape[-1] if down else x_tokens.shape[-1])
    widest = max(TOKENS)
    full_rows = x_pairs[: widest * TOP_K] if down else x_tokens[:widest]
    full = bits16(module(full_rows.reshape(widest, TOP_K if down else 1, 1, width), indices[:widest]))
    cases, references = [], []
    for tokens in TOKENS:
        pairs = tokens * TOP_K
        idx = indices[:tokens]
        flat = idx.flatten()
        order = mx.argsort(flat)
        for form in ("unsorted", "sorted"):
            calls = prefill_moe_tiles.stats()["down_calls"]
            if form == "unsorted":
                rows = x_pairs[:pairs] if down else x_tokens[:tokens]
                shape = (tokens, TOP_K if down else 1, 1, width)
                out = module(rows.reshape(shape), idx)
            else:
                source = x_pairs[:pairs] if down else x_tokens[:tokens]
                picks = order if down else order // TOP_K
                rows = source.reshape(-1, 1, width)[picks]
                out = module(rows, flat[order], sorted_indices=True)
            mx.eval(out)
            assert prefill_moe_tiles.stats()["down_calls"] == calls + 1, "the kernels did not run"
            in_pair_order = bits16(out if form == "unsorted" else out[mx.argsort(order)])
            tiling = prefill_moe_tiles.plan(pairs, experts, paired=False, bits=4)
            cases.append({
                "projection": projection,
                "tokens": tokens,
                "pairs": pairs,
                "form": form,
                "plan": list(tiling[:3]) + [int(tiling.db), tiling.tx],
                **output_record(out),
                "prefix_of_widest": bool(np.array_equal(in_pair_order, full[: in_pair_order.size])),
            })
            if form == "unsorted" and tokens in REFERENCE_TOKENS:
                rows = x_pairs[:pairs] if down else x_tokens[:tokens]
                row_map = None if down else (mx.arange(pairs) // TOP_K).astype(mx.int32)
                with mx.stream(mx.cpu):
                    want = _lut4_indexed_mm_ref(
                        rows,
                        module.lut4_weight,
                        module.scales,
                        flat.astype(mx.int32),
                        group_size=module.group_size,
                        signs=module.hadamard_in_signs,
                        hadamard_block=module.hadamard_block,
                        sign_mode="pre",
                        row_map=row_map,
                    )
                    mx.eval(want)
                assert want.shape == (pairs, out.shape[-1]), want.shape
                references.append({
                    "projection": projection,
                    "tokens": tokens,
                    **output_record(want),
                    "canary": canary(out.reshape(pairs, -1), want),
                })
            del out
    return cases, references


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("lut4-layer-ref.json"))
    args = parser.parse_args()
    assert nax_detect.nax_available(), "the tile kernel recorded here needs tensor units"
    for name in (
        prefill_moe_tiles.ENV_PLAN,
        prefill_moe_tiles.ENV_PLAN_DOWN,
        prefill_moe_tiles.ENV_PLAN_GATEUP,
        prefill_moe_tiles.ENV_ONE_EXPERT_VIEW,
    ):
        assert not os.environ.get(name), f"unset {name} to record the default launch"
    pack = args.pack.expanduser()
    config = json.loads((pack / "config.json").read_text())
    tensors = layer_tensors(pack, args.layer)
    prefix = f"language_model.model.layers.{args.layer}.mlp.switch_mlp"
    experts = int(tensors[f"{prefix}.gate_proj.lut4_weight"].shape[0])
    inputs = draw(experts)
    cases, references = [], []
    for projection in PROJECTIONS:
        e = entry(config, args.layer, projection)
        weight = tensors[f"{prefix}.{projection}.lut4_weight"]
        scales = tensors[f"{prefix}.{projection}.scales"]
        signs = tensors[f"{prefix}.{projection}.hadamard_in_signs"]
        width = int(weight.shape[2]) * 8
        module = Lut4SwitchLinear(
            width,
            int(weight.shape[1]),
            experts,
            # As the port reads an entry: the group from the shapes when it is absent,
            # and a 32-wide rotation for a projection with signs.
            group_size=e.get("group_size") or width // int(scales.shape[2]),
            hadamard_block=e.get("hadamard_block", 32),
            has_signs=True,
            lut4_weight=weight,
            scales=scales,
            hadamard_in_signs=signs,
        )
        got, refs = run_projection(module, projection, inputs)
        cases += got
        references += refs
        print(f"{projection}: {len(got)} calls, {len(refs)} references")
    result = {
        "mlx": mx.__version__,
        "pack": pack.name,
        "layer": args.layer,
        "experts": experts,
        "top_k": TOP_K,
        "tokens": max(TOKENS),
        "seed": SEED,
        "inputs": {
            "x_tokens": bits_digest(inputs[0]),
            "x_pairs": bits_digest(inputs[1]),
            "indices": raw_digest(inputs[2]),
        },
        "tensors": {
            name[len(prefix) + 1 :]: {
                "dtype": str(t.dtype).removeprefix("mlx.core."),
                "shape": list(t.shape),
                "sha256": raw_digest(t),
            }
            for name, t in tensors.items()
        },
        "cases": cases,
        "references": references,
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out}: {len(cases)} calls, {len(references)} references, MLX {mx.__version__}")
    problems = [
        f"{c['projection']} {c['form']} {c['pairs']} pairs: {what}"
        for c in cases
        for what, ok in (("not finite", c["finite"]), ("depends on the call", c["prefix_of_widest"]))
        if not ok
    ]
    problems += [
        f"{r['projection']} reference at {r['tokens']} tokens: "
        f"cos {r['canary']['cos']:.6f}, rel L2 {r['canary']['rel_l2']:.5f}, finite {r['finite']}"
        for r in references
        if not (r["finite"] and r["canary"]["cos"] >= MIN_COS and r["canary"]["rel_l2"] <= MAX_REL_L2)
    ]
    assert not problems, "Python's kernels miss the gate's checks:\n" + "\n".join(problems)


if __name__ == "__main__":
    main()
