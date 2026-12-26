"""Python's fused MoE launches (``moe_grouped_verify``) as text and as bits, for the Rust port's lane.

Writes ``moe-grouped-ref.json`` beside this script and the Metal templates under
``rust/crates/mtplx-mlx/src/kernels/moe_grouped/``. Nothing here loads a model or reads a pack. It needs the
MTPLX runtime venv's MLX, a GPU with tensor units (M5) and this checkout on ``PYTHONPATH``:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/moe_grouped_ref.py

``--check`` writes nothing and exits 1 when Python's kernels no longer match what is on disk.

**The text is Python's, not a copy of it.** ``mx.fast.metal_kernel`` is wrapped while the module's own launch
functions run, so every header, body, name, grid and threadgroup recorded here is what production compiles for
this pack: ``lut4_lm`` gate and up, ``lut4_lm`` or 8-bit affine down, 8-bit router and shared expert; and, at
one row, the MTP head's block, whose routed projections are 4-bit affine. Python generates one text per row count. Within a family those texts differ only in a few integers, so the port keeps
one template per family with ``@ROWS@``-style holes. A template is accepted only when filling it gives back
Python's bytes at **every** row count it covers; otherwise this script fails.

**The bits are the launches' outputs** on seeded inputs that the Rust test draws again: each case runs the
whole lane at the pack's real shapes and records a digest of every launch's output, so a mismatch names the
first launch that differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "moe-grouped-ref.json"
KERNELS = HERE.parents[1] / "crates/mtplx-mlx/src/kernels/moe_grouped"

HIDDEN, EXPERTS, INTER, TOP_K, STREAMS = 2048, 256, 512, 8, 4
MAX_ROWS = 10
BF16 = mx.bfloat16

#: The holes a template may have, by row count. Order matters: the first name whose value fits is used.
HOLES = {
    "ROWS": lambda m: m,
    "PAIRS": lambda m: m * TOP_K,
    "SPLITS": lambda m: m * 2,
    "CHUNK": lambda m: min(m, 8),
    "VECS": lambda m: -(-m // min(m, 4)),
    "LANES": lambda m: 8 * min(m, 4) if m != 3 else 32,
    "PER_SG": lambda m: 32 // (8 * min(m, 4) if m != 3 else 32),
}

calls: list[tuple[dict, dict]] = []
_metal_kernel = mx.fast.metal_kernel


def recording_kernel(**spec):
    kernel = _metal_kernel(**spec)

    def launch(**call):
        calls.append((spec, call))
        return kernel(**call)

    return launch


mx.fast.metal_kernel = recording_kernel

from mtplx.kernels import moe_grouped_verify as mgv  # noqa: E402  (after the wrap, so its builders see it)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def digest(x: mx.array) -> str:
    """The array's own bytes, row-major: 16-bit patterns for bf16, integers at their width."""

    raw = mx.view(x, mx.uint16) if x.dtype == BF16 else x
    mx.eval(raw)
    return hashlib.sha256(np.ascontiguousarray(np.array(raw)).tobytes()).hexdigest()


def key(seed: int) -> mx.array:
    return mx.random.key(seed)


def normal(shape: tuple[int, ...], seed: int) -> mx.array:
    return mx.random.normal(shape, dtype=mx.float32, key=key(seed)).astype(BF16)


def words(shape: tuple[int, ...], seed: int) -> mx.array:
    """Packed codes as two 16-bit draws (`lut4_kernel_ref.py`'s ``halves``)."""

    low = mx.random.randint(0, 1 << 16, shape, dtype=mx.uint32, key=key(seed))
    high = mx.random.randint(0, 1 << 16, shape, dtype=mx.uint32, key=key(seed + 1))
    return low | (high << 16)


def scale(shape: tuple[int, ...], seed: int, dtype, top: float) -> mx.array:
    return mx.random.uniform(top / 4, top, shape, dtype=mx.float32, key=key(seed)).astype(dtype)


def signs(n: int, seed: int) -> mx.array:
    return (mx.random.randint(0, 2, (n,), dtype=mx.int32, key=key(seed)) * 2 - 1).astype(mx.int8)


def affine(out: int, inputs: int, seed: int, lead: tuple[int, ...] = (), top: float = 0.0005, bits: int = 8):
    """An affine pack centred on zero, 8-bit in groups of 64 or 4-bit in groups of 32."""

    s = scale((*lead, out, inputs // (8 * bits)), seed + 2, BF16, top)
    b = (s.astype(mx.float32) * -float(1 << (bits - 1))).astype(BF16)
    return words((*lead, out, inputs * bits // 32), seed), s, b


class Weights:
    """One expert block at the Speed pack's shapes: a trunk layer's by its routed down projection, or the MTP
    head's (``affine4``)."""

    def __init__(self, down: str, seed: int):
        self.down = down
        self.router = affine(EXPERTS, HIDDEN, seed)
        self.gate = affine(1, HIDDEN, seed + 10)
        if down == "affine4":
            self.gate_up = affine(2 * INTER, HIDDEN, seed + 20, (EXPERTS,), 0.004, bits=4)
            self.gate_up_signs = None
        else:
            self.gate_up = (
                words((EXPERTS, 2 * INTER, HIDDEN // 8), seed + 20),
                scale((EXPERTS, 2 * INTER, HIDDEN // 32), seed + 22, mx.float16, 0.04),
                None,
            )
            self.gate_up_signs = signs(HIDDEN, seed + 23)
        if down == "lut4":
            self.down_proj = (
                words((EXPERTS, HIDDEN, INTER // 8), seed + 30),
                scale((EXPERTS, HIDDEN, INTER // 32), seed + 32, mx.float16, 0.04),
                None,
            )
            self.down_signs = signs(INTER, seed + 33)
        else:
            bits, top = (4, 0.004) if down == "affine4" else (8, 0.0005)
            self.down_proj = affine(HIDDEN, INTER, seed + 30, (EXPERTS,), top, bits=bits)
            self.down_signs = None
        self.shared_gate_up = affine(2 * INTER, HIDDEN, seed + 40)
        self.shared_down = affine(HIDDEN, INTER, seed + 50)


def lane(w: Weights, rows: int, seed: int) -> dict[str, mx.array]:
    """`moe_grouped_verify.forward`'s launches for this packing, by the module's own functions."""

    lut4_down, affine4 = w.down == "lut4", w.down == "affine4"
    mode, rotated = ("affine", False) if affine4 else ("lut4_lm", True)
    packing = mgv.GroupedMoePacking(
        routed_bits=4, routed_group=32, routed_mode=mode, routed_h32=rotated,
        shared_bits=8, shared_group=64, router_bits=8, router_group=64,
        shared_gate_bits=8, shared_gate_group=64, has_shared=True,
        routed_down_bits=4 if lut4_down or affine4 else 8,
        routed_down_group=32 if lut4_down or affine4 else 64,
        routed_down_mode="lut4_lm" if lut4_down else "affine",
        routed_down_h32=lut4_down,
    )
    geometry = mgv.GroupedMoeGeometry()
    assert (geometry.hidden, geometry.num_experts, geometry.inter, geometry.top_k, geometry.hc_count) == (
        HIDDEN, EXPERTS, INTER, TOP_K, STREAMS,
    )
    x = normal((rows, HIDDEN), seed)
    hyper = normal((1, rows, STREAMS * HIDDEN), seed + 1)
    inject = mx.random.uniform(0.0, 2.0, (1, rows, STREAMS), dtype=mx.float32, key=key(seed + 2)).astype(BF16)
    silu, gate = mgv.silu_table(BF16), mgv.gate_table(BF16)
    assert mgv._resolve_down_mode("auto", rows, packing, geometry, BF16, True) == "fused"
    logits, shared_logits = mgv.route_logits(x, w.router, w.gate, packing=packing, geom=geometry)
    routed = dict(
        routed_bits=4, routed_group=32, routed_mode=mode, routed_h32=rotated,
        routed_signs=w.gate_up_signs, shared_bits=8, shared_group=64, use_one_expert_view=True,
    )
    named = dict(logits=logits, shared_logits=shared_logits)
    if mgv.can_fold_route(rows, EXPERTS):
        h, ids, scores, shared_h, factor = mgv.folded_route_glu_shared(
            x, logits, w.gate_up, shared_logits, w.shared_gate_up, silu, gate,
            top_k=TOP_K, norm_topk_prob=True, **routed,
        )
    else:
        ids, scores, factor, groups = mgv.route_tail_grouped(
            logits, shared_logits, gate, top_k=TOP_K, norm_topk_prob=True,
        )
        h, shared_h = mgv.grouped_routed_glu_shared(
            x, w.gate_up, groups, w.shared_gate_up, top_k=TOP_K, silu_tbl=silu, **routed,
        )
    out = mgv.fused_routed_down_shared(
        h, w.down_proj, ids, scores, shared_h, w.shared_down, factor, hyper, inject,
        routed_bits=packing.eff_routed_down_bits, routed_group=packing.eff_routed_down_group,
        routed_mode=packing.eff_routed_down_mode, routed_h32=packing.routed_down_h32,
        routed_signs=w.down_signs, shared_bits=8, shared_group=64, use_one_expert_view=True,
    )
    named.update(expert_ids=ids, route_scores=scores, shared_factor=factor, routed_h=h, shared_h=shared_h, output=out)
    return named


def family(name: str, rows: int) -> str:
    """The port's name for the launch a Python kernel name spells."""

    width = "one" if rows == 1 else "rows"
    if "_rlog_" in name:
        return f"route_logits_{width}"
    if "_folded_rglu_" in name:
        return f"folded_{width}" if "_lm4_" in name else f"folded_affine4_{width}"
    if "_route_tailbm_" in name:
        return "route_tail"
    if "_route_tail1sg_" in name:
        return "route_tail_wide"
    if "_grouped_glu_" in name:
        return "grouped_glu"
    if "_fused_down_" in name:
        return f"fused_down_{'lut4' if '_lm4_' in name else 'affine8' if '_b8g64_si' in name else 'affine4'}_{width}"
    raise SystemExit(f"no family for {name}")


def fill(template: str, rows: int) -> str:
    for hole, value in HOLES.items():
        template = template.replace(f"@{hole}@", str(value(rows)))
    return template


def template_of(texts: dict[int, str], what: str) -> str:
    """The template that fills to every text, or an error naming where they differ in more than integers."""

    widths = sorted(texts)
    split = {m: re.split(r"(\d+)", texts[m]) for m in widths}
    first = split[widths[0]]
    if any(len(parts) != len(first) for parts in split.values()):
        raise SystemExit(f"{what}: the texts of rows {widths} differ in structure")
    out = []
    for index, token in enumerate(first):
        seen = [split[m][index] for m in widths]
        if all(value == token for value in seen):
            out.append(token)
            continue
        hole = next(
            (h for h, value in HOLES.items() if all(str(value(m)) == split[m][index] for m in widths)), None
        )
        if hole is None:
            raise SystemExit(f"{what}: no hole for {dict(zip(widths, seen))}")
        out.append(f"@{hole}@")
    template = "".join(out)
    for m in widths:
        if fill(template, m) != texts[m]:
            raise SystemExit(f"{what}: the template does not give back Python's text at {m} rows")
    return template


def variants(texts: dict[int, tuple[str, str]]) -> list[list[int]]:
    """Row counts grouped by the text's structure (its non-digit parts), in order."""

    shapes: dict[tuple, list[int]] = {}
    for m, pair in sorted(texts.items()):
        shapes.setdefault(tuple(tuple(re.split(r"\d+", text)) for text in pair), []).append(m)
    return list(shapes.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with what is on disk; write nothing")
    args = parser.parse_args()

    cases, launches, texts = [], {}, {}
    for down, base, widest in (("lut4", 9000, MAX_ROWS), ("affine8", 9500, MAX_ROWS), ("affine4", 9700, 1)):
        weights = Weights(down, base)
        for rows in range(1, widest + 1):
            calls.clear()
            seed = base + 100 + 10 * rows
            named = lane(weights, rows, seed)
            cases.append(
                dict(down=down, rows=rows, weights_seed=base, seed=seed,
                     digests={name: digest(value) for name, value in named.items()})
            )
            for spec, call in calls:
                assert spec["ensure_row_contiguous"] is True and "template" not in call
                kind = family(spec["name"], rows)
                texts.setdefault(kind, {})[rows] = (spec["header"], spec["source"])
                launches.setdefault(kind, {})[str(rows)] = dict(
                    name=spec["name"], header=sha(spec["header"]), source=sha(spec["source"]),
                    inputs=list(spec["input_names"]), outputs=list(spec["output_names"]),
                    grid=list(call["grid"]), threadgroup=list(call["threadgroup"]),
                    shapes=[list(s) for s in call["output_shapes"]],
                    dtypes=[str(d).rsplit(".", 1)[-1] for d in call["output_dtypes"]],
                )

    files: dict[str, str] = {}
    for kind, by_rows in sorted(texts.items()):
        groups = variants(by_rows)
        for group in groups:
            stem = kind if len(groups) == 1 else f"{kind}_{group[0]}_{group[-1]}"
            files[f"{stem}_header.metal"] = template_of({m: by_rows[m][0] for m in group}, f"{stem} header")
            files[f"{stem}.metal"] = template_of({m: by_rows[m][1] for m in group}, f"{stem} body")
            print(f"{stem}: rows {group}")

    record = json.dumps(dict(mlx=mx.__version__, launches=launches, cases=cases), indent=1, sort_keys=True) + "\n"
    if args.check:
        stale = [name for name, text in files.items() if (KERNELS / name).read_text() != text]
        if OUT.read_text() != record:
            stale.append(OUT.name)
        print("stale: " + ", ".join(stale) if stale else "Python's kernels match what is on disk")
        return 1 if stale else 0
    KERNELS.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (KERNELS / name).write_text(text)
    OUT.write_text(record)
    print(f"wrote {len(files)} templates and {len(cases)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
