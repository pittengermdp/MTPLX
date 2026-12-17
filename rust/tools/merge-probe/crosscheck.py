#!/usr/bin/env python3
"""Cross-check the Rust merge probe with MLX and NumPy on the same tensors.

Four things must agree, and each is computed here by a route that does not
share code with the Rust probe:

1. the |delta| pool — numpy reads the sidecar through ``numpy.lib.format``,
   not the probe's own zip/npy parser;
2. the dequantized base weight — ``mx.dequantize``, not the probe's unpack.
   This is checked through the BF16 half-step distribution, which moves if
   any scale, bias or code is misread;
3. the BF16 step — found by adding one to the 16-bit pattern, not by the
   probe's exponent subtraction;
4. the coupled rate — computed exactly, as ``searchsorted(pool, half_step)``,
   so no random draw is shared with the probe's.

Usage:

    python3 crosscheck.py --pack ~/.mtplx/models/<pack> \\
        --adapter <c4-sidecar.npz> --out <probe-report.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# The probe's own sampling caps, mirrored here only so the two pools are
# comparable in size; the rates are quantile-driven, not count-driven.
ROWS_PER_TARGET = 64


def bf16_bits(values: np.ndarray) -> np.ndarray:
    """The 16-bit BF16 pattern of float32 values already on the BF16 grid."""
    return (values.view(np.uint32) >> 16).astype(np.uint16)


def bf16_from_bits(bits: np.ndarray) -> np.ndarray:
    """float32 values from 16-bit BF16 patterns."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16_step_by_pattern(value: np.ndarray) -> np.ndarray:
    """The distance to the next BF16 value, found by counting the pattern.

    Deliberately not the exponent-subtraction formula the probe uses: an
    arithmetic slip in either implementation shows up as a disagreement here.
    """
    rounded = bf16_bits(np.abs(value).astype(np.float32))
    return np.abs(bf16_from_bits(rounded + 1) - bf16_from_bits(rounded))


def pooled_residuals(adapter: Path) -> np.ndarray:
    """|delta| over every trained target, through numpy's own npz reader."""
    magnitudes: list[np.ndarray] = []
    with np.load(adapter, allow_pickle=False) as pack:
        metadata = json.loads(str(pack["metadata_json"]))
        for entry in metadata["targets"]:
            name = entry["target"]
            a_key, b_key = f"{name}.lora_a", f"{name}.lora_b"
            if a_key not in pack or b_key not in pack:
                continue
            a, b = pack[a_key], pack[b_key]
            if not (np.abs(a).max(initial=0.0) > 0 and np.abs(b).max(initial=0.0) > 0):
                continue
            rows = max(1, b.shape[0] // ROWS_PER_TARGET)
            # Row-sampled product, formed as (b[::rows] @ a) to keep the
            # half-billion-element shared_head off the heap.
            partial = (b[::rows] @ a) * float(entry.get("scaling", 1.0))
            magnitudes.append(np.abs(partial).ravel())
    return np.concatenate(magnitudes)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True, help="pack directory")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="the probe's JSON report")
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--check-elements", type=int, default=2_000_000)
    args = parser.parse_args()

    import mlx.core as mx

    report = json.loads(args.out.read_text())
    tensors = [row["tensor"] for row in report["measured"]]
    print(f"probe measured {len(tensors)} tensors: {', '.join('.'.join(t.split('.')[1:3]) for t in tensors)}")

    pool = np.sort(pooled_residuals(args.adapter).astype(np.float32))
    rust_pool = report["residual_pool"]["abs_delta"]
    print(f"\n|delta| pool   python n={pool.size:,} median={np.median(pool):.6e} p90={np.quantile(pool, .9):.6e}")
    print(f"               rust   n={rust_pool['count']:,} median={rust_pool['median']:.6e} p90={rust_pool['p90']:.6e}")

    elements = 0
    below_exact = 0.0
    unchanged_mlx = 0
    criterion_disagree = 0
    step_formula_gap = 0.0
    budget = max(1, args.check_elements // len(report["measured"]))

    store = mx.load(args.pack / "mtp.safetensors")
    for row in report["measured"]:
        tensor = row["tensor"]
        label = tensor.split(".")[-2]
        base = tensor.removesuffix(".weight")
        widened = np.asarray(
            mx.dequantize(
                store[tensor], store[f"{base}.scales"], store[f"{base}.biases"],
                group_size=args.group, bits=args.bits, mode="affine",
            ).astype(mx.float32),
            dtype=np.float32,
        ).ravel()
        # Bit-exact check on the unpack. IEEE-754 patterns, not decimal text: a
        # printed float can be rounded by any consumer, a u32 cannot.
        bits = row.get("head_bits")
        if bits:
            theirs = np.asarray(bits, dtype=np.uint32)
            ours = widened[: theirs.size].view(np.uint32)
            differ = int((ours != theirs).sum())
            gap = float(np.max(np.abs(ours.view(np.float32) - theirs.view(np.float32)))) if differ else 0.0
            print(f"   {label:9s} dequant head: {theirs.size:,} elements, {differ} differing bitwise, max gap {gap:.3e}")

        # Same integer index rule the probe uses, so a lumpy step distribution
        # cannot masquerade as a disagreement.
        all_half = bf16_step_by_pattern(widened) * np.float32(0.5)
        order = np.sort(all_half)
        last = order.size - 1
        probe = row["bf16_half_step"]
        for qname, numer, denom in (
            ("min", 0, 1),
            ("p10", 1, 10),
            ("median", 1, 2),
            ("p90", 9, 10),
            ("max", 1, 1),
        ):
            got = float(order[min(last, (last * numer + denom // 2) // denom)])
            want = probe[qname]
            flag = "ok" if got == want else "MISMATCH"
            print(f"   {label:9s} half-step {qname:7s} mlx={got:.6e} probe={want:.6e} {flag}")

        taken = widened[:budget]
        steps = bf16_step_by_pattern(taken)
        half = steps * np.float32(0.5)
        # The probe's own formula, for comparison against the pattern walk.
        binade = (taken.view(np.uint32) & np.uint32(0x7F80_0000)).view(np.float32)
        formula_half = (binade / np.float32(128.0)) * np.float32(0.5)
        step_formula_gap = max(step_formula_gap, float(np.max(np.abs(formula_half - half))))
        # Exact coupled rate: the share of the pool under each element's
        # threshold, with no random draw involved.
        below_exact += float((np.searchsorted(pool, half, side="left") / pool.size).sum())
        elements += int(half.size)

        # MLX's own rounding decides `unchanged_on_cast`, and its agreement with
        # the magnitude test is the criterion-equivalence check.
        draw = pool[np.linspace(0, pool.size - 1, taken.size, dtype=np.int64)]
        merged = mx.array(taken + draw).astype(mx.bfloat16).astype(mx.float32)
        original = mx.array(taken).astype(mx.bfloat16).astype(mx.float32)
        cast_unchanged = np.asarray(merged) == np.asarray(original)
        unchanged_mlx += int(cast_unchanged.sum())
        criterion_disagree += int((cast_unchanged != (np.abs(draw) < half)).sum())

    print(f"\nexact coupled below_half_step   {100.0 * below_exact / elements:.2f}%  over {elements:,} elements")
    rust = next(row for row in report["pooled_over_measured_tensors"] if row["delta_scale"] == 1.0)["tally"]
    print(f"probe coupled below_half_step   {rust['below_half_step_pct']:.2f}%")
    print(f"MLX-cast unchanged_on_cast      {100.0 * unchanged_mlx / elements:.2f}%")
    print(f"probe unchanged_on_cast         {rust['unchanged_on_cast_pct']:.2f}%")
    print(f"cast vs magnitude-test disagree {100.0 * criterion_disagree / elements:.4f}% of elements")
    print(f"\nlargest disagreement between the two step rules: {step_formula_gap:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
