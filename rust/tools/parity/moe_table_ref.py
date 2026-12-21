"""G1: the activation lookup tables as Python computes them, for the Rust port to match byte for byte.

Writes ``moe-table-ref.json`` beside this script. Nothing here loads a model or reads a pack; it needs the
MTPLX runtime venv's MLX and this checkout on ``PYTHONPATH``:

    PYTHONPATH=<checkout> "<runtime-venv>/bin/python" rust/tools/parity/moe_table_ref.py

**Why a dump at all.** ``moe_grouped_verify`` replaces ``silu`` and the shared-expert sigmoid with a lookup
indexed by the raw 16-bit input pattern, so the fused MoE kernels never evaluate a transcendental. That makes
the two tables a *byte contract*, not an approximation: 65,536 entries each, one per bit pattern, including the
patterns MLX rounds to signed zero, and the NaN/Inf patterns ``_all_16bit`` sweeps past the finite ones. A port
that computes ``x * sigmoid(x)`` in float32 and narrows will agree on most entries and disagree on a few
hundred, and those few are what a token-parity gate reads as a routing flip. So G1 compares all 65,536 and
names the mismatches.

**This calls the module, it does not reimplement it.** The values come from ``mgv.silu_table`` and
``mgv.gate_table`` themselves. If the port ever matches a local reimplementation instead, the gate would pass
while production drifted.

**Which variant the engine actually uses** is recorded, because the two tables are lru_cached by flag and
``_tables_for_context`` does not always pick the obvious one:

- ``silu``: ``compiled=True`` unless compiled and eager disagree, in which case it follows the call context
  (``mgv:340-344``, ``_tables_for_context``). Both are dumped and ``silu_variants_agree`` says which branch
  the engine takes.
- ``gate``: ``fused=True`` for every context except ``EAGER_PLAIN``.

**Negative controls live in the Rust test, not here**, because the gate has to fail on this machine's build,
not on whoever last ran the dump. The JSON records each table's full SHA-256 plus 256 bucket digests, so the
comparison is byte-exact over all 65,536 entries while a mismatch still names the region it came from. The
signed-zero pair is sampled explicitly: entries ``0x0000`` and ``0x8000`` are ``+0.0`` and ``-0.0``, and losing
the sign there is the classic failure of a table rebuilt from float arithmetic.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mtplx.kernels import moe_grouped_verify as mgv

HERE = Path(__file__).resolve().parent
OUT = HERE / "moe-table-ref.json"


def bits(table: mx.array) -> list[int]:
    """The table's raw 16-bit patterns, index-aligned with the input pattern."""

    raw = mx.view(table, mx.uint16).reshape([-1])
    mx.eval(raw)
    return [int(v) & 0xFFFF for v in raw.tolist()]


def record(name: str, table: mx.array, note: str) -> dict:
    values = bits(table)
    assert len(values) == 1 << 16, f"{name} has {len(values)} entries, not 65,536"
    # Little-endian, matching how the Rust side reads the array back (`from_le_bytes` per u16).
    payload = struct.pack(f"<{len(values)}H", *values)
    # Byte-exactness is asserted over the whole table by this digest, so no entry escapes the gate. The
    # bucket digests exist only so a failure names where to look instead of just "differ": 256 buckets of
    # 256 consecutive patterns, which is the resolution a rounding-boundary bug needs.
    #
    # The full table is deliberately not inlined. The established convention in this directory
    # (`lut4-kernel-ref.json`) is digest plus sampled entries, and all four tables as hex would add ~1 MB to
    # the checkout to say what 16 KB already says exactly.
    buckets = [
        hashlib.sha256(payload[i * 512:(i + 1) * 512]).hexdigest()[:16] for i in range(256)
    ]
    return {
        "entries": len(values),
        "note": note,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "buckets": buckets,
        # Sampled entries: the values a port is most likely to get wrong, so a reader can tell a real
        # mismatch from a bad byte order without rebuilding the table by hand.
        "samples": {
            "plus_zero": values[0x0000],
            "minus_zero": values[0x8000],
            "one": values[0x3F80],
            "neg_one": values[0xBF80],
            "smallest_normal": values[0x0080],
            "largest_finite": values[0x7F7F],
            "pos_inf": values[0x7F80],
            "neg_inf": values[0xFF80],
            "nan": values[0x7FC0],
        },
    }


def main() -> int:
    dtype = mx.bfloat16
    compiled = mgv.silu_table(dtype, compiled=True)
    eager = mgv.silu_table(dtype, compiled=False)
    agree = mgv._silu_tables_agree(dtype)
    gate_f = mgv.gate_table(dtype, fused=True)
    gate_p = mgv.gate_table(dtype, fused=False)

    # The table is a per-backend contract, measured 2026-12-20: the same expression evaluated on CPU rather than
    # Metal differs on 1,215 of the 65,536 patterns (~1.9%), starting at pattern 0x0002. The grouped lane is
    # only ever run on Metal, so the Metal table is the contract — but a dump taken on the wrong device would
    # otherwise look perfectly valid and the Rust gate would then fail for a reason that has nothing to do with
    # the port. Recording the CPU digest makes that mistake self-announcing: if a future `silu.sha256` equals
    # `cpu_silu_sha256`, the dump was taken off the backend it describes.
    #
    # Computed from the expression rather than `mgv.silu_table`, which is `lru_cache`d on (dtype, compiled) and
    # would hand back the cached Metal table after the device switch, making the comparison vacuous.
    mx.set_default_device(mx.cpu)
    cpu_vals = mgv._all_16bit(dtype)
    cpu_silu = bits(mx.compile(lambda g, u: nn.silu(g) * u)(cpu_vals, mx.ones((1 << 16), dtype=dtype)))
    mx.set_default_device(mx.gpu)
    cpu_digest = hashlib.sha256(struct.pack(f"<{len(cpu_silu)}H", *cpu_silu)).hexdigest()
    cpu_differs = sum(1 for a, b in zip(cpu_silu, bits(compiled), strict=True) if a != b)

    doc = {
        "dtype": "bfloat16",
        "device": str(mx.default_device()),
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "cpu_silu_sha256": cpu_digest,
        "cpu_pattern_differs": cpu_differs,
        "silu_variants_agree": bool(agree),
        "silu": record(
            "silu",
            compiled,
            "mgv.silu_table(bfloat16, compiled=True): nn.silu(gate) * 1 over all 65,536 patterns",
        ),
        "silu_eager": record(
            "silu_eager",
            eager,
            "mgv.silu_table(bfloat16, compiled=False), dumped so the port can tell whether the "
            "compiled/eager branch of _tables_for_context is even reachable",
        ),
        "gate_fused": record(
            "gate_fused",
            gate_f,
            "mgv.gate_table(bfloat16, fused=True): mx.sigmoid(x) * 1, the COMPILED/EAGER_LUT4 arm",
        ),
        "gate_plain": record(
            "gate_plain",
            gate_p,
            "mgv.gate_table(bfloat16, fused=False): mx.sigmoid(x), the EAGER_PLAIN arm",
        ),
    }

    # The two gate spellings are *not* the same table, measured 2026-12-20 on MP-M5: they differ on exactly one
    # of the 65,536 patterns, input 0xc0db (-6.84375), where fused says 0x3a8c and plain says 0x3a8b. It is not
    # an exact tie: the true sigmoid is 0.00106496267, the midpoint of the two bf16 neighbours is
    # 0.00106430054, so round-to-nearest gives 0x3a8c, which is what the fused spelling produced; the plain one
    # is a ulp low. So `mx.sigmoid(x)` and `mx.sigmoid(x) * 1.0` disagree on one input despite the multiply
    # being by exactly 1.0, and a port that builds one table and uses it for both arms would be wrong for one
    # of them at this pattern. That is the entire reason the dump keeps the two variants apart instead of
    # recording "gate table" once, so it is written into the file rather than only into this comment.
    fused_bits, plain_bits = bits(gate_f), bits(gate_p)
    doc["gate_variant_differs"] = [
        {"pattern": i, "fused": fused_bits[i], "plain": plain_bits[i]}
        for i in range(len(fused_bits))
        if fused_bits[i] != plain_bits[i]
    ]
    doc["silu_eager_differs"] = [
        {"pattern": i, "compiled": a, "eager": b}
        for i, (a, b) in enumerate(zip(bits(compiled), bits(eager), strict=True))
        if a != b
    ]
    print(f"gate fused vs plain: {len(doc['gate_variant_differs'])} differing pattern(s), "
          f"silu compiled vs eager: {len(doc['silu_eager_differs'])}")
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {OUT.name}: {OUT.stat().st_size} bytes")
    print(f"silu compiled==eager: {agree}")
    for key in ("silu", "silu_eager", "gate_fused", "gate_plain"):
        r = doc[key]
        s = r["samples"]
        diff = "same table" if r["sha256"] == doc["silu"]["sha256"] else "different table"
        print(f"{key:11s} sha={r['sha256'][:16]} vs silu: {diff:14s} "
              f"+0={s['plus_zero']:#06x} -0={s['minus_zero']:#06x} 1.0={s['one']:#06x} "
              f"nan={s['nan']:#06x} +inf={s['pos_inf']:#06x} -inf={s['neg_inf']:#06x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
