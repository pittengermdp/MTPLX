"""One full Qwen4-35B-A3B decode step (40 layers + head) at real shapes.

Times the stock plain-MLX spelling (the Rust port's phase 1) against the
tuned spelling of ``qwen4_synth`` (rewrites that keep every bit), part by
part, at decode width 1 and verify widths 3 and 8, after a prefilled context.
Also counts graph nodes per step and checks that the tuned logits equal the
stock logits bit for bit on the same caches.

The step's weight bytes are reported so the time can be read against the
machine's bandwidth (bench_bandwidth.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import qwen4_synth as q  # noqa: E402


def clone_caches(src: q.Caches, kind: str) -> q.Caches:
    dst = q.Caches.empty(kind)
    for i, kv in enumerate(src.kv):
        k = kv.keys[..., : kv.offset, :]
        v = kv.values[..., : kv.offset, :]
        mx.eval(k, v)
        dst.kv[i].update(k, v)
        mx.eval(dst.kv[i].keys, dst.kv[i].values)
    dst.conv = list(src.conv)
    dst.state = list(src.state)
    return dst


def step_bytes(rows: int) -> int:
    """Weight bytes one forward of ``rows`` rows reads (8-bit g64 + bf16 mixers)."""
    q8 = lambda o, i: o * i + o * (i // c.GROUP) * 4  # noqa: E731 - weight + bf16 scale/bias
    hc = 2 * c.HC_LOWRANK * c.HC_WIDTH * 2 + c.HC * c.HC_WIDTH * 2
    gdn = q8(c.GDN_CONV_DIM, c.HIDDEN) + q8(c.GDN_VALUE_WIDTH, c.HIDDEN) + 2 * q8(32, c.HIDDEN) + q8(c.HIDDEN, c.GDN_VALUE_WIDTH)
    attn = q8(2 * c.Q_HEADS * c.HEAD_DIM, c.HIDDEN) + 2 * q8(c.KV_HEADS * c.HEAD_DIM, c.HIDDEN) + q8(c.HIDDEN, c.Q_HEADS * c.HEAD_DIM)
    expert = 2 * q8(c.EXPERT_WIDTH, c.HIDDEN) + q8(c.HIDDEN, c.EXPERT_WIDTH)
    # distinct experts touched by `rows` tokens (expected, uniform routing)
    distinct = c.EXPERTS * (1 - (1 - c.TOP_K / c.EXPERTS) ** rows)
    moe = q8(c.EXPERTS, c.HIDDEN) + expert * distinct + expert + q8(1, c.HIDDEN)
    gdn_state = c.GDN_V_HEADS * c.GDN_DV * c.GDN_DK * 4 * 2  # f32 read + write
    total = c.N_GDN * (gdn + gdn_state) + c.N_ATTN * attn + c.LAYERS * (2 * hc + moe)
    total += hc // 1 + q8(c.VOCAB, c.HIDDEN)
    return int(total)


def main() -> None:
    p = c.parser(__doc__.split("\n")[0])
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--rows", default="1,3,8")
    p.add_argument("--copies", type=int, default=6)
    args = p.parse_args()
    dtype = c.dtype_of(args.dtype)
    res = c.Results(f"decode-step-{args.dtype}", args)
    res.meta["context"] = args.context
    c.seed(0)
    trunk = q.Trunk.build(dtype, args.copies)
    rope = q.RopeTable(max(65536, args.context + 4096))
    res.meta["active_gib"] = round(mx.get_active_memory() / 2**30, 2)
    base = q.Caches.empty("concat")
    base.prefill_kv(args.context, dtype)
    base.prefill_recurrent(dtype)

    variants = {
        "stock": (frozenset(), "concat"),
        "kv_step": (frozenset(), "step"),
        "hc": (frozenset({"hc"}), "concat"),
        "attn+kv_step": (frozenset({"attn"}), "step"),
        "gdn": (frozenset({"gdn"}), "concat"),
        "moe": (frozenset({"moe"}), "concat"),
        "all": (frozenset({"all"}), "step"),
        "all+qkv_cat": (frozenset({"all", "qkv_cat"}), "step"),
        "all+moe_cat": (frozenset({"all", "moe_cat"}), "step"),
        "all+": (frozenset({"all+"}), "step"),
    }
    for rows in [int(r) for r in args.rows.split(",")]:
        toks = q.tokens(1, rows)
        # bit-identity on identical caches
        ref = q.forward(trunk, toks, clone_caches(base, "concat"))
        mx.eval(ref)
        builds = {}
        per_caches = {}
        for name, (tuned, kind) in variants.items():
            cc = clone_caches(base, kind)
            out = q.forward(trunk, toks, cc, tuned=tuned, rope=rope)
            mx.eval(out)
            eq = c.bits_equal(ref, out)
            kc = q.count_kernels([q.forward(trunk, toks, clone_caches(base, kind), tuned=tuned, rope=rope)])
            res.add(op="identity", rows=rows, variant=name, logits_bits_equal=eq,
                    nodes=kc["nodes"], launch_nodes=kc["launch_nodes"], top=kc["top"][:6])
            per_caches[name] = clone_caches(base, kind)

            import time as _t
            t0 = _t.perf_counter()
            for _ in range(3):
                _g = q.forward(trunk, toks, clone_caches(base, kind), tuned=tuned, rope=rope)
            build_ms = (_t.perf_counter() - t0) / 3 * 1e3
            del _g
            res.rows[-1]["python_graph_build_ms"] = round(build_ms, 2)

            def build(name=name, tuned=tuned):
                # caches advance one step per call, as in decode
                cc = per_caches[name]
                return [q.forward(trunk, toks, cc, tuned=tuned, rope=rope)] + cc.state + cc.conv

            builds[name] = build
        timing = c.bench_interleaved(builds, iters=args.iters, warmup=args.warmup)
        nb = step_bytes(rows)
        for name, t in timing.items():
            res.add(op="decode_step", rows=rows, variant=name, timing=t,
                    tok_per_s_p25=round(rows * 1e6 / t["p25_us"], 1),
                    weight_gb=round(nb / 1e9, 3),
                    gbs_at_p25=c.fmt_gbs(nb, t["p25_us"]))
    res.save()


if __name__ == "__main__":
    main()
