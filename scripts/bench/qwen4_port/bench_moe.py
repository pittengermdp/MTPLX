"""Sparse MoE: router spellings, the SwitchGLU sort threshold, prefill expert GEMMs.

Router (real layer-0 router weights from the pack when present):
  stock          softmax(precise) over 256, argpartition top 8, gather, renormalize
  logit_topk     argpartition on the logits, softmax over the 8 picked logits
                 (mathematically equal; reported: how often the picked set and
                 the scores differ, a numeric change)
  compiled       the stock spelling under mx.compile (checked bit for bit)

SwitchGLU sort threshold: the gather_qmm path with and without sorting rows by
expert, T = 1..2048 tokens (8 routes each); bit equality of the two outputs
and their times give the crossover per machine (stock: sort at >= 64 routes).

Prefill expert GEMMs at T = 512..4096: sorted gather_qmm (8-bit) against
gather_mm over experts dequantized to the activation dtype (numeric change).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import qwen4_synth as q  # noqa: E402


def router_stock(logits):
    gates = mx.softmax(logits, axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-c.TOP_K, axis=-1)[..., -c.TOP_K :]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    return inds, scores / scores.sum(axis=-1, keepdims=True)


def router_logit_topk(logits):
    inds = mx.argpartition(logits, kth=-c.TOP_K, axis=-1)[..., -c.TOP_K :]
    picked = mx.take_along_axis(logits, inds, axis=-1)
    return inds, mx.softmax(picked, axis=-1, precise=True)


router_compiled = mx.compile(router_stock)


def same_sets(a, b):
    sa = mx.sort(a, axis=-1)
    sb = mx.sort(b, axis=-1)
    return mx.all(sa == sb, axis=-1)


def main() -> None:
    p = c.parser(__doc__.split("\n")[0])
    p.add_argument("--sort-t", default="1,2,3,4,6,8,12,16,32,64,128,512,2048")
    p.add_argument("--prefill-t", default="512,2048,4096")
    args = p.parse_args()
    dtype = c.dtype_of(args.dtype)
    res = c.Results(f"moe-{args.dtype}", args)
    c.seed(0)
    reader = c.PackReader(args.pack)
    if reader.available():
        router = tuple(reader.get(f"layers.0.mlp.gate.{n}") for n in ("weight", "scales", "biases"))
        router = (router[0], router[1].astype(dtype), router[2].astype(dtype))
    else:
        router = c.qweight(c.EXPERTS, c.HIDDEN, dtype=dtype)
    res.meta["real_router"] = reader.available()

    # --- router agreement over many rows
    x = c.normal((8192, c.HIDDEN), dtype)
    logits = c.qmm(x, router)
    i0, s0 = router_stock(logits)
    i1, s1 = router_logit_topk(logits)
    i2, s2 = router_compiled(logits)
    mx.eval(i0, s0, i1, s1, i2, s2)
    agree = same_sets(i0, i1)
    # scores compared after aligning order
    o0 = mx.argsort(i0, axis=-1)
    o1 = mx.argsort(i1, axis=-1)
    a0 = mx.take_along_axis(s0, o0, axis=-1)
    a1 = mx.take_along_axis(s1, o1, axis=-1)
    both = agree[:, None]
    dscore = mx.where(both, mx.abs(a0.astype(mx.float32) - a1.astype(mx.float32)), 0.0)
    res.add(op="router_agreement", rows=int(x.shape[0]),
            logit_topk_same_set_pct=round(100 * float(mx.mean(agree.astype(mx.float32)).item()), 3),
            logit_topk_score_bits_equal_pct=round(
                100 * float(mx.mean(mx.all(mx.where(both, a0 == a1, True), axis=-1).astype(mx.float32)).item()), 3),
            logit_topk_max_score_diff=float(mx.max(dscore).item()),
            compiled_inds_equal=bool(mx.array_equal(i0, i2).item()),
            compiled_scores_bits_equal=c.bits_equal(s0, s2))
    # ties among bf16 gates at the top-8 boundary (why picking on gates and on logits can differ)
    gates = mx.softmax(logits, axis=-1, precise=True)
    srt = mx.sort(gates, axis=-1)
    tie = srt[:, -c.TOP_K] == srt[:, -c.TOP_K - 1]
    lsrt = mx.sort(logits, axis=-1)
    ltie = lsrt[:, -c.TOP_K] == lsrt[:, -c.TOP_K - 1]
    res.add(op="router_boundary_ties", rows=int(x.shape[0]),
            gate_tie_at_k_pct=round(100 * float(mx.mean(tie.astype(mx.float32)).item()), 3),
            logit_tie_at_k_pct=round(100 * float(mx.mean(ltie.astype(mx.float32)).item()), 3))
    for T in [1, 3, 8, 2048]:
        lg = logits[:T]
        chain = 32 if T <= 8 else 2
        builds = {
            "stock": lambda lg=lg, chain=chain: [router_stock(lg + 0 * i)[1] for i in range(chain)],
            "logit_topk": lambda lg=lg, chain=chain: [router_logit_topk(lg + 0 * i)[1] for i in range(chain)],
            "compiled": lambda lg=lg, chain=chain: [router_compiled(lg + 0 * i)[1] for i in range(chain)],
        }
        t = c.bench_interleaved(builds, iters=args.iters, warmup=args.warmup, per=chain)
        for name, tt in t.items():
            res.add(op="router_time", rows=T, variant=name, timing=tt)

    # --- SwitchGLU sort threshold
    experts = q.make_experts(dtype)
    for T in [int(t) for t in args.sort_t.split(",")]:
        xt = c.normal((1, T, c.HIDDEN), dtype)
        inds = mx.argpartition(mx.random.normal((1, T, c.EXPERTS)), kth=-c.TOP_K, axis=-1)[..., -c.TOP_K :]
        mx.eval(xt, inds)
        unsorted = q.switch_glu(experts, xt, inds, sort_min_routes=10**9)
        sorted_ = q.switch_glu(experts, xt, inds, sort_min_routes=0)
        mx.eval(unsorted, sorted_)
        d = c.diff_stats(unsorted, sorted_)
        chain = 8 if T <= 16 else 1
        builds = {
            "unsorted": lambda xt=xt, inds=inds, chain=chain: [
                q.switch_glu(experts, xt, inds, sort_min_routes=10**9) for _ in range(chain)],
            "sorted": lambda xt=xt, inds=inds, chain=chain: [
                q.switch_glu(experts, xt, inds, sort_min_routes=0) for _ in range(chain)],
        }
        t = c.bench_interleaved(builds, iters=args.iters, warmup=args.warmup, per=chain)
        for name, tt in t.items():
            res.add(op="switch_glu", tokens=T, routes=T * c.TOP_K, variant=name, timing=tt,
                    sorted_vs_unsorted_bits_equal=d["bit_identical"],
                    sorted_vs_unsorted_differing=d["elements_differing"])

    # --- prefill: sorted gather_qmm vs dequantized gather_mm
    deq = SimpleNamespace(
        gate=mx.dequantize(*experts.gate, group_size=c.GROUP, bits=c.BITS).astype(dtype),
        up=mx.dequantize(*experts.up, group_size=c.GROUP, bits=c.BITS).astype(dtype),
        down=mx.dequantize(*experts.down, group_size=c.GROUP, bits=c.BITS).astype(dtype),
    )
    mx.eval(deq.gate, deq.up, deq.down)

    def deq_now():
        # the dequantize a real prefill would pay: one layer's 256 experts, every call
        return SimpleNamespace(
            gate=mx.dequantize(*experts.gate, group_size=c.GROUP, bits=c.BITS).astype(dtype),
            up=mx.dequantize(*experts.up, group_size=c.GROUP, bits=c.BITS).astype(dtype),
            down=mx.dequantize(*experts.down, group_size=c.GROUP, bits=c.BITS).astype(dtype),
        )

    def glu_dense(xt, inds, w=None):
        w = w or deq
        x_ = mx.expand_dims(xt, (-2, -3))
        shape = inds.shape
        flat = inds.flatten()
        order = mx.argsort(flat)
        inv = mx.argsort(order)
        rows = x_.reshape(-1, 1, x_.shape[-1])
        sx = mx.take(rows, order // shape[-1], axis=0)
        sidx = mx.take(flat, order)
        up = mx.gather_mm(sx, w.up.swapaxes(-1, -2), rhs_indices=sidx, sorted_indices=True)
        gate = mx.gather_mm(sx, w.gate.swapaxes(-1, -2), rhs_indices=sidx, sorted_indices=True)
        out = mx.gather_mm(q._swiglu(gate, up), w.down.swapaxes(-1, -2), rhs_indices=sidx,
                           sorted_indices=True)
        out = mx.take(out, inv, axis=0)
        return out.reshape(*shape, *out.shape[1:]).squeeze(-2)

    for T in [int(t) for t in args.prefill_t.split(",")]:
        xt = c.normal((1, T, c.HIDDEN), dtype)
        inds = mx.argpartition(mx.random.normal((1, T, c.EXPERTS)), kth=-c.TOP_K, axis=-1)[..., -c.TOP_K :]
        mx.eval(xt, inds)
        ref = q.switch_glu(experts, xt, inds, sort_min_routes=0)
        alt = glu_dense(xt, inds)
        mx.eval(ref, alt)
        d = c.diff_stats(ref, alt)
        builds = {
            "gather_qmm_sorted": lambda xt=xt, inds=inds: [q.switch_glu(experts, xt, inds, sort_min_routes=0)],
            # experts held dequantized (a bound: 40 layers of bf16 experts are 64 GB)
            "gather_mm_dequant": lambda xt=xt, inds=inds: [glu_dense(xt, inds)],
            # dequantized inside the call, as a prefill without the 64 GB would run it
            "gather_mm_dequant_per_call": lambda xt=xt, inds=inds: [glu_dense(xt, inds, deq_now())],
        }
        t = c.bench_interleaved(builds, iters=args.iters, warmup=args.warmup)
        flops = 2 * T * c.TOP_K * 3 * c.EXPERT_WIDTH * c.HIDDEN
        for name, tt in t.items():
            res.add(op="moe_prefill_experts", tokens=T, variant=name, timing=tt,
                    tflops_p25=round(flops / (tt["p25_us"] * 1e-6) / 1e12, 2),
                    us_per_token_p25=round(tt["p25_us"] / T, 2),
                    dense_vs_q8_rms_rel=d["rms_rel"])
    res.save()


if __name__ == "__main__":
    main()
