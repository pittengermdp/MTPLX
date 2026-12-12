"""Full-attention layer pieces: SDPA by context, KV cache growth, RoPE tables.

* sdpa_decode: mx.fast.scaled_dot_product_attention for 1, 3 and 8 query rows
  (16 query heads, 2 KV heads, head 256) against contexts of 1K to 64K keys.
* kv_update: the per-step cost of the phase-1 cache (concatenate the whole
  cache every forward) against mlx-lm's step cache (256-row growth,
  slice_update), as one decode token sees it, by context.
* sdpa_prefill: a prefill chunk of T rows with its causal mask against an
  existing context, fused SDPA versus the same math unfused (to show whether
  head_dim 256 takes a fused kernel on this MLX build).
* rope: cos/sin built per call (stock) against a cached table, and bit
  equality of the two.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import qwen4_synth as q  # noqa: E402

SCALE = c.HEAD_DIM**-0.5


def unfused(qh, keys, values, mask):
    # GQA by repeating KV heads, scores in f32
    rep = c.Q_HEADS // c.KV_HEADS
    k = mx.repeat(keys, rep, axis=1)
    v = mx.repeat(values, rep, axis=1)
    s = (qh * SCALE) @ k.swapaxes(-1, -2)
    if mask is not None:
        s = mx.where(mask, s, mx.array(-float("inf"), dtype=s.dtype))
    p = mx.softmax(s.astype(mx.float32), axis=-1).astype(qh.dtype)
    return p @ v


def main() -> None:
    p = c.parser(__doc__.split("\n")[0])
    p.add_argument("--contexts", default="1024,2048,4096,8192,16384,32768,65536")
    p.add_argument("--prefill-t", default="512,2048,4096")
    args = p.parse_args()
    dtype = c.dtype_of(args.dtype)
    res = c.Results(f"attn-kv-{args.dtype}", args)
    c.seed(0)
    contexts = [int(x) for x in args.contexts.split(",")]
    # --- SDPA at decode/verify widths
    for ctx in contexts:
        keys = c.normal((1, c.KV_HEADS, ctx, c.HEAD_DIM), dtype)
        values = c.normal((1, c.KV_HEADS, ctx, c.HEAD_DIM), dtype)
        mx.eval(keys, values)
        builds = {}
        for rows in [1, 3, 8]:
            qh = c.normal((1, c.Q_HEADS, rows, c.HEAD_DIM), dtype)
            mask = None
            if rows > 1:
                qpos = mx.arange(ctx - rows, ctx)[:, None]
                tpos = mx.arange(0, ctx)[None, :]
                mask = (tpos <= qpos)[None, None]
            chain = 10

            def build(qh=qh, mask=mask, chain=chain):
                outs = []
                for _ in range(chain):
                    if mask is None:
                        outs.append(mx.fast.scaled_dot_product_attention(qh, keys, values, scale=SCALE))
                    else:
                        outs.append(mx.fast.scaled_dot_product_attention(qh, keys, values, scale=SCALE, mask=mask))
                return outs

            builds[f"rows{rows}"] = build
            if rows > 1:
                # verify rows folded into the query-head axis: one rows-1 (vector)
                # SDPA over 16*rows heads with a per-head causal mask. GQA still
                # maps head h*rows+t to kv head h // 8.
                qf = qh.reshape(1, c.Q_HEADS * rows, 1, c.HEAD_DIM)
                mf = mx.broadcast_to(mask[0, 0][None], (c.Q_HEADS, rows, ctx)).reshape(
                    1, c.Q_HEADS * rows, 1, ctx)
                mx.eval(qf, mf)

                def build_fold(qf=qf, mf=mf, chain=chain):
                    return [mx.fast.scaled_dot_product_attention(qf, keys, values, scale=SCALE, mask=mf)
                            for _ in range(chain)]

                builds[f"rows{rows}_fold"] = build_fold
                ref = mx.fast.scaled_dot_product_attention(qh, keys, values, scale=SCALE, mask=mask)
                alt = build_fold(chain=1)[0].reshape(ref.shape)
                d = c.diff_stats(ref, alt)
                res.add(op="sdpa_fold_identity", context=ctx, rows=rows, bits_equal=d["bit_identical"],
                        differing=d["elements_differing"], rms_rel=d["rms_rel"], max_abs=d["max_abs"])
        t = c.bench_interleaved(builds, iters=args.iters, warmup=args.warmup, per=10)
        kv_bytes = 2 * keys.nbytes
        for name, tt in t.items():
            res.add(op="sdpa_decode", context=ctx, variant=name, timing=tt,
                    kv_gbs_p25=c.fmt_gbs(kv_bytes, tt["p25_us"]),
                    model_ms_10_layers_p25=round(10 * tt["p25_us"] / 1e3, 3))
        # --- KV update cost per decode step
        k1 = c.normal((1, c.KV_HEADS, 1, c.HEAD_DIM), dtype)
        v1 = c.normal((1, c.KV_HEADS, 1, c.HEAD_DIM), dtype)
        concat = q.KVConcat()
        concat.update(keys, values)
        step = q.KVStep()
        step.update(keys, values)
        mx.eval(concat.keys, concat.values, step.keys, step.values)

        def b_concat():
            kk, vv = concat.update(k1, v1)
            return [kk, vv]

        def b_step():
            kk, vv = step.update(k1, v1)
            return [step.keys, step.values]

        t = c.bench_interleaved({"concat": b_concat, "step_slice_update": b_step},
                                iters=args.iters, warmup=args.warmup)
        for name, tt in t.items():
            res.add(op="kv_update_per_layer", context=ctx, variant=name, timing=tt,
                    model_ms_10_layers_p25=round(10 * tt["p25_us"] / 1e3, 3))
        del keys, values, concat, step
        mx.clear_cache()

    # --- prefill SDPA
    for T in [int(x) for x in args.prefill_t.split(",")]:
        for offset in [0, 8192]:
            total = offset + T
            keys = c.normal((1, c.KV_HEADS, total, c.HEAD_DIM), dtype)
            values = c.normal((1, c.KV_HEADS, total, c.HEAD_DIM), dtype)
            qh = c.normal((1, c.Q_HEADS, T, c.HEAD_DIM), dtype)
            qpos = mx.arange(offset, total)[:, None]
            tpos = mx.arange(0, total)[None, :]
            mask = (tpos <= qpos)[None, None]
            mx.eval(keys, values, qh, mask)
            fused = mx.fast.scaled_dot_product_attention(qh, keys, values, scale=SCALE, mask=mask)
            small = c.Q_HEADS * T * total * 4 <= 1.1e9
            ref = unfused(qh, keys, values, mask) if small else fused
            causal_ok = offset == 0
            builds = {
                "fused_mask_array": lambda: [mx.fast.scaled_dot_product_attention(
                    qh, keys, values, scale=SCALE, mask=mask)],
            }
            if small:
                builds["unfused"] = lambda: [unfused(qh, keys, values, mask)]
            if causal_ok:
                builds["fused_causal_str"] = lambda: [mx.fast.scaled_dot_product_attention(
                    qh, keys, values, scale=SCALE, mask="causal")]
                causal = mx.fast.scaled_dot_product_attention(qh, keys, values, scale=SCALE, mask="causal")
                mx.eval(causal)
            mx.eval(fused, ref)
            d = c.diff_stats(fused, ref)
            t = c.bench_interleaved(builds, iters=max(4, args.iters // 2), warmup=1)
            flops = 4 * c.Q_HEADS * T * total * c.HEAD_DIM // (2 if offset == 0 else 1)
            for name, tt in t.items():
                extra = {}
                if name == "fused_causal_str":
                    extra["causal_str_vs_mask_bits_equal"] = c.bits_equal(fused, causal)
                res.add(op="sdpa_prefill", rows=T, offset=offset, variant=name, timing=tt,
                        tflops_p25=round(flops / (tt["p25_us"] * 1e-6) / 1e12, 2),
                        fused_vs_unfused_rms_rel=d["rms_rel"], **extra)
            del keys, values, qh, mask
            mx.clear_cache()

    # --- RoPE table vs per-call
    table = q.RopeTable(70000)
    for start in [5, 1000, 65000]:
        cs, sn = q.rope_cos_sin_stock(start, 8)
        ct, st = table(start, 8)
        res.add(op="rope_table_identity", start=start,
                cos_bits_equal=c.bits_equal(cs, ct), sin_bits_equal=c.bits_equal(sn, st))
    res.save()


if __name__ == "__main__":
    main()
