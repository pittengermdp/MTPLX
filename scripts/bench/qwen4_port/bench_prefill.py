"""Prefill throughput of the whole synthetic trunk by chunk size.

One cache-only prefill chunk of T rows through all 40 layers (no lm_head:
``generate_ar`` prefills ``prompt[:-1]`` cache-only), from an empty cache
(``--offset 0``) or after an existing context. Spellings:
  stock       the phase-1 plain-MLX path
  tuned       the bit-identical rewrites of qwen4_synth ("all+")
  tuned+wide  tuned, with the recurrence on mtplx.kernels.gdn_recurrence_wide
              (Class C: float32 summation order)
  tuned+wy    tuned, with the recurrence on mtplx.kernels.gdn_chunked_wy_nax
              (Class C, M5 tensor units only)
Reported: ms per chunk and tokens/s.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import qwen4_synth as q  # noqa: E402


def recurrence_lanes():
    lanes = {}
    try:
        from mtplx.kernels import gdn_recurrence_wide as wide

        lanes["wide"] = lambda qq, kk, v, g, beta, s: wide._launch(qq, kk, v, g, beta, s)
    except Exception as e:  # noqa: BLE001
        print(f"wide unavailable: {e}")
    try:
        from mtplx.kernels import gdn_chunked_wy_nax as wy

        if wy.enabled():
            lanes["wy"] = lambda qq, kk, v, g, beta, s: wy.launch_chunked_wy_nax(qq, kk, v, beta, g, s)
    except Exception as e:  # noqa: BLE001
        print(f"wy unavailable: {e}")
    return lanes


def main() -> None:
    p = c.parser(__doc__.split("\n")[0])
    p.add_argument("--chunks", default="256,512,1024,2048,4096")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--copies", type=int, default=4)
    p.add_argument("--spellings", default="stock,tuned,tuned+wide,tuned+wy")
    args = p.parse_args()
    dtype = c.dtype_of(args.dtype)
    res = c.Results(f"prefill-{args.dtype}-off{args.offset}", args)
    c.seed(0)
    trunk = q.Trunk.build(dtype, args.copies)
    rope = q.RopeTable(args.offset + 16384 + 8)
    rec = recurrence_lanes()
    res.meta["recurrence_lanes"] = sorted(rec)
    base = None
    if args.offset:
        base = q.Caches.empty("step")
        base.prefill_kv(args.offset, dtype)
        base.prefill_recurrent(dtype)
    spellings = {}
    for name in args.spellings.split(","):
        if name == "stock":
            spellings[name] = (frozenset(), None, "concat")
        elif name == "tuned":
            spellings[name] = (frozenset({"all+"}), None, "step")
        elif name.startswith("tuned+") and name.split("+", 1)[1] in rec:
            spellings[name] = (frozenset({"all+"}), rec[name.split("+", 1)[1]], "step")
    for T in [int(t) for t in args.chunks.split(",")]:
        toks = q.tokens(1, T)
        builds = {}

        def fresh(kind):
            if base is None:
                return q.Caches.empty(kind)
            cc = q.Caches.empty(kind)
            for i, kv in enumerate(base.kv):
                cc.kv[i].update(kv.keys[..., : kv.offset, :], kv.values[..., : kv.offset, :])
            cc.conv = list(base.conv)
            cc.state = list(base.state)
            return cc

        ref = None
        for name, (tuned, recurrence, kind) in spellings.items():
            if T * 8192 * 2 * 12 > 3e9:
                continue

            def build(tuned=tuned, recurrence=recurrence, kind=kind):
                cc = fresh(kind)
                out = q.forward(trunk, toks, cc, tuned=tuned, rope=rope, recurrence=recurrence,
                                head=False)
                return [out] + cc.state

            try:
                out = build()
                mx.eval(out)
            except Exception as e:  # noqa: BLE001
                res.add(op="prefill_chunk", chunk=T, spelling=name, error=str(e)[:200])
                continue
            if ref is None:
                ref = out[0]
                eq = True
            else:
                eq = c.bits_equal(ref, out[0])
            res.add(op="prefill_identity", chunk=T, spelling=name, streams_bits_equal_stock=eq)
            builds[name] = build
            del out
        t = c.bench_interleaved(builds, iters=args.iters, warmup=args.warmup)
        for name, tt in t.items():
            res.add(op="prefill_chunk", chunk=T, offset=args.offset, spelling=name, timing=tt,
                    tok_per_s_p25=round(T * 1e6 / tt["p25_us"], 1),
                    peak_gib=round(mx.get_peak_memory() / 2**30, 2))
        mx.clear_cache()
    res.save()


if __name__ == "__main__":
    main()
