"""Quantized matmul at every Qwen4 projection shape, decode to prefill widths.

For each projection (N out, K in) and row count M:
  q8      mx.quantized_matmul, 8-bit affine g64 (the pack), the stock call
  dense   the same weight dequantized once to the activation dtype, x @ W.T
          (a numeric change: the weight is rounded to 16 bits; on M5 the
          dense GEMM may run on the tensor units)
Reported: microseconds per call, weight GB/s, and TFLOPS. Decode widths are
timed over rotating weight copies (at least 256 MB per graph) so the weight
stream does not sit in the system-level cache.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

SHAPES = {
    "gdn_in_qkv": (8192, 2048),
    "gdn_in_cat": (12352, 2048),
    "gdn_out": (2048, 4096),
    "attn_qkv_cat": (9216, 2048),
    "attn_o": (2048, 4096),
    "router": (256, 2048),
    "moe_router_shared_cat": (1280, 2048),
    "shared_down": (2048, 512),
    "lm_head": (248320, 2048),
}


def main() -> None:
    p = c.parser(__doc__.split("\n")[0])
    p.add_argument("--rows", default="1,2,3,4,8,16,32,64,128,512,2048,4096")
    p.add_argument("--shapes", default=",".join(SHAPES))
    p.add_argument("--no-dense", action="store_true")
    args = p.parse_args()
    dtype = c.dtype_of(args.dtype)
    res = c.Results(f"qmm-shapes-{args.dtype}", args)
    rows_list = [int(r) for r in args.rows.split(",")]
    for name in args.shapes.split(","):
        n_out, k_in = SHAPES[name]
        wbytes = n_out * k_in + n_out * (k_in // c.GROUP) * 4
        copies = max(1, min(8, math.ceil(256e6 / wbytes)))
        ws = [c.qweight(n_out, k_in, dtype=dtype) for _ in range(copies)]
        dense = None
        if not args.no_dense and n_out * k_in <= 12352 * 2048:
            dense = [mx.dequantize(*w, group_size=c.GROUP, bits=c.BITS).astype(dtype) for w in ws[:2]]
            mx.eval(*dense)
        for m in rows_list:
            x = c.normal((m, k_in), dtype)
            flops = 2 * m * n_out * k_in
            reps = copies if m <= 64 else max(1, min(copies, 2))
            # more work per graph at small sizes so eval overhead amortizes
            mult = max(1, 16 // reps) if m <= 64 else 1
            per = reps * mult

            def build_q(x=x, reps=reps, mult=mult):
                return [c.qmm(x, ws[i % copies]) for i in range(reps * mult)]

            builds = {"q8": build_q}
            if dense is not None and m >= 1:
                def build_d(x=x, reps=reps, mult=mult):
                    return [x @ dense[i % len(dense)].T for i in range(reps * mult)]

                builds["dense"] = build_d
            if m > 2048 and name == "lm_head":
                continue
            same = None
            if dense is not None:
                same = c.bits_equal(c.qmm(x, ws[0]), x @ dense[0].T)
            t = c.bench_interleaved(builds, iters=args.iters, warmup=args.warmup, per=per)
            for variant, tt in t.items():
                vbytes = wbytes if variant == "q8" else n_out * k_in * 2
                res.add(op="matmul", shape=name, n=n_out, k=k_in, rows=m, variant=variant,
                        timing=tt, dense_bits_equal_q8=same,
                        weight_gbs_p25=c.fmt_gbs(vbytes, tt["p25_us"]),
                        tflops_p25=round(flops / (tt["p25_us"] * 1e-6) / 1e12, 2))
        del ws, dense
        mx.clear_cache()
    res.save()


if __name__ == "__main__":
    main()
