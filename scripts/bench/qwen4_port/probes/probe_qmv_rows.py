"""Cost of an 8-bit `quantized_matmul` at each small row count M, and whether
padding M rows up to a wider kernel is faster and bit-identical.

On MP-M5 the qmm-shapes sweep showed lm_head at 8 rows costing about twice
16 rows. This probe times M = 1..16 per shape, then M rows padded with zero rows
to P (default 16) and sliced back, and compares the padded rows' bits with the
unpadded call.

Usage: probe_qmv_rows.py [dtype] [pad] [shape,shape,...]
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
import common as c

dt = getattr(mx, sys.argv[1] if len(sys.argv) > 1 else "bfloat16")
PAD = int(sys.argv[2]) if len(sys.argv) > 2 else 16
SHAPES = {
    "lm_head": (248320, 2048),
    "gdn_in_cat": (12352, 2048),
    "attn_qkv_cat": (9216, 2048),
    "gdn_in_qkv": (8192, 2048),
    "attn_o": (2048, 4096),
    "moe_router_shared_cat": (1280, 2048),
}
if len(sys.argv) > 3:
    SHAPES = {k: SHAPES[k] for k in sys.argv[3].split(",")}
MS = list(range(1, PAD + 1))
ROUNDS = 9


def time_us(build, per):
    for _ in range(2):
        mx.eval(build())
    ts = []
    for _ in range(ROUNDS):
        c.wait_for_quiet(c.QUIET_THRESHOLD, c.QUIET_MAX_WAIT_S)
        c.gpu_warm()
        out = build()
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(out)
        ts.append((time.perf_counter() - t0) * 1e6 / per)
        del out
    ts.sort()
    return ts[0], ts[len(ts) // 4]


print("device", mx.device_info().get("architecture"), dt, "pad", PAD, c.engine_note())
for name, (n_out, k_in) in SHAPES.items():
    wbytes = n_out * k_in + n_out * (k_in // c.GROUP) * 4
    copies = max(1, min(8, math.ceil(256e6 / wbytes)))
    ws = [c.qweight(n_out, k_in, dtype=dt) for _ in range(copies)]
    per = copies * max(1, 16 // copies)
    xs = c.normal((PAD, k_in), dt)
    mx.eval(xs, *[a for w in ws for a in w])
    line = []
    for m in MS:
        x = xs[:m]
        xp = mx.concatenate([x, mx.zeros((PAD - m, k_in), dt)]) if m < PAD else x
        mx.eval(x, xp)
        t_plain = time_us(lambda x=x: [c.qmm(x, ws[i % copies]) for i in range(per)], per)
        t_pad = time_us(lambda xp=xp, m=m: [c.qmm(xp, ws[i % copies])[:m] for i in range(per)], per)
        same = c.bits_equal(c.qmm(x, ws[0]), c.qmm(xp, ws[0])[:m])
        line.append((m, t_plain, t_pad, same))
    print(f"{name} N={n_out} K={k_in} (min/p25 us)")
    for m, (pmin, pp25), (qmin, qp25), same in line:
        print(f"  M={m:2d} plain {pmin:8.1f} / {pp25:8.1f}   pad{PAD} {qmin:8.1f} / {qp25:8.1f}   pad_bits_equal={same}")
    del ws
