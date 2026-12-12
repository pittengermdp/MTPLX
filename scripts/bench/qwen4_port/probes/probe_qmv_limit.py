"""Per output width N (K=2048 unless noted): the largest M at which an 8-bit qmm
still equals M separate single-row calls (i.e. MLX still picks the qmv kernel),
plus compiled-vs-AOT transcendental identity."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
import common as c

dt = getattr(mx, sys.argv[1] if len(sys.argv) > 1 else "bfloat16")
print("device", mx.device_info().get("architecture"), dt)
Ms = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 48, 64]
for N, K in [(32, 2048), (256, 2048), (512, 2048), (1280, 2048), (2048, 2048), (2048, 4096),
             (4096, 2048), (8192, 2048), (9216, 2048), (12352, 2048), (248320, 2048)]:
    w = c.qweight(N, K, dtype=dt)
    x = c.normal((max(Ms), K), dt)
    rows = mx.concatenate([c.qmm(x[i : i + 1], w) for i in range(max(Ms))])
    mx.eval(rows)
    same = []
    for M in Ms:
        same.append(c.bits_equal(c.qmm(x[:M], w), rows[:M]))
    last = max([m for m, s in zip(Ms, same) if s], default=0)
    print(f"N={N:6d} K={K}: row-equal at M={''.join('Y' if s else '.' for s in same)}  (last Y at M={last})")

for name, f in [("sigmoid", mx.sigmoid), ("exp", mx.exp), ("silu", lambda v: v * mx.sigmoid(v)),
                ("softplus", lambda v: mx.logaddexp(v, mx.zeros_like(v)))]:
    for src in (mx.float32, dt):
        z = (c.normal((1 << 18,), mx.float32) * 4).astype(src)
        a = f(z)
        b = mx.compile(f)(z)
        d = c.diff_stats(a, b)
        print(f"compiled {name:8s} in {str(src):18s}: bit_identical={d['bit_identical']} differing={d['elements_differing']} max_abs={d['max_abs']:.3g}")
