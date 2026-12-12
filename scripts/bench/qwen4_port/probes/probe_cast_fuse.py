"""Does fusing an upcast into a compiled transcendental change bits? (vs the AOT kernels)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
import common as c

dt = getattr(mx, sys.argv[1] if len(sys.argv) > 1 else "bfloat16")
print("device", mx.device_info().get("architecture"), dt)
z = (c.normal((1 << 18,), mx.float32) * 4).astype(dt)
y = c.normal((1 << 18,), dt)
cases = {
    "cast->sigmoid (f32 out)": lambda a: mx.sigmoid(a.astype(mx.float32)),
    "cast->exp (f32 out)": lambda a: mx.exp(a.astype(mx.float32)),
    "cast->sigmoid->cast": lambda a: mx.sigmoid(a.astype(mx.float32)).astype(dt),
    "sigmoid(z)*y in dt": lambda a: mx.sigmoid(a) * y,
    "gate f32 then cast": lambda a: (mx.sigmoid(a.astype(mx.float32)) * y.astype(mx.float32)).astype(dt),
    "silu in dt": lambda a: a * mx.sigmoid(a),
    "silu f32 then cast": lambda a: (lambda f: f * mx.sigmoid(f))(a.astype(mx.float32)).astype(dt),
}
for name, f in cases.items():
    a = f(z)
    b = mx.compile(f)(z)
    d = c.diff_stats(a, b)
    print(f"{name:26s} bit_identical={d['bit_identical']!s:5s} differing={d['elements_differing']:6d}/{d['elements']} max_abs={d['max_abs']:.3g}")
