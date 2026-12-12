"""JIT (fused) sigmoid vs MLX's precompiled sigmoid, f32 in and out."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
import common as c

print("device", mx.device_info().get("architecture"))
x = c.normal((1 << 20,), mx.float32, scale=4)
aot = mx.sigmoid(x)
jit = mx.compile(lambda v: mx.sigmoid(v) * 1.0)(x)          # two ops -> one fused JIT kernel
jit_exp = mx.compile(lambda v: mx.exp(v) * 1.0)(x)
d = c.diff_stats(aot, jit)
de = c.diff_stats(mx.exp(x), jit_exp)
print(f"f32 sigmoid AOT vs JIT: differing {d['elements_differing']}/{d['elements']} max_abs {d['max_abs']:.3g}")
print(f"f32 exp     AOT vs JIT: differing {de['elements_differing']}/{de['elements']}")
for v in [6.84375, -6.84375, 6.8125, 6.875]:
    t = mx.array([v], mx.bfloat16)
    a = mx.sigmoid(t)
    j = mx.compile(lambda u: mx.sigmoid(u) * mx.array(1.0, mx.bfloat16))(t)
    af = mx.sigmoid(t.astype(mx.float32))
    print(f"x={v:9}: bf16 AOT {a.item():.8f}  bf16 JIT {j.item():.8f}  f32 AOT {af.item():.8f}")
