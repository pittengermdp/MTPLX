"""Fused out*sigmoid(gate) vs the two AOT kernels: flips by gate magnitude."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
import common as c

dt = getattr(mx, sys.argv[1] if len(sys.argv) > 1 else "bfloat16")
print("device", mx.device_info().get("architecture"), dt)
n = 1 << 20
y = c.normal((n,), dt)
f = lambda zz, yy: yy * mx.sigmoid(zz)
fc = mx.compile(f)
for s in [0.25, 0.5, 1, 2, 4, 8, 16]:
    z = c.normal((n,), dt, scale=s)
    a, b = f(z, y), fc(z, y)
    sa = mx.sigmoid(z)
    d = c.diff_stats(a, b)
    # where do the flips sit?
    flips = (a.view(mx.uint16) != b.view(mx.uint16)) if dt != mx.float32 else (a != b)
    zf = mx.abs(z.astype(mx.float32))
    mz = mx.max(mx.where(flips, zf, 0)).item() if d["elements_differing"] else 0
    mn = mx.min(mx.where(flips, zf, 1e9)).item() if d["elements_differing"] else 0
    print(f"gate scale {s:5}: differing {d['elements_differing']:6d}/{n} ({d['elements_differing']/n:.2e}) |gate| at flips in [{mn:.3g}, {mz:.3g}]")
