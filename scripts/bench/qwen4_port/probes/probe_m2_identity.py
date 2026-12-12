"""Find which GDN glue rewrite stops being bit-identical on this GPU, and where."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
import common as c
import qwen4_synth as q

dt = getattr(mx, sys.argv[1] if len(sys.argv) > 1 else "bfloat16")
print("device", mx.device_info().get("architecture"), dt)
w = q.make_gdn(dt)
names = ["qkv", "z", "b", "a"]
for T in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32, 64, 256]:
    x = c.normal((1, T, c.HIDDEN), dt)
    ref = [c.qmm(x, w.qkv), c.qmm(x, w.z), c.qmm(x, w.b), c.qmm(x, w.a)]
    cat = c.qmm(x, w.in_cat)
    parts = mx.split(cat, [8192, 8192 + 4096, 8192 + 4096 + 32], axis=-1)
    eq = {n: c.bits_equal(r, p) for n, r, p in zip(names, ref, parts)}
    # qkv|z only (two big outputs) and b|a only (the two tiny ones)
    print(f"T={T:4d} in_proj_cat per part {eq}")

H = c.GDN_V_HEADS
for T in [1, 2, 3, 4, 6, 8, 16, 64]:
    out = c.normal((1, T, H, c.GDN_DV), dt)
    z = c.normal((1, T, H, c.GDN_DV), dt)
    normed = mx.fast.rms_norm(out, w.norm, c.EPS)
    ref = (mx.sigmoid(z.astype(mx.float32)) * normed.astype(mx.float32)).astype(dt)
    f_all = q._gdn_post(1, T)
    tuned = f_all(out, w.norm, z).reshape(ref.shape)
    gate = mx.compile(lambda n, zz: (mx.sigmoid(zz.astype(mx.float32)) * n.astype(mx.float32)).astype(dt))
    t2 = gate(normed, z)
    sig_ref = mx.sigmoid(z.astype(mx.float32))
    sig_c = mx.compile(lambda zz: mx.sigmoid(zz.astype(mx.float32)))(z)
    d = c.diff_stats(ref, tuned)
    print(f"T={T:3d} n={z.size:6d} post_all={c.bits_equal(ref, tuned)} "
          f"(differing {d['elements_differing']}) gate_only={c.bits_equal(ref, t2)} "
          f"sigmoid_only={c.bits_equal(sig_ref, sig_c)}")
