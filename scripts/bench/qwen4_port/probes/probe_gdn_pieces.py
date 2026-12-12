"""Which tuned GDN piece breaks logits identity in a full decode step (per dtype)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
import mlx.nn as nn
import common as c
import qwen4_synth as q
import bench_decode_step as bds

dt = getattr(mx, sys.argv[1] if len(sys.argv) > 1 else "float16")
rows_list = [int(r) for r in (sys.argv[2] if len(sys.argv) > 2 else "1,3,8").split(",")]
print("device", mx.device_info().get("architecture"), dt)
c.seed(0)
trunk = q.Trunk.build(dt, 2)
rope = q.RopeTable(8192)
base = q.Caches.empty("concat")
base.prefill_kv(1024, dt)
base.prefill_recurrent(dt)
orig_prep, orig_post = q._gdn_prep, q._gdn_post



def uncompiled_post(B, T):
    def f(out, norm_w, z):
        normed = mx.fast.rms_norm(out, norm_w, c.EPS)
        return (mx.sigmoid(z.astype(mx.float32)) * normed.astype(mx.float32)).astype(out.dtype).reshape(B, T, -1)
    return f


def uncompiled_prep(B, T):
    def f(conv_input, conv_w, b, a, a_log, dt_bias):
        conv_out = nn.silu(mx.conv1d(conv_input, conv_w, groups=c.GDN_CONV_DIM))
        qq, kk, v = mx.split(conv_out, [c.GDN_KEY_WIDTH, 2 * c.GDN_KEY_WIDTH], axis=-1)
        qq = qq.reshape(B, T, c.GDN_K_HEADS, c.GDN_DK)
        kk = kk.reshape(B, T, c.GDN_K_HEADS, c.GDN_DK)
        v = v.reshape(B, T, c.GDN_V_HEADS, c.GDN_DV)
        qq = mx.array(c.GDN_DK**-0.5, dtype=qq.dtype) * q.l2norm(qq)
        kk = q.l2norm(kk)
        beta = mx.sigmoid(b)
        g = q._compute_g(a_log, a, dt_bias)
        return qq, kk, v, g, beta
    return f


for rows in rows_list:
    toks = q.tokens(1, rows)
    ref = q.forward(trunk, toks, bds.clone_caches(base, "concat"))
    mx.eval(ref)
    for name, prep, post, fused in [
        ("all tuned", orig_prep, orig_post, True),
        ("in_proj split", orig_prep, orig_post, False),
        ("prep uncompiled", uncompiled_prep, orig_post, True),
        ("post uncompiled", orig_prep, uncompiled_post, True),
        ("only in_proj cat", uncompiled_prep, uncompiled_post, True),
        ("none (tuned shell)", uncompiled_prep, uncompiled_post, False),
    ]:
        q._gdn_prep, q._gdn_post = prep, post
        out = q.forward(trunk, toks, bds.clone_caches(base, "concat"), tuned=frozenset({"gdn"}),
                        rope=rope, fused_in_proj=fused)
        mx.eval(out)
        d = c.diff_stats(ref, out)
        print(f"rows={rows} {name:20s} logits_bits_equal={d['bit_identical']!s:5s} differing={d['elements_differing']}")
    q._gdn_prep, q._gdn_post = orig_prep, orig_post
