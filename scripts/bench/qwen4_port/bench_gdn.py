"""Gated DeltaNet: the glue around the recurrence, and the recurrence itself.

Part 1, identity of glue rewrites against the stock spelling (rows 1-64):
  in_proj_cat     qkv|z|b|a as one quantized matmul, split after
  prep_compiled   conv1d + silu + split + l2norm + q scale + beta + g, one mx.compile
  post_compiled   gated RMSNorm (rms_norm, sigmoid(z) in f32, multiply, cast), one mx.compile
  conv_as_sum     the decode-width depthwise conv as an f32 weighted sum of the 4 rows

Part 2, the recurrence at prefill and verify widths T:
  stock           mlx-lm's gated_delta_step Metal kernel (sequential over T)
  py_wide         mtplx.kernels.gdn_recurrence_wide (Class C)
  py_wy_nax       mtplx.kernels.gdn_chunked_wy_nax (Class C, M5 tensor units)
  mlx_chunked     a chunked WY form in plain MLX ops (64-token chunks, f32),
                  what mlx-rs can run with no custom kernel
Reported: time per call, per token, and the error of y and the final state
against the stock kernel.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import qwen4_synth as q  # noqa: E402

H = c.GDN_V_HEADS


def gdn_inputs(T, dtype, B=1, seed=0):
    mx.random.seed(seed)
    qq = c.normal((B, T, c.GDN_K_HEADS, c.GDN_DK), dtype)
    kk = c.normal((B, T, c.GDN_K_HEADS, c.GDN_DK), dtype)
    qq = mx.array(c.GDN_DK**-0.5, dtype=dtype) * q.l2norm(qq)
    kk = q.l2norm(kk)
    v = c.normal((B, T, H, c.GDN_DV), dtype)
    a = c.normal((B, T, H), dtype)
    b = c.normal((B, T, H), dtype)
    a_log = c.normal((H,), dtype, 0.5)
    dt_bias = c.normal((H,), dtype, 0.5)
    g = q._compute_g(a_log, a, dt_bias)
    beta = mx.sigmoid(b)
    state = c.normal((B, H, c.GDN_DV, c.GDN_DK), mx.float32, 0.05)
    mx.eval(qq, kk, v, g, beta, state)
    return qq, kk, v, g, beta, state


def chunked_wy(qq, kk, v, g, beta, state, C=64):
    """Chunked WY gated delta rule in plain MLX ops (f32), sequential over chunks.

    Same recurrence as gated_delta_step: S <- g S; d = beta (v - S k); S += d k^T; y = S q.
    (I + A)^{-1} for the strictly lower A is formed by repeated squaring,
    (I - A)(I + A^2)(I + A^4)..., exact for a nilpotent A of order C.
    """
    B, T, Hk, Dk = qq.shape
    Hv, Dv = v.shape[2], v.shape[3]
    rep = Hv // Hk
    pad = (-T) % C
    f32 = mx.float32

    def prep(x):
        x = x.astype(f32)
        if pad:
            widths = [(0, 0)] * x.ndim
            widths[1] = (0, pad)
            x = mx.pad(x, widths)
        return x

    Q = mx.repeat(prep(qq), rep, axis=2)  # [B, Tp, Hv, Dk]
    K = mx.repeat(prep(kk), rep, axis=2)
    V = prep(v)
    G = g.astype(f32)
    Bt = beta.astype(f32)
    if pad:
        G = mx.pad(G, [(0, 0), (0, pad), (0, 0)], constant_values=1.0)
        Bt = mx.pad(Bt, [(0, 0), (0, pad), (0, 0)])
    Tp = T + pad
    N = Tp // C
    # [B, Hv, N, C, D]
    Q = Q.reshape(B, N, C, Hv, Dk).transpose(0, 3, 1, 2, 4)
    K = K.reshape(B, N, C, Hv, Dk).transpose(0, 3, 1, 2, 4)
    V = V.reshape(B, N, C, Hv, Dv).transpose(0, 3, 1, 2, 4)
    lg = mx.log(G).reshape(B, N, C, Hv).transpose(0, 3, 1, 2)  # [B, Hv, N, C]
    Bt = Bt.reshape(B, N, C, Hv).transpose(0, 3, 1, 2)
    cum = mx.cumsum(lg, axis=-1)
    decay_to_start = mx.exp(cum)  # G_{r,-1}
    diff = cum[..., :, None] - cum[..., None, :]  # G_{r,j} = exp(cum_r - cum_j)
    idx = mx.arange(C)
    lower_strict = idx[:, None] > idx[None, :]
    lower = idx[:, None] >= idx[None, :]
    Grj = mx.where(lower, mx.exp(mx.where(lower, diff, 0.0)), 0.0)
    KK = K @ K.swapaxes(-1, -2)
    QK = Q @ K.swapaxes(-1, -2)
    A = mx.where(lower_strict, Bt[..., :, None] * Grj * KK, 0.0)
    M = mx.where(lower, Grj * QK, 0.0)
    # T = (I + A)^{-1} = (I - A)(I + A^2)(I + A^4)...
    eye = mx.eye(C, dtype=f32)
    Tm = eye - A
    P = A @ A
    span = 2
    while span < C:
        Tm = Tm @ (eye + P)
        P = P @ P
        span *= 2
    last = Grj[..., C - 1, :]  # G_{C-1, j}
    S = state.astype(f32).swapaxes(-1, -2)  # S^T [B, Hv, Dk, Dv]
    ys = []
    for n in range(N):
        Kn, Qn, Vn = K[:, :, n], Q[:, :, n], V[:, :, n]
        dn = decay_to_start[:, :, n][..., None]
        R = Bt[:, :, n][..., None] * (Vn - dn * (Kn @ S))
        U = Tm[:, :, n] @ R
        ys.append(dn * (Qn @ S) + M[:, :, n] @ U)
        S = decay_to_start[:, :, n, C - 1][..., None, None] * S + (last[:, :, n][..., None] * Kn).swapaxes(-1, -2) @ U
    Y = mx.stack(ys, axis=2)  # [B, Hv, N, C, Dv]
    Y = Y.transpose(0, 2, 3, 1, 4).reshape(B, Tp, Hv, Dv)[:, :T]
    return Y.astype(v.dtype), S.swapaxes(-1, -2)


def python_lanes():
    lanes = {}
    try:
        from mtplx.kernels import gdn_recurrence_wide as wide

        # the kernel launch itself (plain Metal), past the serving gates
        lanes["py_wide"] = lambda qq, kk, v, g, beta, s: wide._launch(qq, kk, v, g, beta, s)
    except Exception as e:  # noqa: BLE001
        print(f"py_wide unavailable: {e}")
    try:
        from mtplx.kernels import gdn_chunked_wy_nax as wy

        if wy.enabled():
            lanes["py_wy_nax"] = lambda qq, kk, v, g, beta, s: wy.launch_chunked_wy_nax(
                qq, kk, v, beta, g, s
            )
        else:
            print("py_wy_nax not enabled on this device")
    except Exception as e:  # noqa: BLE001
        print(f"py_wy_nax unavailable: {e}")
    return lanes


def glue_identity(res, dtype, rows_list):
    w = q.make_gdn(dtype)
    for T in rows_list:
        x = c.normal((1, T, c.HIDDEN), dtype)
        conv_state = c.normal((1, c.GDN_CONV - 1, c.GDN_CONV_DIM), dtype)
        # in_proj
        ref = [c.qmm(x, w.qkv), c.qmm(x, w.z), c.qmm(x, w.b), c.qmm(x, w.a)]
        cat = c.qmm(x, w.in_cat)
        parts = mx.split(cat, [8192, 8192 + 4096, 8192 + 4096 + 32], axis=-1)
        eq = all(c.bits_equal(r, p_) for r, p_ in zip(ref, parts))
        res.add(op="gdn_identity", piece="in_proj_cat", rows=T, bits_equal=eq)
        qkv = ref[0]
        b, a = ref[2], ref[3]
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        # stock prep
        conv_out = nn.silu(mx.conv1d(conv_input, w.conv, groups=c.GDN_CONV_DIM))
        qs, ks, vs = mx.split(conv_out, [c.GDN_KEY_WIDTH, 2 * c.GDN_KEY_WIDTH], axis=-1)
        qs = qs.reshape(1, T, c.GDN_K_HEADS, c.GDN_DK)
        ks = ks.reshape(1, T, c.GDN_K_HEADS, c.GDN_DK)
        vs = vs.reshape(1, T, H, c.GDN_DV)
        qs = mx.array(c.GDN_DK**-0.5, dtype=qs.dtype) * q.l2norm(qs)
        ks = q.l2norm(ks)
        betas = mx.sigmoid(b)
        gs = q._compute_g(w.a_log, a, w.dt_bias)
        stock = [qs, ks, vs, gs, betas]
        tuned = q._gdn_prep(1, T)(conv_input, w.conv, b, a, w.a_log, w.dt_bias)
        names = ["q", "k", "v", "g", "beta"]
        diffs = {n: c.bits_equal(s_, t_) for n, s_, t_ in zip(names, stock, tuned)}
        res.add(op="gdn_identity", piece="prep_compiled", rows=T,
                bits_equal=all(diffs.values()), per_output=diffs)
        # conv as weighted sum (decode width only makes sense for T small)
        wk = w.conv[:, :, 0].T  # [4, C]
        conv_ref = mx.conv1d(conv_input, w.conv, groups=c.GDN_CONV_DIM)
        spellings = {}
        frames = [conv_input[:, j : j + T] for j in range(c.GDN_CONV)]
        acc = frames[0].astype(mx.float32) * wk[0].astype(mx.float32)
        for j in range(1, c.GDN_CONV):
            acc = acc + frames[j].astype(mx.float32) * wk[j].astype(mx.float32)
        spellings["f32_sum_fwd"] = acc.astype(dtype)
        acc = frames[-1].astype(mx.float32) * wk[-1].astype(mx.float32)
        for j in range(c.GDN_CONV - 2, -1, -1):
            acc = acc + frames[j].astype(mx.float32) * wk[j].astype(mx.float32)
        spellings["f32_sum_rev"] = acc.astype(dtype)
        for n_, val in spellings.items():
            d = c.diff_stats(conv_ref, val)
            res.add(op="gdn_identity", piece=f"conv_as_{n_}", rows=T,
                    bits_equal=d["bit_identical"], differing=d["elements_differing"])
        # post
        out = c.normal((1, T, H, c.GDN_DV), dtype)
        z = c.normal((1, T, H, c.GDN_DV), dtype)
        normed = mx.fast.rms_norm(out, w.norm, c.EPS)
        ref_post = (mx.sigmoid(z.astype(mx.float32)) * normed.astype(mx.float32)).astype(dtype).reshape(1, T, -1)
        tuned_post = q._gdn_post(1, T)(out, w.norm, z)
        res.add(op="gdn_identity", piece="post_compiled", rows=T,
                bits_equal=c.bits_equal(ref_post, tuned_post))


def recurrence_bench(res, dtype, t_list, iters, warmup, quick):
    lanes = {"stock": lambda qq, kk, v, g, beta, s: q._gated_delta_kernel(qq, kk, v, g, beta, s)}
    lanes.update(python_lanes())
    lanes["mlx_chunked"] = chunked_wy
    for T in t_list:
        qq, kk, v, g, beta, s = gdn_inputs(T, dtype)
        y_ref, s_ref = lanes["stock"](qq, kk, v, g, beta, s)
        mx.eval(y_ref, s_ref)
        builds = {}
        for name, fn in lanes.items():
            try:
                out = fn(qq, kk, v, g, beta, s)
            except Exception as e:  # noqa: BLE001
                res.add(op="gdn_recurrence", T=T, lane=name, error=str(e)[:160])
                continue
            if out is None:
                res.add(op="gdn_recurrence", T=T, lane=name, error="declined")
                continue
            y, s2 = out
            mx.eval(y, s2)
            dy = c.diff_stats(y_ref, y.astype(y_ref.dtype))
            ds = c.diff_stats(s_ref, s2.astype(s_ref.dtype))
            res.add(op="gdn_recurrence_error", T=T, lane=name, y_bits_equal=dy["bit_identical"],
                    y_rms_rel=dy["rms_rel"], y_max_abs=dy["max_abs"],
                    state_rms_rel=ds["rms_rel"], state_max_abs=ds["max_abs"])

            chain = 16 if T <= 64 else 1

            def build(fn=fn, chain=chain):
                st = s
                ys = []
                for _ in range(chain):
                    y, st = fn(qq, kk, v, g, beta, st)
                    ys.append(y)
                return ys + [st]

            builds[name] = build
        t = c.bench_interleaved(builds, iters=iters, warmup=warmup, per=16 if T <= 64 else 1)
        for name, tt in t.items():
            res.add(op="gdn_recurrence", T=T, lane=name, timing=tt,
                    us_per_token_p25=round(tt["p25_us"] / T, 3),
                    model_ms_30_layers_p25=round(30 * tt["p25_us"] / 1e3, 2))


def main() -> None:
    p = c.parser(__doc__.split("\n")[0])
    p.add_argument("--t", default="1,3,8,64,128,256,512,1024,2048,4096")
    args = p.parse_args()
    dtype = c.dtype_of(args.dtype)
    res = c.Results(f"gdn-{args.dtype}", args)
    c.seed(0)
    glue_identity(res, dtype, [1, 3, 8, 64] if not args.quick else [1, 8])
    t_list = [int(t) for t in args.t.split(",")]
    recurrence_bench(res, dtype, t_list, args.iters, args.warmup, args.quick)
    res.save()


if __name__ == "__main__":
    main()
