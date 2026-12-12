"""A synthetic Qwen4-35B-A3B trunk at the real shapes, in two spellings.

``stock`` is the plain-MLX path the Rust port's phase 1 writes
(rust/crates/mtplx-qwen4 on feat/rust-dioxus-port), op for op:
grouped RMS norm, bf16 dense mixers, compiled silu/swiglu (mlx.nn's
shapeless compile), mlx-lm's ``gated_delta_step`` kernel, concatenating KV
cache, RoPE tables rebuilt per call, SwitchGLU over ``gather_qmm`` with the
64-route sort threshold.

``tuned`` applies only rewrites measured bit-identical to ``stock`` here
(see bench_hc.py / bench_decode_step.py for the checks):
  * hyper read: down and inject weights stacked and pre-scaled by 1/4
    (exact, a power of two), the whole read under mx.compile;
  * hyper write: the view spelling under mx.compile (one kernel, not two);
  * attention: RoPE cos/sin cached per position, KV cache preallocated in
    256-row steps and written with slice_update, sigmoid gate fused into
    the head-transpose copy (mx.compile);
  * GDN: the pre-recurrence glue (split, l2norm, scale, beta, g) and the
    gated output norm under mx.compile;
  * MoE: router softmax/top-k/renorm under mx.compile.

Weights are random affine 8-bit g64 (the pack's format); the dense parts of
each layer rotate over ``copies`` distinct sets so a decode step streams
more bytes than the GPU's system-level cache holds, as the real step does.
All routed experts share one 256-expert set per projection (random routing
already spreads reads over it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

import common as c

try:
    from mlx_lm.models.activations import swiglu as _swiglu
except Exception:  # noqa: BLE001

    @mx.compile
    def _swiglu(gate, x):
        return nn.silu(gate) * x


try:
    from mlx_lm.models.gated_delta import compute_g as _compute_g
    from mlx_lm.models.gated_delta import gated_delta_kernel as _gated_delta_kernel
except Exception:  # noqa: BLE001 - mlx_lm missing
    _compute_g = None
    _gated_delta_kernel = None


# --------------------------------------------------------------------------- weights


def _hc_set(dtype):
    m = SimpleNamespace(
        norm=(1 + c.normal((c.HC_WIDTH,), dtype, 0.1)).astype(dtype),
        down=c.normal((c.HC_LOWRANK, c.HC_WIDTH), dtype, 0.01),
        up=c.normal((c.HC_WIDTH, c.HC_LOWRANK), dtype, 0.05),
        inject=c.normal((c.HC, c.HC_WIDTH), dtype, 0.01),
    )
    quarter = mx.array(0.25, dtype=dtype)
    m.cat4 = mx.concatenate([m.down * quarter, m.inject * quarter], axis=0)
    mx.eval(m.norm, m.down, m.up, m.inject, m.cat4)
    return m


def quarter(w):
    """The same quantized weight with scales and biases times 1/4 (exact)."""
    wq, s, b = w
    qq = mx.array(0.25, dtype=s.dtype)
    out = (wq, s * qq, b * qq)
    mx.eval(*out)
    return out


def _moe_dense(dtype):
    m = SimpleNamespace(
        router=c.qweight(c.EXPERTS, c.HIDDEN, dtype=dtype),
        sh_gate=c.qweight(c.SHARED_WIDTH, c.HIDDEN, dtype=dtype),
        sh_up=c.qweight(c.SHARED_WIDTH, c.HIDDEN, dtype=dtype),
        sh_down=c.qweight(c.HIDDEN, c.SHARED_WIDTH, dtype=dtype),
        sh_router=c.qweight(1, c.HIDDEN, dtype=dtype),
    )
    # router | shared gate | shared up: one qmv over the same input (1280 rows)
    m.cat = tuple(
        mx.concatenate([m.router[i], m.sh_gate[i], m.sh_up[i]], axis=0) for i in range(3)
    )
    mx.eval(*m.cat)
    m.cat_q = quarter(m.cat)
    m.sh_router_q = quarter(m.sh_router)
    return m


def make_experts(dtype):
    e = SimpleNamespace(
        gate=c.qweight(c.EXPERT_WIDTH, c.HIDDEN, dtype=dtype, experts=c.EXPERTS),
        up=c.qweight(c.EXPERT_WIDTH, c.HIDDEN, dtype=dtype, experts=c.EXPERTS),
        down=c.qweight(c.HIDDEN, c.EXPERT_WIDTH, dtype=dtype, experts=c.EXPERTS),
    )
    e.gate_q = quarter(e.gate)
    e.up_q = quarter(e.up)
    return e


def make_gdn(dtype):
    w = SimpleNamespace(
        qkv=c.qweight(c.GDN_CONV_DIM, c.HIDDEN, dtype=dtype),
        z=c.qweight(c.GDN_VALUE_WIDTH, c.HIDDEN, dtype=dtype),
        b=c.qweight(c.GDN_V_HEADS, c.HIDDEN, dtype=dtype),
        a=c.qweight(c.GDN_V_HEADS, c.HIDDEN, dtype=dtype),
        out=c.qweight(c.HIDDEN, c.GDN_VALUE_WIDTH, dtype=dtype),
        conv=c.normal((c.GDN_CONV_DIM, c.GDN_CONV, 1), dtype, 0.3),
        a_log=c.normal((c.GDN_V_HEADS,), dtype, 0.5),
        dt_bias=c.normal((c.GDN_V_HEADS,), dtype, 0.5),
        norm=(1 + c.normal((c.GDN_DV,), dtype, 0.1)).astype(dtype),
        hc_attn=_hc_set(dtype),
        hc_mlp=_hc_set(dtype),
        moe=_moe_dense(dtype),
    )
    # fused in_proj: qkv|z|b|a stacked (one qmv instead of four), exact per row
    w.in_cat = tuple(
        mx.concatenate([w.qkv[i], w.z[i], w.b[i], w.a[i]], axis=0) for i in range(3)
    )
    mx.eval(w.conv, w.a_log, w.dt_bias, w.norm, *w.in_cat)
    w.in_cat_q = quarter(w.in_cat)
    return w


def make_attn(dtype):
    w = SimpleNamespace(
        q=c.qweight(2 * c.Q_HEADS * c.HEAD_DIM, c.HIDDEN, dtype=dtype),
        k=c.qweight(c.KV_HEADS * c.HEAD_DIM, c.HIDDEN, dtype=dtype),
        v=c.qweight(c.KV_HEADS * c.HEAD_DIM, c.HIDDEN, dtype=dtype),
        o=c.qweight(c.HIDDEN, c.Q_HEADS * c.HEAD_DIM, dtype=dtype),
        q_norm=(1 + c.normal((c.HEAD_DIM,), dtype, 0.1)).astype(dtype),
        k_norm=(1 + c.normal((c.HEAD_DIM,), dtype, 0.1)).astype(dtype),
        hc_attn=_hc_set(dtype),
        hc_mlp=_hc_set(dtype),
        moe=_moe_dense(dtype),
    )
    w.qkv_cat = tuple(mx.concatenate([w.q[i], w.k[i], w.v[i]], axis=0) for i in range(3))
    mx.eval(w.q_norm, w.k_norm, *w.qkv_cat)
    w.qkv_cat_q = quarter(w.qkv_cat)
    return w


def make_head(dtype):
    h = SimpleNamespace(
        embed=c.qweight(c.VOCAB, c.HIDDEN, dtype=dtype),
        lm_head=c.qweight(c.VOCAB, c.HIDDEN, dtype=dtype),
        mixer=_hc_set(dtype),
    )
    h.lm_head_q = quarter(h.lm_head)
    return h


@dataclass
class Trunk:
    dtype: mx.Dtype
    copies: int
    gdn: list = field(default_factory=list)
    attn: list = field(default_factory=list)
    experts: SimpleNamespace | None = None
    head: SimpleNamespace | None = None

    @classmethod
    def build(cls, dtype=mx.bfloat16, copies=6):
        t = cls(dtype=dtype, copies=copies)
        t.experts = make_experts(dtype)
        t.gdn = [make_gdn(dtype) for _ in range(copies)]
        t.attn = [make_attn(dtype) for _ in range(max(2, copies // 2))]
        t.head = make_head(dtype)
        return t

    def layer_weights(self, i):
        if (i + 1) % c.FULL_ATTN_EVERY == 0:
            return "attn", self.attn[(i // c.FULL_ATTN_EVERY) % len(self.attn)]
        return "gdn", self.gdn[i % len(self.gdn)]


# --------------------------------------------------------------------------- caches


class KVConcat:
    """The Rust phase-1 cache: concatenate on every forward."""

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update(self, k, v):
        if self.keys is None:
            self.keys, self.values = k, v
        else:
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
        self.offset += k.shape[2]
        return self.keys, self.values


class KVStep:
    """mlx-lm's KVCache: grow in 256-row steps, write with slice assignment."""

    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update(self, k, v):
        prev = self.offset
        n = k.shape[2]
        if self.keys is None or prev + n > self.keys.shape[2]:
            B, H, _, D = k.shape
            grow = ((self.step + n - 1) // self.step) * self.step
            nk = mx.zeros((B, H, grow, D), k.dtype)
            nv = mx.zeros((B, H, grow, D), v.dtype)
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys[..., :prev, :], nk], axis=2)
                self.values = mx.concatenate([self.values[..., :prev, :], nv], axis=2)
            else:
                self.keys, self.values = nk, nv
        self.offset += n
        self.keys[..., prev : self.offset, :] = k
        self.values[..., prev : self.offset, :] = v
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]


@dataclass
class Caches:
    kv: list
    conv: list
    state: list

    @classmethod
    def empty(cls, kind="concat", batch=1, dtype=mx.bfloat16):
        n_attn, n_gdn = c.N_ATTN, c.N_GDN
        kv = [(KVConcat() if kind == "concat" else KVStep()) for _ in range(n_attn)]
        return cls(kv=kv, conv=[None] * n_gdn, state=[None] * n_gdn)

    def prefill_kv(self, context, dtype=mx.bfloat16, batch=1):
        """Give every attention cache ``context`` rows of random keys/values."""
        for kv in self.kv:
            k = c.normal((batch, c.KV_HEADS, context, c.HEAD_DIM), dtype)
            v = c.normal((batch, c.KV_HEADS, context, c.HEAD_DIM), dtype)
            mx.eval(k, v)
            kv.update(k, v)
            mx.eval(kv.keys, kv.values)

    def prefill_recurrent(self, dtype=mx.bfloat16, batch=1):
        for i in range(c.N_GDN):
            self.conv[i] = c.normal((batch, c.GDN_CONV - 1, c.GDN_CONV_DIM), dtype)
            self.state[i] = c.normal(
                (batch, c.GDN_V_HEADS, c.GDN_DV, c.GDN_DK), mx.float32, 0.1
            )
        mx.eval(*self.conv, *self.state)


# --------------------------------------------------------------------------- stock ops


def grouped_norm(x, w):
    shape = x.shape
    g = x.reshape(*shape[:-1], c.HC, c.HIDDEN)
    return mx.fast.rms_norm(g, None, c.EPS).reshape(shape) * w


def hc_read_stock(m, x, with_inject=True):
    normed = grouped_norm(x, m.norm)
    down = normed @ m.down.T
    mix = nn.silu(down / 4)
    mix = mx.sigmoid(mix @ m.up.T)
    mix = mix.reshape(*mix.shape[:-1], c.HC, c.HIDDEN)
    grouped = normed.reshape(*normed.shape[:-1], c.HC, c.HIDDEN)
    mixed = mx.mean(mix * grouped, axis=-2)
    if not with_inject:
        return mixed, None
    logits = normed @ m.inject.T
    return mixed, 2.0 * mx.sigmoid(logits / 4)


def hc_write_stock(x, block, inject):
    return x + (block[..., None, :] * inject[..., :, None]).reshape(*x.shape)


def rope_inv_freq():
    pos = mx.arange(0, c.ROPE_DIM, 2, dtype=mx.float32)
    return 1.0 / (mx.array(1e7, dtype=mx.float32) ** (pos / c.ROPE_DIM))


_INV_FREQ = None


def rope_cos_sin_stock(start, rows):
    global _INV_FREQ
    if _INV_FREQ is None:
        _INV_FREQ = rope_inv_freq()
        mx.eval(_INV_FREQ)
    positions = mx.arange(start, start + rows, dtype=mx.int32).astype(mx.float32)
    angles = positions[:, None] * _INV_FREQ[None, :]
    emb = mx.concatenate([angles, angles], axis=-1)
    return mx.cos(emb), mx.sin(emb)


def apply_partial_rope(x, cos, sin):
    rot = cos.shape[1]
    half = rot // 2
    x_rope, x_pass = x[..., :rot], x[..., rot:]
    x1, x2 = x_rope[..., :half], x_rope[..., half:]
    rotated = mx.concatenate([-x2, x1], axis=-1)
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    turned = (
        x_rope.astype(mx.float32) * cos + rotated.astype(mx.float32) * sin
    ).astype(x.dtype)
    return mx.concatenate([turned, x_pass], axis=-1)


def attention_stock(w, x, kv, rope_fn=rope_cos_sin_stock):
    B, T, _ = x.shape
    start = kv.offset
    q = c.qmm(x, w.q).reshape(B, T, c.Q_HEADS, -1)
    q, gate_heads = mx.split(q, 2, axis=-1)
    gate = gate_heads.reshape(B, T, -1)
    k = c.qmm(x, w.k).reshape(B, T, c.KV_HEADS, -1)
    v = c.qmm(x, w.v).reshape(B, T, c.KV_HEADS, -1)
    q = mx.fast.rms_norm(q, w.q_norm, c.EPS)
    k = mx.fast.rms_norm(k, w.k_norm, c.EPS)
    cos, sin = rope_fn(start, T)
    q = apply_partial_rope(q, cos, sin).transpose(0, 2, 1, 3)
    k = apply_partial_rope(k, cos, sin).transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    keys, values = kv.update(k, v)
    total = keys.shape[2]
    scale = c.HEAD_DIM**-0.5
    if T > 1:
        qpos = mx.arange(start, start + T)[:, None]
        tpos = mx.arange(0, total)[None, :]
        mask = (tpos <= qpos)[None, None]
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale, mask=mask)
    else:
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale)
    out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
    out = out * mx.sigmoid(gate)
    return c.qmm(out, w.o)


def l2norm(x):
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return (xf * inv).astype(x.dtype)


def gdn_stock(w, x, caches, li, recurrence=None):
    B, T, _ = x.shape
    qkv = c.qmm(x, w.qkv)
    z = c.qmm(x, w.z).reshape(B, T, c.GDN_V_HEADS, c.GDN_DV)
    b = c.qmm(x, w.b)
    a = c.qmm(x, w.a)
    conv_state = caches.conv[li]
    if conv_state is None:
        conv_state = mx.zeros((B, c.GDN_CONV - 1, c.GDN_CONV_DIM), x.dtype)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    caches.conv[li] = mx.contiguous(conv_input[:, -(c.GDN_CONV - 1) :])
    conv_out = nn.silu(mx.conv1d(conv_input, w.conv, groups=c.GDN_CONV_DIM))
    q, k, v = mx.split(conv_out, [c.GDN_KEY_WIDTH, 2 * c.GDN_KEY_WIDTH], axis=-1)
    q = q.reshape(B, T, c.GDN_K_HEADS, c.GDN_DK)
    k = k.reshape(B, T, c.GDN_K_HEADS, c.GDN_DK)
    v = v.reshape(B, T, c.GDN_V_HEADS, c.GDN_DV)
    q = mx.array(c.GDN_DK**-0.5, dtype=q.dtype) * l2norm(q)
    k = l2norm(k)
    state = caches.state[li]
    if state is None:
        state = mx.zeros((B, c.GDN_V_HEADS, c.GDN_DV, c.GDN_DK), mx.float32)
    beta = mx.sigmoid(b)
    g = _compute_g(w.a_log, a, w.dt_bias)
    rec = recurrence or _gated_delta_kernel
    out, state = rec(q, k, v, g, beta, state)
    caches.state[li] = state
    normed = mx.fast.rms_norm(out, w.norm, c.EPS)
    gated = (mx.sigmoid(z.astype(mx.float32)) * normed.astype(mx.float32)).astype(out.dtype)
    return c.qmm(gated.reshape(B, T, -1), w.out)


def moe_stock(moe, experts, x, sort_min_routes=64):
    gates = mx.softmax(c.qmm(x, moe.router), axis=-1, precise=True)
    k = c.TOP_K
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    routed = switch_glu(experts, x, inds, sort_min_routes)
    routed = (routed * scores[..., None]).sum(axis=-2)
    shared = c.qmm(_swiglu(c.qmm(x, moe.sh_gate), c.qmm(x, moe.sh_up)), moe.sh_down)
    shared = mx.sigmoid(c.qmm(x, moe.sh_router)) * shared
    return routed + shared


def _gqmm(x, w, idx, sorted_):
    wq, s, b = w
    return mx.gather_qmm(
        x, wq, s, b, rhs_indices=idx, transpose=True, group_size=c.GROUP, bits=c.BITS,
        sorted_indices=sorted_,
    )


def switch_glu(experts, x, indices, sort_min_routes=64):
    x = mx.expand_dims(x, (-2, -3))
    if indices.size < sort_min_routes:
        up = _gqmm(x, experts.up, indices, False)
        gate = _gqmm(x, experts.gate, indices, False)
        out = _gqmm(_swiglu(gate, up), experts.down, indices, False)
        return out.squeeze(-2)
    shape = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv = mx.argsort(order)
    rows = x.reshape(-1, 1, x.shape[-1])
    sx = mx.take(rows, order // shape[-1], axis=0)
    sidx = mx.take(flat, order)
    up = _gqmm(sx, experts.up, sidx, True)
    gate = _gqmm(sx, experts.gate, sidx, True)
    out = _gqmm(_swiglu(gate, up), experts.down, sidx, True)
    out = mx.take(out, inv, axis=0)
    return out.reshape(*shape, *out.shape[1:]).squeeze(-2)


# --------------------------------------------------------------------------- tuned ops


@lru_cache(maxsize=None)
def _compiled_read(with_inject, summed=False):
    def f(x, norm, cat4, up):
        normed = grouped_norm(x, norm)
        both = normed @ cat4.T
        down = both[..., : c.HC_LOWRANK]
        mix = mx.sigmoid(nn.silu(down) @ up.T)
        mix = mix.reshape(*mix.shape[:-1], c.HC, c.HIDDEN)
        grouped = normed.reshape(*normed.shape[:-1], c.HC, c.HIDDEN)
        if summed:
            mixed = mx.sum(mix * grouped, axis=-2)
        else:
            mixed = mx.mean(mix * grouped, axis=-2)
        if not with_inject:
            return mixed
        return mixed, 2.0 * mx.sigmoid(both[..., c.HC_LOWRANK :])

    return mx.compile(f)


def hc_read_tuned(m, x, with_inject=True):
    out = _compiled_read(with_inject)(x, m.norm, m.cat4, m.up)
    return out if with_inject else (out, None)


def hc_read_summed(m, x, with_inject=True):
    """The read without the mean's 1/4: consumers carry it in their scales."""
    out = _compiled_read(with_inject, True)(x, m.norm, m.cat4, m.up)
    return out if with_inject else (out, None)


def _write_view(x, block, inject):
    g = mx.unflatten(x, -1, (c.HC, c.HIDDEN))
    return mx.flatten(g + block[..., None, :] * inject[..., :, None], -2, -1)


hc_write_tuned = mx.compile(_write_view, shapeless=True)


class RopeTable:
    """cos/sin for every position, computed once in the stock op order."""

    def __init__(self, max_pos=65536):
        cos, sin = rope_cos_sin_stock(0, max_pos)
        mx.eval(cos, sin)
        self.cos, self.sin = cos, sin

    def __call__(self, start, rows):
        return self.cos[start : start + rows], self.sin[start : start + rows]


@lru_cache(maxsize=None)
def _gate_epilogue(B, T):
    def f(out, gate):
        return out.transpose(0, 2, 1, 3).reshape(B, T, -1) * mx.sigmoid(gate)

    return mx.compile(f)


@lru_cache(maxsize=None)
def _qk_prep():
    def f(q, k, q_norm, k_norm, cos, sin):
        q = mx.fast.rms_norm(q, q_norm, c.EPS)
        k = mx.fast.rms_norm(k, k_norm, c.EPS)
        q = apply_partial_rope(q, cos, sin).transpose(0, 2, 1, 3)
        k = apply_partial_rope(k, cos, sin).transpose(0, 2, 1, 3)
        return q, k

    return mx.compile(f)


def attention_tuned(w, x, kv, rope, qkv_cat=False, summed=False):
    B, T, _ = x.shape
    start = kv.offset
    if qkv_cat:
        both = c.qmm(x, w.qkv_cat_q if summed else w.qkv_cat)
        qw = 2 * c.Q_HEADS * c.HEAD_DIM
        kw = c.KV_HEADS * c.HEAD_DIM
        q, k, v = mx.split(both, [qw, qw + kw], axis=-1)
        q = q.reshape(B, T, c.Q_HEADS, -1)
        k = k.reshape(B, T, c.KV_HEADS, -1)
        v = v.reshape(B, T, c.KV_HEADS, -1)
    else:
        q = c.qmm(x, w.q).reshape(B, T, c.Q_HEADS, -1)
        k = c.qmm(x, w.k).reshape(B, T, c.KV_HEADS, -1)
        v = c.qmm(x, w.v).reshape(B, T, c.KV_HEADS, -1)
    q, gate_heads = mx.split(q, 2, axis=-1)
    gate = gate_heads.reshape(B, T, -1)
    cos, sin = rope(start, T)
    q, k = _qk_prep()(q, k, w.q_norm, w.k_norm, cos, sin)
    v = v.transpose(0, 2, 1, 3)
    keys, values = kv.update(k, v)
    total = keys.shape[2]
    scale = c.HEAD_DIM**-0.5
    if T > 1:
        qpos = mx.arange(start, start + T)[:, None]
        tpos = mx.arange(0, total)[None, :]
        mask = (tpos <= qpos)[None, None]
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale, mask=mask)
    else:
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale)
    out = _gate_epilogue(B, T)(out, gate)
    return c.qmm(out, w.o)


@lru_cache(maxsize=None)
def _gdn_prep(B, T):
    def f(conv_input, conv_w, b, a, a_log, dt_bias):
        conv_out = nn.silu(mx.conv1d(conv_input, conv_w, groups=c.GDN_CONV_DIM))
        q, k, v = mx.split(conv_out, [c.GDN_KEY_WIDTH, 2 * c.GDN_KEY_WIDTH], axis=-1)
        q = q.reshape(B, T, c.GDN_K_HEADS, c.GDN_DK)
        k = k.reshape(B, T, c.GDN_K_HEADS, c.GDN_DK)
        v = v.reshape(B, T, c.GDN_V_HEADS, c.GDN_DV)
        q = mx.array(c.GDN_DK**-0.5, dtype=q.dtype) * l2norm(q)
        k = l2norm(k)
        beta = mx.sigmoid(b)
        g = mx.exp(-mx.exp(a_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
        return q, k, v, g, beta

    return mx.compile(f)


@lru_cache(maxsize=None)
def _gdn_post(B, T):
    def f(out, norm_w, z):
        normed = mx.fast.rms_norm(out, norm_w, c.EPS)
        gated = (mx.sigmoid(z.astype(mx.float32)) * normed.astype(mx.float32)).astype(out.dtype)
        return gated.reshape(B, T, -1)

    return mx.compile(f)


def gdn_tuned(w, x, caches, li, recurrence=None, fused_in_proj=True, summed=False):
    B, T, _ = x.shape
    if fused_in_proj:
        allp = c.qmm(x, w.in_cat_q if summed else w.in_cat)
        qkv, z, b, a = mx.split(
            allp,
            [c.GDN_CONV_DIM, c.GDN_CONV_DIM + c.GDN_VALUE_WIDTH,
             c.GDN_CONV_DIM + c.GDN_VALUE_WIDTH + c.GDN_V_HEADS],
            axis=-1,
        )
    else:
        qkv = c.qmm(x, w.qkv)
        z = c.qmm(x, w.z)
        b = c.qmm(x, w.b)
        a = c.qmm(x, w.a)
    z = z.reshape(B, T, c.GDN_V_HEADS, c.GDN_DV)
    conv_state = caches.conv[li]
    if conv_state is None:
        conv_state = mx.zeros((B, c.GDN_CONV - 1, c.GDN_CONV_DIM), x.dtype)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    caches.conv[li] = mx.contiguous(conv_input[:, -(c.GDN_CONV - 1) :])
    q, k, v, g, beta = _gdn_prep(B, T)(conv_input, w.conv, b, a, w.a_log, w.dt_bias)
    state = caches.state[li]
    if state is None:
        state = mx.zeros((B, c.GDN_V_HEADS, c.GDN_DV, c.GDN_DK), mx.float32)
    rec = recurrence or _gated_delta_kernel
    out, state = rec(q, k, v, g, beta, state)
    caches.state[li] = state
    return c.qmm(_gdn_post(B, T)(out, w.norm, z), w.out)


@lru_cache(maxsize=None)
def _router(k):
    def f(logits):
        gates = mx.softmax(logits, axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        return inds, scores / scores.sum(axis=-1, keepdims=True)

    return mx.compile(f)


def moe_tuned(moe, experts, x, sort_min_routes=64, cat=False, summed=False):
    if not cat:
        inds, scores = _router(c.TOP_K)(c.qmm(x, moe.router))
        routed = switch_glu(experts, x, inds, sort_min_routes)
        routed = (routed * scores[..., None]).sum(axis=-2)
        shared = c.qmm(_swiglu(c.qmm(x, moe.sh_gate), c.qmm(x, moe.sh_up)), moe.sh_down)
        shared = mx.sigmoid(c.qmm(x, moe.sh_router)) * shared
        return routed + shared
    allp = c.qmm(x, moe.cat_q if summed else moe.cat)
    logits, sg, su = mx.split(allp, [c.EXPERTS, c.EXPERTS + c.SHARED_WIDTH], axis=-1)
    inds, scores = _router(c.TOP_K)(logits)
    ex = experts
    if summed:
        ex = SimpleNamespace(gate=experts.gate_q, up=experts.up_q, down=experts.down)
    routed = switch_glu(ex, x, inds, sort_min_routes)
    routed = (routed * scores[..., None]).sum(axis=-2)
    shared = c.qmm(_swiglu(sg, su), moe.sh_down)
    shared = mx.sigmoid(c.qmm(x, moe.sh_router_q if summed else moe.sh_router)) * shared
    return routed + shared


# --------------------------------------------------------------------------- forward


def forward(trunk: Trunk, x_tokens: mx.array, caches: Caches, *, tuned=frozenset(),
            rope=None, sort_min_routes=64, recurrence=None, fused_in_proj=True,
            layers=c.LAYERS, head=True):
    """One trunk forward over ``x_tokens`` [B, T] token ids; returns logits or streams.

    ``tuned`` names the parts that take the tuned spelling: "hc", "attn",
    "gdn", "moe" (everything else stays stock). ``"all"`` means all four.
    """
    if "all" in tuned:
        tuned = frozenset(tuned) | {"hc", "attn", "gdn", "moe"}
    if "all+" in tuned:
        tuned = frozenset(tuned) | {"hc", "attn", "gdn", "moe", "qkv_cat", "moe_cat", "mean_fold"}
    summed = "mean_fold" in tuned
    B, T = x_tokens.shape
    embed = trunk.head.embed
    h = mx.dequantize(embed[0][x_tokens], embed[1][x_tokens], embed[2][x_tokens],
                      group_size=c.GROUP, bits=c.BITS).astype(trunk.dtype)
    streams = mx.tile(h, (1, 1, c.HC))
    read = hc_read_tuned if "hc" in tuned else hc_read_stock
    if summed:
        read = hc_read_summed
    write = hc_write_tuned if "hc" in tuned else hc_write_stock
    if "attn" in tuned and rope is None:
        raise ValueError("tuned attention needs a RopeTable")
    gi = ai = 0
    for i in range(layers):
        kind, w = trunk.layer_weights(i)
        mixed, inject = read(w.hc_attn, streams)
        if kind == "gdn":
            if "gdn" in tuned:
                out = gdn_tuned(w, mixed, caches, gi, recurrence, fused_in_proj, summed)
            else:
                out = gdn_stock(w, mixed, caches, gi, recurrence)
            gi += 1
        else:
            if "attn" in tuned:
                out = attention_tuned(w, mixed, caches.kv[ai], rope,
                                      "qkv_cat" in tuned, summed)
            else:
                out = attention_stock(w, mixed, caches.kv[ai])
            ai += 1
        streams = write(streams, out, inject)
        mixed, inject = read(w.hc_mlp, streams)
        if "moe" in tuned:
            out = moe_tuned(w.moe, trunk.experts, mixed, sort_min_routes,
                            "moe_cat" in tuned, summed)
        else:
            out = moe_stock(w.moe, trunk.experts, mixed, sort_min_routes)
        streams = write(streams, out, inject)
    if not head:
        return streams
    final, _ = read(trunk.head.mixer, streams[:, -1:], with_inject=False)
    return c.qmm(final, trunk.head.lm_head_q if summed else trunk.head.lm_head)


VIEW_PRIMITIVES = {
    "Broadcast", "Reshape", "Slice", "Transpose", "AsStrided", "ExpandDims", "Squeeze",
    "Flatten", "Unflatten", "StopGradient", "Split", "Depends", "Load",
}


def count_kernels(outputs) -> dict:
    """Primitive nodes in the graph of ``outputs`` (from mx.export_to_dot).

    ``launch_nodes`` leaves out primitives that are usually views (reshape,
    slice, transpose, broadcast, split); a view MLX must make contiguous still
    costs a copy kernel that this count misses, so it is a lower bound on the
    dispatches. A compiled function counts as one node.
    """
    import os
    import re
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".dot", delete=False) as f:
        path = f.name
    try:
        outs = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
        mx.export_to_dot(path, *outs)
        text = open(path).read()
    finally:
        os.unlink(path)
    labels = re.findall(r'label ="([^"]+)", shape=rectangle', text)
    names = [lab.split(" ")[0] for lab in labels]
    launches = [n for n in names if n not in VIEW_PRIMITIVES]
    from collections import Counter

    top = Counter(launches).most_common(12)
    return {"nodes": len(names), "launch_nodes": len(launches), "top": top}


def tokens(batch, rows, seed=0):
    return mx.random.randint(0, c.VOCAB, (batch, rows), key=mx.random.key(seed))


__all__ = [
    "Trunk", "Caches", "forward", "count_kernels", "tokens", "RopeTable",
    "KVConcat", "KVStep", "math",
]
