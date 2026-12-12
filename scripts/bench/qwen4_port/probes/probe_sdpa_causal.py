"""Causal SDPA spellings at prefill and verify widths, as the Rust port and the
Python fork write them.

- `mask_array`: the port's spelling (attention.rs): a boolean `tpos <= qpos`
  array, broadcast over batch and heads.
- `causal`: `mask="causal"`, lower-right aligned, which is what Python passes.
- `causal_pad16`: Python's `_sdpa_causal_maybe_pad16` on NAX Macs: q left-padded
  with zero rows to 16, `mask="causal"`, then the live rows sliced back.

For each (query rows, offset) the probe times all three and compares their bits.
Usage: probe_sdpa_causal.py [dtype]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx
import common as c

dt = getattr(mx, sys.argv[1] if len(sys.argv) > 1 else "bfloat16")
SCALE = c.HEAD_DIM ** -0.5
ROUNDS = 9
CASES = [(3, 1021), (3, 2045), (8, 1016), (8, 2040), (8, 8184), (2048, 0), (2048, 2048),
         (2048, 8192), (4096, 0)]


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


def mask_array(rows, total):
    start = total - rows
    qpos = mx.arange(start, start + rows)[:, None]
    tpos = mx.arange(0, total)[None, :]
    return (tpos <= qpos)[None, None]


def pad16(q, k, v):
    s = q.shape[2]
    if s >= 16:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask="causal")
    qp = mx.pad(q, [(0, 0), (0, 0), (16 - s, 0), (0, 0)])
    return mx.fast.scaled_dot_product_attention(qp, k, v, scale=SCALE, mask="causal")[:, :, 16 - s :, :]


print("device", mx.device_info().get("architecture"), dt, c.engine_note())
for rows, offset in CASES:
    total = offset + rows
    q = c.normal((1, c.Q_HEADS, rows, c.HEAD_DIM), dt)
    k = c.normal((1, c.KV_HEADS, total, c.HEAD_DIM), dt)
    v = c.normal((1, c.KV_HEADS, total, c.HEAD_DIM), dt)
    m = mask_array(rows, total)
    mx.eval(q, k, v, m)
    spell = {
        "mask_array": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask=m),
        "causal": lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask="causal"),
    }
    if rows < 16:
        spell["causal_pad16"] = lambda: pad16(q, k, v)
    per = 10 if rows < 16 else 1
    ref = spell["mask_array"]()
    mx.eval(ref)
    parts = []
    for name, f in spell.items():
        out = f()
        d = c.diff_stats(ref, out)
        tmin, tp25 = time_us(lambda f=f: [f() for _ in range(per)], per)
        parts.append(f"{name} {tmin:8.1f}/{tp25:8.1f}us eq_mask={d['bit_identical']} rms_rel={d['rms_rel']:.2g}")
    print(f"rows={rows:5d} offset={offset:5d} | " + " | ".join(parts))
