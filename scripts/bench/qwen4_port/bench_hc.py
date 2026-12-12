"""Hyper-connection read and write: stock spelling against fused spellings.

The read (``GatedResidual.__call__`` stock path, as the Rust port spells it):
    normed = rms_norm(x as [.., 4, 2048]) * hc_norm
    mix    = sigmoid(up(silu(down(normed) / 4)))
    mixed  = mean(mix * normed, over the 4 streams)
    inject = 2 * sigmoid(block_inject(normed) / 4)
The write: ``streams + (block[.., None, :] * inject[.., :, None]).reshape(streams.shape)``.

Variants timed and bit-compared against the stock read/write:
  read.stock            eager ops, compiled silu (mlx.nn), as qwen4_exp / the Rust port
  read.compiled         the whole read under mx.compile (fixed shapes)
  read.concat           down and inject weights stacked into one [260, 8192] matmul
  read.fold4            the /4 folded into the down and inject weights (exact: power of 2)
  read.concat_fold4_compiled   all three
  read.q8               the three mixers as 8-bit g64 QuantizedLinear (numeric change)
  read.py_v3            mtplx.kernels.hyper_connection_v3 (2 launches, 8-bit, rows=1)
  read.py_v1            mtplx.kernels.hyper_connection.fused_hyper_read (1 launch, bf16)
  write.stock / write.view_compiled / write.py_v3 (mtplx.kernels.v3_hc_decode)
  step.*                81 reads + 80 writes as one dependent chain (one decode token)

Real mixer weights are read from the pack (layers 0-11, both mixers per layer),
so the chain rotates over 24 distinct weight sets (about 195 MB), larger than
the GPU's system-level cache, as a decode step is.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402


def load_mixers(reader: c.PackReader, n_sets: int, dtype: mx.Dtype):
    sets = []
    layer = 0
    while len(sets) < n_sets:
        for which in ("attn_hyper_connection", "mlp_hyper_connection"):
            base = f"layers.{layer}.{which}"
            if reader.available():
                m = SimpleNamespace(
                    norm=reader.get(f"{base}.hc_norm.weight").astype(dtype),
                    down=reader.get(f"{base}.input_mix_weight_down.weight").astype(dtype),
                    up=reader.get(f"{base}.input_mix_weight_up.weight").astype(dtype),
                    inject=reader.get(f"{base}.block_inject_weight.weight").astype(dtype),
                )
            else:
                m = SimpleNamespace(
                    norm=(1 + c.normal((c.HC_WIDTH,), dtype, 0.1)),
                    down=c.normal((c.HC_LOWRANK, c.HC_WIDTH), dtype, 0.01),
                    up=c.normal((c.HC_WIDTH, c.HC_LOWRANK), dtype, 0.05),
                    inject=c.normal((c.HC, c.HC_WIDTH), dtype, 0.01),
                )
            sets.append(m)
        layer += 1
    for m in sets:
        # Derived spellings, built once (load time in a real engine).
        m.cat = mx.concatenate([m.down, m.inject], axis=0)
        quarter = mx.array(0.25, dtype=dtype)
        m.down4 = m.down * quarter
        m.inject4 = m.inject * quarter
        m.cat4 = mx.concatenate([m.down4, m.inject4], axis=0)
        m.q_down = mx.quantize(m.down, group_size=64, bits=8)
        m.q_up = mx.quantize(m.up, group_size=64, bits=8)
        m.q_inject = mx.quantize(m.inject, group_size=64, bits=8)
        mx.eval(m.cat, m.down4, m.inject4, m.cat4, *m.q_down, *m.q_up, *m.q_inject)
    return sets[:n_sets]


def grouped_norm(x, w):
    shape = x.shape
    g = x.reshape(*shape[:-1], c.HC, c.HIDDEN)
    return mx.fast.rms_norm(g, None, c.EPS).reshape(shape) * w


def read_stock(m, x):
    normed = grouped_norm(x, m.norm)
    down = normed @ m.down.T
    mix = nn.silu(down / 4)
    mix = mx.sigmoid(mix @ m.up.T)
    mix = mix.reshape(*mix.shape[:-1], c.HC, c.HIDDEN)
    grouped = normed.reshape(*normed.shape[:-1], c.HC, c.HIDDEN)
    mixed = mx.mean(mix * grouped, axis=-2)
    logits = normed @ m.inject.T
    inject = 2.0 * mx.sigmoid(logits / 4)
    return mixed, inject


def read_concat(m, x):
    normed = grouped_norm(x, m.norm)
    both = normed @ m.cat.T
    down, logits = both[..., : c.HC_LOWRANK], both[..., c.HC_LOWRANK :]
    mix = nn.silu(down / 4)
    mix = mx.sigmoid(mix @ m.up.T)
    mix = mix.reshape(*mix.shape[:-1], c.HC, c.HIDDEN)
    grouped = normed.reshape(*normed.shape[:-1], c.HC, c.HIDDEN)
    mixed = mx.mean(mix * grouped, axis=-2)
    inject = 2.0 * mx.sigmoid(logits / 4)
    return mixed, inject


def read_fold4(m, x):
    normed = grouped_norm(x, m.norm)
    mix = nn.silu(normed @ m.down4.T)
    mix = mx.sigmoid(mix @ m.up.T)
    mix = mix.reshape(*mix.shape[:-1], c.HC, c.HIDDEN)
    grouped = normed.reshape(*normed.shape[:-1], c.HC, c.HIDDEN)
    mixed = mx.mean(mix * grouped, axis=-2)
    inject = 2.0 * mx.sigmoid(normed @ m.inject4.T)
    return mixed, inject


def read_concat_fold4(m, x):
    normed = grouped_norm(x, m.norm)
    both = normed @ m.cat4.T
    down, logits = both[..., : c.HC_LOWRANK], both[..., c.HC_LOWRANK :]
    mix = mx.sigmoid(nn.silu(down) @ m.up.T)
    mix = mix.reshape(*mix.shape[:-1], c.HC, c.HIDDEN)
    grouped = normed.reshape(*normed.shape[:-1], c.HC, c.HIDDEN)
    mixed = mx.mean(mix * grouped, axis=-2)
    inject = 2.0 * mx.sigmoid(logits)
    return mixed, inject


def read_q8(m, x):
    normed = grouped_norm(x, m.norm)
    down = c.qmm(normed, m.q_down)
    mix = nn.silu(down / 4)
    mix = mx.sigmoid(c.qmm(mix, m.q_up))
    mix = mix.reshape(*mix.shape[:-1], c.HC, c.HIDDEN)
    grouped = normed.reshape(*normed.shape[:-1], c.HC, c.HIDDEN)
    mixed = mx.mean(mix * grouped, axis=-2)
    inject = 2.0 * mx.sigmoid(c.qmm(normed, m.q_inject) / 4)
    return mixed, inject


def write_stock(x, block, inject):
    return x + (block[..., None, :] * inject[..., :, None]).reshape(*x.shape)


def _write_view(x, block, inject):
    g = mx.unflatten(x, -1, (c.HC, c.HIDDEN))
    return mx.flatten(g + block[..., None, :] * inject[..., :, None], -2, -1)


write_view_compiled = mx.compile(_write_view, shapeless=True)


def compiled_reads():
    cache = {}

    def get(kind):
        if kind not in cache:
            base = {"stock": read_stock, "concat_fold4": read_concat_fold4}[kind]

            def f(norm, down, up, inject, cat4, x):
                m = SimpleNamespace(norm=norm, down=down, up=up, inject=inject, cat4=cat4)
                return base(m, x)

            cache[kind] = mx.compile(f)
        return cache[kind]

    return get


def python_lanes():
    lanes = {}
    try:
        from mtplx.kernels import hyper_connection_v3 as v3

        lanes["py_v3"] = v3
    except Exception as e:  # noqa: BLE001
        print(f"py_v3 lane unavailable: {e}")
    try:
        from mtplx.kernels import hyper_connection as v1

        lanes["py_v1"] = v1
    except Exception as e:  # noqa: BLE001
        print(f"py_v1 lane unavailable: {e}")
    try:
        from mtplx.kernels import v3_hc_decode as hcw

        lanes["py_write"] = hcw
    except Exception as e:  # noqa: BLE001
        print(f"py_write lane unavailable: {e}")
    return lanes


def main() -> None:
    p = c.parser(__doc__.split("\n")[0])
    p.add_argument("--sets", type=int, default=24)
    p.add_argument("--no-python-lanes", action="store_true")
    args = p.parse_args()
    dtype = c.dtype_of(args.dtype)
    res = c.Results(f"hc-{args.dtype}", args)
    c.seed(0)
    reader = c.PackReader(args.pack)
    sets = load_mixers(reader, args.sets, dtype)
    res.meta["real_weights"] = reader.available()
    comp = compiled_reads()
    lanes = {} if args.no_python_lanes else python_lanes()
    if "py_v3" in lanes:
        for m in sets:
            ns = SimpleNamespace(
                input_mix_weight_down=SimpleNamespace(weight=m.down),
                input_mix_weight_up=SimpleNamespace(weight=m.up),
                block_inject_weight=SimpleNamespace(weight=m.inject),
            )
            try:
                m.v3pack = lanes["py_v3"].prepare_v3_pack(ns)
            except Exception as e:  # noqa: BLE001
                print(f"py_v3 pack failed: {e}")
                lanes.pop("py_v3", None)
                break

    readers = {
        "stock": read_stock,
        "concat": read_concat,
        "fold4": read_fold4,
        "concat_fold4": read_concat_fold4,
        "q8": read_q8,
        "compiled": lambda m, x: comp("stock")(m.norm, m.down, m.up, m.inject, m.cat4, x),
        "concat_fold4_compiled": lambda m, x: comp("concat_fold4")(
            m.norm, m.down, m.up, m.inject, m.cat4, x
        ),
    }
    if "py_v3" in lanes:
        v3 = lanes["py_v3"]

        def read_py_v3(m, x):
            if x.shape[0] != 1:
                raise ValueError("rows=1 only")
            mixed, inject = v3.fused_hyper_read_v3(
                x.reshape(-1), m.norm, m.v3pack, hc=c.HC, hidden=c.HIDDEN, lowrank=c.HC_LOWRANK
            )
            return mixed.reshape(1, c.HIDDEN), inject.reshape(1, c.HC)

        readers["py_v3"] = read_py_v3
    if "py_v1" in lanes:
        v1 = lanes["py_v1"]

        def read_py_v1(m, x):
            mixed, inject = v1.fused_hyper_read(
                x, m.norm, m.down, m.up, m.inject, hc=c.HC, hidden=c.HIDDEN
            )
            return mixed, inject

        readers["py_v1"] = read_py_v1

    writers = {"stock": write_stock, "view_compiled": write_view_compiled}
    if "py_write" in lanes:
        hcw = lanes["py_write"]
        if hcw.hc_decode_supported(c.HC, c.HIDDEN, dtype):
            writers["py_v3"] = lambda x, b, i: hcw.hc_residual_write(x, b, i)

    row_set = [1, 3, 8] if args.quick else [1, 2, 3, 4, 8, 16, 512, 2048]
    for rows in row_set:
        x0 = c.normal((rows, c.HC_WIDTH), dtype)
        ref = {}
        m0 = sets[0]
        ref_mixed, ref_inject = read_stock(m0, x0)
        mx.eval(ref_mixed, ref_inject)
        chain = 24 if rows <= 16 else 4
        for name, fn in readers.items():
            try:
                mixed, inject = fn(m0, x0)
                mx.eval(mixed, inject)
            except Exception as e:  # noqa: BLE001
                res.add(op="read", variant=name, rows=rows, error=str(e)[:160])
                continue
            dm = c.diff_stats(ref_mixed, mixed.astype(ref_mixed.dtype))
            di = c.diff_stats(ref_inject, inject.astype(ref_inject.dtype))

            def build(fn=fn, rows=rows, chain=chain):
                x = x0
                outs = []
                for i in range(chain):
                    mixed, inject = fn(sets[i % len(sets)], x)
                    # dependent chain: the next read sees this read's output
                    x = write_stock(x, mixed, inject)
                    outs.append(inject)
                return [x]

            t = c.bench(build, iters=args.iters, warmup=args.warmup, per=chain)
            res.add(
                op="read+stockwrite",
                variant=name,
                rows=rows,
                mixed_bits_equal=dm["bit_identical"],
                inject_bits_equal=di["bit_identical"],
                mixed_max_rel=round(dm["max_rel"], 5),
                mixed_rms_rel=dm["rms_rel"],
                mixed_differing=dm["elements_differing"],
                timing=t,
            )
            ref[name] = t
        # writes alone
        blk = c.normal((rows, c.HIDDEN), dtype)
        inj = (2 * mx.sigmoid(c.normal((rows, c.HC), dtype))).astype(dtype)
        ref_w = write_stock(x0, blk, inj)
        mx.eval(ref_w)
        for name, fn in writers.items():
            try:
                out = fn(x0, blk, inj)
                mx.eval(out)
            except Exception as e:  # noqa: BLE001
                res.add(op="write", variant=name, rows=rows, error=str(e)[:160])
                continue
            eq = c.bits_equal(ref_w, out)

            def buildw(fn=fn, chain=chain):
                x = x0
                for _ in range(chain):
                    x = fn(x, blk, inj)
                return [x]

            t = c.bench(buildw, iters=args.iters, warmup=args.warmup, per=chain)
            res.add(op="write", variant=name, rows=rows, bits_equal=eq, timing=t)

    # One decode token's worth: 81 reads (80 with inject + final mixer) and 80 writes.
    for rows in [1, 3]:
        x0 = c.normal((rows, c.HC_WIDTH), dtype)
        for rname, wname in [
            ("stock", "stock"),
            ("stock", "view_compiled"),
            ("concat_fold4_compiled", "view_compiled"),
            ("q8", "view_compiled"),
            ("py_v3", "py_v3"),
            ("py_v1", "py_v3"),
        ]:
            if rname not in readers or wname not in writers:
                continue
            rfn, wfn = readers[rname], writers[wname]

            def build_step(rfn=rfn, wfn=wfn):
                x = x0
                for i in range(80):
                    mixed, inject = rfn(sets[i % len(sets)], x)
                    x = wfn(x, mixed, inject)
                mixed, _ = rfn(sets[80 % len(sets)], x)
                return [mixed]

            try:
                mx.eval(build_step())
            except Exception as e:  # noqa: BLE001
                res.add(op="decode_token_hc", read=rname, write=wname, rows=rows, error=str(e)[:160])
                continue
            t = c.bench(build_step, iters=args.iters, warmup=args.warmup, per=1)
            res.add(op="decode_token_hc", read=rname, write=wname, rows=rows, timing=t)
    res.save()


if __name__ == "__main__":
    main()
