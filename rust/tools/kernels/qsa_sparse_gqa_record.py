"""Record Python's QSA sparse-GQA primitive on model-shaped inputs, and time it.

    PYTHONPATH=$PWD:<built extension dir> "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" \
        rust/tools/kernels/qsa_sparse_gqa_record.py [--out DIR] [--manifest FILE] [--time]

Runs from the repository root with the runtime venv's Python (MLX 0.32.2), and
needs ``mtplx_qsa_kernels`` built from ``native_extensions/qsa_kernels`` with
its GQA-8 (Qwen4-35B-A3B) specializations; the runtime venv's installed copy
carries only GQA 12. Build it outside the venv and put its directory on
``PYTHONPATH`` ahead of site-packages (see ``README.md`` here).

For each case it makes the inputs one prefill chunk of the attention gives the
kernel: a transposed Q ``[1, 16, S, 256]`` at the positions ``start..start+S``,
K and V as length-``T`` views of ``[1, 2, capacity, 256]`` cache buffers whose
rows past ``T`` hold large values the kernel must not read, and the eager
selector's ``flash_prefill`` blocks from random scores (``qwen4_exp``'s
expression: invisible blocks at ``-inf``, the ``1e-12 * block`` tie-break,
``argpartition`` for the 512 best, sorted, invalid slots zeroed). It runs
``mtplx.kernels.qsa_prefill_direct.qsa_prefill_direct`` (the lane Python's
attention calls) and writes ``<case>.safetensors`` with every input, the
partition ``top`` and the output, plus a manifest of their SHA-256s that the
Rust test checks (``cargo test -p mtplx-qwen4 qsa_sparse``).

``--time`` also times the primitive alone at each case (the native call on a
prepared selection buffer, evaluated synchronously), the figure the Rust
kernel's timing test is compared with.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

KV_HEADS = 2
HEAD_DIM = 256
TOP_K = 512
RATIO = 4
SCALE = 0.0625

# (name, dtype, query heads, rows, start). Prefill chunks of the port's
# 2,048-row schedule at the parity cases' lengths (4K, 8K, 22K), the first
# chunk past Python's 32,768-token crossover on MP-M2's FP16 pack, a chunk
# straddling the dense/sparse step (rows with fewer than 512 complete blocks),
# the 4K case's 13-row tail (T not a multiple of 4) and one decode-shaped row.
# Then the merged plan's widest forwards (Python's tail coalescing folds a
# body tail of up to 512 rows into the 2,048-row chunk before it): its
# narrowest, an odd 2,049 rows from 32,768 tokens of history, and its widest,
# 2,560 rows from 65,536. Seeds follow list order, so cases are only appended.
CASES = [
    ("bf16_s2048_t4096", "bfloat16", 16, 2048, 2048),
    ("bf16_s2048_t8192", "bfloat16", 16, 2048, 6144),
    ("bf16_s2048_t22528", "bfloat16", 16, 2048, 20480),
    ("fp16_s2048_t4096", "float16", 16, 2048, 2048),
    ("fp16_s2048_t22528", "float16", 16, 2048, 20480),
    ("fp16_s2048_t34816", "float16", 16, 2048, 32768),
    ("bf16_s2048_t3048_partial", "bfloat16", 16, 2048, 1000),
    ("bf16_s13_t4109_tail", "bfloat16", 16, 13, 4096),
    ("fp16_s1_t40001_row", "float16", 16, 1, 40000),
    ("bf16_s2049_t34817_merged", "bfloat16", 16, 2049, 32768),
    ("fp16_s2049_t34817_merged", "float16", 16, 2049, 32768),
    ("bf16_s2560_t68096_merged", "bfloat16", 16, 2560, 65536),
    ("fp16_s2560_t68096_merged", "float16", 16, 2560, 65536),
]


def fixture_dir() -> Path:
    """``$MTPLX_KERNEL_FIXTURES/qsa_sparse_gqa``, by default under the user's caches."""

    root = os.environ.get("MTPLX_KERNEL_FIXTURES")
    base = Path(root) if root else Path.home() / "Library/Caches/MTPLX/kernel-fixtures"
    return base / "qsa_sparse_gqa"


def _sha256(array: mx.array) -> str:
    mx.eval(array)
    return hashlib.sha256(memoryview(array).tobytes()).hexdigest()


def _inputs(dtype: mx.Dtype, heads: int, rows: int, start: int, seed: int):
    total = start + rows
    capacity = ((total + 255) // 256) * 256 + 256
    key = mx.random.key(seed)
    kq, kk, kv, ks = mx.random.split(key, 4)
    q_bshd = mx.random.normal((1, rows, heads, HEAD_DIM), key=kq).astype(dtype)
    k_buf = mx.random.normal((1, KV_HEADS, capacity, HEAD_DIM), key=kk)
    v_buf = mx.random.normal((1, KV_HEADS, capacity, HEAD_DIM), key=kv)
    # Rows past the logical length: large, so a read past kL shows.
    poison = mx.arange(capacity)[None, None, :, None] >= total
    k_buf = mx.where(poison, 1000.0, k_buf).astype(dtype)
    v_buf = mx.where(poison, -1000.0, v_buf).astype(dtype)
    nb_total = total // RATIO
    scores = mx.random.normal((rows, nb_total), key=ks)
    positions = mx.arange(start, total, dtype=mx.int32)[:, None]
    nb_q = (positions + 1) // RATIO
    blk = mx.arange(nb_total, dtype=mx.int32)[None, :]
    valid = blk < nb_q
    masked = mx.where(valid, scores, mx.array(-mx.inf, dtype=mx.float32))
    masked = masked - blk.astype(mx.float32) * 1e-12
    k_eff = min(TOP_K, nb_total)
    top = mx.argpartition(masked, kth=nb_total - k_eff, axis=-1)[:, nb_total - k_eff :]
    top = top.astype(mx.int32)
    # qwen4_exp's eager flash_prefill producer.
    block_ids = mx.sort(top, axis=-1)
    block_valid = mx.take_along_axis(valid, block_ids.astype(mx.int64), axis=-1)
    block_ids = mx.where(block_valid, block_ids, mx.array(0, dtype=mx.int32))
    mx.eval(q_bshd, k_buf, v_buf, top, block_ids, block_valid)
    return q_bshd, k_buf, v_buf, top, block_ids, block_valid, total, capacity


def _timing(fn, *, warmup: int = 3, reps: int = 30) -> dict[str, float]:
    for _ in range(warmup):
        mx.eval(fn())
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return {
        "median_ms": statistics.median(samples),
        "p10_ms": samples[len(samples) // 10],
        "p90_ms": samples[(len(samples) * 9) // 10],
        "reps": reps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=fixture_dir())
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("qsa_sparse_gqa.json"))
    parser.add_argument("--time", action="store_true", help="time the primitive at each case")
    parser.add_argument("--only", help="comma-separated case names")
    args = parser.parse_args()

    from mtplx.kernels import qsa_prefill_direct as lane

    ext = lane._EXT
    if ext is None:
        print(f"mtplx_qsa_kernels did not load: {lane._IMPORT_ERROR}", file=sys.stderr)
        return 2
    os.environ.setdefault("MTPLX_QSA_PREFILL_DIRECT", "1")
    if not lane.qsa_prefill_direct_ready():
        print("the direct lane is not ready (see the demotion log above)", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    manifest: dict = {
        "mlx": mx.__version__,
        "extension": {
            "module": str(Path(ext.__file__).parent),
            "built_against_mlx": str(getattr(ext, "BUILT_AGAINST_MLX", "")),
        },
        "device": str(mx.device_info().get("device_name", "")),
        "cases": {},
    }
    if args.manifest.exists():
        previous = json.loads(args.manifest.read_text())
        manifest["cases"].update(previous.get("cases", {}))
    for seed, (name, dtype_name, heads, rows, start) in enumerate(CASES, start=1):
        if only is not None and name not in only:
            continue
        dtype = getattr(mx, dtype_name)
        q_bshd, k_buf, v_buf, top, block_ids, block_valid, total, capacity = _inputs(
            dtype, heads, rows, start, seed
        )
        q = q_bshd.transpose(0, 2, 1, 3)
        keys = k_buf[:, :, :total, :]
        values = v_buf[:, :, :total, :]
        out = lane.qsa_prefill_direct(
            q,
            keys,
            values,
            block_ids,
            block_valid,
            pos_start=start,
            total_tokens=total,
            scale=SCALE,
        )
        selected = lane.qsa_prefill_direct_topk_buffer(block_ids, block_valid, pos_start=start)
        mx.eval(out, selected)
        tensors = {
            "q_bshd": q_bshd,
            "k_buf": k_buf,
            "v_buf": v_buf,
            "top": top,
            "selected": selected,
            "out": out,
        }
        mx.save_safetensors(
            str(args.out / f"{name}.safetensors"),
            tensors,
            metadata={"start": str(start), "total": str(total), "capacity": str(capacity)},
        )
        entry = {
            "dtype": dtype_name,
            "query_heads": heads,
            "rows": rows,
            "start": start,
            "total": total,
            "capacity": capacity,
            "seed": seed,
            "sha256": {key: _sha256(value) for key, value in tensors.items()},
        }
        if args.time:
            entry["python_timing"] = _timing(
                lambda: ext.qwen4_qsa_sparse_gqa_attention(
                    q, keys, values, selected, SCALE, start, key_tile=64, dimension_tile=64
                )
            )
        manifest["cases"][name] = entry
        timing = entry.get("python_timing")
        print(
            name,
            "out",
            entry["sha256"]["out"][:16],
            f"{timing['median_ms']:.3f} ms" if timing else "",
            flush=True,
        )
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {args.manifest} and {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
