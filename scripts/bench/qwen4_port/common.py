"""Shared helpers for the Qwen4-35B-A3B Rust-port micro-benchmarks.

Every benchmark here builds synthetic tensors of the real Qwen4-35B-A3B
shapes, runs one op or one layer on MLX (0.32.2, the release mlx-rs 0.34
builds), and reports GPU wall time per call plus, where a variant claims to
keep the numerics, whether its output bits equal the stock spelling's.

Timing method: a benchmark hands ``bench`` a function that builds a lazy
graph. The graph is built first, then only ``mx.eval`` is timed, so Python's
graph-building cost (which the Rust port does not pay the same way) stays out
of the number. Decode-width ops are timed as dependent chains of ``chain``
repetitions inside one graph (one eval), because a decode step is a serial
chain of small kernels and launch overhead is part of what a fusion saves.

Weights: random affine 8-bit, group 64 (``mx.quantize``), bf16 activations,
unless a benchmark says otherwise. Where a few real tensors matter for the
numerics (hyper-connection mixers, router, GDN constants) they are read
lazily from the pack named by ``--pack`` (only the tensors used are read).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import statistics
import subprocess
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import mlx.core as mx

# --- Qwen4-35B-A3B geometry (config.json text_config) -----------------------
HIDDEN = 2048
HC = 4
HC_WIDTH = HC * HIDDEN  # 8192
HC_LOWRANK = 256
LAYERS = 40
FULL_ATTN_EVERY = 4  # layers 3, 7, ..., 39
N_ATTN = LAYERS // FULL_ATTN_EVERY  # 10
N_GDN = LAYERS - N_ATTN  # 30
Q_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
ROPE_DIM = 64
GDN_K_HEADS = 16
GDN_V_HEADS = 32
GDN_DK = 128
GDN_DV = 128
GDN_CONV = 4
GDN_KEY_WIDTH = GDN_K_HEADS * GDN_DK  # 2048
GDN_VALUE_WIDTH = GDN_V_HEADS * GDN_DV  # 4096
GDN_CONV_DIM = 2 * GDN_KEY_WIDTH + GDN_VALUE_WIDTH  # 8192
EXPERTS = 256
TOP_K = 8
EXPERT_WIDTH = 512
SHARED_WIDTH = 512
VOCAB = 248320
BITS = 8
GROUP = 64
EPS = 1e-6

DEFAULT_PACK = os.path.expanduser(
    "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def host_tag() -> str:
    info = mx.device_info()
    name = str(info.get("device_name", "gpu")).replace("Apple ", "").replace(" ", "")
    return f"{socket.gethostname().split('.')[0]}-{name}"


def device_summary() -> dict:
    info = mx.device_info()
    return {
        "host": socket.gethostname(),
        "device": info.get("device_name"),
        "architecture": info.get("architecture"),
        "memory_gib": round(int(info.get("memory_size", 0)) / 2**30, 1),
        "max_recommended_working_set_gib": round(
            int(info.get("max_recommended_working_set_size", 0)) / 2**30, 1
        ),
        "mlx": mx.__version__,
        "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--pack", default=DEFAULT_PACK, help="Qwen4 pack for the few real tensors")
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--out", default=None, help="results JSON (default results/<host>-<name>.json)")
    p.add_argument("--quick", action="store_true", help="fewer shapes, for a smoke run")
    return p


def dtype_of(name: str) -> mx.Dtype:
    return {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}[name]


# --- tensors -----------------------------------------------------------------


def seed(n: int = 0) -> None:
    mx.random.seed(n)


def normal(shape: Sequence[int], dtype: mx.Dtype = mx.bfloat16, scale: float = 1.0) -> mx.array:
    x = mx.random.normal(tuple(shape), dtype=mx.float32) * scale
    return x.astype(dtype)


def qweight(
    out_dim: int,
    in_dim: int,
    *,
    dtype: mx.Dtype = mx.bfloat16,
    bits: int = BITS,
    group: int = GROUP,
    experts: int | None = None,
    scale: float = 0.02,
) -> tuple[mx.array, mx.array, mx.array]:
    """A random affine-quantized weight ``[experts?, out, in]`` as (w, scales, biases)."""
    shape = (out_dim, in_dim) if experts is None else (experts, out_dim, in_dim)
    w = normal(shape, dtype, scale)
    wq, s, b = mx.quantize(w, group_size=group, bits=bits)
    mx.eval(wq, s, b)
    del w
    return wq, s, b


def qmm(x: mx.array, w: tuple[mx.array, mx.array, mx.array], *, bits=BITS, group=GROUP) -> mx.array:
    wq, s, b = w
    return mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=group, bits=bits)


def nbytes(*arrays: mx.array) -> int:
    return sum(int(a.nbytes) for a in arrays)


class PackReader:
    """Lazy access to a few real tensors of the pack (MLX loads on eval)."""

    def __init__(self, pack: str):
        self.pack = Path(pack)
        self._index = None
        self._files: dict[str, dict] = {}

    def available(self) -> bool:
        return (self.pack / "model.safetensors.index.json").exists()

    def _weight_map(self) -> dict:
        if self._index is None:
            self._index = json.loads((self.pack / "model.safetensors.index.json").read_text())[
                "weight_map"
            ]
        return self._index

    def get(self, name: str) -> mx.array:
        full = name if name.startswith("language_model.") else f"language_model.model.{name}"
        shard = self._weight_map()[full]
        if shard not in self._files:
            self._files[shard] = mx.load(str(self.pack / shard))
        arr = self._files[shard][full]
        mx.eval(arr)
        return arr


# --- timing -------------------------------------------------------------------


def bench(
    build: Callable[[], object],
    *,
    iters: int = 15,
    warmup: int = 3,
    per: int = 1,
) -> dict:
    """Median/min microseconds of ``mx.eval(build())`` divided by ``per``.

    The graph is built outside the timed region; only evaluation is timed.
    """

    for _ in range(warmup):
        mx.eval(build())
    times = []
    for _ in range(iters):
        wait_for_quiet(QUIET_THRESHOLD, QUIET_MAX_WAIT_S)
        gpu_warm()
        out = build()
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1e6 / per)
        del out
    times.sort()
    return {
        "min_us": round(times[0], 2),
        "p25_us": round(times[len(times) // 4], 2),
        "median_us": round(statistics.median(times), 2),
    }


def gpu_utilization() -> int | None:
    """macOS IOAccelerator 'Device Utilization %' (all processes), or None."""
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
    except Exception:  # noqa: BLE001 - diagnostics only
        return None
    key = '"Device Utilization %"='
    at = out.find(key)
    if at < 0:
        return None
    digits = ""
    for ch in out[at + len(key) :]:
        if not ch.isdigit():
            break
        digits += ch
    return int(digits) if digits else None


#: Rounds of an interleaved benchmark start once the GPU reads at most this busy
#: (other processes included), waiting at most QUIET_MAX_WAIT_S.
QUIET_THRESHOLD = int(os.environ.get("BENCH_QUIET_THRESHOLD", "40"))
QUIET_MAX_WAIT_S = float(os.environ.get("BENCH_QUIET_MAX_WAIT_S", "3"))


#: Timing protocol version, recorded in every results file.
#: v1: the first variant of each round ran right after the quiet check, at whatever
#:     clock the GPU had dropped to while idle (it inflated that variant on MP-M5).
#: v2: a fixed GPU burst after the quiet check, and the variant order rotates per round.
TIMING_PROTOCOL = "v2"
_WARM: list[mx.array] = []


def gpu_warm(ms: float = 6.0) -> None:
    """Run a short matmul burst so the GPU is at speed before a timed eval.

    Apple GPUs lower their clock within tens of milliseconds of idling, and the
    quiet check leaves the GPU idle for about that long.
    """

    if not _WARM:
        _WARM.append(mx.random.normal((2048, 2048)).astype(mx.bfloat16))
        mx.eval(_WARM[0])
    a = _WARM[0]
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < ms:
        mx.eval(mx.sum(a @ a))


def wait_for_quiet(threshold: int = 30, max_wait_s: float = 60.0) -> int | None:
    """Wait (bounded) until other processes leave the GPU mostly idle."""
    deadline = time.time() + max_wait_s
    util = gpu_utilization()
    while util is not None and util > threshold and time.time() < deadline:
        time.sleep(0.2)
        util = gpu_utilization()
    return util


def bench_interleaved(
    builds: dict[str, Callable[[], object]],
    *,
    iters: int = 15,
    warmup: int = 3,
    per: int | dict[str, int] = 1,
) -> dict[str, dict]:
    """Time several variants round-robin so background GPU load hits all alike.

    Reports min, 25th percentile and median microseconds per ``per``. Under a
    shared GPU the low quantiles are the better estimate of the kernel cost.
    """

    for _ in range(warmup):
        for b in builds.values():
            mx.eval(b())
    times: dict[str, list[float]] = {k: [] for k in builds}
    utils = []
    names = list(builds)
    for i in range(iters):
        utils.append(wait_for_quiet(QUIET_THRESHOLD, QUIET_MAX_WAIT_S))
        gpu_warm()
        # Rotate which variant goes first, so no variant always follows the warm-up gap.
        for name in names[i % len(names) :] + names[: i % len(names)]:
            b = builds[name]
            out = b()
            mx.synchronize()
            t0 = time.perf_counter()
            mx.eval(out)
            div = per[name] if isinstance(per, dict) else per
            times[name].append((time.perf_counter() - t0) * 1e6 / div)
            del out
    result = {}
    seen = [u for u in utils if u is not None]
    for name, ts in times.items():
        ts.sort()
        result[name] = {
            "min_us": round(ts[0], 2),
            "p25_us": round(ts[len(ts) // 4], 2),
            "median_us": round(statistics.median(ts), 2),
            "gpu_util_before_rounds": [min(seen), max(seen)] if seen else None,
        }
    return result


def bits_equal(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype in (mx.bfloat16, mx.float16):
        va, vb = a.view(mx.uint16), b.view(mx.uint16)
    elif a.dtype == mx.float32:
        va, vb = a.view(mx.uint32), b.view(mx.uint32)
    else:
        va, vb = a, b
    return bool(mx.array_equal(va, vb).item())


def diff_stats(ref: mx.array, other: mx.array) -> dict:
    r = ref.astype(mx.float32)
    o = other.astype(mx.float32)
    d = mx.abs(r - o)
    denom = mx.maximum(mx.abs(r), mx.array(1e-6))
    differing = mx.sum((r != o).astype(mx.int32)).item()
    return {
        "bit_identical": bits_equal(ref, other),
        "elements_differing": int(differing),
        "elements": int(ref.size),
        "max_abs": float(mx.max(d).item()),
        "max_rel": float(mx.max(d / denom).item()),
        "rms_rel": float(
            (mx.sqrt(mx.sum(d * d)) / mx.maximum(mx.sqrt(mx.sum(r * r)), mx.array(1e-12))).item()
        ),
    }


# --- output -------------------------------------------------------------------


class Results:
    def __init__(self, name: str, args: argparse.Namespace):
        self.name = name
        self.args = args
        self.rows: list[dict] = []
        self.meta = device_summary()
        self.meta["benchmark"] = name
        self.meta["dtype"] = getattr(args, "dtype", None)
        self.meta["engine_note"] = engine_note()
        self.meta["timing_protocol"] = TIMING_PROTOCOL

    def add(self, **row) -> None:
        self.rows.append(row)
        keys = [k for k in row if k not in ("timing",)]
        timing = row.get("timing") or {}
        head = " ".join(f"{k}={row[k]}" for k in keys)
        if timing:
            head += (
                f"  min={timing['min_us']}us p25={timing.get('p25_us')}us"
                f" median={timing['median_us']}us"
            )
        print(head, flush=True)

    def save(self) -> Path:
        out = Path(self.args.out) if self.args.out else RESULTS_DIR / f"{host_tag()}-{self.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"meta": self.meta, "rows": self.rows}, indent=1) + "\n")
        print(f"wrote {out}")
        return out


def engine_note() -> str:
    """Whether a production MTPLX engine shares the GPU (timings are then noisier)."""
    try:
        ps = subprocess.run(["ps", "-axo", "pcpu=,args="], capture_output=True, text=True, timeout=5)
    except Exception:  # noqa: BLE001 - diagnostics only
        return "unknown"
    lines = [ln.strip() for ln in ps.stdout.splitlines() if "mtplx.server.openai" in ln]
    if not lines:
        return "no engine running"
    return "; ".join(f"engine cpu {ln.split()[0]}%" for ln in lines)


def chain_list(fn: Callable[[mx.array], mx.array], x: mx.array, n: int) -> mx.array:
    for _ in range(n):
        x = fn(x)
    return x


def fmt_gbs(bytes_moved: int, us: float) -> float:
    return round(bytes_moved / (us * 1e-6) / 1e9, 1) if us > 0 else 0.0


def iter_rows(values: Iterable[int], quick: bool, quick_values: Iterable[int]) -> list[int]:
    return list(quick_values if quick else values)
