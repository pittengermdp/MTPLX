"""PLE n-gram rows: reading 16 rows a token from the 12.8 GB memory-mapped table.

The pack's ``ngram-table.safetensors`` holds 160M rows of 128 4-bit values
(group 32): 64 bytes of packed weights plus 8 bytes of scales and 8 of
biases per row, in three separate tensors. Each token needs 16 rows (two
n-gram orders x 8 heads) at hashed, effectively random row ids, so a cold
token touches up to 48 random 16 KiB pages.

Measured here on the real file, read only, through numpy memmap (as a Rust
memmap2 reader would see it):
  * cold rows: random row ids never read before (page faults to SSD, unless
    the production engine already has them resident)
  * warm rows: the same ids again (page cache)
  * prefetched: madvise(WILLNEED) on the next token's 48 pages issued one
    token ahead, then the read (what overlapping the gather with the
    previous layer's GPU work can hide)
and, for a prefill chunk of --chunk-tokens tokens (fresh random rows each):
  * serial: one token's 16 rows after another, as a decode loop would
  * madvise_all: WILLNEED on every page of the chunk first, then the gather
  * pread_threads: the rows read with os.pread from a thread pool (the GIL is
    released in the syscall, so the page faults overlap), as a Rust reader
    with a few threads would
and the GPU side: dequantizing 16 rows into one bf16 [16, 128] block, timed
inside a chain of 64 so the eval round trip does not dominate.
Nothing is written to the file and nothing large is loaded.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

ROWS_PER_TOKEN = 16


def open_table(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    base = 8 + n
    fd = os.open(path, os.O_RDONLY)
    size = os.fstat(fd).st_size
    mm = mmap.mmap(fd, size, prot=mmap.PROT_READ)
    os.close(fd)
    views = {}
    for name in ("ngram.weight", "ngram.scales", "ngram.biases"):
        meta = header[name]
        start, end = meta["data_offsets"]
        dt = {"U32": np.uint32, "BF16": np.uint16}[meta["dtype"]]
        arr = np.frombuffer(mm, dtype=dt, count=(end - start) // np.dtype(dt).itemsize,
                            offset=base + start).reshape(meta["shape"])
        views[name] = (arr, base + start, (end - start) // meta["shape"][0])
    return mm, views, header


def page_ranges(views, rows):
    out = []
    for arr, off, row_bytes in views.values():
        for r in rows:
            out.append(off + int(r) * row_bytes)
    return out


def advise(mm, offsets, page=16384):
    for o in offsets:
        start = (o // page) * page
        mm.madvise(mmap.MADV_WILLNEED, start, page)


def gather(views, rows):
    w = views["ngram.weight"][0][rows]
    s = views["ngram.scales"][0][rows]
    b = views["ngram.biases"][0][rows]
    return w, s, b


def main() -> None:
    p = c.parser(__doc__.split("\n")[0])
    p.add_argument("--tokens", type=int, default=400)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--chunk-tokens", type=int, default=512)
    p.add_argument("--threads", default="8,32")
    args = p.parse_args()
    res = c.Results("ple-io", args)
    path = Path(args.pack) / "ngram-table.safetensors"
    mm, views, header = open_table(path)
    n_rows = int(header["__metadata__"]["rows"])
    res.meta["table_rows"] = n_rows
    res.meta["file_gib"] = round(path.stat().st_size / 2**30, 2)
    rng = np.random.default_rng(args.seed)

    def run(kind):
        ids = rng.integers(0, n_rows, size=(args.tokens, ROWS_PER_TOKEN))
        ids.sort(axis=1)
        if kind == "warm":
            for t in range(args.tokens):
                gather(views, ids[t])
        times = []
        for t in range(args.tokens):
            if kind == "prefetched" and t + 1 < args.tokens:
                pass
            t0 = time.perf_counter()
            if kind == "prefetched" and t == 0:
                advise(mm, page_ranges(views, ids[0]))
            w, s, b = gather(views, ids[t])
            _ = int(w[0, 0]) + int(s[0, 0]) + int(b[0, 0])
            times.append((time.perf_counter() - t0) * 1e6)
            if kind == "prefetched" and t + 1 < args.tokens:
                advise(mm, page_ranges(views, ids[t + 1]))
                time.sleep(0.004)  # stands in for layer 0's GPU work before layer 1 reads
        times.sort()
        return {
            "p50_us": round(times[len(times) // 2], 1),
            "p90_us": round(times[int(0.9 * len(times))], 1),
            "p99_us": round(times[int(0.99 * len(times))], 1),
            "max_us": round(times[-1], 1),
        }

    for kind in ["cold", "warm", "prefetched"]:
        res.add(op="ple_rows_cpu", kind=kind, tokens=args.tokens, rows_per_token=ROWS_PER_TOKEN, **run(kind))

    # prefill chunk: every row of --chunk-tokens tokens, fresh ids per method
    fd = os.open(path, os.O_RDONLY)
    pieces = list(views.values())

    def read_rows(rows):
        for r in rows:
            for _, off, row_bytes in pieces:
                os.pread(fd, row_bytes, off + int(r) * row_bytes)

    def chunk(method):
        ids = rng.integers(0, n_rows, size=(args.chunk_tokens, ROWS_PER_TOKEN))
        ids.sort(axis=1)
        t0 = time.perf_counter()
        if method == "serial":
            for t in range(args.chunk_tokens):
                w, s, b = gather(views, ids[t])
                _ = int(w[0, 0]) + int(s[0, 0]) + int(b[0, 0])
        elif method == "madvise_all":
            advise(mm, page_ranges(views, ids.reshape(-1)))
            w, s, b = gather(views, ids.reshape(-1))
            _ = int(w.sum()) + int(s.sum()) + int(b.sum())
        else:
            n = int(method.split("_")[-1])
            flat = ids.reshape(-1)
            parts = np.array_split(flat, n * 4)
            with ThreadPoolExecutor(max_workers=n) as ex:
                list(ex.map(read_rows, parts))
        ms = (time.perf_counter() - t0) * 1e3
        return {"ms": round(ms, 1), "us_per_token": round(ms * 1e3 / args.chunk_tokens, 1)}

    methods = ["serial", "madvise_all"] + [f"pread_threads_{n}" for n in args.threads.split(",")]
    for m in methods:
        res.add(op="ple_rows_chunk", method=m, tokens=args.chunk_tokens,
                rows=args.chunk_tokens * ROWS_PER_TOKEN, **chunk(m))
    os.close(fd)

    # GPU side: dequantize 16 rows, 64 independent blocks per eval
    blocks = []
    for _ in range(64):
        ids = rng.integers(0, n_rows, size=(ROWS_PER_TOKEN,))
        w, s, b = gather(views, ids)
        blocks.append((mx.array(w), mx.array(s).view(mx.bfloat16), mx.array(b).view(mx.bfloat16)))
    mx.eval(blocks)

    def build():
        return [mx.dequantize(wq, sc, bi, group_size=32, bits=4) for wq, sc, bi in blocks]

    res.add(op="ple_dequant_gpu", rows=ROWS_PER_TOKEN, blocks_per_eval=64,
            timing=c.bench(build, iters=args.iters, warmup=args.warmup, per=64))
    res.save()
    del views, blocks
    try:
        mm.close()
    except BufferError:
        pass  # numpy views still alive; the map closes at exit


if __name__ == "__main__":
    main()
