"""Achievable GPU memory bandwidth and the dependent-launch latency floor.

* read:  ``mx.sum`` over a large bf16 buffer (bytes read / time)
* copy:  ``x + 1`` over a large bf16 buffer (bytes read + written / time)
* launch floor: a dependent chain of N tiny adds in one eval, per add

These two numbers bound a decode step: weight bytes / read bandwidth plus
dependent launches x launch floor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402


def main() -> None:
    args = c.parser(__doc__.split("\n")[0]).parse_args()
    res = c.Results("bandwidth", args)
    for gib in [0.5, 1, 2]:
        n = int(gib * 2**30) // 2
        x = mx.zeros((n,), dtype=mx.bfloat16) + 1
        mx.eval(x)
        t = c.bench(lambda: [mx.sum(x)],
                    iters=args.iters, warmup=args.warmup)
        res.add(op="read_sum", gib=gib, timing=t, gbs_min_time=c.fmt_gbs(n * 2, t["min_us"]),
                gbs_p25=c.fmt_gbs(n * 2, t["p25_us"]))
        t = c.bench(lambda: [x + 1], iters=args.iters, warmup=args.warmup)
        res.add(op="copy_add", gib=gib, timing=t, gbs_min_time=c.fmt_gbs(n * 4, t["min_us"]),
                gbs_p25=c.fmt_gbs(n * 4, t["p25_us"]))
        del x
    small = mx.zeros((2048,), dtype=mx.bfloat16)
    one = mx.ones((2048,), dtype=mx.bfloat16)
    for n in [100, 1000, 3000]:
        def chain(n=n):
            y = small
            for _ in range(n):
                y = y + one
            return [y]

        t = c.bench(chain, iters=args.iters, warmup=args.warmup, per=n)
        res.add(op="dependent_launch_floor", chain=n, timing=t)
    res.save()


if __name__ == "__main__":
    main()
