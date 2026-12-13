"""Host cost of Python's replay-engine hooks per MLX command buffer, with no model loaded.

    python hook_cost.py on|off [n]

Each `mx.eval` of one tiny op commits one command buffer. With `on`, the process first
builds the engine (`mtplx.engine.runtime.engine()`), which installs the encoder and commit
hooks for the life of the process (`executor.mm:478`); with `off` it never does. Prints the
median wall time per eval over blocks of `n` evals.

Run with the runtime venv's Python and production's overlay on `PYTHONPATH`, one process per
mode, alternating (2026-12-13, MP-M5: off 141.7 and 147.9 µs, on 148.6 and 150.8 µs).
"""
import json
import statistics
import sys
import time

import mlx.core as mx

mode = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
if mode == "on":
    from mtplx.engine import runtime
    runtime.engine()
x = mx.zeros((256,), dtype=mx.float16)
mx.eval(x)
for _ in range(500):  # warm the pipeline cache
    x = x + 1
    mx.eval(x)
blocks = []
for _ in range(7):
    t = time.perf_counter()
    for _ in range(n):
        x = x + 1
        mx.eval(x)
    blocks.append((time.perf_counter() - t) / n * 1e6)
print(json.dumps({"mode": mode, "us_per_eval": round(statistics.median(blocks), 2),
                  "blocks": [round(b, 2) for b in blocks]}))
