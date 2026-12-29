"""Production's 8-bit hyper-connection read v3 on seeded inputs, for the Rust port's tests.

Writes ``hc-v3-ref.json`` beside this script; ``cargo test -p mtplx-qwen4 hc_v3``
reads it. Nothing here loads a model. It needs the MTPLX runtime venv's MLX
0.32.2 on a Metal GPU:

    PYTHONPATH=<overlay or checkout> "<runtime-venv>/bin/python" rust/tools/parity/hc_v3_ref.py

The lane is ``mtplx/kernels/hyper_connection_v3.py``: ``prepare_v3_pack``
(``[down; inject]`` and ``up`` through ``mx.quantize``, 8 bits in groups of 64),
then ``fused_hyper_read_v3`` and ``fused_hyper_read_v3_pending``. The geometry
is Qwen4-35B-A3B's (4 streams of 2048, a 256-wide down projection), drawn with
MLX's seeded normal the way the Rust tests draw their arrays. Each output is
saved as exact float32 values (bfloat16 widens exactly); the pending case also
saves the written streams, which the first launch returns per threadgroup.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mtplx.kernels import hyper_connection_v3 as v3

HC = 4
HIDDEN = 2048
LOWRANK = 256


def bf16_normal(shape, seed: int) -> mx.array:
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


def floats(x: mx.array) -> list[float]:
    return np.array(x.astype(mx.float32)).reshape(-1).tolist()


def main() -> None:
    down = bf16_normal([LOWRANK, HC * HIDDEN], 11)
    inject = bf16_normal([HC, HC * HIDDEN], 12)
    up = bf16_normal([HC * HIDDEN, LOWRANK], 13)
    w1 = mx.concatenate([down, inject], axis=0)
    w1_q, w1_s, w1_b = mx.quantize(w1, group_size=64, bits=8)
    w2_q, w2_s, w2_b = mx.quantize(up, group_size=64, bits=8)
    pack = tuple(mx.contiguous(t) for t in (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b))
    mx.eval(*pack)

    x = bf16_normal([1, 1, HC * HIDDEN], 14)
    wn = bf16_normal([HC * HIDDEN], 15)
    block = bf16_normal([1, 1, HIDDEN], 16)
    inject_in = bf16_normal([1, 1, HC], 17)

    mixed, inject_out = v3.fused_hyper_read_v3(
        x.reshape(-1), wn, pack, hc=HC, hidden=HIDDEN, lowrank=LOWRANK
    )
    mx.eval(mixed, inject_out)
    mixed_p, inject_p, written = v3.fused_hyper_read_v3_pending(
        x.reshape(-1),
        wn,
        pack,
        block.reshape(-1),
        inject_in.reshape(-1),
        hc=HC,
        hidden=HIDDEN,
        lowrank=LOWRANK,
    )
    mx.eval(mixed_p, inject_p, written)

    doc = {
        "geometry": {"hc": HC, "hidden": HIDDEN, "lowrank": LOWRANK},
        "seeds": {"down": 11, "inject": 12, "up": 13, "x": 14, "wn": 15, "block": 16, "inject_in": 17},
        "read": {"mixed": floats(mixed), "inject": floats(inject_out)},
        "pending": {
            "mixed": floats(mixed_p),
            "inject": floats(inject_p),
            "written": floats(written),
        },
    }
    out = Path(__file__).with_name("hc-v3-ref.json")
    out.write_text(json.dumps(doc))
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
