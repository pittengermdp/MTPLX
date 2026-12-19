#!/usr/bin/env python3
"""Regenerate the sampled-distribution golden the port's sampler is checked against.

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    PYTHONPATH=$PWD "$PY" rust/tools/parity/sampler_golden.py

The law is the served one: `mtplx.sampling.softmax` over the whole row, then
`apply_top_p_top_k` (top-p on that mass, then top-k, renormalised over the
survivors), which is what `sparse_distribution_from_mlx_logits` documents as
"exact sparse distribution for top-p then top-k sampling" and what
`mtplx/block_draft/chain.py`'s `target_rows` builds the chain's `p` from.

Rows are written as float32 values, the width the model gives the sampler, and
the golden stores the surviving ids exactly and their probabilities to fifteen
significant digits: the port's f64 `exp` may differ from numpy's by an ulp, so
ids are the assertion and the mass is compared with a tolerance.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

from mtplx.sampling import apply_top_p_top_k, softmax

HERE = Path(__file__).resolve().parent
OUT = HERE / "sampler-golden.json"
MASKED = -1e30


def as_f32(values: list[float]) -> list[float]:
    """The row the port actually reads: float32, back as exact decimals."""
    return [float(x) for x in np.asarray(values, dtype=np.float32)]


def rows() -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    rng = np.random.default_rng(20261219)
    out["wide_flat_8"] = [0.0] * 8
    out["normal_8"] = list(rng.standard_normal(8))
    out["normal_64"] = list(rng.standard_normal(64))
    out["peaked"] = [12.0, 11.5, 3.0] + [-4.0] * 61
    out["tie_at_cutoff"] = [5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0]
    out["tie_across_top_p"] = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    # A masked logit is a probability of zero; -1e30 reaches it exactly in
    # float64 after the shift, and unlike -inf it survives JSON.
    out["masked"] = [MASKED, 4.0, MASKED, 3.0, 2.0, MASKED]
    out["all_masked_but_one"] = [MASKED] * 7 + [1.5]
    # A long tail: the top-k cut lands where the nucleus cut does not, which is
    # the case the port's old k-first normalisation got wrong.
    tail = np.sort(rng.lognormal(0.0, 1.4, 1000))[::-1] / 4.0
    out["tail_1000"] = [float(x) for x in tail]
    out["uniform_1000"] = [1.0] * 1000
    out["normal_4096"] = list(rng.standard_normal(4096))
    return out


PARAMS = [
    ("t1_k0_p1", 1.0, 1.0, 0),
    ("t07_k0_p095", 0.7, 0.95, 0),
    ("t1_k20_p095", 1.0, 0.95, 20),
    ("t07_k20_p095", 0.7, 0.95, 20),
    ("t07_k5_p05", 0.7, 0.5, 5),
    ("t07_k4_p1", 0.7, 1.0, 4),
    ("t3_k20_p095", 3.0, 0.95, 20),
    ("t03_k20_p095", 0.3, 0.95, 20),
    ("t1_k1_p095", 1.0, 0.95, 1),
    ("t1_k100000_p095", 1.0, 0.95, 100_000),
    ("t1_k0_p0001", 1.0, 0.001, 0),
    ("t1_k3_p001", 1.0, 0.01, 3),
    ("t1_k0_p09999", 1.0, 0.9999, 0),
]


def build() -> dict:
    cases = []
    for name, values in rows().items():
        row = np.asarray(as_f32(values), dtype=np.float32)
        for pname, temperature_want, top_p_want, top_k in PARAMS:
            # The port's SamplingParams holds both as float32, so the golden
            # pins the law against the numbers the port will actually read
            # rather than a width its request layer does not have.
            temperature = float(np.float32(temperature_want))
            top_p = float(np.float32(top_p_want))
            probs = softmax(row, temperature=temperature)
            kept = apply_top_p_top_k(probs, top_p=top_p, top_k=top_k)
            ids = [int(i) for i in np.flatnonzero(kept > 0)]
            if not ids:
                # The reference's own fallback: a row with no mass is the argmax.
                ids = [int(np.argmax(probs))]
                kept = np.zeros_like(kept)
                kept[ids[0]] = 1.0
            cases.append(
                {
                    "name": f"{name}/{pname}",
                    "logits": [float(x) for x in row],
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "ids": ids,
                    "probs": [float(kept[i]) for i in ids],
                }
            )
    return {
        "law": "mtplx.sampling.softmax + apply_top_p_top_k",
        "cases": cases,
    }


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    widths = {len(c["ids"]) for c in data["cases"]}
    print(f"{OUT}: {len(data['cases'])} cases, support sizes {min(widths)}..{max(widths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
