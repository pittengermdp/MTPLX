#!/usr/bin/env python3
"""Regenerate the chain-rejection golden the port's speculative round uses.

    PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
    PYTHONPATH=$PWD "$PY" rust/tools/parity/chain_golden.py

The two functions are the whole of a chain round's arithmetic:
`acceptance_probability` prices keeping a drafted token and
`residual_distribution` is where the replacement comes from. They come from
`mtplx.sampling`, the same pair `block_draft/chain.py::accept_chain` calls, so
what is recorded here is what the served lane does.

`accept_chain` itself consumes a numpy Generator, and the port draws from its
own stream, so no token sequence can be compared across the two runtimes. What
is compared is the decision given a coin, and the emitted marginal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from mtplx.sampling import SparseDistribution, acceptance_probability, residual_distribution

HERE = Path(__file__).resolve().parent
OUT = HERE / "chain-golden.json"
VOCAB = 64
CASES = 400


def spread(rng: np.random.Generator, size: int) -> np.ndarray:
    """A probability vector over `size` ids, from flat to very peaked."""
    alpha = float(10.0 ** rng.uniform(-1.2, 1.4))
    return rng.dirichlet(np.full(size, alpha))


def support(rng: np.random.Generator, ids: np.ndarray, probs: np.ndarray) -> SparseDistribution:
    return SparseDistribution(ids, probs, VOCAB)


def build() -> dict:
    rng = np.random.default_rng(20261219)
    cases = []

    def record(p_ids: np.ndarray, p_raw: np.ndarray, q_ids: np.ndarray, q_raw: np.ndarray) -> None:
        p = support(rng, p_ids, p_raw)
        q = support(rng, q_ids, q_raw)
        # Probe the four regions a round can land in: an id both offers, one
        # only the target offers, one only the draft offers, and one neither.
        shared = np.intersect1d(p.token_ids, q.token_ids)
        only_p = np.setdiff1d(p.token_ids, q.token_ids)
        only_q = np.setdiff1d(q.token_ids, p.token_ids)
        neither = np.setdiff1d(np.arange(VOCAB), np.union1d(p.token_ids, q.token_ids))
        probes = [int(x[rng.integers(x.size)]) for x in (shared, only_p, only_q, neither) if x.size]
        probes = sorted(set(probes) | {int(p.token_ids[0]), int(q.token_ids[0])})
        residual = residual_distribution(p, q)
        cases.append(
            {
                "p_ids": [int(i) for i in p.token_ids],
                "p_probs": [float(x) for x in p.probs],
                "q_ids": [int(i) for i in q.token_ids],
                "q_probs": [float(x) for x in q.probs],
                "probes": probes,
                "accepts": [float(acceptance_probability(p, q, t)) for t in probes],
                "residual_ids": [int(i) for i in residual.token_ids],
                "residual_probs": [float(x) for x in residual.probs],
            }
        )

    for _ in range(CASES):
        # Both rows over one union of ids, with q a perturbation of p. Disjoint
        # supports make `max(p - q, 0)` equal p and every ratio 0 or 1, which is
        # the easy half; the interesting half is a shared id whose ratio lands
        # strictly between, where a wrong residual or a wrong clamp survives.
        union = np.sort(rng.choice(VOCAB, size=int(rng.integers(3, 13)), replace=False))
        alpha = float(10.0 ** rng.uniform(-1.2, 1.4))
        base = rng.dirichlet(np.full(union.size, alpha))
        p_take = rng.random(union.size) < 0.85
        q_take = rng.random(union.size) < 0.85
        p_take[0] = q_take[0] = True  # SparseDistribution refuses an empty row
        scale = 10.0 ** rng.uniform(-0.8, 0.8, size=union.size)
        record(
            union[p_take],
            base[p_take] * rng.uniform(0.2, 5.0, size=int(p_take.sum())),
            union[q_take],
            base[q_take] * scale[q_take],
        )

    # The shapes a round actually meets at the ends of the range.
    one = np.array([7])
    record(one, np.array([1.0]), np.array([7]), np.array([1.0]))  # q == p: no residual
    record(one, np.array([1.0]), np.array([8]), np.array([1.0]))  # disjoint one-hots
    record(np.array([7, 8]), np.array([0.5, 0.5]), one, np.array([1.0]))
    record(one, np.array([1.0]), np.array([7, 8]), np.array([0.9, 0.1]))
    record(np.arange(20), np.full(20, 1.0), np.arange(20)[::2], np.full(10, 1.0))
    return {
        "law": "mtplx.sampling.acceptance_probability + residual_distribution",
        "vocab": VOCAB,
        "cases": cases,
    }


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    intermediate = sum(1 for c in data["cases"] for a in c["accepts"] if 0.0 < a < 1.0)
    fallbacks = sum(
        1
        for c in data["cases"]
        if c["residual_ids"] == c["p_ids"]
        and all(
            abs(a - b) < 1e-15
            for a, b in zip(c["residual_probs"], c["p_probs"])
        )
    )
    clipped = sum(1 for c in data["cases"] if len(c["residual_ids"]) < len(c["p_ids"]))
    print(
        f"{OUT}: {len(data['cases'])} cases; accept ratios strictly between 0 and 1: "
        f"{intermediate}; residual clipped: {clipped}; residual == p: {fallbacks}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
