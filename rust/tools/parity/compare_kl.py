"""KL divergence and greedy agreement between two traced runs of the same cases.

The gate of a lane that changes rounding (class C): run ``mtplx-rs parity
--trace`` once on the stock arm and once on the lane's arm, then

    python compare_kl.py --stock rs-stock.json --candidate rs-lanes.json [--json-out kl.json]

Each step's trace holds the five best ids and logits and the row's logsumexp
(the port's traces and ``reference.py --trace``'s one-token traces), so the
five log-probabilities are exact.
The KL of a step is taken over a grouping of the vocabulary that both sides
know: the ids in both top fives, plus one bucket for the rest. A grouping can
only lower a KL divergence, so each figure is a lower bound of the full one,
and a close one where the top five hold nearly all the mass. Steps count while
both runs have fed the same tokens, through the first step where they pick
different ones (the same context, a different pick); after it the contexts
differ and the logits are no longer comparable.

Reported per case and over all cases: whether the tokens are identical, the
first divergence, the steps compared, the mean and largest KL (nats, stock
against candidate) and the top-1 agreement over those steps.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _logprobs(step: dict) -> dict[int, float] | None:
    lse = step.get("logsumexp")
    if lse is None:
        return None
    return {
        int(i): float(v) - float(lse)
        for i, v in zip(step["top_ids"], step["top_logits"])
    }


def _step_kl(p: dict[int, float], q: dict[int, float]) -> float:
    shared = [i for i in p if i in q]
    kl = 0.0
    p_rest, q_rest = 1.0, 1.0
    for i in shared:
        pi, qi = math.exp(p[i]), math.exp(q[i])
        kl += pi * (p[i] - q[i])
        p_rest -= pi
        q_rest -= qi
    p_rest, q_rest = max(p_rest, 0.0), max(q_rest, 0.0)
    if p_rest > 0.0:
        kl += p_rest * (math.log(p_rest) - math.log(max(q_rest, 1e-30)))
    return max(kl, 0.0)


def compare_case(stock: dict, cand: dict) -> dict:
    s_ids = stock.get("output_ids") or []
    c_ids = cand.get("output_ids") or []
    s_trace = stock.get("trace") or []
    c_trace = cand.get("trace") or []
    agreeing = 0
    while agreeing < min(len(s_ids), len(c_ids)) and s_ids[agreeing] == c_ids[agreeing]:
        agreeing += 1
    identical = s_ids == c_ids
    # Steps 0..agreeing share their context; step `agreeing` does too and is
    # where the picks part, if they do.
    steps = min(len(s_trace), len(c_trace), agreeing + (0 if identical else 1))
    kls: list[float] = []
    top1 = 0
    for at in range(steps):
        p, q = _logprobs(s_trace[at]), _logprobs(c_trace[at])
        if p is None or q is None:
            raise SystemExit(
                f"{stock['name']}: step {at} has no logsumexp; trace one-token runs with --trace"
            )
        kls.append(_step_kl(p, q))
        top1 += int(s_trace[at]["top_ids"][0] == c_trace[at]["top_ids"][0])
    return {
        "name": stock["name"],
        "identical": identical,
        "first_divergence": None if identical else agreeing,
        "tokens": [len(s_ids), len(c_ids)],
        "steps": steps,
        "mean_kl": sum(kls) / len(kls) if kls else None,
        "max_kl": max(kls) if kls else None,
        "top1_agreement": top1 / steps if steps else None,
        "_kls": kls,
        "_top1": top1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stock", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    stock = {c["name"]: c for c in json.loads(args.stock.read_text())["results"]}
    cand = {c["name"]: c for c in json.loads(args.candidate.read_text())["results"]}
    names = [n for n in stock if n in cand]
    if not names:
        raise SystemExit("no case in both files")
    rows = [compare_case(stock[n], cand[n]) for n in names]
    all_kls = [k for r in rows for k in r.pop("_kls")]
    top1 = sum(r.pop("_top1") for r in rows)
    steps = sum(r["steps"] for r in rows)
    for r in rows:
        mean = "-" if r["mean_kl"] is None else f"{r['mean_kl']:.3e}"
        peak = "-" if r["max_kl"] is None else f"{r['max_kl']:.3e}"
        agree = "-" if r["top1_agreement"] is None else f"{r['top1_agreement']:.4f}"
        state = "identical" if r["identical"] else f"diverge@{r['first_divergence']}"
        print(
            f"{r['name']}: {state}, {r['steps']} steps, mean KL {mean}, max {peak}, top-1 {agree}"
        )
    summary = {
        "cases": len(rows),
        "identical": sum(r["identical"] for r in rows),
        "steps": steps,
        "mean_kl": sum(all_kls) / len(all_kls) if all_kls else None,
        "max_kl": max(all_kls) if all_kls else None,
        "top1_agreement": top1 / steps if steps else None,
    }
    # The roll-up needs the same None guard the per-case rows have. A speculative run
    # records per-forward rows without a logsumexp, so every step count is zero and the
    # summary is None rather than 0.0; formatting it crashed the block-arm cell of
    # fullpack_attribution_window.sh on 2026-12-19 instead of reporting the arm it cannot
    # score. "no comparable steps" is a different answer from "zero divergence".
    mean = "-" if summary["mean_kl"] is None else f"{summary['mean_kl']:.3e}"
    peak = "-" if summary["max_kl"] is None else f"{summary['max_kl']:.3e}"
    agree = "-" if summary["top1_agreement"] is None else f"{summary['top1_agreement']:.4f}"
    note = "" if steps else " (no comparable steps: a trace needs a logsumexp per step)"
    print(
        f"all: {summary['identical']} of {summary['cases']} identical, {steps} steps, "
        f"mean KL {mean}, max {peak}, top-1 {agree}{note}"
    )
    if args.json_out:
        args.json_out.write_text(
            json.dumps({"summary": summary, "cases": rows}, indent=1) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
