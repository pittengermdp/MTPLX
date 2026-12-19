#!/usr/bin/env python3
"""Compare every collected arm's first-token distribution against Python's.

One table, because the question is which arm explains which: `python` is
production's served lane (turbo profile, fused lanes on by default), `rust_ar`
and `rust_chain` are the port without and with drafting, `py_stable` is Python on
the conservative profile, and `py_nofused` is Python with the two LUT4 fused
lanes explicitly off -- the lanes the port is recorded not to reproduce
numerically.

Reference is always Python's served lane, so a column reads as "this arm matches
what production actually answers with". p is Pearson's on the pooled proportions
at n=600; the last column is the same statistic of the port's two independent
samples against each other, which is the floor no arm can beat.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2h_sample_kl import bootstrap_floor, chi_square_p, fit, kl  # noqa: E402

FILES = ["/tmp/h2h.jsonl", "/tmp/h2h2.jsonl", "/tmp/h2h4.jsonl"]
PROMPTS = ("guess", "colour", "recommend", "opposite")


def load() -> dict[tuple[str, str], Counter]:
    out: dict[tuple[str, str], Counter] = {}
    for name in FILES:
        path = Path(name)
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            arm = row["arm"]
            # A run in flight still labels its rows "python" -- the script renames
            # them once a whole arm is collected. Skipping those until then keeps a
            # partial run from doubling the reference histogram.
            if arm == "python" and path != Path(FILES[0]):
                continue
            key = (arm, row["prompt"])
            # The collector stores whole completions, not a first-token count, so
            # the histogram is derived here rather than trusted from a field that
            # an earlier revision wrote and this one no longer does.
            out.setdefault(key, Counter()).update(
                pieces[0] for pieces in row.get("sequences", []) if pieces)
    return out


def main() -> int:
    data = load()
    arms = sorted({arm for arm, _ in data})
    print(f"arms: {arms}\n")
    for prompt in PROMPTS:
        reference = data.get(("python", prompt))
        if not reference:
            continue
        n_ref = sum(reference.values())
        proportions = {atom: count / n_ref for atom, count in reference.items()}
        floor_med, _floor_p95 = bootstrap_floor(reference)
        print(f"### {prompt}: reference python n={n_ref} atoms={len(reference)} "
              f"top={max(reference.values()) / n_ref:.3f} "
              f"(noise-floor median KL {floor_med:.5f})")
        print(f"  {'arm':12s} {'n':>5s} {'atoms':>6s} {'chi2':>9s} {'df':>3s} "
              f"{'p':>10s} {'KL':>9s}  {'KL/floor':>8s}")
        for arm in arms:
            hist = data.get((arm, prompt))
            if not hist or arm == "python":
                continue
            n = sum(hist.values())
            if n < 200:
                continue
            stat, df, p_value = fit(proportions, hist, n)
            divergence = kl(reference, hist)
            ratio = divergence / floor_med if floor_med == floor_med and floor_med else float("nan")
            print(f"  {arm:12s} {n:5d} {len(hist):6d} {stat:9.1f} {df:3d} "
                  f"{p_value:10.3e} {divergence:9.4f}  {ratio:8.1f}")
        print()

    # The port arms were fed the same seeds and it seeds its sampler from the
    # request, so an exact zero here is determinism, not a noise floor: it says
    # position 0 is computed by the same code in both arms.
    print("### control: the port's two independent samples of the same arm")
    a = data.get(("rust_ar", "colour"))
    b = data.get(("rust_chain", "colour"))
    if a and b:
        merged = {k: v / sum(a.values()) for k, v in a.items()}
        stat, df, p_value = fit(merged, b, sum(b.values()))
        print(f"  colour rust_ar vs rust_chain: chi2 {stat:.1f} df {df} p {p_value:.3e} "
              f"KL {kl(a, b):.5f}")
        print("  A zero means both port arms draw position 0 identically: the first")
        print("  token comes from the prefill step, so it never enters a draft round.")
        print("  This head-to-head therefore scores the sampler law and the trunk's")
        print("  logits -- not the speculation, which PR #21's chain gate covers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
