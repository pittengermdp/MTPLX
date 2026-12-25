# Second served window: the width change replicates at +5.3–5.6% against a 0.25% twin floor (2026-12-24 21:05)

Independent replication of #94, from a fresh process on a binary built after that merge — run
`confirm-20261224-204943`, driver rc=0 at 21:24, **72 cells, 0 void**, arms rotated per round.

The run is deliberately constructed as a **revert check**: rather than A/B-ing old-vs-new binaries (which mixes
in every other difference between them), it takes one binary and forces the width back to 64 by the per-product
plan switches, so the only variable is the thing #94 changed.

| arm | short | long-2,048 | long-8,192 | TTFT (ms) |
| --- | --- | --- | --- | --- |
| **port-default** (shipped, BN 32) | **15.56** | **16.50** | **16.81** | 96 / 535 / 1918 |
| port-bn64 (forced 64) | 16.57 | 17.42 | 17.59 | 99 / 535 / 1882 |
| port-bn64b (identical twin) | 16.55 | 17.31 | 17.60 | 99 / 532 / 1887 |
| production | 12.76 | 13.85 | 14.05 | 137 / 481 / 1493 |

- Reverting costs **+5.57%** and **+5.32%** — two replicates of the same claim, per-prompt spread 1.88 pp and
  1.75 pp.
- **Twin noise floor 0.25% mean, 0.63% max.** Within-arm spread across rounds: default 2.15%, bn64 4.70%,
  bn64b 3.29%, production 6.40%. The medians of six rounds are what make a 5.5% effect resolvable when single
  rounds vary by more than that; both numbers are printed, because quoting only the tight one would oversell it.
- Identity: `rust_outputs_identical: true` and `same_output_as_port-default: true` for every arm at every prompt
  length, and **all 18 cells per prompt share one `text_sha`** — `29ed48f557254481` / `9a729b399d07c5a7` /
  `021c2d1c3d96666a`. The first of those is the same digest the 2026-12-24 served runs recorded, from a
  different window.

## What this window does not claim

**No TTFT benefit.** Narrow is ~3% better at short, level at 2,048, and ~2% worse at 8,192 — which confirms the
decision in #94 to withhold the TTFT claim: the −2…−3.7% seen in the earlier forced arm came from pinning the
decode plan onto prefill launches, not from the width.

**The 10% bar is still not met.** Two windows at 5.3–5.6% is corroboration of size, not of the decision to
ship; the ship rests on the argument recorded in #94 (a bar meant to exclude drift cannot be served by a run
that measures drift at 0.25%).

## Also: the ledger this record initially had

The first version of `confirm_ab.sh` printed a table headed `production | default | db0 | bn32` and dashes under
the last two columns, because the script was derived from two earlier runs and neither its header nor its row
loop named this run's arms. `portwide_ab.sh` had the same defect with different stale names. Both ledgers now
derive columns from the arms present, report a declared-but-absent arm in words instead of a dash, refuse to
grade `production` as a shipping candidate, add a mixed-sign veto, and carry a note about the one field placement
that bit this session twice — `rust_outputs_identical` and `same_output_as_port-default` live in
`summary[<prompt>]`, not on run rows, so reading them per run prints `0/54 identical` for a run where every arm
emitted the same text.
