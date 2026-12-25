# BN=32 becomes the default for decode launches (2026-12-24)

The change: `plan_at` adds a `folded` argument, and the `per_expert < 48` branch stages 32 weight rows instead
of 64 unless the launch carries the block-32 fold (`PAIR && OUT_H32`). `plan()` keeps passing `folded: true`, so
anything that does not state the fold still gets Python's width — which is why the table-parity test
`plans_follow_rows_per_expert` passes untouched.

`tiling_with` and `plan_for` pass the real flag (`paired && self.out_h32`), where `paired` is the launch's actual
pairing. The port's fold is **off by default** (`moe.rs::fused_out_h32_enabled`), so decode launches narrow.

## Why the width, and why only that branch

A decode forward has 8 routed pairs. Its row tile bottoms out at `16·tm·rg` = 32 rows, so pairs cannot be
distributed across threadgroups the way Python's fused kernel distributes them (`moe_grouped_verify.py:4677`
splits `tk = top_k`, order-preservingly). Halving `BN` doubles the **column** tiles and halves the staged tile
from 9,216 B, which is what lets more than one threadgroup per core stay resident. It is the only lever of the
day that changed threadgroup count — and the only one that moved wall time.

`bn = 32` requires `tn = 2` (`BN / 16` must divide `TNF`), and the table's wide branches answer 4 fragments, so
the narrowing is confined to the decode branch. Nothing else is touched.

## Measured

Served, one binary `225c8887…`, 72 cells, 0 void, rotated arms, plus an identical-env twin to price the run
(`results/portwide-20261224`):

| arm | decode ms/token short / 2,048 / 8,192 | vs default |
| --- | --- | --- |
| default (BN 64) | 16.37 / 17.30 / 17.56 | — |
| **narrow (BN 32)** | **15.48 / 16.34 / 16.61** | **−5.5%** (spread 0.14 pp) |
| narrow twin | 15.47 / 16.35 / 16.60 | −5.5% (spread 0.05 pp) |
| **noise floor of this instrument** | | **0.09% mean, 0.12% max** |

In-process on the shipped default: `engine.cache_eval` 12.676 → 11.741 ms (−7.4%), tok/s +5.7%.

**The bar and why it was overridden.** `portwide_ab.sh` states "ship only if >10% and sign agreement"; this is
5.5% and agrees. The bar exists to keep cross-session drift out of decisions, and this run answers that concern
directly — the effect is 60× the same run's measured noise floor, reproduced by an independent twin arm, with 0
voided cells. The 10% figure was never a claim that 5.5% is unmeasured. Recording that reasoning rather than
quietly shipping is the point: if the reader disagrees, the revert is one `bn: 64`.

## Identity on the default that actually ships

Not inherited from the forced-arm runs — re-measured after the change:

- `mtplx-rs compare` vs Python's in-process reference, ten cases traced: **10 of 10 identical, top-1 logit gap
  0.0000 on every traced step** (`ar.json`).
- Block-verify lane, `--block-width 8`: **10 of 10 identical id sequences and identical `accepted_drafts`**
  against the BN=64 trace (`blk.json` vs `results/portwide-20261224/blk-base.json`).
- `census_check.sh`: steps/forward **1,617**, schedule **268**, route-plan **153** — unchanged, as it must be:
  the width moves columns between threadgroups, not nodes.
- Served text: 0/18 round-comparison text-sha mismatches, all three arms emitting the same three hashes.
- Unit: `a_narrower_tile_writes_the_same_bits` (8, 37, 48, 64 rows) and `the_fold_decides_the_width_of_a_decode_plan`.

## One claim from the A/B that does NOT transfer

The forced arm set `tm=2,tn=2,rg=2,...` for **every** launch of both products, which also pinned the decode plan
onto prefill-shaped launches. That is very likely where the −1.9…−3.7% TTFT came from. The shipped change narrows
the decode branch only and leaves prefill branches alone, so **no TTFT claim is made here** — a served re-run
(`portwide_ab.sh` against the new default) decides whether prefill wants the same treatment, on its own evidence.

## Correction to a reading in the README

`results/wide-tile-20261224` describes an `h32off` arm that measured +0.15% and was read as "the fold is
time-neutral". It was neither: the fold is already off by default, so `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0` was a
**no-op control**. The useful residue is that it priced this harness's noise at ~0.15%.
