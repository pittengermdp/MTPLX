# BN=32 for the down projection: proven identical, measured below the bar (2026-12-24)

Knob: `MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=tm=2,tn=2,rg=2,bn=32,db=1,tx=32`.
Default unchanged (Python's `BN=64` everywhere), because the effect did not clear the admission bar this
repository now applies — **non-overlapping arms AND >10%**. Set before the run, after the double-buffer
episode earlier the same day produced ±5% figures whose sign flipped between sessions.

Binary `8c3dcf75e6e96fbd` (frozen into the run directory; `binary.sha256`), tree at the `perf/lut4-tile-width-knob`
commit, one artifact for both arms — the difference is a single environment variable, so nothing could rebuild
underneath a cell.

## Bit-identity, which is the part that is settled

- Unit: `a_narrower_tile_writes_the_same_bits` — one call through `tiles` at BN 64 and BN 32 over 8, 37, 48
  and 64 rows, raw bf16 payloads compared. Identical. 37 is in there deliberately: a partially-filled tile is
  where a masked-store error would appear.
- End to end: **10 of 10 cases identical in all eight cells, both arms** (`speed.log`, and `c4-bn32.cmp` as one
  cell in full).

Staging fewer weight rows changes which threadgroup computes an element, never the order that element's K
products are summed in. That is now a tested property rather than an argument.

## Speed, which is not settled

Paired in-process run, order `bn32, default, default, bn32` per cycle × 2 so position is uncorrelated with arm
(each cell has its own filename — the earlier schedule-lane sweep collided its names and kept only the last
value per arm):

| cell | arm | tok/s |
| --- | --- | --- |
| 1 | bn32 | 53.74 |
| 2 | default | 53.88 |
| 3 | default | 55.45 |
| 4 | bn32 | 58.41 |
| 5 | bn32 | 58.29 |
| 6 | default | 51.88 |
| 7 | default | 51.91 |
| 8 | bn32 | 56.30 |

mean **56.69 vs 53.28 → +6.39%**, within-arm spread 4.67 / 3.57, **arms overlap** (bn32 min 53.74 < default
max 55.45).

Decode-round phases at prompt 2,048 (`ph-*-*.json`), steps **1,497 in both arms** — so this is per-launch cost
and not dispatch count, which is the distinction the whole investigation has been circling:

| cycle | bn32 `cache_eval` | default `cache_eval` |
| --- | --- | --- |
| 1 | 11.820 | 12.597 |
| 2 | 11.965 | 13.222 |

mean **11.892 vs 12.910 → −7.9%, non-overlapping** (bn32 max 11.965 < default min 12.597).

## What happens next

A served window is queued (`/tmp/mtplx-night/bn_ab.sh`, port 8098, parked behind the model-load lock, rotating
arm order per round and voiding busy cells). If it clears 10%, `plan()` gains a narrow branch for the unpaired
decode case. If it does not, this stays a knob nobody turns, and the record here is the reason.
