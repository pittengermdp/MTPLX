# One schedule per block instead of one per tile launch (2026-12-24)

Lane: `MTPLX_LUT4_SCHEDULE_SHARE`, on unless exported `0`/`false`/`no`/`off`.
Binary: `rust/target/release/mtplx-rs`, sha256 `b83510349ef29e1e…` for the speed arms and
`0b0e0eb8c8bf21f6…` for the census arms (the same source; the hashes differ because the census binary was
copied before the test-only rewrite). Nothing was rebuilt while any arm was running -- each script copies the
binary into this directory's `/tmp` twin first, which is the failure mode `rebuilding-a-binary-under-a-live-window`
records.

## Why the file exists

Two things had to be settled before a lane could be judged, and both had been settled wrongly earlier the same
day:

1. **The launch census could not see the lane it was used to judge.** `Census::total()` sums the sites it was
   told about, and `RoutePlan::build` did not note its four nodes. PR #83's sharing was therefore invisible, and
   a census that read 1,884 before and after was a blind instrument, not a null result. Counting those nodes
   moves the true one-row baseline to **2,044**.
2. **The test that "proved" #83 compared a cold thread with a warm one.** The six sites that appeared to vanish
   (`lut4.bind.placeholder`, `lut4.schedule.ones`, `lut4.schedule.zeros`) are exactly what `reused()` caches per
   thread, and the shared arm always ran second. Rewritten: three arms, all warmed, each charged only for its
   own sites.

## Census: one-row AR decode forward, `--prompt-tokens 2048`, 24 steps, 22 forwards, median exact

| arm | steps/forward | `lut4.schedule.*` | `lut4.route_plan.*` |
| --- | --- | --- | --- |
| sharing off (`r1-off.json`) | 2,044 | 676 | 160 |
| sharing on (`r1-on.json`) | **1,617** | **268** | 160 |

Both medians were exact (min = max = median over 22 forwards), so the step counts are not noisy: this part of
the result is arithmetic, not measurement.

## Unit test: `cargo test --release -p mtplx-mlx --test lut4_route_plan -- --nocapture`

```
steps per block: nothing 42, plan 34, plan+schedule 20
  nothing        order 6 schedule 6
  plan           order 2 schedule 6
  plan+schedule  order 2 schedule 2
```

Identical output elements across all three arms (`assert_eq!` on the f32 elements, no tolerance), run in both
the release and the debug profile.

## Wall time: the two instruments disagree only about resolution

Decode-round phases (`share_ab.sh`, order on/off/off/on, `r1-*.json`, `r2-*.json`):

| | round 1 | round 2 |
| --- | --- | --- |
| `engine.cache_eval` off | 13.82 ms | 13.61 ms |
| `engine.cache_eval` on | 13.02 ms | 13.78 ms |
| `engine.forward` off / on | 2.60 / 2.52 | 2.44 / 2.44 |

Within-arm spread is 0.77 ms against an effect of that size, so **the decode-round timer cannot resolve this
lane.** Production stayed resident throughout; these are not served-window numbers.

In-process tok/s, mean of the ten parity cases (`share_speed.sh`, `sp-*.cmp`):

| | round 1 | round 2 |
| --- | --- | --- |
| off | 55.1 | 54.4 |
| on | **55.7** | **55.5** |

+1.1% and +2.0%, with 17 of 20 case-pairs favoring the lane. **Read with its flaw:** the script named its
outputs `sp-<round>-<arm>` while iterating on,off,off,on, so the third and fourth cells overwrote the first two
and only the last value per arm survived -- and within each round the on arm always ran second. A drift that
always benefits the later cell is not a result. The lane is shipped for the graph reduction it demonstrably
makes; a served window that alternates properly owes the speed number.

## Quality gate

`mtplx-rs compare` against `/tmp/mtplx-night/triangle10/py-stock-10.json` (`compare.json`):
**10 of 10 cases identical, top-1 logit gap 0.0000 on every traced step**, with the lane on.
