# Served A/B of the two tile knobs: ~4% each, bit-identical, under the bar that was set

Run `/tmp/mtplx-night/portlanes_ab.sh` → `portlanes.json` (72 cells, **0 void**, arms rotated per round by
`bench_port_fixes.py`), one frozen binary `225c8887…`, tree `372e2543`, greedy, 6 rounds, three prompt lengths.
`window.log` is the whole transcript.

| prompt | production | port default | `db=0` | `bn=32` (down only) |
| --- | --- | --- | --- | --- |
| short | 12.98 | 16.59 | **15.90** (−4.2%) | **15.88** (−4.3%) |
| long-2,048 | 13.91 | 17.47 | **16.65** (−4.7%) | **16.76** (−4.1%) |
| long-8,192 | 14.21 | 17.76 | **17.25** (−2.9%) | **16.96** (−4.5%) |

`same_output_as_port-default: true` on **every** cell of both arms, and `rust_outputs_identical: true` for all
three prompt lengths -- so this is the served-path confirmation of what #89 proved in a unit test: neither knob
changes one bit.

## What it settles, and what it does not

**Settles the sign argument.** Earlier the same day the double-buffer effect measured +5.2% in one session and
-3-6% in another, which is why nothing shipped on it. Here, in one session on one binary with rotated order and
zero voided cells, **both arms are faster at all three prompt lengths**, and `bn32`'s three per-prompt deltas
agree within 0.42 pp. The direction is real; only the magnitude was in doubt.

**Does not clear the bar this repo now applies.** The rule written into the script before it ran: an arm ships
only if the served delta exceeds 10% *and* the per-prompt deltas agree in sign. Sign agreement holds; ~4% does
not reach 10%. So **both defaults stay Python's** -- `db=true`, `bn=64` -- and these remain switches nobody has
to turn on to get the faster behavior.

The bar was set to guard against session-to-session drift of roughly that size, and this instrument is different
in kind (within one session, order-rotated, self-voiding). Whether ~4% measured this way deserves to ship is
therefore a judgement about the bar, not about the data, and the bar was written before the run precisely so it
could not be adjusted afterwards to admit a result. It is being left alone. The follow-up run tests something
that does not depend on reinterpreting it: whether the two knobs **stack**, and how far apart two nominally
identical arms sit in the same session -- which is the noise floor these numbers should be read against.

## The gap this does not touch

Production is still **+25.0-25.6%** faster than the port at every prompt length. Two ~4% knobs stacked would be
~8%; the remaining ~17% is the fused MoE lane the port has never implemented, and #86/#89 say it is not tile
shape, not dispatch count and not prefetch depth.
