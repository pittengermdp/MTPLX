#!/bin/bash
# Structural guard on the decode forward's graph, with no timing claim anywhere in it.
#
# Why this exists rather than a nightly throughput check. Two of the three speed questions raised today were
# decided by counting graph nodes, and counting is exact: the census's per-forward median was identical across
# 22 forwards (min = max = median), so a change in the number means the engine changed, with no load floor, no
# session drift and nothing to re-run. The lane sharing merged as #85 and the route-plan sharing as #83 are
# both invisible to a test suite that only checks outputs -- a future refactor can quietly stop handing one
# projection's plan to its siblings and every correctness gate stays green. This catches that in seconds.
#
# It also catches the failure that cost the morning of 2026-12-24. `launches::Census::total()` sums the sites
# it is told about, so `RoutePlan::build`'s four nodes were uncounted and two censuses of the same arm both
# read 1,884 -- a blind instrument, read as a null result. The route-plan assertions below are that bug's
# regression test: if those sites ever stop being emitted, the census can no longer see the lane and the
# numbers it prints stop meaning anything, so this exits non-zero rather than printing a clean table.
#
# Bounds come from measurement, not invention (see results/moe-share-20261224/summary.md):
#   with both lanes on  : 1,617 steps/forward, 268 schedule sites, 160 route-plan sites
#   schedule lane off   : 2,044 steps/forward, 676 schedule sites
#   route-plan lane off : 2,364 steps/forward (the 1,884 figure predates the counting fix and is not a bound)
# The ceilings below sit just above the "both on" figures, so losing either lane trips them.
#
# Usage: bash rust/tools/parity/census_check.sh [--pack DIR] [--steps N] [--prompt-tokens N]
set -uo pipefail

# Resolve the tree from this script's own location, never from a named checkout: a default that names one
# measures whatever happens to be standing there, which is the defect guard G19 exists to catch.
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
RS="${RS:-$WORKTREE/rust/target/release/mtplx-rs}"
STEPS="${STEPS:-24}"
PROMPT="${PROMPT_TOKENS:-2048}"
OUT_DIR="${OUT_DIR:-/tmp/mtplx-night/census-check-$(date +%Y%m%d-%H%M%S)}"
MAX_STEPS="${MAX_STEPS:-1700}"        # measured 1,617 with both lanes sharing
MAX_SCHEDULE="${MAX_SCHEDULE:-320}"   # measured 268
MIN_ROUTE_PLAN="${MIN_ROUTE_PLAN:-120}"  # measured 160: 4 nodes x 40 blocks
mkdir -p "$OUT_DIR"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORKTREE/rust/target}"

say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
if [[ ! -x "$RS" ]]; then
    say "abort: $RS is not executable. Build it from this tree or pass RS=; this check never builds."
    exit 1
fi
if [[ ! -d "$PACK" ]]; then
    say "abort: no pack at $PACK. A census of nothing would report nothing, not a pass."
    exit 1
fi
say "=== census structure check, pack $(basename "$PACK") ==="
say "provenance: binary $RS sha256 $(shasum -a 256 "$RS" | cut -d' ' -f1)"
say "provenance: tree $(git -C "$WORKTREE" rev-parse HEAD 2>/dev/null || echo 'not a git checkout')"

JSON="$OUT_DIR/census.json"
# The AR lane, unpaired, so every projection is counted on its own -- the configuration where a missing
# hand-off shows up as extra nodes rather than hiding inside a fused launch.
if ! env MTPLX_FUSED_GATE_UP=0 MTPLX_PREFILL_MOE_FUSED_OUT_H32=0 \
        timeout 400 "$RS" launch-census --pack "$PACK" --steps "$STEPS" \
        --prompt-tokens "$PROMPT" --json "$JSON"; then
    say "abort: the census did not run (rc=$?); nothing below is a verdict"
    exit 1
fi

/usr/bin/python3 - "$JSON" "$MAX_STEPS" "$MAX_SCHEDULE" "$MIN_ROUTE_PLAN" <<'PY'
import json, statistics, sys
from collections import defaultdict
path, max_steps, max_schedule, min_route = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
d = json.load(open(path))
dec = [r for r in d["rows"] if r["token"] > 0]
if len(dec) < 3:
    print(f"FAIL: only {len(dec)} decode forwards recorded, need at least 3 to call a median")
    raise SystemExit(1)
per = defaultdict(list)
for r in dec:
    for site, n in r["sites"]:
        per[site].append(n)
steps = statistics.median(r["steps"] for r in dec)
sched = sum(sum(v) for k, v in per.items() if k.startswith("lut4.schedule")) / len(dec)
route = sum(sum(v) for k, v in per.items() if k.startswith("lut4.route_plan")) / len(dec)
exact = min(r["steps"] for r in dec) == max(r["steps"] for r in dec)
print(f"{len(dec)} decode forwards, median {'exact' if exact else 'varied'}")
print(f"  steps/forward    {steps:7.0f}   ceiling {max_steps}")
print(f"  schedule sites   {sched:7.0f}   ceiling {max_schedule}")
print(f"  route-plan sites {route:7.0f}   floor    {min_route}")
bad = []
if steps > max_steps:
    bad.append(f"steps {steps:.0f} > {max_steps}: a block stopped sharing something it used to share")
if sched > max_schedule:
    bad.append(f"schedule sites {sched:.0f} > {max_schedule}: the per-block schedule hand-off is not running")
if route < min_route:
    bad.append(
        f"route-plan sites {route:.0f} < {min_route}: the census can no longer SEE the route plan -- "
        "either the nodes stopped being counted at the site that builds them, or the lane stopped running. "
        "Both mean every before/after total in this tool is blind again (2026-12-24)."
    )
if bad:
    for line in bad:
        print("FAIL:", line)
    print(f"record: {path}")
    raise SystemExit(1)
print("PASS: both sharing lanes are active and the census still sees them")
PY
rc=$?
say "census check rc=$rc  (record: $JSON)"
exit $rc
