#!/bin/bash
# Post-ship confirmation: does the *shipped default* (ecde2857, which narrows decode) reproduce the -5.5%?

# The merged change differs from the arm measured in round 3 in one respect that has to be checked rather than
# assumed: round 3 forced `tm=2,tn=2,rg=2,bn=32` onto EVERY launch of both products -- including prefill-shaped
# ones -- while the shipped table narrows only the `per_expert < 48` branch. So this run measures the shipped
# binary against itself with the width pinned back to 64, which is simultaneously (a) the served confirmation of
# the default and (b) the revert check: if forcing 64 does not reproduce the old numbers, the merge did something
# the A/B did not test.
#
# Arms: `port-shipped` (default now), `port-bn64` (forced 64 = the old behavior), `port-bn64b` (identical twin
# for the noise floor), `production` for context.

# Why this arm and not the previous two. The mechanism found at Python's source is that its fused decode
# kernel splits top_k PAIRS across threadgroups (`tk = top_k`, `slots_per_tg = tk // splits`), which raises
# concurrent threadgroups without changing any output element's accumulation order. The port cannot copy the
# pair split (its row tile bottoms out at 32 rows against a decode forward's 8 pairs), but it can double
# COLUMN tiles by halving BN -- legal only where the folded epilogue is not in the way, and the fold is
# measured bit-inert AND time-neutral for the port (+0.15%, overlapping; within the <=0.18 ms #87 bound for
# the FWHT it brings back). Paired in-process, that combination gave tok/s +5.71% and cache_eval -7.37% with
# non-overlapping arms and 10 of 10 identical tokens in all twelve cells -- the day's largest, most consistent
# effect. It still misses the 10% bar, and the bar is not being moved: a served window over 72 cells resolves
# a few percent, so this run, not another microbench, decides it.

# Round 1 (`portlanes-20261224-160533`, 72 cells, 0 void) measured db=0 at -3.9% and bn=32 at -4.3%, each
# faster at all three prompt lengths, all cells bit-identical. Neither cleared the 10% bar, so nothing shipped.
# Two questions remain that this design can answer without re-litigating the bar:
#
#   1. Stacking. They touch different products -- db on the paired gate/up, bn on the unpaired down -- so if
#      both are real they should add to roughly -8%. If they do not add, one of them is measuring the other.
#   2. The noise floor of this instrument. `port-bn64` and `port-bn64b` are the SAME environment. Their
#      difference is pure measurement spread within one session, and it is the number the ~4% results must be
#      compared against. Without it, "4% and consistent in sign" is still an assertion, because consistency
#      across three prompt lengths of the same run is not independence.
#
# Why it is built this way.
#
# Both effects are ~6-8%, and MP-M5's session-to-session drift with a desktop session running is about that
# size: the double-buffer measurement came back with its SIGN inverted between two sessions an hour apart, and
# the BN=32 run gave non-overlapping arms on `cache_eval` (-7.9%) but overlapping ones on tok/s (+6.4%). The
# instrument that can separate 8% from drift is a served window that rotates arm order per round and voids a
# cell whose machine got busy -- `bench_port_fixes.py` does both, and reports its own voids.
#
# The two earlier queued runs had a defect worth not repeating: they took the model-load lock in the wrapper
# and only then let the driver start its own quiet wait, whose default deadline is 12 hours. With production
# left resident, quiet never arrived and the lock was squatted for 28 minutes until stopped -- which would have
# starved the 01:00 fused-gate nightly. Here the quiet gate runs BEFORE the lock, and the driver's deadline is
# bounded, so a disturbance voids the run instead of holding the machine.
#
# Arms: one frozen binary, differing only by environment, so nothing can rebuild underneath a cell.
#   port-default  Python's plan table (BN=64, db=true)
#   production    Python's server on its recorded env         -> the reference that makes the deltas mean
#
# Not shipped as a repo window script: it exists to answer two questions and then be deleted. If the verdict is
# actionable, the change lands with its own guarded window.
set -uo pipefail
WT=/Users/pittengermdp/development/MTPLX/.qwen/worktrees/trunk
P="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
RS="${RS:-$WT/rust/target/release/mtplx-rs}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT:-/tmp/mtplx-night/confirm-$STAMP}"
MAX_LOAD="${MAX_LOAD:-4.0}"
MAX_GPU="${MAX_GPU:-10}"
HOLD_S="${HOLD_S:-120}"
CEILING_S="${CEILING_S:-14400}"           # how long we are willing to wait for quiet, outside the lock
QUIET_DEADLINE="${QUIET_DEADLINE:-900}"   # and once holding it: past this, void rather than squat
mkdir -p "$OUT"; exec >>"$OUT/window.log" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }

child=""
release() {
    trap '' TERM INT
    # The driver by pid: `bench_port_fixes.py` stops its own servers through its finally blocks on TERM,
    # which is the audited path (guard G9/G10). A process-group kill would also hit this shell.
    [[ -n "$child" ]] && kill -TERM "$child" 2>/dev/null
    for _ in $(seq 1 45); do [[ -z "$child" ]] || kill -0 "$child" 2>/dev/null || break; sleep 1; done
    [[ -n "$child" ]] && kill -KILL "$child" 2>/dev/null
    if [[ -d "$LOCK" ]] && grep -q "pid $$\$" "$LOCK/owner" 2>/dev/null; then
        rm -rf "$LOCK"; say "released $LOCK"
    fi
    rm -f "$QUEUED/portlanes-$$" 2>/dev/null
}
trap release EXIT
trap 'say "stopped by TERM"; exit 143' TERM

[[ -x "$RS" ]] || { say "abort: $RS is not executable"; exit 1; }
cp "$RS" "$OUT/mtplx-rs"; BIN="$OUT/mtplx-rs"
say "=== port lane window $STAMP ==="
say "provenance: binary $BIN sha256 $(shasum -a 256 "$BIN" | cut -d' ' -f1)"
say "provenance: tree $(git -C "$WT" rev-parse HEAD)"

# ---------------------------------------------------------------- quiet, before the lock
load1() { /usr/bin/uptime | awk '{print $(NF-2)}' | tr -d ,; }
# The driver's own probe (`bench_port_fixes.gpu_util`): max "Device Utilization %" across IOAccelerator
# services, no sudo. A probe that returns nothing must read as BUSY -- the earlier version of this line
# defaulted a failed read to 0, which would have waved the window through as "quiet" on exactly the machine
# state that makes a measurement worthless.
gpu_use() {
    local out
    out=$(/usr/sbin/ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null \
          | /usr/bin/grep -oE '"Device Utilization %"=[0-9]+' | /usr/bin/cut -d= -f2) || true
    if [[ -z "$out" ]]; then echo "busy-probe-failed"; return; fi
    printf '%s\n' "$out" | sort -rn | head -1
}
held=0; started=$(date +%s)
while :; do
    now=$(date +%s); (( now - started < CEILING_S )) || { say "gave up after ${CEILING_S}s without quiet"; exit 75; }
    if [[ -d "$LOCK" ]]; then
        say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null)"
        touch "$QUEUED/portlanes-$$" 2>/dev/null
        sleep 120; continue
    fi
    rm -f "$QUEUED/portlanes-$$" 2>/dev/null
    l=$(load1); g=$(gpu_use)
    [[ "$g" == "busy-probe-failed" || -z "$g" ]] && g=$((MAX_GPU + 1))
    if (( $(echo "$l > $MAX_LOAD" | bc -l) )) || (( g > MAX_GPU )); then
        # Name only the terms that actually failed: a gate that prints conditions it did not breach teaches a
        # reader to distrust the line (the same reason window gates must print their failing terms).
        reasons=()
        (( $(echo "$l > $MAX_LOAD" | bc -l) )) && reasons+=("load $l>$MAX_LOAD")
        (( g > MAX_GPU )) && reasons+=("gpu $g>$MAX_GPU")
        say "waiting for quiet outside the lock (${reasons[*]})"
        held=0; sleep 90; continue
    fi
    (( held >= HOLD_S )) || { held=$((held + 30)); sleep 30; continue; }
    break
done
say "quiet held ${HOLD_S}s without taking the lock"

# ---------------------------------------------------------------- now take it
if ! mkdir "$LOCK" 2>/dev/null; then
    say "abort: lost the lock race"; exit 1
fi
printf 'portlanes %s pid %s\n' "$(date +%H%M%S)" "$$" > "$LOCK/owner"
say "lock taken as $(cat "$LOCK/owner")"

# Per-product switches, because the shared one cannot express this pair: a folded PAIRED launch is illegal at
# BN=32 (the host guard in `tiles` refuses it), so the narrow width applies only to the down product while db=0
# applies to both. `plan_env_name(paired)` prefers the per-product name and falls back to the shared one, so
# setting GATEUP and DOWN explicitly -- and never the shared name -- is what makes each arm mean what it says.
WIDE64="tm=2,tn=2,rg=2,db=1,tx=32,bn=64"
# Fold off is what MAKES bn=32 legal for the paired gate/up: with it on, `tiles` refuses
# BN/2 < 32. Both switches therefore travel together in one arm, which is also what the arm means.

BASE_ENV="$WT/rust/tools/parity/results/fullpack-20261219/production.env"
"$PY" "$WT/scripts/bench/qwen4_port/bench_port_fixes.py" \
    --pack "$P" --out "$OUT/confirm.json" --port 8094 --rounds 6 \
    --short-tokens 192 --long-prompt-tokens 2048,8192 --long-tokens 96 --sampling greedy \
    --quiet-deadline-s "$QUIET_DEADLINE" \
    --bin "port-default=$BIN::--block-width 0 --no-session-bank" \
    --bin "port-bn64=$BIN::MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP=$WIDE64 MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=$WIDE64 --block-width 0 --no-session-bank" \
    --bin "port-bn64b=$BIN::MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP=$WIDE64 MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=$WIDE64 --block-width 0 --no-session-bank" \
    --python-server "production=$BASE_ENV::--generation-mode ar --profile turbo" &
child=$!
wait "$child"; rc=$?
say "driver rc=$rc"
child=""

# ---------------------------------------------------------------- the verdict, with its own admission rule
"$PY" - "$OUT/confirm.json" <<'PY'
import json, statistics, sys
from pathlib import Path
src = Path(sys.argv[1])
if not src.is_file():
    print(f"NO RESULTS at {src}")
    raise SystemExit(1)
d = json.loads(src.read_text())
runs = d.get("runs", [])
void = [r for r in runs if r.get("void")]
arms = {}
for r in runs:
    ms = r.get("decode_ms_per_token")
    if ms:
        arms.setdefault(r["variant"], {}).setdefault(r["prompt"], []).append(ms)
# NB: the identity fields live in d["summary"][<prompt>] -- `rust_outputs_identical`, and per arm
# `same_output_as_port-default` -- NOT on the individual run rows. Reading them per run yields None, which
# summed-as-false prints "0/54 cells identical" for a run where every arm produced the same text. This reader
# made that mistake twice (2026-12-24 and 2026-12-25); the per-cell proof is the set of distinct `text_sha`
# values, which is what it reports instead.
print(f"{len(runs)} cells, {len(void)} void, arms: {sorted(arms)}")
REF = "port-default"
if REF not in arms:
    print(f"MISSING the reference arm {REF!r} -- no verdict")
    raise SystemExit(1)
def med(arm, p):
    return statistics.median(arms[arm][p]) if arm in arms and p in arms[arm] else None

# Column names come from the data, never from a literal list. This script was derived from two earlier runs
# and its header still named `db0`/`bn32` while its loop asked for `port-wide`/`port-wide2`: neither existed,
# so both REAL arms printed as "-", which reads as "the arm did not run" rather than "the reader is stale".
# Same shape as lane_speed_window.sh's `labels = sorted(arms)`. Declared names survive only to report intent.
WANT = tuple("port-default port-bn64 port-bn64b production".split())   # keep in step with the --bin labels above
present = sorted(arms)
unexpected = [a for a in present if a not in WANT]
absent = [a for a in WANT if a not in arms]
if unexpected:
    print(f"NOTE: arms in the data this script did not declare, printed anyway: {unexpected}")
if absent:
    print(f"NOTE: declared arms that produced no cells, so omitted rather than dashed: {absent}")
cols = [a for a in WANT if a in arms] + unexpected
prompts = sorted({p for a in arms.values() for p in a})
print(f"{'prompt':12s}" + "".join(f"{a:>16s}" for a in cols))
for p in prompts:
    print(f"{p:12s}" + "".join((f"{med(a, p):16.2f}" if med(a, p) else f"{'-':>16s}") for a in cols))

# Noise this run can speak for on its own: the spread *within* each arm across its rounds. The twin pair below
# is a better estimate when a twin exists, but a twin has to be declared, and declaring it wrongly is exactly
# how the header above went stale -- so report both, and let the data-derived one stand even with no twin.
print("\nwithin-arm spread across rounds (ms/token):")
for a in cols:
    sp = []
    for p in prompts:
        v = arms[a].get(p) or []
        if len(v) > 1:
            sp.append((max(v) - min(v)) / statistics.median(v) * 100)
    if sp:
        print(f"  {a:14s} n>1 in {len(sp)}/{len(prompts)} prompts, mean {statistics.mean(sp):.2f}%, max {max(sp):.2f}%")
    else:
        print(f"  {a:14s} no prompt has more than one cell")

CONTEXT = "production"          # the reference server, not a candidate: never graded for shipping
for arm in [a for a in cols if a != REF and a != CONTEXT]:
    deltas = []
    for p in sorted(set(arms[REF]) & set(arms.get(arm, {}))):
        a, b = med(REF, p), med(arm, p)
        if a and b:
            deltas.append((b - a) / a * 100)
    if deltas:
        spread = max(deltas) - min(deltas)
        verdict = "SHIP-CANDIDATE" if min(abs(x) for x in deltas) > 10 else "below the 10% bar"
        if min(abs(x) for x in deltas) > 10 and max(deltas) * min(deltas) < 0:
            verdict = "MIXED SIGN -- not a candidate at any size"
        print(f"{arm:16s} vs {REF}: mean {statistics.mean(deltas):+.2f}%  "
              f"per-prompt {[round(x, 2) for x in deltas]}  spread {spread:.2f}pp  {verdict}")
    else:
        print(f"{arm:16s} no comparable cells")

TWIN = tuple("port-bn64 port-bn64b".split())
if all(a in arms for a in TWIN):
    floor = []
    for p in sorted(set(arms[TWIN[0]]) & set(arms[TWIN[1]])):
        a, b = med(TWIN[0], p), med(TWIN[1], p)
        if a and b:
            floor.append(abs(b - a) / a * 100)
    if floor:
        print(f"noise floor: the two identical arms ({TWIN[0]} vs {TWIN[1]}) differ by "
              f"{statistics.mean(floor):.2f}% on average, max {max(floor):.2f}%")
else:
    print(f"noise floor: no twin pair in this run (wanted {list(TWIN)}), so read the within-arm spreads above")
print("rule applied: an arm ships only if the served delta exceeds 10% AND the per-prompt deltas agree in sign;"
      "\nif a twin pair or the within-arm spread is as large as the effect, the effect is not measured at all.")
PY
say "ledger rc=$?"
say "=== done, $OUT ==="
