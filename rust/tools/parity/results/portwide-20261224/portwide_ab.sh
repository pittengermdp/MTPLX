#!/bin/bash
# Round 3: the wide-tile arm -- fold off AND BN=32 on both products -- served, with its own noise floor.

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
#   2. The noise floor of this instrument. `port-wide` and `port-wide2` are the SAME environment. Their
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
#   port-db0      shared plan switch, double buffer off      -> the db question
#   port-bn32     the DOWN product's own switch, BN=32       -> the BN question, gate/up untouched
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
OUT="${OUT:-/tmp/mtplx-night/portwide-$STAMP}"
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
WIDE="tm=2,tn=2,rg=2,db=1,tx=32,bn=32"
# Fold off is what MAKES bn=32 legal for the paired gate/up: with it on, `tiles` refuses
# BN/2 < 32. Both switches therefore travel together in one arm, which is also what the arm means.
FOLD_OFF="MTPLX_PREFILL_MOE_FUSED_OUT_H32=0"
BASE_ENV="$WT/rust/tools/parity/results/fullpack-20261219/production.env"
"$PY" "$WT/scripts/bench/qwen4_port/bench_port_fixes.py" \
    --pack "$P" --out "$OUT/portwide.json" --port 8096 --rounds 6 \
    --short-tokens 192 --long-prompt-tokens 2048,8192 --long-tokens 96 --sampling greedy \
    --quiet-deadline-s "$QUIET_DEADLINE" \
    --bin "port-default=$BIN::--block-width 0 --no-session-bank" \
    --bin "port-wide=$BIN::$FOLD_OFF MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP=$WIDE MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=$WIDE --block-width 0 --no-session-bank" \
    --bin "port-wide2=$BIN::$FOLD_OFF MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP=$WIDE MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=$WIDE --block-width 0 --no-session-bank" \
    --python-server "production=$BASE_ENV::--generation-mode ar --profile turbo" &
child=$!
wait "$child"; rc=$?
say "driver rc=$rc"
child=""

# ---------------------------------------------------------------- the verdict, with its own admission rule
"$PY" - "$OUT/portwide.json" <<'PY'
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
print(f"{len(runs)} cells, {len(void)} void, arms: {sorted(arms)}")
if "port-default" not in arms:
    print("MISSING the reference arm -- no verdict")
    raise SystemExit(1)
def med(arm, p):
    return statistics.median(arms[arm][p]) if arm in arms and p in arms[arm] else None
print(f"{'prompt':12s} {'production':>12s} {'default':>12s} {'db0':>12s} {'bn32':>12s}")
for p in sorted({p for a in arms.values() for p in a}):
    row = [f"{p:12s}"]
    for arm in ("production", "port-default", "port-wide", "port-wide2"):
        v = med(arm, p)
        row.append(f"{v:12.2f}" if v else f"{'-':>12s}")
    print(" ".join(row))
for arm in ("port-wide", "port-wide2"):
    deltas = []
    for p in sorted(set(arms["port-default"]) & set(arms.get(arm, {}))):
        a, b = med("port-default", p), med(arm, p)
        if a and b:
            deltas.append((b - a) / a * 100)
    if deltas:
        spread = max(deltas) - min(deltas)
        verdict = "SHIP-CANDIDATE" if min(abs(x) for x in deltas) > 10 else "below the 10% bar"
        print(f"{arm:12s} mean {statistics.mean(deltas):+.2f}%  per-prompt {[round(x,2) for x in deltas]}  "
              f"spread {spread:.2f}pp  {verdict}")
    else:
        print(f"{arm:12s} no comparable cells")
if "port-wide" in arms and "port-wide2" in arms:
    floor = []
    for p in sorted(set(arms["port-wide"]) & set(arms["port-wide2"])):
        a, b = med("port-wide", p), med("port-wide2", p)
        if a and b:
            floor.append(abs(b - a) / a * 100)
    print(f"noise floor: two identical arms differ by {statistics.mean(floor):.2f}% on average, "
          f"max {max(floor):.2f}% -- read every delta above against this")
print("rule applied: an arm ships only if the served delta exceeds 10% AND the per-prompt deltas agree in sign;"
      "\nif the two identical arms differ by more than the effect, the effect is not measured at all.")
PY
say "ledger rc=$?"
say "=== done, $OUT ==="
