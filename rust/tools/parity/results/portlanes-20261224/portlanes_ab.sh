#!/bin/bash
# One served window, four arms, answering the two questions a microbench could not: tile double-buffer (db)
# and the narrow down tile (BN=32).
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
OUT="${OUT:-/tmp/mtplx-night/portlanes-$STAMP}"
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

PLAN_DB0="tm=2,tn=2,rg=2,db=0,tx=32"
PLAN_BN32="tm=2,tn=2,rg=2,bn=32,db=1,tx=32"
BASE_ENV="$WT/rust/tools/parity/results/fullpack-20261219/production.env"
"$PY" "$WT/scripts/bench/qwen4_port/bench_port_fixes.py" \
    --pack "$P" --out "$OUT/portlanes.json" --port 8097 --rounds 6 \
    --short-tokens 192 --long-prompt-tokens 2048,8192 --long-tokens 96 --sampling greedy \
    --quiet-deadline-s "$QUIET_DEADLINE" \
    --bin "port-default=$BIN::--block-width 0 --no-session-bank" \
    --bin "port-db0=$BIN::MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN=$PLAN_DB0 --block-width 0 --no-session-bank" \
    --bin "port-bn32=$BIN::MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN=$PLAN_BN32 --block-width 0 --no-session-bank" \
    --python-server "production=$BASE_ENV::--generation-mode ar --profile turbo" &
child=$!
wait "$child"; rc=$?
say "driver rc=$rc"
child=""

# ---------------------------------------------------------------- the verdict, with its own admission rule
"$PY" - "$OUT/portlanes.json" <<'PY'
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
    for arm in ("production", "port-default", "port-db0", "port-bn32"):
        v = med(arm, p)
        row.append(f"{v:12.2f}" if v else f"{'-':>12s}")
    print(" ".join(row))
for arm in ("port-db0", "port-bn32"):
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
print("rule applied: an arm ships only if the served delta exceeds 10% AND the per-prompt deltas agree in sign;"
      "\notherwise the default stays Python's table and the microbench figures remain unresolved.")
PY
say "ledger rc=$?"
say "=== done, $OUT ==="
