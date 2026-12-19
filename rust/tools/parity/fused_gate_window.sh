#!/bin/bash
# Take the MP-M5 model-load window and run LUT4 step 6's token gate: Python's
# FUSED arm (the lane production actually runs) against `mtplx-rs serve`, so the
# paired gate+up card has a reference to be gated on.
#
# `lut4_token_gate.py` deliberately takes no lock — the window's lock is the
# coordinator's. This script is that coordinator, following the protocol
# `scripts/bench/replay/replay_window.py` documents: the exclusive
# `~/.mtplx/locks/m5-model-load` directory whose `owner` file names the holder,
# entry gates that must pass before the run, and a release in an EXIT trap.
#
# Every wait prints `term=value` for the term that is failing. A loop that
# prints only "waiting" is indistinguishable from a hang, which cost thirty
# minutes on 2026-12-15.
#
# Invoke through launchd (see com.pittengermdp.mtplx-fused-gate.plist), or by
# hand:
#
#   bash rust/tools/parity/fused_gate_window.sh [epoch-seconds floor]
#
# Refuses to touch ports 8000/8003 and writes no thermal setting.

set -euo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$REPO/.qwen/worktrees/qwen4-merge-probe}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
PRIORITY="$HOME/.mtplx/locks/m5-window-priority"
SERVE_LOG="$HOME/.mtplx/logs/launchd-serve-qwen4.out.log"
PORT="${PORT:-8095}"
OUT_DIR="${OUT_DIR:-$HOME/.mtplx/gates}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$OUT_DIR/lut4-fused-token-gate-$STAMP.json"
LOG="$OUT_DIR/lut4-fused-token-gate-$STAMP.log"
OWNER="lut4-fused-gate $STAMP pid $$"

# Documented thresholds. 45 GiB is what the proven scripts use; raising it on a
# guess kept a window out of the box for half an hour on 2026-12-15.
MIN_FREE_GIB="${MIN_FREE_GIB:-45}"
MAX_LOAD="${MAX_LOAD:-8}"
MAX_SERVE_CPU="${MAX_SERVE_CPU:-15}"
IDLE_S="${IDLE_S:-600}"
POLL="${POLL:-60}"
CEILING_S="${CEILING_S:-21600}" # six hours, then give up rather than hold a queue

floor_now() {
    # Default floor: 01:00 today if it is still ahead. A start within GRACE_H
    # after 01:00 counts as having reached it — launchd fires *at* the floor, so
    # comparing with "<=" would roll the floor to tomorrow, wait out the six
    # hour ceiling and exit without ever loading a model.
    python3 -c '
import datetime, os, sys
# A caller that forwards an unset positional gets an empty argv[1], not a missing
# one: `python3 -c ... "${1:-}"` raised ValueError here and killed the window at
# 01:00 on 2026-12-19 before it reached the lock, so treat empty as absent.
if len(sys.argv) > 1 and sys.argv[1].strip():
    print(int(sys.argv[1])); raise SystemExit
now = datetime.datetime.now()
goal = now.replace(hour=1, minute=0, second=0, microsecond=0)
grace = datetime.timedelta(hours=float(os.environ.get("GRACE_H", "2")))
if now - goal > grace:
    goal += datetime.timedelta(days=1)
print(int(max(goal, now).timestamp()))' "${1:-}"
}

FLOOR="$(floor_now "${1:-}")"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1

say() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }

release() {
    if [[ -d "$LOCK" ]] && grep -q "pid $$" "$LOCK/owner" 2>/dev/null; then
        rm -rf "$LOCK"
        say "released $LOCK"
    fi
    rm -f "$QUEUED/fused-gate-$$"
}
trap release EXIT

say "window armed; floor $(date -r "$FLOOR" '+%H:%M') epoch=$FLOOR; out $OUT"
say "pack $PACK (the only pack here carrying lut4_weight; Quality is affine q8/g64)"

if [[ -e "$HOME/.mtplx/overdrive-power-backup.json" ]]; then
    say "abort: an overdrive backup is pending; a window must not write thermal state"
    exit 1
fi
unset MTPLX_MAX_POWER MTPLX_MAX_FANS MTPLX_FAN_MODE MTPLX_MAX_GPU_FREQ 2>/dev/null || true

# The release build needs no GPU, so do it before taking the lock and keep the
# window short.
say "building mtplx-rs (release)"
cd "$WORKTREE/rust"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release -p mtplx-cli >/dev/null
BIN="$(cargo metadata --format-version 1 --no-deps \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/mtplx-rs"
say "built $BIN"

start="$(date +%s)"
while :; do
    now="$(date +%s)"
    if (( now - start > CEILING_S )); then
        say "give up: ceiling of ${CEILING_S}s passed without entering"
        exit 1
    fi
    (( now >= FLOOR )) || { say "waiting: floor in $((FLOOR - now))s"; sleep "$POLL"; continue; }

    # Honour other lanes: a free lock is not an empty queue.
    if [[ -d "$LOCK" ]]; then
        say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        sleep "$POLL"; continue
    fi
    if [[ -d "$PRIORITY" ]] && [[ -n "$(ls -A "$PRIORITY" 2>/dev/null)" ]]; then
        say "waiting: priority flag present ($(ls "$PRIORITY" | tr '\n' ' '))"
        sleep "$POLL"; continue
    fi
    queued="$(ls -A "$QUEUED" 2>/dev/null || true)"
    if [[ -n "$queued" ]]; then
        say "waiting: queued lanes ahead ($queued)"
        sleep "$POLL"; continue
    fi

    mem_free="$(vm_stat | python3 -c '
import re, sys
page = 4096
pages = {}
for line in sys.stdin:
    head, _, tail = line.partition(":")
    if not tail.strip():
        continue
    name = head.strip().replace(" ", "")
    digits = re.search(r"\d+", tail)
    if digits:
        pages[name] = int(digits.group())
    if "page size" in line:
        found = re.search(r"(\d+)", line)
        if found:
            page = int(found.group())
    elif "page size of" in line:
        pass
free = sum(pages.get(k, 0) for k in ("Pagesfree", "Pagesspeculative", "Pagesinactive"))
print(round(free * page / 2**30, 1))')"
    awk -v a="$mem_free" -v b="$MIN_FREE_GIB" 'BEGIN{exit !(a>=b)}' || {
        say "waiting: free ${mem_free}GiB < ${MIN_FREE_GIB}GiB"; sleep "$POLL"; continue; }

    load1="$(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}')"
    awk -v a="$load1" -v b="$MAX_LOAD" 'BEGIN{exit !(a<=b)}' || {
        say "waiting: load1 ${load1} > ${MAX_LOAD}"; sleep "$POLL"; continue; }

    # Production must be idle. A missing pid is NOT idle: failing closed here
    # once starved a window for its whole ceiling on 2026-12-15, so say so.
    pid="$(pgrep -f "mtplx.*serve" | head -1 || true)"
    if [[ -z "$pid" ]]; then
        # Fail closed by default: an absent pid once starved a window for its whole
        # ceiling. But an operator who deliberately evicted production to make room
        # says so, and then "is production idle" is true by definition — there is no
        # process to be busy. Without this, evicting to satisfy the memory floor
        # deadlocks the window on the serve term it was meant to relieve.
        if [[ "${MTPLX_WINDOW_SERVE_EVICTED:-0}" == "1" ]]; then
            say "proceeding: production serve evicted by the operator (MTPLX_WINDOW_SERVE_EVICTED=1)"
            break
        fi
        say "waiting: no production serve pid found (refusing to assume idle)"
        sleep "$POLL"; continue
    fi
    cpu="$(ps -o %cpu= -p "$pid" | tr -d ' ')"
    awk -v a="${cpu:-100}" -v b="$MAX_SERVE_CPU" 'BEGIN{exit !(a<=b)}' || {
        say "waiting: serve pid $pid at ${cpu}% > ${MAX_SERVE_CPU}%"; sleep "$POLL"; continue; }
    if [[ -f "$SERVE_LOG" ]]; then
        idle="$(python3 -c '
import os,sys,time
print(int(time.time()-os.path.getmtime(sys.argv[1])))' "$SERVE_LOG")"
        awk -v a="$idle" -v b="$IDLE_S" 'BEGIN{exit !(a>=b)}' || {
            say "waiting: production log quiet ${idle}s < ${IDLE_S}s"; sleep "$POLL"; continue; }
    fi

    break
done

mkdir -p "$LOCK"
printf '%s\n' "$OWNER" > "$LOCK/owner"
say "lock taken as $OWNER"

: > "$QUEUED/fused-gate-$$"
say "running the token gate on port $PORT (8000/8003 untouched)"

# Both fused arms, not the stock one. Worth knowing why the flag matters: the gate
# always sources stock.env (all three lanes 0) as its base, so before --arm existed
# this window could only ever measure the stock arm no matter what this comment
# claimed. --arm writes the lane values over that base for BOTH sides, which is what
# makes the fused comparison real.
#
# Python's gates are on unless explicitly falsy and the port's are off unless
# explicitly truthy, so every lane is named in every arm; an unset lane would mean
# Python running fused against the port running stock, and the disagreement would
# read as a numerics failure rather than a configuration mismatch.
#
# Two arms is four pack loads (Python then Rust, one resident at a time). The
# control arm, --arm stock, is the one the port was already gated on and is left out
# here to keep the window inside its ceiling; run it separately if a lane regresses.
MTPLX_LUT4_PACK="$PACK" "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python3" \
    "$WORKTREE/rust/tools/parity/lut4_token_gate.py" \
    --port "$PORT" --rust-bin "$BIN" --out "$OUT" \
    --arm paired --arm paired_h32

say "recorded $OUT"
release
trap - EXIT
say "window closed"
