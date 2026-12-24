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
# Refuses to touch ports 8000/8003 and writes no thermal setting. A TERM or INT ends
# the window at once: the build or the gate is stopped, with the servers the gate
# started, before the lock goes back.

set -euo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
# The tree under test is the one this script was run *from*. The default here was a hardcoded
# `.qwen/worktrees/qwen4-merge-probe`, so this script in any other worktree still built the
# probe, and no part of the record said so: the 2026-12-24 01:00 window compiled a checkout
# that held nothing the trunk did not, and its "0 of 6" was carried around as a verdict on a
# probe tree. A job that means to gate another tree still can, by naming WORKTREE; the header
# the build prints below then says which tree it gated.
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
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

# One way out, at the end or by a stop. A stop (TERM or INT) exits, and the EXIT
# trap undoes what is held: the step in hand, the lock, the queue marker.
#
# `trap release EXIT` was here from the start, so a window stopped while waiting
# always cleaned up. Under the lock it was wrong: bash ran `release` the moment a
# TERM arrived and was gone, and the gate went on with no lock, its server up and
# the pack resident.
child="" # the step in hand, while one is up: its pid, which is also its process group
step() { # run "$@" as the step in hand, and return its exit code
    # In the background and waited for, because bash acts on a signal only when the command in hand
    # returns. In a process group of its own, which is what `set -m` gives a background command, because
    # a TERM to cargo or to the gate alone leaves the compilers or the server it started.
    # About once in 150 such forks bash writes "child setpgid ... Operation not permitted" as the new
    # shell and this one both set the group; it is in its own group every time. This shell's stderr is
    # parked for the moment of the fork, and handed back to the step, so that line stays out of its log.
    set -m
    { "$@" </dev/null 2>&3 3>&- & } 3>&2 2>/dev/null
    child=$!
    set +m
    local rc=0
    wait "$child" || rc=$?
    child=""
    return "$rc"
}
release() {
    trap '' TERM INT # a second stop must not cut this short with the lock still held
    if [[ -n "$child" ]]; then
        # TERM to the whole group, then 45 s, then KILL: the lock is not kept for a
        # process that will not go. `|| true` on each, because under `set -e` a
        # command that fails here ends the trap with the lock still held.
        kill -TERM -- "-$child" 2>/dev/null || true
        for _ in $(seq 1 45); do kill -0 -- "-$child" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    # `pid N` to the end of the line: this runs while another window may hold the
    # lock, and `pid 249` is the start of `pid 2493`.
    if [[ -d "$LOCK" ]] && grep -q "pid $$\$" "$LOCK/owner" 2>/dev/null; then
        rm -rf "$LOCK"
        say "released $LOCK"
    fi
    rm -f "$QUEUED/fused-gate-$$"
}
trap release EXIT
# A stop can land inside a step whose output goes somewhere of its own. Point this
# shell's output back at the window's log first, so that the stop and the release
# are written where the rest of the run is.
trap 'exec >>"$LOG" 2>&1; say "stopped by TERM"; exit 143' TERM
trap 'exec >>"$LOG" 2>&1; say "stopped by INT"; exit 130' INT

say "window armed; floor $(date -r "$FLOOR" '+%H:%M') epoch=$FLOOR; out $OUT"
say "pack $PACK (the only pack here carrying lut4_weight; Quality is affine q8/g64)"

if [[ -e "$HOME/.mtplx/overdrive-power-backup.json" ]]; then
    say "abort: an overdrive backup is pending; a window must not write thermal state"
    exit 1
fi
unset MTPLX_MAX_POWER MTPLX_MAX_FANS MTPLX_FAN_MODE MTPLX_MAX_GPU_FREQ 2>/dev/null || true

# The release build needs no GPU, so do it before taking the lock and keep the
# window short.
say "building mtplx-rs (release) from $WORKTREE"
cd "$WORKTREE/rust"
export PATH="$HOME/.cargo/bin:$PATH"
# One target directory per worktree unless the operator names one. `~/.cargo-target` is
# machine-wide: every worktree that builds `mtplx-rs` writes the same file, so that
# well-known path holds whichever tree built last and a window can measure a probe's engine
# while reading as though it measured the shipped one. That is also how two worktrees end up
# sharing stale path-dependency metadata.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORKTREE/rust/target}"
step cargo build --release -p mtplx-cli >/dev/null
BIN="$(cargo metadata --format-version 1 --no-deps \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/mtplx-rs"
# A build that silently produced nothing would leave the *previous* binary at that path,
# which is exactly the failure this section exists to catch, so refuse before the lock.
if [[ ! -x "$BIN" ]]; then
    say "abort: $BIN is not executable: the build did not produce it"
    exit 1
fi
say "built $BIN"
# What the verdict belongs to, in the log next to the verdict. The gate writes the same into
# its JSON; this half is so a reader of the window alone can say which artifact ran.
say "provenance: binary $BIN sha256 $(shasum -a 256 "$BIN" | cut -d' ' -f1) mtime $(stat -f '%Sm' -t '%Y-%m-%dT%H:%M:%S' "$BIN")"
# Two dirtiness answers, because they mean different things: uncommitted `rust/crates` says the
# binary is not the commit named beside it, while an uncommitted gate changes only the verdict.
dirty=""
if [[ -n "$(git -C "$WORKTREE" status --porcelain -- rust/crates rust/Cargo.toml rust/Cargo.lock 2>/dev/null)" ]]; then
    dirty=" (uncommitted Rust sources: the binary is not this commit's)"
fi
if [[ -n "$(git -C "$WORKTREE" status --porcelain -- rust/tools/parity mtplx 2>/dev/null)" ]]; then
    dirty="$dirty (uncommitted gate)"
fi
say "provenance: tree $(git -C "$WORKTREE" rev-parse HEAD 2>/dev/null || echo 'not a git checkout')$dirty"

# The lock is a directory, and `mkdir` is what takes it: it fails on a directory
# that is already there, so of two windows that both saw the lock free only one
# gets it. It was `mkdir -p` after the loop, which succeeds on a directory another
# window made while this one was still reading memory, load and production's
# state: that window's owner line was overwritten, both ran, and this one removed
# the lock when it finished. Returns 1, having said who holds it, when another
# window got there first.
mkdir -p "$(dirname "$LOCK")" # which `mkdir -p "$LOCK"` used to make as well
take_lock() {
    if mkdir "$LOCK" 2>/dev/null; then
        printf '%s\n' "$OWNER" > "$LOCK/owner"
        return 0
    fi
    say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    return 1
}

start="$(date +%s)"
while :; do
    now="$(date +%s)"
    if (( now - start > CEILING_S )); then
        say "give up: ceiling of ${CEILING_S}s passed without entering"
        exit 1
    fi
    (( now >= FLOOR )) || { say "waiting: floor in $((FLOOR - now))s"; step sleep "$POLL"; continue; }

    # Honour other lanes: a free lock is not an empty queue.
    if [[ -d "$LOCK" ]]; then
        say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        step sleep "$POLL"; continue
    fi
    if [[ -d "$PRIORITY" ]] && [[ -n "$(ls -A "$PRIORITY" 2>/dev/null)" ]]; then
        say "waiting: priority flag present ($(ls "$PRIORITY" | tr '\n' ' '))"
        step sleep "$POLL"; continue
    fi
    queued="$(ls -A "$QUEUED" 2>/dev/null || true)"
    if [[ -n "$queued" ]]; then
        say "waiting: queued lanes ahead ($queued)"
        step sleep "$POLL"; continue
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
        say "waiting: free ${mem_free}GiB < ${MIN_FREE_GIB}GiB"; step sleep "$POLL"; continue; }

    load1="$(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}')"
    awk -v a="$load1" -v b="$MAX_LOAD" 'BEGIN{exit !(a<=b)}' || {
        say "waiting: load1 ${load1} > ${MAX_LOAD}"; step sleep "$POLL"; continue; }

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
            take_lock && break
            step sleep "$POLL"; continue
        fi
        say "waiting: no production serve pid found (refusing to assume idle)"
        step sleep "$POLL"; continue
    fi
    cpu="$(ps -o %cpu= -p "$pid" | tr -d ' ')"
    awk -v a="${cpu:-100}" -v b="$MAX_SERVE_CPU" 'BEGIN{exit !(a<=b)}' || {
        say "waiting: serve pid $pid at ${cpu}% > ${MAX_SERVE_CPU}%"; step sleep "$POLL"; continue; }
    if [[ -f "$SERVE_LOG" ]]; then
        idle="$(python3 -c '
import os,sys,time
print(int(time.time()-os.path.getmtime(sys.argv[1])))' "$SERVE_LOG")"
        awk -v a="$idle" -v b="$IDLE_S" 'BEGIN{exit !(a>=b)}' || {
            say "waiting: production log quiet ${idle}s < ${IDLE_S}s"; step sleep "$POLL"; continue; }
    fi

    take_lock && break
    step sleep "$POLL"
done

say "lock taken as $OWNER"

: > "$QUEUED/fused-gate-$$"
say "running the token gate on port $PORT (8000/8003 untouched)"

# The gate always sources stock.env (all three lanes 0) as its base, so before --arm
# existed this window could only ever measure the stock arm no matter what this comment
# claimed. --arm writes the lane values over that base for BOTH sides, which is what
# makes a fused comparison real.
#
# Naming every lane in every arm is still what keeps the two sides comparable, though
# the reason has moved: as of 2026-12-20 the port reads MTPLX_FUSED_GATE_UP the way
# Python does for a lut4_lm pack (`moe.rs: fused_gate_up_enabled`, on unless explicitly
# falsy), while MTPLX_PREFILL_MOE_FUSED_OUT_H32 is on by default for Python and off by
# default here. An arm that left a lane unnamed would compare the two engines' defaults
# rather than the lane.
#
# Three arms, the stock one included, because stock is the control and not a repeat. A
# fused arm's "0 of N" cannot say, on its own, whether the port's fused kernel disagrees
# with Python's or whether Python's lane moved bits while the port's bit-inert pairing
# did not, and those two need opposite responses. Omitting stock for window length is
# what let the 2026-12-24 record be read as a trunk numerics regression. Six pack loads
# is the price: the loads measured 2-4 s each on this pack, and the two-arm window ran
# 61 s end to end, so three arms is nowhere near the ceiling.
MTPLX_LUT4_PACK="$PACK" step "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python3" \
    "$WORKTREE/rust/tools/parity/lut4_token_gate.py" \
    --port "$PORT" --rust-bin "$BIN" --out "$OUT" \
    --arm stock --arm paired --arm paired_h32

say "recorded $OUT"
release
trap - EXIT
say "window closed"
