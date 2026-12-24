#!/bin/bash
# Measure the port's marginal cost per verify row on a full pack.
#
# Why this is the number that matters. On served sampled traffic the port decodes 12.287 ms
# a token against Python's 6.863, and its acceptance is already close (42.3% and 2.25 tokens a
# round against 47.2% and 2.51). So the deficit is the round, not the drafter: the port's round
# costs about 27.7 ms for five rows while its own single-row decode costs about 10.5 ms, which
# is roughly 4.3 ms for each extra row. Python's equivalent marginal row is under 1 ms. Either
# that figure is right and the trunk is not sharing its weight reads across rows, or the bench
# number was inflated by a loaded machine -- and this instrument is what separates them, because
# it times the round directly at rows 1, 2, 4, 8 and 16 rather than inferring it from a server.
#
# `verify_class_timing` is used rather than a new harness because it already refuses to report a
# number unless the row-stable kernels actually ran (kernel_calls up, row_fallbacks and
# proofs_failed flat), so a passing run also proves the lane engaged. On 2026-12-19 it did on the
# Optimized-Speed pack's shapes through a 4-layer slice: +300 kernel calls, +0 fallbacks.
#
# cargo runs from `rust/`, not the worktree root: `rust/.cargo/config.toml` carries the
# prebuilt-MLX settings, and from the root cargo cannot find a manifest at all -- which is what
# made the same step in fullpack_attribution_window.sh exit 101 in no time at all on 2026-12-19.
#
# Takes the MP-M5 model-load lock, evicts production under the standing grant, restores it in an
# EXIT trap. Waits for the lock rather than contending, and names the term it is waiting on. A TERM or INT
# ends the window at once: `cargo test` is stopped, with the test binary it started, before the lock goes
# back and production is restored.
#
#   bash rust/tools/parity/class_timing_window.sh [rows] [histories] [rounds]

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
# The tree under test is the one this script was run from. The default named
# `.qwen/worktrees/perf`, so a copy of this window in any other checkout compiled and timed
# that tree's Rust code -- 98 commits behind trunk at the time -- and wrote its results into
# that checkout's results directory. The class breakdown is a claim about an engine, so it has
# to say which one.
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
PRIORITY="$HOME/.mtplx/locks/m5-window-priority"
SERVE_LABEL="com.pittengermdp.mtplx-qwen4-serve"
SERVE_PLIST="$HOME/Library/LaunchAgents/$SERVE_LABEL.plist"
# Rows starts at 2 on purpose. `verify_class_timing` errors on a 1-row forward because
# a single row is a decode step and never enters the row-stable dispatch, and that Err
# aborts the whole run before it prices any real width -- which cost the first attempt
# on 2026-12-19, where rows "1,2,4,8,16" reported kernel_calls 0 -> 0 and stopped.
ROWS="${1:-2,4,8,16}"
HISTORIES="${2:-128,2048}"
ROUNDS="${3:-25}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/class-timing-$STAMP}"
LOG="$OUT_DIR/window.log"
MIN_FREE_GIB="${MIN_FREE_GIB:-30}"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== class-timing window $STAMP: rows $ROWS, histories $HISTORIES, rounds $ROUNDS ==="
say "tree $WORKTREE at $(git -C "$WORKTREE" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout')"
# One target directory per tree, so a build from another worktree cannot be what gets timed
# while this log names this one.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORKTREE/rust/target}"
say "cargo target dir $CARGO_TARGET_DIR"

free_gib() {
    vm_stat | python3 -c '
import re, sys
page, pages = 4096, {}
for line in sys.stdin:
    head, _, tail = line.partition(":")
    if not tail.strip():
        continue
    hit = re.search(r"(\d+)", line if "page size of" in line else tail)
    if hit:
        if "page size of" in line:
            page = int(hit.group())
        else:
            pages[head.strip()] = int(hit.group())
usable = sum(pages.get(k, 0) for k in ("Pages free", "Pages speculative", "Pages inactive"))
print(round(usable * page / 2**30, 1))'
}

# ---------------------------------------------------------------- leaving, at the end or by a stop
# One way out, whatever the window is doing. A stop (TERM or INT) exits, and the EXIT trap undoes what is
# held: the step in hand, the lock, production's eviction, the queue marker.
#
# It was two traps: one that removed the marker while queued, then `trap restore EXIT` once the lock was
# held. Under the lock, bash ran `restore` the moment a TERM arrived and was gone, with `cargo test` still
# up: the lock went back and production was restored beside a test binary that still had the pack resident.
POLL_S="${POLL_S:-30}"
EVICTED=0
child="" # the step in hand, while one is up: its pid, which is also its process group
step() { # run "$@" as the step in hand, and return its exit code
    # In the background and waited for, because bash acts on a signal only when the command in hand
    # returns. In a process group of its own, which is what `set -m` gives a background command, because
    # cargo does not pass a TERM on to the test binary it started, which is what holds the pack.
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
restore() {
    trap '' TERM INT # a second stop must not cut this short with the lock still held
    if [[ -n "$child" ]]; then
        # First, and before production comes back: the eviction exists so two packs are never resident at
        # once. TERM to the whole group, then 45 s, then KILL: the lock is not kept for a process that will
        # not go.
        kill -TERM -- "-$child" 2>/dev/null
        for _ in $(seq 1 45); do kill -0 -- "-$child" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    # `pid N` to the end of the line. This now runs while another window may hold the lock, and `pid 249`
    # is the start of `pid 2493`.
    if [[ -d "$LOCK" ]] && grep -q "pid $$\$" "$LOCK/owner" 2>/dev/null; then
        rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; say "lock released"
    fi
    # Only a window that evicted production puts it back: one stopped in the queue asks nothing of port 8003.
    if [[ "$EVICTED" == "1" ]] && ! curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then
        say "restoring production serve"
        launchctl bootstrap "gui/$(id -u)" "$SERVE_PLIST" >/dev/null 2>&1
        for _ in $(seq 1 90); do
            curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | grep -q '"ok":true' && break
            sleep 10
        done
        say "production: $(curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | head -c 140)"
    fi
    rm -f "$QUEUED/class-timing-$$"
}
trap restore EXIT
# A stop can land inside a step whose output goes to a file of its own. Point this shell's output back at
# the window's log first, so that the stop and what is given back are written where the rest of the run is.
trap 'exec >>"$LOG" 2>&1; say "stopped by TERM"; exit 143' TERM
trap 'exec >>"$LOG" 2>&1; say "stopped by INT"; exit 130' INT

# Queue visibly, then wait for the lock. An empty lock is not an empty queue.
: > "$QUEUED/class-timing-$$"
# The lock is taken in the pass that found it free, the priority flag down and room for the pack. It was
# taken after the loop, by a second loop that waited on the lock alone: a window that lost it to another
# in the gap then sat there for that window's whole run and took the lock the moment it came free,
# with a priority flag raised since, the memory and the six hours all unread. A lost grab now goes round
# again like any other pass. `mkdir`, not `mkdir -p`, which exits 0 on a directory that is already
# there and so cannot say who holds it.
mkdir -p "$(dirname "$LOCK")"
start="$(date +%s)"
while :; do
    if [[ -d "$LOCK" ]]; then
        say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    elif [[ -d "$PRIORITY" ]] && [[ -n "$(ls -A "$PRIORITY" 2>/dev/null)" ]]; then
        say "waiting: priority flag present ($(ls "$PRIORITY" | tr '\n' ' '))"
    elif (( $(date +%s) - start > 21600 )); then
        say "give up: six hours waiting for the lock"
        exit 1
    elif python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' \
        "$(free_gib)" "$MIN_FREE_GIB"; then
        if mkdir "$LOCK" 2>/dev/null; then break; fi
        say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    else
        say "waiting: free $(free_gib) GiB < ${MIN_FREE_GIB} GiB"
    fi
    step sleep "$POLL_S" # as a step, so a stop does not wait the poll out
done
printf 'class-timing %s pid %s\n' "$(date +%Y%m%d-%H%M%S)" "$$" >"$LOCK/owner"
say "lock taken as $(cat "$LOCK/owner")"

unset MTPLX_MAX_POWER MTPLX_MAX_FANS MTPLX_FAN_MODE MTPLX_MAX_GPU_FREQ 2>/dev/null || true
EVICTED=1 # before the eviction, not after it: a stop between the two must still put production back
launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
sleep 5
say "production evicted; free $(free_gib) GiB"

# The build must be from rust/. Recording the toolchain so a later reader can tell which
# cargo produced it: the Homebrew cargo is stable and ignores rust-toolchain.toml.
cd "$WORKTREE/rust" || exit 1
export PATH="$HOME/.cargo/bin:$PATH"
say "cargo: $(command -v cargo) $($HOME/.cargo/bin/cargo --version 2>&1)"

MTPLX_CLASS_TIMING_PACK="$PACK" \
    MTPLX_CLASS_TIMING_HISTORY="$HISTORIES" \
    MTPLX_CLASS_TIMING_ROWS="$ROWS" \
    MTPLX_CLASS_TIMING_ROUNDS="$ROUNDS" \
    MTPLX_CLASS_TIMING_JSON="$OUT_DIR/class-timing.json" \
    step ~/.cargo/bin/cargo test --release -p mtplx-engine verify_class_timing \
    -- --ignored --nocapture >"$OUT_DIR/class-timing.log" 2>&1
rc=$?
say "class timing rc=$rc"
say "report: $(grep -cE '^[0-9]+ rows at' "$OUT_DIR/class-timing.log" 2>/dev/null) row/history blocks"
grep -E "row-stable:|^[0-9]+ rows at|sum of the five|test result|panicked|error:" \
    "$OUT_DIR/class-timing.log" 2>/dev/null | head -60
say "=== done, $OUT_DIR ==="
# Propagate the real code: an ignored step must not be reported as a clean window.
if (( rc != 0 )); then
    say "failing: the timing step exited $rc, so no class numbers were published"
    exit "$rc"
fi
