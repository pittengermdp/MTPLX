#!/bin/bash
# Run the two queued windows in order, after whatever currently holds the model-load lock.

# Sequenced rather than launched together on purpose. Two of these three jobs collided on
# 2026-12-19 and voided 19 of 21 timing rounds, because a throughput number measured while a
# second 35B copy is resident is not a number at all. Each child script now takes the lock
# atomically and the driver waits for it, so the chain only has to stay out of the way until
# the census releases the box.
#
# Order is by what the session needs first: the full-pack class timing decides whether the
# port's marginal verify row is a port defect or an artifact of the width mismatch, and the
# width sweep then prices the port at its own best width against production's default of 8.
#
#   bash rust/tools/parity/queued_windows_chain.sh

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/chain-$STAMP}"
LOG="$OUT_DIR/chain.log"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== chain opened $STAMP ==="

start="$(date +%s)"
while [[ -d "$LOCK" ]]; do
    say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    if (( $(date +%s) - start > 21600 )); then
        say "give up: six hours waiting for the lock to clear"
        exit 1
    fi
    sleep 30
done
say "lock free after $(( ($(date +%s) - start) / 6 )) min"

# A census still in flight without a lock would load a second model anyway; check the process
# list too, not only the lock directory.
if pgrep -f "kl_bisect.py" >/dev/null 2>&1; then
    say "waiting: a kl_bisect sweep is still running (pid $(pgrep -f kl_bisect.py | head -1))"
    while pgrep -f "kl_bisect.py" >/dev/null 2>&1; do sleep 20; done
    say "sweep finished"
fi

# Let the OS reclaim pages before loading another 35B; a run that starts against a just-freed
# allocator can fail its own entry gate.
sleep 45
say "free now: $(vm_stat | awk '/Pages free/ {print $3}' | tr -d '.') pages"

say "--- 1/2 class timing, full pack, rows 2,4,8,16 ---"
CT_DIR="$WORKTREE/rust/tools/parity/results/class-timing-rows24816"
OUT_DIR="$CT_DIR" bash "$WORKTREE/rust/tools/parity/class_timing_window.sh" 2,4,8,16 128,2048 25
rc1=$?
say "class timing rc=$rc1 -> $CT_DIR"
if (( rc1 != 0 )); then
    say "noting: class timing failed; continuing to the width sweep because it answers a "
    say "        separate question and does not depend on the timing"
fi

say "--- 2/2 width sweep ---"
SW_DIR="$WORKTREE/rust/tools/parity/results/width-sweep"
OUT_DIR="$SW_DIR" bash "$WORKTREE/rust/tools/parity/width_sweep_window.sh"
rc2=$?
say "width sweep rc=$rc2 -> $SW_DIR"

say "=== chain done: class=$rc1 sweep=$rc2 ==="
[[ $rc1 -eq 0 && $rc2 -eq 0 ]]
