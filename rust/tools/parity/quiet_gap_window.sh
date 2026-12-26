#!/bin/bash
# One quiet window that settles which timer is right, then re-measures the widths.

# Why these three together. `verify_class_timing` says a 2-row forward costs 21.242 ms and its
# per-row slope implies a 1-row forward near 19.9 ms, while the served greedy one-token arm
# measures 10.508 ms on the same pack -- and the harness's own `moe` class is 11.139 ms, more than
# the entire served forward. At least one of those is wrong, and every "class X is Y% of the
# round" statement depends on which. So this window takes the same binary, the same pack and the
# same machine state and measures the served path directly with `mtplx-rs parity`, which times a
# real multi-token generation rather than an isolated forward. If parity's `--block-width 0` cost
# lands near 10.5 ms a token, the class harness is inflating and its absolutes become ordinal
# only; if it lands near 19.9 ms, the served bench was measuring something else.

# Then, quietly, the two things the loaded run could not give: width medians with enough rounds
# to survive the load gate, and the drafted-versus-undrafted split at production's own M = 8.

# Everything runs in a single eviction of production and restores it in an EXIT trap. The lock is
# grabbed with a plain `mkdir` -- `mkdir -p` on an existing directory exits 0 and cannot express
# holding it, which is how two 35B copies loaded at once on 2026-12-19.
#
#   bash rust/tools/parity/quiet_gap_window.sh
#
# Refuses ports 8000/8003 and writes no thermal setting. A TERM or INT ends the window at once: the step in
# hand is stopped, with whatever it started, before the lock goes back and production is restored.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
# The tree under test is the one this script was run from. The default named
# `.qwen/worktrees/perf`, which sits behind trunk, so a copy of this window anywhere else wrote its
# outputs into that checkout and timed *its* Rust code in step 2 while steps 1 and 3 served whatever
# binary `RS` resolved to -- three steps, two engines, one header claiming one binary.
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
# Not defaulted to the machine-wide target directory: that path holds whichever worktree built last.
# Empty means "build it below, from WORKTREE"; an operator may still name a binary, and then the
# digest line under the header records which one ran.
RS="${RS:-}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
PRIORITY="$HOME/.mtplx/locks/m5-window-priority"
SERVE_LABEL="com.pittengermdp.mtplx-qwen4-serve"
SERVE_PLIST="$HOME/Library/LaunchAgents/$SERVE_LABEL.plist"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/quiet-gap-$STAMP}"
LOG="$OUT_DIR/window.log"
BASE="$WORKTREE/rust/tools/parity/results/fullpack-20261219"
MIN_FREE_GIB="${MIN_FREE_GIB:-30}"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== quiet gap window $STAMP ==="
say "tree $WORKTREE at $(git -C "$WORKTREE" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout')"

# Build the parity binary before anything is timed, from the same tree step 2's `cargo test` will
# compile, into that tree's own target directory. Without this the window could report a served
# ms/token from one engine beside a class breakdown from another and call it one machine state.
if [[ -z "$RS" ]]; then
    export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORKTREE/rust/target}"
    ( cd "$WORKTREE/rust" && PATH="$HOME/.cargo/bin:$PATH" cargo build --release -p mtplx-cli ) || {
        say "abort: the release build failed"
        exit 1
    }
    RS="$CARGO_TARGET_DIR/release/mtplx-rs"
fi
say "binary $RS sha256 $(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)"
say "class timing builds from $WORKTREE/rust, target dir ${CARGO_TARGET_DIR:-cargo default}"
[[ -x "$RS" ]] || { say "abort: no release binary at $RS"; exit 1; }
for need in "$BASE/ar-short/py-bare.json" "$BASE/cases-short.json"; do
    [[ -e "$need" ]] || { say "abort: $need missing (run fullpack_attribution_window.sh first)"; exit 1; }
done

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
# held: the step in hand, the lock, production's eviction, the queue marker. It is in place before the
# marker is written, so nothing this window makes outlives it.
#
# It was `trap release EXIT`, set once the lock was held, and that was wrong at both ends. Out here there
# was no trap, so a window stopped in the queue left its marker behind. Under the lock, bash ran `release`
# the moment a TERM arrived and was gone, with the step still up: the lock went back and production was
# restored beside a pack that was still resident, and the width sweep was never told to stop at all.
POLL_S="${POLL_S:-30}"
EVICTED=0
child="" # the step in hand, while one is up: its pid, which is also its process group
step() { # run "$@" as the step in hand, and return its exit code
    # In the background and waited for, because bash acts on a signal only when the command in hand
    # returns. In a process group of its own, which is what `set -m` gives a background command, because
    # a TERM to cargo or to a subshell alone leaves what it started, which is what holds the pack. A function
    # given to it runs in a shell of its own.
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
        # First, and before production comes back: the eviction exists so two packs are never resident at
        # once. TERM to the whole group, then 100 s, then KILL. Not the 45 s the other windows give: the
        # last step is a window of its own, which gives its driver 45 s, and must not be killed before then.
        kill -TERM -- "-$child" 2>/dev/null
        for _ in $(seq 1 100); do kill -0 -- "-$child" 2>/dev/null || break; sleep 1; done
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
        say "production: $(curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | head -c 120)"
    fi
    rm -f "$QUEUED/quiet-gap-$$"
}
trap release EXIT
# A stop can land inside a step whose output goes to a file of its own. Point this shell's output back at
# the window's log first, so that the stop and what is given back are written where the rest of the run is.
trap 'exec >>"$LOG" 2>&1; say "stopped by TERM"; exit 143' TERM
trap 'exec >>"$LOG" 2>&1; say "stopped by INT"; exit 130' INT

: > "$QUEUED/quiet-gap-$$"
start="$(date +%s)"
while :; do
    if [[ -d "$PRIORITY" ]] && [[ -n "$(ls -A "$PRIORITY" 2>/dev/null)" ]]; then
        say "waiting: priority flag present ($(ls "$PRIORITY" | tr '\n' ' '))"
    elif (( $(date +%s) - start > 21600 )); then
        say "give up: six hours waiting"
        exit 1
    elif ! [[ -d "$LOCK" ]] && python3 -c 'import sys;sys.exit(0 if float(sys.argv[1])>=float(sys.argv[2]) else 1)' \
            "$(free_gib)" "$MIN_FREE_GIB"; then
        # Atomic grab: plain mkdir fails when the directory exists, so only one holder wins.
        if mkdir "$LOCK" 2>/dev/null; then break; fi
        say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    else
        [[ -d "$LOCK" ]] && say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    fi
    step sleep "$POLL_S" # as a step, so a stop does not wait the poll out
done
printf 'quiet-gap %s pid %s\n' "$STAMP" "$$" >"$LOCK/owner"
say "lock taken; free $(free_gib) GiB"

unset MTPLX_MAX_POWER MTPLX_MAX_FANS MTPLX_FAN_MODE MTPLX_MAX_GPU_FREQ 2>/dev/null || true
EVICTED=1 # before the eviction, not after it: a stop between the two must still put production back
launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
sleep 5
say "production evicted; free $(free_gib) GiB; load $(uptime | sed 's/.*averages\?: //')"

cd "$WORKTREE" || exit 1

# ---------------------------------------------------------------- 1. served parity timing
# The cross-check. Same binary, same pack, a real generation rather than an isolated forward.
# 24 tokens per case over the four committed h2h prompts.
# Greedy only: `parity` exposes no sampling flags, so the served sampled class is measured in
# step 3 through the real server. Greedy is also what verify_class_timing times, which is the
# comparison this step exists to make.
for arm in "ar:--block-width 0" "w4:--block-width 4" "w6:--block-width 6" "w8:--block-width 8"; do
    label="${arm%%:*}"; flags="${arm#*:}"
    say "--- 1/3 parity $label ($flags), greedy ---"
    # `py-bare.json` is Python in process, where the fused expert lane is off; the port's is on unless told.
    step env MTPLX_QWEN4_MOE_COALESCED=0 "$RS" parity --pack "$PACK" --reference "$BASE/ar-short/py-bare.json" \
        --out "$OUT_DIR/parity-$label.json" --max-tokens 24 $flags \
        >"$OUT_DIR/parity-$label.log" 2>&1
    say "  parity $label rc=$?: $(grep -E 'tokens in|of [0-9]+ cases identical' "$OUT_DIR/parity-$label.log" | tr '\n' ' ')"
done

# ---------------------------------------------------------------- 2. class timing, co-stamped
say "--- 2/3 verify_class_timing rows 2,4,8,16 (same machine state as step 1) ---"
class_timing() { # as a step it has a shell of its own, so the `cd` and the PATH stay inside it
    cd "$WORKTREE/rust" || exit 1
    export PATH="$HOME/.cargo/bin:$PATH"
    MTPLX_CLASS_TIMING_PACK="$PACK" MTPLX_CLASS_TIMING_HISTORY="128,2048" \
        MTPLX_CLASS_TIMING_ROWS="2,4,8,16" MTPLX_CLASS_TIMING_ROUNDS="25" \
        MTPLX_CLASS_TIMING_JSON="$OUT_DIR/class-timing.json" \
        ~/.cargo/bin/cargo test --release -p mtplx-engine verify_class_timing \
        -- --ignored --nocapture
}
step class_timing >"$OUT_DIR/class-timing.log" 2>&1
ct=$?
say "class timing rc=$ct"
grep -E "^[0-9]+ rows at|row-stable:" "$OUT_DIR/class-timing.log" | head -20

# ---------------------------------------------------------------- 3. the sweep, quiet
say "--- 3/3 width sweep, 8 rounds ---"
# Release the model-load lock FIRST. sampled_spec_arm.py takes it itself, and holding it here
# made the child wait on its own parent: "another holder kept the lock past the ceiling", an
# hour wasted. Steps 1-2 needed the lock; step 3 must own its own.
if [[ -d "$LOCK" ]] && grep -q "pid $$\$" "$LOCK/owner" 2>/dev/null; then
    rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
    say "lock released for the sweep (re-taken by the driver itself)"
fi
OUT_DIR="$OUT_DIR/sweep" ROUNDS=8 step bash "$WORKTREE/rust/tools/parity/width_sweep_window.sh"
sw=$?
say "width sweep rc=$sw -> $OUT_DIR/sweep"

# ---------------------------------------------------------------- the ledger
say "--- ledger ---"
"$PY" - "$OUT_DIR" "$BASE" <<'EOF'
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
def served(label, mode="greedy"):
    p = out / f"parity-{label}.log"
    if not p.exists():
        return None
    hit = re.search(r"(\d+) tokens in ([\d.]+)s(?: \((.*)\))?", p.read_text())
    if not hit:
        return None
    tokens, seconds, acc = int(hit.group(1)), float(hit.group(2)), hit.group(3)
    ms = 1000.0 * seconds / tokens if tokens else 0.0
    return {"tokens": tokens, "ms_per_token": round(ms, 3), "acceptance": acc}
print(f"{'parity arm':14s} {'mode':8s} {'ms/token':>9s}  acceptance")
for label in ("ar", "w4", "w6", "w8"):
    got = served(label)
    if got:
        print(f"{label:14s} {'greedy':8s} {got['ms_per_token']:9.3f}  {got['acceptance']}")
ct = out / "class-timing.json"
if ct.exists():
    d = json.load(open(ct))
    print("\nclass timing, whole ms by rows (the two must be reconcilable):")
    for hist in sorted({h["history"] for h in d["histories"]}):
        line = {h["rows"]: h["items"]["whole"]["median_ms"]
                for h in d["histories"] if h["history"] == hist}
        rows = sorted(line)
        slope = (line[rows[-1]] - line[rows[0]]) / (rows[-1] - rows[0]) if len(rows) > 1 else 0
        implied1 = line[rows[0]] - slope * (rows[0] - 1)
        print(f"  history {hist}: " + " ".join(f"{r}rows={line[r]:.3f}" for r in rows) +
              f"  slope {slope:.3f} ms/row  implied 1-row {implied1:.3f}")
EOF
say "=== done, $OUT_DIR ==="
