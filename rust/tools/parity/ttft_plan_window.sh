#!/bin/bash
# Does the tile-plan fix (#45) change served time to first token, and is the answer bigger than the noise?

# Why this is a separate window rather than a line in the port-flag sweep. #45 moved which tiling a paired
# gate+up launch asks for. Interleaved at the kernel level that is worth -15.6% at 12,288 routed rows and
# -12.9% at 16,384, and `MTPLX_PREFILL_CHUNK_SIZE=2048` times top-k 8 is exactly 16,384 -- so every prefill
# chunk of a served request should land on the winning side of the table regardless of prompt length. That is
# a prediction about the served path, and it was measured once already on a machine at load 9-11 where the
# within-arm spread (0.51 s) was larger than the between-arm difference (0.30 s). The honest verdict then was
# "unusable". This window exists to answer it properly: production idle, arms interleaved within each round,
# and the noise floor printed next to every delta instead of underneath it.

# Order of operations matters. Both binaries come from the same shared target directory, built one after the
# other, so nothing else may rebuild while this runs -- hence the model-load lock is taken before the first
# build and held, and the worktree is returned to `origin/main` in the EXIT trap even if it dies.

# Each measurement is its own short-lived process (`ttft_one.py`), because the long-lived drivers on this box
# have been SIGKILLed at 84-94 s from an unidentified cause. A kill costs one cell, and the ledger shows n.
#
#   bash rust/tools/parity/ttft_plan_window.sh
#
# Refuses ports 8000/8003. Writes no thermal setting. `STOP=1`-file checked between cells. A TERM or INT
# ends the window: at once in the queue or in a cell, and when the build in hand ends during a build.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
PRIORITY="$HOME/.mtplx/locks/m5-window-priority"
SERVE_LABEL="com.pittengermdp.mtplx-qwen4-serve"
SERVE_PLIST="$HOME/Library/LaunchAgents/$SERVE_LABEL.plist"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/ttft-plan-$STAMP}"
LOG="$OUT_DIR/window.log"
PORT="${PORT:-8095}"
REPS="${REPS:-2}"
WORDS="${WORDS:-2400 8000}"
# The commit before #45's plan fix. #44 is in its history, so both binaries pair by default and pairing
# cannot be mistaken for the effect being measured.
BEFORE="${BEFORE:-9e66ecc7}"
STOP="${STOP:-$HOME/.mtplx/locks/m5-window-stop-ttft}"
MIN_FREE_GIB="${MIN_FREE_GIB:-45}"
MAX_SWAP_USED_GIB="${MAX_SWAP_USED_GIB:-24}"
EVICT="${EVICT:-1}"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== ttft plan window $STAMP ==="
say "before=$BEFORE after=origin/main words='$WORDS' reps=$REPS port=$PORT"
say "to stop cleanly between cells: touch $STOP"
for need in "$CARGO" "$PY"; do [[ -x "$need" ]] || { say "abort: $need missing"; exit 1; }; done
[[ "$PORT" != 8000 && "$PORT" != 8003 ]] || { say "abort: $PORT is a production port"; exit 1; }
cd "$WORKTREE" || exit 1
git cat-file -e "$BEFORE^{commit}" || { say "abort: $BEFORE is not a commit here"; exit 1; }

free_gib() {
    vm_stat | "$PY" -c '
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

swap_used_gib() {
    sysctl -n vm.swapusage 2>/dev/null | "$PY" -c '
import re, sys
hit = re.search(r"used = ([\d.]+)M", sys.stdin.read())
# -1, not 0, when the reading is missing: `memory_pressure` is blind to swap, so this is the only
# gate that sees a swap storm. A missing reading that looks clean makes the gate unable to fail.
print(round(float(hit.group(1)) / 1024, 1) if hit else -1.0)'
}

room() {
    "$PY" -c 'import sys;sys.exit(0 if float(sys.argv[1])>=float(sys.argv[2]) and 0<=float(sys.argv[3])<=float(sys.argv[4]) else 1)' \
        "$(free_gib)" "$MIN_FREE_GIB" "$(swap_used_gib)" "$MAX_SWAP_USED_GIB"
}

restore_worktree() { git switch -q --detach refs/remotes/origin/main 2>/dev/null; }

# ---------------------------------------------------------------- leaving, at the end or by a stop
# One way out, whatever the window is doing. A stop (TERM or INT) exits, and the EXIT trap undoes what is
# held: the cell in hand, the checkout, production's eviction, the lock, the queue marker.
#
# It was `trap release EXIT TERM INT`. A trap that only cleans up returns to the script: a TERM gave the
# lock back, restored production, and the window went on to its next build or cell with no lock, beside
# production. In the queue the same TERM removed the marker and left the window waiting, to take the lock
# later with nothing in the queue to say so.
POLL_S="${POLL_S:-30}"
EVICTED=0
MOVED=0  # 1 once this window has switched the checkout away from origin/main
child="" # the queue's poll, then the cell in hand, while each is up
release() {
    trap '' TERM INT # a second stop must not cut this short with the lock still held
    if [[ -n "$child" ]]; then
        # First, and before production comes back: the eviction exists so two packs are never resident at
        # once. TERM, on which the cell stops the server it started; then 45 s; then KILL: the lock is not
        # kept for a process that will not go.
        kill "$child" 2>/dev/null
        for _ in $(seq 1 45); do kill -0 "$child" 2>/dev/null || break; sleep 1; done
        kill -9 "$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    # Only a checkout this window moved. This ran on every exit, the queue included, where the checkout
    # belongs to whichever window holds the lock and may be building from it.
    if [[ "$MOVED" == "1" ]]; then restore_worktree; fi
    if [[ "$EVICTED" == "1" ]]; then
        say "restoring production serve"
        launchctl bootstrap "gui/$(id -u)" "$SERVE_PLIST" >/dev/null 2>&1
        for _ in $(seq 1 90); do
            curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | grep -q '"ok":true' && break
            sleep 10
        done
        say "production: $(curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | head -c 120)"
    fi
    # `pid N` to the end of the line: `pid 249` is the start of `pid 2493`.
    if [[ -d "$LOCK" ]] && grep -q "pid $$\$" "$LOCK/owner" 2>/dev/null; then
        rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; say "lock released"
    fi
    rm -f "$QUEUED/ttft-plan-$$"
}
trap release EXIT
trap 'say "stopped by TERM"; exit 143' TERM
trap 'say "stopped by INT"; exit 130' INT

: > "$QUEUED/ttft-plan-$$"
start="$(date +%s)"
while :; do
    if [[ -e "$STOP" ]]; then say "abort: stop file present at entry"; exit 1
    elif [[ -d "$PRIORITY" ]] && [[ -n "$(ls -A "$PRIORITY" 2>/dev/null)" ]]; then
        say "waiting: priority flag present ($(ls "$PRIORITY" | tr '\n' ' '))"
    elif (( $(date +%s) - start > 21600 )); then
        say "give up: six hours waiting"; rm -f "$QUEUED/ttft-plan-$$"; exit 1
    elif ! [[ -d "$LOCK" ]] && room; then
        if mkdir "$LOCK" 2>/dev/null; then break; fi
        say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    else
        [[ -d "$LOCK" ]] && say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        free="$(free_gib)"; swap="$(swap_used_gib)"
        "$PY" -c 'import sys;sys.exit(0 if float(sys.argv[1])<float(sys.argv[2]) or not 0<=float(sys.argv[3])<=float(sys.argv[4]) else 1)' \
            "$free" "$MIN_FREE_GIB" "$swap" "$MAX_SWAP_USED_GIB" \
            && say "waiting: free $free GiB (floor $MIN_FREE_GIB), swap $swap GiB (ceiling $MAX_SWAP_USED_GIB; negative means unreadable)"
    fi
    # In the background and waited for, so a stop does not wait the poll out.
    sleep "$POLL_S" &
    child=$!
    wait "$child"
    child=""
done
printf 'ttft-plan %s pid %s\n' "$STAMP" "$$" >"$LOCK/owner"
say "lock taken; free $(free_gib) GiB; swap $(swap_used_gib) GiB; load $(uptime | sed 's/.*averages: //')"

if [[ "$EVICT" == "1" ]] && curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then
    say "evicting production serve: TTFT at the 50 ms scale is not measurable beside a resident 23 GiB model"
    # Before the bootout, not after the waits that follow it: a stop in between has to bring it back.
    EVICTED=1
    launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
    for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
    sleep 15
    say "production down; free $(free_gib) GiB; swap $(swap_used_gib) GiB"
fi

# ---------------------------------------------------------------- build both binaries
# Same shared target directory, one after the other: only two files differ between the commits, so each
# build is incremental. The binary is copied out immediately because the next build overwrites it in place.
#
# The builds stay in the foreground, so a stop shows when the build in hand ends, and nothing follows it. A
# build is not killed: cargo does not pass a TERM on to the compilers it started, and they would go on
# writing to the shared target directory after the lock had gone back.
say "--- building before ($BEFORE) ---"
MOVED=1
git switch -q --detach "$BEFORE" || { say "abort: cannot detach at $BEFORE"; exit 1; }
( cd "$WORKTREE/rust" && "$CARGO" build --release -p mtplx-cli ) || { say "abort: before build failed"; exit 1; }
cp "$HOME/.cargo-target/release/mtplx-rs" "$OUT_DIR/rs-before"
git switch -q --detach refs/remotes/origin/main || { say "abort: cannot return to trunk"; exit 1; }
say "--- building after (origin/main) ---"
( cd "$WORKTREE/rust" && "$CARGO" build --release -p mtplx-cli ) || { say "abort: after build failed"; exit 1; }
cp "$HOME/.cargo-target/release/mtplx-rs" "$OUT_DIR/rs-after"
SHA_BEFORE="$(shasum -a 256 "$OUT_DIR/rs-before" | cut -c1-16)"
SHA_AFTER="$(shasum -a 256 "$OUT_DIR/rs-after" | cut -c1-16)"
say "rs-before sha $SHA_BEFORE   rs-after sha $SHA_AFTER"
[[ "$SHA_BEFORE" != "$SHA_AFTER" ]] || { say "abort: the two builds are the same bytes"; exit 1; }

# `${n:-0}` rather than `|| echo 0`. `grep -c` prints "0" *and* exits 1 when nothing matched, so the
# fallback appended a second line, and the validity block consumes it with int() -- on a machine that
# never slept (the ordinary case) that raised and validity.json was never written.
sleep_markers() { local n; n=$(pmset -g log 2>/dev/null | grep -c "Entering Sleep"); printf '%s' "${n:-0}"; }
SLEEPS_BEFORE="$(sleep_markers)"

# ---------------------------------------------------------------- the cells
# A B B A within each round, so a slow drift across the window cannot be read as an arm effect.
i=0
for words in $WORDS; do
    for rep in $(seq 1 "$REPS"); do
        for arm in A B B A; do
            [[ -e "$STOP" ]] && { say "stop file present: halting"; break 3; }
            i=$((i + 1))
            case "$arm" in
                A) bin="$OUT_DIR/rs-before"; label=before ;;
                B) bin="$OUT_DIR/rs-after"; label=after ;;
            esac
            "$PY" "$WORKTREE/rust/tools/parity/ttft_one.py" --binary "$bin" --pack "$PACK" \
                --port "$PORT" --words "$words" --out "$OUT_DIR/cell-$(printf '%02d' $i)-$words-$label.json" \
                >/dev/null &
            child=$!
            # In the background and waited for, so a stop reaches the cell: see `release`.
            wait "$child"
            rc=$?
            child=""
            printf 'cell %02d words=%s arm=%s rc=%s %s\n' "$i" "$words" "$label" "$rc" "$(date '+%H:%M:%S')" \
                >>"$OUT_DIR/cells.txt"
            say "cell $i words=$words $label rc=$rc"
            sleep 8
        done
    done
done
SLEEPS_AFTER="$(sleep_markers)"
say "pmset sleep entries before/after: $SLEEPS_BEFORE / $SLEEPS_AFTER"

# ---------------------------------------------------------------- the ledger
"$PY" - "$OUT_DIR" "$SLEEPS_BEFORE" "$SLEEPS_AFTER" "$SHA_BEFORE" "$SHA_AFTER" <<'EOF'
import json, statistics as st, sys
from pathlib import Path

out, before, after, sha_b, sha_a = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
cells = []
for f in sorted(out.glob("cell-*.json")):
    try:
        cells.append(json.loads(f.read_text()))
    except Exception as error:
        print(f"unreadable {f.name}: {error}")
usable = [c for c in cells if c.get("usable")]
print(f"{len(cells)} cells, {len(usable)} usable, {len(cells) - len(usable)} refused")

groups = {}
for c in usable:
    groups.setdefault((c["words"], c["binary"].split("-")[-1]), []).append(c)
words = sorted({w for w, _ in groups})
print(f"\n{'words':>7s}  {'arm':7s} {'n':>2s} {'median ttft':>12s} {'spread':>8s}  digests")
for w in words:
    for arm in ("before", "after"):
        rows = groups.get((w, arm), [])
        if not rows:
            continue
        v = [r["ttft_s"] for r in rows if r["ttft_s"]]
        if not v:
            continue
        shas = sorted({r["sha"] for r in rows})
        pt = sorted({str(r.get("prompt_tokens")) for r in rows})
        print(f"{w:7d}  {arm:7s} {len(v):2d} {st.median(v):12.4f} {max(v)-min(v):8.4f}  {len(shas)} digest(s) {shas[:1]} prompt_tokens={pt}")

print("\ndelta and the noise it has to beat:")
verdicts = []
# A spread from one cell per arm is zero by construction, so "RESOLVED" there is a threshold nobody
# measured. This window exists because the first pass reported a 0.30 s difference against a 0.51 s
# within-arm spread; the same arithmetic with n=1 declares a 0.0001 s difference resolved.
MIN_PER_ARM = 2
for w in words:
    b = [r["ttft_s"] for r in groups.get((w, "before"), []) if r["ttft_s"]]
    a = [r["ttft_s"] for r in groups.get((w, "after"), []) if r["ttft_s"]]
    if not b or not a:
        print(f"  {w:6d}  no comparison (an arm is empty)")
        continue
    mb, ma = st.median(b), st.median(a)
    delta = ma - mb
    if len(b) < MIN_PER_ARM or len(a) < MIN_PER_ARM:
        print(f"  {w:6d}  before {mb:.4f} (n={len(b)})  after {ma:.4f} (n={len(a)})  delta {delta:+.4f} s "
              f"-> n below {MIN_PER_ARM} per arm, no noise floor to beat")
        continue
    spread = max(max(b) - min(b), max(a) - min(a))
    verdict = "RESOLVED" if abs(delta) > spread else "inside the noise floor"
    verdicts.append((w, abs(delta), spread, verdict))
    print(f"  {w:6d}  before {mb:.4f}  after {ma:.4f}  delta {delta:+.4f} s ({100*delta/mb:+.1f}%)  "
          f"largest within-arm spread {spread:.4f} -> {verdict}")

comparable = [w for w in words if groups.get((w, "before")) and groups.get((w, "after"))]
digest_ok = all(len({r["sha"] for r in groups[(w, "before")]} | {r["sha"] for r in groups[(w, "after")]}) == 1
               for w in comparable)
if not comparable:
    # `all()` over an empty sequence is True, which is how a digest gate reads "identical" when nothing
    # was compared -- the same shape as the hash of an empty response matching in both arms.
    digest_ok = None
    print("\nserved text identical across the two builds at every prompt size: no comparable prompt size")
else:
    print(f"\nserved text identical across the two builds at every prompt size: {digest_ok} "
          f"({len(comparable)} size(s) compared)")
(out / "validity.json").write_text(json.dumps({
    "cells": len(cells), "usable": len(usable),
    "sleeps_before": before, "sleeps_after": after, "void_timings": after != before,
    "sha_before": sha_b, "sha_after": sha_a,
    "digests_identical_across_arms": digest_ok,
    "verdicts": [{"words": w, "abs_delta": round(d, 4), "spread": round(s, 4), "call": v}
                 for w, d, s, v in verdicts],
    "note": "a delta smaller than the largest within-arm spread is reported as unresolved, not as a gain",
}, indent=1) + "\n")
EOF

say "=== done, $OUT_DIR ==="
