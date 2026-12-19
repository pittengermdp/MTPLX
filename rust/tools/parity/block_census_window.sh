#!/bin/bash
# Finish the attribution on the arm production actually serves.

# The full-pack window closed the short-prompt AR arm completely: pinning the five known
# lanes is digest-identical to pinning all 49, and pinning the other 44 is digest-identical
# to bare. The other two arms did NOT close: on 8K prompts the five are not sufficient, and
# on the block-drafter arm the other 44 are not inert either (group-rest moved). Production
# serves block-drafted traffic at M = block_size = 8, so the unresolved arm is the one that
# decides the cutover, and it is unresolved because no slice can reach it -- the drafter's
# taps sit at layers 19-35.
#
# This runs every pin as a single probe on the block arm, on the full pack, into the same
# output directory the window used. Existing traces are reused, so the five movers and the
# two groups already measured cost nothing: it loads the pack once per *missing* variable.
#
# The KL is unavailable in this arm by construction -- a speculative run records per-forward
# rows without a logsumexp, so `mean_kl` is None and detection rides the numbers digest.
# That is the semantics kl_bisect.measure() now distinguishes: None means "no comparable
# step", which is a different answer from 0.0.
#
#   bash rust/tools/parity/block_census_window.sh [block-width]
#
# Refuses ports 8000/8003 and writes no thermal setting.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$REPO/.qwen/worktrees/perf}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
PRIORITY="$HOME/.mtplx/locks/m5-window-priority"
SERVE_LABEL="com.pittengermdp.mtplx-qwen4-serve"
SERVE_PLIST="$HOME/Library/LaunchAgents/$SERVE_LABEL.plist"
WIDTH="${1:-4}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/fullpack-20261219}"
DIR="$OUT_DIR/block$WIDTH"
LOG="$OUT_DIR/block-census-$STAMP.log"
MIN_FREE_GIB="${MIN_FREE_GIB:-30}"

mkdir -p "$DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== block census $STAMP, width $WIDTH, into $DIR ==="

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

: > "$QUEUED/block-census-$$"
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
        break
    else
        say "waiting: free $(free_gib) GiB < ${MIN_FREE_GIB} GiB"
    fi
    sleep 30
done
mkdir -p "$(dirname "$LOCK")"
# An atomic grab: `mkdir -p` on a directory that already exists exits 0, so it cannot
# express "I am the holder" and two windows can both believe they own the box.
while ! mkdir "$LOCK" 2>/dev/null; do
    say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    sleep 5
done
printf 'block-census %s pid %s\n' "$STAMP" "$$" >"$LOCK/owner"
say "lock taken; free $(free_gib) GiB"

release() {
    if [[ -d "$LOCK" ]] && grep -q "pid $$" "$LOCK/owner" 2>/dev/null; then
        rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; say "lock released"
    fi
    if ! curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then
        say "restoring production serve"
        launchctl bootstrap "gui/$(id -u)" "$SERVE_PLIST" >/dev/null 2>&1
        for _ in $(seq 1 90); do
            curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | grep -q '"ok":true' && break
            sleep 10
        done
        say "production: $(curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | head -c 140)"
    fi
    rm -f "$QUEUED/block-census-$$"
}
trap release EXIT

unset MTPLX_MAX_POWER MTPLX_MAX_FANS MTPLX_FAN_MODE MTPLX_MAX_GPU_FREQ 2>/dev/null || true
launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
sleep 5
say "production evicted; free $(free_gib) GiB"

cd "$WORKTREE" || exit 1
say "--- every pin, block width $WIDTH ---"
PYTHONPATH="$WORKTREE" "$PY" -u rust/tools/parity/kl_bisect.py \
    --pack "$PACK" --cases "$OUT_DIR/cases-short.json" --out-dir "$DIR" --steps 16 \
    --min-free-gib 22 --against "$DIR/rs.json" \
    --extra="--block-width" --extra="$WIDTH" >"$DIR/census.log" 2>&1
say "census rc=$?; rows $(wc -l <"$DIR/results.jsonl")"

say "--- which pins moved on this arm ---"
python3 - "$DIR/results.jsonl" <<'EOF'
import json, sys
seen = {}
for line in open(sys.argv[1]):
    row = json.loads(line)
    seen[row["label"]] = row
movers = sorted(r["variable"] for r in seen.values()
                if r["moved"] and not r["variable"].startswith("group-"))
print(f"{len(seen)} probes, {len(movers)} movers:")
for name in movers:
    row = next(r for r in seen.values() if r["variable"] == name)
    print(f"  {name:40s} ident={row['identical']}/{row['cases']} "
          f"ref_ident={row.get('ref_identical')}/{row.get('ref_cases')}")
for key in ("group-known", "group-rest"):
    row = seen.get(f"bare:{key}") or next((r for r in seen.values() if r["variable"] == key), None)
    if row:
        print(f"  {key:40s} moved={row['moved']}")
EOF
say "=== done, $DIR ==="
