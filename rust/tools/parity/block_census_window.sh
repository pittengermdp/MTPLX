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
# Refuses ports 8000/8003 and writes no thermal setting. A TERM or INT ends the window at once: the census
# is stopped, with the reference it has running, before the lock goes back and production is restored.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
RS="${RS:-$WORKTREE/rust/target/release/mtplx-rs}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
PRIORITY="$HOME/.mtplx/locks/m5-window-priority"
SERVE_LABEL="com.pittengermdp.mtplx-qwen4-serve"
SERVE_PLIST="$HOME/Library/LaunchAgents/$SERVE_LABEL.plist"
WIDTH="${1:-4}"
# Both sides of the ranking must generate this many tokens: it is `--steps` for the Python traces and
# `--max-tokens` for the port trace. Kept in one variable so the two cannot drift apart.
STEPS="${STEPS:-16}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/fullpack-20261219}"
DIR="$OUT_DIR/block$WIDTH"
LOG="$OUT_DIR/block-census-$STAMP.log"
MIN_FREE_GIB="${MIN_FREE_GIB:-30}"

mkdir -p "$DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== block census $STAMP, width $WIDTH, into $DIR ==="

# ---------------------------------------------------------------- what artifact this window will rank against
# The `--against` pass compares each pin's Python trace with the port's, so a window that reaches the lock
# without a port binary spends 49 pack loads and then dies on a FileNotFoundError -- which is exactly what
# `block-census-20261224-132006` did, at 13:20:48, one probe in. Refuse here, before the lock and before
# production is evicted, and name the artifact the verdict will belong to.
if [[ ! -x "$RS" ]]; then
    say "abort: $RS is not executable. Set RS= to a built mtplx-rs, or build it from this tree."
    exit 1
fi
say "provenance: binary $RS sha256 $(shasum -a 256 "$RS" | cut -d' ' -f1) mtime $(stat -f '%Sm' -t '%Y-%m-%dT%H:%M:%S' "$RS")"
dirty=""
if [[ -n "$(git -C "$WORKTREE" status --porcelain -- rust/crates rust/Cargo.toml rust/Cargo.lock 2>/dev/null)" ]]; then
    dirty=" (uncommitted Rust sources: the binary is not this commit's)"
fi
say "provenance: tree $(git -C "$WORKTREE" rev-parse HEAD 2>/dev/null || echo 'not a git checkout')$dirty"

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
# the moment a TERM arrived and was gone, with the census still up: the lock went back, production was
# restored beside a pack that was still resident, and the census went on to load one more for every pin.
POLL_S="${POLL_S:-30}"
EVICTED=0
child="" # the step in hand, while one is up: its pid, which is also its process group
step() { # run "$@" as the step in hand, and return its exit code
    # In the background and waited for, because bash acts on a signal only when the command in hand
    # returns. In a process group of its own, which is what `set -m` gives a background command, because
    # a TERM to kl_bisect.py alone leaves the reference.py it started, which is what holds the pack.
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
    rm -f "$QUEUED/block-census-$$"
}
trap release EXIT
# A stop can land inside a step whose output goes to a file of its own. Point this shell's output back at
# the window's log first, so that the stop and what is given back are written where the rest of the run is.
trap 'exec >>"$LOG" 2>&1; say "stopped by TERM"; exit 143' TERM
trap 'exec >>"$LOG" 2>&1; say "stopped by INT"; exit 130' INT

: > "$QUEUED/block-census-$$"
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
printf 'block-census %s pid %s\n' "$STAMP" "$$" >"$LOCK/owner"
say "lock taken; free $(free_gib) GiB"

unset MTPLX_MAX_POWER MTPLX_MAX_FANS MTPLX_FAN_MODE MTPLX_MAX_GPU_FREQ 2>/dev/null || true
EVICTED=1 # before the eviction, not after it: a stop between the two must still put production back
launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
sleep 5
say "production evicted; free $(free_gib) GiB"

cd "$WORKTREE" || exit 1
# ---------------------------------------------------------------- pass 1: which pins move at all
say "--- every pin, block width $WIDTH ---"
PYTHONPATH="$WORKTREE" step "$PY" -u rust/tools/parity/kl_bisect.py \
    --pack "$PACK" --cases "$OUT_DIR/cases-short.json" --out-dir "$DIR" --steps "$STEPS" \
    --min-free-gib 22 \
    --extra="--block-width" --extra="$WIDTH" >"$DIR/pass1.log" 2>&1
say "census pass 1 rc=$?; rows $(wc -l <"$DIR/results.jsonl")"
if [[ ! -s "$DIR/results.jsonl" ]]; then
    say "abort: pass 1 wrote no rows, so there is nothing to rank and no movers to report"
    exit 1
fi

# ---------------------------------------------------------------- the port's own trace, at the same width
# `--against` is a path to a trace, and nothing else in this window makes one. The full-pack window runs the
# same three steps in this order (port trace between its passes); this window had the flag without the step.
# The width has to match `--extra=--block-width`: an AR trace would rank every pin against a different
# arm than the one being censusd, and every `ref_identical` column would be wrong rather than missing.
say "--- port trace, block width $WIDTH ---"
# `py-bare.json` is Python in process, where the fused expert lane is off; the port's is on unless told.
step env MTPLX_QWEN4_MOE_COALESCED=0 "$RS" parity --pack "$PACK" --reference "$DIR/py-bare.json" --trace \
    --max-tokens "$STEPS" --block-width "$WIDTH" --out "$DIR/rs.json" >"$DIR/port-trace.log" 2>&1
say "port trace rc=$?; rs.json $( [[ -s "$DIR/rs.json" ]] && echo present || echo MISSING )"

# ---------------------------------------------------------------- pass 2: rank them against the port
# Reuses every trace pass 1 laid down (`if not trace.exists()`), so this pass costs comparisons, not loads.
# Without a port trace the ranking is skipped rather than faked: pass 1's movers are the window's headline
# answer, and a row that ranks against nothing reads the same as a row that matched nothing.
if [[ -s "$DIR/rs.json" ]]; then
    say "--- every pin again, ranked against the port ---"
    PYTHONPATH="$WORKTREE" step "$PY" -u rust/tools/parity/kl_bisect.py \
        --pack "$PACK" --cases "$OUT_DIR/cases-short.json" --out-dir "$DIR" --steps "$STEPS" \
        --min-free-gib 22 --against "$DIR/rs.json" \
        --extra="--block-width" --extra="$WIDTH" >"$DIR/pass2.log" 2>&1
    say "census pass 2 rc=$?; rows $(wc -l <"$DIR/results.jsonl")"
else
    say "skipping the ranked pass: no port trace, so rows keep their Python-base verdict only"
fi

say "--- which pins moved on this arm ---"
# The last summary of this window is what a reader quotes, so it answers two separate questions: did the
# census run at all, and did the ranking land. `0 probes, 0 movers:` is the cleanest-looking answer the
# instrument can print while having measured nothing, which is how the 13:20 failure read as a result.
python3 - "$DIR/results.jsonl" "$DIR/rs.json" <<'EOF'
import json, sys
seen = {}
for line in open(sys.argv[1]):
    row = json.loads(line)
    seen[row["label"]] = row
if not seen:
    print("NO PROBES RECORDED: results.jsonl is empty, so nothing below is a verdict")
    raise SystemExit(1)
movers = sorted(r["variable"] for r in seen.values()
                if r["moved"] and not r["variable"].startswith("group-"))
ranked = sum(1 for r in seen.values() if r.get("against"))
print(f"{len(seen)} probes, {len(movers)} movers; {ranked}/{len(seen)} rows ranked against the port")
if not ranked:
    print("  (no row carries a reference: the movers stand, the port comparison did not run)")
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
