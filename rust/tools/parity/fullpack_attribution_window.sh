#!/bin/bash
# The full-pack attribution window.
#
# Confirms on the 48-layer model what the 4-layer slice detected, and takes a greedy
# verify round apart by class. All of it needs the 35B pack resident, so production is
# evicted once rather than per experiment.
#
# It is driven by the slice census rather than re-probing every pin. On the slice, 46 of
# the 49 stock.env variables left the model's numbers bit-identical; the ones that did not
# are re-tested here at full depth, plus two group probes that make the shallow result
# either conclusive or expensively wrong:
#
#   group-rest  -- every pin except the known movers. Bit-identical to bare here and the
#                  46 are irrelevant at any depth, and no further bisection is owed. Not
#                  identical, and the interaction is real and gets bisected.
#   group-known -- the movers together. Should land on the stock arm; the slice says it
#                  does, with mean KL exactly 0.0 over 96 steps.
#
# Why depth is the thing being checked: the same lane difference measures 2.09e-07 on a
# 4-layer slice against 3.438e-02 on the full pack, so a shallow pack detects a lane and
# does not rank one.
#
# Three arms, because the census showed lanes that only fire in one of them. The two GDN
# recurrence lanes are inert on a 10-token prompt and move numbers on an 8K one, so a
# short-prompt-only census under-reports. The block drafter cannot run on a slice at all
# (its taps sit at layers 19-35 and check_target refuses), so the verify-path lanes are
# only reachable here.
#
# Resumable: kl_bisect skips any configuration whose trace is already on disk, so a
# laptop that sleeps mid-window resumes where it stopped instead of restarting.
# Production is restored in an EXIT trap, including on a failure part way through. A TERM or INT ends the
# window at once: the step in hand is stopped, with whatever it started, before the lock goes back and
# production is restored.
#
#   bash rust/tools/parity/fullpack_attribution_window.sh [census-results.jsonl] [long-cases.json] [short-cases.json]
#
# Refuses ports 8000/8003 and writes no thermal setting.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
# Not the machine-wide target directory: `~/.cargo-target/release/mtplx-rs` holds
# whichever worktree built there last, and this window does not build. Use this
# tree's own artifact, and refuse rather than serve a foreign engine.
RS="${RS:-$WORKTREE/rust/target/release/mtplx-rs}"
# The build and the binary must agree on a target directory: RS names this tree's own, so
# `cargo` has to write there. Without this a window that builds logs the sha of one artifact
# and execs whatever another tree left in the shared directory.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORKTREE/rust/target}"
CENSUS="${1:-/tmp/sl/bisect/results.jsonl}"
LONG_CASES="${2:-/tmp/sl/cases-long.json}"
SHORT_CASES="${3:-/tmp/sl/cases4.json}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
PRIORITY="$HOME/.mtplx/locks/m5-window-priority"
SERVE_LABEL="com.pittengermdp.mtplx-qwen4-serve"
SERVE_PLIST="$HOME/Library/LaunchAgents/$SERVE_LABEL.plist"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/fullpack-$STAMP}"
LOG="$OUT_DIR/window.log"
OWNER="fullpack-attribution $STAMP pid $$"
MIN_FREE_GIB="${MIN_FREE_GIB:-30}"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }

say "=== window opened $STAMP ==="
say "out $OUT_DIR"
say "binary $RS sha256 $(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)"
for required in "$RS" "$CENSUS" "$LONG_CASES"; do
    if [[ ! -e "$required" ]]; then
        say "abort: $required missing"
        exit 1
    fi
done

free_gib() {
    # vm_stat's counters are page multiples and this Mac's page size is 16384, so read it
    # from the header; a hardcoded 4096 reads free memory four times too low.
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

# The mover list is data, not a guess: read it out of the census that found them.
# Deduplicated in first-seen order, because a census file merged from two prompt lengths
# reports the same variable once per arm and a repeat would re-load the pack for it.
read -r -a MOVERS < <(python3 - "$CENSUS" <<'EOF'
import json, sys
seen, order = set(), []
for line in open(sys.argv[1]):
    row = json.loads(line)
    if row.get("moved") and not row["label"].split(":", 1)[1].startswith("group-"):
        name = row["variable"]
        if name not in seen:
            seen.add(name)
            order.append(name)
print(*order)
EOF
)
say "census $CENSUS reports ${#MOVERS[@]} movers: ${MOVERS[*]}"
if (( ${#MOVERS[@]} == 0 )); then
    say "abort: the census recorded no movers, so there is nothing to confirm"
    exit 1
fi
MOVER_CSV="$(printf '%s,' "${MOVERS[@]}")"
MOVER_CSV="${MOVER_CSV%,}"
MOVER_NOT=""
for m in "${MOVERS[@]}"; do MOVER_NOT+="!$m,"; done
MOVER_NOT="${MOVER_NOT%,}"
say "probes: singles over the movers, group known:$MOVER_CSV and group rest:*,${MOVER_NOT}"

# ---------------------------------------------------------------- leaving, at the end or by a stop
# One way out, whatever the window is doing. A stop (TERM or INT) exits, and the EXIT trap undoes what is
# held: the step in hand, the lock, production's eviction.
#
# It was `trap release EXIT`, set once the lock was held. Bash ran `release` the moment a TERM arrived and
# was gone, with the step still up: the lock went back and production was restored beside a pack that was
# still resident, and a bisect went on to load one more for every probe.
POLL_S="${POLL_S:-30}"
EVICTED=0
child="" # the step in hand, while one is up: its pid, which is also its process group
step() { # run "$@" as the step in hand, and return its exit code
    # In the background and waited for, because bash acts on a signal only when the command in hand
    # returns. In a process group of its own, which is what `set -m` gives a background command, because
    # a TERM to cargo, to kl_bisect.py or to a subshell alone leaves what it started, which is what holds the
    # pack. A function given to it runs in a shell of its own.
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
        rm -f "$LOCK/owner"
        rmdir "$LOCK" 2>/dev/null
        say "lock released"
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
}
trap release EXIT
# A stop can land inside a step whose output goes to a file of its own. Point this shell's output back at
# the window's log first, so that the stop and what is given back are written where the rest of the run is.
trap 'exec >>"$LOG" 2>&1; say "stopped by TERM"; exit 143' TERM
trap 'exec >>"$LOG" 2>&1; say "stopped by INT"; exit 130' INT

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
    elif [[ -d "$QUEUED" ]] && [[ -n "$(ls -A "$QUEUED" 2>/dev/null)" ]]; then
        say "waiting: queued lanes ahead ($(ls "$QUEUED" | tr '\n' ' '))"
    elif (( $(date +%s) - start > 21600 )); then
        say "give up: six hours without entering"
        exit 1
    else
        have="$(free_gib)"
        if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' \
            "$have" "$MIN_FREE_GIB"; then
            if mkdir "$LOCK" 2>/dev/null; then break; fi
            say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        else
            say "waiting: free ${have} GiB < ${MIN_FREE_GIB} GiB (production still resident)"
        fi
    fi
    step sleep "$POLL_S" # as a step, so a stop does not wait the poll out
done
printf '%s\n' "$OWNER" >"$LOCK/owner"
say "lock taken as $OWNER"

# Record production's environment BEFORE evicting it; reading it after the kill returns
# nothing, which sent one bisect down the wrong axis on 2026-12-19.
pid="$(pgrep -f "mtplx.server.openai" | head -1 || true)"
if [[ -n "$pid" ]]; then
    ps eww -p "$pid" | tr ' ' '\n' | grep '^MTPLX_' >"$OUT_DIR/production.env" || true
    say "production set $(wc -l <"$OUT_DIR/production.env") MTPLX_ variables"
else
    : >"$OUT_DIR/production.env"
    say "production serve pid not found before eviction"
fi
unset MTPLX_MAX_POWER MTPLX_MAX_FANS MTPLX_FAN_MODE MTPLX_MAX_GPU_FREQ 2>/dev/null || true

EVICTED=1 # before the eviction, not after it: a stop between the two must still put production back
launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
sleep 5
say "production evicted; free $(free_gib) GiB"

cd "$WORKTREE" || exit 1
cp "$SHORT_CASES" "$OUT_DIR/cases-short.json" 2>/dev/null || {
    say "abort: $SHORT_CASES missing, cannot match the recorded h2h prompts"
    exit 1
}
cp "$LONG_CASES" "$OUT_DIR/cases-long.json"

# ---------------------------------------------------------------- class timing
say "--- 1/5 verify_class_timing: the greedy verify round, by class ---"
say "    (it refuses to report a number unless row-stable kernels ran: kernel_calls up,"
say "     row_fallbacks and proofs_failed flat)"
# cargo must run from `rust/`: that is where `.cargo/config.toml` carries the prebuilt-MLX
# settings, and from the worktree root there is no manifest at all. On 2026-12-19 this step
# exited 101 in no time flat with "could not find Cargo.toml", and the window carried on
# because the bisect arms do not need cargo.
class_timing() { # as a step it has a shell of its own, so the `cd` and the PATH stay inside it
    cd "$WORKTREE/rust" || exit 1
    export PATH="$HOME/.cargo/bin:$PATH"
    MTPLX_CLASS_TIMING_PACK="$PACK" \
        MTPLX_CLASS_TIMING_HISTORY="128,2048" \
        MTPLX_CLASS_TIMING_ROWS="4,8" \
        MTPLX_CLASS_TIMING_ROUNDS="20" \
        MTPLX_CLASS_TIMING_JSON="$OUT_DIR/class-timing.json" \
        ~/.cargo/bin/cargo test --release -p mtplx-engine \
        verify_class_timing -- --ignored --nocapture
}
step class_timing >"$OUT_DIR/class-timing.log" 2>&1
say "class timing rc=$? -> $OUT_DIR/class-timing.json"

# ---------------------------------------------------------------- short AR arm
run_arm() { # tag pack cases steps label [extra reference.py flags...]
    local tag="$1" pack="$2" cases="$3" steps="$4" label="$5"
    shift 5
    local dir="$OUT_DIR/$tag"
    local -a extra=("$@")
    # Each reference.py flag reaches kl_bisect as its own --extra, in the `--extra=VALUE`
    # form so a value that itself starts with `--` is not read as another option. An empty
    # optional would forward "" as Python's argv, so nothing is emitted when there are none.
    local -a extra_args=()
    local item
    for item in ${extra[@]+"${extra[@]}"}; do extra_args+=(--extra="$item"); done
    mkdir -p "$dir"
    say "--- $tag ($label): pass 1, traces ---"
    PYTHONPATH="$WORKTREE" step "$PY" -u rust/tools/parity/kl_bisect.py \
        --pack "$pack" --cases "$cases" --out-dir "$dir" --steps "$steps" \
        --min-free-gib 22 --only "${MOVER_CSV}" \
        --group "known:${MOVER_CSV}" --group "rest:*,${MOVER_NOT}" \
        ${extra_args[@]+"${extra_args[@]}"} >"$dir/pass1.log" 2>&1
    say "$tag pass 1 rc=$?; traces $(ls "$dir"/py-*.json 2>/dev/null | wc -l)"
    say "--- $tag: port trace ---"
    # `py-bare.json` is Python in process, where the fused expert lane is off; the port's is on unless told.
    step env MTPLX_QWEN4_MOE_COALESCED=0 "$RS" parity --pack "$pack" --reference "$dir/py-bare.json" --trace \
        --max-tokens "$steps" --out "$dir/rs.json" >"$dir/port-trace.log" 2>&1
    say "$tag port trace rc=$?"
    say "--- $tag: pass 2, ranked against the port ---"
    PYTHONPATH="$WORKTREE" step "$PY" -u rust/tools/parity/kl_bisect.py \
        --pack "$pack" --cases "$cases" --out-dir "$dir" --steps "$steps" \
        --min-free-gib 22 --against "$dir/rs.json" --only "${MOVER_CSV}" \
        --group "known:${MOVER_CSV}" --group "rest:*,${MOVER_NOT}" \
        ${extra_args[@]+"${extra_args[@]}"} >"$dir/pass2.log" 2>&1
    say "$tag pass 2 rc=$?"
    # The stock cell, so the window records the agreement it ranks against instead of
    # carrying a note forward.
    say "--- $tag: python stock arm ---"
    stock_arm() { # as a step it has a shell of its own, so stock.env stays inside it
        set -a
        . rust/tools/parity/stock.env
        set +a
        PYTHONPATH="$WORKTREE" "$PY" rust/tools/parity/reference.py --pack "$pack" \
            --cases "$cases" --max-tokens "$steps" --trace --out "$dir/py-stock.json" \
            ${extra[@]+"${extra[@]}"}
    }
    step stock_arm >"$dir/stock-arm.log" 2>&1
    PYTHONPATH="$WORKTREE" "$PY" rust/tools/parity/compare_kl.py \
        --stock "$dir/py-stock.json" --candidate "$dir/rs.json" \
        >"$dir/stock-vs-port.log" 2>&1
    say "$tag stock vs port: $(tail -1 "$dir/stock-vs-port.log")"
}

run_arm ar-short "$PACK" "$OUT_DIR/cases-short.json" 24 "AR, h2h prompts"
run_arm ar-long "$PACK" "$OUT_DIR/cases-long.json" 8 "AR, 8K and 2.7K prompts"

# ------------------------------------------------------- block drafter arm
# The verify path. reference.py records per-forward rows here rather than traced steps,
# so the KL is unavailable and detection rides the numbers digest -- which is why
# fingerprints() covers the `forwards` layout at all.
run_arm block4 "$PACK" "$OUT_DIR/cases-short.json" 16 "block-drafter width 4" \
    --block-width 4

say "=== window work done ==="
say "produced: $(cd "$OUT_DIR" && ls -1 */*.jsonl class-timing.json 2>/dev/null | tr '\n' ' ')"
