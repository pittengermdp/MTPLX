#!/bin/bash
# Price Python's fast lanes in milliseconds on the Speed pack, so the port's trunk term can be
# attributed to a lane rather than asserted.

# Why this exists. The trunk term is the dominant part of the port's deficit, and it has only ever
# been attributed by name: "the MoE coalescing lane (1.32-1.38x on the MoE in Python)". Two things
# make that unsafe. The 13.5-15.8 ms Python AR figure that prices it was measured on the Optimized-
# Quality pack, which is an 8-bit pack, while the port's 20.8-25.0 ms figure is the 4-bit Speed pack
# -- different bytes per forward. And the tile kernel the port runs at decode is byte-identical to
# Python's (`the_metal_text_is_pythons`), with `min_rows=1` and both lever gates hardcoded on for
# `lut4_lm` (`mtplx/kernels/prefill_moe_tiles.py:421-449`), so the two engines cannot differ in that
# kernel. Whatever Python has that the port lacks is a *different lane*, and the only honest way to
# find out which one is to turn each off in Python and watch the clock.
#
# The KL bisect already showed which vars move Python's numbers. Numbers and speed are different
# questions: a lane can change bits without buying time, and time without changing bits.
#
# Arms are Python's own server, launched production's way (the runtime venv with production's overlay
# on PYTHONPATH and production's seven exported vars), in `--generation-mode ar` so no drafting lane
# is in the measurement. One env file per arm, differing from the base by exactly one assignment.
# `bench_port_fixes.py` rotates the variant order every round and gates each variant on load, so
# drift cannot be read as a lane. `default` is the yardstick and `all-off` is the positive control:
# if turning every lever off does not move the clock, the instrument is blind and no per-lane zero
# from it means anything.
#
# Production serve is evicted for the window's length (EVICT=0 keeps it up). Not for speed: with it
# resident, macOS had 37.6 of 38.9 GiB of swap in use and jetsam killed the bench driver mid-run with
# `code:low-swap`, while `memory_pressure`'s free percentage -- the number this window first gated on --
# read 93% throughout. Swap use is now a precondition of taking the lock. So is a quiet machine, asked
# with the driver's own gate: the wait for one happens before the lock is taken, never inside it.
#
#   bash rust/tools/parity/lane_speed_window.sh
#
# Refuses ports 8000/8003. Writes no thermal setting.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
OVERLAY="${OVERLAY:-$HOME/.mtplx/overlay-hol/pkg}"
# Not the machine-wide target directory: `~/.cargo-target/release/mtplx-rs` holds
# whichever worktree built there last, and this window does not build. Use this
# tree's own artifact, and refuse rather than serve a foreign engine.
RS="${RS:-$WORKTREE/rust/target/release/mtplx-rs}"
# The build and the binary must agree on a target directory: RS names this tree's own, so
# `cargo` has to write there. Without this a window that builds logs the sha of one artifact
# and execs whatever another tree left in the shared directory.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORKTREE/rust/target}"
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
PRIORITY="$HOME/.mtplx/locks/m5-window-priority"
SERVE_LABEL="com.pittengermdp.mtplx-qwen4-serve"
SERVE_PLIST="$HOME/Library/LaunchAgents/$SERVE_LABEL.plist"
# Production is evicted for the length of the window by default. Not for speed: with it resident macOS
# had 37.6 of its 38.9 GiB of swap used and the kernel jetsam-killed a bench driver outright (rc 137,
# `domain:jetsam code:low-swap`). `memory_pressure`'s free percentage read 93% the whole time, so this
# window's own memory gate could not see the shortage. `EVICT=0` keeps production up.
EVICT="${EVICT:-1}"
MAX_SWAP_USED_GIB="${MAX_SWAP_USED_GIB:-24}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/lane-speed-$STAMP}"
LOG="$OUT_DIR/window.log"
ROUNDS="${ROUNDS:-2}"
PORT="${PORT:-8095}"
MIN_FREE_GIB="${MIN_FREE_GIB:-40}"
BASE_ENV="$WORKTREE/rust/tools/parity/results/fullpack-20261219/production.env"
STOCK_ENV="$WORKTREE/rust/tools/parity/stock.env"

# Each arm: label and the single assignment that distinguishes it from production's defaults.
LANES=(
    "pair-off|MTPLX_FUSED_GATE_UP=0"
    "h32-off|MTPLX_PREFILL_MOE_FUSED_OUT_H32=0"
    "coalesced-off|MTPLX_QWEN4_MOE_COALESCED=0"
    "qproduct-off|MTPLX_QWEN4_QPRODUCT=0"
    "rowstable-off|MTPLX_ROW_STABLE_QPRODUCT=0"
    "ple-fast-off|MTPLX_PLE_FAST_DECODE=0"
    "gdn-defer-off|MTPLX_QWEN4_DEFERRED_GDN_COMMIT=0"
    "qsa-qkv-off|MTPLX_FUSED_QSA_QKV=0"
)
OFF_VALUES=("${LANES[@]#*|}")
# `LANES_CSV=pair-off,coalesced-off` narrows the sweep to the arms that matter, for a rerun with more
# rounds in the time one full pass takes. An unknown name is fatal rather than silently dropped, so a
# typo cannot quietly remove the arm a conclusion rests on.
if [[ -n "${LANES_CSV:-}" ]]; then
    wanted="${LANES_CSV//,/|}"
    filtered=()
    for entry in "${LANES[@]}"; do
        label="${entry%%|*}"
        if [[ "|$wanted|" == *"|$label|"* ]]; then filtered+=("$entry"); fi
    done
    for label in ${LANES_CSV//,/ }; do
        found=0
        for entry in ${filtered[@]+"${filtered[@]}"}; do [[ "${entry%%|*}" == "$label" ]] && found=1; done
        [[ $found -eq 1 ]] || { echo "abort: LANES_CSV names unknown arm '$label'"; exit 1; }
    done
    [[ ${#filtered[@]} -gt 0 ]] || { echo "abort: LANES_CSV matched no arm"; exit 1; }
    LANES=("${filtered[@]}")
fi

mkdir -p "$OUT_DIR/env"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== lane speed window $STAMP ==="
say "worktree $WORKTREE ($(git -C "$WORKTREE" rev-parse --short HEAD 2>/dev/null))"
say "binary $RS sha256 $(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)"
for need in "$RS" "$PY" "$BASE_ENV" "$STOCK_ENV"; do
    [[ -e "$need" ]] || { say "abort: $need missing"; exit 1; }
done
[[ "$PORT" != 8000 && "$PORT" != 8003 ]] || { say "abort: $PORT is a production port"; exit 1; }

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

# ---------------------------------------------------------------- the arm files
cp "$BASE_ENV" "$OUT_DIR/env/default.env"
: >"$OUT_DIR/env/all-off.env"
cat "$BASE_ENV" >>"$OUT_DIR/env/all-off.env"
for entry in "${LANES[@]}"; do
    label="${entry%%|*}"; assign="${entry#*|}"
    { cat "$BASE_ENV"; printf '%s\n' "$assign"; } >"$OUT_DIR/env/$label.env"
    printf '%s\n' "$assign" >>"$OUT_DIR/env/all-off.env"
done
cp "$STOCK_ENV" "$OUT_DIR/env/stock.env"
say "wrote $(( ${#LANES[@]} + 3 )) arm files"

# ---------------------------------------------------------------- what the default arm actually is
# The server stamps its own fast lanes (`mtplx/server/openai.py` -> `fast_lane_env_stamp`), applying each
# key only where the operator exported nothing. So production.env -- seven lines of operator exports -- is
# not the configuration being priced: the default arm runs MOE_COALESCED, QPRODUCT, ROW_STABLE_QPRODUCT,
# PLE_FAST_DECODE and DEFERRED_GDN_COMMIT all set to 1 without a single one appearing in the recorded
# env. Record the effective view, and refuse any arm that assigns the value the process already holds:
# such an arm spends a pack load to measure the same configuration twice, and the table then reads as
# "this lane is worth nothing" for a lane that was never turned off.
CONTRAST_JSON="$OUT_DIR/effective-env.json"
ARMS_ASSIGN=()
for entry in "${LANES[@]}"; do ARMS_ASSIGN+=("${entry#*|}"); done
PYTHONPATH="$WORKTREE" "$PY" "$WORKTREE/rust/tools/parity/lane_env_contrast.py" \
    --pack "$PACK" --base-env "$BASE_ENV" "${ARMS_ASSIGN[@]}" >"$CONTRAST_JSON"
contrast_rc=$?
{
    echo "effective lane configuration (family, stamp, merged view, per-arm contrast) -> $CONTRAST_JSON"
    PYTHONPATH="$WORKTREE" "$PY" - "$CONTRAST_JSON" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if "stamped" not in d:
    print(f"  unresolved: {d.get('error', 'no stamp view')}")
    raise SystemExit(0)
print(f"  family {d['family']}: {len(d['stamped'])} stamped keys, of which the default arm runs:")
for key, value in sorted(d["stamped"].items()):
    won = d["operator_exports"].get(key)
    print(f"    {key}={value}" + (f"  (operator export wins: {won})" if won else ""))
for arm in d["arms"]:
    mark = "NULL CONTRAST" if arm["null_contrast"] else (
        "effective value unknown to this check" if arm.get("unknown_effective") else "real contrast"
    )
    print(f"  arm {arm['arm']:46s} effective-before-arm={arm['effective_without_this_export']} -> {mark}")
PY
} | while IFS= read -r line; do say "$line"; done
# The two non-zero exits of `lane_env_contrast.py` are different facts and must not be treated alike.
# 1 means an arm assigns the value the served process already holds: that arm spends a pack load to measure
# the same configuration twice, so the window is wrong to run it and stops. 2 means the family or the stamp
# could not be resolved at all -- which loses the guarantee but not the measurement, and a window that dies
# on it would be refusing to run anywhere the pack is not a real checkout, including every guard's stand-in
# tree. (It did: an earlier revision of this block collapsed both to `exit 1`, and G8/G9's four lane guards
# went INERT because the window never reached the queue they exercise.)
if [ "$contrast_rc" -eq 1 ]; then
    say "abort: an arm above assigns the value the served process already holds, so it would measure"
    say "       nothing while costing a pack load and a row in the table. Drop it or point it at a lane"
    say "       the default arm actually runs."
    exit 1
fi
if [ "$contrast_rc" -eq 2 ]; then
    say "continuing without the effective view: the family or the stamp could not be resolved, so no"
    say "       arm here is checked for being a null contrast. Read the table with that in mind."
fi

# ---------------------------------------------------------------- the lock
# GiB of swap the kernel currently holds. This is the gate that matters on a 128 GiB Mac running a
# 23 GiB pack: `memory_pressure` reports free percentage from purgeable pages and stayed at 93% while
# swap was 96% full and the driver was being killed.
swap_used_gib() {
    sysctl -n vm.swapusage 2>/dev/null | python3 -c '
import re, sys
hit = re.search(r"used = ([\d.]+)M", sys.stdin.read())
# -1, not 0, when the reading is missing: `memory_pressure` is blind to swap, so this is the only
# gate that sees a swap storm. A missing reading that looks clean makes the gate unable to fail.
print(round(float(hit.group(1)) / 1024, 1) if hit else -1.0)'
}

room() {
    python3 -c 'import sys;sys.exit(0 if float(sys.argv[1])>=float(sys.argv[2]) and 0<=float(sys.argv[3])<=float(sys.argv[4]) else 1)' \
        "$(free_gib)" "$MIN_FREE_GIB" "$(swap_used_gib)" "$MAX_SWAP_USED_GIB"
}

# ---------------------------------------------------------------- the quiet gate, asked before the lock
# The driver times nothing until the machine has been quiet for QUIET_HOLD_S, and it was the only thing
# that asked. This window took the lock on memory and swap alone and then sat in the driver's gate: on
# 2026-12-22 it held the lock from 07:06 for over ten hours at a load over 100 and measured nothing,
# with every build and window that honours the lock standing behind it. The lock says a model load is
# happening now, so the waiting belongs out here.
#
# The numbers are the driver's, named once, and the question is put by the driver's own `wait_quiet`, so
# the check made outside the lock cannot be weaker than the one made inside it. A weaker outer gate takes
# the lock and then waits on the inner one, which is the same fault with an extra step.
QUIET_LOAD="${QUIET_LOAD:-5.0}"
QUIET_GPU="${QUIET_GPU:-12}"
QUIET_HOLD_S="${QUIET_HOLD_S:-90}"
RUN_LOAD="${RUN_LOAD:-7.0}"
# A percentage (the driver's `free_pct`), not gibibytes. The driver was handed MIN_FREE_GIB for this,
# which is the same number, 40, in the wrong unit.
MEM_MIN_PCT="${MEM_MIN_PCT:-40}"
# How long the driver may wait for quiet once the lock is held, at its entry and before each variant; it
# kept its 12 h default. The machine was quiet a moment before, so at entry this only has to outlast the
# window's own preflight load. When it runs out the driver exits, the window ends, and the lock goes back.
QUIET_DEADLINE="${QUIET_DEADLINE:-900}"
POLL_S="${POLL_S:-30}"

# Exit 0 once the machine has stayed quiet for the hold, 1 if it has not by a third as long again.
# The block also takes forced readings (load, gpu or "none", free percent) as further arguments, for
# guard_audit.sh, which runs it as shipped. This function passes none, so the window always judges the
# live machine.
quiet_outside() {
    local limits=("$QUIET_LOAD" "$QUIET_GPU" "$MEM_MIN_PCT" "$QUIET_HOLD_S")
    "$PY" - "$WORKTREE/scripts/bench/qwen4_port" "${limits[@]}" <<'EOF'
import contextlib, io, sys, time
sys.path.insert(0, sys.argv[1])
import bench_port_fixes as driver

load_max, gpu_max, mem_min = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
hold_s = float(sys.argv[5])
forced = sys.argv[6:]
if forced:
    load, mem = float(forced[0]), int(forced[2])
    gpu = None if forced[1] == "none" else int(forced[1])
    driver.load1, driver.gpu_util, driver.free_pct = (lambda: load), (lambda: gpu), (lambda: mem)
    driver.foreign_busy = lambda: False
needs = f"load <= {load_max}, gpu <= {gpu_max}%, free >= {mem_min}%, no other benchmark, held {hold_s:.0f} s"
try:
    # The driver prints a line a minute while it waits. Out here one line an attempt is enough.
    with contextlib.redirect_stdout(io.StringIO()):
        seen = driver.wait_quiet(load_max, gpu_max, mem_min, hold_s, hold_s * 4 / 3)
except TimeoutError as error:
    print(f"{time.strftime('%H:%M:%S')} waiting outside the lock: {error}; needs {needs}", flush=True)
    raise SystemExit(1)
print(f"{time.strftime('%H:%M:%S')} quiet outside the lock: {seen}", flush=True)
EOF
}

# ---------------------------------------------------------------- leaving, at the end or by a stop
# One way out, whatever the window is doing. A stop (TERM or INT) exits, and the EXIT trap undoes what
# is held: the server or driver in hand, production's eviction, the lock, the queue marker. It is in
# place before the marker is written, so nothing this window makes outlives it.
#
# It was `trap release EXIT TERM INT`, set once the lock was held. A trap that only cleans up returns to
# the script: a TERM during the preflight gave the lock back, restored production, and then went on to
# start the driver with no lock, beside production. Before the lock there was no trap at all, which cost
# nothing while the wait lasted seconds; it now lasts as long as the machine is busy.
#
# bash runs a trap when the command in hand returns, so a stop while the quiet gate is being asked can
# take two minutes to show. The driver is waited for in the background for that reason.
EVICTED=0
child="" # the queue's poll, the preflight server, then the driver, while each is up
release() {
    trap '' TERM INT # a second stop must not cut this short with the lock still held
    if [[ -n "$child" ]]; then
        # First, and before production comes back: the eviction exists so two packs are never resident
        # at once. TERM, then 45 s, then KILL: the lock is not kept for a process that will not go.
        kill "$child" 2>/dev/null
        for _ in $(seq 1 45); do kill -0 "$child" 2>/dev/null || break; sleep 1; done
        kill -9 "$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    if [[ "$EVICTED" == "1" ]]; then
        say "restoring production serve"
        launchctl bootstrap "gui/$(id -u)" "$SERVE_PLIST" >/dev/null 2>&1
        for _ in $(seq 1 90); do
            curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | grep -q '"ok":true' && break
            sleep 10
        done
        say "production: $(curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | head -c 120)"
    fi
    # `pid N` to the end of the line. This now runs while another window may hold the lock, and `pid 249`
    # is the start of `pid 2493`.
    if [[ -d "$LOCK" ]] && grep -q "pid $$\$" "$LOCK/owner" 2>/dev/null; then
        rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; say "lock released"
    fi
    rm -f "$QUEUED/lane-speed-$$"
}
trap release EXIT
trap 'say "stopped by TERM"; exit 143' TERM
trap 'say "stopped by INT"; exit 130' INT
: > "$QUEUED/lane-speed-$$"
say "queued as lane-speed-$$: the lock is taken once there is room and the machine is quiet"
start="$(date +%s)"
while :; do
    if [[ -d "$PRIORITY" ]] && [[ -n "$(ls -A "$PRIORITY" 2>/dev/null)" ]]; then
        say "waiting: priority flag present ($(ls "$PRIORITY" | tr '\n' ' '))"
    elif (( $(date +%s) - start > 21600 )); then
        say "give up: six hours waiting"
        rm -f "$QUEUED/lane-speed-$$"
        exit 1
    elif ! [[ -d "$LOCK" ]] && room && quiet_outside; then
        # The gate takes ten seconds and more to answer, long enough for a priority flag to go up
        # meanwhile. It was read at the top of this pass, so it is read again before the lock.
        raised="$(ls -A "$PRIORITY" 2>/dev/null)"
        if [[ -n "$raised" ]]; then
            say "waiting: priority flag raised while the gate was asked (${raised//$'\n'/ })"
        elif mkdir "$LOCK" 2>/dev/null; then
            break
        else
            say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        fi
    else
        [[ -d "$LOCK" ]] && say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        free="$(free_gib)"; swap="$(swap_used_gib)"
        python3 -c 'import sys;sys.exit(0 if float(sys.argv[1])<float(sys.argv[2]) or not 0<=float(sys.argv[3])<=float(sys.argv[4]) else 1)' \
            "$free" "$MIN_FREE_GIB" "$swap" "$MAX_SWAP_USED_GIB" \
            && say "waiting: free $free GiB (floor $MIN_FREE_GIB), swap $swap GiB (ceiling $MAX_SWAP_USED_GIB; negative means unreadable)"
    fi
    # In the background and waited for, so a stop does not wait the poll out.
    sleep "$POLL_S" &
    child=$!
    wait "$child"
    child=""
done
printf 'lane-speed %s pid %s\n' "$STAMP" "$$" >"$LOCK/owner"
say "lock taken; free $(free_gib) GiB; load $(uptime | sed 's/.*averages\?: //')"

if [[ "$EVICT" == "1" ]] && curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then
    say "evicting production serve for the window"
    # Before the bootout, not after the waits that follow it: a stop in between has to bring it back.
    EVICTED=1
    launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
    for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
    sleep 10
    say "production down; free $(free_gib) GiB; swap used $(swap_used_gib) GiB"
fi

# Sleep fence: perf_counter stops across macOS sleep, so a request that spanned a sleep window is a
# fabricated rate rather than a slow one.
# `${n:-0}` rather than `|| echo 0`. `grep -c` prints "0" *and* exits 1 when nothing matched, so the
# fallback appended a second line, and the validity block consumes it with int() -- on a machine that
# never slept (the ordinary case) that raised and validity.json was never written.
sleep_markers() { local n; n=$(pmset -g log 2>/dev/null | grep -c "Entering Sleep"); printf '%s' "${n:-0}"; }
SLEEPS_BEFORE="$(sleep_markers)"

cd "$WORKTREE" || exit 1

# ---------------------------------------------------------------- preflight: is the binary mine, does the arm mean its name
# An arm's name is not its configuration. `ar_only` was once a block-drafter arm at width 4 wearing
# an AR label, which invalidated a whole throughput claim, so this window proves the port arm answers
# /health as undrafted before it spends an hour timing it. It also proves the binary carries the
# adaptive-width flag, which dates it to at or after PR #38.
"$RS" serve --help 2>&1 | grep -q -- "--adaptive-block-width" \
    && say "binary carries --adaptive-block-width (PR #38 or later)" \
    || say "WARNING: binary predates --adaptive-block-width; it is not a trunk build"
say "--- preflight: port AR arm health ---"
# `--block-width 0` alone: clap refuses --block-width together with --mtp-depth, and mtp_depth
# already defaults to 0, which is what makes the lane one-token (`Handle::mode` gates on > 0).
"$RS" serve --pack "$PACK" --port "$PORT" --block-width 0 --no-session-bank \
    >"$OUT_DIR/port-preflight.log" 2>&1 &
port_pid=$!
child=$port_pid
for _ in $(seq 1 60); do
    curl -s -m 3 "http://127.0.0.1:$PORT/health" >"$OUT_DIR/port-health.json" 2>/dev/null \
        && grep -qE '"status":"ok"|"ok":true' "$OUT_DIR/port-health.json" && break
    kill -0 "$port_pid" 2>/dev/null || { say "abort: port preflight exited"; wait "$port_pid"; child=""; exit 1; }
    sleep 3
done
kill "$port_pid" 2>/dev/null; wait "$port_pid" 2>/dev/null
child=""
python3 - "$OUT_DIR/port-health.json" <<'EOF' || true
import json, sys
from pathlib import Path
try:
    h = json.loads(Path(sys.argv[1]).read_text())
except Exception as error:
    print(f"preflight: no readable health json ({error})")
    raise SystemExit(0)
print("preflight port health: " + json.dumps({k: h.get(k) for k in
      ("status", "ok", "model", "generation_mode", "block_width", "mtp_depth",
       "adaptive_block_width") if k in h}))
mode = str(h.get("generation_mode") or "")
if mode not in ("", "ar", "one-token", "autoregressive"):
    print(f"WARNING: the AR arm reports generation_mode={mode!r}; the label may not be the config")
EOF
sleep 10

# ---------------------------------------------------------------- the run
# An array, not a string. Each `--bin=`/`--python-server=` spec contains spaces in its `::` tail, and
# `bench_port_fixes.py` splits that tail itself; word-splitting an unquoted string here would hand
# argparse `0` and `--no-session-bank` as top-level positional arguments, which is how the first
# attempt of this window died (rc=2, "unrecognized arguments").
SPEC=(--bin "port-ar=$RS::--block-width 0 --no-session-bank"
      --python-server "default=$OUT_DIR/env/default.env::--generation-mode ar --profile turbo")
for entry in "${LANES[@]}"; do
    label="${entry%%|*}"
    SPEC+=(--python-server "$label=$OUT_DIR/env/$label.env::--generation-mode ar --profile turbo")
done
SPEC+=(--python-server "all-off=$OUT_DIR/env/all-off.env::--generation-mode ar --profile turbo")
SPEC+=(--python-server "stock=$OUT_DIR/env/stock.env::--generation-mode ar --profile turbo")

say "--- run: $(( 1 + ${#LANES[@]} + 3 )) variants x $ROUNDS rounds, greedy, AR ---"
printf '%s\n' "${SPEC[@]}" >"$OUT_DIR/argv.txt"
say "argv recorded to $OUT_DIR/argv.txt"
BENCH_PYTHON_PATH="$OVERLAY" "$PY" scripts/bench/qwen4_port/bench_port_fixes.py \
    --pack "$PACK" "${SPEC[@]}" \
    --rounds "$ROUNDS" --port "$PORT" \
    --short-tokens 192 --long-tokens 96 --long-prompt-tokens 2048,8192 \
    --sampling greedy --quiet-load "$QUIET_LOAD" --quiet-gpu "$QUIET_GPU" --quiet-hold-s "$QUIET_HOLD_S" \
    --quiet-deadline-s "$QUIET_DEADLINE" \
    --run-load "$RUN_LOAD" --mem-min "$MEM_MIN_PCT" \
    --out "$OUT_DIR/lane-speed.json" &
child=$!
# In the background and waited for: in the foreground a stop did nothing until the run was over. A stop
# ends the `wait`, and `release` sends the driver a TERM, on which it stops the server it started. Not
# an INT, which a script's background command ignores.
wait "$child"
rc=$?
child=""
say "driver rc=$rc"
SLEEPS_AFTER="$(sleep_markers)"
say "pmset sleep entries before/after: $SLEEPS_BEFORE / $SLEEPS_AFTER"
python3 - "$OUT_DIR" "$rc" "$SLEEPS_BEFORE" "$SLEEPS_AFTER" <<'EOF'
import json, sys
from pathlib import Path
out, rc, before, after = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
runs = []
try:
    runs = json.loads((out / "lane-speed.json").read_text()).get("runs", [])
except Exception:
    pass
# `machine_quiet` was a literal True, so the validity file asserted the condition it exists to check.
# Report what the gate actually recorded per row and let the reader see it; only the sleep counter is a
# real void, because perf_counter stops across sleep and every rate in the run is then fabricated.
loads = [r["before"]["load1"] for r in runs if isinstance(r.get("before"), dict) and "load1" in r["before"]]
gpus = [r["before"]["gpu"] for r in runs if isinstance(r.get("before"), dict) and isinstance(r["before"].get("gpu"), int)]
Path(out / "validity.json").write_text(json.dumps({
    "driver_rc": rc, "sleeps_before": before, "sleeps_after": after,
    "void_timings": after != before,
    "rows": len(runs),
    "load1_at_entry_max": max(loads) if loads else None,
    "gpu_at_entry_max": max(gpus) if gpus else None,
    "note": "a sleep delta over zero voids every timing row in this run; the entry gates above are "
            "reported rather than asserted, since a boolean nobody measured is not evidence",
}, indent=1) + "\n")
print(json.dumps({"driver_rc": rc, "rows": len(runs), "load1_at_entry_max": max(loads) if loads else None,
                  "void_timings": after != before}))
EOF

# ---------------------------------------------------------------- the ledger
say "--- ledger: ms a token per arm, and what each lane costs ---"
"$PY" - "$OUT_DIR" <<'EOF'
import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
src = out / "lane-speed.json"
if not src.exists():
    print("no results file; the driver never wrote one")
    raise SystemExit(1)
d = json.loads(src.read_text())
runs = d.get("runs", [])
if not runs:
    print("no runs recorded")
    raise SystemExit(1)

arms = {}
for r in runs:
    if "decode_ms_per_token" not in r:
        continue
    arms.setdefault(r["variant"], {}).setdefault(r["prompt"], []).append(r["decode_ms_per_token"])

labels = sorted(arms)
prompts = sorted({p for v in arms.values() for p in v})
print(f"{'arm':16s} " + " ".join(f"{p:>14s}" for p in prompts) + "   vs default")
base = {p: statistics.median(v) for p, v in arms.get("default", {}).items() if v}
# `arms["default"]` maps a prompt name to a *list* of measurements, so the median takes the list and the
# filter asks whether it is non-empty. This read `statistics.median(v[p])` and `if v.get(p)`, which raises
# AttributeError: the ledger died between its header and its first arm on the 08:52 attribution pass, and
# has never printed a delta row. With no `default` rows it would print "-" for every arm and look like a
# null result rather than a missing reference, so say which of the two happened.
if not base:
    print("NOTE: no 'default' rows landed, so every 'vs default' column below is empty")
for label in labels:
    row = []
    deltas = []
    for p in prompts:
        vals = arms[label].get(p, [])
        if not vals:
            row.append(f"{'-':>14s}")
            continue
        med = statistics.median(vals)
        row.append(f"{med:8.2f}/{len(vals):d} ")
        if p in base and label != "default":
            deltas.append(med - base[p])
    spread = f"{statistics.median(deltas):+.2f} ms" if deltas else "-"
    print(f"{label:16s} " + " ".join(row) + f"   {spread}")

loads = [r.get("load1_after") for r in runs if r.get("load1_after") is not None]
if loads:
    print(f"\nload after each variant: min {min(loads)} median {statistics.median(loads)} max {max(loads)}")
errs = d.get("errors", [])
print(f"errors: {len(errs)}")
for e in errs[:6]:
    print("  " + json.dumps(e)[:200])
EOF

say "=== done, $OUT_DIR ==="
