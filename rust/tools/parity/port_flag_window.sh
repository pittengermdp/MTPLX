#!/bin/bash
# Price the port's own decode levers on the Speed pack, one process per configuration.

# Why this exists next to lane_speed_window.sh. That window prices Python's levers by turning them
# off; this one prices the port's by turning them on. The trunk term has the shape of a fixed
# per-forward cost rather than a bandwidth cost -- same-pack server to server it is ~6 ms at a
# 61-token prompt and under 1 ms at 8,249 tokens -- and a fixed cost per forward is launches, which
# is the one thing several of the port's switches already reduce. The port's MoE block calls three
# projections with the *same* router indices, and each `Lut4Switch::forward_as` re-derives the
# expert permutation (`lut4.rs:414-419`) and the tile schedule (`lut4/kernels.rs:393-407`) from
# scratch, so pairing gate and up (`MTPLX_FUSED_GATE_UP=1`, reachable since PR #15) deletes one of
# three copies and lifting the command-buffer rule deletes about two thirds of the commits.
#
# Updated 2026-12-24: the premise in the paragraph above -- that a fixed per-forward cost must be
# launches -- did not survive measurement. The launch census found the port issues ~43% FEWER graph
# steps per decode forward than Python and is still slower, so it pays more per dispatch, not more
# dispatches; and `class_timing` plus the new phase instrument attribute the round as ~14 ms of kernel
# wait (MoE alone 43%), ~2.5 ms of host graph build and ~1.9 ms where the GPU tail surfaces at the
# first array read. The fused gate/up and H32 switches measured inert on token identity and inside
# noise on speed. This window still prices levers honestly, and its interleaved arms are the right
# instrument for the switches that remain -- but read it as a search over levers, not as a test of the
# launch-count theory, which is retired.
#
# Nothing here is asserted to be faster. Each arm is the same binary on the same pack with one
# environment difference, interleaved by `bench_port_fixes.py` -- it rotates the variant order every
# round and gates every variant on load, so drift cannot be read as a gain. The port's server loads
# in about two seconds once the pack is page-cache resident, which is what makes a dozen arms cheap;
# `/health` is read by the driver and `draft_n` in `server_timings` is what proves an AR arm drafted
# nothing, so a mislabelled arm shows up in the data rather than hiding behind its name.
#
#   bash rust/tools/parity/port_flag_window.sh
#
# Refuses ports 8000/8003. Writes no thermal setting. Waits in the queue until there is room and the
# driver's own quiet gate admits, then grabs the model-load lock atomically, evicts production serve
# while it holds the lock because swap starvation killed an unpaged bench driver on 2026-12-20, and
# restores it in an EXIT trap. A cell whose driver finds the machine busy past its deadline gives the lock
# and production back: the window waits in the queue again and goes on from that cell.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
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
# Same reason as lane_speed_window.sh: a resident 23 GiB production pack plus a bench copy put 37.6 of
# 38.9 GiB of swap to work and the kernel killed the driver. The port's own arms need the pack resident
# ten times over this window, so production goes down for its length and comes back in the trap.
EVICT="${EVICT:-1}"
MAX_SWAP_USED_GIB="${MAX_SWAP_USED_GIB:-24}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/port-flags-$STAMP}"
LOG="$OUT_DIR/window.log"
ROUNDS="${ROUNDS:-3}"
PORT="${PORT:-8096}"
MIN_FREE_GIB="${MIN_FREE_GIB:-35}"
# The CPU ceiling, measured rather than chosen. Load 8 is the bar this machine has already been gated at:
# `phase8_workloads.py --max-load` defaults to 8.0, `skew_plan_ab.sh` ships `MAX_LOAD=8`, and the 2026-12-15
# record says plainly that *"numbers taken at load 10 are void"*. Both directions have evidence here: the
# 2026-12-21 02:00 sweep that produced publishable numbers peaked at load1 **7.14**, and the 08:42 window run
# whose timings were void sat at **35-40** because of an unrelated `ln2_logger perf` job. A gate that refused
# below 7 would starve the nightly; one that accepted 35 is not a gate.
#
# What this script did NOT have before 2026-12-21 was any load term at all: `room()` read free GiB and swap
# only, and the sole CPU figure was `load1_after` recorded per cell after the fact and printed at the end. So
# a sweep could run its 55 minutes at load 40, print "load ... max 40", and still hand back a table of ms/token
# deltas as findings. That is the fail-open shape this file was audited for the day before.
MAX_LOAD="${MAX_LOAD:-8}"
PAIR="${PAIR:-MTPLX_FUSED_GATE_UP=1}"
H32="${H32:-MTPLX_PREFILL_MOE_FUSED_OUT_H32=1}"
BUF="${BUF:-MTPLX_DECODE_BUFFER_RULE=lifted}"

# Label and the serve arguments plus environment that distinguish it. `--block-width 0` is the AR arm
# on its own: clap refuses it beside --mtp-depth, and mtp_depth defaults to 0.
#
# What changed when #44 made pairing the default: `ar` is no longer the un-fused baseline and `ar-pair` is no
# longer a switch being tested -- both now run pairing, so `ar-pair` is a second duplicate arm and its spread
# is a second noise measurement rather than an effect. The arm that shows the old behavior is `ar-unpaired`.
# Any table read after #44 has to be labeled that way, or it will report the pairing win as a loss.
ARMS=(
    "ar|--block-width 0"
    "ar-unpaired|--block-width 0 MTPLX_FUSED_GATE_UP=0"
    "ar-pair|--block-width 0 $PAIR"
    "ar-h32|--block-width 0 $PAIR $H32"
    "ar-buf|--block-width 0 $BUF"
    "ar-all|--block-width 0 $PAIR $H32 $BUF"
    "w6|--block-width 6"
    "w6-all|--block-width 6 $PAIR $H32 $BUF"
    "w4|--block-width 4"
    "w4-all|--block-width 4 $PAIR $H32 $BUF"
    # `w4-adaptive|--block-width 4 --adaptive-block-width` was here and is a dead arm:
    # EngineConfig::drafted_width returns min(4, 4) at long prompts and 4 at short
    # ones, so it runs the identical code path and measured nothing about the feature
    # it named. The cap must sit below the requested width to bind, which is what the
    # preflight below now refuses to let an arm get past by accident. The dead arm did
    # produce one useful thing: as an accidental null control it differed from w4 by
    # +8.7% greedy and -8.8% sampled at the short prompt against <=1.3% at 2,048 and
    # 8,249, which is this sweep's real noise floor and why short-prompt cells under
    # about 9% are not quotable.
    "w8-adaptive|--block-width 8 --adaptive-block-width"
    # A deliberate duplicate of the baseline arm. Its spread measures the instrument
    # rather than a code path, so no other cell here should be trusted further than
    # this one says the machine can be trusted.
    "ar-again|--block-width 0"
)

mkdir -p "$OUT_DIR"
exec 9>&1  # the caller's stdout, so GUARD_SELFTEST can be read without chasing the log
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== port flag window $STAMP ==="
say "worktree $WORKTREE ($(git -C "$WORKTREE" rev-parse --short HEAD 2>/dev/null))"
BIN_SHA="$(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)"
say "binary $RS sha256 $BIN_SHA"
[[ -x "$RS" ]] || { say "abort: no release binary at $RS"; exit 1; }
[[ "$PORT" != 8000 && "$PORT" != 8003 ]] || { say "abort: $PORT is a production port"; exit 1; }
"$RS" serve --help >"$OUT_DIR/serve-help.txt" 2>&1 || { say "abort: serve --help failed"; exit 1; }
for arm in "${ARMS[@]}"; do
    label="${arm%%|*}"; flags="${arm#*|}"
    for token in $flags; do
        case "$token" in
            --*) grep -q -- "$token" "$OUT_DIR/serve-help.txt" \
                    || say "WARNING: $token (arm $label) is not a serve flag this binary knows";;
        esac
    done
    for token in $flags; do
        case "$token" in
            MTPLX_*=*) say "arm $label sets ${token%%=*}";;
        esac
    done
    # An adaptive arm is only informative if the cap can bind, so refuse one whose
    # requested width is already at or below the cap. This check exists because
    # `--block-width 4 --adaptive-block-width` sat in the table for a whole sweep
    # pretending to test the feature while running the same code path as plain 4.
    case "$flags" in
        *--adaptive-block-width*)
            # `[0-9][0-9]*`, not `[0-9]\+`: this is BSD sed on macOS, where `\+` is a
            # literal plus and the pattern silently matches nothing -- which made this
            # guard fail open, passing every arm including the one it exists to refuse.
            want=$(printf '%s' "$flags" | sed -n 's/.*--block-width[= ]\([0-9][0-9]*\).*/\1/p')
            cap=${ADAPTIVE_CAP:-4}
            # A width that cannot be read refuses too. The test was `if [[ -n "$want" ]] && (( want <=
            # cap ))`, so an arm written `--block-width=8`, or carrying no width, produced an empty
            # `want` and walked straight past the guard -- the refusal was skippable by using a spelling
            # the extraction did not know, which is the same shape of inert as the `\+` above.
            if [[ -z "$want" ]]; then
                say "abort: arm $label is adaptive but no '--block-width N' was readable, so the cap cannot be checked"
                exit 1
            fi
            if (( want <= cap )); then
                say "abort: arm $label asks for adaptive width at block-width $want, at or below the cap $cap"
                exit 1
            fi
            say "arm $label: adaptive cap $cap can bind on block-width $want";;
    esac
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

swap_used_gib() {
    sysctl -n vm.swapusage 2>/dev/null | python3 -c '
import re, sys
hit = re.search(r"used = ([\d.]+)M", sys.stdin.read())
# -1, not 0, when the reading is missing: this value gates the window against a swap storm, and
# `memory_pressure` (the other gate) is blind to swap. Reporting a clean 0.0 for an unreadable
# sysctl made the gate unable to fail, which is how it passed the run it exists to stop.
print(round(float(hit.group(1)) / 1024, 1) if hit else -1.0)'
}

load1() {
    # 1-minute load average. Unreadable must never read as idle: a gate whose predicate cannot match is the
    # fail-open this file keeps producing, and here it would fail in the permissive direction.
    local raw
    raw="$(sysctl -n vm.loadavg 2>/dev/null | tr -dc '0-9. ' | awk '{print $1}')"
    printf '%s' "${raw:-999}"
}

room() {
    python3 -c 'import sys;sys.exit(0 if float(sys.argv[1])>=float(sys.argv[2]) and 0<=float(sys.argv[3])<=float(sys.argv[4]) and float(sys.argv[5])<=float(sys.argv[6]) else 1)' \
        "$(free_gib)" "$MIN_FREE_GIB" "$(swap_used_gib)" "$MAX_SWAP_USED_GIB" "$(load1)" "$MAX_LOAD"
}

# Guard self-test: `GUARD_SELFTEST=1 bash port_flag_window.sh` exercises the shipped `load1` and `room()`
# against the live machine and against forced values, then exits -- before the queue marker is written, before
# the lock is taken, and without touching production or the GPU.
#
# It runs here rather than after `: > "$QUEUED/..."`, so a self-test writes no queue marker at all. When this
# was placed the EXIT trap was not installed until after the waiting loop, and an exit inside the self-test at
# that point would have left a stale queue marker behind -- the "empty lock is not an empty queue" condition
# this whole directory treats as a hazard.
#
# The reason this exists at all: every gate added to this file so far was verified against an extracted copy
# of its own text, and on 2026-12-21 that habit was shown to test the extraction rather than the file. A load
# term that cannot match also fails in the permissive direction, which is how this script could run a 55-minute
# timing sweep at load 35-40 and still print a table of findings.
if [[ "${GUARD_SELFTEST:-0}" == "1" ]]; then
    exec 1>&9 2>&9
    echo "--- load1() live: $(load1)"
    if room; then echo "--- room() live: QUIET"; else echo "--- room() live: refuses"; fi
    # Force load to be the only failing term. If room() accepts these, the new gate is inert and the sweep
    # would run on a saturated machine exactly as it did this morning.
    free_gib() { printf '99'; }
    swap_used_gib() { printf '2'; }
    load1() { printf '35'; }
    if room; then echo "FAIL: room() accepted load 35 with ample memory -- gate is inert"; exit 1; fi
    echo "--- refused load 35 (memory ample) as required"
    load1() { printf '999'; }
    if room; then echo "FAIL: unreadable load passed the gate"; exit 1; fi
    echo "--- refused unreadable load"
    load1() { printf '3'; }
    if ! room; then echo "FAIL: room() rejects an idle machine -- the gate would starve the nightly"; exit 1; fi
    echo "--- accepted load 3"
    echo "    ceiling in force: MAX_LOAD=$MAX_LOAD (phase8_workloads.py --max-load default 8.0;"
    echo "    2026-12-15 record voids load 10; the 2026-12-21 02:00 sweep that produced publishable numbers"
    echo "    peaked at 7.14, the 08:42 void one at 35-40)"
    echo "SELF-TEST OK"
    exit 0
fi

# ---------------------------------------------------------------- the quiet gate, asked before the lock
# `room()` admits at a load of 8 and the driver starts no cell above 5.0, so this window could take the
# lock, shut production down, and then sit in the driver's gate. On 2026-12-23 it queued at 02:00 with the
# load at 19.4, took the lock at 02:29 when the load dipped to 7.9, and in the five hours that followed
# the driver never saw 5.0: five cells tried, no row, production down throughout. The lock says a model
# load is happening now, so the waiting belongs out here. lane_speed_window.sh had the same shape and
# asks first; this is its block, with this window's numbers.
#
# The numbers are the ones each cell's driver is given below, named once, and the question is put by the
# driver's own `wait_quiet`, so the check made outside the lock is the one a cell's driver makes at its
# entry. A weaker outer gate takes the lock and then waits on the inner one, which is the fault again.
# (Before each variant the driver asks once more, at RUN_LOAD and for 15 s. That one stays inside.)
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
QUIET_LOAD="${QUIET_LOAD:-5.0}"
QUIET_GPU="${QUIET_GPU:-12}"
QUIET_HOLD_S="${QUIET_HOLD_S:-10}"
RUN_LOAD="${RUN_LOAD:-7.0}"
# `--mem-min` is a **percentage** in the driver (`free_pct()`), not gibibytes. The value inherited here from the
# single-driver version was `MIN_FREE_GIB=35`, which happened to be harmless because free memory sits far above
# 35%, but it is a units error waiting to bite at the wrong end. The entry gate above keeps its GiB floor; the
# per-cell one takes an explicit percent.
MEM_MIN_PCT="${MEM_MIN_PCT:-35}"
# How long a cell's driver may wait for quiet once the lock is held. `--quiet-deadline-s` was not passed at
# all, so it kept its 12 h default and a window blocked on the gate sat for 2 h 14 m producing nothing while
# production stayed evicted -- indistinguishable from a healthy queue. When it runs out the driver says so
# and exits 75, and the window gives the lock back and waits outside it: see the run below.
QUIET_DEADLINE="${QUIET_DEADLINE:-900}"

# The gate has to be askable before the window queues behind it. A missing interpreter, or a driver that
# does not import, fails `quiet_outside` just as a busy machine does, and the queue would poll that for
# its six hours.
"$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import bench_port_fixes' "$WORKTREE/scripts/bench/qwen4_port" \
    || { say "abort: $PY cannot import the driver from $WORKTREE/scripts/bench/qwen4_port, so the quiet gate cannot be asked"; exit 1; }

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
# One way out, whatever the window is doing. A stop (TERM or INT) exits, and the EXIT trap undoes what is
# held: the cell in hand, the load sampler, production's eviction, the lock, the queue marker. It is in place
# before the marker is written, so nothing this window makes outlives it.
#
# It was `trap release EXIT TERM INT`, set once the lock was held, and that was wrong at both ends. Out here
# there was no trap at all, so a window stopped in the queue left its marker behind: one dated 2026-12-22
# 03:09, its pid long gone, was in the queue when this was written. (bash 3.2 does run an EXIT trap on a
# TERM; what lost the markers was having no trap yet.) Under the lock, a trap that only cleans up returns to
# the script: a TERM gave the lock back, restored production, and the loop went on to the next cell with no
# lock, beside production.
POLL_S="${POLL_S:-30}"
# Touch this to stop and still get the report: see the run below. Named here, as the wait to resume reads it.
STOP="${STOP:-$HOME/.mtplx/locks/m5-window-stop-port-flags}"
# The waiting this window may do in the queue, over every wait it makes. Six hours, as it was for the one.
QUEUE_BUDGET_S="${QUEUE_BUDGET_S:-21600}"
# How many times production is asked whether it is back, ten seconds apart. Fifteen minutes, as it was.
RESTORE_TRIES="${RESTORE_TRIES:-90}"
LOAD_SAMPLES="$OUT_DIR/load-samples.txt"
# What the report judges each cell's timings by: see the validity block. One line for each try of a cell
# (its name, the hold it ran in, how it left, when it started and ended, the load read at each end), and
# one for each hold that ended (its number, the sleeps counted in it).
CELL_TIMES="$OUT_DIR/cell-times.txt"
HOLD_SLEEPS_LOG="$OUT_DIR/hold-sleeps.txt"
HOLD=0
# How long after a cell ends a load reading still counts against it. The 1-minute average lags: a job that
# starts in a cell's last seconds has barely moved it when the cell's own last reading is taken.
LOAD_LAG_S="${LOAD_LAG_S:-60}"
EVICTED=0
SAMPLER_PID=""
WAITED_S=0
child="" # the queue's poll, then the cell's driver, while each is up

# What a hold has to give back, in the order the eviction needs: the sampler, production, the lock. Each
# is safe to ask for twice. The EXIT trap asks for all three whatever the window was doing, and a window
# that resumes asks for them between its holds, where a stop can land part of the way through.
stop_sampler() {
    # By pid, never by pattern: a broad kill would match other sessions' work on a shared box, and an
    # orphaned `while :` loop would keep appending to this run's file after the lock is gone.
    if [[ -n "${SAMPLER_PID:-}" ]]; then
        kill "$SAMPLER_PID" 2>/dev/null
        wait "$SAMPLER_PID" 2>/dev/null
        SAMPLER_PID=""
    fi
}
# 0 once production answers, or if this window never evicted it. 1 if it has not answered when the tries
# run out: EVICTED then stays set, so the next call asks again, and a window between holds keeps the lock.
restore_production() {
    local back=1
    [[ "${EVICTED:-0}" == "1" ]] || return 0
    say "restoring production serve"
    launchctl bootstrap "gui/$(id -u)" "$SERVE_PLIST" >/dev/null 2>&1
    for _ in $(seq 1 "$RESTORE_TRIES"); do
        if curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | grep -q '"ok":true'; then back=0; break; fi
        sleep 10
    done
    say "production: $(curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | head -c 120)"
    [[ $back -eq 0 ]] && EVICTED=0
    return "$back"
}
drop_lock() {
    # `pid N` to the end of the line. This now runs while another window may hold the lock, and `pid 249`
    # is the start of `pid 2493`.
    if [[ -d "$LOCK" ]] && grep -q "pid $$\$" "$LOCK/owner" 2>/dev/null; then
        # In one command, in a subshell that ignores a stop. It was the owner line and then the directory,
        # which was safe while this ran only from the EXIT trap, where stops are ignored. Between holds a
        # stop is acted on as soon as the command in hand returns: one that landed between those two left
        # a lock with no owner line, which no window gives back. The window still gets the stop, once the
        # subshell is done.
        ( trap '' TERM INT; rm -rf "$LOCK" )
        say "lock released"
    fi
}
release() {
    trap '' TERM INT # a second stop must not cut this short with the lock still held
    if [[ -n "$child" ]]; then
        # First, and before production comes back: the eviction exists so two packs are never resident at
        # once. TERM, on which the driver stops the server it started; then 45 s; then KILL: the lock is not
        # kept for a process that will not go.
        kill "$child" 2>/dev/null
        for _ in $(seq 1 45); do kill -0 "$child" 2>/dev/null || break; sleep 1; done
        kill -9 "$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    stop_sampler
    restore_production # and the lock goes back whatever that found: this is the last chance to give it
    drop_lock
    rm -f "$QUEUED/port-flags-$$"
}
trap release EXIT
trap 'say "stopped by TERM"; exit 143' TERM
trap 'say "stopped by INT"; exit 130' INT

# ---------------------------------------------------------------- the queue, and what a hold starts
# Wait in the queue and take the lock. 0 with the lock held and its owner line written; 1 when the waiting
# this window may do is used up; 2, for a window waiting to resume, when the stop file turns up.
#
# Each pass says one thing: the priority flag, who holds the lock, which of room()'s terms is out, or, from
# quiet_outside itself, what the driver's gate saw. The gate is asked last, as it takes the longest: long
# enough for a priority flag to go up meanwhile, so that is looked at again before the lock.
#
# The waiting is counted before the priority flag is looked at. It was the other way round, so a flag
# left up kept this window, and its queue marker, waiting with no end.
take_lock() { # [resume]
    local began free swap load raised
    began="$(date +%s)"
    while :; do
        if [[ "${1:-}" == resume && -e "$STOP" ]]; then
            return 2
        elif (( WAITED_S + $(date +%s) - began > QUEUE_BUDGET_S )); then
            return 1
        elif [[ -d "$PRIORITY" ]] && [[ -n "$(ls -A "$PRIORITY" 2>/dev/null)" ]]; then
            say "waiting: priority flag present ($(ls "$PRIORITY" | tr '\n' ' '))"
        elif [[ -d "$LOCK" ]]; then
            say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        elif ! room; then
            # Print every term, not only the ones the previous version knew about. The condition is now a
            # three-way one (free, swap, load) and a `python` predicate that reports only two of them would make a
            # load-only stall silent — which is precisely how the 2026-12-15 window burned 49 minutes looking like a
            # hang while the blocker was load 9.2-10.8 against a <= 8 ceiling. Each line states value and limit.
            free="$(free_gib)"; swap="$(swap_used_gib)"; load="$(load1)"
            say "waiting: free $free GiB (floor $MIN_FREE_GIB), swap $swap GiB (ceiling $MAX_SWAP_USED_GIB; negative means unreadable), load1 $load (ceiling $MAX_LOAD)"
        elif quiet_outside; then
            raised="$(ls -A "$PRIORITY" 2>/dev/null)"
            if [[ -n "$raised" ]]; then
                say "waiting: priority flag raised while the gate was asked (${raised//$'\n'/ })"
            else
                # The lock and its owner line together, in a subshell that ignores a stop: a stop that
                # landed between the two left a lock with no owner line, which `drop_lock` does not take
                # for this window's and so never gave back. The window still gets the stop, once the
                # subshell is done. An owner line that cannot be written gives the directory back at
                # once: left there, this window would wait on its own lock, and so would every other.
                ( trap '' TERM INT
                  mkdir "$LOCK" 2>/dev/null || exit 1
                  printf 'port-flags %s pid %s\n' "$STAMP" "$$" >"$LOCK/owner" && exit 0
                  rm -rf "$LOCK"
                  exit 2 )
                case $? in
                    0) break ;;
                    1) say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)" ;;
                    *) say "waiting: the lock's owner line could not be written, so the lock was given back" ;;
                esac
            fi
        fi
        # In the background and waited for, so a stop does not wait the poll out.
        sleep "$POLL_S" &
        child=$!
        wait "$child"
        child=""
    done
    WAITED_S=$(( WAITED_S + $(date +%s) - began ))
}

# What the rows are rows of: the binary's hash, and the commit the driver is run from. Read under the lock
# at the first hold and again at each later one. The lock is free while this window waits to resume, which
# is when another session may rebuild the binary, and a table must not mix two builds under one hash.
identity() {
    printf '%s %s' "$(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)" "$(git -C "$WORKTREE" rev-parse --short HEAD 2>/dev/null)"
}

# `${n:-0}` rather than `|| echo 0`. `grep -c` prints "0" *and* exits 1 when nothing matched, so the
# fallback appended a second line, and the validity block consumes it with int() -- on a machine that
# never slept (the ordinary case) that raised and validity.json was never written.
sleep_markers() { local n; n=$(pmset -g log 2>/dev/null | grep -c "Entering Sleep"); printf '%s' "${n:-0}"; }
# Sleeps are counted hold by hold, not from the first lock to the report: a sleep while this window waits
# to resume stops no clock a cell was reading. Each hold's count is written down as the hold ends, and the
# report voids the cells of a hold that has one. By hold and not by cell: reading the sleep log took 30 s
# on 2026-12-23, which is most of a cell, with the lock held.
SLEPT_HELD=0
HOLD_SLEEPS=""
end_hold_sleeps() { # <the count now>
    if [[ -n "$HOLD_SLEEPS" ]]; then
        SLEPT_HELD=$(( SLEPT_HELD + $1 - HOLD_SLEEPS ))
        printf '%s %s\n' "$HOLD" "$(( $1 - HOLD_SLEEPS ))" >>"$HOLD_SLEEPS_LOG"
    fi
    HOLD_SLEEPS=""
}

# What each hold starts once the lock is taken: the count of sleeps so far, the sampler, the eviction.
#
# Sample load across the whole sweep, because the entry gate is not sufficient and today proved it.
#
# The sweep runs ~55 minutes (72 cells), and the contamination I actually hit on 2026-12-21 was a job that
# started *after* entry: an unrelated `ln2_logger perf` pushed load1 to 35-40 mid-window, and the only CPU
# figure this script kept was `load1_after` per cell, printed at the end as prose. The table of ms/token
# deltas above it still read as findings. A ceiling checked once at admission cannot see that, so the load is
# sampled and then used in `validity.json` to void the cells it was high for. It samples while the lock
# is held, and not while the window waits to resume: every hold appends to the one file.
start_hold() {
    say "lock taken; free $(free_gib) GiB; swap used $(swap_used_gib) GiB; load $(uptime | sed 's/.*averages\?: //')"
    HOLD=$((HOLD + 1))
    HOLD_SLEEPS="$(sleep_markers)"
    (
        while :; do
            printf '%s %s\n' "$(date +%s)" "$(load1)" >> "$LOAD_SAMPLES"
            sleep 60
        done
    ) &
    SAMPLER_PID=$!
    say "load sampler started (pid $SAMPLER_PID, every 60 s)"

    if [[ "$EVICT" == "1" ]] && curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then
        say "evicting production serve for the window"
        # Before the bootout, not after the waits that follow it: a stop in between has to bring it back.
        EVICTED=1
        launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
        for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
        sleep 10
        # The message used to assert "production down" without asking. If bootout did not take, the sweep runs
        # beside the server it just claimed to evict and every rate in the table is a two-tenant rate.
        if curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1 || pgrep -f "mtplx.server.openai" >/dev/null; then
            say "WARNING: production still answering after bootout; timings below are contended"
        else
            say "production down; free $(free_gib) GiB; swap $(swap_used_gib) GiB"
        fi
    fi
}

: > "$QUEUED/port-flags-$$"
say "queued as port-flags-$$: the lock is taken once there is room and the machine is quiet"
if ! take_lock; then
    say "give up: the ${QUEUE_BUDGET_S}s this window may wait are used"
    rm -f "$QUEUED/port-flags-$$"
    exit 1
fi
# Hashed again, under the lock: the hash in the log's second line was read before the queue, and the wait
# there is as long as the one to resume.
IDENTITY="$(identity)"
if [[ "${IDENTITY%% *}" != "$BIN_SHA" ]]; then
    say "the binary changed while this window queued: sha256 $BIN_SHA then, ${IDENTITY%% *} now, which the cells run"
    BIN_SHA="${IDENTITY%% *}"
fi
# Emptied with the samples: a line left by an earlier run in this directory would vouch for this one's rows.
: > "$LOAD_SAMPLES"
: > "$CELL_TIMES"
: > "$HOLD_SLEEPS_LOG"
start_hold
SLEEPS_BEFORE="$HOLD_SLEEPS"

cd "$WORKTREE" || exit 1

MODES=(greedy sampled)
LENGTHS="${LENGTHS:-2048,8192}"
"$RS" --version >"$OUT_DIR/binary-version.txt" 2>&1
say "--- run: ${#ARMS[@]} arms x $ROUNDS rounds x ${#MODES[@]} modes, one driver process per cell, lengths $LENGTHS ---"

# One short-lived driver process per (round, arm, mode), merged at the end.
#
# Why not one long process. Five consecutive driver invocations of this window were SIGKILLed (`rc 137`)
# between 84 and 94 s after the process started -- always before it wrote a single row, once under launchd
# with ProcessType Interactive, once from a detached `nohup` shell, and twice before its own 90 s quiet gate
# had even returned, which rules out the server spawn as the trigger. 107 GiB was reported free at every
# one of them. The cause is unidentified and I am not going to keep guessing at it; what the window can do
# is stop losing everything to one signal.
#
# So no process in this sweep is allowed to live long enough to be a target: each cell is its own
# invocation writing its own file, a killed cell costs that cell alone, and the ledger reads the union and
# reports n per cell, which makes a thin arm visible instead of silently averaged away.
#
# Arm order is reversed on even rounds so a slow drift across the sweep cannot be read as an arm effect.
#
# Two ways to stop. A signal (TERM or INT) ends the sweep now: the cell in hand is stopped and nothing is
# merged or reported, though the cell files that landed stay. It used not to end it: bash acted on the
# signal only when the foreground cell returned, and the trap then returned to the loop, which is how a run
# I had stopped produced four more cells on a rebuilt binary and made a table header name a build not all
# of its rows came from. The stop file is the way to stop and still get the report. The check is between
# cells, which bounds the lag at one cell (about 45 s), and it exits through the normal path so the cells
# that did land are still merged and reported.
say "to stop cleanly after the current cell: touch $STOP"

# A cell the driver's quiet gate refuses: the lock and production go back, and the window waits again.
#
# The machine was quiet when the lock was taken, so a cell that then waits its whole deadline for quiet
# means something else started. The driver exits 75 for that and for nothing else. The loop used to
# move on to the next cell, which waited the deadline out again: 72 cells, each up to the deadline, with
# the lock held and production evicted. Then it ended the sweep there, which gave both back and cost
# every cell not yet run. Now it gives both back, waits in the queue as it did at the start, takes both
# again and runs the cell that was refused: the waiting is done with production up.
#
# It ends the sweep instead, by the same path as the stop file, so that the cells that landed are merged
# and reported, in five cases, and END_REASON says which: MAX_RESUMES are used (each one puts production
# down and up once more, so a machine that will not settle must not take production with it all night);
# production does not answer when asked back (the lock is then kept to the end, since queueing with it
# down would let another window start beside its return); the stop file turns up while it waits; the
# waiting this window may do is used up; or the binary or the checkout is not what the first hold ran.
NOT_QUIET_RC=75
NOT_QUIET=0
MAX_RESUMES="${MAX_RESUMES:-3}"
RESUMES=0
END_REASON=""
resume_after_refusal() { # <the cell that was refused>: 0 to run it again, 1 to end the sweep and report
    local what="$1" now
    if (( RESUMES >= MAX_RESUMES )); then
        NOT_QUIET=1
        END_REASON="the quiet gate refused $what within ${QUIET_DEADLINE}s, with $RESUMES of $MAX_RESUMES resumes used"
        say "the machine was not quiet within ${QUIET_DEADLINE}s ($what), and $RESUMES of $MAX_RESUMES resumes are used: ending the sweep, no further cell starts"
        return 1
    fi
    say "the machine was not quiet within ${QUIET_DEADLINE}s ($what): giving production and the lock back until it is"
    stop_sampler
    end_hold_sleeps "$(sleep_markers)"
    if ! restore_production; then
        END_REASON="production did not answer when asked back after $what was refused, so the lock was kept to the end"
        say "production has not answered: keeping the lock, ending the sweep, no further cell starts"
        return 1
    fi
    drop_lock
    take_lock resume
    case $? in
        0) ;;
        2)  HALTED=1
            END_REASON="stop file, while waiting to resume after $what was refused"
            say "stop file present while waiting to resume: ending the sweep, no further cell starts"
            return 1;;
        *)  NOT_QUIET=1
            END_REASON="the ${QUEUE_BUDGET_S}s this window may wait were used, waiting to resume after $what was refused"
            say "give up: the ${QUEUE_BUDGET_S}s this window may wait are used: ending the sweep, no further cell starts"
            return 1;;
    esac
    now="$(identity)"
    if [[ "$now" != "$IDENTITY" ]]; then
        # Nothing was started under this lock: production is up, and the lock goes back as the window leaves.
        END_REASON="the binary or the checkout changed while the window waited to resume: $IDENTITY at the first hold, $now after"
        say "binary and checkout were [$IDENTITY] and are [$now]: ending the sweep, no further cell starts"
        return 1
    fi
    RESUMES=$((RESUMES + 1))
    start_hold
    say "resumed ($RESUMES of $MAX_RESUMES): going on with $what"
}
say "quiet gate: load<=$QUIET_LOAD gpu<=$QUIET_GPU held ${QUIET_HOLD_S}s deadline ${QUIET_DEADLINE}s, run-load<=$RUN_LOAD, mem>=$MEM_MIN_PCT%"
printf '%s\n' "rounds=$ROUNDS modes=${MODES[*]} lengths=$LENGTHS port=$PORT" >"$OUT_DIR/argv.txt"
HALTED=0
for round in $(seq 1 "$ROUNDS"); do
    if [[ -e "$STOP" ]]; then
        HALTED=1; END_REASON="${END_REASON:-stop file, before round $round}"
        say "stop file present before round $round: not starting it"; break
    fi
    order=()
    for (( i=0; i<${#ARMS[@]}; i++ )); do order+=("$i"); done
    if (( round % 2 == 0 )); then
        rev=()
        for (( i=${#order[@]}-1; i>=0; i-- )); do rev+=("${order[i]}"); done
        order=("${rev[@]}")
    fi
    for i in "${order[@]}"; do
        arm="${ARMS[i]}"; label="${arm%%|*}"; flags="${arm#*|}"
        for mode in "${MODES[@]}"; do
            if [[ -e "$STOP" ]]; then
                HALTED=1; END_REASON="${END_REASON:-stop file, in round $round before $label $mode}"
                say "stop file present: halting after r$round $label"; break
            fi
            cell="$OUT_DIR/cell-r${round}-${label}-${mode}.json"
            # Until the cell is not refused: a refused one started no server and wrote no row, and is run
            # again once the window has resumed. `cells.txt` has a line for each try.
            while :; do
                # Gone before each try, so the rows the report finds are this try's and no earlier one's.
                rm -f "$cell"
                cell_t0="$(date +%s)"; cell_l0="$(load1)"
                "$PY" scripts/bench/qwen4_port/bench_port_fixes.py \
                    --pack "$PACK" --bin "$label=$RS::$flags --no-session-bank" \
                    --rounds 1 --port "$PORT" \
                    --short-tokens 192 --long-tokens 96 --long-prompt-tokens "$LENGTHS" \
                    --sampling "$mode" \
                    --quiet-load "$QUIET_LOAD" --quiet-gpu "$QUIET_GPU" --quiet-hold-s "$QUIET_HOLD_S" \
                    --quiet-deadline-s "$QUIET_DEADLINE" \
                    --run-load "$RUN_LOAD" --mem-min "$MEM_MIN_PCT" \
                    --out "$cell" &
                child=$!
                # In the background and waited for, so a stop reaches the cell: see `release`.
                wait "$child"
                rc=$?
                child=""
                printf '%s %s %s %s %s %s %s\n' "r${round}-${label}-${mode}" "$HOLD" "$rc" \
                    "$cell_t0" "$(date +%s)" "$cell_l0" "$(load1)" >>"$CELL_TIMES"
                got=0
                [[ -s "$cell" ]] && got=$("$PY" -c "
import json,sys
print(len(json.load(open(sys.argv[1])).get('runs',[])))" "$cell")
                printf 'r%s %-14s %-7s rc=%-3s rows=%s  %s\n' "$round" "$label" "$mode" "$rc" "$got" "$(date '+%H:%M:%S')" \
                    >>"$OUT_DIR/cells.txt"
                say "r$round $label $mode rc=$rc rows=$got"
                if [[ $rc -eq 137 ]]; then
                    say "cell killed; continuing -- the sweep does not depend on any one process"
                fi
                [[ $rc -eq $NOT_QUIET_RC ]] || break
                # Out of this loop and the three around it, to the report.
                resume_after_refusal "r$round $label $mode" || break 4
            done
        done
    done
done

"$PY" - "$OUT_DIR" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
runs, errors, parts = [], [], []
for part in sorted(list(out.glob("cell-*.json")) + list(out.glob("attempt-*.json"))):
    try:
        data = json.loads(part.read_text())
    except Exception as error:
        print(f"unreadable {part.name}: {error}")
        continue
    got = data.get("runs", [])
    if not got:
        continue
    # Carry the generation mode onto every run, from the cell filename.
    #
    # The run records themselves have no mode field, and the ledger below tried to recover it by testing
    # whether `prompt` ends in "-sampled" -- but `prompt` is "short" / "long-2048" / "long-8192", so that test
    # was never true and greedy and sampled rows were pooled into one column labelled "-greedy" with n=6. On
    # tonight's sweep that turned a real result into a fiction: w4 at the short prompt is 9.63 ms greedy and
    # 17.70 ms sampled (the port does not speculate under sampling at all), and the pooled median reported
    # "-3.76 ms vs ar" for a table whose printed column header claimed it was greedy-only.
    mode = "sampled" if part.name.endswith("-sampled.json") else (
        "greedy" if part.name.endswith("-greedy.json") else "unknown")
    # And the cell, by the name the window writes its start and end under: the validity block judges the
    # timings cell by cell, and the ledger leaves a void cell's rows out of the ms columns.
    cell = part.name[:-len(".json")]
    cell = cell[len("cell-"):] if cell.startswith("cell-") else cell
    for row in got:
        if isinstance(row, dict):
            row.setdefault("mode", mode)
            row["cell"] = cell
    runs.extend(got)
    errors.extend(data.get("errors", []))
    parts.append(part.name)
unknown = sum(1 for r in runs if r.get("mode") == "unknown")
merged = {"runs": runs, "errors": errors, "merged_from": parts, "runs_mode_unknown": unknown}
(out / "port-flags.json").write_text(json.dumps(merged, indent=1) + "\n")
print(f"merged {len(runs)} runs from {len(merged['merged_from'])} attempt file(s)")
if unknown:
    # Naming it: an unlabelled run would otherwise be folded into whichever bucket the ledger defaults to.
    print(f"NOTE: {unknown} run(s) came from files whose name carries no mode, so they are excluded below")
EOF
SLEEPS_AFTER="$(sleep_markers)"
end_hold_sleeps "$SLEEPS_AFTER"
say "pmset sleep entries before/after: $SLEEPS_BEFORE / $SLEEPS_AFTER, $SLEPT_HELD of them while the lock was held"
# One more reading while the sampler is up. A cell is judged by the load up to a minute after it ended,
# and the last cell has no cell after it to read the load as it starts, while the sampler's next reading
# may be most of that minute away. This one comes after the sleep log has been read, so it is as late as
# the report allows without holding the lock longer for it.
[[ -n "${SAMPLER_PID:-}" ]] && printf '%s %s\n' "$(date +%s)" "$(load1)" >>"$LOAD_SAMPLES"
# Stop sampling before reading it, so the peak covers the sweep and not the report.
stop_sampler
if [[ -s "$LOAD_SAMPLES" ]]; then
    say "load during run: $(awk '{print $2}' "$LOAD_SAMPLES" | sort -g | tail -1) peak, $(wc -l < "$LOAD_SAMPLES" | tr -d ' ') samples, ceiling $MAX_LOAD"
else
    say "WARNING: no load samples were recorded, so the timings below are unqualified rather than verified quiet"
fi
python3 - "$OUT_DIR" "$HALTED" "$SLEEPS_BEFORE" "$SLEEPS_AFTER" "$BIN_SHA" "$MAX_LOAD" "$NOT_QUIET" \
    "$RESUMES" "$SLEPT_HELD" "$END_REASON" "$LOAD_LAG_S" "$NOT_QUIET_RC" <<'EOF'
import json, math, sys
from pathlib import Path
out, halted, before, after, sha = (Path(sys.argv[1]), int(sys.argv[2]),
                                   int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
ceiling, not_quiet = float(sys.argv[6]), int(sys.argv[7])
resumes, slept, end_reason = int(sys.argv[8]), int(sys.argv[9]) != 0, sys.argv[10]
lag, refused_rc = max(0.0, float(sys.argv[11])), sys.argv[12]
data = {}
try:
    data = json.loads((out / "port-flags.json").read_text())
except Exception:
    pass
runs = data.get("runs", [])


def number(text):  # a time or a load, or None for anything that is not a finite number
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def fields(name):  # the lines of one of the window's record files, split on spaces
    try:
        return [line.split() for line in (out / name).read_text().splitlines()]
    except FileNotFoundError:
        return []


# The run's own load peak, from the sampler. Absent samples are a gate that did not run, which must not be
# reported as a gate that passed: `loads_ok` needs a peak, so a missing file is a refusal, and the note
# says so rather than leaving the table to look verified. A sample is a time and a load. One that does not
# parse is a reading that was taken and cannot be used: it is counted against the run, where it used to
# raise and leave no record at all.
sampler = [(number(f[0]), number(f[1]) if len(f) >= 2 else None) for f in fields("load-samples.txt") if f]
vals = [value for _, value in sampler if value is not None]
peak, samples = (max(vals), len(vals)) if vals else (None, 0)
unread = sum(1 for at, value in sampler if at is None or value is None)
loads_ok = peak is not None and peak <= ceiling and not unread
run_reason = (
    None if (not slept and loads_ok) else
    ("machine slept during the window" if slept else
     (f"{unread} load sample(s) do not parse" if unread else
      (f"load1 peaked at {peak} against a ceiling of {ceiling}" if peak is not None
       else "no load samples were recorded, so the run cannot be shown to have been quiet"))))


# Cell by cell. The run's own answer above voided every timing for one busy minute, and a sweep that
# resumes after a busy spell has one by construction. A cell's timings are void if the load was over the
# ceiling at any reading taken while its driver was up, or within `lag` seconds after: the 1-minute average
# lags, so a job that starts in a cell's last seconds shows in the next reading and not in that cell's own.
# The readings are the sampler's, the window's own at each end of every try of every cell, and the
# driver's `load1_after` on each of the cell's rows. A cell is void too if the machine slept during the
# hold it ran in, and wherever the answer is not known: no start and end on record, or a line for them
# that is not whole, or one that says the try was refused; a reading that does not parse; a reading with
# no time to place it by, which then counts against every cell; a hold whose sleeps were not counted; no
# sampler reading at all. Unknown is not quiet.
readings = list(sampler)
tries = {}  # the last try of each cell, which is the one whose rows are in the cell's file
for f in fields("cell-times.txt"):
    if f:
        # The last line that names the cell, whole or not: an earlier try must not answer for a later
        # one whose line was cut short.
        tries[f[0]] = f
    if len(f) == 7:
        readings += [(number(f[3]), number(f[5])), (number(f[4]), number(f[6]))]
adrift = sum(1 for at, _ in readings if at is None)
hold_sleeps = {}  # every count written for a hold: there is one, and a second must not hide the first
for f in fields("hold-sleeps.txt"):
    if f:
        hold_sleeps.setdefault(f[0], []).append(number(f[1]) if len(f) == 2 else None)
rows_of = {}
for r in runs:
    rows_of.setdefault(str(r.get("cell")), []).append(r)
cells = []
for name in sorted(rows_of):
    entry = {"cell": name, "hold": None, "start": None, "end": None, "load1_peak": None, "load1_readings": 0}
    record = tries.get(name)
    whole = record is not None and len(record) == 7
    start, end = (number(record[3]), number(record[4])) if whole else (None, None)
    if record is None:
        reason = "no start and end are on record for it, so it cannot be shown to have been quiet"
    elif not whole:
        reason = "the line for its last try is not whole"
    elif record[2] == refused_rc:
        # A refused try writes no row, so these rows are from a try whose line is missing.
        reason = "the last try on record for it was refused, and a refused try writes no row"
    elif start is None or end is None:
        reason = "its start or its end does not parse"
    elif end < start:
        reason = "its end is before its start"
    else:
        seen = [value for at, value in readings if at is not None and start <= at <= end + lag]
        seen += [number(r.get("load1_after")) for r in rows_of[name] if "load1_after" in r]
        known = [value for value in seen if value is not None]
        slept_in_hold = hold_sleeps.get(record[1])
        entry.update(hold=record[1], start=start, end=end, load1_readings=len(known),
                     load1_peak=max(known) if known else None)
        if peak is None:
            reason = "no load samples were recorded, so no cell can be shown to have been quiet"
        elif adrift:
            reason = "a load reading has no time to place it by, so it counts against every cell"
        elif len(known) != len(seen):
            reason = "a load reading taken while it ran does not parse"
        elif max(known) > ceiling:
            reason = (f"load1 reached {max(known)} against a ceiling of {ceiling} between its start and "
                      f"{lag:g} s after its end")
        elif not slept_in_hold or None in slept_in_hold:
            reason = f"the sleeps of hold {record[1]} were not counted"
        elif any(count != 0 for count in slept_in_hold):
            reason = f"the machine slept during hold {record[1]}"
        else:
            reason = None
    entry.update(void=reason is not None, reason=reason)
    cells.append(entry)
void_cells = [c["cell"] for c in cells if c["void"]]
if not cells:
    # Nothing was timed, so there is no cell to judge: the run's own answer, as it always was.
    void_timings, void_reason = slept or not loads_ok, run_reason
elif not void_cells:
    void_timings, void_reason = False, None
elif len(void_cells) < len(cells):
    void_timings = True
    void_reason = (f"{len(void_cells)} of {len(cells)} timed cells are void; the ms columns are built "
                   f"from the other {len(cells) - len(void_cells)}")
else:
    void_timings = True
    void_reason = run_reason or (f"each of the {len(cells)} timed cells is void; the first, "
                                 f"{cells[0]['cell']}: {cells[0]['reason']}")
(out / "validity.json").write_text(json.dumps({
    # Cells, not a driver exit code: every cell is its own process, so there is no
    # single rc to report and an arm missing from the table is the failure to show.
    "cells_with_rows": len(data.get("merged_from", [])),
    "runs": len(runs),
    "arms": len({r.get("variant") for r in runs}),
    "arm_prompt_groups": len({(r.get("variant"), r.get("prompt")) for r in runs}),
    "halted_by_stop_file": bool(halted),
    # The driver's quiet gate ran out its deadline in a cell, and the sweep could not wait that out:
    # its resumes were used, or the waiting it may do was.
    "ended_not_quiet": bool(not_quiet),
    # How many times the lock and production were given back for a busy spell and taken again.
    "resumes": resumes,
    # Why the sweep ended before its last cell, in a sentence; null if it ran them all.
    "end_reason": end_reason or None,
    "binary_sha256_prefix": sha,
    # The first hold's reading and the report's, and how many sleeps fell inside a hold. Only those void:
    # between holds no cell is running, and the wait there can be hours.
    "sleeps_before": before, "sleeps_after": after, "sleeps_under_lock": int(sys.argv[9]),
    "load1_peak": peak, "load1_samples": samples, "load1_ceiling": ceiling, "load1_lag_s": lag,
    # Timing validity, cell by cell: a sleep inside a hold fabricates rates (perf_counter stops across
    # sleep), and a busy CPU invalidates them even with memory ample. Both void the ms columns of the cells
    # they touched while leaving the cell coverage and the output digests usable, so the record says which
    # is which instead of discarding the run.
    "cells": cells,
    "cells_timed": len(cells), "cells_void": len(void_cells), "void_cells": void_cells,
    # True if any timed cell is void, so a reader that asks only this is never told that a run with void
    # cells in it is clean. With no timed cell it is the run's own answer, as it was.
    "void_timings": void_timings,
    "timings_void_reason": void_reason,
    "note": "perf_counter stops across macOS sleep, so a sleep inside a hold fabricates rates; load is read "
            "at each end of every cell, every 60 s by a sampler and by the driver after each row, because a "
            "saturated CPU voids timings even when memory is ample and the entry gate alone cannot see a "
            "job that starts mid-run; `cells` says which cells that voids, and the ledger builds its ms "
            "columns from the others; read n per cell from the ledger, since a void cell or one that died "
            "leaves its group thin rather than failing the run",
}, indent=1))
EOF

say "--- ledger ---"
python3 - "$OUT_DIR" <<'EOF'
import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
src = out / "port-flags.json"
if not src.exists():
    print("no results file")
    raise SystemExit(1)
d = json.loads(src.read_text())
runs = d.get("runs", [])

# Say it before the table, not after it. A banner at the end of a long ledger is what a reader pastes past on
# the way to the numbers, and the ms/token column is the only thing anyone quotes from this output.
try:
    val = json.loads((out / "validity.json").read_text())
except Exception:
    val = {}
# The record judges the timings cell by cell. With some cells void, their rows are left out of the ms
# columns and the table is built from the rest; with every cell void, or a record from before there were
# cells in it, the whole table is printed for completeness under the banner, as it always was.
judged = {str(c.get("cell")): c for c in val.get("cells") or [] if isinstance(c, dict)}
void_cells = sorted(name for name, c in judged.items() if c.get("void"))
left_out: set[str] = set()
if val.get("void_timings") and len(void_cells) == len(judged):
    print(f"TIMINGS VOID: {val.get('timings_void_reason', 'reason not recorded')}")
    print("  the ms/token table below is printed for completeness. Digests and cell coverage remain valid.\n")
elif void_cells:
    left_out = set(void_cells)
    print(f"TIMINGS PARTLY VOID: {len(void_cells)} of {len(judged)} timed cells are left out of the ms columns")
    for name in void_cells:
        print(f"  {name}: {judged[name].get('reason')}")
    print("  n in the table counts the cells that are left. Digests and cell coverage cover every cell.\n")
elif judged:
    peaks = [c["load1_peak"] for c in judged.values() if c.get("load1_peak") is not None]
    print(f"timings qualified: {len(judged)} timed cells, none void; no sleep in their holds, and the highest "
          f"load1 reading against any of them is {max(peaks) if peaks else None} "
          f"(ceiling {val.get('load1_ceiling')})\n")
elif val:
    print(f"timings qualified: no sleep, load1 peak {val.get('load1_peak')} over "
          f"{val.get('load1_samples')} samples (ceiling {val.get('load1_ceiling')})\n")
else:
    print("NOTE: no validity.json, so nothing here is qualified as quiet or void\n")
arms: dict[str, dict[str, list[float]]] = {}
drafted: dict[str, int] = {}
timed = unmoded = 0
for r in runs:
    if "decode_ms_per_token" not in r:
        continue
    timed += 1
    name = r["prompt"]
    # Split on the recorded mode, not on a suffix `prompt` never carries. A run with no mode is refused rather
    # than defaulted into greedy, which is how the pooling happened in the first place.
    mode = r.get("mode")
    if mode not in ("greedy", "sampled"):
        unmoded += 1
        continue
    keyed = f"{name}-{mode}"
    # The arm and its column are there whether or not the row is counted: an arm whose only rows are from
    # void cells still has a line in the table, with its draft count and nothing in the ms column.
    column = arms.setdefault(r["variant"], {}).setdefault(keyed, [])
    if str(r.get("cell")) not in left_out:
        column.append(r["decode_ms_per_token"])
    stats = r.get("server_timings") or {}
    drafted[r["variant"]] = drafted.get(r["variant"], 0) + int(stats.get("draft_n") or 0)
# Refused, and said so. Refusing in silence left the table to explain itself wrongly: on the committed
# 2026-12-20 results, whose rows predate the mode field, this skipped all 78 and then reported that no 'ar'
# rows had landed, when 6 had.
if unmoded:
    print(f"REFUSED {unmoded}/{timed} timed rows: no recorded mode (greedy or sampled), so they are in no column")

cols = sorted({c for v in arms.values() for c in v})
print(f"{'arm':14s} " + " ".join(f"{c:>17s}" for c in cols))
print(f"{'':14s} " + " ".join(f"{'median/n/spread':>17s}" for _ in cols))
# `arms["ar"]` maps a column name to a *list* of measurements, so this median takes the list and the
# filter asks whether it is non-empty. It read `statistics.median(v[c])` and `if v.get(c)`, which raised
# AttributeError on the first sweep that actually landed the reference arm -- the one case where the
# deltas matter -- so the ledger never printed a table and every number I quoted from it came from the
# per-row JSON instead. `v.get(c)` on a list has no meaning, and there is no such thing as a KeyError
# here to catch: the line was wrong in both halves.
base = {c: statistics.median(v) for c, v in arms.get("ar", {}).items() if v}
if not base:
    ar_void = any(r.get("variant") == "ar" and str(r.get("cell")) in left_out for r in runs)
    print("NOTE: no 'ar' rows " + ("were admitted" if unmoded else
                                   "are left once the void cells are out" if ar_void else "landed")
          + ", so no arm has a reference and every 'vs ar' column below is empty")

# The noise floor is measured, not assumed. `ar-again` is the same configuration run twice for exactly this
# purpose, and tonight it drifted +0.06 / +0.21 / -0.07 ms greedy and -0.35 / -0.50 / +0.40 ms sampled against
# its own within-cell spreads of 0.10-0.52. So "clears the cell's own spread" is NOT a sufficient bar: the null
# control cleared it on three of six columns while being, by construction, a delta of zero. Within-run spread
# measures jitter; run-to-run reproducibility is the thing a 0.3 ms claim actually needs to beat.
#
# Each column's bar is therefore max(within-cell spread, |null drift|, pooled spread of both null arms), and a
# delta inside it is reported as undetermined rather than as a direction.
null_drift = {}
if "ar-again" in arms:
    for c, vals in arms["ar-again"].items():
        if vals and c in base:
            null_drift[c] = abs(statistics.median(vals) - base[c])
if null_drift:
    worst = max(null_drift.values())
    print("null control (ar-again, identical configuration) drift per column: "
          + " ".join(f"{c}={d:+.2f}" for c, d in sorted(null_drift.items())))
    print(f"  -> a delta must clear both its cell spread and this drift; largest observed drift {worst:.2f} ms")

for label in sorted(arms):
    cells, notes = [], []
    for c in cols:
        vals = arms[label].get(c, [])
        if not vals:
            cells.append(f"{'-':>17s}")
            continue
        med = statistics.median(vals)
        # Spread is printed with every cell because it is what makes a delta legible.
        spread = max(vals) - min(vals) if len(vals) > 1 else 0.0
        cells.append(f"{med:6.2f}/{len(vals)}/{spread:5.2f}")
        if label != "ar" and c in base:
            d = med - base[c]
            bar = max(spread, null_drift.get(c, 0.0))
            if len(vals) < 2:
                tag = "undetermined: n=1, no spread"
            # Leaving void cells out can thin the reference or take the null control from a column, and
            # a delta against either is not a finding: with no drift to clear, any difference "resolves".
            elif len(arms["ar"][c]) < 2:
                tag = "undetermined: the reference has n=1"
            elif "ar-again" in arms and len(arms["ar-again"].get(c, [])) < 2:
                tag = ("undetermined: the null control has n=1" if arms["ar-again"].get(c)
                       else "undetermined: no null control in this column")
            elif abs(d) <= bar:
                tag = f"inside the {bar:.2f} ms floor"
            else:
                tag = f"resolved (floor {bar:.2f})"
            notes.append(f"{c}: {d:+.2f} {tag}")
    print(f"{label:14s} " + " ".join(cells) + f"   draft_n {drafted.get(label, 0):6d}"
          + ("   reference" if label == "ar" else ""))
    for n in notes:
        print(f"{'':14s}   {n}")
loads = [r.get("load1_after") for r in runs if r.get("load1_after") is not None]
if loads:
    print(f"\nload after variants: min {min(loads)} median {statistics.median(loads)} max {max(loads)}")
shas = {}
for r in runs:
    if r.get("prompt") == "short":
        # Digests are keyed by mode as well as arm. Greedy and sampled generate different text, so pooling
        # them showed one identical pair across every arm tonight and would have hidden an arm that changed
        # bits in only one of the two modes.
        shas.setdefault((r["variant"], r.get("mode", "unknown")), set()).add(r.get("text_sha"))
print("short-prompt output digests per arm and mode (an arm that changes bits shows here):")
for (label, mode), values in sorted(shas.items()):
    print(f"  {label:14s} {mode:8s} {sorted(values)}")
EOF

say "=== done, $OUT_DIR ==="
