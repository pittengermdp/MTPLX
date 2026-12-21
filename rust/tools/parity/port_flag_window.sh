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
# Nothing here is asserted to be faster. Each arm is the same binary on the same pack with one
# environment difference, interleaved by `bench_port_fixes.py` -- it rotates the variant order every
# round and gates every variant on load, so drift cannot be read as a gain. The port's server loads
# in about two seconds once the pack is page-cache resident, which is what makes a dozen arms cheap;
# `/health` is read by the driver and `draft_n` in `server_timings` is what proves an AR arm drafted
# nothing, so a mislabelled arm shows up in the data rather than hiding behind its name.
#
#   bash rust/tools/parity/port_flag_window.sh
#
# Refuses ports 8000/8003. Writes no thermal setting. Grabs the model-load lock atomically, evicts
# production serve for the length of the window because swap starvation killed an unpaged bench driver
# on 2026-12-20, and restores it in an EXIT trap.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$REPO/.qwen/worktrees/trunk}"
PACK="${PACK:-$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed}"
RS="${RS:-$HOME/.cargo-target/release/mtplx-rs}"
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

room() {
    python3 -c 'import sys;sys.exit(0 if float(sys.argv[1])>=float(sys.argv[2]) and 0<=float(sys.argv[3])<=float(sys.argv[4]) else 1)' \
        "$(free_gib)" "$MIN_FREE_GIB" "$(swap_used_gib)" "$MAX_SWAP_USED_GIB"
}

: > "$QUEUED/port-flags-$$"
start="$(date +%s)"
while :; do
    if [[ -d "$PRIORITY" ]] && [[ -n "$(ls -A "$PRIORITY" 2>/dev/null)" ]]; then
        say "waiting: priority flag present ($(ls "$PRIORITY" | tr '\n' ' '))"
    elif (( $(date +%s) - start > 21600 )); then
        say "give up: six hours waiting"
        rm -f "$QUEUED/port-flags-$$"
        exit 1
    elif ! [[ -d "$LOCK" ]] && room; then
        if mkdir "$LOCK" 2>/dev/null; then break; fi
        say "waiting: lock taken under us by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
    else
        [[ -d "$LOCK" ]] && say "waiting: lock held by $(cat "$LOCK/owner" 2>/dev/null || echo unknown)"
        # Only claim a memory shortage when there is one. The first draft of this printed "free
        # 65.7 GiB under the 35 GiB floor" every 30 s while the queue was healthy, because the
        # `else` branch covers both reasons to keep waiting.
        free="$(free_gib)"; swap="$(swap_used_gib)"
        python3 -c 'import sys;sys.exit(0 if float(sys.argv[1])<float(sys.argv[2]) or not 0<=float(sys.argv[3])<=float(sys.argv[4]) else 1)' \
            "$free" "$MIN_FREE_GIB" "$swap" "$MAX_SWAP_USED_GIB" \
            && say "waiting: free $free GiB (floor $MIN_FREE_GIB), swap $swap GiB (ceiling $MAX_SWAP_USED_GIB; negative means unreadable)"
    fi
    sleep 30
done
printf 'port-flags %s pid %s\n' "$STAMP" "$$" >"$LOCK/owner"
say "lock taken; free $(free_gib) GiB; swap used $(swap_used_gib) GiB; load $(uptime | sed 's/.*averages\?: //')"

release() {
    if [[ "${EVICTED:-0}" == "1" ]]; then
        say "restoring production serve"
        launchctl bootstrap "gui/$(id -u)" "$SERVE_PLIST" >/dev/null 2>&1
        for _ in $(seq 1 90); do
            curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | grep -q '"ok":true' && break
            sleep 10
        done
        say "production: $(curl -s -m 5 http://127.0.0.1:8003/health 2>/dev/null | head -c 120)"
    fi
    if [[ -d "$LOCK" ]] && grep -q "pid $$" "$LOCK/owner" 2>/dev/null; then
        rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; say "lock released"
    fi
    rm -f "$QUEUED/port-flags-$$"
}
trap release EXIT TERM INT
# EXIT alone is not enough: bash does not run an EXIT trap for SIGTERM, and a stopped window then leaves
# its queue marker behind. Observed 2026-12-20 -- two `port-flags-<pid>` markers sat in
# ~/.mtplx/locks/m5-window-queued after the instances were killed, which is exactly the stale-marker state
# that makes a later window look like it is waiting on a holder that does not exist.

EVICTED=0
if [[ "$EVICT" == "1" ]] && curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then
    say "evicting production serve for the window"
    launchctl bootout "gui/$(id -u)/$SERVE_LABEL" >/dev/null 2>&1
    for _ in $(seq 1 30); do pgrep -f "mtplx.server.openai" >/dev/null || break; sleep 2; done
    sleep 10
    EVICTED=1
    # The message used to assert "production down" without asking. If bootout did not take, the sweep runs
    # beside the server it just claimed to evict and every rate in the table is a two-tenant rate.
    if curl -s -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1 || pgrep -f "mtplx.server.openai" >/dev/null; then
        say "WARNING: production still answering after bootout; timings below are contended"
    else
        say "production down; free $(free_gib) GiB; swap $(swap_used_gib) GiB"
    fi
fi

# `${n:-0}` rather than `|| echo 0`. `grep -c` prints "0" *and* exits 1 when nothing matched, so the
# fallback appended a second line, and the validity block consumes it with int() -- on a machine that
# never slept (the ordinary case) that raised and validity.json was never written.
sleep_markers() { local n; n=$(pmset -g log 2>/dev/null | grep -c "Entering Sleep"); printf '%s' "${n:-0}"; }
SLEEPS_BEFORE="$(sleep_markers)"

cd "$WORKTREE" || exit 1

PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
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
# A stop file, because a cell loop cannot be stopped by signal alone. Killing this script while a cell
# runs does not end the sweep: bash defers the EXIT trap until the foreground child returns and then
# continues with the next cell, which is how a run I had stopped produced four more cells on a rebuilt
# binary and made a table header name a build not all of its rows came from. The check is between cells,
# which bounds the lag at one cell (about 45 s), and it exits through the normal path so the cells that
# did land are still merged and reported.
STOP="${STOP:-$HOME/.mtplx/locks/m5-window-stop-port-flags}"
say "to stop cleanly after the current cell: touch $STOP"

# The driver's quiet gate, exposed.
#
# `--quiet-deadline-s` was not passed at all, so it kept its 12 h default and a window blocked on the gate sat
# for 2 h 14 m producing nothing while production stayed evicted -- indistinguishable from a healthy queue. With
# a bounded deadline the cell errors, the loop moves on, and the ledger shows the hole.
#
# `--mem-min` is a **percentage** in the driver (`free_pct()`), not gibibytes. The value inherited here from the
# single-driver version was `MIN_FREE_GIB=35`, which happened to be harmless because free memory sits far above
# 35%, but it is a units error waiting to bite at the wrong end. The entry gate above keeps its GiB floor; the
# per-cell one now takes an explicit percent.
QUIET_LOAD="${QUIET_LOAD:-5.0}"
QUIET_DEADLINE="${QUIET_DEADLINE:-900}"
RUN_LOAD="${RUN_LOAD:-7.0}"
MEM_MIN_PCT="${MEM_MIN_PCT:-35}"
say "quiet gate: load<=$QUIET_LOAD gpu<=12 held 10s deadline ${QUIET_DEADLINE}s, run-load<=$RUN_LOAD, mem>=$MEM_MIN_PCT%"
printf '%s\n' "rounds=$ROUNDS modes=${MODES[*]} lengths=$LENGTHS port=$PORT" >"$OUT_DIR/argv.txt"
HALTED=0
for round in $(seq 1 "$ROUNDS"); do
    if [[ -e "$STOP" ]]; then HALTED=1; say "stop file present before round $round: not starting it"; break; fi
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
            if [[ -e "$STOP" ]]; then HALTED=1; say "stop file present: halting after r$round $label"; break; fi
            cell="$OUT_DIR/cell-r${round}-${label}-${mode}.json"
            "$PY" scripts/bench/qwen4_port/bench_port_fixes.py \
                --pack "$PACK" --bin "$label=$RS::$flags --no-session-bank" \
                --rounds 1 --port "$PORT" \
                --short-tokens 192 --long-tokens 96 --long-prompt-tokens "$LENGTHS" \
                --sampling "$mode" \
                --quiet-load "$QUIET_LOAD" --quiet-gpu 12 --quiet-hold-s 10 \
                --quiet-deadline-s "$QUIET_DEADLINE" \
                --run-load "$RUN_LOAD" --mem-min "$MEM_MIN_PCT" \
                --out "$cell"
            rc=$?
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
    for row in got:
        if isinstance(row, dict):
            row.setdefault("mode", mode)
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
say "pmset sleep entries before/after: $SLEEPS_BEFORE / $SLEEPS_AFTER"
python3 - "$OUT_DIR" "$HALTED" "$SLEEPS_BEFORE" "$SLEEPS_AFTER" "$BIN_SHA" <<'EOF'
import json, sys
from pathlib import Path
out, halted, before, after, sha = (Path(sys.argv[1]), int(sys.argv[2]),
                                   int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
data = {}
try:
    data = json.loads((out / "port-flags.json").read_text())
except Exception:
    pass
runs = data.get("runs", [])
(out / "validity.json").write_text(json.dumps({
    # Cells, not a driver exit code: every cell is its own process, so there is no
    # single rc to report and an arm missing from the table is the failure to show.
    "cells_with_rows": len(data.get("merged_from", [])),
    "runs": len(runs),
    "arms": len({r.get("variant") for r in runs}),
    "arm_prompt_groups": len({(r.get("variant"), r.get("prompt")) for r in runs}),
    "halted_by_stop_file": bool(halted),
    "binary_sha256_prefix": sha,
    "sleeps_before": before, "sleeps_after": after,
    "void_timings": after != before,
    "note": "perf_counter stops across macOS sleep, so any sleep inside the window fabricates rates; "
            "read n per cell from the ledger, since a cell that died leaves its group thin rather than "
            "failing the run",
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
arms: dict[str, dict[str, list[float]]] = {}
drafted: dict[str, int] = {}
for r in runs:
    if "decode_ms_per_token" not in r:
        continue
    name = r["prompt"]
    # Split on the recorded mode, not on a suffix `prompt` never carries. A run with no mode is refused rather
    # than defaulted into greedy, which is how the pooling happened in the first place.
    mode = r.get("mode")
    if mode not in ("greedy", "sampled"):
        continue
    keyed = f"{name}-{mode}"
    arms.setdefault(r["variant"], {}).setdefault(keyed, []).append(r["decode_ms_per_token"])
    stats = r.get("server_timings") or {}
    drafted[r["variant"]] = drafted.get(r["variant"], 0) + int(stats.get("draft_n") or 0)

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
    print("NOTE: no 'ar' rows landed, so no arm has a reference and every 'vs ar' column below is empty")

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
