#!/bin/bash
# Is the port's 1.79x deficit real, or is it width 4 measured against width 8?

# The 2026-12-19 sampled table benched the port at `--block-width 4` against the live
# production serve. Production sets no MTPLX_BLOCK_DRAFT_WIDTH, and on M5+ NAX a lossless
# greedy drafter stays at M = block_size, which this pack's block_drafter/config.json says
# is 8. So the two sides were not drafting the same width, and the port's marginal verify
# row is several times Python's -- which is exactly the condition under which a narrower
# block is the port's best answer and a wider one is Python's. Sweeping the port's own
# width finds its optimum instead of assuming one, and says what its marginal row costs
# from the server side rather than from an inference.
#
# PAIR (MTPLX_FUSED_GATE_UP=1) is on in every arm: it changes no token and bought 9.1%
# greedy, so leaving it out would measure an arm nobody intends to serve.
#
# `sampled_spec_arm.py` takes and releases the m5-model-load lock itself and refuses to
# start below its free-memory floor, so this script only has to wait for the lock to be
# clear enough to try. It reads every arm back from /health and aborts on a mismatch, which
# is what makes the table an arm effect rather than a configuration accident.
#
#   bash rust/tools/parity/width_sweep_window.sh
#
# Refuses ports 8000/8003 and writes no thermal setting. A TERM or INT ends the window at once: the driver
# is stopped, and on a TERM it stops its server and gives back the lock it took.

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
LOCK="$HOME/.mtplx/locks/m5-model-load"
QUEUED="$HOME/.mtplx/locks/m5-window-queued"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/width-sweep-$STAMP}"
LOG="$OUT_DIR/window.log"
PORT="${PORT:-8096}"
# Six rounds, not three. The driver's load gate `continue`s past a voided round rather than
# retrying it, so with seven arms and three rounds one load spike can leave a median over two
# samples -- and on 2026-12-19 a collision voided 19 of 21 rounds outright. The extra rounds
# buy survivors, and the arm order already rotates so a slow arm is not always measured first.
ROUNDS="${ROUNDS:-6}"
TOKENS="${TOKENS:-256}"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== width sweep $STAMP, port $PORT, $ROUNDS rounds x $TOKENS tokens ==="
say "binary $RS sha256 $(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)"
[[ -x "$RS" ]] || { say "abort: no release binary at $RS"; exit 1; }

# Mark the queue and let the driver own the lock. A check-then-act here -- wait for the lock
# to be free, then tell the driver to go take it -- raced on 2026-12-19: block_census_window.sh
# entered the gap, both sides held a resident 35B at once, load hit 20.8, and the driver's own
# gate correctly voided nineteen of twenty-one rounds. The driver takes and releases
# m5-model-load itself and refuses below its memory floor, so there is nothing to pre-check.
#
# One way out, at the end or by a stop. A stop (TERM or INT) exits, and the EXIT trap stops the driver and
# then removes the marker. It was a trap that only removed the marker: on a TERM bash ran it and was gone,
# and the sweep went on under the lock its driver holds, with nothing in the queue to say so.
child="" # the step in hand, while one is up: its pid, which is also its process group
step() { # run "$@" as the step in hand, and return its exit code
    # In the background and waited for, because bash acts on a signal only when the command in hand
    # returns. In a process group of its own, which is what `set -m` gives a background command, because
    # the driver starts a server for each arm.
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
    trap '' TERM INT # a second stop must not cut this short with the driver still up
    if [[ -n "$child" ]]; then
        # TERM to the whole group, on which the driver stops its server and gives back the lock; then 45 s;
        # then KILL.
        kill -TERM -- "-$child" 2>/dev/null
        for _ in $(seq 1 45); do kill -0 -- "-$child" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$child" 2>/dev/null
        wait "$child" 2>/dev/null
    fi
    rm -f "$QUEUED/width-sweep-$$"
}
trap release EXIT
# A stop can land inside a step whose output goes to a file of its own. Point this shell's output back at
# the window's log first, so that the stop and what is given back are written where the rest of the run is.
trap 'exec >>"$LOG" 2>&1; say "stopped by TERM"; exit 143' TERM
trap 'exec >>"$LOG" 2>&1; say "stopped by INT"; exit 130' INT
: > "$QUEUED/width-sweep-$$"

# Timing validity evidence, recorded rather than assumed. Load, swap and the top CPU
# consumers are logged because a saturated machine voids ms/token even with memory free,
# and a reader months later cannot otherwise tell a quiet run from a contended one.
say "preflight: uptime $(uptime | sed 's/^ *//')"
say "preflight: swap $(sysctl -n vm.swapusage)"
say "preflight: pressure $(memory_pressure 2>/dev/null | grep -i 'free percent' | head -1)"
say "preflight: top cpu $(ps -Ao pcpu,comm | sort -rn | head -3 | tr '\n' ' ')"
say "preflight: my other jobs $(pgrep -lf 'kl_bisect|verify_class_timing|mtplx-rs parity' | tr '\n' ' ' || echo none)"

cd "$WORKTREE" || exit 1
ARMS=()
for w in 2 3 4 6 8; do
    ARMS+=(--arm "w${w}=${RS}::--block-width ${w} --sampled-speculation MTPLX_FUSED_GATE_UP=1")
done
# Greedy at the widest width separates a trunk that is slow per row from a chain path
# that is slow: same drafting, no rejection sampling.
ARMS+=(--arm "w8-greedy=${RS}::--block-width 8 MTPLX_FUSED_GATE_UP=1")
# The undrafted baseline, which is the denominator of every per-row cost in this table.
# It needs an explicit `--block-width 0`: omitting the flag leaves the drafter loaded and
# greedy drafts anyway, which is how an arm named `ar_only` on 2026-12-19 was actually a
# width-4 drafted rate. arm_health now refuses that mismatch instead of recording it.
ARMS+=(--arm "ar0=${RS}::--block-width 0 MTPLX_FUSED_GATE_UP=1")

PYTHONPATH="$WORKTREE" step "$PY" -u scripts/bench/qwen4_port/sampled_spec_arm.py \
    --pack "$PACK" --bin "$RS" --port "$PORT" --rounds "$ROUNDS" --tokens "$TOKENS" \
    --out "$OUT_DIR/width-sweep.json" "${ARMS[@]}"
rc=$?
say "driver rc=$rc -> $OUT_DIR/width-sweep.json"

# The driver writes its own summary and its per-arm /health read-back; print both, because
# the health row is what proves each arm really served the width its label claims.
python3 - "$OUT_DIR/width-sweep.json" <<'EOF'
import json, sys
doc = json.load(open(sys.argv[1]))
print(f"{'arm':12s} {'sampling':9s} {'ms/token':>9s} {'tok/s':>7s} {'accept':>7s}  "
      f"{'mode/width as served':>24s}")
for key, row in sorted((doc.get("summary") or {}).items()):
    arm, _, sampling = key.partition("/")
    health = (doc.get("health") or {}).get(arm) or {}
    served = f"{health.get('generation_mode')}/{health.get('block_width')}"
    print(f"{arm:12s} {sampling:9s} {row['decode_ms_median']:9.3f} {row['tok_s_median']:7.1f} "
          f"{str(row['acceptance_median']):>7s}  {served:>24s}  n={row['n']}")
for label, health in sorted((doc.get("health") or {}).items()):
    if health.get("sampled_speculation") is not None:
        print(f"  health {label}: sampled={health.get('sampled_speculation')} "
              f"draft_temperature={health.get('draft_temperature')} "
              f"loaded_s={health.get('loaded_s')}")
if doc.get("errors"):
    # The driver records two different shapes here: {"void": "load"} when its own load gate
    # discarded a round and {"error": ...} when an arm actually failed. Reading only
    # "error" raised KeyError on the first run, where nineteen entries were voids.
    voids = [e for e in doc["errors"] if "void" in e]
    hard = [e for e in doc["errors"] if "error" in e]
    print(f"voided rounds: {len(voids)}  failed arms: {len(hard)}")
    for err in hard[:5]:
        print(f"  round {err['round']} {err['arm']}: {err['error'][:160]}")
    if voids and not doc.get("summary"):
        print("  every round was voided: the machine was too busy, re-run alone")
EOF
say "=== done, $OUT_DIR ==="
if (( rc != 0 )); then
    say "failing: the sweep driver exited $rc"
    exit "$rc"
fi
