#!/bin/bash
# Is the port's proposal work fixed at the pack's block_size, whatever width it serves?

# Verified in code, not inferred: `block_score` (`mtplx-qwen4/src/model.rs:640-659`) sizes its block
# from `drafter.spec.block_size`, which comes from the pack's `block_drafter/config.json` (= 8 for
# Optimized-Speed) and NOT from `serve --block-width`. It embeds `block_size` ids, runs the drafter
# layers, applies the 248,320-vocabulary `lm_head` to `block_size - 1` rows, and only afterwards
# `lane.rs` does `drafts.truncate(k)`. So a server set to width 2 is proposed exactly as much work as
# one set to width 8, and keeps 1 of 7 drafts.
#
# If that is true the draft phase is FLAT in width, and the fix is to score `k + 1` rows instead of
# `block_size` -- which would make narrow widths cheap for the first time. If draft rises with width,
# the spec is being clamped somewhere I have not read, and the whole idea is wrong. This script is
# written to be able to say so.
#
# What this does NOT do is compare the port's draft seconds against Python's. Python reports
# `accept_time_s = 0.0` and its phase buckets cover 7.6-8.4% of a measured round, while the port's
# cover 100-102%; the two timers do not span the same work, so a cross-runtime draft ratio is
# meaningless. That error was published in the plan on 2026-12-19 and retracted the same evening.
#
# Runs on the 36-layer slice beside production: it is the smallest cut that satisfies the drafter's
# taps at layers 19-35, so no model-load window and no eviction are needed. Requires the GPU to be
# otherwise quiet -- a contended round cost is void, so load is recorded before every arm.
#
#   bash rust/tools/parity/proposal_rows_probe.sh [pack] [widths]

set -uo pipefail

PACK="${1:-$HOME/.mtplx/slices/qwen4-speed-36L}"
WIDTHS="${2:-2 4 6 8}"
PORT="${PORT:-8097}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
# Not the machine-wide target directory: `~/.cargo-target/release/mtplx-rs` holds
# whichever worktree built there last, and this window does not build. Use this
# tree's own artifact, and refuse rather than serve a foreign engine.
RS="${RS:-$WORKTREE/rust/target/release/mtplx-rs}"
# The build and the binary must agree on a target directory: RS names this tree's own, so
# `cargo` has to write there. Without this a window that builds logs the sha of one artifact
# and execs whatever another tree left in the shared directory.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORKTREE/rust/target}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/proposal-rows-$STAMP}"
LOG="$OUT_DIR/window.log"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }

say "=== proposal-rows probe $STAMP ==="
say "pack $PACK  widths: $WIDTHS  port $PORT"
say "binary $RS sha256 $(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)"
[[ -x "$RS" ]] || { say "abort: no release binary at $RS"; exit 1; }
[[ -d "$PACK" ]] || { say "abort: no pack at $PACK"; exit 1; }

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null
        say "server $SERVER_PID stopped"
    fi
}
trap cleanup EXIT

wait_ready() {
    for _ in $(seq 1 30); do
        curl -s -m 4 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status":"ok"' && return 0
        sleep 4
    done
    return 1
}

say "preflight: uptime $(uptime | sed 's/^ *//')"
say "preflight: swap $(sysctl -n vm.swapusage)"
say "preflight: competing $(pgrep -lf 'sampled_spec_arm|verify_class_timing|kl_bisect|mtplx-rs serve' | grep -v "port $PORT" | tr '\n' ' ' || echo none)"

# A round cost measured on a loaded machine is void even when memory is ample, and this probe's
# whole answer is a shape (flat or rising) -- which contention can produce either way. So wait for
# quiet before each arm rather than only once, and record what made us wait.
wait_quiet() {
    local ceiling="$1" waited=0
    while :; do
        local load
        load="$(sysctl -n vm.loadavg | tr -dc '0-9. ' | awk '{print $1}')"
        if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' \
                "$load" "$ceiling"; then
            [[ $waited -gt 0 ]] && say "  quiet reached after ${waited}s"
            return 0
        fi
        if (( waited > 1800 )); then
            say "  giving up: load still $load above $ceiling after 30 min"
            return 1
        fi
        (( waited % 120 == 0 )) && say "  waiting for quiet: load $load > $ceiling"
        sleep 20
        waited=$((waited + 20))
    done
}

LOAD_CEILING="${LOAD_CEILING:-8.0}"
# Context length matters more than anything else measured here: per-row attention costs
# 1.224 ms at 2,048 tokens against 0.265 ms at 128, and production serves 116K+. Setting
# PROMPT_WORDS runs the same arms on a long prompt so the width optimum can be checked at the
# shape that is actually served rather than assumed from a 40-token request.
PROMPT_WORDS="${PROMPT_WORDS:-0}"
say "prompt words: $PROMPT_WORDS"
for width in $WIDTHS; do
    say "--- block width $width ---"
    say "  load before start: $(uptime | sed 's/.*averages\?: //') (ceiling $LOAD_CEILING)"
    wait_quiet "$LOAD_CEILING" || { say "  SKIPPED arm w$width: machine never went quiet"; continue; }
    "$RS" serve --pack "$PACK" --port "$PORT" --block-width "$width" \
        --sampled-speculation >"$OUT_DIR/serve-w$width.log" 2>&1 &
    SERVER_PID=$!
    if ! wait_ready; then
        say "  FAILED to become ready; see $OUT_DIR/serve-w$width.log"
        kill "$SERVER_PID" 2>/dev/null; SERVER_PID=""
        continue
    fi
    # One warm-up request absorbs first-touch helper builds, then the measured four.
    "$PY" "$WORKTREE/scripts/bench/qwen4_port/probe_served_width.py" \
        --port "$PORT" --label "w$width" --requests 1 --max-tokens 32 --prompt-words "$PROMPT_WORDS" >/dev/null 2>&1
    "$PY" "$WORKTREE/scripts/bench/qwen4_port/probe_served_width.py" \
        --port "$PORT" --label "w$width" --requests 4 --max-tokens 128 --prompt-words "$PROMPT_WORDS" \
        >"$OUT_DIR/probe-w$width.txt" 2>&1
    say "  $(sed -n '3p' "$OUT_DIR/probe-w$width.txt")"
    say "  $(sed -n '4p' "$OUT_DIR/probe-w$width.txt")"
    say "  load after: $(uptime | sed 's/.*averages\?: //')"
    kill "$SERVER_PID" 2>/dev/null
    SERVER_PID=""
    sleep 6
done

say "--- verdict ---"
"$PY" - "$OUT_DIR" <<'EOF'
import json, re, statistics, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = {}
for probe in sorted(out.glob("probe-w*.txt")):
    width = int(re.search(r"w(\d+)", probe.name).group(1))
    # The probe's output ends in a newline, so rsplit's last part is empty and every arm
    # reported "no JSON tail" on its first run. Take the last non-empty line instead.
    lines = [line for line in probe.read_text().splitlines() if line.strip()]
    try:
        doc = json.loads(lines[-1])
    except json.JSONDecodeError:
        print(f"  w{width}: no JSON tail")
        continue
    for row in doc["rows"]:
        phases = [p for p in row["phase_rows"] if p["rounds"]]
        if not phases:
            continue
        drafted = sum(row["drafted"]) or 1
        accepted = sum(row["accepted"])
        draft = statistics.median(p["draft"] for p in phases if p["draft"] is not None)
        rounds = sum(p["rounds"] for p in phases)
        rows.setdefault(width, []).append({
            "mode": row["sampling"], "draft": draft,
            "per_round": round(draft, 3),
            "acc": round(accepted / drafted, 3),
            "rounds": rounds,
        })
print(f"{'width':>6s} {'arm':8s} {'draft ms/round':>15s} {'acc/drf':>8s}  rounds")
flat = []
for width in sorted(rows):
    for r in rows[width]:
        print(f"{width:6d} {r['mode']:8s} {r['draft']:15.3f} {r['acc']:8.3f}  {r['rounds']}")
        if r["mode"] == "sampled":
            flat.append((width, r["draft"]))
if len(flat) >= 3:
    xs = [f[0] for f in flat]
    ys = [f[1] for f in flat]
    slope = (ys[-1] - ys[0]) / (xs[-1] - xs[0]) if xs[-1] != xs[0] else 0.0
    spread = (max(ys) - min(ys)) / statistics.mean(ys)
    print(f"\n  sampled draft: slope {slope:+.3f} ms per unit width, spread {spread:.1%}")
    if abs(slope) < 0.15 and spread < 0.15:
        print("  FLAT: the proposal is scored at the pack's block_size whatever the served "
              "width, so narrow widths pay for drafts they truncate away.")
    elif slope > 0.3:
        print("  SCALES with width: something clamps the spec; the fixed-cost theory is wrong.")
    else:
        print("  Inconclusive between the two readings; re-run with more widths or requests.")
EOF
say "=== done, $OUT_DIR ==="
