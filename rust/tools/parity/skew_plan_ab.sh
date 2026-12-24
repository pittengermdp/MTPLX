#!/bin/bash
# Does the routing distribution decide which LUT4 tile plan wins? A/B the two tilings of the same paired
# gate/up launch across a concentration ladder, at the row counts the engine actually prefills.
#
# Why this window exists. #45 adopted Python's paired tile plan and served TTFT got 9.3% worse at a 2,422-token
# prompt (19,376 routed rows), while the isolated bench at that same row count said the plan was 8.5% *better*.
# The recorded hypothesis was routing skew: the bench spread rows evenly over 256 experts, and `tn`/`rg`/`tx`
# should partition skewed work differently. This window tests that, and on 2026-12-20 it **falsified** it: the
# armed plan stayed faster at 19,376 rows under every profile from perfectly even to 2,283 rows on one expert.
# What does move the sign is the row count (19,376 favors the plan, 64,176 opposes it), which is the same axis
# the pre-skew table already showed.
#
# Two things make the comparison readable rather than decorative:
#   - the unpaired arm is a null control. `MTPLX_QWEN4_PREFILL_PAIRED_PLAN` cannot change an unpaired launch,
#     so a systematic gap in `apart_ms` between the two processes is window drift, and it is printed next to
#     every verdict;
#   - passes alternate and a delta must beat the within-arm spread to be called anything, with n>=2 per arm.
#
# It runs no server and loads no model, so it takes no model-load lock and evicts nothing -- but it does use
# the GPU, so it refuses to start on a busy machine rather than measuring contention.
#
#   bash rust/tools/parity/skew_plan_ab.sh
#   ROUTES=19376 PASSES=3 bash rust/tools/parity/skew_plan_ab.sh

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}"
CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$HERE/results/skew-plan-$STAMP}"
TOKENS="${TOKENS:-2422,8022}"
SKEWS="${SKEWS:-even,uniform,zipf0.5,zipf1.0,zipf1.5,hot8,hot16,hot64,pinned8,pinned16}"
PASSES="${PASSES:-3}"
ROUNDS="${ROUNDS:-25}"
MAX_LOAD="${MAX_LOAD:-8}"
MAX_GPU="${MAX_GPU:-25}"

mkdir -p "$OUT_DIR"
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== skew/plan A/B $STAMP ==="
say "worktree $WORKTREE ($(git -C "$WORKTREE" rev-parse --short HEAD 2>/dev/null))"
say "tokens=$TOKENS skews=$SKEWS passes=$PASSES rounds=$ROUNDS"
printf '%s\n' "tokens=$TOKENS skews=$SKEWS passes=$PASSES rounds=$ROUNDS head=$(git -C "$WORKTREE" rev-parse --short HEAD)" \
    >"$OUT_DIR/argv.txt"

# Wait for a quiet machine, and say what is not quiet. GPU work beside a live server changes both arms, but
# not equally, and a drift this large is indistinguishable from the effect being measured. It gives up rather
# than measuring contention, because unlike a served window there is no eviction step here to justify waiting
# long: the next quiet slot is a minute away, not a licence to hold the machine.
QUIET_WAIT="${QUIET_WAIT:-420}"
start="$(date +%s)"
while :; do
    load="$(sysctl -n vm.loadavg | tr -dc '0-9. ' | awk '{print $1}')"
    gpu="$(ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -o '"Device Utilization %"=[0-9]*' | cut -d= -f2 | sort -rn | head -1)"
    if python3 -c "import sys;sys.exit(0 if float(sys.argv[1])<=float(sys.argv[2]) and float(sys.argv[3])<=float(sys.argv[4]) else 1)" \
        "${load:-99}" "$MAX_LOAD" "${gpu:-99}" "$MAX_GPU"; then
        break
    fi
    if (( $(date +%s) - start > QUIET_WAIT )); then
        say "abort: still not quiet after ${QUIET_WAIT}s (load1 ${load} > $MAX_LOAD or gpu ${gpu} > $MAX_GPU)"
        exit 1
    fi
    say "waiting: load1 ${load} (max $MAX_LOAD), gpu ${gpu}% (max $MAX_GPU)"
    sleep 15
done
say "entry state: load1=$load gpu=${gpu:-?}%"
printf '%s\n' "load1=$load gpu=$gpu" >"$OUT_DIR/entry-state.txt"

cd "$WORKTREE/rust" || exit 1
for pass in $(seq 1 "$PASSES"); do
    # Alternate the arm order by pass so a monotone drift across the window cannot land on one arm.
    if (( pass % 2 == 0 )); then order="armed default"; else order="default armed"; fi
    for plan in $order; do
        if [ "$plan" = "armed" ]; then export MTPLX_QWEN4_PREFILL_PAIRED_PLAN=1
        else unset MTPLX_QWEN4_PREFILL_PAIRED_PLAN; fi
        MTPLX_LUT4_TOKENS="$TOKENS" MTPLX_LUT4_ROUNDS="$ROUNDS" MTPLX_LUT4_SKEW="$SKEWS" \
            "$CARGO" test --release -q -p mtplx-mlx --test lut4_pairing -- \
            --ignored --exact pairing_prices_the_fused_launch --nocapture 2>/dev/null \
            | grep '^{"tokens"' >"$OUT_DIR/pass$pass-$plan.jsonl"
        say "pass $pass $plan rows=$(wc -l <"$OUT_DIR/pass$pass-$plan.jsonl" | tr -d ' ')"
    done
done
unset MTPLX_QWEN4_PREFILL_PAIRED_PLAN

"$PY" - "$OUT_DIR" <<'EOF'
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path
out = Path(sys.argv[1])
data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
plan_of, stats_of = {}, {}
for f in sorted(out.glob("pass*-*.jsonl")):
    arm = f.name.split("-")[-1].split(".")[0]
    for line in f.read_text().splitlines():
        r = json.loads(line)
        key = (r["routes"], r["skew"])
        data[key][arm]["paired"].append(r["paired_ms"])
        data[key][arm]["apart"].append(r["apart_ms"])
        plan_of[(key, arm)] = r["paired_plan"]
        stats_of[key] = (r["experts"], r["min_rows"], r["max_rows"], r.get("skew", "?"))
print(f"{'routes':>8s} {'skew':9s} {'uniq':>4s} {'minR':>5s} {'maxR':>5s} "
      f"{'default':>9s} {'armed':>9s} {'delta%':>7s} {'spread':>7s} {'ctrl%':>6s}  verdict")
rows = []
for key in sorted(data):
    routes, skew = key
    d = data[key]
    if "default" not in d or "armed" not in d:
        continue
    pd_, pa_ = st.median(d["default"]["paired"]), st.median(d["armed"]["paired"])
    if pd_ <= 0:
        continue
    n_ok = len(d["default"]["paired"]) >= 2 and len(d["armed"]["paired"]) >= 2
    spread = max(max(d["default"]["paired"]) - min(d["default"]["paired"]),
                 max(d["armed"]["paired"]) - min(d["armed"]["paired"]))
    delta = pa_ - pd_
    # Null control: the apart arm never sees the switch, so its gap between processes is pure drift.
    ad, aa = st.median(d["default"]["apart"]), st.median(d["armed"]["apart"])
    ctrl = (aa - ad) / ad * 100.0 if ad else 0.0
    if plan_of[(key, "default")] == plan_of[(key, "armed")]:
        verdict = "plans identical: comparison vacuous"
    elif not n_ok:
        verdict = "n below 2 per arm: no noise floor"
    elif abs(delta) < spread:
        verdict = "inside spread"
    else:
        verdict = "ARMED faster" if delta < 0 else "DEFAULT faster"
    u, mn, mx, _ = stats_of[key]
    print(f"{routes:8d} {skew:9s} {u:4d} {mn:5d} {mx:5d} {pd_:9.4f} {pa_:9.4f} "
          f"{delta / pd_ * 100.0:+6.1f}% {spread:7.3f} {ctrl:+5.1f}%  {verdict}")
    rows.append({"routes": routes, "skew": skew, "experts": u, "min_rows": mn, "max_rows": mx,
                 "default_ms": round(pd_, 4), "armed_ms": round(pa_, 4),
                 "delta_pct": round(delta / pd_ * 100.0, 2), "spread_ms": round(spread, 4),
                 "control_pct": round(ctrl, 2), "default_plan": plan_of[(key, "default")],
                 "armed_plan": plan_of[(key, "armed")], "verdict": verdict})
(out / "summary.json").write_text(json.dumps({"rows": rows}, indent=1) + "\n")
# The claim this window was built to test, stated as a number: how many profiles flipped the sign?
decisive = [r for r in rows if r["verdict"].endswith("faster")]
by_routes = {}
for r in decisive:
    by_routes.setdefault(r["routes"], []).append(r["verdict"])
print("\nsign of the comparison, resolved rows only:")
for routes in sorted(by_routes):
    calls = by_routes[routes]
    print(f"  {routes:7d} routes: {calls.count('ARMED faster')} armed / {calls.count('DEFAULT faster')} default "
          f"-> {'SKEW INDEPENDENT' if len(set(calls)) == 1 else 'skew moves the sign'}")
print("\nthe hypothesis was that routing skew explains the served-vs-kernel disagreement. It is only supported "
      "if some profile flips the sign at the served width.")
# An empty table is a failure, not a null result: a window that prints "done" over zero rows is the bug this
# session has now been bitten by four times, including in this file's first draft.
sys.exit(0 if rows else 1)
EOF
agg_rc=$?
[[ "$agg_rc" -eq 0 ]] || say "aggregator rc=$agg_rc: no comparable rows were produced"

say "=== done, $OUT_DIR (aggregator rc=$agg_rc) ==="
exit "$agg_rc"
