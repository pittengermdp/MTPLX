#!/bin/bash
# The two measurements this session could not finish on a busy machine, sequenced for a quiet slot.

# Why a chain rather than two launchd jobs. They want the same thing -- an idle GPU and an idle CPU -- and two
# jobs that both evict production would fight over the model-load lock and each spend its retry budget waiting
# on the other. One job, in dependency order, is simpler and honest about the ordering: the kernel A/B decides
# whether #45's tiling should stay, and the sweep then measures the port at the widths that decision leaves open.
#
# What the kernel A/B is for. #45 made a paired gate+up launch ask for Python's paired plan, and the served TTFT
# window came back +4.8% *slower* at 2,422 prompt tokens (spread 0.0091 s, so resolved). The reason is that the
# engine merges the prefill tail into the last chunk (`PrefillWidth::from_vars`, so a 2,422-token prompt is one
# forward of 2,422 rows = 19,376 routed rows, and the earlier kernel table measured 16,384 (paired better by
# 12.9%) and 32,768 (paired worse by 9.7%) -- never 19,376. This run measures the widths the engine actually
# generates, which is the missing point, and it is a few minutes with no server involved.
#
#   bash rust/tools/parity/plan_gate_nightly.sh
#
# Arms nothing by itself; `com.pittengermdp.mtplx-plan-gate` starts it overnight. Each child takes the
# model-load lock atomically, and the sweep restores production in its own trap.

set -uo pipefail

REPO="${REPO:-$HOME/development/MTPLX}"
WORKTREE="${WORKTREE:-$REPO/.qwen/worktrees/trunk}"
RS="${RS:-$HOME/.cargo-target/release/mtplx-rs}"
CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/plan-gate-$STAMP}"
LOG="$OUT_DIR/chain.log"
# The widths the engine actually prefills: prompt tokens, and prompt tokens x top-k as routed rows.
WIDTHS="${WIDTHS:-2422,8022,12000}"

mkdir -p "$OUT_DIR"
exec >>"$LOG" 2>&1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
say "=== plan gate chain $STAMP ==="
say "worktree $WORKTREE ($(git -C "$WORKTREE" rev-parse --short HEAD 2>/dev/null))"
say "binary $RS sha256 $(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)"
cd "$WORKTREE/rust" || { say "abort: no rust dir"; exit 1; }

# The build must happen before anything execs the binary, and nothing may rebuild while the sweep runs: a cell
# whose binary changed underneath it silently mixes two builds into one table.
say "--- building ---"
"$CARGO" build --release -p mtplx-cli || say "build failed (continuing with the existing binary)"
say "post-build sha $(shasum -a 256 "$RS" 2>/dev/null | cut -c1-16)"
cp "$RS" "$OUT_DIR/mtplx-rs" 2>/dev/null && say "binary copied into the run dir so the table names its own build"

# ---------------------------------------------------------------- step 1: the missing widths
# Paired against apart at each width, twice, alternating, so a drift across the run cannot be read as a win for
# either side. The test prints one JSON row per width; `paired_plan` in the row is what makes it verifiable that
# the paired arm really took the paired tiling rather than the down one.
say "--- step 1: kernel A/B at the served widths ($WIDTHS) ---"
for pass in 1 2; do
    MTPLX_LUT4_TOKENS="$WIDTHS" MTPLX_LUT4_ROUNDS=25 \
        "$CARGO" test --release -p mtplx-mlx --test lut4_pairing -- \
        --ignored --exact pairing_prices_the_fused_launch --nocapture \
        >"$OUT_DIR/kernels-pass$pass.out" 2>&1
    say "pass $pass rc=$? rows=$(grep -c '"tokens"' "$OUT_DIR/kernels-pass$pass.out")"
done

"$PY" - "$OUT_DIR" <<'EOF'
import json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path
out = Path(sys.argv[1])
seen = defaultdict(lambda: defaultdict(list))
for f in sorted(out.glob("kernels-pass*.out")):
    for line in f.read_text().splitlines():
        if not line.startswith('{"tokens"'):
            continue
        r = json.loads(line)
        seen[r["routes"]]["apart"].append(r["apart_ms"])
        seen[r["routes"]]["paired"].append(r["paired_ms"])
        seen[r["routes"]]["plan"] = r["paired_plan"]
print(f"{'routes':>8s} {'apart ms':>10s} {'paired ms':>10s} {'delta':>9s} {'spread':>8s}  paired plan")
rows = []
for routes in sorted(seen):
    d = seen[routes]
    a, p = st.median(d["apart"]), st.median(d["paired"])
    spread = max(max(d["apart"]) - min(d["apart"]), max(d["paired"]) - min(d["paired"]))
    delta = p - a
    call = "paired wins" if (a - p) > spread else ("paired loses" if (p - a) > spread else "inside noise")
    print(f"{routes:8d} {a:10.3f} {p:10.3f} {delta:+9.3f} {spread:8.3f}  {d['plan']}  -> {call}")
    rows.append({"routes": routes, "apart_ms": round(a, 3), "paired_ms": round(p, 3),
                 "delta_ms": round(delta, 3), "spread_ms": round(spread, 3),
                 "paired_plan": d["plan"], "call": call})
(out / "kernels.json").write_text(json.dumps({"rows": rows}, indent=1) + "\n")
EOF
say "step 1 done"

# ---------------------------------------------------------------- step 2: the sweep
# A longer quiet deadline than the daytime default: the point of running overnight is to wait for real quiet
# rather than error out at fifteen minutes.
say "--- step 2: port flag sweep ---"
SWEEP_DIR="$WORKTREE/rust/tools/parity/results/port-flags-$STAMP"
QUIET_DEADLINE="${QUIET_DEADLINE:-3600}" ROUNDS="${ROUNDS:-3}" EVICT=1 OUT_DIR="$SWEEP_DIR" \
    bash "$WORKTREE/rust/tools/parity/port_flag_window.sh"
say "step 2 rc=$? dir=$SWEEP_DIR"

# ---------------------------------------------------------------- combined report
say "--- combined report ---"
"$PY" - "$OUT_DIR" "$SWEEP_DIR" <<'EOF'
import json, sys
from pathlib import Path
gate, sweep = Path(sys.argv[1]), Path(sys.argv[2])
report = {"plan_gate": gate.name, "sweep_dir": sweep.name}
if (gate / "kernels.json").exists():
    report["kernels"] = json.loads((gate / "kernels.json").read_text())["rows"]
for name in ("validity.json", "port-flags.json"):
    if not (sweep / name).exists():
        continue
    data = json.loads((sweep / name).read_text())
    if name == "validity.json":
        report["sweep_validity"] = data
    else:
        report["sweep_runs"] = len(data.get("runs", []))
        report["sweep_cells_merged"] = len(data.get("merged_from", []))
if not (sweep / "port-flags.json").exists():
    # Naming an empty sweep is the point: taking the newest results directory instead would quietly
    # describe an earlier run, which is how a header can end up citing a build its rows came from.
    report["sweep_missing"] = f"{sweep.name} has no merged results"
(gate / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1)[:2000])
EOF

say "=== done, $OUT_DIR ==="
