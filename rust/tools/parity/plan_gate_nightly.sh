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

# ---------------------------------------------------------------- step 1: the two tilings, on one binary
# Three arms, one binary, environment only: the unpaired launch (`apart_ms`, the pre-#44 shape), the paired
# launch taking the down product's tiling (what ships after the follow-up), and the paired launch taking
# Python's paired tiling (what #45 first shipped). Comparing the last two is the question the served TTFT
# window answered at -9.3%; the first is kept because it is what `saved_pct` has always meant.
#
# The earlier version of this step compared apart against paired and called that #45. It was not: with the
# gate off, both arms run the down-style plan, so that column measures pairing (#44), not the tiling (#45).
#
# Each configuration runs twice in alternating order, so a drift across the window cannot be read as an arm.
say "--- step 1: kernel A/B across the three launch shapes at served widths ($WIDTHS) ---"
for pass in 1 2; do
    for gate in off armed; do
        if [ "$gate" = "armed" ]; then
            MTPLX_QWEN4_PREFILL_PAIRED_PLAN=1 MTPLX_LUT4_TOKENS="$WIDTHS" MTPLX_LUT4_ROUNDS=25 \
                "$CARGO" test --release -p mtplx-mlx --test lut4_pairing -- \
                --ignored --exact pairing_prices_the_fused_launch --nocapture \
                >"$OUT_DIR/kernels-pass$pass-$gate.out" 2>&1
        else
            MTPLX_LUT4_TOKENS="$WIDTHS" MTPLX_LUT4_ROUNDS=25 \
                "$CARGO" test --release -p mtplx-mlx --test lut4_pairing -- \
                --ignored --exact pairing_prices_the_fused_launch --nocapture \
                >"$OUT_DIR/kernels-pass$pass-$gate.out" 2>&1
        fi
        say "pass $pass gate=$gate rc=$? rows=$(grep -c '"tokens"' "$OUT_DIR/kernels-pass$pass-$gate.out")"
    done
done

"$PY" - "$OUT_DIR" <<'EOF'
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path
out = Path(sys.argv[1])
# Each column from exactly one set of files. Taking `paired` from every pass would mix the
# armed runs into the shipped median -- which is what the first version of this did, and it
# showed up as a "spread" of 0.21 ms over a fixture with 0.01 ms of jitter: a classifier that
# reads its own contamination as noise will always answer "inside noise".
rows = defaultdict(lambda: defaultdict(list))
plan_of = {}
for f in sorted(out.glob("kernels-pass*.out")):
    armed = f.stem.endswith("armed")
    for line in f.read_text().splitlines():
        if not line.startswith('{"tokens"'):
            continue
        r = json.loads(line)
        key = r["routes"]
        if armed:
            rows[key]["armed"].append(r["paired_ms"])
            plan_of.setdefault((key, "armed"), r["paired_plan"])
        else:
            rows[key]["apart"].append(r["apart_ms"])
            rows[key]["paired"].append(r["paired_ms"])
            plan_of.setdefault((key, "shipped"), r["paired_plan"])
print(f"{'routes':>8s} {'apart':>8s} {'paired':>8s} {'armed':>8s} "
      f"{'vs paired':>10s} {'spread':>8s}  shipped plan / armed plan  verdict")
table = []
for routes in sorted(rows):
    d = rows[routes]
    if not d["apart"] or not d["paired"]:
        print(f"{routes:8d}  un-armed passes produced no rows (apart n={len(d['apart'])}, paired n={len(d['paired'])})")
        continue
    ap, pr = st.median(d["apart"]), st.median(d["paired"])
    if not d.get("armed"):
        # Naming it beats skipping it: a width that only ran un-armed passes otherwise vanishes from
        # the table, and an empty table with no explanation is what made the first version of this step
        # unreadable when a pass died.
        print(f"{routes:8d}  no armed rows: the armed pass produced nothing at this width")
        continue
    ar = st.median(d["armed"])
    delta = ar - pr
    spread = max(max(d["armed"]) - min(d["armed"]), max(d["paired"]) - min(d["paired"]))
    if len(d["armed"]) < 2 or len(d["paired"]) < 2:
        # With one cell in a column the spread is zero by construction, so any delta beats it. The
        # verdict would be a threshold nobody measured, which is the error this whole step exists to avoid.
        verdict = f"n below 2 per column (armed={len(d['armed'])}, shipped={len(d['paired'])}), no noise floor"
    elif abs(delta) < spread:
        verdict = "inside noise: keep the shipped default"
    elif delta < 0:
        verdict = "Python's plan wins: arm it by default"
    else:
        verdict = "down-style plan wins: keep it declined"
    # Bound names instead of nested subscripts inside the f-string: this heredoc is
    # also parsed by the system python3 (3.9), where PEP 701 does not exist, and
    # `{plan_of[(routes, 'armed')]}` there is a SyntaxError rather than a feature.
    shipped = plan_of[(routes, "shipped")]
    armed = plan_of[(routes, "armed")]
    print(f"{routes:8d} {ap:8.3f} {pr:8.3f} {ar:8.3f} {delta:+10.3f} {spread:8.3f}  "
          f"{shipped} / {armed}  {verdict}")
    table.append({"routes": routes, "apart_ms": round(ap, 3), "paired_shipped_ms": round(pr, 3),
                  "paired_armed_ms": round(ar, 3), "delta_ms": round(delta, 3),
                  "spread_ms": round(spread, 3), "shipped_plan": shipped,
                  "armed_plan": armed, "verdict": verdict})
report = {"rows": table, "rows_written": len(table),
          "pass_files": sorted(f.name for f in out.glob("kernels-pass*.out"))}
if not table:
    # An empty table has to be distinguishable from a run that decided "no change": the chain used to
    # print "step 1 done" over zero rows, which reads as a result.
    report["step1_missing"] = ("no comparable rows: the kernel passes produced nothing parseable, so "
                               "step 1 decided nothing about the tile plan")
    print("STEP 1: nothing decided -- no comparable rows")
else:
    print(f"STEP 1: {len(table)} width(s) compared")
(out / "kernels.json").write_text(json.dumps(report, indent=1) + "\n")
sys.exit(0 if table else 1)
EOF
say "step 1 aggregator rc=$?"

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
    kernels = json.loads((gate / "kernels.json").read_text())
    report["kernels"] = kernels["rows"]
    report["kernels_rows"] = len(kernels["rows"])
    if "step1_missing" in kernels:
        report["step1_missing"] = kernels["step1_missing"]
else:
    # The summary must say so rather than omitting the key, which is how a missing step reads as a step
    # that found nothing interesting.
    report["step1_missing"] = f"{gate.name} has no kernels.json: step 1 did not reach its aggregator"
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
