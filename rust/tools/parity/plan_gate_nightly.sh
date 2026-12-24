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
# forward of 2,421 rows = 19,368 routed rows -- traced on the engine in #58, not derived from prompt_tokens --
# and the earlier kernel table measured 16,384 (paired better by 12.9%) and 32,768 (paired worse by 9.7%), never
# 19,368. This run measures the widths the engine actually generates, and it is a few minutes with no server.
#
# Why the served shape is now mandatory here. #60 found the bench and the engine were timing *different
# specializations of one kernel*: `tile_template_args` binds `flag("MAPPED", row_map.is_some())`; the default
# bench call passes a row map (`MAPPED=true`) while the engine gathers sorted rows and passes none
# (`MAPPED=false`). At the same 19,368 rows the mapped pair said the armed plan was 9.5% FASTER and the unmapped
# pair said 66.8% SLOWER, and only the second one, times 40 layers, reproduced the served penalty. So every row
# this step produced before that was measuring a launch the engine does not make -- which is exactly why it could
# disagree with the server across ten routing profiles and two allocation regimes without either side being
# wrong. Without `MTPLX_LUT4_SERVED_SHAPE=1` this step does not answer the question it is chained for, so it is
# set unconditionally below rather than inherited from the caller's environment.
#
#   bash rust/tools/parity/plan_gate_nightly.sh
#
# Arms nothing by itself; `com.pittengermdp.mtplx-plan-gate` starts it overnight. Each child takes the
# model-load lock atomically, and the sweep restores production in its own trap.

set -uo pipefail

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
CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"
PY="${PY:-$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$WORKTREE/rust/tools/parity/results/plan-gate-$STAMP}"
LOG="$OUT_DIR/chain.log"
# The widths the engine actually prefills, as **token rows**: the bench multiplies by top-k=8 to get routed rows.
#
# 2421, not 2422. #58 traced the served 2,422-token prompt to 2,421 routed tokens = 19,368 rows, and the factor
# change matters for a row-group plan: 19,368 = 2^3*3^2*269 against 19,376 = 2^4*7*173. The earlier rows all
# quoted the derived 19,376 because #53/#56 read `prompt_tokens` instead of asking the engine. 8021 and 12000 are
# neighbours of the other two served widths, not traced ones: only the short cell has a confirmed engine trace,
# so the aggregator prints each row's own route count and a reader can tell which is which.
WIDTHS="${WIDTHS:-2421,8021,12000}"
# The routing-concentration axis. #58 found the plan ladder does not flip across ten profiles, so one would settle
# it, but three costs little and stops the table resting on a single distribution after a day spent on
# distribution arguments.
SKEWS="${SKEWS:-even,uniform,zipf1.0}"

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
#
# `WIDTHS` are prompt tokens; the bench multiplies by top-k=8. The engine routes one fewer token than the prompt
# length (#58: 2,421 routed, not 2,422), so the default list steps down by one to land on the widths the served
# prefill actually reaches.
#
# `SKEWS` prices the routing-concentration axis too. #58 found the plan ladder did not flip across ten profiles,
# so one profile would be enough to decide, but three costs little and keeps the table from resting on a single
# distribution after a whole day was spent on distribution arguments.
say "--- step 1: kernel A/B across the three launch shapes at served widths ($WIDTHS, served call shape) ---"
for pass in 1 2; do
    for gate in off armed; do
        if [ "$gate" = "armed" ]; then
            env MTPLX_QWEN4_PREFILL_PAIRED_PLAN=1 MTPLX_LUT4_SERVED_SHAPE=1 \
                MTPLX_LUT4_TOKENS="$WIDTHS" MTPLX_LUT4_ROUNDS=25 MTPLX_LUT4_SKEW="$SKEWS" \
                "$CARGO" test --release -p mtplx-mlx --test lut4_pairing -- \
                --ignored --exact pairing_prices_the_fused_launch --nocapture \
                >"$OUT_DIR/kernels-pass$pass-$gate.out" 2>&1
        else
            env MTPLX_LUT4_SERVED_SHAPE=1 \
                MTPLX_LUT4_TOKENS="$WIDTHS" MTPLX_LUT4_ROUNDS=25 MTPLX_LUT4_SKEW="$SKEWS" \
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
#
# Two things this version has to survive that the old one could not.
#
# 1. The wrong specialization. `tile_template_args` binds MAPPED from whether the call passes a row map, and
#    #60 measured the *same* plan pair at the *same* 19,368 rows coming out -9.5% mapped and +66.8% unmapped.
#    A row taken through the mapped call is not a noisy sample of the served answer, it is an answer to a
#    different question, so it is counted and refused rather than averaged in. If the bench ever loses
#    `MTPLX_LUT4_SERVED_SHAPE`, this step used to keep producing a confident table.
# 2. Several routing profiles. With SKEWS=even,uniform,zipf1.0 the old key (routes alone) pooled three
#    distributions into one median and one "spread" that was actually the between-profile difference.
rows = defaultdict(lambda: defaultdict(list))
plan_of = {}
refused = 0
seen = 0
for f in sorted(out.glob("kernels-pass*.out")):
    armed = f.stem.endswith("armed")
    for line in f.read_text().splitlines():
        if not line.startswith('{"tokens"'):
            continue
        r = json.loads(line)
        seen += 1
        if r.get("mapped") is not False:
            refused += 1
            continue
        key = (r["routes"], r.get("skew", "?"))
        if armed:
            rows[key]["armed"].append(r["paired_ms"])
            plan_of.setdefault((key, "armed"), r["paired_plan"])
        else:
            rows[key]["apart"].append(r["apart_ms"])
            rows[key]["paired"].append(r["paired_ms"])
            plan_of.setdefault((key, "shipped"), r["paired_plan"])
if seen and refused:
    print(f"REFUSED {refused}/{seen} rows: they report a mapped launch, not the served one "
          f"(MTPLX_LUT4_SERVED_SHAPE did not reach the bench)")
print(f"{'routes':>8s} {'skew':>10s} {'apart':>8s} {'paired':>8s} {'armed':>8s} "
      f"{'vs paired':>10s} {'spread':>8s}  shipped plan / armed plan  verdict")
table = []
for key in sorted(rows):
    routes, skew = key
    d = rows[key]
    if not d["apart"] or not d["paired"]:
        print(f"{routes:8d} {skew:>10s}  un-armed passes produced no rows (apart n={len(d['apart'])}, paired n={len(d['paired'])})")
        continue
    ap, pr = st.median(d["apart"]), st.median(d["paired"])
    if not d.get("armed"):
        # Naming it beats skipping it: a width that only ran un-armed passes otherwise vanishes from
        # the table, and an empty table with no explanation is what made the first version of this step
        # unreadable when a pass died.
        print(f"{routes:8d} {skew:>10s}  no armed rows: the armed pass produced nothing at this width")
        continue
    ar = st.median(d["armed"])
    delta = ar - pr
    spread = max(max(d["armed"]) - min(d["armed"]), max(d["paired"]) - min(d["paired"]))
    shipped = plan_of[(key, "shipped")]
    armed = plan_of[(key, "armed")]
    if shipped == armed:
        # Nothing to decide. The bench sweeps the decode-to-draft widths by default, and below ~1,024 routes the
        # shipped and armed tilings are literally the same plan (#60), so most rows in the table compare an arm
        # against itself. Labelling those "inside noise" or -- worse, as the first version did -- "Python's plan
        # wins: arm it by default" invents a recommendation out of arm-to-arm jitter. The 19,368-row cells are
        # the ones where the choice exists.
        verdict = "plans identical at this width: nothing to decide"
    elif len(d["armed"]) < 2 or len(d["paired"]) < 2:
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
    # `{plan_of[(key, 'armed')]}` there is a SyntaxError rather than a feature.
    print(f"{routes:8d} {skew:>10s} {ap:8.3f} {pr:8.3f} {ar:8.3f} {delta:+10.3f} {spread:8.3f}  "
          f"{shipped} / {armed}  {verdict}")
    table.append({"routes": routes, "skew": skew, "apart_ms": round(ap, 3),
                  "paired_shipped_ms": round(pr, 3),
                  "paired_armed_ms": round(ar, 3), "delta_ms": round(delta, 3),
                  "spread_ms": round(spread, 3), "shipped_plan": shipped,
                  "armed_plan": armed, "plans_differ": shipped != armed,
                  "n_armed": len(d["armed"]), "n_shipped": len(d["paired"]),
                  "mapped": False, "verdict": verdict})
report = {"rows": table, "rows_written": len(table),
          "rows_refused_wrong_call_shape": refused, "rows_seen": seen,
          "decidable_cells": sum(1 for r in table if r["plans_differ"]),
          "pass_files": sorted(f.name for f in out.glob("kernels-pass*.out"))}
if not table:
    # An empty table has to be distinguishable from a run that decided "no change": the chain used to
    # print "step 1 done" over zero rows, which reads as a result.
    reason = ("the kernel passes produced nothing parseable" if not seen else
              f"all {seen} rows reported a mapped launch, so none priced the served call")
    report["step1_missing"] = (f"no comparable rows: {reason}, so step 1 decided nothing about the tile plan")
    print("STEP 1: nothing decided -- no comparable rows")
else:
    decidable = report["decidable_cells"]
    print(f"STEP 1: {len(table)} (width, profile) cells, {decidable} of them comparing two different plans"
          + ("" if decidable else " -- NO cell had a plan choice to make, so the switch is undecided"))
(out / "kernels.json").write_text(json.dumps(report, indent=1) + "\n")
sys.exit(0 if table else 1)
EOF
say "step 1 aggregator rc=$?"

# ---------------------------------------------------------------- step 2: the sweep
# No quiet deadline of its own. This gave the sweep an hour, "to wait for real quiet rather than error out
# at fifteen minutes". The sweep now does that waiting in its queue, before it takes the lock, with
# production up. What the deadline bounds is a cell that finds the machine busy once the lock is held and
# production is down, and an hour of that, a cell, is the night of 2026-12-23. The sweep's own default
# applies; a QUIET_DEADLINE in this script's environment still reaches it.
say "--- step 2: port flag sweep ---"
SWEEP_DIR="$WORKTREE/rust/tools/parity/results/port-flags-$STAMP"
ROUNDS="${ROUNDS:-3}" EVICT=1 OUT_DIR="$SWEEP_DIR" \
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
