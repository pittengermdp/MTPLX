#!/bin/bash
# Does any legal tile plan move bytes better at decode row counts than the one the port always picks?
#
# Why this is the next measurement. `kernels::plan` branches on `per_expert = rows / experts`, and at decode
# that is `8 / 256 = 0`, which is `< 48`, so **every** decode launch of every layer takes the same plan:
# tm=2, tn=2, rg=2, tx=32. That plan's threadgroup tile holds `16 * tm * rg` = 64 rows to carry 8 routed
# pairs, with `32 * rg * (4 / tn)` = 128 threads. A tile 8x larger than its work and a threadgroup of 128
# threads is a shape chosen for prefill widths, and the class harness says it yields ~74 GB/s against the
# 478 GB/s this machine measures -- which is the whole 4 ms gap to production, not the 427 dispatches the
# schedule lane just removed for no measurable gain.
#
# So: force each legal plan and price the same launch. `Plan::valid` allows tm in {2,4}, tn in {2,4},
# rg in 1..16, threads in 32..1024. The bench prints the plan it used, so a forced plan that was silently
# ignored shows up as a row whose `apart_plan` is not the one asked for -- that is the failure this script
# checks for rather than assuming.
#
# Nothing here is a speed claim about the server. It is a kernel-shape screen: if a plan moves materially
# more bytes per second at rows 1..8, the next step is forcing it in the engine and running the ten-case
# token gate, because a tiling change may reorder a dot product and token identity is the bar.
set -uo pipefail
# Run record, not a shipped window: it lives under results/, so guard_audit's G19 does not scan it.
# Still resolves its own tree rather than naming a checkout, because a saved script that points at one
# path silently measures whatever is standing there. Five levels up from results/<run>/ is the tree.
WT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../../../.." && pwd)"
O="${OUT_DIR:-$(dirname "${BASH_SOURCE[0]:-$0}")/plans}"
mkdir -p "$O"; exec >>"$O/run.log" 2>&1
cd "$WT/rust" || exit 1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }

# tm,tn,rg,tx -- tx kept at 32 except in the two explicit alternatives.
PLANS=(
    "2,2,2,32"  # what every decode launch uses today (baseline)
    "2,2,1,32"  # tile of 32 rows instead of 64
    "2,4,1,32"  # tile of 16 rows, 32 threads
    "2,4,2,32"  # tile of 32 rows, 64 threads
    "2,4,4,32"  # tile of 64 rows, 128 threads: the prefill-wide shape
    "4,2,1,32"  # tile of 64 rows, 64 threads
    "2,2,4,32"  # tile of 128 rows, 256 threads
    "2,2,8,32"  # tile of 256 rows, 512 threads
    "2,2,2,0"   # baseline tiling, x-axis tiles off
    "2,2,2,16"  # baseline tiling, half as many x tiles
)
say "=== plan sweep opened ==="
while pgrep -f "guard_audit|lane_speed_window|block_census_window|chain[0-9]" >/dev/null 2>&1; do
    say "waiting: guard_audit or a window is up"
    sleep 120
done
say "queue clear; building the bench once"
CARGO_TARGET_DIR=$PWD/target timeout 580 cargo test --release -p mtplx-mlx --test lut4_pairing --no-run 2>&1 | tail -2

for plan in "${PLANS[@]}"; do
    IFS=, read -r tm tn rg tx <<<"$plan"
    threads=$((32 * rg * (4 / tn)))
    tile=$((16 * tm * rg))
    if [ "$threads" -lt 32 ] || [ "$threads" -gt 1024 ]; then
        say "skip $plan: threads $threads outside 32..1024"
        continue
    fi
    out="$O/plan-$tm-$tn-$rg-$tx.jsonl"
    say "--- plan tm=$tm tn=$tn rg=$rg tx=$tx (tile_rows=$tile threads=$threads)"
    MTPLX_LUT4_TOKENS=1,2,4,8 MTPLX_LUT4_SKEW=uniform,zipf1.0 \
    MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN="tm=$tm,tn=$tn,rg=$rg,db=1,tx=$tx" \
    CARGO_TARGET_DIR=$PWD/target timeout 900 cargo test --release -p mtplx-mlx \
        --test lut4_pairing -- --ignored --exact pairing_prices_the_fused_launch --nocapture \
        2>"$O/plan-$tm-$tn-$rg-$tx.err" | grep '"tokens"' >"$out"
    say "rc=$? rows $(wc -l <"$out")"
    # A forced plan the kernel ignored would print the plan it actually used; that is a null result, not a
    # measurement, so name it here instead of letting the table below read as a sweep.
    got=$(head -1 "$out" | sed -E 's/.*"apart_plan":"([^"]*)".*/\1/')
    want="tm=$tm tn=$tn rg=$rg tx=$tx"
    [ "$got" != "$want" ] && say "WARNING forced plan not applied: asked [$want] got [$got]"
done
say "=== closed ==="
