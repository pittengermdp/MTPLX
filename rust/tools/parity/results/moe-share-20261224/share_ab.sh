#!/bin/bash
# Wall-time A/B of the schedule-sharing lane on one frozen binary, order repeated.
#
# The lane is an environment switch, so both arms run the same artifact; the earlier failure mode -- a
# rebuild under a live window splitting a table across two engines -- cannot happen here. The order is
# on,off,off,on rather than on,off because the machine's load floor drifts and a single pair cannot tell
# a lane's effect from that drift.
set -uo pipefail
WT=/Users/pittengermdp/development/MTPLX/.qwen/worktrees/trunk
P="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
O=/tmp/mtplx-night/share
mkdir -p "$O"; exec >>"$O/ab.log" 2>&1
cd "$WT" || exit 1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
BIN="$O/mtplx-rs"
cp rust/target/release/mtplx-rs "$BIN"
say "=== schedule-share A/B opened; frozen $BIN sha256 $(shasum -a 256 "$BIN" | cut -c1-16) ==="
BASE="MTPLX_FUSED_GATE_UP=0 MTPLX_QWEN4_MOE_COALESCED=0 MTPLX_PREFILL_MOE_FUSED_OUT_H32=0"
for round in 1 2; do
    for arm in on off off on; do
        extra=""
        [ "$arm" = "off" ] && extra="MTPLX_LUT4_SCHEDULE_SHARE=0"
        say "--- round $round arm $arm (free $(vm_stat | awk '/Pages free|Pages inactive|Pages speculative/ {s+=$3} END {printf "%.1f GiB", s*4096/2^30}'))"
        env $BASE $extra timeout 400 "$BIN" launch-census --pack "$P" --steps 24 \
            --prompt-tokens 2048 --phases --json "$O/r${round}-${arm}.json"
        say "round $round $arm rc=$?"
        sleep 20
    done
done
say "=== closed ==="
