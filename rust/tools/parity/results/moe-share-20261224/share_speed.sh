#!/bin/bash
# Paired in-process speed A/B of the schedule-sharing lane: same binary, arms interleaved, twice each.
#
# `compare` prints the candidate's own wall tok/s per case, which is a Rust-side measurement of the engine
# under test -- unlike the census phase table, this one includes prefill and short prompts, which is where a
# per-token node reduction would have to show up if it shows up anywhere. The reference side of the table is
# read from a stored Python trace and is NOT re-measured, so only candidate numbers are comparable here.
#
# Order is on,off,off,on: an earlier pair on this machine put the two arms 0.77 ms apart from each other in
# the same configuration, so a single pair cannot separate the lane from the load floor. Production stays up
# throughout; nothing here takes the model-load lock, so this measures the engine, not the server.
set -uo pipefail
WT=/Users/pittengermdp/development/MTPLX/.qwen/worktrees/trunk
P="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
O=/tmp/mtplx-night/share
REF=/tmp/mtplx-night/triangle10/py-stock-10.json
exec >>"$O/speed.log" 2>&1
cd "$WT" || exit 1
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*"; }
BIN="$O/mtplx-rs"
cp rust/target/release/mtplx-rs "$BIN"
say "=== lane speed A/B opened, frozen $(shasum -a 256 "$BIN" | cut -c1-16) ==="
for round in 1 2; do
    for arm in on off off on; do
        extra=""
        [ "$arm" = "off" ] && extra="MTPLX_LUT4_SCHEDULE_SHARE=0"
        say "--- round $round arm $arm"
        env $extra timeout 500 "$BIN" parity --pack "$P" --reference "$REF" \
            --out "$O/sp-${round}-${arm}.json" --max-tokens 128 >/dev/null 2>&1
        say "parity $arm rc=$?"
        timeout 200 "$BIN" compare --reference "$REF" --candidate "$O/sp-${round}-${arm}.json" \
            >"$O/sp-${round}-${arm}.cmp" 2>&1
        say "compare $arm rc=$?"
        sleep 15
    done
done
say "=== closed ==="
