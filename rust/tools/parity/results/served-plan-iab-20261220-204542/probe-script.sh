#!/bin/bash
# Interleave the paired-plan switch across server restarts, because a same-arm control says the served
# prefill is noisier than the effect attributed to it.
#
# Measured 2026-12-20 20:43, one binary (sha 33b8073dfa42fb1a), three server processes in O-A-O order, six
# non-stream requests each, `timings.prompt_ms`:
#
#   off1  579.6 609.4 628.1 603.9 612.6 630.6   median 611.0  spread 51.0
#   armed 628.3 635.9 633.7 624.1 629.8 632.3   median 631.0  spread 11.8
#   off2  555.9 555.1 562.2 570.4 561.5 557.9   median 559.7  spread 15.4
#
# off1 - off2 is 51 ms, which is larger than off-to-armed in one direction and comparable in the other. So
# the +9.3% served figure #56 rests on has never been separated from process-to-process variation on this
# machine. Alternating restarts is what separates them: if the plan is real, armed beats off in every pair.
# If the arms track the order instead, it does not.
#
# It also records what the machine looked like at each arm, because prefill time on a 96 C hotspot is not a
# constant of the code.
RS="$HOME/.cargo-target/release/mtplx-rs"
PACK="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
PORT=8095
PAIRS="${PAIRS:-4}"
REPS="${REPS:-6}"
OUT="${OUT:-/tmp/served-plan-iab.txt}"
: >"$OUT"
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "$OUT"; }
say "binary sha $(shasum -a 256 "$RS" | cut -c1-16) pairs=$PAIRS reps=$REPS"

arm() { # label env
    local label="$1" extra="$2" pid
    local load gpu freq
    load="$(sysctl -n vm.loadavg | tr -dc '0-9. ' | awk '{print $1}')"
    gpu="$(ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -o '"Device Utilization %"=[0-9]*' | cut -d= -f2 | sort -rn | head -1)"
    env $extra "$RS" serve --pack "$PACK" --port "$PORT" --block-width 0 --no-session-bank \
        >"/tmp/serve-iab.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 60); do
        curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok":true' && break
        kill -0 "$pid" 2>/dev/null || { say "$label: server died at start"; return 1; }
        sleep 2
    done
    /usr/bin/python3 /tmp/probe_ttft.py "$PORT" "$label" "$REPS" "$load" "${gpu:-?}" 2>&1 | tee -a "$OUT"
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    sleep 3
}

for pair in $(seq 1 "$PAIRS"); do
    say "--- pair $pair ---"
    arm "p${pair}off" MTPLX_QWEN4_PREFILL_PAIRED_PLAN=0 || exit 1
    arm "p${pair}armed" MTPLX_QWEN4_PREFILL_PAIRED_PLAN=1 || exit 1
done
say "=== pairs complete ==="
