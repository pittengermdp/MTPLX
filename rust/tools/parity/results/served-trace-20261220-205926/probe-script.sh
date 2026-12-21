#!/bin/bash
# One served prefill with the tile trace armed, so the engine says what it asked the kernel for.
RS="$HOME/.cargo-target/release/mtplx-rs"
PACK="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
PORT=8095
OUT=/tmp/tile-trace-served.txt
: >"$OUT"
say() { printf '%s %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "$OUT"; }
say "binary sha $(shasum -a 256 "$RS" | cut -c1-16)"

for plan in off armed; do
    if [ "$plan" = armed ]; then export MTPLX_QWEN4_PREFILL_PAIRED_PLAN=1
    else unset MTPLX_QWEN4_PREFILL_PAIRED_PLAN; fi
    MTPLX_QWEN4_TILE_PLAN_TRACE=1 "$RS" serve --pack "$PACK" --port "$PORT" --block-width 0 \
        --no-session-bank >"/tmp/trace-$plan.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 60); do
        curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok":true' && break
        sleep 2
    done
    /usr/bin/python3 - "$PORT" "$plan" >>"$OUT" 2>&1 <<'PY'
import json, sys, time, urllib.request
port, label = sys.argv[1], sys.argv[2]
filler = "the quick brown fox jumps over a lazy dog while farmers count grain "
model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5))["model"]
body = {"model": model, "messages": [{"role": "user", "content": " ".join((filler*300).split()[:2400])}],
        "max_tokens": 1, "temperature": 0.0}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
d = json.loads(urllib.request.urlopen(req, timeout=300).read())
print(f"{label}: prompt_ms={d['timings']['prompt_ms']} prompt_tokens={d['usage']['prompt_tokens']} wall_ms={1000*(time.perf_counter()-t0):.1f}")
PY
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    sleep 3
    say "--- $plan tile launches (rows x count), from the engine's own stderr ---"
    grep "^lut4 tile:" "/tmp/trace-$plan.log" | sed 's/ took_paired_plan=[a-z]*//' | sort | uniq -c | sort -rn | head -12 | tee -a "$OUT"
    say "$plan total tile launches: $(grep -c '^lut4 tile:' "/tmp/trace-$plan.log")  (warm-up request included if any)"
    say "$plan distinct row counts: $(grep -o 'rows=[0-9]*' "/tmp/trace-$plan.log" | sort -u | tr '\n' ' ')"
done
say "=== done ==="
