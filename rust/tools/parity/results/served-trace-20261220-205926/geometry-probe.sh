#!/bin/bash
# One served prefill, traced, with module geometry so a line identifies which projection it is.
RS="$HOME/.cargo-target/release/mtplx-rs"
PACK="$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
PORT=8095
LOG=/tmp/trace-geom.log
MTPLX_QWEN4_PREFILL_PAIRED_PLAN=0 MTPLX_QWEN4_TILE_PLAN_TRACE=1 \
    "$RS" serve --pack "$PACK" --port "$PORT" --block-width 0 --no-session-bank >"$LOG" 2>&1 &
pid=$!
for _ in $(seq 1 90); do
    curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok":true' && break
    sleep 2
done
before="$(grep -c '^lut4 tile:' "$LOG")"
/usr/bin/python3 - "$PORT" <<'PY'
import json, time, urllib.request
port = __import__("sys").argv[1]
filler = "the quick brown fox jumps over a lazy dog while farmers count grain "
model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5))["model"]
body = {"model": model, "messages": [{"role": "user", "content": " ".join((filler*300).split()[:2400])}],
        "max_tokens": 1, "temperature": 0.0}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
d = json.loads(urllib.request.urlopen(req, timeout=300).read())
print(f"prompt_ms={d['timings']['prompt_ms']} prompt_tokens={d['usage']['prompt_tokens']} wall_ms={1000*(time.perf_counter()-t0):.0f}")
PY
sleep 2
after="$(grep -c '^lut4 tile:' "$LOG")"
echo "tile lines: before=$before after=$after during-request=$((after - before))"
kill "$pid" 2>/dev/null; sleep 2; kill -9 "$pid" 2>/dev/null
echo "=== lines from the request only ==="
tail -n $((after - before)) "$LOG" | grep '^lut4 tile:' | sed 's/took_paired_plan=[a-z]* //;s/ plan=/ plan=/' | sort | uniq -c | sort -rn
