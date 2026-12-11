#!/bin/sh
# Run every Qwen4 port micro-benchmark on this Mac, writing results/<host>-*.json.
#   PY=/path/to/python (default: the MTPLX runtime venv)
#   MTPLX_SRC=/path/to/MTPLX checkout (for the mtplx.kernels comparison lanes)
#   BENCH_QUIET_THRESHOLD / BENCH_QUIET_MAX_WAIT_S: wait for a quiet GPU per round
#   DTYPES="bfloat16 float16"
set -u
cd "$(dirname "$0")"
PY=${PY:-"$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"}
export PYTHONPATH="$PWD${MTPLX_SRC:+:$MTPLX_SRC}"
H=$(hostname -s)
DTYPES=${DTYPES:-bfloat16}
mkdir -p results
run() { echo "== $*"; "$PY" "$@" || echo "FAILED: $*"; }
run bench_bandwidth.py --iters 10 --out "results/$H-bandwidth.json"
for dt in $DTYPES; do
  run bench_decode_step.py --dtype "$dt" --rows 1,3,8 --iters 12 --context 1024 --out "results/$H-decode-step-$dt-ctx1024.json"
  run bench_qmm_shapes.py --dtype "$dt" --iters 8 --out "results/$H-qmm-shapes-$dt.json"
  run bench_gdn.py --dtype "$dt" --iters 8 --out "results/$H-gdn-$dt.json"
  run bench_moe.py --dtype "$dt" --iters 8 --out "results/$H-moe-$dt.json"
  run bench_attn_kv.py --dtype "$dt" --iters 8 --out "results/$H-attn-kv-$dt.json"
  run bench_prefill.py --dtype "$dt" --iters 4 --out "results/$H-prefill-$dt-off0.json"
  run bench_hc.py --dtype "$dt" --iters 10 --out "results/$H-hc-$dt.json"
done
run bench_decode_step.py --rows 1,3 --iters 10 --context 8192 --out "results/$H-decode-step-bfloat16-ctx8192.json"
run bench_ple_io.py --tokens 400 --out "results/$H-ple-io.json"
