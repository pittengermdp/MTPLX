# Profiling the Rust port

The commands behind section 7 of `docs/plans/2026-12-11-rust-dioxus-port.md`. Run them
from the repository root. A profile of the model is never CPU sampling alone. The forward
pass runs on the GPU, and the first-token gap the port study traced was SSD page-ins of the
n-gram table. So take a CPU sample, a Metal System Trace and the page-in count of the
requests you are looking at.

Shell variables used below:

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
PACK=~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality
BIN=rust/target/release/mtplx-rs
SCRATCH=/tmp/mtplx-profile   # traces and profiles stay out of the repository
mkdir -p "$SCRATCH"
```

Build the release binary with line tables, so samply and Instruments can show source lines.
The release profile already keeps symbols (`strip = "none"`):

```bash
cd rust && CARGO_TARGET_DIR=$PWD/target CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
  cargo build --release -p mtplx-cli && cd ..
```

## Before loading a model on MP-M5

Each command below that starts `serve` or `generate` loads a 49 GB model copy beside
production. On MP-M5:

1. Take the lock: `mkdir -p ~/.mtplx/locks && mkdir ~/.mtplx/locks/m5-model-load`. If the
   second mkdir fails, another session holds it, so wait.
2. Write `~/.mtplx/locks/m5-model-load/owner` with your session name, purpose and start time.
3. Tell the lead session what you are loading.
4. When no copy of yours is loaded, remove the directory and tell the lead you are done.

Never point anything at the production ports (8003 on MP-M5, 8000 on MP-M2). Never load
anything on MP-M2 without the user's yes. The examples use port 8096.

## CPU: samply

Record a server started under samply, send it requests, then stop it with SIGINT, so it
exits cleanly and samply writes the profile:

```bash
samply record --save-only --unstable-presymbolicate -o "$SCRATCH/prof.json.gz" -- \
  "$BIN" serve --pack "$PACK" --port 8096 &
# ... wait for /health to say "ok", send requests (first_touch_probe.py below prints windows) ...
kill -INT "$(lsof -t -iTCP:8096 -sTCP:LISTEN)"
```

Stop the server by the PID that listens on its port, never with `pgrep -f` on its arguments:
samply's own command line holds the server's, and so do `time` and xctrace's, so a pattern
match signals the profiler too, and it dies before writing its report.

Open it with `samply load "$SCRATCH/prof.json.gz"`. To total one request's samples by thread
and frame, give `samply_window.py` the request's wall-clock window in epoch seconds:

```bash
python3 scripts/bench/qwen4_port/samply_window.py "$SCRATCH/prof.json.gz" \
  "$SCRATCH/prof.json.syms.json" <start> <end>
```

## GPU: Metal System Trace

Command buffers, kernel durations and the idle gaps between them:

```bash
xcrun xctrace record --template 'Metal System Trace' --time-limit 90s \
  --output "$SCRATCH/metal.trace" --launch -- "$BIN" serve --pack "$PACK" --port 8096
```

Send requests while it records. Open the trace in Instruments with
`open "$SCRATCH/metal.trace"`, or list its tables with
`xcrun xctrace export --input "$SCRATCH/metal.trace" --toc`. To trace a server that is
already running, use `--attach <pid>` in place of `--launch -- ...`, and stop the recording
with SIGINT to xctrace's own PID, so it saves the trace. The 'System Trace' template shows
virtual-memory faults, and 'File Activity' shows file reads. For per-request numbers, export
the tables `metal-gpu-intervals` (GPU busy), `metal-driver-event-intervals` (its "Wire
Memory" events are the driver wiring the process's memory for the GPU) and
`metal-wired-sysmem-level-interval` with `xcrun xctrace export --input <trace> --xpath
'/trace-toc/run[@number="1"]/data/table[@schema="<schema>"]'`.

## Page faults and peak memory

For a whole process, `/usr/bin/time -l` prints peak RSS (`maximum resident set size`,
`peak memory footprint`) and `page faults` (page-ins from disk) when the process exits:

```bash
/usr/bin/time -l "$BIN" generate --pack "$PACK" --text "Explain a hash map." --max-tokens 64
```

For one request, `first_touch_probe.py` reads `vm_stat` page-ins around each request of a
running server. Note that `vm_stat` is system-wide, so production's traffic counts too. It
sends fresh text A twice, then fresh text B of the same length twice. A cost that follows
the content, such as n-gram rows read from the SSD, shows up again on B's first send. The
arguments are the pack, the port, the server's PID and the prompt length in tokens:

```bash
"$PY" scripts/bench/qwen4_port/first_touch_probe.py "$PACK" 8096 <server pid> 1536
```

It prints one JSON line per request:
- `start` and `end` (epoch seconds, for `samply_window.py`);
- `ttft_s`;
- the deltas of `pageins` (16 KiB pages), server `user_s`/`sys_s`, and `compiler_s` (Metal's
  compiler service).

## End to end against Python: the harness

`scripts/bench/qwen4_port/bench_port_fixes.py` runs the variants one model copy at a time on
port 8095, rotates their order every round, and waits for a quiet machine first. A quiet
machine means:
- no other parity or benchmark process;
- at least 40% of memory free;
- the GPU at most `--quiet-gpu` busy (default 10%), held for `--quiet-hold-s`;
- load at most `--quiet-load`.

Variants are `--bin label=binary[::KEY=VALUE ... serve args]`, the in-process Python arms
`--python label=env_file`, and Python's server `--python-server label=env_file[::args]`.
Use the server arm past 2K tokens:

```bash
"$PY" scripts/bench/qwen4_port/bench_port_fixes.py --pack "$PACK" \
  --bin "head=$BIN" --bin "head_mtp3=$BIN::--mtp-depth 3" --bin "head_block8=$BIN::--block-width 8" \
  --python-server "py_server=/dev/null::--generation-mode ar" \
  --long-prompt-tokens 2048,8192,22528 --warm-repeat --short-tokens 128 --long-tokens 16 \
  --rounds 3 --quiet-load 18 --out "$SCRATCH/bench.json"
```

To run Python's server from an installed package instead of this checkout, set
`BENCH_PYTHON_PATH` to its `PYTHONPATH`, for example a production overlay
(`$HOME/.mtplx/overlay-hol/pkg:$HOME/.mtplx/overlay-hol/ext` on MP-M2). The server arm then
starts Python with `-P`, so the checkout stays off `sys.path`.

The `-warm` rows repeat a prompt straight after its first send, so they show a warm page
cache; the first send is the cold one. For text the server has never seen, use
`first_touch_probe.py`.

## Micro-benchmarks: Criterion

These need no model:

```bash
cd rust
CARGO_TARGET_DIR=$PWD/target cargo bench -p mtplx-engine --bench sampling -- --save-baseline before
# ... change the code ...
CARGO_TARGET_DIR=$PWD/target cargo bench -p mtplx-engine --bench sampling -- --baseline before
```

The benches:

| Crate | Bench | What it times |
|---|---|---|
| `mtplx-engine` | `sampling` | the sampler |
| `mtplx-engine` | `scheduler` | the V3 policy's decisions |
| `mtplx-pack` | `encoder` | the chat encoder; it adds an `encoder_pack` group when a Qwen4 pack's tokenizer is found |
| `mtplx-qwen4` | `ple` | PLE row hashing and table gather, on a synthetic table |

`-- --test` runs each once, as a check.

## Whole-binary timing: hyperfine

```bash
hyperfine --warmup 1 --runs 5 --export-json "$SCRATCH/generate.json" \
  "$BIN generate --pack $PACK --text 'Explain a hash map.' --max-tokens 64"
```

Each run loads the model, so hold the lock for the whole command. Compare two binaries by
passing both commands to one `hyperfine` call: it reports their ratio. It runs all of one
command's runs before the next command's, so for drift-sensitive numbers use the harness,
which rotates the variants.

## Heap: dhat

```bash
cd rust && CARGO_TARGET_DIR=$PWD/target cargo build --release -p mtplx-cli --features dhat-heap && cd ..
cd "$SCRATCH" && /path/to/repo/rust/target/release/mtplx-rs serve --pack "$PACK" --port 8096
# ... send requests, then Ctrl-C (SIGINT) ...
```

The profiler writes `dhat-heap.json` to the working directory when `main` returns. A SIGTERM
or SIGKILL skips it. Open the file in dhat's viewer, `dh_view.html` from the dhat-rs or
Valgrind distribution. The feature is off by default: a dhat build is slower and is not for
timing.

## Spans: tracing

`MTPLX_TRACE` takes a tracing filter. It prints every closing span with its busy and idle
time to stderr:
- `engine.load`;
- `engine.prefill` (lane, tokens) and `engine.decode` (lanes), one per policy action;
- `http.prepare` (the chat encoder), and `http.stream` / `http.collect` (a response's relay).

```bash
MTPLX_TRACE=mtplx_engine=debug,mtplx_server=debug "$BIN" serve --pack "$PACK" --port 8096 2> "$SCRATCH/spans.log"
```

With it unset, no subscriber is installed. Use `tokio-console` only if the spans show a stall
in the async lanes.
