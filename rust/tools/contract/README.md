# Contract fixtures for the Rust port's HTTP API

The Rust server's routes are checked against what the Python server answers to
the same requests. `cases.json` lists the requests; `record.py` sends them to a
Python server and writes one fixture per case into
`rust/crates/mtplx-server/tests/fixtures/python/`; the Rust contract tests replay
them without a model.

## Recording

Record on MP-M5 only, under the model-load lock (`~/.mtplx/locks/m5-model-load`,
see the port plan's operating rules), from a Python server started for the
purpose on a spare port. Never record from the production ports 8000 or 8003:
`record.py` refuses them.

From the repository root, with `P` the Optimized-Quality pack and `PY` the
runtime venv's Python:

```bash
P=~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
B=rust/target/debug/mtplx-rs   # cargo build -p mtplx-cli, from rust/

# The stock arm (the plain MLX graph the port mirrors), AR, no stats footer.
( set -a; . rust/tools/parity/stock.env; set +a
  PYTHONPATH=$PWD "$PY" -P -m mtplx.server.openai --model "$P" \
      --model-id "$(basename "$P")" --host 127.0.0.1 --port 8096 \
      --generation-mode ar --no-stats-footer ) &

# Once GET /health answers:
PYTHONPATH=$PWD "$PY" -I rust/tools/contract/record.py \
    --base-url http://127.0.0.1:8096 --pack "$P" --encode "$B"
```

`--only NAME ...` re-records some cases; `index.json` keeps the other cases' entries
and lists the re-recorded ones under `rerecorded`.

## What a fixture holds

- `request`: the method, path and body (or the raw, invalid body) sent.
- `response`: the status, the headers other than date, server and lengths, and
  either the JSON `body`, a non-JSON `text`, or the server-sent event `frames`
  in order (`{"event"?, "data"}` and `{"comment"}`; `data` is parsed JSON, or
  the string `[DONE]`).
- `raw`, for a case marked `raw` in `cases.json`: the chat request the route runs
  (`/v1/responses` and `/v1/messages` translated by Python's own
  `translate_request` and `_anthropic_to_chat_request`), its prompt ids from
  `mtplx-rs encode`, and the text Python's `/v1/completions` generates from
  those ids with the same token budget at temperature 0, with its finish reason
  and token count. That text keeps `</think>` and the tool-call markup, so the
  Rust tests can replay it through a fake backend. `python_prompt_tokens` is the
  prompt size Python reported for the case; `record.py` exits 1 and names the
  case when it differs from the length of the encoded ids.
- `raw_from`: the case whose `raw` this one shares (the streaming twin of a
  non-streaming case).
- For a completions case marked `"raw": "self"`, `raw` is the response's own text.

`index.json` names the Python commit, the pack and the recording time. Paths under
the recording machine's home directory are written as `~`.

## Checking a live Rust server

`check_live.py` sends each `raw` case's prompt ids (or, for a completions case
whose `raw` is its own answer, its request) to a live `mtplx-rs serve` at
temperature 0 and compares the generated text with Python's. Run it on MP-M5
under the model-load lock, against a server started for the purpose on a spare
port in AR (`--mtp-depth 0`, the default); it refuses 8000 and 8003:

```bash
rust/target/release/mtplx-rs serve --pack "$P" --port 8097 &
python3 -I rust/tools/contract/check_live.py --base-url http://127.0.0.1:8097
```

The three first-token logprob cases are also sent as recorded, to their own
route: the sampled token and its alternatives must be Python's, and each logprob
within `--logprob-tolerance` (default 2e-3) of Python's.

The server recorded on its own route (`prefill_route: "contiguous_dense_decode"`,
the MTP head loaded), whose bfloat16 rounding differs from the stock graph that
`rust/tools/parity/reference.py` runs and the port matches exactly. So a case
also passes when it matches the stock graph's answer in `stock-reference.json`:
the same text (a prefix of it when Rust stopped at its budget or a stop string),
or the same gaps from the top token as the stock graph's top-5 logits. Those are
reported as `same as stock`. `stock_reference.py` records that file under the
model-load lock; its docstring has the three commands.

A mismatch is printed with the character where the texts part and the text
around it; `--json` gives the per-case results. It exits 0 only when every check
matches.

## S-Mode's compute mode

`smode/record.py` records what the Python server does with a compute mode,
without a model or a server: it imports `mtplx.server.openai` and calls the
functions the server calls. It writes `smode/fixtures/smode.json`:

- `parse`: `_parse_s_mode_flag_value` (`--s-mode`, `MTPLX_COMPUTE_MODE` and the
  request fields) on names, booleans, integers, floats and containers, with
  the mode or Python's `ValueError` text;
- `requests`: `_reject_per_request_compute_mode_mutation` for each loaded mode
  and request body, with the status, the error body the `HTTPException`
  handler writes and the stderr warnings;
- `smode_runtime`: `default_smode_runtime`;
- `profile_digest`: `_compute_server_profile_digest` for lossless loads.

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
"$PY" -I rust/tools/contract/smode/record.py
```

`rust/crates/mtplx-api/tests/smode_contract.rs` replays the file against
`mtplx_api::compute_mode`. The server contract test sends every request a
lossless load refuses to each text route, and checks that `/health`, the
settings and the capabilities report lossless. When Python's `health` fixture
served the same pack, it also checks that the profile digest is Python's.

## Thermal and fan control

`thermal/record.py` records what Python's `mtplx.thermal` answers, without a model
and without the real fans. Before it imports the module, it moves three things into
a fresh temporary directory:

- `HOME`, so `~/.mtplx/bin/thermalforge` is the stub in `thermal/stub/`;
- `PATH` (the stub directory, then `/usr/bin:/bin`), so `sudo` is the stub;
- the daemon socket paths.

It refuses to run if any of that does not hold. Each scenario sets the stub's fan
readings and answers, starts a fake daemon when the scenario needs one, and calls the
functions under test. It writes one fixture per scenario into `thermal/fixtures/`,
plus `index.json`. Each fixture records:

- each call's result;
- the JSONL audit log;
- the frames the fake daemon received;
- the stub's calls.

Paths under the temporary directory are written `$T`, timestamps `$TS`, and the max
marker's token and start time `$TOKEN` and `$STARTED`.

Four groups of scenarios carry state over several calls or need more stubs:

- The max-fan lifecycle (`owner-lease*`, `handoff*`, `owned-by`, `hooks-*`,
  `session-*`, `sidecar-*`) covers the marker's overdrive lease and reload handoff,
  the cleanup hooks, `MaxSession` and the sidecar watchdog. The recorder swaps the
  module's `subprocess`, `atexit` and `signal`, so a sidecar launch is recorded as
  its argv rather than run, and no exit hook is left behind.
- The Smart controller (`smart-*`) runs its worker thread. Each `smart_run` call is
  one stretch of lease calls and waits, ending where the worker has settled, and
  its stub calls are compared as one block. The order in which the worker's steps
  interleave with the caller's therefore does not change the fixture. Latencies in
  the log read `$Ns`; the status's timings read `$SET`.
- The fan-mode route (`route-*`) calls the server's `POST
  /v1/mtplx/thermal/fan_mode` endpoint, taken from `create_app` over a fake server
  state that holds a mode, the scenario's Smart controller and no Overdrive
  governor. Each `route_run` switches modes, takes and ends smart leases as the
  arrival middleware does, and reads the mode, the lease fence and the health
  report's boost flag. The Rust side is `mtplx_thermal::FanModes`, which the
  server's route calls. The Overdrive branches are tested in
  `mtplx-thermal/tests/overdrive_route.rs` instead (see the next section).
- The installers (`install-*`) run the sudoers rule, `--grant-sudo`,
  `--revoke-sudo` and `--install` against the stubs `visudo`, `security`, `git`,
  `swift` and `brew`. `stub/sudo` answers from `sudo-NAME.rc` when that file
  exists.
  - `PATH` holds only sandbox directories, with links to `cat`, `cp`, `sed` and
    the other tools the installers call.
  - The sudoers fragment, the temporary directory and `/usr/bin/security` all
    point into the sandbox.
  - A guard on `subprocess.run` stops the recording if a program or working
    directory falls outside the sandbox.

`thermal/fixtures/pure.json` holds the pure cases: fan-mode names, and Smart's step
policy (the level for each temperature, the rpm of each level, the initial status).
`contract.rs` checks the Smart cases in `smart_policy_matches_python`.

The route scenarios import `mtplx.server.openai` (FastAPI, MLX), so record the full
set with the MTPLX runtime venv's Python; any Python 3.11+ records the others
(`--only <name>...`):

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
"$PY" -I rust/tools/contract/thermal/record.py
```

`rust/crates/mtplx-thermal/tests/contract.rs` rebuilds each scenario's sandbox and
replays it against the port, comparing all four records. Recording again is needed
only when `mtplx/thermal.py` changes.

## Overdrive's hardware readers

`overdrive/record.py` records what Overdrive's read-only readers answer.
- The pure parts are called directly: P-state parsing and tiers, residency
  weighting, the CLTM clamp, SMC decoding, the dual temperatures, ThermalForge
  status parsing, the reader order, `pmset` and IOKit power-mode decoding, chassis
  class from explicit hints, and the thermal-pressure sampler.
- The parts that call the OS run over fakes: the `IOReport` channel walk and
  energy loop over fake CF and `IOReport` objects, the `IOHID` choice over a fake
  `ctypes.CDLL`, and the live power reader over a scripted sampler and clock.

This Mac's own read-only answers go to `live.json`: sysctls, the `pmgr` P-state
ladder, the SMC fan count and `pmset -g batt`. The Rust side compares them only on
the same model.

Before `mtplx` is imported, the recorder points `HOME` at a fresh temporary
directory and sets `MTPLX_THERMALFORGE_FORBID_LIVE=1`. It refuses every subprocess
but `pmset -g` and `git rev-parse`. It needs Python 3.12+, whose float `sum` is
compensated:

```bash
PY="$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python"
"$PY" -I rust/tools/contract/overdrive/record.py
```

`mtplx-thermal/tests/gpu_contract.rs` and `readers_contract.rs` replay the
fixtures, comparing floats as Python `repr` strings.

## The Overdrive governor

`governor/record.py` records what Python's `mtplx.overdrive.OverdriveGovernor` and
`PowerModeController` do, on fake hardware, without a model. Before it imports
`mtplx`, it sets up a sandbox:

- `HOME` and `PATH` point at fresh temporary directories.
- The live-guard and Overdrive variables are cleared.
- `subprocess.run` is replaced by a fake `pmset`, which answers `pmset -g cap` and
  `pmset -g custom` and applies `sudo -n /usr/bin/pmset -c|-b powermode N` to the
  scenario's state.
- `subprocess.Popen` and `os.system` raise.
- The governor module's IOKit power readers and IOReport GPU sampler are fakes.
- Both modules' clocks read a fixed wall time.

It refuses to run if the sandbox does not hold. Each scenario gives the governor:

- injected telemetry, a fan writer, a monotonic clock, thermal pressure, GPU and
  package power, GPU frequency and CLTM readers (or a fake sampler);
- a real `PowerModeController` whose journal lives in the sandbox home.

Each step records:

- its answer;
- the fan commands;
- the `pmset` commands;
- the log lines and restore hooks;
- the process-wide pacing delay.

The audit log is recorded once per scenario. The temporary root is written `$T`,
this process's pid `$SELF_PID`, and the journal's `updated_at` and the marker's
owner token are written as placeholders.

The scenarios cover:

- an `off` governor and unsupported Macs;
- Max engaging and restoring, with High Power Mode already on, battery mode
  managed, and `pmset` refusing or lacking the capability;
- a tachometer stall and failed fan writes;
- sensor failure and recovery, and critical thermal pressure;
- the CLTM clamp;
- Balanced's max pin and the pacing ladder;
- the launcher's Max receipt;
- marker leases, reload and mode-change handoffs, and the external fan lock;
- journal recovery (orphaned, owned by a live process, corrupt, failing);
- the GPU sampler and the dual temperature fields.

Any Python 3.11+ records them:

```bash
python3 -I rust/tools/contract/governor/record.py
```

`rust/crates/mtplx-thermal/tests/governor_contract.rs` replays every step against
the Rust governor, with the same fakes: an in-process `pmset` runner, the same
clocks, and the journal and marker in a temporary home. It compares every record and
prints how many steps it compared. The route's Overdrive branches are tested in
`overdrive_route.rs`, which ports Python's route tests over real governors and the
stub `thermalforge`.

## Thermal pacing in the engine

`pacing/record.py` records what Python's `mtplx/generation.py`
`_apply_thermal_pacing_delay` does — the decode round's tail pause that reads
the delay `mtplx.overdrive.active_pacing_delay_ms` publishes — over a virtual
clock: `generation`'s `time` is replaced by a fake whose `sleep` records the
stretch asked for and advances the clock by exactly the double it was given,
and each scenario's pacing reader and abort check are the scenario's own.
`subprocess.run` and `subprocess.Popen` are replaced before anything imports,
`HOME` points at a fresh temporary directory, and
`MTPLX_THERMALFORGE_FORBID_LIVE=1` is set before `mtplx` is imported: nothing
here can touch hardware or run sudo. `mtplx.generation` imports `mlx`, so it
records with the MTPLX runtime venv's Python:

```bash
env -i MTPLX_THERMALFORGE_FORBID_LIVE=1 \
  "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" -I \
  rust/tools/contract/pacing/record.py
```

It writes one JSON file per scenario into `pacing/fixtures/` beside the
script, plus `index.json`. Floats are Python `repr` strings, as the other
contract fixtures write them; the recorded slices carry the clock's own
rounding through the slice arithmetic. The scenarios cover the inert default
(the real resolver over an unconfigured overdrive), the missing reader, the
delays that sleep nothing, the slice arithmetic (under, on and just past one
slice), the hard cap, the plain sleep without an abort check, and the abort
waking the sleep.

`rust/crates/mtplx-engine/tests/pacing_contract.rs` replays every scenario
against the Rust hook over the same virtual clock, comparing the sleeps and
the returned delay repr for repr and the two caps against the port's
constants, and prints how many scenarios it compared.
