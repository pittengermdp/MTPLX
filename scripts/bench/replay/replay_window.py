"""Measure what Python's replay engine buys, and the Rust port's room for one (plan item 13).

One model copy at a time on MP-M5, beside production, under the m5-model-load lock, which
the caller holds (the owner file must name `--owner`). Every arm runs with
`MTPLX_GPU_KEEPALIVE=0` (production runs with it on) and the same memory caps: Python's
`--memory-limit 48G` with `MTPLX_WIRED_LIMIT_BYTES` unset (it refuses to start with a wired
limit below its resident floor, pack weights + 6 GiB, so it wires up to its cap), and Rust's
`MTPLX_MEMORY_LIMIT_BYTES=48G MTPLX_WIRED_LIMIT_BYTES=48G`. `--rust-wired 1` wires nothing
in the Rust arms, for Rust-to-Rust rounds ("0" parses as unset in both engines and leaves
the default limit).

Arms (`--units` picks some and sets the order; odd rounds run it reversed, so each
on/off pair runs back to back in ABBA order):

| unit | server | requests |
|---|---|---|
| `py_on_mtp`, `py_off_mtp` | Python, `--speculation mtp --depth 3` | AR (`generation_mode: ar`) and MTP3 |
| `py_on_block`, `py_off_block` | Python, `--speculation block-drafter`, `MTPLX_BLOCK_DRAFT_WIDTH=8` | block 8 |
| `rs_ar` | Rust port head | AR |
| `rs_mtp3`, `rs_block8` | Rust row-stable branch, `--mtp-depth 3` / `--block-width 8` | MTP3 / block 8, prompts to 8K |
| `rs_head_mtp3`, `rs_head_block8` | Rust port head, the same flags (only when named) | MTP3 / block 8 |

The Rust arms run with `--no-session-bank`: Python's arms reuse no prefix either. At 22.5K
the Rust MTP3 and block-8 arms take free memory under the guard's 25% floor beside
production, so they stop at 8K.

`_on` leaves `MTPLX_NATIVE_ENGINE` unset (on wherever the module loads, as production);
`_off` sets it to 0, and nothing else differs. `py_stock_on_*` and `py_stock_off_*` are the
same pairs with `rust/tools/parity/stock.env`'s other switches set in both: the plain MLX
graph the Rust port mirrors, with and without the replay. The Python copy is production's: the runtime venv's Python with
production's overlay on `PYTHONPATH`, the server command `mtplx serve` builds for
production's arguments (port 8013, `--memory-limit 48G`, `--ssd-session-cache off`), and a
scratch `HOME` holding copies of production's settings and tuning files, so it writes no
settings, session bank, logs or metrics where production keeps its own.

Requests: a 32-token warm-up, the short prompt (256 tokens out) in each mode, then for
1.5K, 8K and 22.5K-token prompts one cold send, one warm repeat per mode and one steady
repeat per speculative mode (256 tokens out). By the steady repeat Python's replay engine
has recorded and checked that length's programs (its warm repeat is often still recording).
Every request opens with its own line, so no session cache serves one from another.
A cancelled or failed reply is void.

Gates and guard:
- Before a unit: production idle for 10 minutes (no request, shed or cancel line, its CPU at
  or under 15%: `prod_watch.py`'s state file), then 60 s of quiet: GPU under 40%,
  MTPLX's memory reader at level 1 with at least 4 GiB above its shed floor, no other
  model copy or benchmark running (a shell that only names one, such as another session's
  window script waiting for the lock, does not count), no compiler, build tool or cargo
  command (`compiling()`), and a one-minute load average of at most `--max-load` (8, the
  rule the other phase 5 harnesses share).
- Before each request: GPU under 40% (waits up to 60 s, then records it and goes on).
- After a unit: a request that ran above `--max-load` voids the unit, so it runs again in a
  later window instead of pooling with rounds timed at a lower load.
- While a unit runs: any new production event, or under 25% free memory, unloads the copy at
  once; the unit is void and runs again in a later window.

Results go to `<out>/results.jsonl`, one row per request of a unit that finished (a void
unit's requests are only in the log), and `<out>/units.jsonl`, one row per unit (done or
void). A unit already done is skipped, so the run resumes after a stop.

`--trace` runs each unit once more for profiles instead of timing: the Rust server under
`samply`, and a Metal System Trace (`xctrace --attach`) over a short request set; the
request windows go to `<out>/traces/<unit>/requests.jsonl` for `trace_split.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "qwen4_port"))
from bench_port_fixes import SHORT_PROMPT, gpu_util, long_prompt  # noqa: E402

RUNTIME = Path.home() / "Library/Application Support/MTPLX/runtime-venv"
PY = RUNTIME / "bin/python"
OVERLAY = Path.home() / ".mtplx/overlay-hol/pkg"
PACK = Path.home() / ".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality"
LOCK = Path.home() / ".mtplx/locks/m5-model-load"
PRODUCTION_PORTS = (8000, 8003)
ARM_ENV = {"MTPLX_GPU_KEEPALIVE": "0"}
# Python refuses to start with a wired limit below its resident floor (pack weights + 6 GiB,
# `configured_cap_below_model_minimum`), so its copies leave the variable unset and wire up
# to their memory cap (48G). Rust runs under the same caps, so a Python-to-Rust gap does not
# measure wiring. `--rust-wired 1` wires nothing, for Rust-to-Rust rounds.
RUST_ENV = {"MTPLX_MEMORY_LIMIT_BYTES": "48G", "MTPLX_WIRED_LIMIT_BYTES": "48G"}
# What `mtplx serve` runs for production's arguments (`--dry-run`), with the port, model
# id, memory limit and SSD session cache changed; depth and speculation come per unit.
PY_SERVER_ARGS = [
    "--backend-id", "native_mtp", "--host", "127.0.0.1", "--profile", "turbo",
    "--reasoning-mode", "auto", "--preserve-thinking", "auto", "--verify-strategy", "batched",
    "--verify-core", "linear-gdn-from-conv-tape", "--draft-lm-head-bits", "4",
    "--draft-lm-head-group-size", "64", "--draft-lm-head-mode", "affine", "--rate-limit", "0",
    "--stream-interval", "1", "--scheduler-mode", "serial", "--batching-preset", "latency",
    "--mtp-batch-numerics", "throughput", "--warmup-tokens", "16", "--model-id", "replay-test",
    "--paged-kv-quantization", "off", "--fan-mode", "default", "--retrieval-max-resident", "2",
    "--context-window", "262144", "--memory-limit", "48G", "--ssd-session-cache", "off",
    "--draft-temperature", "1.0", "--draft-top-p", "0.95", "--draft-top-k", "20",
    "--draft-sampler-source", "default", "--tool-prompt-mode", "hybrid",
    "--chat-template-profile", "tokenizer", "--temperature", "1.0", "--top-p", "0.95",
    "--top-k", "20", "--reasoning-parser", "qwen4", "--reasoning-effort", "high",
]
# The fields of the servers' `mtplx_stats` kept per request.
STATS = (
    "native_round_pct", "draft_native_pct", "verify_native_pct", "prefill_native_pct",
    "native_engine_active", "native_engine_reason", "top_decline_reason",
    "executed_speculation_mode", "requested_speculation_mode", "generation_mode",
    "acceptance_rate", "rounds", "draft_total_rounds", "draft_native_rounds",
    "verify_native_rounds", "verify_total_rounds", "accepted_tokens", "drafted_tokens",
    "block_width", "active_block_width", "speculative_depth", "depth",
    "session_cache_hit", "cached_tokens", "pipelines_created_while_serving",
    "prefill_s", "decode_s", "ttft_s", "decode_tok_s",
)
# Large `mtplx_stats` entries not kept.
BULKY = ("graphbank", "profile_digest", "text_preview")
# Another model copy or benchmark: suffixed binaries too (`mtplx-rs-merged bank-parity`).
FOREIGN = re.compile(
    r"mtplx-rs[\w.-]* [a-z]|-m mtplx\b|rust/tools/parity/|reference\.py|slice_pack\.py"
    r"|qwen4_port/bench_"
)
MODES = {
    "ar": {"generation_mode": "ar"},
    "mtp3": {"generation_mode": "mtp", "depth": 3},
    "block8": {},
}


def stock_env() -> dict[str, str]:
    """`rust/tools/parity/stock.env` without MTPLX_NATIVE_ENGINE: the stock arms' switches."""
    env = {}
    for line in (REPO / "rust/tools/parity/stock.env").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    env.pop("MTPLX_NATIVE_ENGINE", None)
    return env


def units(rust_head: Path, rust_rowstable: Path) -> dict[str, dict]:
    """Python's arms differ only in MTPLX_NATIVE_ENGINE: `py_on`/`py_off` with production's
    switches (none set), `py_stock_on`/`py_stock_off` with stock.env's other switches in
    both. Switches whose default follows the engine (the fixed-M4 dense bucket, the copy
    windows) follow it in each arm, as they do when production turns the engine off; each
    unit's /health switch report is saved beside its log."""
    py_mtp = ["--speculation", "mtp", "--generation-mode", "mtp", "--depth", "3"]
    py_block = ["--speculation", "block-drafter", "--generation-mode", "mtp", "--depth", "2"]
    out = {}
    for base, switches in (("py", {}), ("py_stock", stock_env())):
        for arm in ("on", "off"):
            engine = {**switches, **({} if arm == "on" else {"MTPLX_NATIVE_ENGINE": "0"})}
            out[f"{base}_{arm}_mtp"] = {"kind": "python", "args": py_mtp, "env": engine,
                                        "modes": ["ar", "mtp3"]}
            out[f"{base}_{arm}_block"] = {"kind": "python", "args": py_block,
                                          "env": {**engine, "MTPLX_BLOCK_DRAFT_WIDTH": "8"},
                                          "modes": ["block8"]}
    out["rs_ar"] = {"kind": "rust", "bin": rust_head, "args": [], "modes": ["ar"]}
    # At 22.5K the Rust MTP3 and block-8 arms take free memory under the guard's 25% floor
    # beside production (window 1, 2026-12-12; row-stable's guard tripped at 22% on the same
    # case), so they stop at 8K: guard-limited, not measured.
    out["rs_mtp3"] = {"kind": "rust", "bin": rust_rowstable, "args": ["--mtp-depth", "3"],
                      "modes": ["mtp3"], "lengths": [1536, 8192]}
    out["rs_block8"] = {"kind": "rust", "bin": rust_rowstable, "args": ["--block-width", "8"],
                        "modes": ["block8"], "lengths": [1536, 8192]}
    # The port's head on the speculative paths, for a head-to-row-stable comparison; not in
    # the default schedule.
    out["rs_head_mtp3"] = {"kind": "rust", "bin": rust_head, "args": ["--mtp-depth", "3"],
                           "modes": ["mtp3"]}
    out["rs_head_block8"] = {"kind": "rust", "bin": rust_head, "args": ["--block-width", "8"],
                             "modes": ["block8"]}
    return out


# ------------------------------------------------------------------ gates

def memory_gate() -> dict:
    """MTPLX's own reader (mtplx/system_memory.py): level, and room above the shed floor."""
    code = ("import json; from mtplx import system_memory as m; r = m.read_system_memory(); "
            "s, a = m.reading_floors(r); print(json.dumps({'level': m.system_pressure_level(r), "
            "'available_gib': round(r.available_bytes / 2**30, 2), "
            "'above_shed_gib': round((r.available_bytes - s) / 2**30, 2), "
            "'swap_gib': round((r.swap_used_bytes or 0) / 2**30, 2), "
            "'compressor_gib': round((r.compressor_bytes or 0) / 2**30, 2)}))")
    out = subprocess.run([str(PY), "-I", "-c", f"import sys; sys.path.insert(0, {str(REPO)!r}); {code}"],
                         capture_output=True, text=True, check=False, timeout=60).stdout
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"level": None}


def free_pct() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True, check=False).stdout
    found = re.search(r"free percentage: (\d+)%", out)
    return int(found.group(1)) if found else 0


def foreign_busy(mine: set[int]) -> str | None:
    out = subprocess.run(["ps", "-Ao", "pid=,ppid=,command="], capture_output=True, text=True,
                         check=False).stdout
    procs = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            procs[int(parts[0])] = (int(parts[1]), parts[2])

    def production(pid: int) -> bool:
        ppid, command = procs.get(pid, (0, ""))
        return ppid == 1 and "--port 8003" in command

    for pid, (ppid, command) in procs.items():
        # A shell that only names a binary (another session's window script waiting for the
        # lock) holds no model; a copy it starts is its own process and matches here.
        # An ssh client likewise only names its remote command's text (a ticket prompt
        # carrying these very keywords); the remote copy is another Mac's process.
        if os.path.basename(command.split(None, 1)[0]) in ("bash", "zsh", "sh", "ssh"):
            continue
        if FOREIGN.search(command) and not production(pid) and not production(ppid) \
                and pid not in mine and ppid not in mine:
            return command[:120]
    return None


def compiling() -> str | None:
    """A compiler or cargo command at work anywhere on the Mac: it takes CPU (a test binary
    may take the GPU) from the work being timed, so a unit waits for it."""
    out = subprocess.run(["pgrep", "-lx", "rustc|cc1plus|clang|cmake|ninja|swift-frontend"],
                         capture_output=True, text=True, check=False).stdout.strip()
    if not out:  # `cargo test` runs test binaries (some on the GPU) with no compiler up
        found = subprocess.run(["pgrep", "-fl", "cargo (build|test|bench|clippy|run|nextest)"],
                               capture_output=True, text=True, check=False).stdout
        # A shell whose command text only names cargo (another session's wrapper, waiting)
        # compiles nothing; a cargo it starts is its own process and matches here. Count a
        # line only when the process IS cargo: argv reads cargo <subcommand>. Any wrapper
        # (shells, ssh, node/dsh runners) quoting the prompt text matches pgrep but builds
        # nothing on this Mac.
        out = "\n".join(line for line in found.splitlines()
                        if len(line.split()) > 2
                        and os.path.basename(line.split()[1]) == "cargo"
                        and line.split()[2] in ("build", "test", "bench", "clippy",
                                                "run", "nextest"))
    return out.splitlines()[0][:60] if out else None


def prod_state(state_dir: Path) -> dict:
    return json.loads((state_dir / "prod-state.json").read_text())


def idle_s(state: dict) -> float:
    since = state["last_event"] or state["watch_started"]
    return time.time() - since


def check_lock(owner: str) -> None:
    text = (LOCK / "owner").read_text() if (LOCK / "owner").exists() else ""
    if owner not in text:
        raise SystemExit(f"not holding {LOCK} as {owner!r}: stop")


def wait_window(state_dir: Path, owner: str, mine: set[int], log, max_load: float) -> dict:
    """Production idle 10 min, then 60 s of quiet; returns the readings at the start."""
    quiet_since = None
    while True:
        check_lock(owner)
        state = prod_state(state_dir)
        if time.time() - state["updated"] > 30:
            raise SystemExit("prod_watch.py is not running: stop")
        idle = idle_s(state)
        gpu = gpu_util()
        mem = memory_gate()
        other = foreign_busy(mine) or compiling()
        load = round(os.getloadavg()[0], 2)
        ok = (idle >= 600 and gpu is not None and gpu < 40 and mem.get("level") == 1
              and mem.get("above_shed_gib", 0) >= 4 and other is None and load <= max_load)
        if ok:
            quiet_since = quiet_since or time.time()
            if time.time() - quiet_since >= 60:
                return {"prod_idle_s": round(idle), "gpu": gpu, "load1": load, **mem}
        else:
            quiet_since = None
            log(f"waiting: production idle {idle:.0f} s, gpu {gpu}, load {load}, mem {mem}, "
                f"other {other}")
        time.sleep(10)


# ------------------------------------------------------------------ servers

class Server:
    """A test copy, killed by the guard on a production event or under 25% free memory."""

    def __init__(self, command: list[str], env: dict, cwd: Path, log: Path, state_dir: Path):
        self.log = log.open("w")
        self.proc = subprocess.Popen(command, env=env, cwd=cwd, stdout=self.log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self.started = time.time()
        self.abort: str | None = None
        self._stop = threading.Event()
        self._state_dir = state_dir
        threading.Thread(target=self._guard, daemon=True).start()

    def _guard(self) -> None:
        while not self._stop.wait(2):
            try:
                state = prod_state(self._state_dir)
            except (OSError, json.JSONDecodeError):
                continue
            reason = None
            free = free_pct()
            if state.get("last_event") and state["last_event"] > self.started:
                reason = f"production event: {state.get('last_event_kind')}"
            elif free < 25:
                reason = f"free memory {free}%, under 25%"
            if reason:
                self.abort = f"guard at {time.strftime('%H:%M:%S')}: {reason}"
                self.kill()
                return

    def kill(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()

    def stop(self, sig: int = signal.SIGTERM) -> None:
        self._stop.set()
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.kill()
        self.log.close()


def python_server(unit: dict, port: int, scratch: Path, log: Path, state_dir: Path,
                  wrap: list[str]) -> Server:
    home = scratch / "py-home"
    env = {
        "HOME": str(home), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "PYTHONPATH": str(OVERLAY), "PYTHONPYCACHEPREFIX": str(scratch / "pycache"),
        "TMPDIR": str(scratch / "tmp") + "/", **ARM_ENV, **unit["env"],
    }
    (scratch / "tmp").mkdir(exist_ok=True)
    command = [*wrap, str(PY), "-P", "-m", "mtplx.server.openai", "--model", str(PACK),
               "--port", str(port), *PY_SERVER_ARGS, *unit["args"]]
    return Server(command, env, home, log, state_dir)


def rust_server(unit: dict, port: int, scratch: Path, log: Path, state_dir: Path,
                wrap: list[str]) -> Server:
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    env.pop("MTPLX_WIRED_LIMIT_BYTES", None)
    env.update(ARM_ENV)
    env.update(RUST_ENV)
    # No session bank: Python's arms reuse no prefix either (their warm repeats report
    # cached_tokens 0), so both runtimes prefill every request in full.
    command = [*wrap, str(unit["bin"]), "serve", "--pack", str(PACK), "--host", "127.0.0.1",
               "--port", str(port), "--no-session-bank", *unit["args"]]
    return Server(command, env, scratch, log, state_dir)


def wait_background_warmup(port: int, limit_s: float = 120) -> str:
    """Wait for the server's background warm-up (Python's context ladder) to finish, so it
    does not share the GPU with a timed request. Returns its final state."""
    deadline = time.time() + limit_s
    state = "none"
    while time.time() < deadline:
        background = (health(port).get("warmup") or {}).get("background") or {}
        state = str(background.get("state", "none"))
        if background.get("finished_at_s") or state not in ("running", "pending"):
            return state
        time.sleep(1)
    return f"{state} after {limit_s:.0f} s"


def health(port: int) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/health")
    body = json.loads(conn.getresponse().read())
    conn.close()
    return body


def wait_ready(server: Server, port: int, kind: str) -> float:
    while True:
        if server.abort:
            raise RuntimeError(server.abort)
        if server.proc.poll() is not None:
            raise RuntimeError(f"server exited with {server.proc.returncode}")
        if time.time() - server.started > 900:
            raise TimeoutError("server not ready after 900 s")
        try:
            body = health(port)
            if (kind == "python" and body.get("ok") is True) or body.get("status") == "ok":
                return time.time() - server.started
            if body.get("status") == "error":
                raise RuntimeError("engine failed to load")
        except (ConnectionError, OSError, json.JSONDecodeError, http.client.HTTPException):
            pass
        time.sleep(1)


def listener_pid(port: int) -> int | None:
    out = subprocess.run(["lsof", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True,
                         text=True, check=False).stdout.split()
    return int(out[0]) if out else None


# ------------------------------------------------------------------ requests

def request(port: int, text: str, max_tokens: int, extra: dict) -> dict:
    body = json.dumps({"messages": [{"role": "user", "content": text}], "stream": True,
                       "max_tokens": max_tokens, "temperature": 0, **extra})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    sent = time.time()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read()[:300]!r}")
    first = last = None
    pieces, usage, finish, stats = [], None, None, {}
    tail: list[str] = []  # the stream's last lines, for a void reply's message
    for raw in response:
        line = raw.decode().strip()
        if line:
            tail = (tail + [line[:200]])[-3:]
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError(str(chunk["error"])[:300])
        stats = chunk.get("mtplx_stats") or stats
        usage = chunk.get("usage") or usage
        if not chunk.get("choices"):
            continue
        choice = chunk["choices"][0]
        delta = choice.get("delta", {})
        piece = delta.get("content") or delta.get("reasoning_content") or ""
        now = time.time()
        if piece:
            first = first or now
            pieces.append(piece)
        if choice.get("finish_reason"):
            finish, last = choice["finish_reason"], now
    conn.close()
    if finish in (None, "cancelled", "error") or first is None or usage is None:
        raise RuntimeError(f"void reply: finish {finish}, {len(pieces)} pieces, last lines {tail}")
    tokens = usage["completion_tokens"]
    joined = "".join(pieces)
    return {
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": tokens,
        "finish_reason": finish, "t_sent": sent, "t_first": first, "t_last": last,
        "ttft_s": round(first - sent, 4),
        "decode_ms_per_token": round((last - first) * 1000 / max(tokens - 1, 1), 3),
        "text_sha": hashlib.sha256(joined.encode()).hexdigest()[:16],
        "stats": {k: stats[k] for k in STATS if k in stats},
        "stats_other": {k: v for k, v in stats.items() if k not in STATS and k not in BULKY},
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


def request_plan(modes: list[str], rnd: int, short_tokens: int, long_tokens: int,
                 lengths: list[int], texts: dict[int, str]) -> list[dict]:
    """The unit's requests: short in each mode; per length one cold send (the round's first
    mode), a warm repeat in each mode, and a steady repeat in each speculative mode. Mode
    order alternates by round."""
    order = modes if rnd % 2 == 0 else list(reversed(modes))
    plan = [{"name": "short", "mode": m, "text": SHORT_PROMPT, "max_tokens": short_tokens}
            for m in order]
    for n in lengths:
        plan.append({"name": f"long-{n}", "mode": order[0], "text": texts[n],
                     "max_tokens": long_tokens})
        for m in order:
            plan.append({"name": f"long-{n}-warm", "mode": m, "text": texts[n],
                         "max_tokens": long_tokens})
        # A second repeat in each speculative mode: by now the replay engine has recorded
        # and checked this length's programs, so this one shows its steady state.
        for m in order:
            if m != "ar":
                plan.append({"name": f"long-{n}-steady", "mode": m, "text": texts[n],
                             "max_tokens": long_tokens})
    for k, item in enumerate(plan):
        # The same opening line for the same (prompt, mode) in every round and unit.
        key = int(hashlib.sha256(f"{item['name']}/{item['mode']}".encode()).hexdigest()[:6], 16)
        item["text"] = f"Request {key}.\n\n{item['text']}"
    return plan


def gpu_settle(limit: int = 40, wait_s: float = 60) -> int | None:
    deadline = time.time() + wait_s
    gpu = gpu_util()
    while (gpu is None or gpu >= limit) and time.time() < deadline:
        time.sleep(2)
        gpu = gpu_util()
    return gpu


# ------------------------------------------------------------------ main

def run_unit(name: str, unit: dict, rnd: int, args, texts, state_dir, mine, log,
             results, trace_dir: Path | None) -> str:
    out_log = args.out / "logs" / f"r{rnd}-{name}{'-trace' if trace_dir else ''}.log"
    wrap: list[str] = []
    if trace_dir and unit["kind"] == "rust":
        wrap = ["samply", "record", "--save-only", "--unstable-presymbolicate", "--rate", "2000",
                "-o", str(trace_dir / "samply.json.gz"), "--"]
    start = python_server if unit["kind"] == "python" else rust_server
    server = start(unit, args.port, args.scratch, out_log, state_dir, wrap)
    mine.add(server.proc.pid)
    rows: list[dict] = []
    xctrace = None
    try:
        load_s = wait_ready(server, args.port, unit["kind"])
        log(f"{name} ready in {load_s:.0f} s")
        snapshot = out_log.with_suffix(".health.json")
        snapshot.write_text(json.dumps({"env": unit.get("env", {}), "args": unit["args"],
                                        "health": health(args.port)}, indent=1, default=str))
        log(f"{name} background warm-up: {wait_background_warmup(args.port)}")
        warm_extra = MODES[unit["modes"][0]]
        request(args.port, f"Warm-up {rnd}.\n\n{SHORT_PROMPT}", 32, warm_extra)
        if trace_dir:
            plan = request_plan(unit["modes"], 0, 128, 128, [8192], texts)
            pid = listener_pid(args.port)
            # The trace holds every process's GPU work, production's keepalive beats
            # included: trace_split.py keeps only this pid's.
            (trace_dir / "server.pid").write_text(str(pid))
            xctrace = subprocess.Popen(
                ["xcrun", "xctrace", "record", "--template", "Metal System Trace",
                 "--time-limit", "240s", "--output", str(trace_dir / "metal.trace"),
                 "--attach", str(pid)],
                stdout=(trace_dir / "xctrace.log").open("w"), stderr=subprocess.STDOUT)
            time.sleep(8)
        else:
            lengths = [n for n in args.lengths if n in unit.get("lengths", args.lengths)]
            plan = request_plan(unit["modes"], rnd, args.short_tokens, args.long_tokens,
                                lengths, texts)
        for item in plan:
            if server.abort:
                raise RuntimeError(server.abort)
            gpu = gpu_settle() if not trace_dir else gpu_util()
            run = request(args.port, item["text"], item["max_tokens"], MODES[item["mode"]])
            acceptance = None
            if unit["kind"] == "rust" and item["mode"] != "ar":
                acceptance = health(args.port).get("engine", {}).get("last_acceptance_rate")
            run.update(unit=name, round=rnd, prompt=item["name"], mode=item["mode"],
                       load_s=round(load_s, 1), gpu_before=gpu, acceptance=acceptance,
                       load1=round(os.getloadavg()[0], 2), free_pct_after=free_pct())
            rows.append(run)
            log(f"  {name} {item['name']} {item['mode']}: ttft {run['ttft_s']} s, "
                f"{run['decode_ms_per_token']} ms/token, {run['completion_tokens']} tokens, "
                f"native {run['stats'].get('native_round_pct')}")
        if server.abort:
            raise RuntimeError(server.abort)
        status = "done"
        high = max((r["load1"] for r in rows), default=0.0)
        if high > args.max_load:
            status = f"void: load {high} over {args.max_load}"
            log(f"{name} round {rnd} {status}")
    except (RuntimeError, TimeoutError, OSError, http.client.HTTPException) as error:
        time.sleep(3)  # the guard's poll is 2 s: let a trip that closed the stream report
        status = f"void: {server.abort or error}"
        log(f"{name} round {rnd} void: {server.abort + ' | ' if server.abort else ''}{error}")
    finally:
        if xctrace is not None:
            xctrace.send_signal(signal.SIGINT)
            try:
                xctrace.wait(300)
            except subprocess.TimeoutExpired:
                xctrace.kill()
        if trace_dir and unit["kind"] == "rust":
            pid = listener_pid(args.port)  # samply's child, the server: SIGINT so samply writes
            if pid:
                os.kill(pid, signal.SIGINT)
            try:
                server.proc.wait(300)
            except subprocess.TimeoutExpired:
                pass
        server.stop(signal.SIGINT if unit["kind"] == "python" else signal.SIGTERM)
        mine.discard(server.proc.pid)
    if status == "done":
        target = (trace_dir / "requests.jsonl") if trace_dir else results
        with target.open("a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="prod_watch.py's state dir")
    parser.add_argument("--owner", required=True, help="text the lock's owner file must hold")
    parser.add_argument("--rust-head", type=Path, required=True)
    parser.add_argument("--rust-rowstable", type=Path, required=True)
    parser.add_argument("--units", default="", help="comma-separated subset")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-load", type=float, default=8.0,
                        help="highest one-minute load average a unit may start or run at")
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--short-tokens", type=int, default=256)
    parser.add_argument("--long-tokens", type=int, default=256)
    parser.add_argument("--lengths", default="1536,8192,22528")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--rust-wired", default="48G", help="MTPLX_WIRED_LIMIT_BYTES for Rust")
    parser.add_argument("--max-minutes", type=float, default=40,
                        help="start no unit after this many minutes (the lead's ~45-min windows)")
    args = parser.parse_args()
    if args.port in PRODUCTION_PORTS:
        parser.error("a production port")
    args.lengths = [int(n) for n in args.lengths.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "logs").mkdir(exist_ok=True)
    RUST_ENV["MTPLX_WIRED_LIMIT_BYTES"] = args.rust_wired
    all_units = units(args.rust_head, args.rust_rowstable)
    # --units order, so an on/off pair runs back to back; odd rounds run it reversed (ABBA)
    names = [n for n in args.units.split(",") if n in all_units] if args.units else list(all_units)
    texts = {n: f"Excerpt {n}.\n\n{long_prompt(PACK, n)}" for n in args.lengths}
    results = args.out / "results.jsonl"
    ledger = args.out / "units.jsonl"
    done = set()
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            if row["status"] == "done":
                done.add((row["round"], row["unit"], row.get("trace", False)))
    mine = {os.getpid()}
    began = time.time()

    def log(text: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)

    rounds = 1 if args.trace else args.rounds
    for rnd in range(rounds):
        order = names if rnd % 2 == 0 else names[::-1]
        for name in order:
            if (rnd, name, args.trace) in done:
                continue
            if args.max_minutes and time.time() - began > args.max_minutes * 60:
                log("time box reached: stop")
                return 0
            seen = wait_window(args.state, args.owner, mine, log, args.max_load)
            log(f"start {name} round {rnd}: {seen}")
            trace_dir = None
            if args.trace:
                trace_dir = args.out / "traces" / name
                trace_dir.mkdir(parents=True, exist_ok=True)
            status = run_unit(name, all_units[name], rnd, args, texts, args.state, mine, log,
                              results, trace_dir)
            with ledger.open("a") as fh:
                fh.write(json.dumps({"round": rnd, "unit": name, "trace": args.trace,
                                     "status": status, "gate": seen,
                                     "ended": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
            log(f"end {name} round {rnd}: {status}")
    log("all units done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
