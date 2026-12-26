"""Time the Rust port's decode before and after the KV cache and eval fixes,
against Python's stock and default arms.

Each Rust variant is an `mtplx-rs` binary built from one commit, with optional
`serve` arguments and environment settings after `::` (`--mtp-depth 3`,
`--block-width 8`, `MTPLX_ROW_STABLE_GREEDY_VERIFY=0` on the phase 2 build); for
speculative variants the server's `last_acceptance_rate` is recorded too. A round starts
each Rust variant's `serve` in turn, sends every prompt once untimed, then a
short-prompt and a long-prompt greedy chat request, streaming, and stops the
server. A Python variant runs `bench_python_ar.py` with an environment file:
`rust/tools/parity/stock.env` for the stock arm, an empty file for the default
arm. It is one process that loads the pack, warms up and runs the same two
prompts with `generate_ar`. One model copy is
loaded at a time, and the variant order rotates every round, so background load
and thermal drift fall on all variants alike.

Decode time per token runs from the first token to the end of generation,
divided by `completion_tokens - 1`. On the Rust side it is measured by the HTTP
client (a fixed delivery latency cancels out of the difference); on the Python
side by `generate_ar`'s token callback. Time to the first token includes
prefill.

The run waits for MP-M5 to be quiet first (load average, GPU use, free memory,
no other parity or benchmark process), and before each variant waits again for
the GPU to settle. Free memory under 5% while a variant runs stops the run.
A wait that outlasts `--quiet-deadline-s` ends the run with a `NOT QUIET` line
and exit code 75, which no other failure uses.

    python bench_port_fixes.py --pack <pack> \
        --bin before=<path> --bin kv_step=<path> --bin async_eval=<path> \
        --bin "mtp3=<path>::--mtp-depth 3" \
        --bin "mtp3_rs_off=<path>::MTPLX_ROW_STABLE_GREEDY_VERIFY=0 --mtp-depth 3" \
        --python python_stock=<stock.env> --python python_default=<empty file> \
        --rounds 5 --out <results.json>

`--long-prompt-tokens 512,1536,4096` sweeps the long prompt: each length becomes its own
prompt, `long-<n>`, opened by a line naming its length, so no two prompts share a prefix
past the chat template and no cache can carry prefill from one to the next.
`--warm-repeat` sends each long prompt twice in a row, the second time as `<name>-warm`:
the first send is the server's first prompt of that length and pays any one-time cost
per shape (kernel builds, graph traces); the second shows the steady prefill. Every
server request opens with its own line (below), so the repeat recomputes the whole prompt
even on a server with a session cache: it is page-cache warm, not prefix warm.
`--warm-hit` sends each long prompt once more, as `<name>-warm-hit`, opened by its cold
twin's line instead of its own, so a server with a session cache can restore the twin's
prefix. Each row records the server's cache report when it sends one (`mtplx_stats`:
`session_cache_hit`, `cached_tokens`, `cache_source`, `session_restore_seconds`; and
`usage.prompt_tokens_details.cached_tokens`), so a hit or a miss is read, not inferred
from timing.

`--python-server label=env_file[::args]` adds Python's server as a variant, for
server-to-server numbers past 2K tokens, where in-process `generate_ar` is no stand-in
(26 s against the server's 3.9 s at 22.5K). It starts `python -m mtplx.server.openai` from
this checkout on `--port`, with the pack, `--no-auth` and `--ssd-session-cache off`; after
`::`, `KEY=VALUE` tokens join the environment file's variables and the rest are server
arguments (`--generation-mode ar`, `--ngram-prewarm off`). The same HTTP client measures it.
Python's server keeps a session cache in memory, and the Rust server gains one in phase 4,
so every server request, Rust and Python alike, opens with its own line (`Request <k>.`,
the same `k` for the same prompt in every round and variant), and no request can restore
another's prefix. Python's texts are not compared with the Rust variants'. The
production ports, 8000 and 8003, are refused for every variant, as is any port something
already listens on.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import platform
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SHORT_PROMPT = (
    "Explain in detail, step by step, how a hash map works: hashing, buckets, "
    "collisions, resizing and iteration order. Give a worked example for each step."
)
LONG_QUESTION = (
    "\n\nSummarize the document above section by section, in detail, and list every "
    "number it reports."
)
PRODUCTION_PORTS = (8000, 8003)  # MP-M2's and MP-M5's production servers: never ours
# The fields of a server's `mtplx_stats` that tell a session-cache hit from a miss.
CACHE_STATS = ("session_cache_hit", "cached_tokens", "cache_source", "session_restore_seconds")
FOREIGN = re.compile(
    r"mtplx-rs [a-z]|-m mtplx\b|rust/tools/parity/|reference\.py|slice_pack\.py|qwen4_port/bench_"
)
# The exit code for a quiet gate whose deadline passed (sysexits' EX_TEMPFAIL): nothing was wrong with
# the run, the machine was busy. A window reads it to end its sweep and give the lock back.
NOT_QUIET_RC = 75


def gpu_util() -> int | None:
    out = subprocess.run(
        ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
        capture_output=True, text=True, check=False,
    ).stdout
    found = re.findall(r'"Device Utilization %"=(\d+)', out)
    return max(map(int, found)) if found else None


def load1() -> float:
    return os.getloadavg()[0]


def free_pct() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True, check=False).stdout
    found = re.search(r"free percentage: (\d+)%", out)
    return int(found.group(1)) if found else 0


def _ancestors() -> set[int]:
    """This process and its parents: the shell that started it matches FOREIGN too."""
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True,
                             check=False).stdout.strip()
        pid = int(out) if out else 1
    return pids


MINE = _ancestors()
# `foreign_busy` writes `(pid, command)` here so the wait loop can report what it is waiting on.
FOREIGN_HIT: list = [None]


def foreign_busy() -> bool:
    """Another model copy or benchmark is running.

    Production runs under launchd (parent PID 1) and is not counted, nor are its own
    children, such as its `mtplx.thermal_sidecar`: its requests show up in the GPU gate
    instead.

    The first match is recorded in `FOREIGN_HIT` so `wait_quiet` can name it. A window that
    waits for hours is usually waiting on something specific -- on 2026-12-20 a run sat for
    2 h 14 m because a monitoring shell whose arguments contained the tools' own directory
    counted as a competing benchmark -- and the gate's only output was one line saying
    "waiting for quiet", which is indistinguishable from a healthy queue.

    Nor is anything the window that runs this driver has started for itself. `port_flag_window.sh`
    samples the load from a background loop, which `ps` lists under the window's own command line. That
    loop is no ancestor of this process, so it counted as a competing benchmark for as long as the
    window lived, and no load could have let a cell start. On 2026-12-23 the nightly sweep's gate named
    the window's own sampler in 291 of its 295 minute reports, over five hours with production evicted.
    (The load was over its ceiling all that night as well, so that night was lost either way.)
    """
    out = subprocess.run(["ps", "-Ao", "pid=,ppid=,command="], capture_output=True, text=True,
                         check=False).stdout
    procs = {}
    for line in out.splitlines():
        pid, ppid, command = line.split(None, 2) + [""] * (3 - len(line.split(None, 2)))
        procs[int(pid)] = (int(ppid), command)

    def production(pid: int) -> bool:
        ppid, command = procs.get(pid, (0, ""))
        return ppid == 1 and FOREIGN.search(command) is not None

    def lineage(pid: int):
        """pid, then its parent, and so on up, as this snapshot has them."""
        seen = set()
        while pid > 1 and pid in procs and pid not in seen:
            seen.add(pid)
            yield pid
            pid = procs[pid][0]

    # The window: this driver's nearest ancestor that is itself a benchmark tool, and any other ancestor
    # under that same command line, which is how a subshell of it is listed. A driver started by hand has
    # none, and then nothing is excused here.
    parent = procs.get(os.getpid(), (1, ""))[0]
    window = next((procs[p][1] for p in lineage(parent) if FOREIGN.search(procs[p][1])), None)
    windows = {p for p in MINE if window is not None and procs.get(p, (0, ""))[1] == window}

    for pid, (ppid, command) in procs.items():
        if FOREIGN.search(command) and not production(pid) and not production(ppid) \
                and pid not in MINE and not any(p in windows for p in lineage(pid)):
            FOREIGN_HIT[0] = (pid, command[:140])
            return True
    return False


def wait_quiet(load_max: float, gpu_max: int, mem_min: int, hold_s: float, deadline_s: float) -> dict:
    """Block until the machine has been quiet for hold_s seconds; return what was seen."""
    started = time.time()
    quiet_since = None
    last_report = 0.0
    while True:
        gpu, load, mem = gpu_util(), load1(), free_pct()
        busy = foreign_busy()
        quiet = (gpu is not None and gpu <= gpu_max and load <= load_max and mem >= mem_min
                 and not busy)
        now = time.time()
        if quiet:
            quiet_since = quiet_since or now
            if now - quiet_since >= hold_s:
                return {"gpu": gpu, "load1": round(load, 2), "free_pct": mem,
                        "waited_s": round(now - started, 1)}
        else:
            quiet_since = None
            # Say why, once a minute. A silent wait reads as a working queue: a run on
            # 2026-12-20 produced no cells for 2 h 14 m and the whole log was the single
            # "waiting for quiet" line, because the failing term -- and the process that
            # caused it -- were never printed. `flush=True` because stdout is block-buffered
            # when a window redirects it to a file, so an unflushed diagnostic would arrive
            # only after the deadline abort.
            if now - last_report >= 60:
                last_report = now
                why = []
                if gpu is None:
                    why.append("gpu unknown")
                elif gpu > gpu_max:
                    why.append(f"gpu {gpu}>{gpu_max}")
                if load > load_max:
                    why.append(f"load {load:.1f}>{load_max}")
                if mem < mem_min:
                    why.append(f"free {mem}%<{mem_min}%")
                if busy:
                    pid, command = FOREIGN_HIT[0] or (0, "")
                    why.append(f"foreign pid {pid}: {command}")
                print(f"  still waiting ({', '.join(why)})", flush=True)
        if now - started > deadline_s:
            pid, command = FOREIGN_HIT[0] or (0, "")
            raise TimeoutError(
                f"not quiet after {deadline_s:.0f} s (gpu {gpu}, load {load:.1f}, free {mem}%"
                + (f", blocked by pid {pid}: {command}" if pid else "") + ")"
            )
        time.sleep(5)


def not_quiet(error: TimeoutError) -> int:
    """Say in one line that the gate's deadline passed, and return the exit code kept for that.

    It used to leave `main` as an uncaught exception: a traceback and exit 1, which is also what a cell
    whose arm errored exits with. port_flag_window.sh could not tell a busy machine from a broken cell,
    so it started the next cell and waited the deadline out again, with the lock held and production
    evicted. Rows that landed before this are in the output file already; no summary is added to them,
    as none was before."""
    print(f"NOT QUIET: {error}", flush=True)
    return NOT_QUIET_RC


def public_spec(spec: str) -> str:
    """A variant spec without local directories: the file name and any serve arguments."""
    binary, sep, extra = spec.partition("::")
    return Path(binary).name + sep + extra


def long_prompt(pack: Path, tokens: int) -> str:
    """The repository README (and more docs if needed), cut to `tokens` tokens."""
    from tokenizers import Tokenizer  # the runtime venv has it

    tokenizer = Tokenizer.from_file(str(pack / "tokenizer-compat" / "tokenizer.json"))
    text = ""
    for doc in ["README.md", *sorted(str(p.relative_to(REPO)) for p in (REPO / "docs").glob("*.md"))]:
        text += (REPO / doc).read_text(errors="replace") + "\n\n"
        if len(tokenizer.encode(text).ids) > tokens:
            break
    ids = tokenizer.encode(text).ids[:tokens]
    return tokenizer.decode(ids) + LONG_QUESTION


# Production's sampled defaults, from the resident serve's own command line:
# --temperature 1.0 --top-p 0.95 --top-k 20. `drafted_tokens` and friends are the
# speculative counters Python reports per request; `ar` is the port's own.
SAMPLED = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
SPEC_STATS = ("drafted_tokens", "accepted_drafts", "block_draft_width",
              "bonus_tokens", "correction_tokens", "generation_mode")


def request(port: int, messages: list[dict], max_tokens: int, sampling: str = "greedy") -> dict:
    if sampling == "greedy":
        body = json.dumps({"messages": messages, "stream": True,
                           "max_tokens": max_tokens, "temperature": 0})
    else:
        body = json.dumps({"messages": messages, "stream": True,
                           "max_tokens": max_tokens, "seed": 1234, **SAMPLED})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    sent = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read()[:300]!r}")
    first = last = None
    text = []
    usage = finish = timings = stats = None
    for raw in response:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError(chunk["error"])
        stats = chunk.get("mtplx_stats") or stats  # the server's cache report, on the last chunks
        usage = chunk.get("usage") or usage
        if not chunk.get("choices"):
            continue
        choice = chunk["choices"][0]
        delta = choice.get("delta", {})
        piece = delta.get("content") or delta.get("reasoning_content") or ""
        now = time.perf_counter()
        if piece:
            first = first or now
            text.append(piece)
        if choice.get("finish_reason"):
            finish, last = choice["finish_reason"], now
            timings = chunk.get("timings")  # Python's server reports its own
    conn.close()
    tokens = usage["completion_tokens"]
    joined = "".join(text)
    extra = {"server_timings": timings} if timings else {}
    if stats:
        extra["mtplx_stats"] = {key: stats[key] for key in CACHE_STATS if key in stats}
        if sampling != "greedy":
            # A sampled send must show it drafted, or a lane that silently fell
            # back to AR reads as a slow lane instead of an unmeasured one.
            extra["speculation"] = {key: stats[key] for key in SPEC_STATS if key in stats}
            drafted = stats.get("drafted_tokens")
            kept = stats.get("accepted_drafts")
            if timings:
                # The Rust server puts the same counters on `server_timings` as
                # `draft_n`/`draft_n_accepted`, not on `mtplx_stats`. Reading one
                # name only loses the other runtime's evidence, and an arm with no
                # counters reads as a lane that never drafted.
                drafted = stats.get("drafted_tokens", timings.get("draft_n"))
                kept = stats.get("accepted_drafts", timings.get("draft_n_accepted"))
            if drafted and kept is not None:
                extra["spec_acceptance"] = round(kept / drafted, 3)
                predicted = (timings or {}).get("predicted_n") or tokens
                # Every round emits its accepted drafts plus exactly one more
                # token (a correction, or a bonus when nothing was rejected), so
                # the non-accepted tokens count rounds. Approximate by one: the
                # generation's first token comes from prefill, and a round that
                # ran past `max_tokens` is truncated rather than emitted.
                rounds = predicted - kept
                if rounds > 0:
                    extra["tokens_per_round"] = round(predicted / rounds, 2)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        extra["cached_tokens"] = cached
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": tokens,
        "finish_reason": finish,
        "ttft_s": round(first - sent, 4),
        "decode_ms_per_token": round((last - first) * 1000 / max(tokens - 1, 1), 3),
        "text_sha": hashlib.sha256(joined.encode()).hexdigest()[:16],
        "text_head": joined[:120],
        **extra,
    }


class Guarded:
    """A child process killed if free memory falls under 5%."""

    def __init__(self, command: list[str], log: Path, **popen):
        self.log = log.open("w")
        popen.setdefault("stdout", self.log)
        self.proc = subprocess.Popen(command, stderr=self.log, **popen)
        self.low_memory = False
        self._stop = threading.Event()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _watchdog(self) -> None:
        while not self._stop.wait(2):
            if free_pct() < 5:
                self.low_memory = True
                self.proc.kill()
                return

    def stop(self) -> None:
        self._stop.set()
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def health(port: int) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    conn.request("GET", "/health")
    body = json.loads(conn.getresponse().read())
    conn.close()
    return body


def port_taken(port: int) -> bool:
    """Something already listens on `port`: a request there would measure someone else's server."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def claim_port(port: int) -> None:
    if port in PRODUCTION_PORTS:
        raise RuntimeError(f"port {port} is a production server's")
    if port_taken(port):
        raise RuntimeError(f"port {port} is already in use")


def split_extra(extra: str, env: dict) -> list[str]:
    """Move a spec's `KEY=VALUE` tokens into `env`; return the other tokens, the arguments."""
    args = []
    for token in extra.split():
        if re.fullmatch(r"[A-Z_][A-Z0-9_]*=.*", token):
            key, value = token.split("=", 1)
            env[key] = value
        else:
            args.append(token)
    return args


def run_rust(spec: str, pack: Path, port: int, prompts: list[dict], log: Path) -> tuple[list[dict], bool]:
    binary, _, extra = spec.partition("::")
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    args = split_extra(extra, env)
    claim_port(port)
    command = [binary, "serve", "--pack", str(pack), "--port", str(port), *args]
    server = Guarded(command, log, env=env)
    results = []
    try:
        started = time.time()
        while True:
            if server.proc.poll() is not None:
                raise RuntimeError(f"server exited with {server.proc.returncode}")
            if time.time() - started > 180:
                raise TimeoutError("server not ready")
            try:
                status = health(port).get("status")
                if status == "ok":
                    break
                if status == "error":
                    raise RuntimeError("engine failed to load")
            except (ConnectionError, OSError, json.JSONDecodeError):
                pass
            time.sleep(0.5)
        load_s = time.time() - started
        warm_up(port, prompts)
        for prompt, k in zip(prompts, prompt_keys(prompts)):
            try:
                run = request(port, unshared(prompt["messages"], k), prompt["max_tokens"],
                              prompt.get("sampling", "greedy"))
            except RuntimeError as error:  # a prompt this build refuses, such as one past its context
                results.append({"prompt": prompt["name"], "error": str(error)[:300]})
                continue
            run.update(prompt=prompt["name"], load_s=round(load_s, 1),
                       acceptance=health(port).get("engine", {}).get("last_acceptance_rate"))
            results.append(run)
    finally:
        server.stop()
    return results, server.low_memory


def read_env_file(env_file: Path, env: dict) -> None:
    for line in env_file.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()


def unshared(messages: list[dict], k: int) -> list[dict]:
    """`messages` opened by a line no other request of this server run shares, so a session
    cache cannot restore one request's prefix for another. The same `k` gives the same text
    every round, so outputs stay comparable across rounds."""
    first, *rest = messages
    return [{**first, "content": f"Request {k}.\n\n{first['content']}"}, *rest]


def warm_up(port: int, prompts: list[dict]) -> None:
    """Every timed prompt once, untimed, under a first line of its own. A sampled round compiles
    kernels a greedy one never runs, and Python's replay engine records a program for each
    prompt length it meets: a server that has been up for a while pays for neither."""
    for prompt in prompts:
        if "share" not in prompt:
            with contextlib.suppress(RuntimeError):  # refused: its timed run records why
                request(port, unshared(prompt["messages"], 0), prompt["max_tokens"],
                        prompt.get("sampling", "greedy"))


def prompt_keys(prompts: list[dict]) -> list[int]:
    """The `unshared` line of each prompt: its own, or that of the earlier prompt it names in
    `share` (a `-warm-hit` row and its cold twin)."""
    keys: list[int] = []
    by_name: dict[str, int] = {}
    for k, prompt in enumerate(prompts, start=1):
        key = by_name[prompt["share"]] if "share" in prompt else k
        by_name[prompt["name"]] = key
        keys.append(key)
    return keys


def run_python_server(spec: str, pack: Path, port: int, prompts: list[dict],
                      log: Path) -> tuple[list[dict], bool]:
    """Python's server, started from this checkout and measured with the Rust variants' client."""
    env_file, _, extra = spec.partition("::")
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    read_env_file(Path(env_file), env)
    args = split_extra(extra, env)
    python_path = os.environ.get("BENCH_PYTHON_PATH")  # e.g. a production overlay
    env["PYTHONPATH"] = python_path or str(REPO)
    claim_port(port)
    safe = ["-P"] if python_path else []  # keep the checkout off sys.path
    command = [sys.executable, *safe, "-m", "mtplx.server.openai", "--model", str(pack),
               "--host", "127.0.0.1", "--port", str(port), "--no-auth",
               "--ssd-session-cache", "off", *args]
    server = Guarded(command, log, env=env, cwd=REPO)
    results = []
    try:
        started = time.time()
        while True:
            if server.proc.poll() is not None:
                raise RuntimeError(f"python server exited with {server.proc.returncode}; see {log}")
            if time.time() - started > 900:
                raise TimeoutError("python server not ready")
            try:
                if health(port).get("ok") is True:  # it answers only once the model is loaded
                    break
            except (ConnectionError, OSError, json.JSONDecodeError, http.client.HTTPException):
                pass
            time.sleep(1)
        load_s = time.time() - started
        mode = health(port).get("generation_mode")
        warm_up(port, prompts)
        for prompt, k in zip(prompts, prompt_keys(prompts)):
            try:
                run = request(port, unshared(prompt["messages"], k), prompt["max_tokens"],
                              prompt.get("sampling", "greedy"))
            except RuntimeError as error:
                results.append({"prompt": prompt["name"], "error": str(error)[:300]})
                continue
            run.update(prompt=prompt["name"], load_s=round(load_s, 1), server_mode=mode)
            results.append(run)
    finally:
        server.stop()
    return results, server.low_memory


def run_python(env_file: Path, pack: Path, prompts_file: Path, log: Path) -> tuple[list[dict], bool]:
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    read_env_file(env_file, env)
    env["PYTHONPATH"] = str(REPO)
    command = [sys.executable, str(HERE / "bench_python_ar.py"), "--pack", str(pack),
               "--prompts", str(prompts_file)]
    child = Guarded(command, log, env=env, cwd=REPO, stdout=subprocess.PIPE, text=True)
    try:
        out, _ = child.proc.communicate(timeout=1200)
    finally:
        child.stop()
    if child.proc.returncode != 0 and not child.low_memory:
        raise RuntimeError(f"python arm exited with {child.proc.returncode}; see {log}")
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")], child.low_memory


def main() -> int:
    # A window stops this driver with SIGTERM, whose default skips every `finally`: the server a variant
    # had started stayed up with its model loaded after the window gave the lock back. Leave by raising
    # instead, so `server.stop()` runs.
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--bin", action="append", default=[],
                        help="label=path of mtplx-rs[::serve arguments], repeatable")
    parser.add_argument("--python", action="append", default=[],
                        help="label=environment file (stock.env, or empty for the default arm), repeatable")
    parser.add_argument("--python-server", action="append", default=[],
                        help="label=environment file[::server arguments]: Python's server, repeatable")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--short-tokens", type=int, default=512)
    parser.add_argument("--long-prompt-tokens", default="1500",
                        help="long prompt length in tokens, or a comma-separated sweep")
    parser.add_argument("--warm-repeat", action="store_true",
                        help="send each long prompt a second time, as <name>-warm")
    parser.add_argument("--warm-hit", action="store_true",
                        help="send each long prompt once more, as <name>-warm-hit, opened by its "
                             "cold twin's line so a session cache can restore it")
    parser.add_argument("--long-tokens", type=int, default=384)
    parser.add_argument("--sampling", choices=("greedy", "sampled", "both"), default="greedy",
                        help="greedy keeps today's table; sampled sends production's "
                             "1.0/0.95/20, which is the traffic the server actually sees and "
                             "the class the Rust lane did not draft for; both sends each "
                             "prompt twice, the second as a separate <name>-sampled column")
    parser.add_argument("--quiet-load", type=float, default=4.0)
    parser.add_argument("--quiet-gpu", type=int, default=10)
    parser.add_argument("--quiet-hold-s", type=float, default=120)
    parser.add_argument("--quiet-deadline-s", type=float, default=12 * 3600)
    parser.add_argument("--run-load", type=float, default=6.0, help="per-variant load ceiling")
    parser.add_argument("--mem-min", type=int, default=40)
    args = parser.parse_args()

    variants = [("rust", *item.split("=", 1)) for item in args.bin]
    variants += [("python", *item.split("=", 1)) for item in args.python]
    variants += [("python_server", *item.split("=", 1)) for item in args.python_server]
    if args.port in PRODUCTION_PORTS:
        parser.error(f"--port {args.port} is a production server's port")
    labels = [label for _, label, _ in variants]
    lengths = [int(n) for n in args.long_prompt_tokens.split(",")]
    prompts = [{"name": "short", "messages": [{"role": "user", "content": SHORT_PROMPT}],
                "max_tokens": args.short_tokens}]
    for n in lengths:
        name, lead = ("long", "") if len(lengths) == 1 else (f"long-{n}", f"Excerpt {n}.\n\n")
        messages = [{"role": "user", "content": lead + long_prompt(args.pack, n)}]
        prompts.append({"name": name, "messages": messages, "max_tokens": args.long_tokens})
        if args.warm_repeat:
            prompts.append({"name": name + "-warm", "messages": messages, "max_tokens": args.long_tokens})
        if args.warm_hit:
            prompts.append({"name": name + "-warm-hit", "messages": messages,
                            "max_tokens": args.long_tokens, "share": name})
    if args.sampling in ("sampled", "both"):
        greedy = list(prompts)
        prompts = [] if args.sampling == "sampled" else list(greedy)
        for prompt in greedy:
            # A sampled twin gets its own `unshared` line (no `share`), so no
            # session-cache restore can serve it off the greedy send's prefix.
            twin = dict(prompt)
            twin["name"] = (prompt["name"] if args.sampling == "sampled"
                            else prompt["name"] + "-sampled")
            twin["sampling"] = "sampled"
            twin.pop("share", None)
            prompts.append(twin)
    logs = args.out.with_suffix(".logs")
    logs.mkdir(parents=True, exist_ok=True)
    prompts_file = logs / "prompts.json"
    prompts_file.write_text(json.dumps(prompts))
    result = {
        "machine": platform.node(), "macos": platform.mac_ver()[0], "pack": args.pack.name,
        "variants": {label: {"kind": kind, "path": public_spec(path),
                             "sha256": hashlib.sha256(Path(path.partition("::")[0]).read_bytes()).hexdigest()[:16]}
                     for kind, label, path in variants},
        "settings": {k: v for k, v in vars(args).items()
                     if k not in ("bin", "python", "python_server", "pack", "out")},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs": [],
    }
    print(f"waiting for quiet (load <= {args.quiet_load}, gpu <= {args.quiet_gpu}%, "
          f"{args.quiet_hold_s:.0f} s held)", flush=True)
    try:
        result["quiet"] = wait_quiet(args.quiet_load, args.quiet_gpu, args.mem_min, args.quiet_hold_s,
                                     args.quiet_deadline_s)
    except TimeoutError as error:
        return not_quiet(error)
    print(f"quiet: {result['quiet']}", flush=True)
    for rnd in range(args.rounds):
        order = variants[rnd % len(variants):] + variants[: rnd % len(variants)]
        for kind, label, path in order:
            try:
                seen = wait_quiet(args.run_load, args.quiet_gpu, args.mem_min, 15, args.quiet_deadline_s)
            except TimeoutError as error:
                return not_quiet(error)
            log = logs / f"r{rnd}-{label}.log"
            try:
                if kind == "rust":
                    runs, low_memory = run_rust(path, args.pack, args.port, prompts, log)
                elif kind == "python_server":
                    runs, low_memory = run_python_server(path, args.pack, args.port, prompts, log)
                else:
                    runs, low_memory = run_python(Path(path), args.pack, prompts_file, log)
            except (RuntimeError, TimeoutError, OSError, KeyError, TypeError) as error:
                result.setdefault("errors", []).append({"round": rnd, "variant": label, "error": repr(error)})
                print(f"ERROR {label} round {rnd}: {error!r}", flush=True)
                runs, low_memory = [], False
            for run in runs:
                if "error" in run:
                    result.setdefault("errors", []).append({"round": rnd, "variant": label, **run})
                    print(f"ERROR {label} round {rnd} {run['prompt']}: {run['error']}", flush=True)
                    continue
                run.update(round=rnd, variant=label, before=seen, load1_after=round(load1(), 2))
                result["runs"].append(run)
                print(json.dumps(run), flush=True)
            args.out.write_text(json.dumps(result, indent=1))
            if low_memory:
                print("STOPPED: free memory fell under 5%", flush=True)
                return 3

    summary = {}
    for prompt in prompts:
        name = prompt["name"]
        rows = {}
        first_shas: set[str] = set()
        for label in labels:
            runs = [r for r in result["runs"] if r["variant"] == label and r["prompt"] == name]
            if not runs:
                continue
            median = statistics.median(r["decode_ms_per_token"] for r in runs)
            rows[label] = {
                "decode_ms_median": round(median, 3),
                "decode_ms_min": min(r["decode_ms_per_token"] for r in runs),
                "decode_ms_max": max(r["decode_ms_per_token"] for r in runs),
                "tok_s_median": round(1000 / median, 2),
                "ttft_s_median": statistics.median(r["ttft_s"] for r in runs),
                "prompt_tokens": sorted({r["prompt_tokens"] for r in runs}),
                "completion_tokens": sorted({r["completion_tokens"] for r in runs}),
            }
            shas = {r["text_sha"] for r in runs}
            if label == labels[0]:
                first_shas = shas
            if result["variants"][label]["kind"] == "rust":  # Python's text is formatted differently
                rows[label]["same_output_as_" + labels[0]] = shas == first_shas
            hits = [r["mtplx_stats"]["session_cache_hit"] for r in runs
                    if "session_cache_hit" in r.get("mtplx_stats", {})]
            if hits:
                rows[label]["cache_hits"] = f"{sum(bool(h) for h in hits)}/{len(hits)}"
            cached = {r["cached_tokens"] for r in runs if r.get("cached_tokens") is not None}
            if cached:
                rows[label]["cached_tokens"] = sorted(cached)
            accepted = [r["acceptance"] for r in runs if r.get("acceptance") is not None]
            if accepted:
                rows[label]["acceptance_median"] = round(statistics.median(accepted), 3)
        if not rows:
            # Every arm for this prompt errored, so there is no reference row. This used to raise
            # StopIteration out of `next(iter(rows))`, and the traceback -- rc 1, "rows=0" in the ledger --
            # buried the actual cause, which on 2026-12-20 was a server left bound to the port by a
            # SIGKILLed cell. Name the first error instead of the empty dict.
            why = [e for e in result.get("errors", []) if e.get("prompt") in (name, None)]
            message = f"{name}: no arm produced a usable row" + (f"; first error: {why[0]}" if why else "")
            result.setdefault("summary_errors", []).append(message)
            print(f"NO ROWS {message}", flush=True)
            continue
        base = rows[next(iter(rows))]["decode_ms_median"]
        for row in rows.values():
            row["speed_vs_" + next(iter(rows))] = f"{(base / row['decode_ms_median'] - 1) * 100:+.1f}%"
        rust_shas = {r["text_sha"] for r in result["runs"]
                     if r["prompt"] == name and result["variants"][r["variant"]]["kind"] == "rust"}
        # `len(empty set) == 1` is False, so a cell with no Rust arm at all used to record
        # rust_outputs_identical = false, which reads as "the port changed bits" rather than "unmeasured".
        rows["rust_outputs_identical"] = (len(rust_shas) == 1) if rust_shas else None
        summary[name] = rows
    result["summary"] = summary
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    # A cell that measured nothing must not exit 0: the window's ledger counts rows, but the driver's own
    # rc is what a caller outside this repo reads, and this returned success for a fully errored run.
    if not result["runs"] or len(summary) < len(prompts):
        print(f"CELL INCOMPLETE: {len(result['runs'])} runs landed, "
              f"{len(summary)}/{len(prompts)} prompts summarised", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
