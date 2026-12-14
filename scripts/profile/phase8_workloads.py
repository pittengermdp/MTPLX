"""Phase 8's fixed workload set against one or more `mtplx-rs serve` copies (the plan's
phase 8, step 1).

One model copy at a time, with `replay_window.py`'s gates and guard: before a unit,
production idle 10 minutes (`prod_watch.py`'s state file) and 60 s of a quiet machine
(GPU, memory level, no other model copy or benchmark, load at most `--max-load`); while a
unit runs, a new production event or under 25% free memory unloads the copy at once; a
request that ran above `--max-load` voids the unit, so it runs again in a later window.
The lock's owner file must name `--owner`. `--no-gate` (MP-M2, where the operator's
production pause is the gate) skips the lock and the idle gate: it writes a no-event state
file under `<out>/no-gate-state/` so every guard still reads a valid state file and keeps
its 25% free-memory check.

Each unit (`--unit LABEL=BINARY[::ARGS]`, repeatable; after `::`, `KEY=VALUE` tokens are
environment variables and the rest are serve arguments) starts its own server with
`MLX_ENABLE_TF32` removed and `MTPLX_WIRED_LIMIT_BYTES=1 MTPLX_GPU_KEEPALIVE=0` set, plus
the unit's own tokens, and sends, in order: a 32-token warm-up; for each length (default
128, 2048, 8192, 22528) one cold send of fresh text of that length and then the same text
again warm; one single stream prompt; one sampled request at production's sampling settings
(temperature 1.0, top_p 0.95, top_k 20); then 2, 3 and 4 concurrent streams (default), each
group's requests released together by a barrier. Every prompt is a disjoint slice of one
token stream cut from the repository's Python sources and docs, so no two requests of a
run share text and a cold send is content the process has never seen; every request opens
with its own line, so no session cache serves one from another. `--rounds` runs the set
again, odd rounds reversed; a `(round, unit, profile)` already `done` is skipped, so a
stopped run resumes. `--profile` wraps the server: `none` (default) `/usr/bin/time -l`,
`trace` samply plus a Metal System Trace over the unit, `dhat` nothing (dhat-heap.json
lands in the unit directory).

Output: `<out>/units.jsonl`, one row per unit (round, unit, profile, status, the gate
readings, ended), and one directory per unit, `<out>/r<round>-<unit>-<profile>/`, with
`requests.jsonl` (one row per request of a unit that finished), `server.log`,
`health.json`, `health_end.json` (the server's counters after the last request, MLX's peak
included), `server.pid`, and the profile's files (`time.txt`, `samply.json.gz` and
`metal.trace`, `dhat-heap.json`). `trace_split.py` reads a trace unit's directory.

    python scripts/profile/phase8_workloads.py --profile trace \
      --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed \
      --out /tmp/phase8 --state ~/.mtplx/prod-state --owner "$SESSION" \
      --unit "ar=rust/target/release/mtplx-rs" \
      --unit "mtp=rust/target/release/mtplx-rs::--mtp-depth 2"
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

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts/bench/replay"))
sys.path.insert(0, str(REPO / "scripts/bench/qwen4_port"))
from replay_window import LOCK, PRODUCTION_PORTS, Server, free_pct, gpu_util, health, listener_pid, request, wait_background_warmup, wait_window  # noqa: E402
from first_touch_probe import counters  # noqa: E402
from bench_port_fixes import LONG_QUESTION, SHORT_PROMPT, split_extra  # noqa: E402


def token_stream(pack: Path) -> tuple[Tokenizer, list[int]]:
    """The run's one token stream: the repository's Python sources, then its docs, encoded
    once. Slices of it are the requests' text, so no two requests of a run share text."""
    tokenizer = Tokenizer.from_file(str(pack / "tokenizer-compat" / "tokenizer.json"))
    text = ""
    for path in sorted(REPO.glob("mtplx/**/*.py")) + sorted(REPO.glob("docs/**/*.md")):
        text += path.read_text(errors="replace") + "\n\n"
        if len(text) > 6_000_000:
            break
    return tokenizer, tokenizer.encode(text).ids


def plan(label: str, rnd: int, start: int, tokenizer, ids: list[int], lengths: list[int],
         streams: list[int], tokens: int, stream_prompt_tokens: int,
         stream_tokens: int) -> list[dict]:
    """One unit's requests, in send order. `start` is the unit's first token offset; slices
    are taken from it in plan order (the length prompts first, then the stream prompts),
    and a `warm-` row repeats its `cold-` row's slice. Every request's text starts with
    its own opening line, so the warm repeat differs from its cold send in its first line
    only, and no session cache can restore one request from another."""
    items: list[dict] = []
    cursor = start

    def add(name: str, group: str, slc: list[int] | None, body: str, max_tokens: int,
            extra: dict | None = None) -> None:
        key = int(hashlib.sha256(f"{label}/{rnd}/{name}".encode()).hexdigest()[:8], 16)
        opening = f"Request {key}.\n\n"
        items.append({"name": name, "group": group, "slice": slc, "text": opening + body,
                      "opening": opening, "max_tokens": max_tokens, "extra": extra or {}})

    def take(n: int) -> list[int]:
        nonlocal cursor
        slc = [cursor, cursor + n]
        cursor += n
        return slc

    def slice_text(slc: list[int]) -> str:
        return tokenizer.decode(ids[slc[0]:slc[1]])

    add("warmup", "warmup", None, SHORT_PROMPT, 32)
    for n in lengths:
        slc = take(n)
        add(f"cold-{n}", "length", slc, slice_text(slc) + LONG_QUESTION, tokens)
        add(f"warm-{n}", "length", slc, slice_text(slc) + LONG_QUESTION, tokens)
    slc = take(stream_prompt_tokens)
    add("streams-1", "streams-1", slc, slice_text(slc), stream_tokens)
    slc = take(stream_prompt_tokens)
    add("sampled-1", "sampled", slc, slice_text(slc), stream_tokens,
        {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
    for s in streams:
        for i in range(s):
            slc = take(stream_prompt_tokens)
            add(f"streams-{s}-{i}", f"streams-{s}", slc, slice_text(slc), stream_tokens)
    return items


def mode_of(unit_args: list[str]) -> str:
    """The server's mode from its serve arguments: `mtp` for a non-zero `--mtp-depth`,
    `block` for a non-zero `--block-width`, else `ar`."""

    def value(flag: str) -> int:
        for i, token in enumerate(unit_args):
            text = None
            if token == flag and i + 1 < len(unit_args):
                text = unit_args[i + 1]
            elif token.startswith(flag + "="):
                text = token[len(flag) + 1:]
            if text is not None:
                try:
                    return int(text)
                except ValueError:
                    return 0
        return 0

    if value("--mtp-depth"):
        return "mtp"
    if value("--block-width"):
        return "block"
    return "ar"


def wait_ready(server: Server, port: int) -> None:
    """Poll /health once a second until it says ok, with a 900 s limit; a guard abort, a
    dead child or an engine whose load failed (the Rust server keeps serving /health with
    `engine.state` "failed") raises at once."""
    deadline = time.time() + 900
    while True:
        if server.abort:
            raise RuntimeError(server.abort)
        if server.proc.poll() is not None:
            raise RuntimeError(f"server exited with {server.proc.returncode}")
        if time.time() > deadline:
            raise TimeoutError("server not ready after 900 s")
        try:
            body = health(port)
            if body.get("status") == "ok":
                return
            engine = body.get("engine") or {}
            if engine.get("state") == "failed":
                raise RuntimeError(f"engine load failed: {engine.get('detail')}")
        except (ConnectionError, OSError, http.client.HTTPException, json.JSONDecodeError):
            pass
        time.sleep(1)


def run_request(label: str, rnd: int, mode: str, item: dict, port: int, pid: int) -> dict:
    """One request, with its own counters delta (the server's CPU time and the system's
    page-ins around it) and its readings after it."""
    gpu_before = gpu_util()
    before = counters(pid)
    run = request(port, item["text"], item["max_tokens"], item["extra"])
    after = counters(pid)
    acceptance = None
    if mode != "ar":
        acceptance = health(port).get("engine", {}).get("last_acceptance_rate")
    return {**run, "unit": label, "round": rnd, "prompt": item["name"], "group": item["group"],
            "mode": mode, "acceptance": acceptance,
            "load1": round(os.getloadavg()[0], 2), "free_pct_after": free_pct(),
            "gpu_before": gpu_before,
            **{k: round(after[k] - before[k], 3) for k in before}}


def run_group(label: str, rnd: int, mode: str, block: list[dict], port: int,
              pid: int) -> list[dict]:
    """A group's requests together: one thread each, all released by one barrier. The
    counters are read once around the whole group and the same delta goes on every row,
    with the group's window (`group_t0`/`group_t1`) and token rate."""
    gpu_before = gpu_util()
    before = counters(pid)
    results: list[dict | None] = [None] * len(block)
    errors: list[Exception | None] = [None] * len(block)
    barrier = threading.Barrier(len(block))

    def worker(slot: int) -> None:
        try:
            barrier.wait(timeout=60)
            item = block[slot]
            results[slot] = request(port, item["text"], item["max_tokens"], item["extra"])
        except Exception as error:  # carried to the main thread; a void reply is one
            errors[slot] = error

    threads = [threading.Thread(target=worker, args=(slot,), daemon=True)
               for slot in range(len(block))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for error in errors:
        if error is not None:
            raise error
    after = counters(pid)
    acceptance = None
    if mode != "ar":
        acceptance = health(port).get("engine", {}).get("last_acceptance_rate")
    t0 = min(r["t_sent"] for r in results)
    t1 = max(r["t_last"] for r in results)
    total = sum(r["completion_tokens"] for r in results)
    tok_s = round(total / (t1 - t0), 2) if t1 > t0 else None
    load1 = round(os.getloadavg()[0], 2)
    free_after = free_pct()
    delta = {k: round(after[k] - before[k], 3) for k in before}
    rows = []
    for slot, item in enumerate(block):
        rows.append({**results[slot], "unit": label, "round": rnd, "prompt": item["name"],
                     "group": item["group"], "mode": mode, "acceptance": acceptance,
                     "load1": load1, "free_pct_after": free_after, "gpu_before": gpu_before,
                     "group_t0": t0, "group_t1": t1, "group_tok_s": tok_s, **delta})
    return rows


def run_unit(label: str, binary: str, unit_args: list[str], unit_env: dict, rnd: int,
             items: list[dict], args: argparse.Namespace, mine: set[int], log) -> str:
    """Start the unit's server, run its requests and stop it in the profile's order.
    Returns the status: `done`, or `void: ` when a request raised, the guard aborted, or a
    row ran above `--max-load`. A done unit's rows go to its `requests.jsonl`; a void
    unit's are only in the log."""
    unit_dir = args.out / f"r{rnd}-{label}-{args.profile}"
    unit_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    env["MTPLX_WIRED_LIMIT_BYTES"] = "1"
    env["MTPLX_GPU_KEEPALIVE"] = "0"
    env.update(unit_env)  # the unit's own KEY=VALUE tokens may override the two above
    command = [binary, "serve", "--pack", str(args.pack), "--host", "127.0.0.1",
               "--port", str(args.port), *unit_args]
    if args.profile == "none":
        command = ["/usr/bin/time", "-l", "-o", str(unit_dir / "time.txt"), *command]
    elif args.profile == "trace":
        command = ["samply", "record", "--save-only", "--unstable-presymbolicate",
                   "--rate", "2000", "-o", str(unit_dir / "samply.json.gz"), "--", *command]
    # dhat: no prefix. It writes dhat-heap.json to the working directory when the server
    # exits after SIGINT, and the working directory is unit_dir.
    server = Server(command, env, unit_dir, unit_dir / "server.log", args.state)
    mine.add(server.proc.pid)
    mode = mode_of(unit_args)
    rows: list[dict] = []
    xctrace = None
    status = "done"
    try:
        wait_ready(server, args.port)
        log(f"{label} ready; background warm-up: {wait_background_warmup(args.port)}")
        server_pid = listener_pid(args.port) or server.proc.pid
        (unit_dir / "server.pid").write_text(str(server_pid))
        (unit_dir / "health.json").write_text(json.dumps(
            {"command": command, "env": unit_env, "health": health(args.port)}, indent=1,
            default=str))
        if args.profile == "trace":
            xctrace = subprocess.Popen(
                ["xcrun", "xctrace", "record", "--template", "Metal System Trace",
                 "--time-limit", "900s", "--output", str(unit_dir / "metal.trace"),
                 "--attach", str(server_pid)],
                stdout=(unit_dir / "xctrace.log").open("w"), stderr=subprocess.STDOUT)
            time.sleep(8)
        i = 0
        while i < len(items):
            if server.abort:
                raise RuntimeError(server.abort)
            block = [items[i]]
            # A `streams-<n>` group goes out together; every other group runs in order.
            if items[i]["group"].startswith("streams-"):
                while (i + len(block) < len(items)
                       and items[i + len(block)]["group"] == items[i]["group"]):
                    block.append(items[i + len(block)])
            i += len(block)
            if len(block) > 1:
                rows.extend(run_group(label, rnd, mode, block, args.port, server_pid))
            else:
                rows.append(run_request(label, rnd, mode, block[0], args.port, server_pid))
            for row in rows[-len(block):]:
                log(f"  {row['prompt']}: ttft {row['ttft_s']} s, "
                    f"{row['decode_ms_per_token']} ms/token, {row['completion_tokens']} tokens"
                    + (f", acceptance {row['acceptance']}"
                       if row["acceptance"] is not None else ""))
        # The server's own counters after the last request: MLX's peak (`engine.mlx_peak_bytes`)
        # is the unit's peak, where health.json above holds only the load's.
        (unit_dir / "health_end.json").write_text(json.dumps(health(args.port), indent=1,
                                                             default=str))
        if server.abort:
            raise RuntimeError(server.abort)
        high = max((r["load1"] for r in rows), default=0.0)
        if high > args.max_load:
            status = f"void: load {high} over {args.max_load}"
            log(f"{label} round {rnd} {status}")
    except (RuntimeError, TimeoutError, OSError, http.client.HTTPException) as error:
        time.sleep(3)  # the guard's poll is 2 s: let a trip that closed the stream report
        status = f"void: {server.abort or error}"
        log(f"{label} round {rnd} void: "
            f"{server.abort + ' | ' if server.abort else ''}{error}")
    finally:
        if xctrace is not None:
            xctrace.send_signal(signal.SIGINT)
            try:
                xctrace.wait(300)
            except subprocess.TimeoutExpired:
                xctrace.kill()
        # SIGINT to the server itself (the profiler's child, `/usr/bin/time`'s child under
        # `none`), so it exits cleanly; then its wrapper (`time`, samply) writes its file,
        # and server.stop below terminates the wrapper. Stopping only the wrapper would
        # orphan the server, still holding the port and the model.
        pid = listener_pid(args.port)
        if pid:
            os.kill(pid, signal.SIGINT)
        try:
            server.proc.wait(300)
        except subprocess.TimeoutExpired:
            pass
        server.stop(signal.SIGTERM)
        mine.discard(server.proc.pid)
    if status == "done":
        with (unit_dir / "requests.jsonl").open("a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", action="append", required=True,
                        metavar="LABEL=BINARY[::ARGS]",
                        help="repeatable: after ::, KEY=VALUE tokens are environment "
                             "variables and the rest are serve arguments")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--state", type=Path, help="prod_watch.py's state dir")
    parser.add_argument("--owner", help="text the lock's owner file must hold")
    parser.add_argument("--no-gate", action="store_true",
                        help="skip the lock and the production gate (MP-M2: the operator's "
                             "production pause is the gate); the 25%% memory guard still runs")
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--lengths", default="128,2048,8192,22528")
    parser.add_argument("--streams", default="2,3,4")
    parser.add_argument("--tokens", type=int, default=128,
                        help="max_tokens of every length request")
    parser.add_argument("--stream-prompt-tokens", type=int, default=128)
    parser.add_argument("--stream-tokens", type=int, default=128)
    parser.add_argument("--profile", choices=("none", "trace", "dhat"), default="none")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--max-load", type=float, default=8.0,
                        help="highest one-minute load average a unit may start or run at")
    parser.add_argument("--text-offset", type=int, default=0,
                        help="tokens into the text stream where the run starts")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan as JSON lines and start nothing")
    args = parser.parse_args()
    if not args.no_gate and (args.state is None or args.owner is None):
        parser.error("--state and --owner are required without --no-gate")
    if args.port in PRODUCTION_PORTS:
        parser.error("a production port")
    units = []
    for spec in args.unit:
        label, sep, rest = spec.partition("=")
        binary, _, extra = rest.partition("::")
        if not sep or not binary or not re.fullmatch(r"[a-z0-9_]+", label):
            parser.error(f"--unit {spec!r} is not LABEL=BINARY[::ARGS]")
        own: dict[str, str] = {}
        units.append({"label": label, "binary": binary, "own": own,
                      "args": split_extra(extra, own)})

    def int_list(text: str, flag: str) -> list[int]:
        try:
            return [int(n) for n in text.split(",")]
        except ValueError:
            parser.error(f"{flag} is comma-separated ints")

    lengths = int_list(args.lengths, "--lengths")
    streams = int_list(args.streams, "--streams")
    if any(not 1 <= s <= 8 for s in streams):
        parser.error("--streams values are 1-8")
    # One unit takes the next budget tokens: each length once (its warm repeat reuses the
    # slice) plus one stream prompt for the single stream, for the sampled request and for
    # every stream request.
    budget = sum(lengths) + args.stream_prompt_tokens * (sum(streams) + 2)
    tokenizer, ids = token_stream(args.pack)
    needed = args.text_offset + args.rounds * len(units) * budget
    if len(ids) < needed:
        raise SystemExit(f"text stream has {len(ids)} tokens, the plan needs {needed} "
                         f"({args.rounds} rounds x {len(units)} units x budget {budget}, "
                         f"starting at token {args.text_offset})")
    if args.dry_run:
        for rnd in range(args.rounds):
            order = units if rnd % 2 == 0 else units[::-1]
            for k, unit in enumerate(order):
                start = args.text_offset + (rnd * len(units) + k) * budget
                for item in plan(unit["label"], rnd, start, tokenizer, ids, lengths, streams,
                                 args.tokens, args.stream_prompt_tokens, args.stream_tokens):
                    print(json.dumps({"unit": unit["label"], "round": rnd, "name": item["name"],
                                      "group": item["group"], "slice": item["slice"],
                                      "max_tokens": item["max_tokens"],
                                      "extra": item["extra"],
                                      "opening": item["opening"]}), flush=True)
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    if args.no_gate:
        # MP-M2: the operator's production pause is the gate. Write a no-event state file
        # and point every Server at it, so replay_window's guard reads a valid state, sees
        # no production event and keeps its 25% free-memory check.
        args.state = args.out / "no-gate-state"
        args.state.mkdir(parents=True, exist_ok=True)
        now = time.time()
        (args.state / "prod-state.json").write_text(json.dumps(
            {"last_event": None, "last_event_kind": None, "watch_started": now,
             "updated": now}))
    ledger = args.out / "units.jsonl"
    done = set()
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            if row["status"] == "done":
                done.add((row["round"], row["unit"], row["profile"]))
    mine = {os.getpid()}

    def log(text: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)

    if args.no_gate:
        log("no gate: the operator's production pause is the gate")
    else:
        log(f"lock {LOCK} as {args.owner!r}, prod state {args.state}, pack {args.pack}")
    for rnd in range(args.rounds):
        order = units if rnd % 2 == 0 else units[::-1]
        for k, unit in enumerate(order):
            if (rnd, unit["label"], args.profile) in done:
                continue
            if args.no_gate:
                seen = {"no_gate": True, "load1": round(os.getloadavg()[0], 2),
                        "free_pct": free_pct()}
            else:
                seen = wait_window(args.state, args.owner, mine, log, args.max_load)
            log(f"start {unit['label']} round {rnd} {args.profile}: {seen}")
            start = args.text_offset + (rnd * len(units) + k) * budget
            items = plan(unit["label"], rnd, start, tokenizer, ids, lengths, streams,
                         args.tokens, args.stream_prompt_tokens, args.stream_tokens)
            status = run_unit(unit["label"], unit["binary"], unit["args"], unit["own"], rnd,
                              items, args, mine, log)
            with ledger.open("a") as fh:
                fh.write(json.dumps({"round": rnd, "unit": unit["label"],
                                     "profile": args.profile, "status": status, "gate": seen,
                                     "ended": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
            log(f"end {unit['label']} round {rnd} {args.profile}: {status}")
    log("all units done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())