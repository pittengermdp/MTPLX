#!/usr/bin/env python3
"""LUT4 step 5's token gate: the Optimized-Speed pack's parity prompts, past
both runtimes, in one MP-M5 window.

For each **arm** it starts Python's server, serves the parity prompts of
``cases.json``, stops it, then serves the same prompts with ``mtplx-rs serve``,
and records both sides' exact outputs in one JSON file. The arms are ``stock``
(no fusion, the arm ``stock.env`` selects), ``paired`` (gate and up in one
launch) and ``paired_h32`` (that plus the down rotation folded into the epilogue,
which is what production serves). Every arm names every lane explicitly for both
sides, because Python's fused gates are on unless explicitly falsy while this
port's are off unless explicitly truthy — leaving one unset would compare
Python's fused arm against the port's stock arm and report the mismatch as a
numerics failure. ``--arm`` selects a subset; the default runs all three, which
settles pairing and the fold in one window instead of two.

One model copy is resident at a time: each server runs to completion and stops
before the next starts, so three arms mean six pack loads.

It refuses to run unless ``MTPLX_LUT4_PACK`` names the pack and ``--port``
gives an explicit free port, and it never touches ports 8000 or 8003, where
production runs. It takes no lock under ``~/.mtplx/locks``: the window's lock is
the coordinator's, taken before the run as the README says.

The prompts are the parity cases the existing parity tooling decodes: the
``"model": true`` cases of ``cases.json`` (``reference.py --only-model-cases``
runs those). ``--case NAME`` runs any case by name instead.

``--dry-run`` runs every refusal check and prints the plan — the pack, the port,
the prompts, each arm's lane values, both servers' commands — without loading or
starting anything. A real run writes ``--out`` and, beside it, one
``.<arm>.<side>.log`` per server.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_CASES = HERE / "cases.json"
STOCK_ENV = HERE / "stock.env"
DEFAULT_PYTHON = (
    Path.home() / "Library/Application Support/MTPLX/runtime-venv/bin/python"
)
PRODUCTION_PORTS = (8000, 8003)  # MP-M2's and MP-M5's production servers: never ours
# The stock arm's three LUT4 lanes, as the plan names them; `stock.env` sets
# them (and the runtime's other lanes) to 0.
STOCK_ARM = (
    "MTPLX_FUSED_GATE_UP",
    "MTPLX_QWEN4_MOE_COALESCED",
    "MTPLX_PREFILL_MOE_FUSED_OUT_H32",
)

# The lane configurations one window can settle, in the order it should run them.
# Each names every lane in STOCK_ARM for BOTH sides, which is what makes the two
# sides comparable: Python's fused gates are on unless explicitly falsy, and this
# port's are off unless explicitly truthy, so an arm that left a lane unset would
# compare Python's fused arm against the port's stock arm and report the mismatch
# as a numerics failure.
#
#   stock        neither fusion; the arm this gate has always run, and the port's
#                default
#   paired       gate+up in one launch (PR #8), down rotation left standalone
#   paired_h32   both, which is what production serves today
#
# MTPLX_QWEN4_MOE_COALESCED stays 0 in every arm: the port does not implement it,
# so an arm that turned it on would only measure a known gap.
ARMS: dict[str, dict[str, str]] = {
    "stock": {key: "0" for key in STOCK_ARM},
    "paired": {
        "MTPLX_FUSED_GATE_UP": "1",
        "MTPLX_PREFILL_MOE_FUSED_OUT_H32": "0",
        "MTPLX_QWEN4_MOE_COALESCED": "0",
    },
    "paired_h32": {
        "MTPLX_FUSED_GATE_UP": "1",
        "MTPLX_PREFILL_MOE_FUSED_OUT_H32": "1",
        "MTPLX_QWEN4_MOE_COALESCED": "0",
    },
}
ARM_ORDER = ("stock", "paired", "paired_h32")


def refuse(message: str) -> None:
    """A refusal: say it, and exit as the refusals do."""
    print(f"refusing: {message}", file=sys.stderr)
    raise SystemExit(2)


def port_taken(port: int) -> bool:
    """Something already listens on `port`: a server there would be someone else's."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def port_free(port: int) -> bool:
    """Nothing listens on `port`, and we could bind it."""
    if port_taken(port):
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def read_env_file(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    return env


def arm_environment(base: dict[str, str], stock: dict[str, str], arm: str) -> dict[str, str]:
    """`stock.env` with one arm's lane values written over it.

    The arm's values win, so an arm naming a lane `1` reaches both sides as `1`
    whatever `stock.env` says about it.
    """
    env = {key: value for key, value in base.items() if key != "MLX_ENABLE_TF32"}
    env.update(stock)
    env.update(ARMS[arm])
    env["PYTHONPATH"] = str(REPO)
    return env


def health(port: int) -> dict[str, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/health")
        return json.loads(conn.getresponse().read())
    finally:
        conn.close()


def chat(port: int, model: str, messages: list[dict], max_tokens: int) -> dict[str, Any]:
    """One greedy chat completion: the exact text, the finish reason, the usage."""
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        payload = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {json.dumps(payload)[:300]}")
        choice = payload["choices"][0]
        return {
            "text": choice["message"].get("content"),
            "finish_reason": choice.get("finish_reason"),
            "usage": payload.get("usage"),
        }
    finally:
        conn.close()


def wait_ready(
    port: int, proc: subprocess.Popen, ready: Any, timeout: float, what: str
) -> float:
    """Wait until `ready` accepts the port's health, or fail; return the seconds."""
    started = time.time()
    while True:
        if proc.poll() is not None:
            raise RuntimeError(
                f"the {what} server exited with {proc.returncode}; see its log"
            )
        if time.time() - started > timeout:
            raise TimeoutError(f"the {what} server is not ready after {timeout:.0f} s")
        try:
            body = health(port)
        except (ConnectionError, OSError, json.JSONDecodeError, http.client.HTTPException):
            body = None
        if body is not None and ready(body):
            return time.time() - started
        time.sleep(1)


def stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)


def wait_port_free(port: int, timeout: float = 60.0) -> None:
    """The port the first server held, released before the second takes it."""
    deadline = time.time() + timeout
    while port_taken(port):
        if time.time() > deadline:
            raise TimeoutError(
                f"port {port} is still in use after the first server stopped"
            )
        time.sleep(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, required=True, help="where to write the JSON record"
    )
    parser.add_argument(
        "--port",
        type=int,
        required=True,
        help="the explicit port both servers take in turn; never 8000 or 8003",
    )
    parser.add_argument(
        "--cases", type=Path, default=DEFAULT_CASES, help="the case file (default: cases.json)"
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help='a case name to run (repeatable); default: the "model": true cases',
    )
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        help=f"a lane configuration to run, repeatable; default: all of {', '.join(ARM_ORDER)}",
    )
    parser.add_argument(
        "--generation-mode",
        choices=("ar", "mtp"),
        default="ar",
        help=(
            "the generation arm both servers must run. Python's server defaults to mtp and "
            "mtplx-rs serve defaults to one token at a time, so an unpinned gate compares "
            "speculative against AR and reports the arm difference as a numerics failure. "
            "block-drafter is not offered: it is a third arm on each side."
        ),
    )
    parser.add_argument(
        "--mtp-depth",
        type=int,
        default=0,
        help="with --generation-mode mtp, the draft depth both sides must use",
    )
    parser.add_argument("--max-tokens", type=int, default=128, help="greedy tokens per prompt")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON, help="the runtime venv's python")
    parser.add_argument(
        "--rust-bin", type=Path, help="the mtplx-rs binary; default: the first on PATH"
    )
    parser.add_argument(
        "--serve-timeout",
        type=float,
        default=1800.0,
        help="seconds to wait for each server to load the pack",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run every refusal check and print the plan; load and start nothing",
    )
    args = parser.parse_args(argv)

    # The refusals, in every mode, dry-run included.
    pack_value = os.environ.get("MTPLX_LUT4_PACK")
    if not pack_value:
        refuse("MTPLX_LUT4_PACK is unset: it names the Optimized-Speed pack the gate runs on")
    pack = Path(pack_value)
    if not pack.is_dir():
        refuse(f"MTPLX_LUT4_PACK={pack} is not a directory")
    for needed in ("config.json", "model.safetensors.index.json", "mtp.safetensors"):
        if not (pack / needed).is_file():
            refuse(f"{pack} has no {needed}")
    if args.port in PRODUCTION_PORTS:
        refuse(f"port {args.port} is a production server's; the gate never touches 8000 or 8003")
    if not 1024 <= args.port <= 65535:
        refuse(f"port {args.port} is outside 1024-65535")
    if not port_free(args.port):
        refuse(f"port {args.port} is not free")
    if args.generation_mode == "mtp" and args.mtp_depth <= 0:
        refuse("--generation-mode mtp needs --mtp-depth greater than 0")
    if args.generation_mode == "ar" and args.mtp_depth != 0:
        refuse("--generation-mode ar means no drafting: drop --mtp-depth")
    arms = list(args.arm) or list(ARM_ORDER)
    for name in arms:
        if name not in ARMS:
            refuse(f"--arm {name}: known arms are {', '.join(ARM_ORDER)}")
    if len(arms) != len(set(arms)):
        refuse("--arm given twice for one name")
    if not args.cases.is_file():
        refuse(f"{args.cases} does not exist")
    document = json.loads(args.cases.read_text())
    cases = document.get("cases") or []
    known = {case["name"]: case for case in cases}
    if args.case:
        for name in args.case:
            if name not in known:
                refuse(f"--case {name}: {args.cases} has no such case")
        prompts = [known[name] for name in args.case]
    else:
        prompts = [case for case in cases if case.get("model")]
    if not prompts:
        refuse(f"{args.cases} holds no case to run (name one with --case, or mark one \"model\": true)")

    # The stock arm's environment, as the plan names it; MLX_ENABLE_TF32 out of
    # both sides' way, as the parity README requires.
    if not STOCK_ENV.is_file():
        refuse(f"{STOCK_ENV} does not exist")
    stock = read_env_file(STOCK_ENV)
    for key in STOCK_ARM:
        if stock.get(key) != "0":
            refuse(f"{STOCK_ENV} does not set {key}=0: the gate needs the stock arm")

    python_command = [
        str(args.python),
        "-m",
        "mtplx.server.openai",
        "--model",
        str(pack),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--no-auth",
        "--ssd-session-cache",
        "off",
        "--generation-mode",
        args.generation_mode,
    ]
    if args.generation_mode == "mtp":
        python_command += ["--depth", str(args.mtp_depth)]
    rust_bin = args.rust_bin or shutil.which("mtplx-rs")
    # A dry run is the plan's review, which comes before the window's build:
    # missing tools warn there, and refuse a real run.
    missing = []
    if not args.python.is_file():
        missing.append(f"--python {args.python} does not exist")
    if not rust_bin:
        missing.append(
            "no mtplx-rs on PATH: pass --rust-bin with the binary built for this window"
        )
    elif not Path(rust_bin).is_file():
        missing.append(f"--rust-bin {rust_bin} does not exist")
    if missing:
        if args.dry_run:
            for line in missing:
                print(f"warning: {line}", file=sys.stderr)
        else:
            for line in missing:
                refuse(line)
    rust_command = [
        str(rust_bin) if rust_bin else "mtplx-rs",
        "serve",
        "--pack",
        str(pack),
        "--port",
        str(args.port),
        # Every request prefills cold and nothing is written to the shared
        # bank: the gate's tokens are the one-token path's.
        "--no-session-bank",
        # The depth is named explicitly even at 0, so the record shows the arm was
        # asked for rather than left to chance. `--block-width` is deliberately
        # absent: clap treats its mere presence as a conflict with `--mtp-depth`,
        # even at 0, so passing both fails the launch. Its default is 0, and the
        # health check below is what proves no drafter engaged.
        "--mtp-depth",
        str(args.mtp_depth),
    ]

    plan = {
        "pack": str(pack),
        "port": args.port,
        "max_tokens": args.max_tokens,
        "prompts": [
            {"name": prompt["name"], "messages": prompt["messages"]} for prompt in prompts
        ],
        "python": python_command,
        "rust": rust_command,
        "arms": {name: {key: ARMS[name][key] for key in STOCK_ARM} for name in arms},
        "generation_mode": args.generation_mode,
        "mtp_depth": args.mtp_depth,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=1))
        print("dry run: nothing loaded, no server started", file=sys.stderr)
        return 0

    # One copy resident at a time, and one arm at a time: for each arm, Python to
    # completion and stopped, then Rust. Three arms means six pack loads, which is
    # the price of settling pairing and the fold in a single window instead of
    # waiting for two.
    rows: list[dict[str, Any]] = []
    reported_modes: dict[str, dict[str, str]] = {}
    for arm in arms:
        env = arm_environment(dict(os.environ), stock, arm)
        answers: dict[str, dict[str, Any]] = {}
        modes: dict[str, str] = {}
        reported_modes[arm] = modes
        for side, command, ready, cwd in (
            ("python", python_command, lambda body: body.get("ok") is True, REPO),
            ("rust", rust_command, lambda body: body.get("status") == "ok", None),
        ):
            log_path = args.out.with_name(f"{args.out.name}.{arm}.{side}.log")
            with log_path.open("w") as log:
                proc = subprocess.Popen(
                    command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                try:
                    load_s = wait_ready(args.port, proc, ready, args.serve_timeout, f"{arm}/{side}")
                    # The arm is what the whole record is only worth if both sides
                    # actually ran it, so ask each server rather than trusting the
                    # flags: Python reports `generation_mode` on /health, and so
                    # does mtplx-rs serve. An unpinned gate compared Python's
                    # speculative default against the port's one-token default and
                    # scored the difference as a numerics failure.
                    try:
                        reported = health(args.port).get("generation_mode")
                    except (ConnectionError, OSError, ValueError, http.client.HTTPException) as exc:
                        refuse(f"the {side} server is ready but its health has no generation_mode: {exc}")
                    if reported != args.generation_mode:
                        refuse(
                            f"the {side} server reports generation_mode={reported!r}, not the "
                            f"pinned {args.generation_mode!r}: the two sides would not be comparable"
                        )
                    modes[side] = reported
                    print(
                        f"[{arm}] the {side} server is ready in {load_s:.0f} s, "
                        f"generation_mode={reported} (log: {log_path})",
                        file=sys.stderr,
                    )
                    for prompt in prompts:
                        answer = chat(args.port, pack.name, prompt["messages"], args.max_tokens)
                        row = answers.setdefault(
                            prompt["name"],
                            {"name": prompt["name"], "messages": prompt["messages"]},
                        )
                        row[side] = answer
                        print(
                            f"[{arm}] {prompt['name']}: the {side} side answered",
                            file=sys.stderr,
                        )
                finally:
                    stop(proc)
            wait_port_free(args.port)

        for prompt in prompts:
            row = answers[prompt["name"]]
            row["arm"] = arm
            row["lanes"] = {key: ARMS[arm][key] for key in STOCK_ARM}
            row["generation_mode"] = args.generation_mode
            row["identical"] = (
                row["python"]["text"] == row["rust"]["text"]
                and row["python"]["finish_reason"] == row["rust"]["finish_reason"]
            )
            rows.append(row)

    per_arm = {
        name: {
            "prompts": sum(1 for row in rows if row["arm"] == name),
            "identical": sum(1 for row in rows if row["arm"] == name and row["identical"]),
        }
        for name in arms
    }
    record = {
        "pack": str(pack),
        "pack_name": pack.name,
        "port": args.port,
        "max_tokens": args.max_tokens,
        "arms_run": arms,
        "arm_environments": {name: {key: ARMS[name][key] for key in STOCK_ARM} for name in arms},
        "generation_mode": args.generation_mode,
        "mtp_depth": args.mtp_depth,
        "generation_mode_reported": reported_modes,
        "results": rows,
        "summary": {
            "prompts": len(rows),
            "identical": sum(1 for row in rows if row["identical"]),
            "per_arm": per_arm,
        },
    }
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    for name in arms:
        print(
            f"[{name}] {per_arm[name]['identical']} of {per_arm[name]['prompts']} prompts "
            "gave the same output on both sides"
        )
    print(
        f"overall {record['summary']['identical']} of {len(rows)} arm-prompt pairs agree; "
        f"recorded in {args.out}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, TimeoutError, OSError) as error:
        print(f"the gate failed: {error}", file=sys.stderr)
        raise SystemExit(1)