#!/usr/bin/env python3
"""Production-matching answer oracle for the Rust port.

Runs greedy requests on the live-3.0-equivalent Python arms (the overlay with
the production operator exports, generation mode MTP/block for the block cases
and target-only AR for the AR case) and on ``mtplx-rs serve --profile turbo``,
then compares the exact served answers. Any missing case, differing prompt
token count, differing completion token count or differing text is a failure:
the oracle never treats an uncompared case as a pass.

Cases (the production answer-parity set):

* ``ocean``          - block-drafter greedy sentence about the sea
* ``arithmetic``     - a short numeric answer
* ``autumn``         - the 35-token prompt that used to diverge after "revealing"
* ``long_repeat_3523`` - the 3,523-token repeated prompt (wide prefill / QSA)
* ``ar_ocean``       - target-only AR ("the horizon" vs "the edge of sight")

Usage (from the worktree root; takes /tmp/mtplx-heavy.lock and never touches
the live production port 8003):

    python3 rust/tools/parity/production_oracle.py --both \\
        --out rust/tools/parity/results/production-oracle-$(date +%Y%m%d).json \\
        --record-baseline rust/tools/parity/production-oracle-expected.json

    # Rust only, against the recorded Python production answers
    python3 rust/tools/parity/production_oracle.py --rust-only \\
        --baseline rust/tools/parity/production-oracle-expected.json

Exit code 0: every selected case identical on every compared arm.
Exit code 1: a divergence (details in the output JSON).
Exit code 2: an arm could not start or the lock was not acquired.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

HOME = os.path.expanduser("~")
PACK = os.environ.get(
    "MTPLX_ORACLE_PACK",
    f"{HOME}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed",
)
MODEL_ID = "qwen4-35b-a3b-optimized-speed"
PYTHON = f"{HOME}/Library/Application Support/MTPLX/runtime-venv/bin/python"
DEFAULT_RUST_BIN = os.environ.get(
    "MTPLX_ORACLE_RUST_BIN", f"{HOME}/.cargo-target-beat/release/mtplx-rs"
)
PY_PORT = 18301
RS_PORT = 18302
LOCK_PATH = "/tmp/mtplx-heavy.lock"
LIVE_PORT = "8003"

# Production's seven operator exports (the served Python process's env).
PRODUCTION_OPERATOR_ENV = {
    "PYTHONPATH": f"{HOME}/.mtplx/overlay-hol/pkg",
    "MTPLX_ATTENTION_QUANT": "auto",
    "MTPLX_COMPUTE_MODE": "lossless",
    "MTPLX_FAN_MODE": "smart",
    "MTPLX_PAGED_KV_QUANT": "off",
    "MTPLX_PLE_GPU": "0",
    "MTPLX_SPECULATION_MODE": "auto",
    "MTPLX_VLLM_METAL_PAGED_KV_QUANT": "off",
}

CASES = [
    {
        "name": "ocean",
        "arm": "block",
        "prompt": "Write one sentence about the ocean.",
        "max_tokens": 48,
    },
    {
        "name": "arithmetic",
        "arm": "block",
        "prompt": "What is 17 * 23? Answer with the number only.",
        "max_tokens": 16,
    },
    {
        "name": "autumn",
        "arm": "block",
        "prompt": "Explain in one sentence why leaves change color in autumn.",
        "max_tokens": 48,
    },
    {
        "name": "long_repeat_3523",
        "arm": "block",
        "prompt": ("The ocean is deep and old. " * 500).strip(),
        "max_tokens": 24,
    },
    {
        "name": "ar_ocean",
        "arm": "ar",
        "prompt": "Write one sentence about the ocean.",
        "max_tokens": 48,
    },
]

WARMUPS = [
    ("hello", "Say hello.", 8),
    ("two", "What is 2 + 2?", 8),
]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MTPLX_")}
    env.update(PRODUCTION_OPERATOR_ENV)
    return env


def python_args(port: int, mode: str) -> list[str]:
    """The served production line (the launchd plist's resolved arguments)."""
    return [
        PYTHON,
        "-P",
        "-m",
        "mtplx.server.openai",
        "--model",
        PACK,
        "--backend-id",
        "native_mtp",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--depth",
        "2",
        "--generation-mode",
        "mtp" if mode == "block" else "ar",
        "--speculation",
        "auto" if mode == "block" else "off",
        "--profile",
        "turbo",
        "--reasoning-mode",
        "auto",
        "--preserve-thinking",
        "auto",
        "--verify-strategy",
        "batched",
        "--verify-core",
        "linear-gdn-from-conv-tape",
        "--draft-lm-head-bits",
        "4",
        "--draft-lm-head-group-size",
        "64",
        "--draft-lm-head-mode",
        "affine",
        "--rate-limit",
        "0",
        "--stream-interval",
        "1",
        "--scheduler-mode",
        "serial",
        "--batching-preset",
        "latency",
        "--mtp-batch-numerics",
        "throughput",
        "--warmup-tokens",
        "16",
        "--model-id",
        MODEL_ID,
        "--paged-kv-quantization",
        "off",
        "--fan-mode",
        "smart",
        "--retrieval-max-resident",
        "2",
        "--context-window",
        "262144",
        "--ssd-session-cache",
        "off",
        "--ssd-session-cache-max-size",
        "auto",
        "--ssd-session-cache-min-prefix-tokens",
        "512",
        "--draft-temperature",
        "1.0",
        "--draft-top-p",
        "0.95",
        "--draft-top-k",
        "20",
        "--draft-sampler-source",
        "default",
        "--tool-prompt-mode",
        "hybrid",
        "--chat-template-profile",
        "tokenizer",
        "--temperature",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--reasoning-parser",
        "qwen4",
        "--reasoning-effort",
        "high",
        "--no-telemetry-file",
    ]


def rust_args(binary: str, port: int, mode: str) -> list[str]:
    return [
        binary,
        "serve",
        "--pack",
        PACK,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-id",
        MODEL_ID,
        "--mtp-depth",
        "2",
        "--block-width",
        "8",
        "--generation-mode",
        "block-drafter" if mode == "block" else "ar",
        "--profile",
        "turbo",
        "--reasoning-mode",
        "auto",
        "--preserve-thinking",
        "auto",
        "--verify-strategy",
        "batched",
        "--verify-core",
        "linear-gdn-from-conv-tape",
        "--draft-lm-head-bits",
        "4",
        "--draft-lm-head-group-size",
        "64",
        "--draft-lm-head-mode",
        "affine",
        "--rate-limit",
        "0",
        "--stream-interval",
        "1",
        "--scheduler-mode",
        "serial",
        "--batching-preset",
        "latency",
        "--mtp-batch-numerics",
        "throughput",
        "--warmup-tokens",
        "16",
        "--paged-kv-quantization",
        "off",
        "--fan-mode",
        "smart",
        "--retrieval-max-resident",
        "2",
        "--context-window",
        "262144",
        "--ssd-session-cache",
        "off",
        "--tool-prompt-mode",
        "hybrid",
        "--chat-template-profile",
        "tokenizer",
        "--temperature",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--reasoning-parser",
        "qwen4",
        "--reasoning-effort",
        "high",
        "--draft-temperature",
        "1.0",
        "--draft-top-p",
        "0.95",
        "--draft-top-k",
        "20",
        "--draft-sampler-source",
        "default",
        "--no-telemetry-file",
    ]


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def http_json(base: str, path: str, body: dict | None = None, timeout: float = 900.0):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8", "replace")
        return response.status, json.loads(raw), time.monotonic() - started


def try_health(base: str, timeout: float = 5.0):
    try:
        status, body, _ = http_json(base, "/health", timeout=timeout)
        return status, body
    except Exception as error:  # noqa: BLE001
        return None, {"error": repr(error)}


def wait_idle(base: str, limit: float = 180.0) -> bool:
    deadline = time.time() + limit
    while time.time() < deadline:
        status, health = try_health(base)
        if status == 200 and health.get("active_requests", 1) == 0:
            return True
        time.sleep(0.2)
    return False


def wait_ready(server: str, base: str, proc: subprocess.Popen, timeout: float = 420.0):
    started = time.monotonic()
    last = {}
    while time.monotonic() - started < timeout:
        if proc.poll() is not None:
            return False, {"error": f"server exited early with {proc.returncode}"}
        status, health = try_health(base, timeout=3.0)
        if status == 200 and health.get("ok"):
            last = health
            if server == "rust":
                if health.get("engine", {}).get("state") == "ready":
                    return True, health
            else:
                warmup = (health.get("startup") or {}).get("warmup") or {}
                background = warmup.get("background") or {}
                state = background.get("state")
                if warmup.get("ran") and state in (None, "done", "failed"):
                    time.sleep(0.5)
                    return True, health
        time.sleep(0.5)
    return False, last


def stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def health_digest(health: dict) -> dict:
    """Trim health to the fields the oracle record and report need."""
    engine = health.get("engine") or {}
    profile = health.get("profile") or {}
    return {
        "model": health.get("model"),
        "generation_mode": health.get("generation_mode"),
        "depth": health.get("depth"),
        "profile": profile.get("name") if isinstance(profile, dict) else profile,
        "runtime_mode": health.get("runtime_mode"),
        "native_engine_active": health.get("native_engine_active"),
        "load_time_s": health.get("load_time_s"),
        "engine": {
            k: engine.get(k)
            for k in (
                "state",
                "load_seconds",
                "mtp_depth",
                "block_width",
                "generation_mode",
            )
            if k in engine
        },
        "profile_env": {
            k: v
            for k, v in (health.get("profile_env") or {}).items()
            if isinstance(v, dict) and v.get("observed")
        },
    }


def summarize(status: int, response: dict, elapsed: float) -> dict:
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    return {
        "status": status,
        "elapsed_s": round(elapsed, 3),
        "content": content,
        "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "finish_reason": choice.get("finish_reason"),
        "usage": response.get("usage"),
        "timings": response.get("timings"),
    }


def run_server(
    server: str,
    binary: str,
    out_dir: Path,
    cases: list[dict],
    dry_run: bool = False,
) -> tuple[dict, bool]:
    """Run the block and AR arms for one engine; return (record, ok)."""
    record: dict = {"server": server, "arms": {}, "ok": True}
    modes = ["block"] if not any(c["arm"] == "ar" for c in cases) else (
        ["block", "ar"] if any(c["arm"] == "block" for c in cases) else ["ar"]
    )
    for mode in modes:
        port = PY_PORT if server == "python" else RS_PORT
        base = f"http://127.0.0.1:{port}"
        if not port_free(port):
            record["arms"][mode] = {"ready": False, "error": f"port {port} busy before start"}
            record["ok"] = False
            continue
        if dry_run:
            cmd = python_args(port, mode) if server == "python" else rust_args(binary, port, mode)
            record["arms"][mode] = {"dry_run": True, "cmd": cmd}
            continue
        args = python_args(port, mode) if server == "python" else rust_args(binary, port, mode)
        env = clean_env()
        log_path = out_dir / f"oracle-{server}-{mode}.log"
        arm: dict = {"cmd": args, "log_path": str(log_path), "cases": {}}
        record["arms"][mode] = arm
        proc = None
        try:
            with open(log_path, "w") as log_file:
                proc = subprocess.Popen(
                    args,
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                started = time.monotonic()
                ready, health = wait_ready(server, base, proc)
                arm["ready"] = ready
                arm["ready_seconds"] = round(time.monotonic() - started, 2)
                if not ready:
                    arm["ready_error"] = health
                    try:
                        arm["log_tail"] = log_path.read_text()[-3000:]
                    except OSError:
                        pass
                    record["ok"] = False
                    log(f"{server}/{mode} NOT READY: {str(health)[:300]}")
                    continue
                arm["health_before"] = health_digest(health)
                log(f"{server}/{mode} ready in {arm['ready_seconds']}s")
                for warm_name, warm_prompt, warm_max in WARMUPS:
                    body = {
                        "model": MODEL_ID,
                        "messages": [{"role": "user", "content": warm_prompt}],
                        "max_tokens": warm_max,
                        "temperature": 0,
                        "enable_thinking": False,
                        "stream": False,
                    }
                    wait_idle(base)
                    status, response, elapsed = http_json(base, "/v1/chat/completions", body)
                    arm.setdefault("warmups", {})[warm_name] = {
                        "status": status,
                        "content": summarize(status, response, elapsed)["content"],
                    }
                for case in cases:
                    if case["arm"] != mode:
                        continue
                    body = {
                        "model": MODEL_ID,
                        "messages": [{"role": "user", "content": case["prompt"]}],
                        "max_tokens": case["max_tokens"],
                        "temperature": 0,
                        "enable_thinking": False,
                        "stream": False,
                    }
                    wait_idle(base)
                    status, response, elapsed = http_json(base, "/v1/chat/completions", body)
                    summary = summarize(status, response, elapsed)
                    arm["cases"][case["name"]] = summary
                    log(
                        f"{server}/{mode} {case['name']}: status={status} "
                        f"tokens={(summary['usage'] or {}).get('completion_tokens')} "
                        f"finish={summary['finish_reason']} {summary['content'][:90]!r}"
                    )
                _, health_after = try_health(base, timeout=10.0)
                arm["health_after"] = health_digest(health_after)
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            arm["error"] = repr(error)
            record["ok"] = False
        finally:
            stop_process(proc)
            for _ in range(30):
                if port_free(port):
                    break
                time.sleep(0.5)
            arm["port_free_after"] = port_free(port)
    return record, record["ok"]


def first_difference(a: str, b: str) -> dict:
    limit = min(len(a), len(b))
    index = next((i for i in range(limit) if a[i] != b[i]), None)
    if index is None:
        index = limit
    return {
        "char_index": index,
        "left": a[max(0, index - 40): index + 80],
        "right": b[max(0, index - 40): index + 80],
    }


def compare(expected: dict, actual: dict, label: str) -> list[dict]:
    """Compare one engine's case map against expected; return divergence rows."""
    problems: list[dict] = []
    for name, want in expected.items():
        got = actual.get(name)
        if got is None:
            problems.append({"case": name, "kind": "missing", "against": label})
            continue
        for field in ("content", "finish_reason"):
            if want.get(field) != got.get(field):
                row = {
                    "case": name,
                    "kind": f"{field}_differs",
                    "against": label,
                    "expected": want.get(field),
                    "got": got.get(field),
                }
                if field == "content":
                    row["difference"] = first_difference(
                        want.get(field) or "", got.get(field) or ""
                    )
                problems.append(row)
        # Usage containers differ in detail between the two servers; what must
        # match is the prompt and completion token counts.
        want_usage = want.get("usage") or {}
        got_usage = got.get("usage") or {}
        for token_field in ("prompt_tokens", "completion_tokens"):
            if want_usage.get(token_field) != got_usage.get(token_field):
                problems.append(
                    {
                        "case": name,
                        "kind": f"{token_field}_differs",
                        "against": label,
                        "expected": want_usage.get(token_field),
                        "got": got_usage.get(token_field),
                    }
                )
    for name in actual:
        if name not in expected:
            problems.append({"case": name, "kind": "unexpected", "against": label})
    return problems


def case_map(record: dict) -> dict:
    out: dict = {}
    for arm in record.get("arms", {}).values():
        for name, summary in (arm.get("cases") or {}).items():
            out[name] = summary
    return out


def baseline_from(record: dict) -> dict:
    out = {}
    for name, summary in case_map(record).items():
        out[name] = {
            "content": summary["content"],
            "content_sha256": summary["content_sha256"],
            "finish_reason": summary["finish_reason"],
            "usage": summary["usage"],
        }
    return out


def main() -> int:
    global PACK
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", default=PACK)
    parser.add_argument("--rust-bin", default=DEFAULT_RUST_BIN)
    parser.add_argument("--out", default="")
    parser.add_argument("--out-dir", default="/tmp/mtplx-production-oracle")
    parser.add_argument("--baseline", default="", help="recorded Python baseline JSON")
    parser.add_argument("--record-baseline", default="", help="write a baseline JSON here")
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--rust-only", action="store_true")
    parser.add_argument("--both", action="store_true")
    parser.add_argument("--cases", default="", help="comma-separated case names")
    parser.add_argument("--lock-timeout", type=float, default=300.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not (args.python_only or args.rust_only or args.both):
        args.both = True
    if args.python_only and args.rust_only:
        parser.error("choose one of --python-only, --rust-only, --both")
    if args.rust_only and not args.baseline and not args.dry_run:
        parser.error("--rust-only needs --baseline (recorded Python production answers)")
    PACK = args.pack
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    only = {name.strip() for name in args.cases.split(",") if name.strip()}
    cases = [c for c in CASES if not only or c["name"] in only]
    if not cases:
        parser.error("no cases selected")

    lock = None
    if not args.dry_run:
        log(f"waiting for {LOCK_PATH} (up to {args.lock_timeout}s)")
        lock = open(LOCK_PATH, "a+")
        deadline = time.monotonic() + args.lock_timeout
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    log(f"heavy lock still busy after {args.lock_timeout}s; not running")
                    return 2
                time.sleep(2.0)
        log("heavy lock acquired")

    python_record, python_ok = {}, False
    rust_record, rust_ok = {}, False
    try:
        if args.python_only or args.both:
            python_record, python_ok = run_server(
                "python", args.rust_bin, out_dir, cases, dry_run=args.dry_run
            )
            python_map = case_map(python_record)
            if args.python_only:
                if args.record_baseline and python_map:
                    baseline = {
                        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "explanation": "Python live-3.0-equivalent arms (overlay + production exports)",
                        "pack": PACK,
                        "model_id": MODEL_ID,
                        "cases": baseline_from(python_record),
                    }
                    Path(args.record_baseline).write_text(json.dumps(baseline, indent=1) + "\n")
                    log(f"wrote baseline {args.record_baseline}")
                for arm in python_record.get("arms", {}).values():
                    if arm.get("dry_run"):
                        print(json.dumps(arm["cmd"]))
                    for name, summary in (arm.get("cases") or {}).items():
                        print(
                            f"{name:18s} py={summary['usage'].get('completion_tokens') if summary.get('usage') else '?'}tok "
                            f"{summary['content']!r}"
                        )
                log(f"python ok: {python_ok}")
                return 0 if python_ok else 2
        if args.rust_only or args.both:
            rust_record, rust_ok = run_server(
                "rust", args.rust_bin, out_dir, cases, dry_run=args.dry_run
            )
            if args.dry_run:
                for arm in rust_record.get("arms", {}).values():
                    if arm.get("dry_run"):
                        print(json.dumps(arm["cmd"]))
                return 0
    finally:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_UN)
            log("heavy lock released")

    python_map = case_map(python_record)
    if args.record_baseline and python_map:
        baseline = {
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "explanation": "Python live-3.0-equivalent arms (overlay + production exports)",
            "pack": PACK,
            "model_id": MODEL_ID,
            "cases": baseline_from(python_record),
        }
        Path(args.record_baseline).write_text(json.dumps(baseline, indent=1) + "\n")
        log(f"wrote baseline {args.record_baseline}")

    rust_map = case_map(rust_record)
    recorded = json.loads(Path(args.baseline).read_text()) if args.baseline and Path(args.baseline).exists() else None
    if args.baseline and recorded is None and not args.dry_run:
        log(f"baseline {args.baseline} not found")
        return 2

    problems: list[dict] = []
    if args.both and python_map and rust_map:
        problems += compare(python_map, rust_map, "live python")
    if recorded is not None:
        problems += compare(recorded.get("cases", {}), rust_map, f"baseline {args.baseline}")
    if args.both and recorded is not None and python_map:
        problems += compare(recorded.get("cases", {}), python_map, "live python vs recorded baseline")
    if args.python_only and recorded is not None and python_map:
        problems += compare(recorded.get("cases", {}), python_map, "live python vs recorded baseline")

    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": python_record,
        "rust": rust_record,
        "baseline": args.baseline or None,
        "problems": problems,
        "passed": bool(python_ok or args.rust_only) and bool(rust_ok or args.python_only) and not problems,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
        log(f"wrote {args.out}")
    else:
        (out_dir / "result.json").write_text(json.dumps(result, indent=1) + "\n")
        log(f"wrote {out_dir / 'result.json'}")

    # Human table
    names = [c["name"] for c in cases]
    for name in names:
        py = py_summary = python_map.get(name)
        rs = rust_map.get(name)
        line = f"{name:18s}"
        if py_summary is not None:
            line += f" py={py_summary['usage'].get('completion_tokens') if py_summary.get('usage') else '?'}tok"
        if rs is not None:
            line += f" rs={rs['usage'].get('completion_tokens') if rs.get('usage') else '?'}tok"
        if py_summary is not None and rs is not None:
            line += "  " + ("IDENTICAL" if py_summary["content"] == rs["content"] else "DIVERGES")
            if py_summary["content"] != rs["content"]:
                line += f"  {first_difference(py_summary['content'], rs['content'])['char_index']}"
            elif py_summary["finish_reason"] != rs["finish_reason"]:
                line += "  finish differs"
        print(line)
    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print(" ", json.dumps(problem, ensure_ascii=False)[:500])
    print(f"\npassed: {result['passed']}")
    if args.dry_run:
        return 0
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
