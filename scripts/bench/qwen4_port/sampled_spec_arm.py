#!/usr/bin/env python3
"""Measure served traffic classes across draft arms of one Rust build.

`bench_port_fixes.py` is the repo's head-to-head decode driver, and it is
greedy-only: it posts `"temperature": 0`. That is the wrong class to price a
speculative-sampling lane on, because production serves sampled traffic
(`--temperature 1.0 --top-p 0.95 --top_k 20`), and it is the class the port's
`Handle::mode` sent to one-token decoding until `--sampled-speculation`.

Each arm is one server start of one binary with one flag set, so the comparison
is symmetric by construction: same pack, same binary, same client, same request.
Before timing, the arm's `/health` is read back and a mismatch aborts the arm —
an unengaged lane otherwise reads as a slow lane. This is the failure PR #13
caught on the generation arm and the reason it is checked here too.

Run it inside a model-load window (it takes `~/.mtplx/locks/m5-model-load`), with
production evicted, since the pack will not fit beside it:

    python scripts/bench/qwen4_port/sampled_spec_arm.py \\
        --pack ~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed \\
        --bin /tmp/mtplx-rs-30dfa84e --port 8095 --rounds 5 \\
        --out scripts/bench/qwen4_port/results/sampled-spec-30dfa84e.json

Memory limits come from `MTPLX_MEMORY_LIMIT_BYTES` in the environment, which the
arms inherit; the resident production serve is not this driver's to stop, so it
refuses to start unless the free-memory floor is already met.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_port_fixes import (  # noqa: E402
    PRODUCTION_PORTS,
    Guarded,
    free_pct,
    health,
    load1,
    request,
    split_extra,
)

LOCK = Path.home() / ".mtplx" / "locks" / "m5-model-load"
MIN_FREE_PCT = 40  # the harness's own --mem-min default
CEILING_S = 3600


class Locked(Exception):
    """The window could not be taken."""


def take_lock(label: str) -> None:
    """The exclusive directory lock beside production serve, as the gate uses it."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    while True:
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            owner = (LOCK / "owner").read_text() if (LOCK / "owner").exists() else "unknown"
            print(f"waiting: lock held by {owner.strip()}", flush=True)
            if time.time() - started > CEILING_S:
                raise Locked("another holder kept the lock past the ceiling")
            time.sleep(20)
    (LOCK / "owner").write_text(f"{label} {platform.node()} pid {os.getpid()} {time.strftime('%F %T')}\n")


def release_lock() -> None:
    try:
        (LOCK / "owner").unlink(missing_ok=True)
        LOCK.rmdir()
    except OSError:
        pass


def requested_width(args: list[str]) -> int | None:
    """The `--block-width` an arm asked to serve, or None when it set none.

    Parsed rather than trusted from the arm's label: on 2026-12-19 an arm named `ar_only` was
    recorded with `generation_mode: "block-drafter", block_width: 4`, because `sampled_speculation`
    gates only sampled traffic and greedy drafts whenever a drafter is loaded. The label said
    autoregressive and nothing checked, so a drafted rate was reported as a one-token decode.
    """
    for index, item in enumerate(args):
        if item == "--block-width" and index + 1 < len(args):
            try:
                return int(args[index + 1])
            except ValueError:
                return None
        if item.startswith("--block-width="):
            try:
                return int(item.split("=", 1)[1])
            except ValueError:
                return None
    return None


def arm_health(port: int, want_sampled: bool, want_width: int | None = None) -> dict:
    """Read the arm back, and refuse to time one that is not on what it claims.

    The width check is the point: an arm's name is not its configuration. A `want_width` of 0 asks
    for the undrafted baseline, which the earlier version rejected outright as "not a drafting
    mode" -- so a one-row reference could not be measured here at all, even though it is the
    denominator of every per-row cost anyone reads out of this table.
    """
    status = health(port)
    mode = status.get("generation_mode")
    sampled = bool(status.get("sampled_speculation"))
    width = status.get("block_width")
    if want_width == 0:
        if mode in ("block-drafter", "mtp") and (width or 0) > 0:
            raise RuntimeError(
                f"arm asked for no drafting but reports {mode} at block_width {width}"
            )
    elif mode not in ("block-drafter", "mtp"):
        raise RuntimeError(f"arm reports generation_mode {mode!r}, not a drafting mode")
    if want_width not in (None, 0) and width is not None and int(width) != int(want_width):
        raise RuntimeError(
            f"arm asked for --block-width {want_width} but /health reports {width}"
        )
    if sampled != want_sampled:
        raise RuntimeError(
            f"arm reports sampled_speculation={sampled}, the measurement wanted {want_sampled}"
        )
    return {"generation_mode": mode, "sampled_speculation": sampled,
            "draft_temperature": status.get("draft_temperature"),
            "block_width": width, "depth": status.get("depth")}


def run_arm(binary: str, extra: str, pack: Path, port: int, tokens: int,
            prompts: list[dict], log: Path) -> tuple[list[dict], dict]:
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    args = split_extra(extra, env)
    command = [binary, "serve", "--pack", str(pack), "--port", str(port), *args]
    server = Guarded(command, log, env=env)
    rows: list[dict] = []
    try:
        started = time.time()
        while True:
            if server.proc.poll() is not None:
                raise RuntimeError(f"server exited with {server.proc.returncode}")
            if time.time() - started > 300:
                raise TimeoutError("server not ready")
            # The socket refuses until the pack is resident, which on a 35B takes
            # the better part of a minute; only an exited process or a failed
            # load is an actual error here.
            try:
                status = health(port).get("status")
            except (ConnectionError, OSError, json.JSONDecodeError):
                status = None
            if status == "ok":
                break
            if status == "error":
                raise RuntimeError("engine failed to load")
            time.sleep(0.5)
        loaded_s = round(time.time() - started, 1)
        want = "--sampled-speculation" in args
        reported = arm_health(port, want, requested_width(args))
        try:
            request(port, prompts[0]["messages"], 16, prompts[0]["sampling"])  # warm the helpers
        except (RuntimeError, TimeoutError, OSError) as error:
            raise RuntimeError(f"warm-up failed: {error}") from error
        for prompt in prompts:
            try:
                run = request(port, prompt["messages"], prompt["max_tokens"], prompt["sampling"])
            except (RuntimeError, TimeoutError, OSError) as error:
                # One failing send must not cost the arm its other rows: an arm
                # that works greedy and dies sampled is a different finding from
                # an arm that never started.
                rows.append({"arm": prompt["arm"], "prompt": prompt["name"],
                             "sampling": prompt["sampling"], "error": str(error)[:300]})
                continue
            run.update(arm=prompt["arm"], prompt=prompt["name"], sampling=prompt["sampling"])
            rows.append(run)
    finally:
        server.stop()
    return rows, {"loaded_s": loaded_s, **reported, "low_memory": server.low_memory}


def main() -> int:
    # A window stops this driver with SIGTERM, whose default skips every `finally`: the arm's server stayed
    # up with its model loaded, and the lock this driver takes itself was never given back, so every later
    # window waited on a holder that no longer existed. Leave by raising instead, so `server.stop()` and
    # `release_lock()` run.
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--bin", required=True, help="mtplx-rs to start")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--arm", action="append", default=[], dest="arms",
                    help="label=binary[::serve arguments], repeatable")
    ap.add_argument("--max-load", type=float, default=12.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.port in PRODUCTION_PORTS:
        print(f"--port {args.port} is a production server's port", file=sys.stderr)
        return 2
    arms = []
    for item in args.arms:
        label, _, spec = item.partition("=")
        binary, _, extra = spec.partition("::")
        arms.append((label, binary or args.bin, extra))
    if len(arms) < 2:
        print("need at least two --arm values to compare", file=sys.stderr)
        return 2

    prompts = []
    for arm, _binary, _extra in arms:
        for sampling in ("greedy", "sampled"):
            prompts.append({"arm": arm, "sampling": sampling, "name": f"{arm}-{sampling}",
                            "messages": [{"role": "user", "content": SHORT}],
                            "max_tokens": args.tokens})

    if free_pct() < MIN_FREE_PCT:
        print(f"refusing: {free_pct()}% memory free, the run needs {MIN_FREE_PCT}%", file=sys.stderr)
        return 3
    logs = args.out.with_suffix(".logs")
    logs.mkdir(parents=True, exist_ok=True)
    take_lock("sampled-spec-arm")
    result = {"machine": platform.node(), "pack": args.pack.name, "started_utc":
              time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "arms": {label: {"path": path, "extra": extra} for label, path, extra in arms},
              "settings": {"rounds": args.rounds, "tokens": args.tokens},
              "runs": [], "errors": []}
    try:
        for rnd in range(args.rounds):
            order = arms[rnd % len(arms):] + arms[: rnd % len(arms)]
            for label, binary, extra in order:
                if load1() > args.max_load:
                    print(f"void {label} round {rnd}: load {load1():.1f}", flush=True)
                    result["errors"].append({"round": rnd, "arm": label, "void": "load"})
                    continue
                subset = [p for p in prompts if p["arm"] == label]
                print(f"round {rnd} {label}: load {load1():.1f} free {free_pct()}%", flush=True)
                try:
                    rows, meta = run_arm(binary, extra, args.pack, args.port,
                                         args.tokens, subset, logs / f"r{rnd}-{label}.log")
                except (RuntimeError, TimeoutError, OSError) as error:
                    print(f"  ERROR {label}: {error!r}", flush=True)
                    result["errors"].append({"round": rnd, "arm": label, "error": repr(error)})
                    continue
                result.setdefault("health", {})[label] = meta
                for row in rows:
                    row["round"] = rnd
                    result["runs"].append(row)
                    if "decode_ms_per_token" not in row:
                        continue
                    print(f"  {row['prompt']:22s} {row['decode_ms_per_token']:7.3f} ms/token "
                          f"accept={row.get('spec_acceptance')}", flush=True)
        summarize(result)
    finally:
        release_lock()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"recorded {args.out}", flush=True)
    return 0


def summarize(result: dict) -> None:
    table = {}
    for row in result["runs"]:
        if "decode_ms_per_token" not in row:
            continue
        table.setdefault((row["arm"], row["sampling"]), []).append(row["decode_ms_per_token"])
    medians = {}
    for (arm, sampling), values in sorted(table.items()):
        median = statistics.median(values)
        spec = [r for r in result["runs"]
                if r.get("arm") == arm and r["sampling"] == "sampled" and r.get("spec_acceptance")]
        medians[f"{arm}/{sampling}"] = {
            "n": len(values),
            "decode_ms_median": round(median, 3),
            "tok_s_median": round(1000 / median, 1),
            "acceptance_median": (round(statistics.median([r["spec_acceptance"] for r in spec]), 3)
                                  if spec else None),
        }
        print(f"  {arm}/{sampling}: n={len(values)} {median:.3f} ms/token "
              f"= {1000/median:.1f} tok/s", flush=True)
    result["summary"] = medians


SHORT = ("Explain in detail, step by step, how a hash map works: hashing, buckets, "
         "collisions, resizing and iteration order. Give a worked example for each step.")

if __name__ == "__main__":
    sys.exit(main())
