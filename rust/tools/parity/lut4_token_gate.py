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

**What a count does and does not say.** ``0 of 3 identical`` on a fused arm has two
causes that want opposite responses: the port's fused kernel disagrees with Python's,
or Python's fused lane moves bits while the port's pairing is inert, so the port is
being compared against an arm it has never claimed. Only the ``stock`` arm, the same
prompts through both servers with every lane off, tells them apart, and a window that
omits it cannot attribute anything. So the record carries ``attribution``: per arm and
prompt, one of ``agree``, ``unreproducible``, ``python_served_runtime``,
``python_lane_only``, ``port_lane_only``, ``both_moved`` or ``unexplained_numerics``,
with ``summary.unexplained_pairs`` as the number to act on.
Without ``stock`` among the arms each fused arm reads ``undetermined`` and names the
missing control rather than guessing. Arms whose texts match each other on both sides
are reported as one measurement, not two.

Two controls make the labels mean something. Each prompt is served **twice per side per
arm**: a server that will not repeat its own greedy answer makes exact-text equality
unreachable, and the record then says ``unreproducible`` instead of naming a cause. And
Python's **in-process** greedy arm (``reference.py``, the arm the port's whole parity
record was written against) is run beside the served ones, because the two Python arms
are not the same text — measured 2026-12-24, the served stock arm diverged from its own
in-process arm at characters 68 and 155 of two prompts, which is precisely where the port
had been blamed. When the port's served answer is the in-process text and Python's served
answer is not, the prompt is labelled ``python_served_runtime``: Python's served runtime
moved, not the port. ``--no-inprocess-reference`` drops that leg.

**Which artifact was measured.** A verdict belongs to the binary and the Python package
that served it, and both live in directories other jobs rewrite: ``~/.cargo-target``
holds whichever worktree built last, and ``PYTHONPATH`` decides which ``mtplx`` the
server imports. The record therefore names the tree's commit, the binary's sha256 and
mtime, and the imported package's path, and prints them as it starts.
"""

from __future__ import annotations

import argparse
import hashlib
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
# Case keys that are part of the request, not of the case's identity. `reference.py` reads a case's
# `"model": true` as "this case reaches the model" and `stop_token_ids` as an id-level stop, and
# neither is an OpenAI body field, so forwarding them wholesale would send a model name and an
# unknown key. `enable_thinking` and `reasoning_effort` are real fields on both servers
# (`mtplx/server/openai.py`, `crates/mtplx-server/src/settings_view.rs`), and a widened run that
# dropped them would compare thinking-off against thinking-on and read that as a numerics gap.
REQUEST_FIELDS = ("enable_thinking", "reasoning_effort")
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
# MTPLX_QWEN4_MOE_COALESCED stays 0 in every arm. The port runs the same launches bit for
# bit, but Python's paired gate and up prefills a prompt of more than 32 rows differently,
# so an arm with the lane on would disagree from the first token for another reason.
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

# What each verdict a fused arm can land on means, in the words the record and the
# printed line both use. Kept next to the classifier so a reader of a nightly log
# needs no other file to know whether to open an issue on the port.
ATTRIBUTIONS = {
    "agree": "both sides gave the same text",
    "unreproducible": (
        "a side did not repeat its own answer at temperature 0, so exact-text agreement is "
        "not a reachable verdict and nothing in this record can be read as numerics"
    ),
    "python_served_runtime": (
        "the port's served text is Python's in-process text while Python's served text is not: "
        "the two served arms differ because of Python's served runtime, not because of the port"
    ),
    "python_lane_only": (
        "Python's text changed when the lane was switched on and the port's did not: the "
        "arm compares the port against a lane it does not reproduce, not against itself"
    ),
    "port_lane_only": (
        "the port's text changed when the lane was switched on and Python's did not: the "
        "lane moves bits on one side only, and the port is the side that moved"
    ),
    "both_moved": (
        "both sides changed text when the lane was switched on and still disagree: the "
        "lane is real on both, and the remaining difference needs its own bisect"
    ),
    "unexplained_numerics": (
        "the same lane configuration that agrees in the stock arm disagrees here with "
        "neither side's text moving: a numerics difference, not a configuration one"
    ),
    "undetermined": (
        "no stock arm ran in this window, so the disagreement cannot be told from a "
        "numerics regression: run --arm stock beside it"
    ),
}

# Most actionable first, for the line a reader of a log sees. `agree` last: an arm where
# everything matched needs no explanation, and an arm that mixed agree with one unexplained
# pair must not be reported by its mode.
VERDICT_SEVERITY = (
    # An unreproducible side invalidates every label under it, and a served-vs-served
    # mismatch that the in-process arm explains is not a port defect.
    "unreproducible",
    "unexplained_numerics",
    "python_served_runtime",
    "both_moved",
    "port_lane_only",
    "python_lane_only",
    "agree",
)

# How a dirty tree is named in the header, told apart by what the dirtiness reaches: Rust
# sources change the artifact being measured, the gate's own tools change only the verdict.
BINARY_DIRTY = " (uncommitted Rust sources: the binary is not this commit's)"
GATE_DIRTY = " (uncommitted gate)"

# What ends a reasoning preamble on this pack: the template's close-thinking marker,
# eight characters, with no newline: the pack's template emits none. Written from pieces so the
# file, which the hygiene scan and this file's own tooling both treat specially.
CLOSE_THINKING = "<" + chr(47) + "think" + chr(62)


def first_difference(left: str | None, right: str | None) -> int | None:
    """Where two texts stop matching, in characters, or None if they match.

    Character offsets, not token positions: turning one into the other needs the
    tokenizer, and a token index read out of a re-encoded string is a second
    measurement that can be wrong on its own.
    """
    if left == right:
        return None
    for index, (a, b) in enumerate(zip(left or "", right or "")):
        if a != b:
            return index
    return min(len(left or ""), len(right or ""))


def answer_equal(one: dict[str, Any], two: dict[str, Any]) -> bool:
    """Two served answers as the gate compares them: the exact text and the stop reason."""
    return (
        one.get("text") == two.get("text")
        and one.get("finish_reason") == two.get("finish_reason")
    )


def after_thinking(text: str | None) -> str | None:
    """The answer part of a stream that may carry a reasoning preamble.

    `reference.py` records the whole greedy stream, preamble included, while both servers put that
    preamble in `reasoning_content` and answer in `content`. Comparing the two strings whole scores a
    difference at character 0, which is a presentation fact and not a numerics one. Measured
    2026-12-24 on the Speed pack: one prompt's stream carries the marker and its answer part
    equals the port's served content character for character (169 of them); the other two were
    capped inside their preamble, carry no marker, and equal the port whole. Split on the answer
    part, all three in-process arms equal the port's served text, and it is Python's own served
    arm that differs from them -- so none of the stock arm's three disagreements is a port
    numerics difference. A stream with no marker is left whole rather than guessed at.
    """
    if text is None:
        return None
    index = text.rfind(CLOSE_THINKING)
    return text[index + len(CLOSE_THINKING):] if index >= 0 else text


def sha256_of(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def artifact_identity(path: Path | None) -> dict[str, Any]:
    """What file a verdict belongs to: path, digest, size, mtime. Nothing else can say it later."""
    if path is None:
        return {"path": None}
    resolved = Path(path)
    try:
        stat = resolved.stat()
    except OSError as exc:
        return {"path": str(resolved), "unreadable": str(exc)}
    return {
        "path": str(resolved),
        "sha256": sha256_of(resolved),
        "size_bytes": stat.st_size,
        "mtime_epoch": int(stat.st_mtime),
    }


def tree_identity() -> dict[str, Any]:
    """The checkout this gate lives in, which is the tree the binary should have come from.

    Two dirtiness answers, not one. The binary is built from `rust/crates` and the manifests,
    while the verdict is computed by `rust/tools/parity` and the Python package, and a window
    that is editing the gate itself is dirty in the second sense and clean in the first. One
    flag conflates them, and the 2026-12-24 re-run did exactly that: its record said
    `source_dirty: true` while the Rust sources matched the commit byte for byte.
    """
    def porcelain(*args: str) -> bool | None:
        try:
            done = subprocess.run(
                ("git", "-C", str(REPO), "status", "--porcelain", *args),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return bool(done.stdout.strip()) if done.returncode == 0 else None

    commit = None
    try:
        done = subprocess.run(
            ("git", "-C", str(REPO), "rev-parse", "HEAD"),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if done.returncode == 0:
            commit = done.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        commit = None
    return {
        "worktree": str(REPO),
        "commit": commit,
        # What the measured binary was compiled from.
        "rust_source_dirty": porcelain("--", "rust/crates", "rust/Cargo.toml", "rust/Cargo.lock"),
        # What produced this verdict: the gate's own tools and the Python runtime's package.
        "gate_source_dirty": porcelain("--", "rust/tools/parity", "mtplx"),
    }


def python_identity(python: Path, env: dict[str, str]) -> dict[str, Any]:
    """Which ``mtplx`` package the Python side will import, under the env it serves with.

    Asking the interpreter rather than assuming, because the same venv resolves a
    different package depending on ``PYTHONPATH``: the overlay the app runs, the checkout
    this script sits in, and a stale install all answer to ``import mtplx``.
    """
    probe = (
        "import sys, mtplx;"
        "print(mtplx.__file__ or '');print(sys.version.split()[0]);"
        "print(getattr(mtplx, '__version__', ''))"
    )
    try:
        done = subprocess.run(
            [str(python), "-c", probe],
            env=env,
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"executable": str(python), "error": str(exc)}
    lines = done.stdout.splitlines()
    if done.returncode != 0 or len(lines) < 2:
        return {
            "executable": str(python),
            "error": (done.stderr or done.stdout).strip()[:300],
        }
    return {
        "executable": str(python),
        "package": lines[0] or None,
        "version": lines[1],
        "mtplx_version": lines[2] if len(lines) > 2 else None,
    }


def inprocess_reference(
    python: Path, env: dict[str, str], pack: Path, cases: Path, out: Path, max_tokens: int
) -> dict[str, Any]:
    """Python's own in-process greedy answer, arm for arm, beside the served ones.

    Run as a subprocess of the same interpreter with the arm's environment, because the port's
    parity record is written against `reference.py` — which calls `generate_ar` directly — and not
    against `mtplx.server.openai`. Those two Python arms are not the same text: measured
    2026-12-24 on the Speed pack, the served stock arm diverged from its own in-process arm at
    characters 68 and 155 of two prompts, which is where the port was being blamed for it.
    """
    command = [
        str(python),
        str(HERE / "reference.py"),
        "--pack",
        str(pack),
        "--cases",
        str(cases),
        "--out",
        str(out),
        "--max-tokens",
        str(max_tokens),
        "--only-model-cases",
    ]
    try:
        done = subprocess.run(
            command, env=env, cwd=str(REPO), capture_output=True, text=True, timeout=3600, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "failed", "error": str(exc)}
    if done.returncode != 0:
        return {"status": "failed", "returncode": done.returncode, "error": done.stderr[-400:]}
    try:
        document = json.loads(out.read_text())
    except (OSError, ValueError) as exc:
        return {"status": "failed", "error": f"its record did not read back: {exc}"}
    return {
        "status": "ok",
        "command": command,
        "environment": {
            key: value for key, value in sorted(env.items()) if key.startswith("MTPLX_")
        },
        "texts": {
            entry["name"]: entry.get("text")
            for entry in document.get("results") or []
            if "text" in entry
        },
        "stop_token_ids": document.get("stop_token_ids"),
    }


def lane_attribution(
    arms: list[str],
    prompts: list[dict],
    rows: list[dict],
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Say what a fused arm's disagreement is, not only that it happened.

    The stock arm is the control: it runs the same prompts through both servers with
    every LUT4 lane named off, so a fused arm's text is compared against what each side
    did *before the lane* as well as against each other. Four readings then separate the
    causes: which side's text the lane moved, and whether the two sides agree once the
    lane is off.
    """
    by_key = {(row["arm"], row["name"]): row for row in rows}
    out: dict[str, Any] = {}
    if "stock" not in arms:
        for arm in arms:
            out[arm] = {
                "headline": "undetermined",
                "reason": ATTRIBUTIONS["undetermined"],
                "per_prompt": {},
                "counts": {},
            }
        return out
    for arm in arms:
        per_prompt: dict[str, str] = {}
        for prompt in prompts:
            name = prompt["name"]
            fused = by_key[(arm, name)]
            # A side that will not repeat its own greedy answer makes exact-text equality
            # unreachable, and then no label below this one means anything.
            repeats = fused.get("repeat_ok") or {}
            if not repeats.get("python", True) or not repeats.get("rust", True):
                per_prompt[name] = "unreproducible"
                continue
            # Derived from the texts, not from row["identical"]: a stored flag that a caller
            # left stale would turn a disagreement into an agreement here, and this function
            # is the thing that decides whether a disagreement is a defect.
            if answer_equal(fused["python"], fused["rust"]):
                per_prompt[name] = "agree"
                continue
            if arm == "stock":
                # Both sides ran every lane named off, so no configuration is left to blame for a
                # difference here -- unless the reference below says otherwise.
                verdict = "unexplained_numerics"
            else:
                control = by_key[("stock", name)]
                python_moved = not answer_equal(control["python"], fused["python"])
                port_moved = not answer_equal(control["rust"], fused["rust"])
                verdict = (
                    "both_moved"
                    if python_moved and port_moved
                    else "python_lane_only"
                    if python_moved
                    else "port_lane_only"
                    if port_moved
                    else "unexplained_numerics"
                )
            if verdict == "unexplained_numerics" and reference:
                # The last check before calling a difference unexplained, and a positive match rather
                # than an absence of evidence: the port's text here *is* Python's in-process answer
                # while Python's served answer is not, so what moved is Python's served runtime. It
                # runs after the lane checks so a one-sided lane is still reported as a lane, and a
                # fused arm reaching it means the lane moved nothing on this side either.
                inprocess = after_thinking((reference.get("texts") or {}).get(name))
                if (
                    inprocess is not None
                    and inprocess == fused["rust"]["text"]
                    and inprocess != fused["python"]["text"]
                ):
                    verdict = "python_served_runtime"
            per_prompt[name] = verdict
        counts: dict[str, int] = {}
        for verdict in per_prompt.values():
            counts[verdict] = counts.get(verdict, 0) + 1
        # The headline is the most actionable class in the arm, not the commonest: one
        # unexplained pair among three agrees is a defect, and reading the mode would
        # have called it "agree".
        headline = next(
            (verdict for verdict in VERDICT_SEVERITY if counts.get(verdict)), "no prompts"
        )
        out[arm] = {
            "headline": headline,
            "per_prompt": per_prompt,
            "counts": counts,
            "unexplained": counts.get("unexplained_numerics", 0),
        }
    return out


def arm_collapses(arms: list[str], prompts: list[dict], rows: list[dict]) -> list[str]:
    """Arms that produced the same text on both sides measured one configuration, not two.

    Named because a nightly that prints one line per arm reads like independent
    confirmations: 2026-12-24 01:00 reported ``paired`` and ``paired_h32`` separately and
    every prompt's text was identical between them, so the fold was never tested twice.
    """
    if not prompts or len(arms) < 2:
        return []
    by_key = {(row["arm"], row["name"]): row for row in rows}
    notes = []
    for index, left in enumerate(arms):
        for right in arms[index + 1 :]:
            if all(
                answer_equal(by_key[(left, p["name"])]["python"],
                             by_key[(right, p["name"])]["python"])
                and answer_equal(by_key[(left, p["name"])]["rust"],
                                 by_key[(right, p["name"])]["rust"])
                for p in prompts
            ):
                notes.append(
                    f"{left} and {right} gave identical text on both sides: this window "
                    "measured that lane combination once, not twice"
                )
    return notes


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


def chat(
    port: int,
    model: str,
    messages: list[dict],
    max_tokens: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One greedy chat completion: the exact text, the finish reason, the usage.

    `extra` carries the case's own request fields, so both sides are asked the same question
    rather than the same messages. `reasoning_content` is kept beside `content` because the two
    servers put the thinking stream in different places, and a gate that reads only `content`
    cannot see that it happened.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    payload.update(extra or {})
    body = json.dumps(payload).encode()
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
        message = choice["message"]
        return {
            "text": message.get("content"),
            "reasoning": message.get("reasoning_content"),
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
        "--all-cases",
        action="store_true",
        help=(
            "run every case in the file, not just the three marked \"model\": true. Three cases"
            " agree on the fused lanes, so a verdict written against them is a small sample; the"
            " wider set also exercises the request fields (enable_thinking, reasoning_effort),"
            " which the narrow set never sends."
        ),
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
    parser.add_argument(
        "--no-inprocess-reference",
        dest="inprocess_reference",
        action="store_false",
        help=(
            "skip Python's in-process greedy arm, which is recorded beside the served ones by "
            "default: the port's parity record is written against that arm, so without it a "
            "served-vs-served disagreement cannot say which Python moved. Costs one more pack "
            "load and about a minute."
        ),
    )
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
    # Given twice, the two flags would silently disagree about which set is meant, and a gate whose
    # case set is not the one its caller asked for is the fail-open shape this file already refuses
    # for generation arm and lane values.
    if args.all_cases and args.case:
        refuse("--all-cases and --case both name the set; pick one")
    if args.case:
        for name in args.case:
            if name not in known:
                refuse(f"--case {name}: {args.cases} has no such case")
        prompts = [known[name] for name in args.case]
    elif args.all_cases:
        prompts = list(cases)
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

    # Which artifact a verdict will belong to. Both sides live in paths other jobs
    # rewrite: `~/.cargo-target/release/mtplx-rs` holds whichever worktree built last, and
    # PYTHONPATH decides which `mtplx` the server imports. A record that names neither can
    # only be attributed by guessing, which is how a probe tree's 0 of 6 came to be read as
    # trunk's.
    provenance = {
        "gate_tree": tree_identity(),
        "rust_bin": artifact_identity(Path(rust_bin) if rust_bin else None),
    }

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
        "provenance": provenance,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=1))
        print("dry run: nothing loaded, no server started", file=sys.stderr)
        return 0

    # Ask the interpreter which package it will import rather than assuming. The same
    # venv answers differently under PYTHONPATH — the checkout, the app's overlay and a
    # stale install all answer to `import mtplx` — so this is the Python half's provenance,
    # and it is read with the arm's env so it is the same resolution the server will use.
    provenance["python"] = python_identity(
        args.python, arm_environment(dict(os.environ), stock, "stock")
    )
    tree = provenance["gate_tree"]
    binary = provenance["rust_bin"]
    python_side = provenance["python"]
    print(
        "measuring tree "
        f"{tree.get('worktree')} at {(tree.get('commit') or 'unknown commit')[:12]}"
        f"{BINARY_DIRTY if tree.get('rust_source_dirty') else ''}"
        f"{GATE_DIRTY if tree.get('gate_source_dirty') else ''}; binary "
        f"{binary.get('path')} sha256 {(binary.get('sha256') or 'unreadable')[:16]}; python "
        f"package {python_side.get('package') or python_side.get('error')}",
        file=sys.stderr,
    )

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
                        extra = {
                            key: prompt[key] for key in REQUEST_FIELDS if key in prompt
                        }
                        answer = chat(
                            args.port, pack.name, prompt["messages"], args.max_tokens, extra
                        )
                        row = answers.setdefault(
                            prompt["name"],
                            {
                                "name": prompt["name"],
                                "messages": prompt["messages"],
                                "request_fields": extra,
                            },
                        )
                        row[side] = answer
                        # The same server, the same prompt, a second time. Greedy serving either
                        # repeats or it does not, and a text-equality gate on a server that does
                        # not is measuring noise while reporting numerics.
                        repeat = chat(
                            args.port, pack.name, prompt["messages"], args.max_tokens, extra
                        )
                        row.setdefault("repeat_ok", {})[side] = answer_equal(answer, repeat)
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
            # None means the texts match; `identical` also asks for the same stop reason, so
            # a row can match text and still disagree.
            row["first_difference_chars"] = first_difference(
                row["python"]["text"], row["rust"]["text"]
            )
            # How much of each answer was reasoning. The two servers do not agree about where the
            # thinking stream goes, and that is the difference `after_thinking` splits on -- a row
            # whose reasoning lengths differ is a presentation story, not a token story.
            row["reasoning_chars"] = {
                side: len(row[side].get("reasoning") or "") for side in ("python", "rust")
            }
            row["content_has_thinking_close"] = {
                side: CLOSE_THINKING in (row[side]["text"] or "") for side in ("python", "rust")
            }
            rows.append(row)

    per_arm = {
        name: {
            "prompts": sum(1 for row in rows if row["arm"] == name),
            "identical": sum(1 for row in rows if row["arm"] == name and row["identical"]),
        }
        for name in arms
    }
    reference = None
    if args.inprocess_reference:
        if "stock" not in arms:
            print(
                "note: --inprocess-reference skipped: it compares Python's in-process arm with "
                "the stock arm's served answers, and no stock arm ran",
                file=sys.stderr,
            )
        else:
            print(
                "running Python's in-process reference beside the served arms (one more pack load)",
                file=sys.stderr,
            )
            reference = inprocess_reference(
                args.python,
                arm_environment(dict(os.environ), stock, "stock"),
                pack,
                args.cases,
                args.out.with_name(f"{args.out.name}.inprocess.json"),
                args.max_tokens,
            )
            if reference["status"] != "ok":
                print(
                    f"warning: the in-process reference did not run: {reference.get('error')}",
                    file=sys.stderr,
                )
    attribution = lane_attribution(arms, prompts, rows, reference)
    collapsed = arm_collapses(arms, prompts, rows)
    # A count with no control arm is not a small number of unexplained pairs; it is no
    # information about them, and reporting 0 would be the loudest possible lie.
    unexplained = (
        sum(entry.get("unexplained", 0) for entry in attribution.values())
        if "stock" in arms
        else None
    )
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
        "provenance": provenance,
        "attribution": attribution,
        "python_inprocess": reference,
        "results": rows,
        "summary": {
            "prompts": len(rows),
            "identical": sum(1 for row in rows if row["identical"]),
            "per_arm": per_arm,
            # The number to act on. `identical` on its own reads as a defect whichever
            # cause produced it, which is the mistake this section exists to prevent.
            "unexplained_pairs": unexplained,
            "arms_that_collapsed": collapsed,
            "attribution_note": None if "stock" in arms else ATTRIBUTIONS["undetermined"],
        },
    }
    # The parity count against Python's in-process generator, hoisted above the served-vs-served line because
    # it is the number to act on. The nightly headline used to be "2 of 10 arm-prompt pairs agree", read
    # straight off the served-vs-served comparison -- and that comparison runs a *third* program on each side
    # (each server's own request handling), so it measures the served route, not the port's arithmetic. On
    # 2026-12-24 it reported 2 of 10 while the same binary was 10 of 10 identical against `reference.py`. Left
    # first in the log, it manufactures a regression alarm out of a tree that has none.
    parity_matched = (
        sum(
            1
            for row in rows
            if row["arm"] == "stock"
            and after_thinking(reference["texts"].get(row["name"])) == row["rust"]["text"]
        )
        if reference and reference.get("status") == "ok" and "stock" in per_arm
        else None
    )
    parity_prompts = per_arm["stock"]["prompts"] if parity_matched is not None else None
    record["summary"]["parity_inprocess"] = parity_matched
    record["summary"]["parity_prompts"] = parity_prompts
    record["summary"]["served_pairs"] = len(rows)
    record["summary"]["served_agree"] = record["summary"]["identical"]
    record["summary"]["actionable"] = (
        "parity_inprocess -- served_agree compares two servers, not two engines"
        if parity_matched is not None
        else "served_agree only: no in-process reference ran, so nothing here is a parity statement"
    )
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    for name in arms:
        counts = attribution[name].get("counts") or {}
        detail = ", ".join(f"{counts[key]} {key}" for key in sorted(counts))
        print(
            f"[{name}] {per_arm[name]['identical']} of {per_arm[name]['prompts']} prompts "
            "gave the same output on both sides"
            + (f" — attributed: {detail}" if detail else "")
        )
        if reason := attribution[name].get("reason"):
            print(f"    {reason}", file=sys.stderr)
        # Name only the classes that actually occurred, so the log explains its own verdict
        # without a legend kept in another file.
        for verdict in VERDICT_SEVERITY:
            if counts.get(verdict) and verdict != "agree":
                print(f"    {verdict}: {ATTRIBUTIONS[verdict]}", file=sys.stderr)
    for note in collapsed:
        print(f"note: {note}")
    unstable = [
        f"{row['arm']}/{row['name']}"
        for row in rows
        if not (row.get("repeat_ok") or {}).get("python", True)
        or not (row.get("repeat_ok") or {}).get("rust", True)
    ]
    if unstable:
        print(
            "UNREPRODUCIBLE: a side answered differently on its own repeat for "
            + ", ".join(unstable)
            + " — no numerics claim in this record holds",
            file=sys.stderr,
        )
    if parity_matched is not None:
        print(
            f"PARITY (port vs python's in-process generator, stock arm, answer part): "
            f"{parity_matched} of {parity_prompts} prompts identical"
        )
        if parity_matched == parity_prompts:
            print("  this is the measure to act on, and it is clean")
        else:
            print(
                "  PARITY REGRESSION: the port's arithmetic differs from the reference program it has "
                "always been gated against",
                file=sys.stderr,
            )
        moved = sum(
            1
            for row in rows
            if row["arm"] == "stock"
            and after_thinking(reference["texts"].get(row["name"]))
            not in (None, row["python"]["text"])
        )
        print(
            f"  the same port text differs from Python's SERVED text on {moved} prompts: those are the "
            "served-route gap below, not a parity gap"
        )
    else:
        print(
            "no in-process reference ran (--no-inprocess-reference, or it failed): every count below is "
            "served-vs-served and none of them is a parity statement",
            file=sys.stderr,
        )
    if unexplained is None:
        print(
            f"ROUTE (served vs served, not parity): {record['summary']['identical']} of {len(rows)} "
            "arm-prompt pairs agree; UNATTRIBUTED — no stock control arm ran, so nothing here separates a "
            "lane difference from a numerics regression"
        )
    else:
        print(
            f"ROUTE (served vs served, not parity): {record['summary']['identical']} of {len(rows)} "
            f"arm-prompt pairs agree; {unexplained} disagreement(s) are not explained by a lane either side "
            f"moved against its own stock arm; recorded in {args.out}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, TimeoutError, OSError) as error:
        print(f"the gate failed: {error}", file=sys.stderr)
        raise SystemExit(1)