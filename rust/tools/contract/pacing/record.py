#!/usr/bin/env python3
"""Record what Python's ``_apply_thermal_pacing_delay`` does, for the Rust
engine's contract tests.

The engine-side thermal pacing hook (``mtplx/generation.py`` line 12046)
sleeps the delay ``mtplx.overdrive.active_pacing_delay_ms`` publishes at the
tail of every decode round. This recorder drives that one function through
each scenario over fakes: ``generation``'s ``time`` is replaced by a virtual
clock whose ``sleep`` records the stretch asked for and advances the clock by
exactly it, and the pacing reader is a scenario's value (or, for the default,
the real ``_resolve_thermal_pacing_fn`` over an unconfigured overdrive
module). ``subprocess.run`` and ``subprocess.Popen`` are replaced before
anything imports, so no program is ever spawned; ``HOME`` points at a fresh
temporary directory and ``MTPLX_THERMALFORGE_FORBID_LIVE=1`` is set before
``mtplx`` is imported. Nothing here can touch hardware or run sudo.

``mtplx.generation`` imports ``mlx``, so record with the MTPLX runtime venv's
Python (stdlib plus the app's runtime packages):

    env -i MTPLX_THERMALFORGE_FORBID_LIVE=1 \\
      "$HOME/Library/Application Support/MTPLX/runtime-venv/bin/python" -I \\
      rust/tools/contract/pacing/record.py

It writes one JSON file per scenario into ``fixtures/`` beside this script,
plus ``index.json`` (the scenario names). Each file carries the scenario's
pacing reader and abort check, the two caps the function used, the sleeps it
asked for, its return value, and the Python commit recorded. Floats are
Python ``repr`` strings, as the other contract fixtures write them: the
slices are the doubles Python's arithmetic produced (the clock's own
rounding is in them, which the Rust replay reproduces bit for bit over the
same virtual clock), written in the shortest round-trip form the contract
tests compare.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
CLOCK_START = 1000.0

# The overdrive pacing knobs and the live-control guards: cleared so no
# environment outside the scenario can steer a reader or a fan.
CLEARED_ENV = (
    "MTPLX_THERMALFORGE_FORBID_LIVE",
    "MTPLX_NO_LIVE_THERMALFORGE",
    "MTPLX_THERMAL_CONTROL_LOG",
    "MTPLX_OVERDRIVE_MODE",
    "MTPLX_OVERDRIVE_THERMAL_PACING",
    "MTPLX_OVERDRIVE_TARGET_TEMP_C",
    "MTPLX_OVERDRIVE_TARGET_GPU_W",
    "MTPLX_OVERDRIVE_MAX_PACE_MS",
    "PYTEST_CURRENT_TEST",
)

SPAWNS: list[list[str]] = []


def refuse_spawn(*args: Any, **kwargs: Any) -> Any:
    SPAWNS.append([str(part) for part in (args[0] if args else kwargs.get("args", []))])
    raise RuntimeError("the pacing recorder never spawns programs")


def sandbox() -> Path:
    """Point HOME at a temp dir, forbid every spawn, before mtplx loads."""
    root = Path(tempfile.mkdtemp(prefix="mtplx-pacing-"))
    (root / "home").mkdir()
    (root / "path").mkdir()
    os.environ["HOME"] = str(root / "home")
    os.environ["PATH"] = str(root / "path")
    for key in CLEARED_ENV:
        os.environ.pop(key, None)
    os.environ["MTPLX_THERMALFORGE_FORBID_LIVE"] = "1"
    subprocess.run = refuse_spawn  # type: ignore[assignment]
    subprocess.Popen = refuse_spawn  # type: ignore[assignment,misc]
    os.system = refuse_spawn  # type: ignore[assignment]
    return root


class FakeClock:
    """Python's ``time`` for one scenario: ``perf_counter`` reads the virtual
    clock, ``sleep`` records the stretch and advances the clock by exactly
    the double it was asked for."""

    def __init__(self) -> None:
        self.now = CLOCK_START
        self.sleeps: list[float] = []

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def pacing_fn(spec: dict[str, Any], generation: Any) -> Callable[[], float] | None:
    """The scenario's pacing reader: nothing, the real resolver over an
    unconfigured overdrive, or a fixed value (``nan``/``inf`` recorded as
    their names, like the governor fixtures)."""
    kind = spec["kind"]
    if kind == "none":
        return None
    if kind == "resolve":
        return generation._resolve_thermal_pacing_fn()
    return lambda: float(spec["ms"])  # a repr string, nan/inf included


def abort_fn(spec: dict[str, Any]) -> Callable[[], bool] | None:
    """The scenario's abort check: absent, always true, always false, or
    true from the ``calls``-th call on (counting from zero)."""
    kind = spec["kind"]
    if kind == "none":
        return None
    if kind == "immediate":
        return lambda: True
    if kind == "never":
        return lambda: False
    if kind == "after":
        wanted = int(spec["calls"])
        state = {"calls": 0}

        def check() -> bool:
            calls = state["calls"]
            state["calls"] += 1
            return calls >= wanted

        return check
    raise ValueError(f"unknown abort kind {kind!r}")


def scenarios() -> list[dict[str, Any]]:
    """One scenario per behaviour of the function: the inert default and the
    missing reader, the delays that sleep nothing, the slice arithmetic
    (under, on and just past one slice), the hard cap, the plain sleep
    without an abort check, and the abort waking the sleep."""
    return [
        {"name": "inert-default", "pacing": {"kind": "resolve"}, "abort": {"kind": "never"}},
        {"name": "missing-reader", "pacing": {"kind": "none"}, "abort": {"kind": "never"}},
        {"name": "zero-delay", "pacing": {"kind": "value", "ms": "0.0"}, "abort": {"kind": "never"}},
        {
            "name": "negative-delay",
            "pacing": {"kind": "value", "ms": "-5.0"},
            "abort": {"kind": "never"},
        },
        {"name": "nan-delay", "pacing": {"kind": "value", "ms": "nan"}, "abort": {"kind": "never"}},
        {"name": "inf-delay", "pacing": {"kind": "value", "ms": "inf"}, "abort": {"kind": "never"}},
        {"name": "sub-slice", "pacing": {"kind": "value", "ms": "5.0"}, "abort": {"kind": "never"}},
        {"name": "one-slice", "pacing": {"kind": "value", "ms": "10.0"}, "abort": {"kind": "never"}},
        {
            "name": "slice-plus-remainder",
            "pacing": {"kind": "value", "ms": "18.0"},
            "abort": {"kind": "never"},
        },
        {
            "name": "just-past-slice",
            "pacing": {"kind": "value", "ms": "10.5"},
            "abort": {"kind": "never"},
        },
        {
            "name": "over-cap-clamp",
            "pacing": {"kind": "value", "ms": "300.0"},
            "abort": {"kind": "never"},
        },
        {
            "name": "single-sleep-no-abort",
            "pacing": {"kind": "value", "ms": "18.0"},
            "abort": {"kind": "none"},
        },
        {
            "name": "abort-before-first-slice",
            "pacing": {"kind": "value", "ms": "18.0"},
            "abort": {"kind": "immediate"},
        },
        {
            "name": "abort-after-one-slice",
            "pacing": {"kind": "value", "ms": "18.0"},
            "abort": {"kind": "after", "calls": 1},
        },
        {
            "name": "abort-mid-clamp",
            "pacing": {"kind": "value", "ms": "300.0"},
            "abort": {"kind": "after", "calls": 5},
        },
    ]


def run_scenario(spec: dict[str, Any], generation: Any, head: str) -> dict[str, Any]:
    clock = FakeClock()
    generation.time = types.SimpleNamespace(
        perf_counter=clock.perf_counter,
        sleep=clock.sleep,
    )
    pacing = pacing_fn(spec["pacing"], generation)
    abort = abort_fn(spec["abort"])
    returned = generation._apply_thermal_pacing_delay(pacing, abort_check=abort)
    return {
        "name": spec["name"],
        "pacing": spec["pacing"],
        "abort": spec["abort"],
        "caps": {
            "max_ms": repr(generation._MAX_THERMAL_PACING_DELAY_MS),
            "slice_s": repr(generation._THERMAL_PACING_ABORT_SLICE_S),
        },
        "sleeps": [repr(seconds) for seconds in clock.sleeps],
        "returned": repr(returned),
        "python_head": head,
    }


def git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True  # noqa: S603,S607
        )
        return out.strip()
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="record only these scenarios")
    args = parser.parse_args()
    head = git_head()
    root = sandbox()
    sys.path.insert(0, str(REPO))
    import mtplx.generation as generation

    assert Path(os.environ["HOME"]).is_relative_to(root), "HOME is not sandboxed"
    assert os.environ["PATH"] == str(root / "path"), "PATH is not sandboxed"
    assert os.environ["MTPLX_THERMALFORGE_FORBID_LIVE"] == "1", "live controls are not forbidden"
    assert subprocess.run == refuse_spawn, "subprocess.run is live"
    fixtures = HERE / "fixtures"
    fixtures.mkdir(exist_ok=True)
    names = []
    for spec in scenarios():
        if args.only and spec["name"] not in args.only:
            continue
        recorded = run_scenario(spec, generation, head)
        (fixtures / f"{spec['name']}.json").write_text(
            json.dumps(recorded, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        names.append(spec["name"])
    if SPAWNS:
        print(f"refused spawns: {SPAWNS}", file=sys.stderr)
        return 1
    if not args.only:
        (fixtures / "index.json").write_text(json.dumps(names, indent=1) + "\n", encoding="utf-8")
    print(f"recorded {len(names)} scenarios")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())