#!/usr/bin/env python3
"""Record what Python's ``OverdriveGovernor`` does, for the Rust port's contract tests.

Each scenario builds a governor (``mtplx/overdrive.py``) over fake hardware:
every reader (temperatures and fans, GPU clock and power, thermal pressure,
``CLTM``), the fan writer, the clocks, the ``IOReport`` GPU sampler and every
``pmset`` command are answered from the scenario's state. ``subprocess.run``
and ``subprocess.Popen`` are replaced before anything runs, so no program is
ever spawned: ``pmset`` reads and ``sudo -n pmset`` writes are answered by the
fake, and anything else raises. ``HOME`` points at a fresh temporary directory
before ``mtplx`` is imported, so the power-mode journal, the audit log, the
max marker and the external fan lock all live there. Nothing here can change
the Mac's fans or power mode.

Run from the repository root with any Python 3.11+ (stdlib only):

    python3 -I rust/tools/contract/governor/record.py

It writes one JSON file per scenario into ``fixtures/`` beside this script,
plus ``index.json``. The temporary directory is written as ``$T`` and the
recorder's pid as ``$SELF_PID``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
WALL = 1_800_000_000.0
CLOCK_START = 1000.0
DEAD_PID = 99999  # above macOS's pid_max (99998): never a live process

CLEARED_ENV = (
    "MTPLX_THERMALFORGE_FORBID_LIVE",
    "MTPLX_NO_LIVE_THERMALFORGE",
    "MTPLX_THERMAL_CONTROL_LOG",
    "MTPLX_FAN_LOCK_PATH",
    "MTPLX_EXTERNAL_FAN_LOCK_PATH",
    "MTPLX_IGNORE_EXTERNAL_FAN_LOCK",
    "MTPLX_OVERDRIVE_MODE",
    "MTPLX_OVERDRIVE_THERMAL_PACING",
    "MTPLX_OVERDRIVE_TARGET_TEMP_C",
    "MTPLX_OVERDRIVE_TARGET_GPU_W",
    "MTPLX_OVERDRIVE_MAX_PACE_MS",
    "MTPLX_MAX_ACTUAL_RAMP_VERIFIED",
    "MTPLX_MAX_VERIFIED_AT",
    "PYTEST_CURRENT_TEST",
)

SPAWNS: list[list[str]] = []


def refuse_spawn(*args: Any, **kwargs: Any) -> Any:
    SPAWNS.append([str(part) for part in (args[0] if args else kwargs.get("args", []))])
    raise RuntimeError("the governor recorder never spawns programs")


def sandbox() -> Path:
    """Point HOME at a temp dir and forbid every spawn, before mtplx loads."""
    root = Path(tempfile.mkdtemp(prefix="mtplx-governor-"))
    (root / "home").mkdir()
    (root / "path").mkdir()
    os.environ["HOME"] = str(root / "home")
    os.environ["PATH"] = str(root / "path")
    for key in CLEARED_ENV:
        os.environ.pop(key, None)
    subprocess.run = FakePmset.run  # type: ignore[assignment]
    subprocess.Popen = refuse_spawn  # type: ignore[assignment,misc]
    os.system = refuse_spawn  # type: ignore[assignment]
    return root


def telemetry(**overrides: Any) -> dict[str, Any]:
    base = {
        "die_temp_c": 70.0,
        "fan_rpm": 2000,
        "fan_count": 2,
        "fan_min_rpm": 1350,
        "fan_max_rpm": 5349,
        "fan_mode": "auto",
        "temp_sensor": "Tp01",
        "source": "fake",
        "gpu_temp_avg_c": 65.25,
        "gpu_power_w": None,
        "soc_hotspot_temp_c": None,
        "soc_hotspot_sensor": None,
        "tcmb_c": None,
        "package_w": None,
    }
    base.update(overrides)
    return base


def hardware(**overrides: Any) -> dict[str, Any]:
    base = {
        "telemetry": telemetry(),
        "pressure": "nominal",
        "freq": 1200,
        "gpu_w": 21.456,
        "pkg_w": 35.0,
        "cltm": [0.0, None],
        "fan_ok": True,
        "auto_ok": True,
        "sampler": {"freq": 1300, "ratio": 0.42, "cltm": [None, None]},
        "pmset": {
            "cap": True,
            "custom_ok": True,
            "ac": 0,
            "battery": 1,
            "write_ok": True,
            "battery_write_ok": True,
            "source": "ac",
            "iokit": [0, 1],
        },
    }
    for key, value in overrides.items():
        if key == "telemetry":
            base["telemetry"] = telemetry(**value)
        elif key == "pmset":
            base["pmset"] = {**base["pmset"], **value}
        else:
            base[key] = value
    return base


class FakePmset:
    """Answers ``pmset`` reads and ``sudo -n pmset`` writes from ``hw``."""

    hw: dict[str, Any] = {}
    calls: list[list[str]] = []

    @classmethod
    def run(cls, argv: Any, *args: Any, **kwargs: Any) -> Any:
        argv = [str(part) for part in argv]
        pm = cls.hw.get("pmset", {})
        if argv[:1] == ["sudo"] and argv[1:3] == ["-n", "/usr/bin/pmset"] and argv[4:5] == ["powermode"]:
            cls.calls.append(argv)
            battery = argv[3] == "-b"
            ok = pm.get("battery_write_ok" if battery else "write_ok", True)
            if ok:
                pm["battery" if battery else "ac"] = int(argv[5])
            return subprocess.CompletedProcess(argv, 0 if ok else 1, "", "" if ok else "sudo: a password is required\n")
        if argv[:1] == ["/usr/bin/pmset"] and argv[1:2] == ["-g"]:
            cls.calls.append(argv)
            if argv[2:3] == ["cap"]:
                out = "Capabilities for AC Power:\n displaysleep\n highpowermode\n" if pm.get("cap") else "Capabilities for AC Power:\n displaysleep\n"
                return subprocess.CompletedProcess(argv, 0, out, "")
            if argv[2:3] == ["custom"]:
                if not pm.get("custom_ok", True):
                    return subprocess.CompletedProcess(argv, 1, "", "error\n")
                out = (
                    f"Battery Power:\n lowpowermode         0\n powermode            {pm.get('battery')}\n"
                    f"AC Power:\n sleep                1\n powermode            {pm.get('ac')}\n"
                )
                return subprocess.CompletedProcess(argv, 0, out, "")
        return refuse_spawn(argv)


class FakeSampler:
    def __init__(self, hw: dict[str, Any]) -> None:
        self.hw = hw
        self.closed = 0

    @property
    def available(self) -> bool:
        return True

    def sample_since_last(self, *, pstates: Any = None) -> tuple[Any, Any]:
        sample = self.hw["sampler"]
        return (sample["freq"], sample["ratio"])

    def sample_cltm_since_last(self) -> tuple[Any, Any]:
        pct, label = self.hw["sampler"]["cltm"]
        return (pct, label)

    def close(self) -> None:
        self.closed += 1


PSTATES = {
    "pstates": [[1, 338, 600], [2, 618, 650], [3, 796, 700], [4, 924, 750], [5, 1056, 800], [6, 1182, 850], [7, 1312, 900], [8, 1444, 950]],
    "floor_freq_mhz": 796,
    "mid_freq_mhz": 1056,
    "max_freq_mhz": 1444,
    "source_property": "voltage-states9",
    "min_freq_mhz": None,
    "cltm_floor_freq_mhz": None,
}


def scenario(name: str, steps: list[dict[str, Any]], **options: Any) -> dict[str, Any]:
    hw = options.pop("hw", {})
    return {"name": name, "options": options, "hw": hardware(**hw), "steps": steps}


def scenarios() -> list[dict[str, Any]]:
    supported = {"chassis_class": "macbook_pro", "fan_controller_available": True}
    hot = {"telemetry": {"fan_rpm": 5200, "fan_mode": "manual"}}
    return [
        scenario(
            "off-passive",
            [
                {"op": "health", "refresh": True},
                {"op": "tick", "dt": 1.0},
                {"op": "set", "telemetry": {"die_temp_c": 71.33}, "freq": 900},
                {"op": "health", "refresh": True},
                {"op": "tick", "dt": 1.5},
                {"op": "health", "refresh": True},
                {"op": "snapshot"},
                {"op": "start"},
                {"op": "start"},
                {"op": "evaluate", "temp": 80.0},
                {"op": "stop"},
                {"op": "health", "refresh": False},
            ],
            mode="off",
            pstates=PSTATES,
        ),
        scenario(
            "unsupported-air",
            [{"op": "start"}, {"op": "health", "refresh": False}, {"op": "pin", "value": True}, {"op": "stop"}],
            mode="max",
            chassis_class="macbook_air",
            fan_controller_available=True,
        ),
        scenario(
            "unsupported-fanless",
            [{"op": "start"}, {"op": "health", "refresh": False}],
            mode="balanced",
            chassis_class="unknown",
            fan_controller_available=True,
            hw={"telemetry": {"fan_count": 0}},
        ),
        scenario(
            "unsupported-no-controller",
            [{"op": "start"}, {"op": "health", "refresh": False}, {"op": "stop"}],
            mode="max",
            chassis_class="macbook_pro",
            fan_controller_available=False,
        ),
        scenario(
            "unsupported-platform",
            [{"op": "start"}, {"op": "health", "refresh": False}],
            mode="max",
            platform="linux",
            **supported,
        ),
        scenario(
            "max-engage-and-restore",
            [
                {"op": "start"},
                {"op": "health", "refresh": False},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "tick", "dt": 30.0},
                {"op": "set", "telemetry": {"die_temp_c": 88.5}},
                {"op": "poll"},
                {"op": "tick", "dt": 31.0},
                {"op": "poll"},
                {"op": "snapshot"},
                {"op": "guard"},
                {"op": "stop"},
                {"op": "health", "refresh": False},
                {"op": "journal"},
            ],
            mode="max",
            hw=hot,
            **supported,
        ),
        scenario(
            "max-already-high-power",
            [{"op": "start"}, {"op": "health", "refresh": False}, {"op": "stop"}, {"op": "health", "refresh": False}],
            mode="max",
            hw={**hot, "pmset": {"ac": 2}},
            **supported,
        ),
        scenario(
            "max-battery-managed",
            [
                {"op": "start"},
                {"op": "journal"},
                {"op": "health", "refresh": False},
                {"op": "stop"},
                {"op": "journal"},
            ],
            mode="max",
            manage_battery=True,
            hw=hot,
            **supported,
        ),
        scenario(
            "max-battery-write-fails",
            [{"op": "start"}, {"op": "journal"}, {"op": "health", "refresh": False}, {"op": "stop"}],
            mode="max",
            manage_battery=True,
            hw={**hot, "pmset": {"battery_write_ok": False}},
            **supported,
        ),
        scenario(
            "max-pmset-refused",
            [{"op": "start"}, {"op": "journal"}, {"op": "health", "refresh": False}, {"op": "stop"}],
            mode="max",
            hw={**hot, "pmset": {"write_ok": False}},
            **supported,
        ),
        scenario(
            "max-no-high-power-cap",
            [{"op": "start"}, {"op": "health", "refresh": False}, {"op": "stop"}],
            mode="max",
            hw={**hot, "pmset": {"cap": False}},
            **supported,
        ),
        scenario(
            "max-tach-stall",
            [
                {"op": "start"},
                {"op": "health", "refresh": False},
                {"op": "set", "telemetry": {"fan_rpm": 300, "fan_min_rpm": 0}},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "set", "telemetry": {"fan_rpm": None}},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "set", "telemetry": {"fan_rpm": 5000, "fan_count": 0}},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "set", "telemetry": {"fan_rpm": 5000, "fan_count": 2, "fan_min_rpm": 1350}},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "stop"},
            ],
            mode="max",
            hw={"telemetry": {"fan_rpm": 0}},
            **supported,
        ),
        scenario(
            "max-fan-fails",
            [
                {"op": "start"},
                {"op": "health", "refresh": False},
                {"op": "set", "fan_ok": True},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "set", "auto_ok": False},
                {"op": "stop"},
                {"op": "health", "refresh": False},
                {"op": "stop"},
            ],
            mode="max",
            hw={**hot, "fan_ok": False},
            **supported,
        ),
        scenario(
            "sensor-failure-and-recovery",
            [
                {"op": "start"},
                {"op": "set", "telemetry": {"die_temp_c": None}},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "tick", "dt": 5.0},
                {"op": "poll"},
                {"op": "tick", "dt": 6.0},
                {"op": "poll"},
                {"op": "health", "refresh": False},
                {"op": "set", "telemetry": {"die_temp_c": 72.0}},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "tick", "dt": 4.0},
                {"op": "poll"},
                {"op": "health", "refresh": False},
                {"op": "tick", "dt": 7.0},
                {"op": "poll"},
                {"op": "health", "refresh": False},
                {"op": "stop"},
            ],
            mode="max",
            hw=hot,
            **supported,
        ),
        scenario(
            "sensor-invalid-values",
            [
                {"op": "start"},
                {"op": "evaluate", "temp": 151.0},
                {"op": "evaluate", "temp": -1.0},
                {"op": "evaluate", "temp": "nan"},
                {"op": "tick", "dt": 11.0},
                {"op": "evaluate", "temp": "inf"},
                {"op": "health", "refresh": False},
                {"op": "stop"},
            ],
            mode="max",
            hw=hot,
            **supported,
        ),
        scenario(
            "critical-pressure",
            [
                {"op": "start"},
                {"op": "set", "pressure": "trapping"},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "health", "refresh": False},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "tick", "dt": 61.0},
                {"op": "poll"},
                {"op": "set", "telemetry": {"die_temp_c": None}},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "set", "telemetry": {"die_temp_c": 80.0}, "pressure": "heavy"},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "health", "refresh": False},
                {"op": "set", "pressure": "nominal"},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "stop"},
            ],
            mode="max",
            hw=hot,
            **supported,
        ),
        scenario(
            "critical-pressure-sensor-timeout",
            [
                {"op": "start"},
                {"op": "set", "pressure": "sleeping"},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "set", "telemetry": {"die_temp_c": None}},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "tick", "dt": 11.0},
                {"op": "poll"},
                {"op": "health", "refresh": False},
                {"op": "stop"},
            ],
            mode="max",
            hw=hot,
            **supported,
        ),
        scenario(
            "cltm-clamped",
            [
                {"op": "start"},
                {"op": "set", "cltm": [12.345, "P3"]},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "health", "refresh": False},
                {"op": "set", "cltm": [0.0, None], "pressure": "moderate"},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "set", "pressure": "nominal"},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "set", "cltm": [150.0, ""]},
                {"op": "tick", "dt": 2.0},
                {"op": "poll"},
                {"op": "stop"},
            ],
            mode="max",
            hw=hot,
            **supported,
        ),
        scenario(
            "balanced-pin",
            [
                {"op": "start"},
                {"op": "health", "refresh": False},
                {"op": "pin", "value": True},
                {"op": "health", "refresh": False},
                {"op": "pin", "value": False},
                {"op": "tick", "dt": 61.0},
                {"op": "poll"},
                {"op": "set", "fan_ok": False},
                {"op": "pin", "value": True},
                {"op": "guard"},
                {"op": "pin", "value": False},
                {"op": "guard"},
                {"op": "stop"},
            ],
            mode="balanced",
            hw={"telemetry": {"fan_min_rpm": 4500}},
            **supported,
        ),
        scenario(
            "balanced-pinned-start",
            [{"op": "start"}, {"op": "health", "refresh": False}, {"op": "stop"}],
            mode="balanced",
            pin_max_fans=True,
            hw={"telemetry": {"fan_max_rpm": None, "fan_min_rpm": None}},
            **supported,
        ),
        scenario(
            "pacing-ladder",
            [
                {"op": "start"},
                {"op": "evaluate", "temp": 84.0},
                {"op": "evaluate", "temp": 95.0},
                {"op": "evaluate", "temp": 95.0},
                {"op": "evaluate", "temp": 89.0},
                {"op": "evaluate", "temp": 86.0},
                {"op": "evaluate", "temp": 84.0},
                {"op": "evaluate", "temp": 82.0, "pressure": "moderate"},
                {"op": "evaluate", "temp": 79.0, "pressure": "heavy"},
                {"op": "evaluate", "temp": 70.0, "pressure": "nominal", "power": 60.0},
                {"op": "evaluate", "temp": 70.0, "power": 20.0},
                {"op": "evaluate", "temp": 60.0, "power": 10.0},
                {"op": "pace", "ms": 7.5},
                {"op": "evaluate", "temp": 95.0},
                {"op": "pace", "ms": 0.0},
                {"op": "evaluate", "temp": 95.0},
                {"op": "pace", "ms": 999.0},
                {"op": "pace", "ms": -1.0},
                {"op": "health", "refresh": False},
                {"op": "stop"},
            ],
            mode="max",
            pacing={"enabled": True, "target_temp_c": 82.0, "target_gpu_w": 40.0, "max_ms": 18.0},
            hw=hot,
            **supported,
        ),
        scenario(
            "pacing-from-env",
            [
                {"op": "start"},
                {"op": "evaluate", "temp": 99.0},
                {"op": "set", "pressure": "trapping"},
                {"op": "evaluate", "temp": 99.0, "pressure": "trapping"},
                {"op": "health", "refresh": False},
                {"op": "stop"},
            ],
            mode="max",
            env={
                "MTPLX_OVERDRIVE_THERMAL_PACING": " Yes ",
                "MTPLX_OVERDRIVE_TARGET_TEMP_C": "120",
                "MTPLX_OVERDRIVE_TARGET_GPU_W": "nan",
                "MTPLX_OVERDRIVE_MAX_PACE_MS": "1e1",
            },
            hw=hot,
            **supported,
        ),
        scenario(
            "max-verified-seed",
            [{"op": "start"}, {"op": "health", "refresh": False}, {"op": "stop"}],
            mode="max",
            env={"MTPLX_MAX_ACTUAL_RAMP_VERIFIED": " 1 ", "MTPLX_MAX_VERIFIED_AT": str(WALL - 5.0)},
            hw=hot,
            **supported,
        ),
        scenario(
            "max-verified-stale",
            [{"op": "start"}, {"op": "health", "refresh": False}, {"op": "stop"}],
            mode="max",
            env={"MTPLX_MAX_ACTUAL_RAMP_VERIFIED": "1", "MTPLX_MAX_VERIFIED_AT": "2026-12-13T00:00:00Z"},
            hw=hot,
            **supported,
        ),
        scenario(
            "marker-lease-and-reload-handoff",
            [
                {"op": "start"},
                {"op": "marker"},
                {"op": "arm_handoff"},
                {"op": "stop", "reason": "reload"},
                {"op": "marker"},
            ],
            mode="max",
            marker=True,
            hw=hot,
            **supported,
        ),
        scenario(
            "mode-change-handoff",
            [
                {"op": "start"},
                {"op": "marker"},
                {"op": "stop", "reason": "mode_change", "preserve": True},
                {"op": "marker"},
                {"op": "journal"},
            ],
            mode="max",
            marker=True,
            hw=hot,
            **supported,
        ),
        scenario(
            "external-lock-keeps-fans",
            [{"op": "start"}, {"op": "lock"}, {"op": "stop"}, {"op": "health", "refresh": False}],
            mode="max",
            hw=hot,
            **supported,
        ),
        scenario(
            "journal-recovery",
            [{"op": "journal"}, {"op": "health", "refresh": False}],
            mode="off",
            backup={"pid": DEAD_PID, "saved_ac_powermode": 1, "saved_battery_powermode": 0},
            hw={"pmset": {"ac": 2, "battery": 2}},
        ),
        scenario(
            "journal-live-owner",
            [{"op": "journal"}],
            mode="off",
            backup={"pid": "$SELF_PID", "saved_ac_powermode": 1},
            hw={"pmset": {"ac": 2}},
        ),
        scenario(
            "journal-corrupt",
            [{"op": "journal"}],
            mode="off",
            backup_text="{not json",
        ),
        scenario(
            "journal-restore-fails",
            [{"op": "journal"}, {"op": "start"}, {"op": "stop"}, {"op": "journal"}],
            mode="max",
            backup={"pid": DEAD_PID, "saved_ac_powermode": 1},
            hw={**hot, "pmset": {"write_ok": False}},
            **supported,
        ),
        scenario(
            "gpu-sampler",
            [
                {"op": "health", "refresh": True},
                {"op": "snapshot"},
                {"op": "set", "sampler": {"freq": 1444, "ratio": 1.7, "cltm": [3.25, "P5"]}},
                {"op": "snapshot"},
                {"op": "tick", "dt": 0.06},
                {"op": "health", "refresh": True},
            ],
            mode="off",
            pstates=PSTATES,
            sampler=True,
            hw={"freq": None, "telemetry": {"soc_hotspot_temp_c": 77.77, "soc_hotspot_sensor": "Tp09", "tcmb_c": 76.0}},
        ),
        scenario(
            "dual-temp-fields",
            [
                {"op": "health", "refresh": False},
                {"op": "set", "telemetry": {"soc_hotspot_temp_c": None, "tcmb_c": 74.5}},
                {"op": "tick", "dt": 3.0},
                {"op": "health", "refresh": True},
                {"op": "set", "telemetry": {"tcmb_c": None, "temp_sensor": "TCMb", "die_temp_c": 73.0}},
                {"op": "tick", "dt": 3.0},
                {"op": "health", "refresh": True},
                {"op": "set", "telemetry": {"temp_sensor": "Tp01", "gpu_power_w": -1.0, "package_w": 12.345}},
                {"op": "set", "gpu_w": None, "pkg_w": "nan"},
                {"op": "tick", "dt": 3.0},
                {"op": "health", "refresh": True},
            ],
            mode="off",
            hw={"telemetry": {"soc_hotspot_temp_c": 80.04, "soc_hotspot_sensor": "Tp0T"}},
        ),
    ]


PID_KEYS = ("pid", "armed_by_pid", "owner_pid", "overdrive_owner_pid")


def jsonable(value: Any) -> Any:
    if isinstance(value, float) and value != value:
        return "NaN"
    if isinstance(value, dict):
        return {
            key: "$SELF_PID" if key in PID_KEYS and item == os.getpid() else jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def number(value: Any) -> Any:
    if value == "nan":
        return float("nan")
    if value == "inf":
        return float("inf")
    return value


class Run:
    """One scenario's governor and fake hardware."""

    def __init__(self, od: Any, thermal: Any, root: Path, spec: dict[str, Any]) -> None:
        self.od = od
        self.thermal = thermal
        self.root = root
        self.hw = json.loads(json.dumps(spec["hw"]))
        self.now = CLOCK_START
        self.fans: list[Any] = []
        self.logs: list[str] = []
        self.restores: list[str] = []
        self.lock_fd: int | None = None
        options = spec["options"]
        FakePmset.hw = self.hw
        FakePmset.calls = []
        home = Path(os.environ["HOME"])
        self.backup = home / ".mtplx" / "overdrive-power-backup.json"
        self.marker = home / ".mtplx" / "max-active.json"
        self.fan_lock = root / "fan.lock"
        os.environ["MTPLX_FAN_LOCK_PATH"] = str(self.fan_lock)
        if "backup" in options:
            record = {key: (os.getpid() if value == "$SELF_PID" else value) for key, value in options["backup"].items()}
            self.backup.parent.mkdir(parents=True, exist_ok=True)
            self.backup.write_text(json.dumps(record), encoding="utf-8")
        if "backup_text" in options:
            self.backup.parent.mkdir(parents=True, exist_ok=True)
            self.backup.write_text(options["backup_text"], encoding="utf-8")
        od._read_powermodes_iokit = lambda: tuple(self.hw["pmset"]["iokit"])
        od._read_active_power_source_iokit = lambda: self.hw["pmset"]["source"]
        od.IOReportGPUSampler = lambda pstates=None: FakeSampler(self.hw)
        power = od.PowerModeController(
            log=self.logs.append,
            backup_path=self.backup,
            manage_battery=bool(options.get("manage_battery", False)),
        )
        pacing = options.get("pacing", {})
        pstates = options.get("pstates")
        table = (
            od.GPUPStateTable(
                pstates=tuple(od.GPUPState(*row) for row in pstates["pstates"]),
                floor_freq_mhz=pstates["floor_freq_mhz"],
                mid_freq_mhz=pstates["mid_freq_mhz"],
                max_freq_mhz=pstates["max_freq_mhz"],
                source_property=pstates["source_property"],
                min_freq_mhz=pstates["min_freq_mhz"],
                cltm_floor_freq_mhz=pstates["cltm_floor_freq_mhz"],
            )
            if pstates
            else od.GPUPStateTable(pstates=(), floor_freq_mhz=None, mid_freq_mhz=None, max_freq_mhz=None)
        )
        kwargs: dict[str, Any] = {
            "pstates": table,
            "chassis_class": options.get("chassis_class", "macbook_pro"),
            "fan_controller_available": options.get("fan_controller_available", False),
            "telemetry_reader": self.read_telemetry,
            "fan_setter": self.set_fans,
            "power_mode_controller": power,
            "clock": lambda: self.now,
            "poll_interval_s": 3600.0,
            "thermal_pressure_reader": lambda: self.hw["pressure"],
            "gpu_power_reader": lambda: number(self.hw["gpu_w"]),
            "package_power_reader": lambda: number(self.hw["pkg_w"]),
            "manage_battery_powermode": bool(options.get("manage_battery", False)),
            "env": options.get("env", {}),
            "on_restore": self.restores.append,
            "log": self.logs.append,
            "register_lifecycle_hooks": False,
            "platform": options.get("platform", "darwin"),
            "pin_max_fans": bool(options.get("pin_max_fans", False)),
        }
        if not options.get("sampler"):
            kwargs["freq_reader"] = lambda: self.hw["freq"]
            kwargs["cltm_reader"] = lambda: tuple(number(part) for part in self.hw["cltm"])
        if pacing:
            kwargs["pacing_enabled"] = pacing["enabled"]
            kwargs["pacing_target_temp_c"] = pacing["target_temp_c"]
            kwargs["pacing_target_gpu_w"] = pacing["target_gpu_w"]
            kwargs["pacing_max_ms"] = pacing["max_ms"]
        if options.get("marker"):
            kwargs["marker_path"] = self.marker
        self.gov = od.OverdriveGovernor(options["mode"], **kwargs)

    def read_telemetry(self) -> Any:
        return self.od.ThermalTelemetry(**self.hw["telemetry"])

    def set_fans(self, target: Any) -> bool:
        self.fans.append(target)
        if target == "auto":
            return bool(self.hw["auto_ok"])
        return bool(self.hw["fan_ok"])

    def drain(self) -> dict[str, Any]:
        out = {
            "fans": list(self.fans),
            "pmset": list(FakePmset.calls),
            "logs": list(self.logs),
            "restores": list(self.restores),
            "pacing": self.od.active_pacing_delay_ms(),
        }
        self.fans.clear()
        self.logs.clear()
        self.restores.clear()
        FakePmset.calls.clear()
        return out

    def file_view(self, path: Path) -> Any:
        if not path.exists():
            return None
        text = path.read_text(encoding="utf-8")
        try:
            value = json.loads(text)
        except ValueError:
            return {"text": text}
        if isinstance(value, dict):
            for key in ("updated_at", "overdrive_owner_token"):
                if key in value:
                    value[key] = f"${key.upper()}"
            if value.get("pid") == os.getpid():
                value["pid"] = "$SELF_PID"
            if value.get("overdrive_owner_pid") == os.getpid():
                value["overdrive_owner_pid"] = "$SELF_PID"
        return value

    def step(self, step: dict[str, Any]) -> Any:
        op = step["op"]
        gov = self.gov
        if op == "tick":
            self.now += step["dt"]
            return None
        if op == "set":
            for key, value in step.items():
                if key == "op":
                    continue
                if key in ("telemetry", "pmset", "sampler"):
                    self.hw[key].update(value)
                else:
                    self.hw[key] = value
            return None
        if op == "start":
            return gov.start()
        if op == "stop":
            gov.stop(reason=step.get("reason", "stop"), preserve_max_fans=step.get("preserve"))
            return None
        if op == "poll":
            return gov.poll_once()
        if op == "health":
            return gov.health_payload(refresh_if_stale=step["refresh"])
        if op == "snapshot":
            return gov.cached_telemetry_snapshot()
        if op == "evaluate":
            return gov.evaluate_temperature(
                number(step.get("temp")),
                gpu_power_w=step.get("power"),
                thermal_pressure=step.get("pressure"),
            )
        if op == "pin":
            return gov.set_pin_max_fans(step["value"])
        if op == "pace":
            return [gov.set_pacing_delay_ms(step["ms"]), gov.pacing_delay_ms()]
        if op == "guard":
            return {
                "thermal_guard_state": gov.thermal_guard_state,
                "active_tier": gov.active_tier,
                "pin_max_fans": gov.pin_max_fans,
                "reason": gov.reason,
                "supported": gov.supported,
                "control_mode": gov.control_mode,
                "chassis_class": gov.chassis_class,
                "owns_fans": gov.mode != "off" and gov.supported,
                "pacing_delay_ms": gov.pacing_delay_ms(),
            }
        if op == "journal":
            return self.file_view(self.backup)
        if op == "marker":
            return self.file_view(self.marker)
        if op == "arm_handoff":
            return self.thermal.arm_max_reload_handoff(
                grace_seconds=30.0, handoff_token="handoff-token", marker_path=self.marker, now=WALL
            )
        if op == "lock":
            self.fan_lock.write_text("held\n", encoding="utf-8")
            self.lock_fd = os.open(str(self.fan_lock), os.O_RDONLY)
            fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return None
        raise ValueError(f"unknown op {op}")

    def close(self) -> None:
        if self.lock_fd is not None:
            os.close(self.lock_fd)
        try:
            self.gov.stop(reason="recorder_cleanup")
        except Exception:
            pass


def audit_view(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    keep = ("caller", "action", "use_sudo", "rc", "mode_after")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        rows.append({key: record.get(key) for key in keep})
    return rows


def run_scenario(od: Any, thermal: Any, root: Path, spec: dict[str, Any]) -> dict[str, Any]:
    home = Path(os.environ["HOME"])
    for child in home.iterdir():
        if child.is_dir():
            import shutil

            shutil.rmtree(child)
        else:
            child.unlink()
    run = Run(od, thermal, root, spec)
    results = [{"op": "init", "result": None, **run.drain()}]
    try:
        for step in spec["steps"]:
            result = run.step(step)
            results.append({"op": step["op"], "result": jsonable(result), **run.drain()})
    finally:
        run.close()
        os.environ.pop("MTPLX_FAN_LOCK_PATH", None)
        if run.fan_lock.exists():
            run.fan_lock.unlink()
    audit = audit_view(home / ".mtplx" / "logs" / "thermal-control.log")
    return {"name": spec["name"], "options": spec["options"], "hw": spec["hw"], "steps": spec["steps"], "results": results, "audit": audit}


def mask(value: Any, root: Path) -> Any:
    text = json.dumps(value, ensure_ascii=False)
    text = text.replace(str(root), "$T")
    return json.loads(text)


def git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True)  # noqa: S603,S607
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
    import mtplx.overdrive as od
    import mtplx.thermal as thermal

    od.time = types.SimpleNamespace(time=lambda: WALL, monotonic=time.monotonic, sleep=time.sleep)
    thermal.time = types.SimpleNamespace(
        time=lambda: WALL,
        monotonic=time.monotonic,
        sleep=time.sleep,
        gmtime=time.gmtime,
        strftime=time.strftime,
    )
    assert Path(os.environ["HOME"]).is_relative_to(root), "HOME is not sandboxed"
    assert subprocess.run == FakePmset.run, "subprocess.run is live"
    assert str(od.OVERDRIVE_POWER_BACKUP_PATH).startswith(str(root)), "journal path is live"
    fixtures = HERE / "fixtures"
    fixtures.mkdir(exist_ok=True)
    names = []
    for spec in scenarios():
        if args.only and spec["name"] not in args.only:
            continue
        recorded = mask(run_scenario(od, thermal, root, spec), root)
        recorded["python_head"] = head
        (fixtures / f"{spec['name']}.json").write_text(json.dumps(recorded, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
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
