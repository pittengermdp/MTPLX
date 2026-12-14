#!/usr/bin/env python3
"""Record what Python's ``mtplx.thermal`` answers, for the Rust port's contract tests.

Every scenario runs Python's fan-control functions against the stub
``thermalforge`` and ``sudo`` in ``stub/``, never the real ones. Before
``mtplx.thermal`` is imported this script points ``HOME`` at a fresh temporary
directory (so ``~/.mtplx/bin/thermalforge`` is the stub), sets ``PATH`` to the
stub directory plus ``/usr/bin:/bin`` (so ``sudo`` is the stub), and moves the
daemon socket paths into that directory. It refuses to run when any of that
does not hold. Nothing here can change the Mac's fan state.

Run from the repository root with any Python 3.11+ (stdlib only):

    python3 -I rust/tools/contract/thermal/record.py

It writes one JSON file per scenario into ``fixtures/`` beside this script,
plus ``index.json``. Paths under the temporary directory are written as
``$T``, audit-log timestamps as ``$TS``, the recorder's own pid as
``$SELF_PID``, and the max marker's random owner token and start time as
``$TOKEN`` and ``$STARTED``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
STUB_DIR = HERE / "stub"
DEAD_PID = 99999  # above macOS's pid_max (99998): never a live process

LIVE_GUARD_ENV = ("MTPLX_THERMALFORGE_FORBID_LIVE", "MTPLX_NO_LIVE_THERMALFORGE")
CLEARED_ENV = (
    *LIVE_GUARD_ENV,
    "MTPLX_THERMAL_CONTROL_LOG",
    "MTPLX_FAN_LOCK_PATH",
    "MTPLX_EXTERNAL_FAN_LOCK_PATH",
    "MTPLX_IGNORE_EXTERNAL_FAN_LOCK",
    "MTPLX_GPU_CLOCK_ANCHOR",
    "MTPLX_BUNDLED_THERMALFORGE",
    "MTPLX_SMART_FAN_SOAK_SENSOR",
    "MTPLX_SMART_FAN_SENSORLESS_DELAY_S",
    "MTPLX_SMART_FAN_STALE_LEASE_S",
    "MTPLX_SMART_FAN_SOAK_RELEASE_C",
    "MTPLX_SMART_FAN_SOAK_HOLD_CAP_S",
    "MTPLX_DESKTOP_MAC",
    "PYTEST_CURRENT_TEST",
)


def fan(index: int, actual: int, target: int, mode: str, lo: int = 1350, hi: int = 5349) -> dict:
    return {
        "actual_rpm": actual,
        "index": index,
        "max_rpm": hi,
        "min_rpm": lo,
        "mode": mode,
        "target_rpm": target,
    }


TEMPS = {"TCMb": 71, "TCMz": 74.5, "Tp01": 80, "TG0p": 66}
AUTO = {"fans": [fan(0, 2315, 2317, "auto"), fan(1, 2290, 2317, "auto")], "temperatures": TEMPS}
MAX_TARGET = {
    "fans": [fan(0, 2400, 5349, "manual"), fan(1, 2380, 5349, "manual")],
    "temperatures": TEMPS,
}
MAX_RAMPED = {
    "fans": [fan(0, 5200, 5349, "manual"), fan(1, 5150, 5349, "manual")],
    "temperatures": TEMPS,
}
MAX_MODE_NULL_TARGET = {
    "fans": [
        {"actual_rpm": 5000, "index": 0, "max_rpm": 5349, "min_rpm": 1350, "mode": "max"},
    ],
    "temperatures": TEMPS,
}
LOW_MANUAL = {
    "fans": [fan(0, 2500, 2500, "manual"), fan(1, 2500, 2500, "manual")],
    "temperatures": TEMPS,
}
SET_TEMPLATE = (
    '{"fans": [{"actual_rpm": 2400, "index": 0, "max_rpm": 5349, "min_rpm": 1350, '
    '"mode": "manual", "target_rpm": @RPM@}, {"actual_rpm": 2400, "index": 1, '
    '"max_rpm": 5349, "min_rpm": 1350, "mode": "manual", "target_rpm": @RPM@}], '
    '"temperatures": {"TCMb": 71}}'
)


def dumps(value: Any) -> str:
    return json.dumps(value, indent=1, sort_keys=False, ensure_ascii=False)


class Recorder:
    """The temporary home, the stubs and the imported ``mtplx.thermal``."""

    def __init__(self) -> None:
        self.root = Path(os.path.realpath(tempfile.mkdtemp(prefix="mtplx-thermal-record-")))
        self.home = self.root / "home"
        self.bin = self.root / "bin"
        self.state = self.root / "state"
        self.cli = self.home / ".mtplx" / "bin" / "thermalforge"
        self.log = self.root / "thermal-control.log"
        self.lock = self.root / "locks" / "thermalforge-max.lock"
        self.socket_path = self.root / "tf.sock"
        for env in CLEARED_ENV:
            os.environ.pop(env, None)
        os.environ["HOME"] = str(self.home)
        os.environ["PATH"] = f"{self.bin}:/usr/bin:/bin"
        os.environ["MTPLX_THERMAL_CONTROL_LOG"] = str(self.log)
        os.environ["MTPLX_FAN_LOCK_PATH"] = str(self.lock)
        os.environ["MTPLX_DESKTOP_MAC"] = "0"
        self.home.mkdir(parents=True)
        self.bin.mkdir()
        self.state.mkdir()
        self.lock.parent.mkdir(parents=True)
        shutil.copy2(STUB_DIR / "sudo", self.bin / "sudo")
        (self.bin / "stub-state-dir").write_text(str(self.state))
        sys.path.insert(0, str(REPO))
        import mtplx.thermal as thermal  # noqa: PLC0415  (HOME must be set first)

        self.thermal = thermal
        thermal.THERMALFORGE_DAEMON_SOCKET = str(self.root / "no-daemon.sock")
        thermal.THERMALFORGE_LEGACY_DAEMON_SOCKET = str(self.root / "no-legacy.sock")
        self.check_isolated()

    def check_isolated(self) -> None:
        """Refuse to go on unless every fan-control path is inside the temp dir."""
        t = self.thermal
        root = str(self.root)
        problems = []
        if not str(t.MTPLX_THERMALFORGE_PATH).startswith(root):
            problems.append(f"MTPLX_THERMALFORGE_PATH={t.MTPLX_THERMALFORGE_PATH}")
        if not str(t.MAX_MARKER_FILE).startswith(root):
            problems.append(f"MAX_MARKER_FILE={t.MAX_MARKER_FILE}")
        for name in ("THERMALFORGE_DAEMON_SOCKET", "THERMALFORGE_LEGACY_DAEMON_SOCKET"):
            if not str(getattr(t, name)).startswith(root):
                problems.append(f"{name}={getattr(t, name)}")
        sudo = shutil.which("sudo")
        if sudo != str(self.bin / "sudo"):
            problems.append(f"sudo resolves to {sudo}")
        found = shutil.which("thermalforge")
        if found is not None and not found.startswith(root):
            problems.append(f"thermalforge on PATH outside the temp dir: {found}")
        if problems:
            raise SystemExit("refusing to record, not isolated: " + "; ".join(problems))

    # -- scenario state -------------------------------------------------

    def reset(self, *, cli: bool, files: dict[str, Any], sudo: str = "deny") -> None:
        shutil.rmtree(self.state)
        self.state.mkdir()
        for name, content in files.items():
            text = content if isinstance(content, str) else json.dumps(content)
            (self.state / name).write_text(text)
        (self.state / "sudo.mode").write_text(sudo)
        if cli:
            self.cli.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(STUB_DIR / "thermalforge", self.cli)
            (self.cli.parent / "stub-state-dir").write_text(str(self.state))
        elif self.cli.parent.exists():
            shutil.rmtree(self.cli.parent)
        for path in (self.log, self.thermal.MAX_MARKER_FILE):
            if Path(path).exists():
                Path(path).unlink()
        self.thermal.detect_thermal_control.cache_clear()

    def drain(self, path: Path) -> list[str]:
        if not path.exists():
            return []
        lines = path.read_text().splitlines()
        path.write_text("")
        return lines

    def normalize(self, value: Any) -> Any:
        if isinstance(value, str):
            return value.replace(str(self.root), "$T").replace(str(os.getpid()), "$SELF_PID")
        if isinstance(value, list):
            return [self.normalize(item) for item in value]
        if isinstance(value, tuple):
            return [self.normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: self.normalize(item) for key, item in value.items()}
        if isinstance(value, int) and not isinstance(value, bool) and value == os.getpid():
            return "$SELF_PID"
        return value

    def audit_lines(self) -> list[Any]:
        out = []
        for line in self.drain(self.log):
            record = json.loads(line)
            record["ts_utc"] = "$TS"
            out.append(record)
        return out


class FakeDaemon:
    """A ThermalForge v0.2 framed-protocol daemon on a Unix socket, for tests.

    It answers each verb from ``replies`` and, after max/auto/set, replaces
    the stub's status.json with ``after[verb]`` when given. Every request body
    it receives is kept, as text, in ``frames``.
    """

    def __init__(self, path: Path, state: Path, replies: dict, after: dict) -> None:
        self.path = path
        self.state = state
        self.replies = replies
        self.after = after
        self.frames: list[str] = []
        if path.exists():
            path.unlink()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(path))
        self.server.listen(8)
        self.stop = False
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self) -> None:
        self.server.settimeout(0.1)
        while not self.stop:
            try:
                conn, _ = self.server.accept()
            except (TimeoutError, OSError):
                continue
            with conn:
                header = conn.recv(4)
                if len(header) < 4:
                    continue
                (length,) = struct.unpack(">I", header)
                body = b""
                while len(body) < length:
                    chunk = conn.recv(length - len(body))
                    if not chunk:
                        break
                    body += chunk
                text = body.decode()
                self.frames.append(text)
                verb = json.loads(text).get("verb")
                reply = dict(self.replies.get(verb, {"ok": False, "error": "unknown verb"}))
                if verb == "status" and reply.get("ok"):
                    status = self.state / "status.json"
                    reply["statusJSON"] = status.read_text() if status.exists() else None
                if verb in self.after and reply.get("ok"):
                    (self.state / "status.json").write_text(json.dumps(self.after[verb]))
                out = json.dumps(reply, separators=(",", ":")).encode()
                conn.sendall(struct.pack(">I", len(out)) + out)

    def close(self) -> None:
        self.stop = True
        self.thread.join(timeout=2)
        self.server.close()
        if self.path.exists():
            self.path.unlink()


# -- scenarios ------------------------------------------------------------

Call = tuple[str, dict[str, Any]]


def scenario(
    name: str,
    *,
    cli: bool = True,
    files: dict[str, Any] | None = None,
    sudo: str = "deny",
    env: dict[str, str] | None = None,
    calls: list[Call],
    hold_lock: bool = False,
    marker: dict[str, Any] | None = None,
    daemon: dict[str, Any] | None = None,
    note: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "note": note,
        "setup": {
            "cli": cli,
            "files": files or {},
            "sudo": sudo,
            "env": env or {},
            "hold_lock": hold_lock,
            "marker": marker,
            "daemon": daemon,
        },
        "calls": [{"fn": fn, "args": args} for fn, args in calls],
    }


FAST_VERIFY = {"settle_seconds": 0.0}
FAST_RESTORE = {"settle_timeout_s": 0.3, "poll_interval_s": 0.1}
FAST_RAMP = {
    "settle_seconds": 0.0,
    "require_actual_ramp": True,
    "actual_ramp_timeout_s": 0.3,
    "actual_ramp_poll_interval_s": 0.1,
}
FAST_RPM = {"verify_timeout_s": 0.3, "verify_poll_interval_s": 0.1}
READS: list[Call] = [
    ("detect_thermal_control", {}),
    ("thermal_status", {}),
    ("fan_summary", {}),
    ("soc_temperature_c", {}),
]


def scenarios() -> list[dict[str, Any]]:
    daemon_replies = {
        "version": {"ok": True, "version": "0.2.1"},
        "status": {"ok": True},
        "max": {"ok": True, "note": "held"},
        "auto": {"ok": True},
        "set": {"ok": True},
    }
    return [
        scenario("no-tool", cli=False, calls=[
            *READS,
            ("set_thermal_profile", {"profile": "performance", "dry_run": True}),
            ("set_thermal_profile", {"profile": "performance"}),
            ("set_thermal_profile_verified", {"profile": "performance", **FAST_VERIFY}),
            ("restore_thermal_profile_verified", FAST_RESTORE),
            ("set_fan_rpm", {"rpm": 3000, **FAST_RPM}),
        ]),
        scenario("auto-fans", files={"status.json": AUTO}, calls=[
            *READS,
            ("set_thermal_profile", {"profile": "performance", "dry_run": True}),
            ("set_thermal_profile", {"profile": "silent", "dry_run": True}),
            ("set_fan_rpm", {"rpm": 3000, "dry_run": True}),
        ]),
        scenario("version-fallback", files={
            "status.json": AUTO, "version.rc": "2", "help.rc": "0",
        }, calls=[("detect_thermal_control", {})],
            note="--version fails, version fails, --help answers"),
        scenario("status-fails", files={
            "status.rc": "1", "status.err": "error: SMC unavailable",
        }, calls=READS),
        scenario("status-not-json", files={"status.json": "fans: 2315 rpm"}, calls=[
            ("fan_summary", {}), ("soc_temperature_c", {}),
        ]),
        scenario("status-fans-dict", files={"status.json": {
            "Fans": {"left": {"rpm": 2100, "mode": "auto"}, "right": {"RPM": "2200.7"}},
        }}, calls=[("fan_summary", {})]),
        scenario("status-speed-fallback", files={"status.json": {
            "fans": [{"speed": 1800}, {"target_rpm": 2500, "max_rpm": "5000"}, "junk"],
        }}, calls=[("fan_summary", {})]),
        scenario("temps-no-cpu", files={"status.json": {
            "fans": [fan(0, 2315, 2317, "auto")],
            "temperatures": {"Tp01": 62.25, "TG0p": "70.5", "Tx": 0, "Ty": 400, "Tz": "n/a"},
        }}, calls=[("soc_temperature_c", {})]),
        scenario("temps-pinned", files={"status.json": AUTO},
                 env={"MTPLX_SMART_FAN_SOAK_SENSOR": "Tp01"},
                 calls=[("soc_temperature_c", {})]),
        scenario("temps-pinned-missing", files={"status.json": AUTO},
                 env={"MTPLX_SMART_FAN_SOAK_SENSOR": "TZZZ"},
                 calls=[("soc_temperature_c", {})]),
        scenario("max-commanded", files={
            "status.json": AUTO, "after-max.json": MAX_TARGET,
        }, calls=[
            ("set_thermal_profile_verified", {"profile": "performance", **FAST_VERIFY}),
            ("fan_summary", {}),
        ]),
        scenario("max-commanded-sudo", sudo="allow", files={
            "status.json": AUTO, "after-max.json": MAX_TARGET,
        }, calls=[("set_thermal_profile_verified", {"profile": "performance", **FAST_VERIFY})]),
        scenario("max-mode-null-target", files={
            "status.json": AUTO, "after-max.json": MAX_MODE_NULL_TARGET,
        }, calls=[("set_thermal_profile_verified", {"profile": "max", **FAST_VERIFY})]),
        scenario("max-ramped", files={
            "status.json": AUTO, "after-max.json": MAX_RAMPED,
        }, calls=[("set_thermal_profile_verified", {"profile": "performance", **FAST_RAMP})]),
        scenario("max-ramp-timeout", files={
            "status.json": AUTO, "after-max.json": MAX_TARGET,
        }, calls=[("set_thermal_profile_verified", {"profile": "performance", **FAST_RAMP})]),
        scenario("max-rejected", files={
            "status.json": AUTO, "max.rc": "1", "max.err": "error: SMC write failed",
        }, calls=[("set_thermal_profile_verified", {"profile": "performance", **FAST_VERIFY})]),
        scenario("max-not-max", files={
            "status.json": AUTO, "after-max.json": LOW_MANUAL,
        }, calls=[("set_thermal_profile_verified", {"profile": "performance", **FAST_VERIFY})]),
        scenario("silent-set", files={
            "status.json": MAX_RAMPED, "after-auto.json": AUTO,
        }, calls=[("set_thermal_profile_verified", {"profile": "silent", **FAST_VERIFY})]),
        scenario("restore-ok", files={
            "status.json": MAX_RAMPED, "after-auto.json": AUTO,
        }, calls=[("restore_thermal_profile_verified", FAST_RESTORE)]),
        scenario("restore-unverified", files={
            "status.json": MAX_RAMPED, "after-auto.json": LOW_MANUAL,
        }, calls=[("restore_thermal_profile_verified", FAST_RESTORE)]),
        scenario("restore-rejected", files={
            "status.json": MAX_RAMPED, "auto.rc": "3", "auto.err": "error: busy",
        }, calls=[("restore_thermal_profile_verified", FAST_RESTORE)]),
        scenario("restore-external-lock", hold_lock=True, files={
            "status.json": MAX_RAMPED, "after-auto.json": AUTO,
        }, calls=[
            ("has_external_fan_lock", {}),
            ("restore_thermal_profile_verified", FAST_RESTORE),
            ("set_thermal_profile", {"profile": "silent"}),
            ("set_fan_rpm", {"rpm": 3000, **FAST_RPM}),
        ]),
        scenario("forbidden", files={"status.json": AUTO},
                 env={"MTPLX_THERMALFORGE_FORBID_LIVE": "yes"}, calls=[
            *READS,
            ("set_thermal_profile", {"profile": "performance"}),
            ("set_thermal_profile", {"profile": "performance", "dry_run": True}),
            ("set_thermal_profile_verified", {"profile": "performance", **FAST_VERIFY}),
            ("restore_thermal_profile_verified", FAST_RESTORE),
            ("set_fan_rpm", {"rpm": 3000, **FAST_RPM}),
        ]),
        scenario("forbidden-alias", files={"status.json": AUTO},
                 env={"MTPLX_NO_LIVE_THERMALFORGE": " ON "}, calls=[("thermal_status", {})]),
        scenario("rpm-set", files={"status.json": AUTO, "after-set.tmpl": SET_TEMPLATE}, calls=[
            ("set_fan_rpm", {"rpm": 3100, **FAST_RPM}),
            ("set_fan_rpm", {"rpm": 400, **FAST_RPM}),
        ]),
        scenario("rpm-unverified", files={
            "status.json": AUTO, "after-set.json": AUTO, "after-auto.json": AUTO,
        }, calls=[("set_fan_rpm", {"rpm": 3100, **FAST_RPM})],
            note="set is accepted but the fans stay on auto: Python rolls back to auto"),
        scenario("marker-dead-owner", files={"status.json": MAX_RAMPED, "after-auto.json": AUTO},
                 marker={"pid": DEAD_PID, "owner_token": "abc", "started_at": 1.5,
                         "binary": "$CLI"},
                 calls=[("check_and_recover_stale_max", {}), ("marker_exists", {})]),
        scenario("marker-live-owner", files={"status.json": MAX_RAMPED},
                 marker={"pid": "$SELF_PID", "owner_token": "abc", "started_at": 1.5,
                         "binary": "$CLI"},
                 calls=[("check_and_recover_stale_max", {}), ("marker_exists", {})]),
        scenario("marker-none", files={"status.json": AUTO},
                 calls=[("check_and_recover_stale_max", {})]),
        scenario("marker-write", files={"status.json": AUTO},
                 calls=[("write_max_marker", {}), ("read_max_marker", {})]),
        scenario("daemon-only", cli=False, files={"status.json": AUTO},
                 daemon={"replies": daemon_replies, "after": {
                     "max": MAX_TARGET, "auto": AUTO,
                 }}, calls=[
            *READS,
            ("set_thermal_profile", {"profile": "performance", "dry_run": True}),
            ("set_thermal_profile_verified", {"profile": "performance", **FAST_VERIFY}),
            ("restore_thermal_profile_verified", FAST_RESTORE),
        ]),
        scenario("daemon-with-cli", files={"status.json": AUTO},
                 daemon={"replies": daemon_replies, "after": {"max": MAX_TARGET}}, calls=[
            ("thermal_status", {}),
            ("set_thermal_profile", {"profile": "performance"}),
        ]),
        scenario("daemon-errors", files={"status.json": AUTO, "after-max.json": MAX_TARGET},
                 daemon={"replies": {
                     "status": {"ok": False, "message": "SMC busy"},
                     "max": {"ok": False, "error": "denied"},
                 }, "after": {}}, calls=[
            ("thermal_status", {}),
            ("set_thermal_profile", {"profile": "performance"}),
        ]),
    ]


def call(rec: Recorder, fn: str, args: dict[str, Any]) -> Any:
    t = rec.thermal
    if fn == "marker_exists":
        return Path(t.MAX_MARKER_FILE).exists()
    if fn == "write_max_marker":
        token = t._write_max_marker()
        return {"token_written": token is not None}
    if fn == "read_max_marker":
        marker = t._read_max_marker()
        if isinstance(marker, dict):
            marker = dict(marker)
            marker["owner_token"] = "$TOKEN" if marker.get("owner_token") else None
            marker["started_at"] = "$STARTED" if marker.get("started_at") else None
        return marker
    func: Callable[..., Any] = getattr(t, fn)
    return func(**args)


def run_scenario(rec: Recorder, spec: dict[str, Any]) -> dict[str, Any]:
    setup = spec["setup"]
    rec.reset(cli=setup["cli"], files=setup["files"], sudo=setup["sudo"])
    saved = {key: os.environ.get(key) for key in setup["env"]}
    os.environ.update(setup["env"])
    lock_fd = None
    daemon = None
    if setup["hold_lock"]:
        rec.lock.write_text("")
        lock_fd = os.open(rec.lock, os.O_RDONLY)
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if setup["marker"] is not None:
        marker = {
            key: (os.getpid() if value == "$SELF_PID" else str(rec.cli) if value == "$CLI" else value)
            for key, value in setup["marker"].items()
        }
        Path(rec.thermal.MAX_MARKER_FILE).parent.mkdir(parents=True, exist_ok=True)
        Path(rec.thermal.MAX_MARKER_FILE).write_text(json.dumps(marker))
    if setup["daemon"] is not None:
        rec.thermal.THERMALFORGE_DAEMON_SOCKET = str(rec.socket_path)
        daemon = FakeDaemon(rec.socket_path, rec.state, setup["daemon"]["replies"],
                            setup["daemon"]["after"])
    results = []
    try:
        rec.drain(rec.state / "calls.log")
        for item in spec["calls"]:
            started = time.monotonic()
            result = call(rec, item["fn"], item["args"])
            results.append({
                "fn": item["fn"],
                "args": item["args"],
                "result": rec.normalize(result),
                "stub_calls": rec.normalize(rec.drain(rec.state / "calls.log")),
                "audit_log": rec.normalize(rec.audit_lines()),
                "frames": list(daemon.frames) if daemon else [],
                "elapsed_s": round(time.monotonic() - started, 2),
            })
            if daemon:
                daemon.frames.clear()
    finally:
        if daemon:
            daemon.close()
            rec.thermal.THERMALFORGE_DAEMON_SOCKET = str(rec.root / "no-daemon.sock")
        if lock_fd is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
            rec.lock.unlink()
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    out = dict(spec)
    out["calls"] = results
    return out


def pure_cases(rec: Recorder) -> dict[str, Any]:
    """Pure functions: fan-mode normalization and the smart-fan step policy."""
    from mtplx import fan_mode  # noqa: PLC0415

    t = rec.thermal
    modes = []
    for raw in [None, "", "default", "AUTO ", "apple", "apple-default", "system", "smart",
                "request", "request-scoped", "max", "Maximum", "performance", "sustained-max",
                "overdrive", "OD", "bogus", 3]:
        try:
            modes.append({"input": raw, "output": fan_mode.normalize_fan_mode(raw)})
        except ValueError as exc:
            modes.append({"input": raw, "error": str(exc)})
    levels = []
    rpms = []
    rec.reset(cli=True, files={"status.json": AUTO})
    for desktop in (False, True):
        ctl = t.SmartFanController(desktop=desktop)
        for current in range(4):
            row = []
            for temp10 in range(600, 1001, 5):
                row.append(ctl._desired_level_for_temp(temp10 / 10.0, current))
            levels.append({"desktop": desktop, "current_level": current,
                           "temps_from_c": 60.0, "step_c": 0.5, "levels": row})
        for level in range(0, 4):
            rpms.append({"desktop": desktop, "level": level,
                         "rpm": ctl._target_rpm_for_level(level)})
        if not desktop:
            status = rec.normalize(ctl.status())
    return {
        "fan_modes": modes,
        "smart_levels": levels,
        "smart_target_rpm": {"status_json": AUTO, "cases": rpms},
        "smart_initial_status": status,
    }


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                              capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "fixtures")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    rec = Recorder()
    args.out.mkdir(parents=True, exist_ok=True)
    names = []
    try:
        for spec in scenarios():
            if args.only and spec["name"] not in args.only:
                continue
            fixture = run_scenario(rec, spec)
            (args.out / f"{spec['name']}.json").write_text(dumps(fixture) + "\n")
            names.append(spec["name"])
            print(f"recorded {spec['name']}", file=sys.stderr)
        if not args.only:
            (args.out / "pure.json").write_text(dumps(pure_cases(rec)) + "\n")
            (args.out / "index.json").write_text(dumps({
                "python_commit": git_head(),
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "scenarios": names,
            }) + "\n")
    finally:
        shutil.rmtree(rec.root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
