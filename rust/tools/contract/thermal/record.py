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

except for the ``route-*`` scenarios, which call the server's
``POST /v1/mtplx/thermal/fan_mode`` endpoint over a fake server state and so
import ``mtplx.server.openai``: record those, and the full set, with the MTPLX
runtime venv's Python (``"$HOME/Library/Application
Support/MTPLX/runtime-venv/bin/python" -I ...``).

It writes one JSON file per scenario into ``fixtures/`` beside this script,
plus ``index.json``. Paths under the temporary directory are written as
``$T``, audit-log timestamps as ``$TS``, the recorder's own pid as
``$SELF_PID``, and the max marker's random owner token and start time as
``$TOKEN`` and ``$STARTED``.

The ``install-*`` scenarios run the ThermalForge installers and the
passwordless-sudoers rule against further stubs (``visudo``, ``security``,
``git``, ``swift``, ``brew``, and ``sudo`` answering ``sudo-NAME.rc``) with
a ``PATH`` made only of directories inside the temporary directory, the
sudoers fragment and temporary files moved there too, and
``/usr/bin/security``'s existence answered from inside it. Their first call,
``install_prepare``, builds that sandbox and refuses to go on unless every
tool and every written path resolves inside the temporary directory; while
they run, any ``subprocess.run`` of a program or in a directory outside it
stops the recording. Their environment values may name the temporary
directory as ``$T``, and the random name of the visudo check file is written
as ``mtplx-sudoers-$RANDOM.check``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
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


class SubprocessSpy:
    """``mtplx.thermal``'s view of ``subprocess``: ``Popen`` (only the sidecar
    spawn uses it) records its argv and starts nothing; ``run`` asks the
    ``guard``, when one is set, before it runs anything; the rest is the real
    module."""

    def __init__(self, real: Any) -> None:
        self.real = real
        self.popens: list[list[str]] = []
        self.guard: Callable[[Any, dict[str, Any]], None] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        if self.guard is not None:
            self.guard(args[0] if args else kwargs.get("args"), kwargs)
        return self.real.run(*args, **kwargs)

    def Popen(self, cmd: list[str], **_kwargs: Any) -> None:  # noqa: N802
        self.popens.append([str(part) for part in cmd])

    def take(self) -> list[list[str]]:
        """The spawned argvs after the interpreter and ``-m <module>``, with
        the owner token masked."""
        out = []
        for cmd in self.popens:
            args = cmd[3:]
            if "--owner-token" in args:
                args[args.index("--owner-token") + 1] = "$TOKEN"
            out.append(args)
        self.popens.clear()
        return out


class PathSpy:
    """``os.path`` whose ``exists`` answers for each redirected path from its
    stand-in; the rest is the real module."""

    def __init__(self, real: Any, redirects: dict[str, str]) -> None:
        self.real = real
        self.redirects = redirects

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)

    def exists(self, path: Any) -> bool:
        return self.real.exists(self.redirects.get(str(path), path))


class OsSpy:
    """``mtplx.thermal``'s view of ``os`` during the install-* scenarios:
    ``os.path.exists`` of an absolute system-tool fallback Python names (see
    ``SYSTEM_FALLBACKS``) looks inside the sandbox; the rest is the real
    module."""

    def __init__(self, real: Any, redirects: dict[str, str]) -> None:
        self.real = real
        self.path = PathSpy(real.path, redirects)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)


# The install-* scenarios' sandbox: the stubs PATH may find in $T/tools, the
# few utilities the stub scripts need in $T/sysbin (links, so PATH holds no
# directory outside the sandbox), and the system paths Python names
# literally, answered from inside the sandbox.
INSTALL_TOOLS = ("visudo", "security", "git", "swift", "brew")
SYSBIN = {
    "cat": "/bin/cat",
    "cp": "/bin/cp",
    "mkdir": "/bin/mkdir",
    "dirname": "/usr/bin/dirname",
    "sed": "/usr/bin/sed",
    "tr": "/usr/bin/tr",
}
SYSTEM_FALLBACKS = {"/usr/bin/security": "sys/security"}
CHECKED_TOOLS = ("sudo", *INSTALL_TOOLS, "thermalforge", "tgpro", "tgpro-cli")
SUDOERS_CHECK_NAME = re.compile(r"mtplx-sudoers-[a-z0-9_]{8}\.check")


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
        # The sudoers fragment is only ever an argument to the stub sudo and
        # security, which run nothing; it still names a sandbox path.
        thermal.SUDOERS_FILE = str(self.root / "sudoers.d" / "mtplx-thermalforge")
        self.installing = False
        self.saved_tempdir: Any = None
        self.real_stdin_is_tty = thermal._stdin_is_tty
        # The lifecycle hooks spawn a sidecar and install atexit and signal
        # handlers. Here they spawn nothing: the spy keeps the sidecar's
        # argv, and the handlers are never installed in this process.
        self.spy = SubprocessSpy(subprocess)
        thermal.subprocess = self.spy
        thermal.atexit = types.SimpleNamespace(register=lambda _func: None)
        thermal.signal = types.SimpleNamespace(
            SIGINT=signal.SIGINT, SIGTERM=signal.SIGTERM, SIGHUP=signal.SIGHUP,
            SIG_DFL=signal.SIG_DFL, signal=lambda _sig, _handler: None,
        )
        self.cleanup: Any = None
        self.session: Any = None
        self.smart: Any = None
        self.route: Any = None
        self.session_log: list[str] = []
        self.check_isolated()

    def stop_smart(self) -> None:
        """End a scenario's smart-fan worker so it cannot act in the next one."""
        ctl = self.smart
        self.smart = None
        self.route = None
        if ctl is None:
            return
        with ctl._cond:
            ctl._shutdown = True
            ctl._cond.notify_all()
        if ctl._worker is not None:
            ctl._worker.join(timeout=60)

    def check_isolated(self) -> None:
        """Refuse to go on unless every fan-control path is inside the temp dir."""
        t = self.thermal
        root = str(self.root)
        problems = []
        if not str(t.MTPLX_THERMALFORGE_PATH).startswith(root):
            problems.append(f"MTPLX_THERMALFORGE_PATH={t.MTPLX_THERMALFORGE_PATH}")
        if not str(t.MAX_MARKER_FILE).startswith(root):
            problems.append(f"MAX_MARKER_FILE={t.MAX_MARKER_FILE}")
        for name in ("THERMALFORGE_DAEMON_SOCKET", "THERMALFORGE_LEGACY_DAEMON_SOCKET",
                     "SUDOERS_FILE"):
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
        for path in (self.log, self.thermal.MAX_MARKER_FILE, self.sidecar_log):
            if Path(path).exists():
                Path(path).unlink()
        self.thermal.detect_thermal_control.cache_clear()
        self.cleanup = None
        self.session = None
        self.session_log.clear()
        self.spy.popens.clear()

    @property
    def sidecar_log(self) -> Path:
        return self.home / ".mtplx" / "logs" / "thermal-sidecar.log"

    def sidecar_lines(self) -> list[str]:
        """The sidecar log's lines with the local timestamp and pid masked."""
        out = []
        for line in self.drain(self.sidecar_log):
            _stamp, _pid, message = line.split(" ", 2)
            out.append(f"$STAMP pid=$PID {message}")
        return out

    def drain(self, path: Path) -> list[str]:
        if not path.exists():
            return []
        lines = path.read_text().splitlines()
        path.write_text("")
        return lines

    def normalize(self, value: Any) -> Any:
        if isinstance(value, str):
            value = SUDOERS_CHECK_NAME.sub("mtplx-sudoers-$RANDOM.check", value)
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

    # -- the install-* sandbox -------------------------------------------

    def expand(self, value: Any) -> Any:
        """A fixture value with ``$T`` as the temporary directory."""
        return value.replace("$T", str(self.root)) if isinstance(value, str) else value

    def inside(self, path: Any) -> bool:
        text = str(path)
        root = str(self.root)
        return text == root or text.startswith(root + "/")

    def install_prepare(
        self,
        *,
        tools: list[str] | None = None,
        sudoers_present: bool = False,
        build_checkout: bool = False,
        readonly_bin: bool = False,
    ) -> None:
        """The install-* scenarios' sandbox, then the isolation check.

        ``tools`` are the stubs PATH finds in ``$T/tools`` (all of
        ``INSTALL_TOOLS`` by default); ``$T/payload/thermalforge`` is the
        stand-in the bundle, the build and brew provide; ``~/.mtplx/bin``
        gets the stub-state-dir a copied stand-in answers from."""
        self.install_teardown()
        t = self.thermal
        self.installing = True
        for name in ("tmp", "sysbin", "tools", "payload", "sys"):
            (self.root / name).mkdir()
        for name, target in SYSBIN.items():
            (self.root / "sysbin" / name).symlink_to(target)
        for name in INSTALL_TOOLS if tools is None else tools:
            shutil.copy2(STUB_DIR / name, self.root / "tools" / name)
        (self.root / "tools" / "stub-state-dir").write_text(str(self.state))
        shutil.copy2(STUB_DIR / "thermalforge", self.root / "payload" / "thermalforge")
        bin_dir = self.cli.parent
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "stub-state-dir").write_text(str(self.state))
        if sudoers_present:
            sudoers = Path(t.SUDOERS_FILE)
            sudoers.parent.mkdir(parents=True, exist_ok=True)
            sudoers.write_text("tester ALL=(root) NOPASSWD: /x\n")
        if build_checkout:
            (self.home / ".mtplx" / "build" / "ThermalForge" / ".git").mkdir(parents=True)
        if readonly_bin:
            os.chmod(bin_dir, 0o555)
        self.saved_tempdir = tempfile.tempdir
        tempfile.tempdir = str(self.root / "tmp")
        t.os = OsSpy(os, {
            system: str(self.root / inside) for system, inside in SYSTEM_FALLBACKS.items()
        })
        self.spy.guard = self.install_guard
        self.check_install_isolated()

    def install_teardown(self) -> None:
        """Undo ``install_prepare``; nothing when no install scenario ran."""
        if not self.installing:
            return
        t = self.thermal
        self.installing = False
        self.spy.guard = None
        t.os = os
        t._stdin_is_tty = self.real_stdin_is_tty
        tempfile.tempdir = self.saved_tempdir
        bin_dir = self.cli.parent
        if bin_dir.is_dir():
            os.chmod(bin_dir, 0o755)
        for name in ("tmp", "sysbin", "tools", "payload", "sys", "sudoers.d", "brew"):
            shutil.rmtree(self.root / name, ignore_errors=True)
        shutil.rmtree(self.home / ".mtplx" / "build", ignore_errors=True)

    def install_guard(self, cmd: Any, kwargs: dict[str, Any]) -> None:
        """Stop the recording before ``subprocess.run`` runs a program, or
        in a directory, outside the sandbox."""
        program = str(cmd[0]) if cmd else ""
        resolved = program if "/" in program else shutil.which(program)
        problems = []
        if resolved is not None and not self.inside(resolved):
            problems.append(f"program {resolved}")
        cwd = kwargs.get("cwd")
        if cwd is not None and not self.inside(cwd):
            problems.append(f"cwd {cwd}")
        if problems:
            raise SystemExit("refusing to run outside the sandbox: " + "; ".join(problems))

    def check_install_isolated(self) -> None:
        """Refuse to go on unless every tool the installers may run and every
        path they may write resolves inside the temp dir."""
        t = self.thermal
        problems = []
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            if entry and not self.inside(entry):
                problems.append(f"PATH entry {entry}")
        for tool in CHECKED_TOOLS:
            found = shutil.which(tool)
            if found is not None and not self.inside(found):
                problems.append(f"{tool} resolves to {found}")
        bundled = os.path.expanduser(os.environ.get("MTPLX_BUNDLED_THERMALFORGE", "").strip())
        written = {
            "SUDOERS_FILE": t.SUDOERS_FILE,
            "tempfile.gettempdir()": tempfile.gettempdir(),
            "THERMALFORGE_BUILD_DIR": os.path.expanduser(t.THERMALFORGE_BUILD_DIR),
            "MTPLX_THERMALFORGE_DIR": t.MTPLX_THERMALFORGE_DIR,
            "MTPLX_THERMALFORGE_PATH": t.MTPLX_THERMALFORGE_PATH,
            "MAX_MARKER_FILE": t.MAX_MARKER_FILE,
            "thermal control log": t.thermal_control_log_path()[0],
            **({"MTPLX_BUNDLED_THERMALFORGE": bundled} if bundled else {}),
            **{f"stand-in for {system}": t.os.path.redirects[system]
               for system in SYSTEM_FALLBACKS},
        }
        for name, path in written.items():
            if not self.inside(path):
                problems.append(f"{name}={path}")
        if problems:
            raise SystemExit("refusing to record, not isolated: " + "; ".join(problems))

    def install_tree(self) -> list[str]:
        """What the installers left: every directory (with a trailing ``/``)
        and file under ``~/.mtplx/bin``, ``~/.mtplx/build``, the sudoers
        directory and the brew prefix, as ``$T`` paths, sorted."""
        out = []
        mtplx = self.home / ".mtplx"
        for base in (mtplx / "bin", mtplx / "build", self.root / "sudoers.d",
                     self.root / "brew"):
            if not base.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                here = Path(dirpath)
                out += [f"{self.normalize(str(here / name))}/" for name in dirnames]
                out += [self.normalize(str(here / name)) for name in filenames]
        return sorted(out)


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


FAR_FUTURE = 4102444800.0  # 2100-01-01T00:00:00Z
MAX_MARKER = {"pid": DEAD_PID, "owner_token": "abc", "started_at": 1.5, "binary": "$CLI"}
LIVE_MARKER = {"pid": "$SELF_PID", "owner_token": "abc", "started_at": 1.5, "binary": "$CLI"}
SESSION_RAMP = {"require_actual_ramp": True, "actual_ramp_timeout_s": 0.3}


def lifecycle_scenarios() -> list[dict[str, Any]]:
    """The max-session lifecycle: marker leases, reload handoffs, the cleanup
    hooks, ``MaxSession`` and the sidecar."""
    restores = {"status.json": MAX_RAMPED, "after-auto.json": AUTO}
    session_files = {"status.json": AUTO, "after-max.json": MAX_RAMPED, "after-auto.json": AUTO}
    me = "$SELF_PID"
    return [
        scenario("owner-lease", files={"status.json": AUTO}, calls=[
            ("set_overdrive_fan_owner", {"owner_pid": me, "owner_token": "od1",
                                         "ttl_seconds": 150.0, "now": 1000.0}),
            ("marker_raw", {}),
            ("has_active_overdrive_fan_owner", {"now": 1100.0}),
            ("has_active_overdrive_fan_owner", {"now": 1200.0}),
            ("clear_overdrive_fan_owner", {"owner_pid": me, "owner_token": "other"}),
            ("clear_overdrive_fan_owner", {"owner_pid": DEAD_PID, "owner_token": "od1"}),
            ("clear_overdrive_fan_owner", {"owner_pid": me, "owner_token": "od1"}),
            ("marker_exists", {}),
            ("clear_overdrive_fan_owner", {"owner_pid": me}),
        ]),
        scenario("owner-lease-over-max", files={"status.json": AUTO}, marker=LIVE_MARKER, calls=[
            ("set_overdrive_fan_owner", {"owner_pid": DEAD_PID, "ttl_seconds": 0.0,
                                         "now": 1000.0}),
            ("marker_raw", {}),
            ("has_active_overdrive_fan_owner", {"now": 1000.0}),
            ("set_overdrive_fan_owner", {"owner_pid": me, "owner_token": "od2",
                                         "ttl_seconds": -1.0, "now": 1000.0}),
            ("set_overdrive_fan_owner", {"owner_pid": me, "ttl_seconds": 30.0, "now": 1000.0}),
            ("marker_raw", {}),
            ("has_active_overdrive_fan_owner", {"now": 1000.0}),
            ("clear_overdrive_fan_owner", {"owner_pid": me}),
            ("marker_raw", {}),
        ]),
        scenario("owner-lease-odd-pids", files={"status.json": AUTO}, marker={
            "overdrive_owner_pid": float(DEAD_PID), "overdrive_owner_expires_at": 5000.5,
            "note": "x",
        }, calls=[
            ("has_active_overdrive_fan_owner", {"now": 1000.0}),
            ("clear_overdrive_fan_owner", {"owner_pid": me}),
            ("clear_overdrive_fan_owner", {"owner_pid": DEAD_PID}),
            ("marker_raw", {}),
        ]),
        scenario("owner-lease-bool-pid", files={"status.json": AUTO}, marker={
            "overdrive_owner_pid": True, "overdrive_owner_expires_at": FAR_FUTURE,
        }, calls=[
            ("has_active_overdrive_fan_owner", {"now": 1000.0}),
            ("clear_overdrive_fan_owner", {"owner_pid": 1}),
            ("marker_raw", {}),
        ]),
        scenario("handoff", files={"status.json": AUTO}, calls=[
            ("arm_max_reload_handoff", {"next_mode": "Overdrive ", "grace_seconds": 120.0,
                                        "handoff_token": "t1", "now": 1000.0}),
            ("marker_raw", {}),
            ("reload_handoff_remaining_s", {"now": 1030.0}),
            ("has_active_reload_handoff", {"now": 1030.0}),
            ("has_active_reload_handoff", {"now": 1061.0}),
            ("clear_max_reload_handoff", {"handoff_token": "wrong"}),
            ("clear_max_reload_handoff", {"handoff_token": "t1"}),
            ("marker_exists", {}),
            ("clear_max_reload_handoff", {}),
            ("arm_max_reload_handoff", {"next_mode": "default", "now": 1000.0}),
            ("arm_max_reload_handoff", {"next_mode": "", "now": 1000.0}),
            ("arm_max_reload_handoff", {"next_mode": "max", "grace_seconds": 0.0,
                                        "now": 1000.0}),
            ("arm_max_reload_handoff", {"next_mode": "max", "grace_seconds": -5.0,
                                        "now": 1000.0}),
            ("arm_max_reload_handoff", {"next_mode": "performance", "grace_seconds": 5.0,
                                        "handoff_token": "  t2  ", "now": 2000.0}),
            ("arm_max_reload_handoff", {"next_mode": "MAX", "handoff_token": "",
                                        "now": 3000.0}),
            ("marker_raw", {}),
            ("clear_max_reload_handoff", {}),
            ("marker_exists", {}),
        ]),
        scenario("handoff-over-max", files=restores, marker=MAX_MARKER, calls=[
            ("arm_max_reload_handoff", {"next_mode": "max", "grace_seconds": 30.0,
                                        "handoff_token": "t3"}),
            ("check_and_recover_stale_max", {}),
            ("marker_exists", {}),
            ("clear_max_reload_handoff", {"handoff_token": "t3"}),
            ("marker_raw", {}),
            ("check_and_recover_stale_max", {}),
            ("marker_exists", {}),
        ]),
        scenario("owned-by", files={"status.json": AUTO}, marker=LIVE_MARKER, calls=[
            ("max_marker_owned_by", {"marker": "default", "owner_token": None}),
            ("max_marker_owned_by", {"marker": "default", "owner_token": "abc"}),
            ("max_marker_owned_by", {"marker": "default", "owner_token": "zzz"}),
            ("max_marker_owned_by", {"marker": "none", "owner_token": "abc"}),
            ("max_marker_owned_by", {"marker": "missing", "owner_token": "abc"}),
            ("max_marker_owned_by", {"marker": "none", "owner_token": ""}),
        ]),
        scenario("hooks-restore", files=restores, calls=[
            ("install_max_lifecycle_hooks", {}),
            ("read_max_marker", {}),
            ("lifecycle_cleanup", {}),
            ("marker_exists", {}),
            ("lifecycle_cleanup", {}),
        ]),
        scenario("hooks-owner-changed", files=restores, calls=[
            ("install_max_lifecycle_hooks", {}),
            ("write_max_marker", {}),
            ("lifecycle_cleanup", {}),
            ("marker_exists", {}),
        ]),
        scenario("hooks-marker-gone", files=restores, calls=[
            ("install_max_lifecycle_hooks", {}),
            ("clear_max_marker", {}),
            ("lifecycle_cleanup", {}),
        ]),
        scenario("hooks-handoff", files=restores, calls=[
            ("install_max_lifecycle_hooks", {}),
            ("arm_max_reload_handoff", {"next_mode": "max", "grace_seconds": 30.0,
                                        "handoff_token": "t4"}),
            ("lifecycle_cleanup", {}),
            ("marker_exists", {}),
        ]),
        scenario("hooks-restore-rejected", files={
            "status.json": MAX_RAMPED, "auto.rc": "3", "auto.err": "error: busy",
        }, calls=[
            ("install_max_lifecycle_hooks", {}),
            ("lifecycle_cleanup", {}),
            ("marker_exists", {}),
        ]),
        scenario("hooks-no-tool", cli=False, calls=[
            ("install_max_lifecycle_hooks", {}),
            ("read_max_marker", {}),
            ("lifecycle_cleanup", {}),
            ("marker_exists", {}),
        ]),
        scenario("hooks-forbidden", files=restores,
                 env={"MTPLX_THERMALFORGE_FORBID_LIVE": "1"}, calls=[
            ("install_max_lifecycle_hooks", {}),
            ("lifecycle_cleanup", {}),
            ("marker_exists", {}),
        ]),
        scenario("session-ok", files=session_files, calls=[
            ("max_session_start", SESSION_RAMP),
            ("max_session_reassert_once", {}),
            ("max_session_suspend", {"suspended": True}),
            ("max_session_reassert_once", {}),
            ("max_session_suspend", {"suspended": False}),
            ("max_session_stop", {}),
            ("marker_exists", {}),
            ("max_session_reassert_once", {}),
        ]),
        scenario("session-suspended-start", files=session_files, calls=[
            ("max_session_start", {**SESSION_RAMP, "reassert_suspended": True}),
            ("max_session_reassert_once", {}),
            ("max_session_stop", {}),
        ]),
        scenario("session-max-rejected", files={
            "status.json": AUTO, "max.rc": "1", "max.err": "error: SMC write failed",
        }, calls=[
            ("max_session_start", SESSION_RAMP),
            ("marker_exists", {}),
            ("max_session_stop", {}),
        ]),
        scenario("session-no-tool", cli=False, calls=[
            ("max_session_start", SESSION_RAMP),
            ("max_session_stop", {}),
        ]),
        scenario("session-reassert-skips", files=session_files, calls=[
            ("max_session_start", SESSION_RAMP),
            ("set_overdrive_fan_owner", {"owner_pid": me, "owner_token": "od"}),
            ("max_session_reassert_once", {}),
            ("clear_overdrive_fan_owner", {"owner_pid": me, "owner_token": "od"}),
            ("write_max_marker", {}),
            ("max_session_reassert_once", {}),
            ("max_session_stop", {}),
            ("marker_exists", {}),
        ]),
        scenario("session-external-lock", files=session_files, hold_lock=True, calls=[
            ("max_session_start", SESSION_RAMP),
            ("max_session_reassert_once", {}),
            ("max_session_stop", {}),
        ]),
        scenario("session-stale-recovery", files={
            "status.json": MAX_RAMPED, "after-auto.json": AUTO, "after-max.json": MAX_RAMPED,
        }, marker=MAX_MARKER, calls=[
            ("max_session_start", SESSION_RAMP),
            ("max_session_stop", {}),
        ]),
        scenario("session-handoff-adopt", files=session_files, marker={
            **MAX_MARKER,
            "reload_handoff": {"token": "h", "next_mode": "max", "expires_at": FAR_FUTURE},
        }, calls=[
            ("max_session_start", SESSION_RAMP),
            ("read_max_marker", {}),
            ("max_session_stop", {}),
        ]),
        scenario("session-stop-unstarted", files=restores, marker={
            **MAX_MARKER,
            "reload_handoff": {"token": "h", "next_mode": "max", "expires_at": FAR_FUTURE},
        }, calls=[
            ("max_session_stop", {}),
            ("clear_max_reload_handoff", {}),
            ("max_session_stop", {}),
            ("marker_exists", {}),
        ]),
        scenario("sidecar-daemon", cli=True, files=restores, marker=MAX_MARKER,
                 daemon={"replies": {"auto": {"ok": True}, "status": {"ok": True}},
                         "after": {"auto": AUTO}},
                 calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
        scenario("sidecar-daemon-refuses", files=restores, marker=MAX_MARKER, sudo="allow",
                 daemon={"replies": {"auto": {"ok": False, "error": "denied"}}, "after": {}},
                 calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
        scenario("sidecar-sudo", files=restores, marker=MAX_MARKER, sudo="allow",
                 calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
        scenario("sidecar-sudo-denied", files=restores, marker=MAX_MARKER,
                 calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
        scenario("sidecar-sudo-fails", files={
            "status.json": MAX_RAMPED, "auto.rc": "3", "auto.err": "error: busy",
        }, marker=MAX_MARKER, sudo="allow",
                 calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
        scenario("sidecar-unverified", files={
            "status.json": MAX_RAMPED, "after-auto.json": LOW_MANUAL,
        }, marker=MAX_MARKER, sudo="allow",
                 calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
        scenario("sidecar-not-owner", files=restores, marker=MAX_MARKER, sudo="allow",
                 calls=[("sidecar_main", {"owner_token": "newer"}), ("marker_exists", {})]),
        scenario("sidecar-expired-handoff", files=restores, sudo="allow", marker={
            **MAX_MARKER,
            "reload_handoff": {"token": "h", "next_mode": "max", "expires_at": 10.0},
        }, calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
        scenario("sidecar-lease-over", files=restores, marker=MAX_MARKER, sudo="allow",
                 calls=[("sidecar_main", {"parent_pid": me, "owner_token": "newer"}),
                        ("marker_exists", {})]),
        scenario("sidecar-lifetime", files=restores, marker=MAX_MARKER, sudo="allow",
                 calls=[("sidecar_main", {"parent_pid": me, "owner_token": "abc",
                                          "max_lifetime_seconds": 0.0}),
                        ("marker_exists", {})]),
        scenario("sidecar-legacy", files=restores, sudo="allow",
                 calls=[("sidecar_main", {}), ("marker_exists", {})]),
        scenario("sidecar-no-marker", files=restores,
                 calls=[("sidecar_main", {"marker": None})]),
        scenario("sidecar-forbidden", files=restores, marker=MAX_MARKER, sudo="allow",
                 env={"MTPLX_THERMALFORGE_FORBID_LIVE": "1"},
                 calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
        scenario("sidecar-external-lock", files=restores, marker=MAX_MARKER, hold_lock=True,
                 calls=[("sidecar_main", {"owner_token": "abc"}), ("marker_exists", {})]),
    ]


def with_temps(base: dict[str, Any], temps: dict[str, float] | None) -> dict[str, Any]:
    out = {"fans": base["fans"]}
    if temps is not None:
        out["temperatures"] = temps
    return out


HOT = {"TCMz": 95.0}
WARM = {"TCMz": 75.0}
COOL = {"TCMz": 60.0}


def smart_scenarios() -> list[dict[str, Any]]:
    """The smart fan controller, driven like the server drives it.

    Each ``smart_run`` is one stretch of steps whose stub calls are drained
    together, ending where the worker has settled, so the comparison never
    depends on how the worker's steps interleave with the caller's."""
    hot = {
        "status.json": with_temps(AUTO, HOT),
        "after-max.json": with_temps(MAX_RAMPED, HOT),
        "after-auto.json": with_temps(AUTO, COOL),
    }
    begin = {"op": "begin", "request_id": "r1"}
    ramped = [
        begin,
        {"op": "wait_for_ramp", "timeout_s": 10.0},
        {"op": "wait_until", "field": "actual_ramp_verified", "value": True, "timeout_s": 10.0},
    ]
    stepped = [begin, {"op": "wait_for_step", "timeout_s": 10.0}, {"op": "status"}]
    end_wait = {"op": "end", "request_id": "r1", "wait_for_restore": True}
    settle = {"op": "wait_until", "field": "current_level", "value": 0, "timeout_s": 20.0}

    def run(*steps: dict[str, Any]) -> Call:
        return ("smart_run", {"steps": list(steps)})

    quick = ("smart_new", {"restore_delay_s": 0.0})
    return [
        scenario("smart-hot-ramp", files=hot, calls=[
            quick,
            run(*ramped, {"op": "status"}),
            run(end_wait),
            ("marker_exists", {}),
            ("smart_log", {}),
            ("smart_sidecars", {}),
        ]),
        scenario("smart-cool", files={"status.json": with_temps(AUTO, COOL)}, calls=[
            ("smart_new", {}),
            run(*stepped),
            run(end_wait),
            ("marker_exists", {}),
            ("smart_log", {}),
        ]),
        scenario("smart-warm-step", files={
            "status.json": with_temps(AUTO, WARM),
            "after-set.tmpl": SET_TEMPLATE,
            "after-auto.json": with_temps(AUTO, COOL),
        }, calls=[
            quick,
            run(*stepped),
            run(end_wait),
            ("marker_exists", {}),
            ("smart_log", {}),
        ]),
        scenario("smart-step-fails", files={
            "status.json": with_temps(AUTO, WARM),
            "set.rc": "1", "set.err": "error: SMC write failed",
            "after-auto.json": with_temps(AUTO, COOL),
        }, calls=[
            quick,
            run(*stepped),
            run(end_wait),
            ("marker_exists", {}),
            ("smart_log", {}),
        ]),
        scenario("smart-sensorless-now", files={
            "status.json": with_temps(AUTO, None),
            "after-max.json": with_temps(MAX_RAMPED, None),
            "after-auto.json": with_temps(AUTO, None),
        }, env={"MTPLX_SMART_FAN_SENSORLESS_DELAY_S": "0"}, calls=[
            quick,
            run(*ramped),
            run(end_wait),
            ("smart_log", {}),
        ]),
        scenario("smart-sensorless-wait", files={"status.json": with_temps(AUTO, None)}, calls=[
            ("smart_new", {}),
            run(*stepped),
            run(end_wait),
        ]),
        scenario("smart-ramp-fails", files={
            "status.json": with_temps(AUTO, HOT),
            "max.rc": "1", "max.err": "error: SMC write failed",
            "after-auto.json": with_temps(AUTO, COOL),
        }, calls=[
            quick,
            run(begin, {"op": "wait_for_ramp", "timeout_s": 10.0}, {"op": "status"}),
            run(end_wait),
            ("marker_exists", {}),
            ("smart_log", {}),
        ]),
        scenario("smart-detach", files=hot, calls=[
            quick,
            run(*ramped),
            run({"op": "detach"}, {"op": "status"}),
            ("marker_exists", {}),
            run({"op": "restore_now", "wait": True}),
            ("smart_log", {}),
        ]),
        scenario("smart-restore-now", files=hot, calls=[
            quick,
            run(*ramped),
            run({"op": "restore_now", "wait": True}),
            ("marker_exists", {}),
            ("smart_log", {}),
        ]),
        scenario("smart-restore-fails", files={
            **hot, "auto.rc": "3", "auto.err": "error: busy",
        }, calls=[
            quick,
            run(*ramped),
            run(end_wait),
            ("marker_exists", {}),
            ("smart_log", {}),
        ]),
        scenario("smart-soak-cooled", files={
            **hot, "after-max.json": with_temps(MAX_RAMPED, {"TCMz": 70.0}),
        }, calls=[
            quick,
            run(*ramped),
            run({"op": "end", "request_id": "r1", "wait_for_restore": False}, settle,
                {"op": "status"}),
            ("smart_log", {}),
        ]),
        scenario("smart-soak-hold-cap", files=hot,
                 env={"MTPLX_SMART_FAN_SOAK_HOLD_CAP_S": "1.5"}, calls=[
            quick,
            run(*ramped),
            run({"op": "end", "request_id": "r1", "wait_for_restore": False}, settle,
                {"op": "status"}),
            ("smart_log", {}),
        ]),
        scenario("smart-stale-lease", files={"status.json": with_temps(AUTO, COOL)},
                 env={"MTPLX_SMART_FAN_STALE_LEASE_S": "0.01"}, calls=[
            ("smart_new", {"activity_probe": "idle"}),
            run({"op": "begin", "request_id": "leaky"},
                {"op": "wait_until", "field": "stale_leases_reconciled", "value": 1,
                 "timeout_s": 30.0},
                {"op": "status"}),
            ("smart_log", {}),
        ]),
        scenario("smart-overlap", files={"status.json": with_temps(AUTO, COOL)}, calls=[
            ("smart_new", {}),
            run(begin, begin, {"op": "begin", "request_id": "r2"},
                {"op": "end", "request_id": "r1", "wait_for_restore": False},
                {"op": "wait_for_step", "timeout_s": 10.0}, {"op": "status"}),
            run({"op": "end", "request_id": "r2", "wait_for_restore": True},
                {"op": "end", "request_id": "", "wait_for_restore": True}),
        ]),
        scenario("smart-env", files={"status.json": with_temps(AUTO, COOL)}, env={
            "MTPLX_SMART_FAN_SOAK_RELEASE_C": " 80.5 ",
            "MTPLX_SMART_FAN_SOAK_HOLD_CAP_S": "-3",
            "MTPLX_SMART_FAN_STALE_LEASE_S": "bogus",
            "MTPLX_SMART_FAN_SENSORLESS_DELAY_S": "1e1",
        }, calls=[("smart_new", {})]),
    ]


LATENCY = re.compile(r"\d+\.\d+s\b")


def mask_smart(status: dict[str, Any]) -> dict[str, Any]:
    out = dict(status)
    for key in ("ramp_latency_s", "actual_ramp_latency_s", "last_transition_at"):
        if out.get(key) is not None:
            out[key] = "$SET"
    return out


def smart_step(ctl: Any, step: dict[str, Any]) -> Any:
    op = step["op"]
    if op == "begin":
        return mask_smart(ctl.begin_request(step["request_id"]))
    if op == "end":
        result = ctl.end_request(step["request_id"], wait_for_restore=step["wait_for_restore"])
        return mask_smart(result) if step["wait_for_restore"] else None
    if op == "wait_for_ramp":
        return ctl.wait_for_ramp(step["timeout_s"])
    if op == "wait_for_step":
        return ctl.wait_for_step(step["timeout_s"])
    if op == "wait_until":
        deadline = time.monotonic() + step["timeout_s"]
        while time.monotonic() < deadline:
            if ctl.status().get(step["field"]) == step["value"]:
                return True
            time.sleep(0.02)
        return False
    if op == "status":
        return mask_smart(ctl.status())
    if op == "detach":
        return ctl.detach()
    if op == "restore_now":
        result = ctl.restore_now(wait=step["wait"])
        return mask_smart(result) if step["wait"] else None
    raise SystemExit(f"unknown smart step {op}")


def smart_call(rec: Recorder, fn: str, args: dict[str, Any]) -> tuple[bool, Any]:
    """The smart-fan fixture functions; ``(False, None)`` for any other."""
    if not fn.startswith("smart_"):
        return False, None
    if fn == "smart_new":
        probe = {"idle": lambda: False, "busy": lambda: True}.get(args.get("activity_probe"))
        kwargs = {key: value for key, value in args.items() if key != "activity_probe"}
        rec.smart = rec.thermal.SmartFanController(
            log=rec.session_log.append, activity_probe=probe, desktop=False, **kwargs,
        )
        return True, mask_smart(rec.smart.status())
    if fn == "smart_run":
        return True, [smart_step(rec.smart, step) for step in args["steps"]]
    if fn == "smart_log":
        lines = [LATENCY.sub("$Ns", line) for line in rec.session_log]
        rec.session_log.clear()
        return True, lines
    if fn == "smart_sidecars":
        return True, rec.spy.take()
    raise SystemExit(f"unknown smart fixture function {fn}")


def route_scenarios() -> list[dict[str, Any]]:
    """The server's fan_mode route and smart leases, over a fake server state.

    ``route_new`` builds the state ``ServerState`` would hold (its mode, the
    scenario's smart controller, no Overdrive governor); ``route_run`` steps
    switch modes through the route's own endpoint, take and end leases the
    way the arrival middleware does, and read the mode, the lease fence and
    the health report's boost flag."""
    cooled = {
        "status.json": with_temps(AUTO, HOT),
        "after-max.json": with_temps(MAX_RAMPED, {"TCMz": 70.0}),
        "after-auto.json": with_temps(AUTO, COOL),
    }
    quick = ("smart_new", {"restore_delay_s": 0.0})

    def run(*steps: dict[str, Any]) -> Call:
        return ("route_run", {"steps": list(steps)})

    def switch(mode: str, **extra: Any) -> dict[str, Any]:
        return {"op": "fan_mode", "body": {"mode": mode, **extra}}

    look = [{"op": "mode"}, {"op": "fenced"}, {"op": "boost"}]
    ramped = [
        {"op": "lease_begin", "request_id": "r1"},
        {"op": "wait_for_ramp", "timeout_s": 10.0},
        {"op": "wait_until", "field": "actual_ramp_verified", "value": True, "timeout_s": 10.0},
    ]
    settle = {"op": "wait_until", "field": "current_level", "value": 0, "timeout_s": 20.0}
    return [
        scenario("route-smart-lease", files=cooled, calls=[
            quick,
            ("route_new", {}),
            run({"op": "lease_begin", "request_id": "r0"}, switch("smart"), *look, *ramped,
                {"op": "boost"}, {"op": "status"}),
            run({"op": "lease_end", "request_id": "r1"}, settle, *look, {"op": "status"}),
            ("marker_exists", {}),
            ("smart_log", {}),
        ]),
        scenario("route-max-and-back", files=cooled, calls=[
            quick,
            ("route_new", {}),
            run(switch("smart"), *ramped),
            run(switch("max"), *look, {"op": "lease_begin", "request_id": "r2"},
                {"op": "status"}),
            ("marker_exists", {}),
            run(switch("smart"), *look, {"op": "status"}),
            run(switch("default"), *look),
            ("smart_log", {}),
        ]),
        scenario("route-max-fails", files={
            "status.json": with_temps(AUTO, COOL),
            "max.rc": "1", "max.err": "error: SMC write failed",
        }, calls=[
            quick,
            ("route_new", {"mode": "smart"}),
            run(switch("max", require_actual_ramp=True, timeout_s=0.5), *look,
                {"op": "lease_begin", "request_id": "r1"}, {"op": "status"},
                {"op": "lease_end", "request_id": "r1"}, settle),
        ]),
        scenario("route-smart-restore-fails", files={
            "status.json": MAX_RAMPED, "auto.rc": "3", "auto.err": "error: busy",
        }, calls=[
            quick,
            ("route_new", {"mode": "max"}),
            run(switch("smart"), *look),
            run(switch("default"), *look),
        ]),
        scenario("route-no-tool", cli=False, calls=[
            quick,
            ("route_new", {}),
            run(switch("smart"), *look, switch("max"), *look, switch("default"), *look),
        ]),
    ]


def route_state(rec: Recorder, mode: str) -> Any:
    """The fake server state and the fan_mode endpoint, as ``ServerState``
    holds them: ``fan_mode``, ``smart_fans`` and an empty Overdrive slot."""
    try:
        from mtplx.profiles import get_profile  # noqa: PLC0415
        from mtplx.server import openai  # noqa: PLC0415
        from mtplx.server.dashboard_state import DashboardState  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            f"the route-* scenarios import the server ({exc}); run them with the MTPLX "
            "runtime venv's Python"
        ) from exc
    args = openai.parse_args(["--warmup-tokens", "0"])
    args.fan_mode = mode
    state = types.SimpleNamespace(
        args=args,
        model_id="mtplx-test-model",
        lock=threading.Lock(),
        runtime=types.SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True),
        profile=get_profile(args.profile),
        context_window=4096,
        dashboard=DashboardState(),
        fan_mode=mode,
        smart_fans=rec.smart,
        overdrive=None,
    )
    app = openai.create_app(state)
    endpoint = next(
        route.endpoint for route in app.routes
        if getattr(route, "path", None) == "/v1/mtplx/thermal/fan_mode"
    )
    return types.SimpleNamespace(state=state, endpoint=endpoint, openai=openai)


def mask_route(answer: Any) -> Any:
    """The route's answer with the smart statuses' timings masked."""
    if not isinstance(answer, dict):
        return answer
    out = dict(answer)
    if isinstance(out.get("smart"), dict):
        out["smart"] = mask_smart(out["smart"])
    if isinstance(out.get("result"), dict):
        out["result"] = mask_route(out["result"])
    return out


def route_step(rec: Recorder, step: dict[str, Any]) -> Any:
    route = rec.route
    state = route.state
    openai = route.openai
    op = step["op"]
    if op == "fan_mode":
        return mask_route(route.endpoint(openai.FanModeRequest(**step["body"])))
    if op == "lease_begin":
        return openai._begin_smart_fan_request(state, request_id=step["request_id"])
    if op == "lease_end":
        return openai._end_smart_fan_request(state, step["request_id"])
    if op == "mode":
        return state.fan_mode
    if op == "fenced":
        return bool(getattr(state, "_smart_fan_fenced", False))
    if op == "boost":
        return state.fan_mode in (openai.FAN_MODE_MAX, openai.FAN_MODE_OVERDRIVE) or (
            openai._smart_fan_boost_active(state.fan_mode, openai._smart_fan_status(state))
        )
    return smart_step(rec.smart, step)


def route_call(rec: Recorder, fn: str, args: dict[str, Any]) -> tuple[bool, Any]:
    """The route fixture functions; ``(False, None)`` for any other."""
    if fn == "route_new":
        rec.route = route_state(rec, args.get("mode", "default"))
        return True, rec.route.state.fan_mode
    if fn == "route_run":
        return True, [route_step(rec, step) for step in args["steps"]]
    return False, None


def pid_arg(value: Any) -> Any:
    return os.getpid() if value == "$SELF_PID" else value


def mask_marker(marker: Any) -> Any:
    if isinstance(marker, dict):
        marker = dict(marker)
        marker["owner_token"] = "$TOKEN" if marker.get("owner_token") else None
        marker["started_at"] = "$STARTED" if marker.get("started_at") else None
    return marker


def lifecycle_call(rec: Recorder, fn: str, args: dict[str, Any]) -> tuple[bool, Any]:
    """The lifecycle fixture functions; ``(False, None)`` for any other."""
    t = rec.thermal
    marker_file = Path(t.MAX_MARKER_FILE)
    if fn == "marker_raw":
        if not marker_file.exists():
            return True, None
        raw = json.loads(marker_file.read_text())
        if raw.get("owner_token"):
            raw["owner_token"] = "$TOKEN"
        if raw.get("started_at"):
            raw["started_at"] = "$STARTED"
        handoff = raw.get("reload_handoff")
        if isinstance(handoff, dict) and len(str(handoff.get("token"))) == 32:
            handoff["token"] = "$RANDOM"
        return True, raw
    if fn == "clear_max_marker":
        t._clear_max_marker()
        return True, None
    if fn == "set_overdrive_fan_owner":
        kwargs = dict(args)
        kwargs["owner_pid"] = pid_arg(kwargs.get("owner_pid"))
        return True, t.set_overdrive_fan_owner(**kwargs)
    if fn == "clear_overdrive_fan_owner":
        kwargs = dict(args)
        kwargs["owner_pid"] = pid_arg(kwargs.get("owner_pid"))
        return True, t.clear_overdrive_fan_owner(**kwargs)
    if fn in ("has_active_overdrive_fan_owner", "reload_handoff_remaining_s",
              "has_active_reload_handoff", "clear_max_reload_handoff"):
        return True, getattr(t, fn)(**args)
    if fn == "arm_max_reload_handoff":
        try:
            result = t.arm_max_reload_handoff(**args)
        except ValueError as exc:
            return True, {"error": str(exc)}
        if not args.get("handoff_token"):
            result["token"] = "$RANDOM"
        if "now" not in args:
            result["armed_at"] = "$NOW"
            result["expires_at"] = "$NOW"
        return True, result
    if fn == "max_marker_owned_by":
        where = {"default": marker_file, "none": None,
                 "missing": rec.root / "missing.json"}[args["marker"]]
        return True, t._max_marker_owned_by(where, args["owner_token"])
    if fn == "install_max_lifecycle_hooks":
        rec.cleanup = t.install_max_lifecycle_hooks()
        token = getattr(rec.cleanup, "owner_token", None)
        return True, {"owner_token": "$TOKEN" if token else None, "sidecar": rec.spy.take()}
    if fn == "lifecycle_cleanup":
        return True, rec.cleanup()
    if fn == "max_session_start":
        rec.session = t.MaxSession(
            log=rec.session_log.append, retry_open_app=False, reassert_interval_s=0.0,
            clock=lambda: 42.0, **args,
        )
        started = rec.session.start()
        return True, session_view(rec, {"started": started})
    if fn == "max_session_reassert_once":
        return True, session_view(rec, {"result": rec.session.reassert_once()})
    if fn == "max_session_suspend":
        rec.session.suspend_reassert(args["suspended"])
        return True, None
    if fn == "max_session_stop":
        if rec.session is None:
            rec.session = t.MaxSession(
                log=rec.session_log.append, retry_open_app=False, reassert_interval_s=0.0,
                clock=lambda: 42.0,
            )
        return True, session_view(rec, {"result": rec.session.stop()})
    if fn == "sidecar_main":
        import mtplx.thermal_sidecar as sidecar  # noqa: PLC0415

        sidecar._detach_from_terminal = lambda: None
        argv = ["--parent-pid", str(pid_arg(args.get("parent_pid", DEAD_PID))),
                "--binary", str(rec.cli), "--poll-seconds", "0.1"]
        marker = args.get("marker", "default")
        if marker == "default":
            argv += ["--marker", str(marker_file)]
        if args.get("owner_token"):
            argv += ["--owner-token", args["owner_token"]]
        if "max_lifetime_seconds" in args:
            argv += ["--max-lifetime-seconds", str(args["max_lifetime_seconds"])]
        rc = sidecar.main(argv)
        return True, {"rc": rc, "log": rec.sidecar_lines()}
    return False, None


def session_view(rec: Recorder, head: dict[str, Any]) -> dict[str, Any]:
    """What a ``MaxSession`` call leaves: its answer, the session's ``thermal``
    record, its log lines and any sidecar it spawned."""
    session = rec.session
    out = dict(head)
    out["active"] = session.active
    out["owner_token"] = "$TOKEN" if session.owner_token else None
    out["reassert_count"] = session.reassert_count
    out["thermal"] = session.thermal
    out["log"] = list(rec.session_log)
    out["sidecar"] = rec.spy.take()
    rec.session_log.clear()
    return out


# -- install-*: the ThermalForge installers and the sudoers rule ----------

# PATH holds only sandbox directories; TMPDIR is where the visudo check file
# goes; USER names the rule's user (never the real one).
INSTALL_ENV = {"PATH": "$T/bin:$T/tools:$T/sysbin", "TMPDIR": "$T/tmp", "USER": "tester"}
BREW_PATH = {"PATH": "$T/bin:$T/tools:$T/sysbin:$T/brew/bin"}
BUNDLED = {"MTPLX_BUNDLED_THERMALFORGE": "$T/payload/thermalforge"}
NO_BUNDLE = {"MTPLX_BUNDLED_THERMALFORGE": "$T/payload/missing"}
FORBID = {"MTPLX_THERMALFORGE_FORBID_LIVE": "1"}
FANS_OK = {"status.json": AUTO, "after-max.json": MAX_TARGET, "after-auto.json": AUTO}
FANS_STUCK = {"status.json": AUTO}
SH_OK = {"sudo-sh.rc": "0"}
SH_DENIED = {
    "sudo-sh.rc": "1",
    "sudo-sh.err": "Sorry, try again.\nsudo: 3 incorrect password attempts\n",
}
SECURITY_DENIED = {"security.rc": "1", "security.err": "User canceled.\n"}
NO_SECURITY = ["visudo", "git", "swift", "brew"]
SUDOERS_RULE_CASES = [
    ["tester", "/Users/tester/.mtplx/bin/thermalforge"],
    ["test.user-2", "/Volumes/My Drive/.mtplx/bin/thermalforge"],
    ["_svc", "/tmp/a=b,c:d#e/thermalforge"],
    ["u", "/Users/josé/café/\U0001f600/thermalforge"],
    ["u", "/"],
    ["", "/x"],
    ["-root", "/x"],
    ["bad user", "/x"],
    ["it's", "/x"],
    ["%admin", "/x"],
    ["#0", "/x"],
    ["bob\n", "/x"],
    ["jürgen", "/x"],
    ["u", "relative/thermalforge"],
    ["u", ""],
    ["u", "/tmp/x\nroot ALL=(ALL) NOPASSWD: ALL"],
    ["u", "/tmp/thermal\rforge"],
    ["u", "/tmp/tab\tdir/thermalforge"],
    ["u", "/tmp/vt\x0b"],
    ["u", "/tmp/del\x7f"],
    ["u", "/tmp/my \"quoted\" dir/thermalforge"],
    ["u", "/tmp/it's/thermalforge"],
    ["u", "/tmp/mtplx-bin/*"],
    ["u", "/tmp/what?/thermalforge"],
    ["u", "/tmp/[bin]/thermalforge"],
    ["u", "/tmp/back\\slash/thermalforge"],
    ["u", "/tmp/nb sp"],
    ["u", "/tmp/ideographic　space"],
    ["u", "/tmp/line separator"],
    ["u", "/tmp/zero​width"],
    ["u", "/tmp/privateuse"],
    ["u", "/tmp/tag\U000e0041"],
    ["u", "/tmp/nonchar\U0001fffe"],
]


def install(
    name: str,
    *,
    calls: list[Call],
    prepare: dict[str, Any] | None = None,
    cli: bool = False,
    files: dict[str, Any] | None = None,
    sudo: str = "deny",
    env: dict[str, str] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """An install-* scenario: the sandbox first, what the installers left last."""
    return scenario(
        name, cli=cli, files=files, sudo=sudo, env={**INSTALL_ENV, **(env or {})},
        calls=[("install_prepare", prepare or {}), *calls, ("install_tree", {})], note=note,
    )


def grant(tty: bool = False, **extra: Any) -> Call:
    return ("install_passwordless_sudoers_rule", {"tty": tty, **extra})


def install_auto(
    method: str = "auto", *, install_daemon: bool = True, streaming: bool = True,
    tty: bool = False,
) -> Call:
    return ("install_thermal_control", {
        "method": method, "install_daemon": install_daemon, "streaming": streaming,
        "tty": tty,
    })


def install_scenarios() -> list[dict[str, Any]]:
    ok = {**FANS_OK, **SH_OK}
    return [
        scenario("install-sudoers-rule", cli=False,
                 calls=[("sudoers_rules", {"cases": SUDOERS_RULE_CASES})],
                 note="the rule text, its escapes, and every refusal"),
        # -- --grant-sudo --------------------------------------------------
        install("install-grant-no-binary", calls=[grant()],
                note="no thermalforge anywhere: nothing runs"),
        install("install-grant-bad-user", cli=True, env={"USER": "bad user"}, calls=[grant()]),
        install("install-grant-logname", cli=True, sudo="allow", files=ok,
                env={"USER": " ", "LOGNAME": "logname.user"}, calls=[grant()],
                note="an empty USER falls through to LOGNAME"),
        install("install-grant-visudo-rejects", cli=True,
                files={"visudo.rc": "1", "visudo.err": ">>> syntax error near line 1 <<<\n"},
                calls=[grant()], note="nothing privileged runs"),
        install("install-grant-tty", cli=True, sudo="allow", files=ok, calls=[grant(tty=True)],
                note="sudo may prompt; the rule verifies"),
        install("install-grant-no-tty", cli=True, sudo="allow", files=FANS_OK,
                calls=[grant()],
                note="sudo -n refuses, the admin dialog installs, sudo -n then works"),
        install("install-grant-no-tty-denied", cli=True, files=SECURITY_DENIED,
                calls=[grant()]),
        install("install-grant-tty-denied", cli=True,
                files={**SH_DENIED, "security.rc": "1"}, calls=[grant(tty=True)],
                note="no terminal hint: the user had one"),
        install("install-grant-no-security", cli=True, prepare={"tools": NO_SECURITY},
                calls=[grant()], note="no security on PATH and no /usr/bin/security"),
        install("install-grant-verify-fails", cli=True, files=SH_OK, calls=[grant()],
                note="installed, but sudo -n still asks for a password"),
        install("install-grant-path", sudo="allow", files=SH_OK,
                calls=[grant(binary_path="$T/My Drive/thermal=forge,v2")],
                note="an explicit path, escaped in the rule"),
        install("install-grant-unsafe-path", calls=[grant(binary_path="$T/bin/*")]),
        install("install-grant-forbidden", cli=True, env=FORBID, calls=[grant()],
                note="the live guard refuses sudo and the admin dialog"),
        # -- --revoke-sudo -------------------------------------------------
        install("install-revoke-absent",
                calls=[("remove_passwordless_sudoers_rule", {"streaming": True}),
                       ("remove_passwordless_sudoers_rule", {"streaming": False})]),
        install("install-revoke-denied", prepare={"sudoers_present": True},
                files={"sudo-rm.err": "sudo: a password is required\n", "sudo-rm.rc": "1"},
                calls=[("remove_passwordless_sudoers_rule", {"streaming": True}),
                       ("remove_passwordless_sudoers_rule", {"streaming": False})]),
        install("install-revoke-present", prepare={"sudoers_present": True},
                files={"sudo-rm.rc": "0"},
                calls=[("remove_passwordless_sudoers_rule", {"streaming": True})]),
        install("install-revoke-forbidden", prepare={"sudoers_present": True}, env=FORBID,
                calls=[("remove_passwordless_sudoers_rule", {"streaming": True}),
                       ("remove_passwordless_sudoers_rule", {"streaming": False})]),
        # -- --install: the app-bundled helper ------------------------------
        install("install-bundled", sudo="allow", files=ok, env=BUNDLED, calls=[install_auto()],
                note="copied, sudoers configured, fans ramped and restored"),
        install("install-bundled-captured-tty", sudo="allow", files=ok, env=BUNDLED,
                calls=[install_auto(streaming=False, tty=True)]),
        install("install-bundled-copy-fails", files=ok, env=BUNDLED,
                prepare={"readonly_bin": True}, calls=[install_auto()]),
        install("install-bundled-same-file", cli=True, files=ok,
                env={"MTPLX_BUNDLED_THERMALFORGE": "~/.mtplx/bin/thermalforge"},
                calls=[install_auto()], note="the bundle path is the private copy itself"),
        install("install-bundled-sudoers-fails", files={**FANS_OK, **SECURITY_DENIED},
                env=BUNDLED, calls=[install_auto()]),
        install("install-bundled-live-test-fails", sudo="allow",
                files={**FANS_STUCK, **SH_OK}, env=BUNDLED, calls=[install_auto()],
                note="max is accepted but the fans never move"),
        install("install-bundled-forbidden", files=ok, env={**BUNDLED, **FORBID},
                calls=[install_auto()]),
        # -- --install: the source build -----------------------------------
        install("install-source", sudo="allow", files=ok, env=NO_BUNDLE,
                calls=[install_auto()], note="clone, build, copy, sudoers, live test"),
        install("install-source-method", sudo="allow", files=ok,
                calls=[install_auto("source")]),
        install("install-source-pull", sudo="allow", files=ok, prepare={"build_checkout": True},
                calls=[install_auto()]),
        install("install-source-pull-fails", sudo="allow",
                files={**ok, "git-pull.rc": "1",
                       "git-pull.err": "fatal: Not possible to fast-forward, aborting.\n"},
                prepare={"build_checkout": True}, calls=[install_auto()],
                note="the checkout is wiped and cloned again"),
        install("install-source-clone-fails",
                files={**ok, "git-clone.rc": "128",
                       "git-clone.err": "fatal: unable to access the repository\n"},
                calls=[install_auto()]),
        install("install-source-build-fails",
                files={**ok, "swift-build.rc": "1", "swift-build.err": "error: build failed\n"},
                calls=[install_auto()]),
        install("install-source-no-binary", files={**ok, "swift-build.dest": ""},
                calls=[install_auto()]),
        install("install-source-arm64", sudo="allow",
                files={**ok,
                       "swift-build.dest": ".build/arm64-apple-macosx/release/thermalforge"},
                calls=[install_auto()]),
        install("install-source-copy-fails", files=ok, prepare={"readonly_bin": True},
                calls=[install_auto()]),
        install("install-source-no-git", prepare={"tools": ["visudo", "security", "swift"]},
                calls=[install_auto()]),
        install("install-source-no-swift", prepare={"tools": ["visudo", "security", "git"]},
                calls=[install_auto()]),
        install("install-source-captured-fails",
                files={**ok, "git-pull.rc": "1", "git-pull.err": "fatal: dirty\n",
                       "git-clone.rc": "128", "git-clone.err": "fatal: offline\n"},
                prepare={"build_checkout": True}, calls=[install_auto(streaming=False)],
                note="captured output: pull and clone fail before any build"),
        # -- --install --method homebrew -----------------------------------
        install("install-homebrew-no-brew", prepare={"tools": ["visudo", "security"]},
                calls=[install_auto("homebrew")]),
        install("install-homebrew-fails", env=BREW_PATH,
                files={"brew-install.rc": "1", "brew-install.err": "Error: formula failed\n"},
                calls=[install_auto("homebrew")]),
        install("install-homebrew-not-on-path", files=FANS_OK,
                calls=[install_auto("homebrew")], note="brew's bin is not on PATH"),
        install("install-homebrew-no-daemon", files=FANS_OK, env=BREW_PATH,
                calls=[install_auto("homebrew", install_daemon=False)]),
        install("install-homebrew-daemon", files={**FANS_OK, "sudo-thermalforge.rc": "0"},
                env=BREW_PATH, calls=[install_auto("homebrew")]),
        install("install-homebrew-daemon-fails", files=FANS_OK, env=BREW_PATH,
                calls=[install_auto("homebrew"), install_auto("homebrew", streaming=False)]),
        install("install-homebrew-forbidden", files=FANS_OK, env={**BREW_PATH, **FORBID},
                calls=[install_auto("homebrew")]),
        install("install-unknown-method", calls=[install_auto("pip")]),
    ]


def install_call(rec: Recorder, fn: str, args: dict[str, Any]) -> tuple[bool, Any]:
    t = rec.thermal
    if fn == "install_prepare":
        rec.install_prepare(**args)
        return True, {"isolated": True}
    if fn == "install_tree":
        return True, rec.install_tree()
    if fn == "sudoers_rules":
        out = []
        for user, path in args["cases"]:
            try:
                out.append({"rule": t.sudoers_rule_for(user, path)})
            except ValueError as exc:
                out.append({"error": str(exc)})
        return True, out
    if fn == "install_passwordless_sudoers_rule":
        tty = args["tty"]
        t._stdin_is_tty = lambda: tty
        kwargs = {}
        if "binary_path" in args:
            kwargs["binary_path"] = rec.expand(args["binary_path"])
        return True, t.install_passwordless_sudoers_rule(**kwargs)
    if fn == "remove_passwordless_sudoers_rule":
        return True, t.remove_passwordless_sudoers_rule(streaming=args["streaming"])
    if fn == "install_thermal_control":
        tty = args["tty"]
        t._stdin_is_tty = lambda: tty
        try:
            return True, t.install_thermal_control(
                method=args["method"], install_daemon=args["install_daemon"],
                streaming=args["streaming"],
            )
        except ValueError as exc:
            return True, {"error": str(exc)}
    return False, None


def call(rec: Recorder, fn: str, args: dict[str, Any]) -> Any:
    t = rec.thermal
    handled, result = install_call(rec, fn, args)
    if handled:
        return result
    handled, result = lifecycle_call(rec, fn, args)
    if handled:
        return result
    handled, result = smart_call(rec, fn, args)
    if handled:
        return result
    handled, result = route_call(rec, fn, args)
    if handled:
        return result
    if fn == "marker_exists":
        return Path(t.MAX_MARKER_FILE).exists()
    if fn == "write_max_marker":
        token = t._write_max_marker()
        return {"token_written": token is not None}
    if fn == "read_max_marker":
        return mask_marker(t._read_max_marker())
    func: Callable[..., Any] = getattr(t, fn)
    return func(**args)


def run_scenario(rec: Recorder, spec: dict[str, Any]) -> dict[str, Any]:
    setup = spec["setup"]
    rec.reset(cli=setup["cli"], files=setup["files"], sudo=setup["sudo"])
    saved = {key: os.environ.get(key) for key in setup["env"]}
    os.environ.update({key: rec.expand(value) for key, value in setup["env"].items()})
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
        rec.stop_smart()
        rec.install_teardown()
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
        for spec in (scenarios() + lifecycle_scenarios() + smart_scenarios() + route_scenarios()
                     + install_scenarios()):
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
