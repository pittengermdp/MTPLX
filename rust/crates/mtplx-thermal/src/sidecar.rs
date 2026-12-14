//! The fan-restore watchdog: the port of `mtplx/thermal_sidecar.py`.
//!
//! [`crate::lifecycle::MaxLifecycle::install`] starts it, detached, for each
//! max lease. It polls the parent process; the moment the parent is gone
//! (any cause, SIGKILL and a closed terminal included) it gives the fans back
//! to Apple's curve, but only while its lease still owns the max marker and
//! no reload handoff is pending, and it removes the marker only once the fans
//! report the automatic curve again. It also ends, touching nothing, as soon
//! as its lease is over while the parent runs on (a smart-fan server takes a
//! lease per busy stretch).
//!
//! Its stdio points at `/dev/null`, so it writes what happened to
//! `~/.mtplx/logs/thermal-sidecar.log`. Python stamps those lines with the
//! local time and offset; this port writes UTC (`+0000`).

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::audit::{AuditEntry, append_control_log, utc_timestamp};
use crate::lifecycle::exception_text;
use crate::marker::{MarkerLock, max_marker_owned_by, reload_handoff_remaining_at, unix_now};
use crate::{FORBID_LIVE_ENV, Thermal, py_repr, py_truthy, run_probe, socket};

/// How long the sidecar waits for the fans to report auto after a restore:
/// longer than the in-process path, since it fires once and cannot retry.
pub const RESTORE_VERIFY_TIMEOUT: Duration = Duration::from_secs(5);

/// How long `sudo -n <thermalforge> auto` may run.
pub const SUDO_AUTO_TIMEOUT: Duration = Duration::from_secs(20);

/// The daemon socket's timeout (Python's `_daemon_socket_send` default).
const DAEMON_TIMEOUT: Duration = Duration::from_secs(3);

/// How often the fan rows are polled while waiting for auto.
const AUTO_POLL: Duration = Duration::from_millis(500);

/// The sidecar's command line.
#[derive(Debug, Clone, PartialEq)]
pub struct SidecarArgs {
    /// The process whose death triggers the restore.
    pub parent_pid: i64,
    /// The `thermalforge` binary to run `sudo -n <binary> auto` with.
    pub binary: String,
    /// The max marker to check ownership in and remove after a restore.
    pub marker: Option<PathBuf>,
    /// The lease this sidecar guards; without one it acts as a legacy
    /// sidecar and restores regardless of the marker's owner.
    pub owner_token: Option<String>,
    /// Seconds between checks of the parent.
    pub poll_seconds: f64,
    /// The sidecar's hard lifetime ceiling, in seconds.
    pub max_lifetime_seconds: f64,
}

impl SidecarArgs {
    /// Python's defaults: a 2 s poll and a 24 h lifetime.
    #[must_use]
    pub fn new(parent_pid: i64, binary: String) -> Self {
        Self {
            parent_pid,
            binary,
            marker: None,
            owner_token: None,
            poll_seconds: 2.0,
            max_lifetime_seconds: 24.0 * 3600.0,
        }
    }

    fn marker(&self) -> Option<&Path> {
        self.marker
            .as_deref()
            .filter(|path| !path.as_os_str().is_empty())
    }

    fn owner_token(&self) -> Option<&str> {
        self.owner_token
            .as_deref()
            .filter(|token| !token.is_empty())
    }
}

/// Moves this process into its own session and points stdin, stdout and
/// stderr at `/dev/null`, so a closed terminal or a SIGHUP to the parent's
/// process group does not end it. Every step is best effort.
pub fn detach_from_terminal() {
    let _ = rustix::process::setsid();
    if let Ok(null) = OpenOptions::new().read(true).write(true).open("/dev/null") {
        let _ = rustix::stdio::dup2_stdin(&null);
        let _ = rustix::stdio::dup2_stdout(&null);
        let _ = rustix::stdio::dup2_stderr(&null);
    }
}

/// Whether the parent still runs: `kill(pid, 0)` succeeds, or fails with
/// `EPERM` (the pid exists but belongs to someone else: better to keep the
/// fans pinned one more poll than to restore under a live owner).
#[must_use]
pub fn parent_alive(pid: i64) -> bool {
    let Some(pid) = i32::try_from(pid)
        .ok()
        .filter(|pid| *pid > 0)
        .and_then(rustix::process::Pid::from_raw)
    else {
        return false;
    };
    match rustix::process::test_kill_process(pid) {
        Ok(()) => true,
        Err(error) => error == rustix::io::Errno::PERM,
    }
}

/// `seconds` as a sleep, clamped below at `floor` (NaN sleeps the floor).
fn sleep_seconds(seconds: f64, floor: f64) {
    let seconds = if seconds.is_nan() {
        floor
    } else {
        seconds.max(floor)
    };
    thread::sleep(Duration::from_secs_f64(seconds.min(86_400.0)));
}

impl Thermal {
    /// The sidecar's log, `~/.mtplx/logs/thermal-sidecar.log`.
    #[must_use]
    pub fn sidecar_log_path(&self) -> PathBuf {
        self.config
            .home
            .join(".mtplx")
            .join("logs")
            .join("thermal-sidecar.log")
    }

    /// Appends one stamped line to the sidecar log; best effort.
    fn sidecar_log(&self, message: &str) {
        let path = self.sidecar_log_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs());
        let stamp = utc_timestamp(secs).replace('Z', "+0000");
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(file, "{stamp} pid={} {message}", std::process::id());
        }
    }

    fn sidecar_audit(&self, use_sudo: bool, rc: Option<i64>, mode_after: Option<&str>) {
        let _ = append_control_log(
            &self.config,
            &AuditEntry {
                caller: "thermal_sidecar",
                action: "auto",
                use_sudo,
                rc,
                rpm_before: None,
                rpm_after: None,
                temp_c: None,
                mode_after,
                extra: None,
            },
        );
    }

    /// Python's `_restore_fans`: give the fans back to Apple's curve and
    /// prove it. Returns whether the fans report auto, and the path that
    /// restored them or every attempt and why it did not count.
    ///
    /// The daemon socket comes first (it resets as root without sudo and
    /// never quits the menu-bar app); then `sudo -n <binary> auto`, which
    /// never prompts. Either counts only once the fan rows report auto.
    #[must_use]
    pub fn sidecar_restore_fans(&self, binary: &str) -> (bool, String) {
        if self.config.forbid_live {
            return (false, format!("blocked by {FORBID_LIVE_ENV}"));
        }
        if self.has_external_fan_lock() {
            return (
                true,
                "preserved by external thermalforge-max.lock".to_owned(),
            );
        }
        let mut reasons: Vec<String> = Vec::new();
        match socket::send(&self.config, "auto", DAEMON_TIMEOUT) {
            None => reasons.push("no daemon socket".to_owned()),
            Some(reset) if reset.get("ok") != Some(&Value::Bool(true)) => {
                self.sidecar_audit(false, Some(1), None);
                let response = reset
                    .get("response")
                    .filter(|response| py_truthy(response))
                    .cloned()
                    .unwrap_or_else(|| json!("nothing"));
                reasons.push(format!("daemon replied {}", py_repr(&response)));
            }
            Some(_) => {
                if self.wait_for_auto_fans(RESTORE_VERIFY_TIMEOUT, AUTO_POLL) {
                    self.sidecar_audit(false, Some(0), Some("auto"));
                    return (true, "daemon socket".to_owned());
                }
                self.sidecar_audit(false, Some(0), None);
                reasons.push(format!(
                    "daemon replied ok but the fans did not report auto within {}s",
                    RESTORE_VERIFY_TIMEOUT.as_secs()
                ));
            }
        }
        let cli = format!("sudo -n {binary} auto");
        let command: Vec<String> = ["sudo", "-n", binary, "auto"]
            .iter()
            .map(|part| (*part).to_owned())
            .collect();
        let receipt = run_probe(&self.config, &command, SUDO_AUTO_TIMEOUT);
        let text = |key: &str| {
            receipt
                .get(key)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        };
        let Some(returncode) = receipt.get("returncode").and_then(Value::as_i64) else {
            self.sidecar_audit(true, None, None);
            let stderr = text("stderr");
            if stderr.starts_with("TimeoutExpired") {
                reasons.push(format!(
                    "{cli} did not finish within {}s",
                    SUDO_AUTO_TIMEOUT.as_secs()
                ));
            } else {
                reasons.push(format!("{cli} could not run: {}", exception_text(&stderr)));
            }
            return (false, reasons.join("; "));
        };
        if returncode != 0 {
            self.sidecar_audit(true, Some(returncode), None);
            let stderr = text("stderr");
            let said = if stderr.is_empty() {
                text("stdout")
            } else {
                stderr
            };
            let said = said.trim();
            let mut reason = format!("{cli} exited {returncode}");
            if !said.is_empty() {
                reason.push_str(": ");
                reason.push_str(said);
            }
            reasons.push(reason);
            return (false, reasons.join("; "));
        }
        if self.wait_for_auto_fans(RESTORE_VERIFY_TIMEOUT, AUTO_POLL) {
            self.sidecar_audit(true, Some(0), Some("auto"));
            return (true, cli);
        }
        self.sidecar_audit(true, Some(0), None);
        reasons.push(format!(
            "{cli} exited 0 but the fans did not report auto within {}s",
            RESTORE_VERIFY_TIMEOUT.as_secs()
        ));
        (false, reasons.join("; "))
    }

    /// The marker lock the sidecar takes: its marker's, or the default one.
    fn sidecar_lock(&self, marker: Option<&Path>) -> MarkerLock {
        let default = self.config.max_marker_path();
        MarkerLock::take(marker.unwrap_or(&default))
    }

    /// Python's `_restore_owned_fans`: restore only while this sidecar's
    /// lease owns the marker and no reload handoff is pending; remove the
    /// marker after a verified restore. Exit status 1 when the restore could
    /// not be verified (the marker then stays for the next start to recover).
    #[must_use]
    pub fn sidecar_restore_owned_fans(&self, args: &SidecarArgs) -> i32 {
        let marker = args.marker();
        let _lock = self.sidecar_lock(marker);
        if !max_marker_owned_by(marker, args.owner_token()) {
            return 0;
        }
        if let Some(path) = marker
            && reload_handoff_remaining_at(path, unix_now()) > 0.0
        {
            self.sidecar_log("reload handoff active; deferring fan auto-restore");
            return 0;
        }
        let (verified, detail) = self.sidecar_restore_fans(&args.binary);
        if verified {
            if let Some(path) = marker
                && path.exists()
            {
                let _ = fs::remove_file(path);
            }
            self.sidecar_log(&format!(
                "fans restored to auto via {detail}; marker cleared"
            ));
            return 0;
        }
        let shown = marker.map_or_else(
            || "no marker".to_owned(),
            |path| path.to_string_lossy().into_owned(),
        );
        self.sidecar_log(&format!(
            "fan restore NOT verified, marker kept so the next mtplx start recovers the fans \
             ({shown}): {detail}"
        ));
        1
    }

    /// The reload handoff's remaining grace while this sidecar's lease
    /// still owns the marker, else 0.
    fn sidecar_handoff_remaining(args: &SidecarArgs) -> f64 {
        let Some(marker) = args.marker() else {
            return 0.0;
        };
        let _lock = MarkerLock::take(marker);
        if !max_marker_owned_by(Some(marker), args.owner_token()) {
            return 0.0;
        }
        reload_handoff_remaining_at(marker, unix_now())
    }

    /// Whether the lease this sidecar guards still owns the fans.
    fn sidecar_lease_current(marker: &Path, owner_token: &str) -> bool {
        let _lock = MarkerLock::take(marker);
        max_marker_owned_by(Some(marker), Some(owner_token))
    }

    /// Python's sidecar `main` loop, after the detach: wait for the parent
    /// to go, then restore the fans this lease owns. Returns the exit status.
    #[must_use]
    pub fn run_sidecar(&self, args: &SidecarArgs) -> i32 {
        let started = Instant::now();
        let elapsed = || started.elapsed().as_secs_f64();
        loop {
            if !parent_alive(args.parent_pid) {
                let remaining = Self::sidecar_handoff_remaining(args);
                if remaining > 0.0 && elapsed() <= args.max_lifetime_seconds {
                    let poll = if args.poll_seconds.is_nan() {
                        0.1
                    } else {
                        args.poll_seconds.max(0.1)
                    };
                    sleep_seconds(poll.min(remaining), 0.0);
                    continue;
                }
                return self.sidecar_restore_owned_fans(args);
            }
            if let (Some(token), Some(marker)) = (args.owner_token(), args.marker())
                && !Self::sidecar_lease_current(marker, token)
            {
                return 0;
            }
            if elapsed() > args.max_lifetime_seconds {
                return 0;
            }
            sleep_seconds(args.poll_seconds, 0.5);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parent_is_alive_while_it_runs_or_belongs_to_someone_else() {
        assert!(parent_alive(i64::from(std::process::id())));
        // pid 1 (launchd) is root's: kill(1, 0) fails with EPERM.
        assert!(parent_alive(1));
        assert!(!parent_alive(99_999));
        assert!(!parent_alive(0));
        assert!(!parent_alive(-4));
    }

    #[test]
    fn defaults_follow_python() {
        let args = SidecarArgs::new(7, "/bin/thermalforge".to_owned());
        assert!((args.poll_seconds - 2.0).abs() < f64::EPSILON);
        assert!((args.max_lifetime_seconds - 86_400.0).abs() < f64::EPSILON);
        assert!(args.marker.is_none() && args.owner_token.is_none());
    }
}
