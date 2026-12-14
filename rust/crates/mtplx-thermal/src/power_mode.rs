//! macOS High Power Mode for Overdrive, the port of Python's
//! `PowerModeController` (`mtplx/overdrive.py`).
//!
//! It turns AC High Power Mode on (`sudo -n pmset -c powermode 2`), and the
//! battery's too when asked, only where `pmset -g cap` advertises
//! `highpowermode`. Before it changes anything it writes the prior modes to a
//! crash-recovery journal (`~/.mtplx/overdrive-power-backup.json`), fsynced and
//! atomically replaced, and refuses the change when it cannot. It restores
//! exactly those modes on step-down, release, exit, or the next start after a
//! crash. `sudo -n` never waits for a password, and the live-control guard
//! (`MTPLX_THERMALFORGE_FORBID_LIVE`) refuses every change.

use std::fs;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use crate::audit::{AuditEntry, append_control_log};
use crate::sidecar::parent_alive;
use crate::{Config, run_probe};

/// The journal's default name under `~/.mtplx`.
pub const BACKUP_FILE_NAME: &str = "overdrive-power-backup.json";

/// Where `pmset` lives.
pub const PMSET: &str = "/usr/bin/pmset";

/// A log sink for the controller's lines.
pub type PowerLog = Arc<dyn Fn(&str) + Send + Sync>;

/// Reads `(ac_powermode, battery_powermode)` in-process (Python's
/// `_read_powermodes_iokit`).
pub type PowerModesReader = Arc<dyn Fn() -> (Option<i64>, Option<i64>) + Send + Sync>;

/// Reads the active power source, `"ac"` or `"battery"` (Python's
/// `_read_active_power_source_iokit`).
pub type PowerSourceReader = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// Runs a `pmset` command (reads, and `sudo -n pmset` writes) and answers
/// with a probe receipt (`returncode`, `stdout`, ...), as [`run_probe`] does.
pub type PmsetRunner = Arc<dyn Fn(&[String], Duration) -> Value + Send + Sync>;

/// How a [`PowerModeController`] is built.
#[derive(Clone)]
pub struct PowerModeOptions {
    /// Where its lines go.
    pub log: Option<PowerLog>,
    /// The journal; `None` is `~/.mtplx/overdrive-power-backup.json`.
    pub backup_path: Option<PathBuf>,
    /// Restore an orphaned journal when built.
    pub recover_on_init: bool,
    /// Manage the battery's power mode too.
    pub manage_battery: bool,
    /// The `pmset` binary.
    pub pmset: PathBuf,
    /// The in-process power mode reader; `None` reads nothing.
    pub iokit_powermodes: Option<PowerModesReader>,
    /// The power source reader; `None` reads nothing.
    pub power_source: Option<PowerSourceReader>,
    /// Runs the `pmset` commands; `None` spawns them with [`run_probe`].
    pub runner: Option<PmsetRunner>,
}

impl Default for PowerModeOptions {
    fn default() -> Self {
        Self {
            log: None,
            backup_path: None,
            recover_on_init: true,
            manage_battery: false,
            pmset: PathBuf::from(PMSET),
            iokit_powermodes: None,
            power_source: None,
            runner: None,
        }
    }
}

/// Which power modes this controller changed and has not restored yet.
#[derive(Debug, Default)]
struct Mutated {
    /// The AC power mode (Python's `_mutated`).
    ac: bool,
    /// The battery's power mode (Python's `_mutated_battery`).
    battery: bool,
}

/// The controller's state, under its lock.
#[derive(Debug, Default)]
struct PowerState {
    supported: Option<bool>,
    saved_ac_powermode: Option<i64>,
    saved_battery_powermode: Option<i64>,
    mutated: Mutated,
    live_powermode: Option<i64>,
    live_battery_powermode: Option<i64>,
    live_power_source: Option<String>,
    paused_by_guard: bool,
    high_power_active: bool,
    last_error: Option<String>,
}

/// The parts of a journal record the controller reads.
#[derive(Debug)]
struct BackupRecord {
    pid: Option<i64>,
    saved_ac: Option<i64>,
    saved_battery: Option<i64>,
}

/// A JSON integer that is no boolean, as Python's `isinstance(x, int) and
/// not isinstance(x, bool)` (serde has no integer-valued booleans).
fn json_int(value: Option<&Value>) -> Option<i64> {
    value.and_then(Value::as_i64)
}

/// Safely manages macOS High Power Mode; see the module docs.
pub struct PowerModeController {
    config: Arc<Config>,
    log: Option<PowerLog>,
    backup_path: PathBuf,
    manage_battery: bool,
    pmset: PathBuf,
    iokit_powermodes: Option<PowerModesReader>,
    power_source: Option<PowerSourceReader>,
    runner: Option<PmsetRunner>,
    state: Mutex<PowerState>,
}

impl PowerModeController {
    /// A controller over `config` (the search path for `sudo`, the live
    /// guard and the audit log); restores an orphaned journal unless told
    /// not to.
    #[must_use]
    pub fn new(config: Arc<Config>, options: PowerModeOptions) -> Self {
        let backup_path = options
            .backup_path
            .unwrap_or_else(|| config.home.join(".mtplx").join(BACKUP_FILE_NAME));
        let controller = Self {
            config,
            log: options.log,
            backup_path,
            manage_battery: options.manage_battery,
            pmset: options.pmset,
            // Python's defaults: the unprivileged IOKit reads.
            iokit_powermodes: options.iokit_powermodes.or_else(|| {
                Some(Arc::new(crate::machine::read_powermodes_iokit) as PowerModesReader)
            }),
            power_source: options.power_source.or_else(|| {
                Some(Arc::new(crate::machine::read_active_power_source_iokit) as PowerSourceReader)
            }),
            runner: options.runner,
            state: Mutex::new(PowerState::default()),
        };
        if options.recover_on_init {
            controller.recover_orphaned_backup();
        }
        controller
    }

    fn lock(&self) -> MutexGuard<'_, PowerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The last refusal or failure, if any.
    #[must_use]
    pub fn last_error(&self) -> Option<String> {
        self.lock().last_error.clone()
    }

    /// Whether High Power Mode is on.
    #[must_use]
    pub fn high_power_active(&self) -> bool {
        self.lock().high_power_active
    }

    /// Whether this controller changed a power mode it has not restored.
    #[must_use]
    pub fn mutated(&self) -> bool {
        let state = self.lock();
        state.mutated.ac || state.mutated.battery
    }

    /// The AC power mode last read or set.
    #[must_use]
    pub fn live_powermode(&self) -> Option<i64> {
        self.lock().live_powermode
    }

    /// The battery power mode last read or set.
    #[must_use]
    pub fn live_battery_powermode(&self) -> Option<i64> {
        self.lock().live_battery_powermode
    }

    /// The power source last read.
    #[must_use]
    pub fn live_power_source(&self) -> Option<String> {
        self.lock().live_power_source.clone()
    }

    /// The power mode of the source in use.
    #[must_use]
    pub fn active_live_powermode(&self) -> Option<i64> {
        let state = self.lock();
        match (
            state.live_power_source.as_deref(),
            state.live_battery_powermode,
        ) {
            (Some("battery"), Some(mode)) => Some(mode),
            _ => state.live_powermode,
        }
    }

    /// Whether a guard paused High Power Mode.
    #[must_use]
    pub fn paused_by_guard(&self) -> bool {
        self.lock().paused_by_guard
    }

    /// Mark High Power Mode paused (or not) by a guard.
    pub fn set_paused_by_guard(&self, paused: bool) {
        self.lock().paused_by_guard = paused;
    }

    /// The active power source.
    #[must_use]
    pub fn read_power_source(&self) -> Option<String> {
        self.power_source.as_ref().and_then(|read| read())
    }

    fn run(&self, command: &[String], timeout: Duration) -> Value {
        match &self.runner {
            Some(run) => run(command, timeout),
            None => run_probe(&self.config, command, timeout),
        }
    }

    fn emit(&self, line: &str) {
        if let Some(log) = &self.log {
            log(line);
        }
    }

    /// Write and fsync the journal, atomically; `false` (with
    /// `last_error` set) on any failure, so callers refuse to change
    /// `pmset`.
    fn write_backup_locked(
        &self,
        state: &mut PowerState,
        saved_mode: Option<i64>,
        saved_battery_mode: Option<i64>,
    ) -> bool {
        let pid = std::process::id();
        let tmp_path = self.backup_path.with_file_name(format!(
            ".{}.{pid}.tmp",
            self.backup_path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default()
        ));
        let updated_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |elapsed| elapsed.as_secs_f64());
        // Python's `json.dumps(payload, sort_keys=True)`.
        let mut fields = vec![format!("\"pid\": {pid}")];
        if let Some(mode) = saved_mode {
            fields.push(format!("\"saved_ac_powermode\": {mode}"));
        }
        if let Some(mode) = saved_battery_mode {
            fields.push(format!("\"saved_battery_powermode\": {mode}"));
        }
        fields.push(format!("\"updated_at\": {}", Value::from(updated_at)));
        let encoded = format!("{{{}}}\n", fields.join(", "));
        let written = (|| -> std::io::Result<()> {
            if let Some(parent) = self.backup_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut handle = fs::File::create(&tmp_path)?;
            handle.write_all(encoded.as_bytes())?;
            handle.flush()?;
            handle.sync_all()?;
            fs::rename(&tmp_path, &self.backup_path)?;
            if let Some(parent) = self.backup_path.parent() {
                fs::File::open(parent)?.sync_all()?;
            }
            Ok(())
        })();
        match written {
            Ok(()) => {
                state.last_error = None;
                true
            }
            Err(error) => {
                let _ = fs::remove_file(&tmp_path);
                let message = format!(
                    "Failed to persist AC powermode recovery journal ({}): {error}; refused AC \
                     High Power Mode.",
                    self.backup_path.display()
                );
                self.emit(&format!("[overdrive] {message}"));
                state.last_error = Some(message);
                false
            }
        }
    }

    fn remove_backup(&self) {
        let _ = fs::remove_file(&self.backup_path);
    }

    /// The journal, when it is a JSON object holding at least one saved
    /// mode.
    fn read_backup(&self) -> Option<BackupRecord> {
        let text = fs::read_to_string(&self.backup_path).ok()?;
        let Value::Object(raw) = serde_json::from_str::<Value>(&text).ok()? else {
            return None;
        };
        let record = BackupRecord {
            pid: json_int(raw.get("pid")),
            saved_ac: json_int(raw.get("saved_ac_powermode")),
            saved_battery: json_int(raw.get("saved_battery_powermode")),
        };
        (record.saved_ac.is_some() || record.saved_battery.is_some()).then_some(record)
    }

    /// Run `sudo -n pmset <flag> powermode <target>` and audit it.
    fn apply_pmset_powermode_locked(
        &self,
        state: &mut PowerState,
        flag: &str,
        target: i64,
    ) -> bool {
        if !cfg!(target_os = "macos") {
            return false;
        }
        if self.config.forbid_live {
            state.last_error = Some(
                "Refused live pmset mutation: MTPLX_THERMALFORGE_FORBID_LIVE is set.".to_owned(),
            );
            return false;
        }
        let scope = if flag == "-c" { "ac" } else { "battery" };
        let command: Vec<String> = vec![
            "sudo".into(),
            "-n".into(),
            self.pmset.to_string_lossy().into_owned(),
            flag.into(),
            "powermode".into(),
            target.to_string(),
        ];
        let result = self.run(&command, Duration::from_secs(3));
        // A probe that never ran (no sudo, a timeout) has no return code:
        // Python's `except` branch logs `rc=None`.
        let rc = result.get("returncode").and_then(Value::as_i64);
        let ok = rc == Some(0);
        let action = format!("pmset_{scope}_powermode:{target}");
        let mode_after = format!("powermode_{target}");
        let _ = append_control_log(
            &self.config,
            &AuditEntry {
                caller: "overdrive.power_mode",
                action: &action,
                use_sudo: true,
                rc,
                rpm_before: None,
                rpm_after: None,
                temp_c: None,
                mode_after: ok.then_some(mode_after.as_str()),
                extra: None,
            },
        );
        ok
    }

    fn recover_backup_locked(&self, state: &mut PowerState, allow_current_pid: bool) -> bool {
        if !self.backup_path.is_file() {
            return true;
        }
        let Some(record) = self.read_backup() else {
            // A corrupt journal never blocks a later run.
            self.remove_backup();
            return true;
        };
        if let Some(owner) = record.pid
            && owner > 0
            && (owner != i64::from(std::process::id()) || !allow_current_pid)
            && parent_alive(owner)
        {
            // Another live server owns this journal.
            return true;
        }
        let mut ok = true;
        if let Some(target) = record.saved_ac {
            let ac_ok = self.apply_pmset_powermode_locked(state, "-c", target);
            ok = ok && ac_ok;
            if ac_ok {
                state.live_powermode = Some(target);
                self.emit(&format!(
                    "[overdrive] recovered orphaned AC powermode backup -> restored powermode={target}"
                ));
            } else {
                self.emit(&format!(
                    "[overdrive] failed to restore orphaned AC powermode={target}; keeping backup for retry"
                ));
            }
        }
        if let Some(target) = record.saved_battery {
            let battery_ok = self.apply_pmset_powermode_locked(state, "-b", target);
            ok = ok && battery_ok;
            if battery_ok {
                state.live_battery_powermode = Some(target);
                self.emit(&format!(
                    "[overdrive] recovered orphaned battery powermode backup -> restored powermode={target}"
                ));
            } else {
                self.emit(&format!(
                    "[overdrive] failed to restore orphaned battery powermode={target}; keeping backup for retry"
                ));
            }
        }
        if ok {
            self.remove_backup();
        }
        ok
    }

    /// Restore the power modes an orphaned journal (left by a killed
    /// process) saved.
    pub fn recover_orphaned_backup(&self) -> bool {
        let mut state = self.lock();
        if !self.backup_path.is_file() {
            return true;
        }
        self.recover_backup_locked(&mut state, false)
    }

    /// Whether `pmset -g cap` advertises `highpowermode` (read once).
    pub fn supports_high_power_mode(&self) -> bool {
        let mut state = self.lock();
        if let Some(supported) = state.supported {
            return supported;
        }
        let supported = cfg!(target_os = "macos") && {
            let result = self.pmset_read(&["-g", "cap"]);
            result.get("returncode").and_then(Value::as_i64) == Some(0)
                && result
                    .get("stdout")
                    .and_then(Value::as_str)
                    .is_some_and(|out| out.to_lowercase().contains("highpowermode"))
        };
        state.supported = Some(supported);
        supported
    }

    /// Run `pmset <args>` (a read) with Python's 2 s timeout.
    fn pmset_read(&self, args: &[&str]) -> Map<String, Value> {
        let mut command = vec![self.pmset.to_string_lossy().into_owned()];
        command.extend(args.iter().map(|arg| (*arg).to_owned()));
        match self.run(&command, Duration::from_secs(2)) {
            Value::Object(map) => map,
            _ => Map::new(),
        }
    }

    /// `(ac_powermode, battery_powermode)` from `pmset -g custom`, or
    /// in-process without a subprocess.
    pub fn read_powermodes(&self, allow_subprocess: bool) -> (Option<i64>, Option<i64>) {
        if !cfg!(target_os = "macos") {
            return (None, None);
        }
        if !allow_subprocess {
            return self
                .iokit_powermodes
                .as_ref()
                .map_or((None, None), |read| read());
        }
        let result = self.pmset_read(&["-g", "custom"]);
        if result.get("returncode").and_then(Value::as_i64) != Some(0) {
            return (None, None);
        }
        let out = result
            .get("stdout")
            .and_then(Value::as_str)
            .unwrap_or_default();
        (
            parse_pmset_section_powermode(out, "ac power"),
            parse_pmset_section_powermode(out, "battery power"),
        )
    }

    /// Read the live power modes and source without changing anything.
    pub fn refresh_live_powermodes(&self, allow_subprocess: bool) -> (Option<i64>, Option<i64>) {
        let (ac_mode, battery_mode) = self.read_powermodes(allow_subprocess);
        let source = self.read_power_source();
        let mut state = self.lock();
        if source.is_some() {
            state.live_power_source = source;
        }
        if ac_mode.is_some() {
            state.live_powermode = ac_mode;
        }
        if battery_mode.is_some() {
            state.live_battery_powermode = battery_mode;
        }
        let active = match (
            state.live_power_source.as_deref(),
            state.live_battery_powermode,
        ) {
            (Some("battery"), Some(mode)) => Some(mode),
            _ => state.live_powermode,
        };
        if !state.mutated.ac
            && !state.mutated.battery
            && let Some(active) = active
        {
            state.high_power_active = active == 2;
        }
        (ac_mode, battery_mode)
    }

    /// The AC power mode from `pmset -g custom`.
    pub fn read_ac_powermode(&self) -> Option<i64> {
        self.read_powermodes(true).0
    }

    /// The battery power mode from `pmset -g custom`.
    pub fn read_battery_powermode(&self) -> Option<i64> {
        self.read_powermodes(true).1
    }

    /// Turn High Power Mode on: AC, and the battery's when managed. Writes
    /// the journal first and refuses when it cannot.
    pub fn enable_high_power_mode(&self) -> bool {
        if !self.supports_high_power_mode() {
            return false;
        }
        let mut state = self.lock();
        state.last_error = None;
        state.paused_by_guard = false;
        if state.mutated.ac
            && (!self.manage_battery
                || state.mutated.battery
                || state.live_battery_powermode == Some(2))
        {
            state.high_power_active = true;
            return true;
        }
        let (current, current_battery) = self.read_powermodes(true);
        if current.is_some() {
            state.live_powermode = current;
        }
        if current_battery.is_some() {
            state.live_battery_powermode = current_battery;
        }
        let need_ac = current.is_some_and(|mode| mode != 2) && !state.mutated.ac;
        let need_battery = self.manage_battery
            && current_battery.is_some_and(|mode| mode != 2)
            && !state.mutated.battery;
        if current == Some(2) && !need_battery {
            // High Power Mode was already on: leave it on at exit.
            state.high_power_active = true;
            state.live_powermode = Some(2);
            return true;
        }
        if current.is_none() && !need_battery {
            return false;
        }
        let saved_ac = if state.mutated.ac {
            state.saved_ac_powermode
        } else if need_ac {
            current
        } else {
            None
        };
        let saved_battery = if state.mutated.battery {
            state.saved_battery_powermode
        } else if need_battery {
            current_battery
        } else {
            None
        };
        if !self.write_backup_locked(&mut state, saved_ac, saved_battery) {
            return false;
        }
        if need_ac {
            if !self.apply_pmset_powermode_locked(&mut state, "-c", 2) {
                if !state.mutated.battery {
                    self.remove_backup();
                }
                self.emit(
                    "[overdrive] AC High Power Mode not applied (passwordless pmset unavailable)",
                );
                return false;
            }
            state.saved_ac_powermode = current;
            state.mutated.ac = true;
            state.live_powermode = Some(2);
            self.emit(&format!(
                "[overdrive] AC High Power Mode enabled (saved prior powermode={})",
                current.map_or_else(|| "None".to_owned(), |mode| mode.to_string())
            ));
        }
        if need_battery {
            if self.apply_pmset_powermode_locked(&mut state, "-b", 2) {
                state.saved_battery_powermode = current_battery;
                state.mutated.battery = true;
                state.live_battery_powermode = Some(2);
                self.emit(&format!(
                    "[overdrive] Battery High Power Mode enabled (saved prior powermode={})",
                    current_battery.map_or_else(|| "None".to_owned(), |mode| mode.to_string())
                ));
            } else {
                // Keep the journal true to what was changed.
                if state.mutated.ac && state.saved_ac_powermode.is_some() {
                    let saved = state.saved_ac_powermode;
                    self.write_backup_locked(&mut state, saved, None);
                } else {
                    self.remove_backup();
                }
                self.emit(
                    "[overdrive] Battery High Power Mode not applied (passwordless pmset unavailable)",
                );
                if current != Some(2) && !state.mutated.ac {
                    return false;
                }
            }
        }
        state.high_power_active =
            state.live_powermode == Some(2) || state.live_battery_powermode == Some(2);
        state.last_error = None;
        state.high_power_active
    }

    /// Put back the power modes this controller changed (or an orphaned
    /// journal's); `false` keeps the journal for a retry.
    pub fn restore(&self) -> bool {
        let mut state = self.lock();
        let has_ac = state.mutated.ac && state.saved_ac_powermode.is_some();
        let has_battery = state.mutated.battery && state.saved_battery_powermode.is_some();
        if !has_ac && !has_battery {
            // Never changed: report the live mode, not a pause.
            state.paused_by_guard = false;
            state.high_power_active = state.live_powermode == Some(2);
            if self.backup_path.is_file() {
                return self.recover_backup_locked(&mut state, true);
            }
            return true;
        }
        let mut ok = true;
        if has_ac && let Some(target) = state.saved_ac_powermode {
            if self.apply_pmset_powermode_locked(&mut state, "-c", target) {
                self.emit(&format!("[overdrive] restored AC powermode={target}"));
                state.mutated.ac = false;
                state.live_powermode = Some(target);
                state.high_power_active = target == 2;
                state.saved_ac_powermode = None;
            } else {
                ok = false;
            }
        }
        if has_battery && let Some(target) = state.saved_battery_powermode {
            if self.apply_pmset_powermode_locked(&mut state, "-b", target) {
                self.emit(&format!("[overdrive] restored battery powermode={target}"));
                state.mutated.battery = false;
                state.live_battery_powermode = Some(target);
                state.saved_battery_powermode = None;
            } else {
                ok = false;
            }
        }
        if ok {
            self.remove_backup();
        } else if state.mutated.ac || state.mutated.battery {
            let saved_ac = state
                .mutated
                .ac
                .then_some(state.saved_ac_powermode)
                .flatten();
            let saved_battery = state
                .mutated
                .battery
                .then_some(state.saved_battery_powermode)
                .flatten();
            self.write_backup_locked(&mut state, saved_ac, saved_battery);
        }
        ok
    }
}

/// Python's `_parse_pmset_section_powermode`: the `powermode` value in the
/// `pmset -g custom` section whose header starts with `section_prefix`.
#[must_use]
pub fn parse_pmset_section_powermode(output: &str, section_prefix: &str) -> Option<i64> {
    let prefix = section_prefix.to_lowercase();
    let mut in_section = false;
    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.ends_with(':') {
            in_section = line.to_lowercase().starts_with(&prefix);
            continue;
        }
        if in_section {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2 && parts[0] == "powermode" {
                return int_text(parts[1]);
            }
        }
    }
    None
}

/// Python's `int(text)` for a decimal string: surrounding whitespace, a
/// sign, and single underscores between digits are allowed.
fn int_text(text: &str) -> Option<i64> {
    let text = text.trim();
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let well_formed = !digits.is_empty()
        && !digits.starts_with('_')
        && !digits.ends_with('_')
        && !digits.contains("__")
        && digits.chars().all(|c| c.is_ascii_digit() || c == '_');
    if !well_formed {
        return None;
    }
    let value: i64 = digits.replace('_', "").parse().ok()?;
    Some(if negative { -value } else { value })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUSTOM: &str = "Battery Power:\n lowpowermode         0\n powermode            1\n\
                          AC Power:\n sleep                1\n powermode            2\n";

    #[test]
    fn pmset_sections_parse_as_python() {
        assert_eq!(parse_pmset_section_powermode(CUSTOM, "ac power"), Some(2));
        assert_eq!(
            parse_pmset_section_powermode(CUSTOM, "battery power"),
            Some(1)
        );
        assert_eq!(parse_pmset_section_powermode(CUSTOM, "ups power"), None);
        assert_eq!(
            parse_pmset_section_powermode("AC Power:\n powermode high\n powermode 2\n", "ac power"),
            None,
            "the first powermode line decides, as Python returns on it"
        );
        assert_eq!(parse_pmset_section_powermode("", "ac power"), None);
    }

    #[test]
    fn ints_parse_as_python() {
        for (text, value) in [
            ("2", Some(2)),
            (" -1 ", Some(-1)),
            ("+3", Some(3)),
            ("1_0", Some(10)),
            ("1__0", None),
            ("_1", None),
            ("", None),
            ("2.0", None),
        ] {
            assert_eq!(int_text(text), value, "{text:?}");
        }
    }
}
