//! The max-session marker: the port of `mtplx/thermal.py`'s
//! `_atomic_write_marker_unlocked`, `reload_handoff_remaining_s`,
//! `has_active_overdrive_fan_owner`, `has_active_reload_handoff`,
//! `set_overdrive_fan_owner`, `clear_overdrive_fan_owner`,
//! `arm_max_reload_handoff`, `clear_max_reload_handoff`, `_max_marker_lock`,
//! `_max_marker_owned_by`, `_write_max_marker`, `_read_max_marker`,
//! `_clear_max_marker` and `check_and_recover_stale_max`.
//!
//! The marker also carries two leases besides the max owner: an overdrive
//! governor's fan lease (`overdrive_owner_*`), which stops a max session's
//! re-assert loop from doubling the governor's own writes, and a reload
//! handoff (`reload_handoff`), which keeps the fans pinned through a reload
//! that pins them again at once.
//!
//! When MTPLX pins the fans at Max it writes `~/.mtplx/max-active.json`
//! (pid, owner token, start time, binary). If that process dies, the next
//! start finds the marker, sees the owner is gone, and gives the fans back to
//! Apple's curve. A sibling `.lock` file, held with `flock`, serialises the
//! handoff between overlapping MTPLX processes.

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::detect::find_thermalforge;
use crate::verified::RestoreOptions;
use crate::{Thermal, py_str, py_truthy};

/// The next modes a reload handoff keeps the fans pinned for.
const HOLD_HANDOFF_MODES: [&str; 3] = ["max", "overdrive", "performance"];

/// How long an overdrive governor's fan lease lasts unless renewed.
pub const DEFAULT_OVERDRIVE_FAN_LEASE_TTL_S: f64 = 150.0;

/// A reload handoff's grace when the caller names none.
pub const DEFAULT_RELOAD_HANDOFF_GRACE_S: f64 = 15.0;

/// The longest grace a reload handoff gets, so a reload that crashes still
/// gives the fans back soon after.
pub const MAX_RELOAD_HANDOFF_GRACE_S: f64 = 60.0;

/// Whether `pid` names a live process this user may signal: `kill(pid, 0)`.
/// Any error, `EPERM` included (a reused pid owned by another user), means
/// not alive, as does a pid outside `1..=i32::MAX`.
#[must_use]
pub fn pid_alive(pid: i64) -> bool {
    let Some(pid) = i32::try_from(pid)
        .ok()
        .filter(|pid| *pid > 0)
        .and_then(rustix::process::Pid::from_raw)
    else {
        return false;
    };
    rustix::process::test_kill_process(pid).is_ok()
}

/// A JSON number that is finite, as Python's `isinstance(x, (int, float))
/// and math.isfinite(float(x))` (booleans are not numbers here).
fn finite_number(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|number| number.is_finite())
}

/// The grace seconds left on an unexpired max, overdrive or performance
/// reload handoff, or `0.0`.
#[must_use]
pub fn reload_handoff_remaining_s(marker: &Value, now: f64) -> f64 {
    let Some(Value::Object(handoff)) = marker.get("reload_handoff") else {
        return 0.0;
    };
    let next_mode = handoff
        .get("next_mode")
        .filter(|mode| py_truthy(mode))
        .map_or_else(String::new, |mode| py_str(mode).trim().to_lowercase());
    if !HOLD_HANDOFF_MODES.contains(&next_mode.as_str()) {
        return 0.0;
    }
    let Some(expires_at) = finite_number(handoff.get("expires_at")) else {
        return 0.0;
    };
    let remaining = expires_at - now;
    if remaining > 0.0 { remaining } else { 0.0 }
}

/// Whether the marker holds an unexpired reload handoff.
#[must_use]
pub fn has_active_reload_handoff(marker: &Value, now: f64) -> bool {
    reload_handoff_remaining_s(marker, now) > 0.0
}

/// Whether a live overdrive governor holds an unexpired fan lease in the
/// marker.
#[must_use]
pub fn has_active_overdrive_fan_owner(marker: &Value, now: f64) -> bool {
    let Some(pid) = marker
        .get("overdrive_owner_pid")
        .and_then(Value::as_i64)
        .filter(|pid| *pid > 0)
    else {
        return false;
    };
    let Some(expires_at) = finite_number(marker.get("overdrive_owner_expires_at")) else {
        return false;
    };
    if expires_at <= now {
        return false;
    }
    pid_alive(pid)
}

/// Seconds since the Unix epoch, as Python's `time.time()`.
pub(crate) fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// `count` random bytes from `/dev/urandom`, as lowercase hex.
pub(crate) fn random_hex(count: usize) -> Option<String> {
    let mut bytes = vec![0_u8; count];
    File::open("/dev/urandom")
        .and_then(|mut source| source.read_exact(&mut bytes))
        .ok()?;
    Some(
        bytes
            .iter()
            .fold(String::with_capacity(count * 2), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            }),
    )
}

/// `<marker path>.lock`.
fn lock_path(marker: &Path) -> PathBuf {
    let mut path = marker.as_os_str().to_owned();
    path.push(".lock");
    PathBuf::from(path)
}

/// The marker lock, held until dropped. A lock that cannot be opened or
/// taken is skipped: the marker is crash safety, not a reason to refuse to
/// run.
pub(crate) struct MarkerLock(Option<File>);

impl MarkerLock {
    pub(crate) fn take(marker: &Path) -> Self {
        let path = lock_path(marker);
        let file = path
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| OpenOptions::new().create(true).append(true).open(&path))
            .ok()
            .filter(|file| file.lock().is_ok());
        Self(file)
    }
}

impl Drop for MarkerLock {
    fn drop(&mut self) {
        if let Some(file) = self.0.take() {
            let _ = file.unlock();
        }
    }
}

/// Write `payload` to `target` through a temporary file in the same
/// directory and a rename, so a reader never sees half a marker.
pub(crate) fn atomic_write(target: &Path, payload: &Value) -> Option<()> {
    let parent = target.parent()?;
    fs::create_dir_all(parent).ok()?;
    let name = target.file_name()?.to_string_lossy();
    let temp = parent.join(format!(".{name}.{}.tmp", random_hex(4)?));
    let text = serde_json::to_string(payload).ok()?;
    let written = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .and_then(|mut file| {
            file.write_all(text.as_bytes())?;
            file.flush()
        })
        .and_then(|()| fs::rename(&temp, target));
    if written.is_err() {
        let _ = fs::remove_file(&temp);
        return None;
    }
    Some(())
}

/// The marker's JSON object, or `None` when it is missing, unreadable, not
/// JSON or not an object.
pub(crate) fn read_unlocked(marker: &Path) -> Option<Value> {
    let text = fs::read_to_string(marker).ok()?;
    serde_json::from_str::<Value>(&text)
        .ok()
        .filter(Value::is_object)
}

/// Python's `int(x)` of a marker's pid field for the comparison
/// `clear_overdrive_fan_owner` makes: an integer, a float truncated toward
/// zero, or a string of an integer; `None` where Python raises (a
/// non-numeric string, a container, `null`).
fn py_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number.as_i64().or_else(|| {
            number
                .as_f64()
                .filter(|raw| raw.is_finite())
                .map(crate::audit::trunc_i64)
        }),
        Value::Bool(flag) => Some(i64::from(*flag)),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

/// Removes `key`, keeping the other keys in order (Python's `dict.pop`).
fn pop(map: &mut Map<String, Value>, key: &str) {
    map.shift_remove(key);
}

/// Python's `set_overdrive_fan_owner`: record `owner_pid` as the overdrive
/// governor holding the fans until `now + ttl` (a ttl that is not a finite
/// positive number gets the default). Whether the marker was written.
#[must_use]
pub fn set_overdrive_fan_owner(
    marker: &Path,
    owner_pid: u32,
    owner_token: Option<&str>,
    ttl_seconds: f64,
    now: f64,
) -> bool {
    let ttl = if ttl_seconds.is_finite() && ttl_seconds > 0.0 {
        ttl_seconds
    } else {
        DEFAULT_OVERDRIVE_FAN_LEASE_TTL_S
    };
    let _lock = MarkerLock::take(marker);
    let mut existing = match read_unlocked(marker) {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    };
    existing.insert("overdrive_owner_pid".to_owned(), json!(owner_pid));
    existing.insert("overdrive_owner_expires_at".to_owned(), json!(now + ttl));
    match owner_token {
        Some(token) => {
            existing.insert("overdrive_owner_token".to_owned(), json!(token));
        }
        None => pop(&mut existing, "overdrive_owner_token"),
    }
    atomic_write(marker, &Value::Object(existing)).is_some()
}

/// Python's `clear_overdrive_fan_owner`: drop the overdrive lease when
/// `owner_pid` (and `owner_token`, when given) hold it; the marker goes
/// when nothing else is left in it. Whether a lease was cleared.
#[must_use]
pub fn clear_overdrive_fan_owner(marker: &Path, owner_pid: u32, owner_token: Option<&str>) -> bool {
    let _lock = MarkerLock::take(marker);
    if !marker.exists() {
        return false;
    }
    let Some(Value::Object(existing)) = read_unlocked(marker) else {
        return false;
    };
    let current = match existing.get("overdrive_owner_pid") {
        None | Some(Value::Null | Value::Bool(_)) => return false,
        Some(value) => value,
    };
    if py_int(current) != Some(i64::from(owner_pid)) {
        return false;
    }
    if let Some(token) = owner_token
        && existing.get("overdrive_owner_token") != Some(&json!(token))
    {
        return false;
    }
    let mut updated = existing;
    for key in [
        "overdrive_owner_pid",
        "overdrive_owner_token",
        "overdrive_owner_expires_at",
    ] {
        pop(&mut updated, key);
    }
    if updated.is_empty() {
        let _ = fs::remove_file(marker);
        true
    } else {
        atomic_write(marker, &Value::Object(updated)).is_some()
    }
}

/// [`has_active_overdrive_fan_owner`] for the marker file at `marker`
/// (false when it is missing or not a JSON object).
#[must_use]
pub fn has_active_overdrive_fan_owner_at(marker: &Path, now: f64) -> bool {
    read_unlocked(marker).is_some_and(|loaded| has_active_overdrive_fan_owner(&loaded, now))
}

/// [`reload_handoff_remaining_s`] for the marker file at `marker`.
#[must_use]
pub fn reload_handoff_remaining_at(marker: &Path, now: f64) -> f64 {
    read_unlocked(marker).map_or(0.0, |loaded| reload_handoff_remaining_s(&loaded, now))
}

/// Python's `arm_max_reload_handoff`: record in the marker that a reload is
/// about to pin the fans again as `next_mode`, so nothing gives them back
/// to Apple's curve for the next `grace_seconds` (at most
/// [`MAX_RELOAD_HANDOFF_GRACE_S`]). An empty token gets a random one.
///
/// # Errors
///
/// Python's `ValueError` message when `next_mode` does not hold max or the
/// grace is not a finite positive number.
pub fn arm_max_reload_handoff(
    marker: &Path,
    next_mode: &str,
    grace_seconds: f64,
    handoff_token: Option<&str>,
    now: f64,
) -> Result<Value, String> {
    let normalized = next_mode.trim().to_lowercase();
    if !HOLD_HANDOFF_MODES.contains(&normalized.as_str()) {
        return Err(format!(
            "reload handoff next_mode must be one of ['max', 'overdrive', 'performance'], got {}",
            crate::py_repr(&json!(next_mode))
        ));
    }
    if !grace_seconds.is_finite() || grace_seconds <= 0.0 {
        return Err("grace_seconds must be a finite positive number".to_owned());
    }
    let grace = grace_seconds.min(MAX_RELOAD_HANDOFF_GRACE_S);
    let token = match handoff_token.filter(|token| !token.is_empty()) {
        Some(token) => token.trim().to_owned(),
        None => random_hex(16).unwrap_or_default(),
    };
    let expires_at = now + grace;
    let handoff = json!({
        "token": token,
        "next_mode": normalized,
        "armed_at": now,
        "expires_at": expires_at,
        "armed_by_pid": std::process::id(),
    });
    {
        let _lock = MarkerLock::take(marker);
        let mut existing = match read_unlocked(marker) {
            Some(Value::Object(map)) => map,
            _ => Map::new(),
        };
        existing.insert("reload_handoff".to_owned(), handoff);
        if atomic_write(marker, &Value::Object(existing)).is_none() {
            return Err(format!("could not write {}", marker.display()));
        }
    }
    Ok(json!({
        "ok": true,
        "token": token,
        "next_mode": normalized,
        "armed_at": now,
        "expires_at": expires_at,
        "grace_seconds": grace,
        "marker_path": marker.to_string_lossy(),
    }))
}

/// Python's `clear_max_reload_handoff`: remove the marker's reload handoff
/// (only the one armed with `handoff_token`, when given); the marker goes
/// when nothing else is left in it. Whether a handoff was removed.
#[must_use]
pub fn clear_max_reload_handoff(marker: &Path, handoff_token: Option<&str>) -> bool {
    let _lock = MarkerLock::take(marker);
    if !marker.exists() {
        return false;
    }
    let Some(Value::Object(existing)) = read_unlocked(marker) else {
        return false;
    };
    let Some(Value::Object(handoff)) = existing.get("reload_handoff") else {
        return false;
    };
    if let Some(token) = handoff_token
        && handoff.get("token") != Some(&json!(token))
    {
        return false;
    }
    let mut updated = existing;
    pop(&mut updated, "reload_handoff");
    if updated.is_empty() {
        fs::remove_file(marker).is_ok()
    } else {
        atomic_write(marker, &Value::Object(updated)).is_some()
    }
}

/// Python's `_max_marker_owned_by`: true for a caller without a token (a
/// legacy sidecar), else whether the marker at `marker` still carries that
/// owner token. Call it under the marker lock.
#[must_use]
pub fn max_marker_owned_by(marker: Option<&Path>, owner_token: Option<&str>) -> bool {
    let Some(token) = owner_token.filter(|token| !token.is_empty()) else {
        return true;
    };
    let Some(marker) = marker else {
        return false;
    };
    read_unlocked(marker).is_some_and(|loaded| loaded.get("owner_token") == Some(&json!(token)))
}

impl Thermal {
    /// The marker's JSON object, read under the lock.
    #[must_use]
    pub fn read_max_marker(&self) -> Option<Value> {
        let path = self.config.max_marker_path();
        let _lock = MarkerLock::take(&path);
        read_unlocked(&path)
    }

    /// Python's `_write_max_marker`: record `pid` (this process by default)
    /// as the owner of the pinned fans, and return the new owner token, or
    /// `None` when the marker could not be written.
    #[must_use]
    pub fn write_max_marker(&self, pid: Option<u32>) -> Option<String> {
        let pid = pid.unwrap_or_else(std::process::id);
        let token = random_hex(16)?;
        let detected = self.detect();
        let binary = match detected.get("selected").and_then(|tool| tool.get("path")) {
            Some(Value::String(path)) if !path.is_empty() => json!(path),
            _ => find_thermalforge(&self.config)
                .map_or(Value::Null, |path| json!(path.to_string_lossy())),
        };
        let mut payload = Map::new();
        payload.insert("pid".to_owned(), json!(pid));
        payload.insert("owner_token".to_owned(), json!(token));
        payload.insert("started_at".to_owned(), json!(unix_now()));
        payload.insert("binary".to_owned(), binary);
        let path = self.config.max_marker_path();
        let _lock = MarkerLock::take(&path);
        atomic_write(&path, &Value::Object(payload)).map(|()| token)
    }

    /// Remove the marker under the lock; errors are ignored.
    pub fn clear_max_marker(&self) {
        let path = self.config.max_marker_path();
        let _lock = MarkerLock::take(&path);
        if path.exists() {
            let _ = fs::remove_file(&path);
        }
    }

    /// Python's `check_and_recover_stale_max`: when a marker names a dead
    /// owner (and no overdrive lease or reload handoff keeps it), give the
    /// fans back to Apple's curve and remove the marker once that is
    /// verified. The lock is held throughout, so a newer process cannot pin
    /// the fans between this restore and the marker removal.
    #[must_use]
    pub fn check_and_recover_stale_max(&self) -> Value {
        let path = self.config.max_marker_path();
        let _lock = MarkerLock::take(&path);
        let Some(marker) = read_unlocked(&path).filter(py_truthy) else {
            return json!({"recovered": false, "stale_pid": null, "still_running": false});
        };
        let stale_pid = marker.get("pid").cloned().unwrap_or(Value::Null);
        if stale_pid.as_i64().is_some_and(pid_alive) {
            return json!({"recovered": false, "stale_pid": stale_pid, "still_running": true});
        }
        let now = unix_now();
        if has_active_overdrive_fan_owner(&marker, now) {
            return json!({
                "recovered": false,
                "stale_pid": marker.get("overdrive_owner_pid").cloned().unwrap_or(Value::Null),
                "still_running": true,
            });
        }
        if has_active_reload_handoff(&marker, now) {
            return json!({
                "recovered": false,
                "stale_pid": stale_pid,
                "still_running": false,
                "handoff_preserved": true,
            });
        }
        let restore = self.restore_thermal_profile_verified(&RestoreOptions::default(), None);
        let ok = py_truthy(restore.get("ok").unwrap_or(&Value::Null));
        if ok && path.exists() {
            let _ = fs::remove_file(&path);
        }
        json!({
            "recovered": ok,
            "stale_pid": stale_pid,
            "still_running": false,
            "restore": restore,
            "marker_cleared": ok,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::Config;

    fn sandbox(home: &Path) -> Thermal {
        let env: HashMap<&str, String> = HashMap::from([
            ("HOME", home.to_string_lossy().into_owned()),
            ("PATH", String::new()),
        ]);
        Thermal::new(Config::from_lookup(|key| env.get(key).cloned()))
    }

    #[test]
    fn only_live_pids_this_user_may_signal_are_alive() {
        assert!(pid_alive(i64::from(std::process::id())));
        assert!(!pid_alive(99_999));
        assert!(!pid_alive(0));
        assert!(!pid_alive(-1));
    }

    #[test]
    fn a_marker_round_trips_and_clears() {
        let home = tempfile::tempdir().expect("tempdir");
        let thermal = sandbox(home.path());
        let token = thermal
            .write_max_marker(Some(4242))
            .expect("marker written");
        let marker = thermal.read_max_marker().expect("marker read");
        assert_eq!(marker["pid"], json!(4242));
        assert_eq!(marker["owner_token"], json!(token));
        assert_eq!(token.len(), 32);
        assert!(
            token
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert!(marker["started_at"].is_f64());
        assert!(marker["binary"].is_null());
        thermal.clear_max_marker();
        assert!(thermal.read_max_marker().is_none());
        assert!(!thermal.config().max_marker_path().exists());
    }

    #[test]
    fn a_reload_handoff_counts_only_for_modes_that_hold_max() {
        let handoff =
            |mode: &str| json!({"reload_handoff": {"next_mode": mode, "expires_at": 105.0}});
        assert!((reload_handoff_remaining_s(&handoff("max"), 100.0) - 5.0).abs() < 1e-9);
        assert!(reload_handoff_remaining_s(&handoff("default"), 100.0).abs() < f64::EPSILON);
        assert!(has_active_reload_handoff(&handoff("Overdrive"), 100.0));
    }

    #[test]
    fn an_overdrive_lease_needs_a_live_owner_and_time_left() {
        let now = unix_now();
        let me = std::process::id();
        let expired = json!({"overdrive_owner_pid": me, "overdrive_owner_expires_at": now - 1.0});
        let live = json!({"overdrive_owner_pid": me, "overdrive_owner_expires_at": now + 60.0});
        assert!(!has_active_overdrive_fan_owner(&expired, now));
        assert!(has_active_overdrive_fan_owner(&live, now));
    }
}
