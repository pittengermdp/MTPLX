//! MTPLX fan control: the port of Python's `mtplx/thermal.py`.
//!
//! Every function takes a [`Config`] instead of reading the process
//! environment: [`Config::from_env`] is the one place the crate looks at
//! `std::env`, and tests build a `Config` with [`Config::from_lookup`] over a
//! map. Results are `serde_json::Value` objects whose keys come in the same
//! order as Python's dicts.
//!
//! [`audit`] holds the JSONL audit log, the UTC timestamp, the nested-audit
//! suppression flag and the hardware-op fence; [`probe`] holds the
//! live-control guard and the subprocess probe runner.
//!
//! The max-fan lifecycle: [`marker`] is the ownership file and its leases,
//! [`lifecycle`] the per-lease cleanup and watchdog launch, [`sidecar`] the
//! watchdog itself and [`max_session`] the verified, re-asserted max hold
//! the launchers use.
//!
//! [`smart`] is Smart mode's request-scoped controller: leases, temperature
//! steps, heat-soak release and verified restores on a worker thread.
//!
//! [`install`] is `mtplx max --install`: the app-bundled helper, the private
//! source build or Homebrew, each ending in [`sudoers`]' passwordless rule
//! for exactly MTPLX's `thermalforge` (`--grant-sudo` and `--revoke-sudo` on
//! their own).
//! Overdrive's unprivileged, read-only hardware readers: [`gpu`] (P-states,
//! `IOReport` clock and CLTM residency), [`energy`] (`IOReport` GPU and package
//! power), [`telemetry`] (`AppleSMC`, `ThermalForge` and `IOHID` temperatures
//! and fans), [`machine`] (model, chassis, battery and power modes) and
//! [`thermal_pressure`] (the kernel's pressure level); their system calls
//! live in the private `iokit` module.
//!
//! [`system_memory`] is the kernel memory probe and guard arithmetic: the
//! supply from `host_statistics64`, the admission and crash-guard floors, the
//! death signature and compressor lines, and the Law-5 inactive credit.
//! [`os_memory`] reads the process's real physical footprint from
//! `RUSAGE_INFO_V4`.

pub mod audit;
pub mod control;
pub mod detect;
pub mod energy;
pub mod gpu;
pub mod install;
mod iokit;
pub mod lifecycle;
pub mod machine;
pub mod marker;
pub mod max_session;
pub mod modes;
pub mod os_memory;
pub mod overdrive;
pub mod power_mode;
pub mod probe;
pub mod rpm;
pub mod sidecar;
pub mod smart;
pub mod socket;
pub mod status;
pub mod sudoers;
pub mod system_memory;
pub mod telemetry;
pub mod thermal_pressure;
pub mod verified;

pub use audit::{AuditEntry, FencePredicate};
pub use control::Profile;
pub use gpu::{GpuPState, GpuPStateTable};
pub use install::{InstallMethod, InstallOptions};
pub use lifecycle::{MaxLifecycle, SidecarSpawner, run_exit_cleanups};
pub use max_session::{MaxSession, MaxSessionOptions};
pub use modes::{
    FanMode, FanModeChange, FanModes, GovernorFactory, OVERDRIVE_UNAVAILABLE, SmartLease,
    smart_boost_active,
};
pub use overdrive::{
    FanTarget, GovernorOptions, GpuSampler, OverdriveGovernor, OverdriveMode,
    active_pacing_delay_ms, resolve_overdrive_mode,
};
pub use power_mode::{PowerModeController, PowerModeOptions};
pub use probe::{
    FORBID_LIVE_ENV, forbidden_receipt, is_live_binary_command, run_probe, run_streaming,
};
pub use rpm::RpmOptions;
pub use sidecar::SidecarArgs;
pub use smart::{ActivityProbe, SmartFanController, SmartFanOptions, SmartLog};
pub use sudoers::{
    install_passwordless_sudoers_rule, remove_passwordless_sudoers_rule, stdin_is_tty,
    sudoers_rule_for,
};
pub use telemetry::ThermalTelemetry;
pub use verified::{RestoreOptions, VerifyOptions};

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use serde_json::Value;

/// The Unix socket the `ThermalForge` v0.2+ privileged daemon listens on.
pub const DEFAULT_DAEMON_SOCKET: &str = "/var/run/thermalforge.sock";

/// The Unix socket the `ThermalForge` v0.1.x daemon listened on.
pub const LEGACY_DAEMON_SOCKET: &str = "/tmp/thermalforge.sock";

/// The sudoers fragment `mtplx max --grant-sudo` installs (Python's
/// `SUDOERS_FILE`).
pub const SUDOERS_FILE: &str = "/etc/sudoers.d/mtplx-thermalforge";

/// `visudo` where macOS keeps it, used when it is not on the search path.
pub const VISUDO_FALLBACK: &str = "/usr/sbin/visudo";

/// macOS's `security` tool, used when it is not on the search path.
pub const SECURITY_FALLBACK: &str = "/usr/bin/security";

/// Python's truthy environment check: `raw.trim().lower()` is one of `1`,
/// `true`, `yes`, `on`.
#[must_use]
pub fn env_truthy(raw: &str) -> bool {
    matches!(
        raw.trim().to_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Python's falsy environment check: `raw.trim().lower()` is one of `0`,
/// `false`, `no`, `off`.
#[must_use]
pub fn env_falsy(raw: &str) -> bool {
    matches!(
        raw.trim().to_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// Python truthiness of a JSON value: `null`, `false`, zero, and empty
/// strings, arrays and objects are false.
pub(crate) fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|raw| raw != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python's `str()` of a JSON value: a string as it is, `True`, `False`,
/// `None`, a number as JSON writes it, and a container as its `repr`.
pub(crate) fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => py_repr(other),
    }
}

/// Python's `str.isprintable` for one character: false for the general
/// categories Python counts as unprintable (Cc, Cf, Co, Cs, Zl, Zp, and Zs
/// other than the ASCII space) and for unassigned code points (Cn). Cn is
/// matched for the noncharacters and the ranges no Unicode version up to 16
/// has assigned; any other unassigned code point counts as printable.
pub(crate) fn py_isprintable(c: char) -> bool {
    const UNPRINTABLE: &[(u32, u32)] = &[
        // Cc
        (0x00, 0x1F),
        (0x7F, 0x9F),
        // Zs (U+0020 is printable), Zl and Zp
        (0xA0, 0xA0),
        (0x1680, 0x1680),
        (0x2000, 0x200A),
        (0x2028, 0x2029),
        (0x202F, 0x202F),
        (0x205F, 0x205F),
        (0x3000, 0x3000),
        // Cf
        (0xAD, 0xAD),
        (0x600, 0x605),
        (0x61C, 0x61C),
        (0x6DD, 0x6DD),
        (0x70F, 0x70F),
        (0x890, 0x891),
        (0x8E2, 0x8E2),
        (0x180E, 0x180E),
        (0x200B, 0x200F),
        (0x202A, 0x202E),
        (0x2060, 0x2064),
        (0x2066, 0x206F),
        (0xFEFF, 0xFEFF),
        (0xFFF9, 0xFFFB),
        (0x110BD, 0x110BD),
        (0x110CD, 0x110CD),
        (0x13430, 0x1343F),
        (0x1BCA0, 0x1BCA3),
        (0x1D173, 0x1D17A),
        // Co
        (0xE000, 0xF8FF),
        (0xF0000, 0xFFFFD),
        (0x0010_0000, 0x0010_FFFD),
        // Cn: the noncharacters U+FDD0..U+FDEF and unassigned stretches;
        // U+E0000..U+E00FF mixes Cn with the Cf tag characters.
        (0xFDD0, 0xFDEF),
        (0x323B0, 0x3FFFF),
        (0x40000, 0xDFFFF),
        (0xE0000, 0xE00FF),
        (0xE01F0, 0xEFFFF),
    ];
    let code = u32::from(c);
    // U+xxFFFE and U+xxFFFF are noncharacters in every plane.
    if code & 0xFFFE == 0xFFFE {
        return false;
    }
    !UNPRINTABLE
        .iter()
        .any(|&(low, high)| (low..=high).contains(&code))
}

/// Python's `repr()` of a string: single-quoted unless it holds a single
/// quote and no double quote; the backslash and the quote escaped, `\t`,
/// `\n` and `\r` by name, and any other unprintable character as `\xhh`,
/// `\uhhhh` or `\Uhhhhhhhh`.
pub(crate) fn py_str_repr(text: &str) -> String {
    use std::fmt::Write as _;
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if py_isprintable(c) => out.push(c),
            c => {
                let code = u32::from(c);
                let _ = if code <= 0xFF {
                    write!(out, "\\x{code:02x}")
                } else if code <= 0xFFFF {
                    write!(out, "\\u{code:04x}")
                } else {
                    write!(out, "\\U{code:08x}")
                };
            }
        }
    }
    out.push(quote);
    out
}

/// Python's `repr()` of a JSON value (a string as [`py_str_repr`] writes
/// it).
pub(crate) fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => py_str_repr(text),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, item)| {
                    format!(
                        "{}: {}",
                        py_repr(&Value::String(key.clone())),
                        py_repr(item)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// The environment the whole crate reads, collected once: Python's scattered
/// `os.environ.get` calls become fields, and every function takes a `&Config`
/// instead of touching the process environment.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// `HOME`; missing or empty gives `/`.
    pub home: PathBuf,
    /// `PATH` split on `:`, empty entries dropped; a missing `PATH` gives
    /// `/bin` and `/usr/bin` (Python's `os.defpath`).
    pub search_path: Vec<PathBuf>,
    /// The `ThermalForge` daemon socket (Python's
    /// `THERMALFORGE_DAEMON_SOCKET`).
    pub daemon_socket: PathBuf,
    /// The legacy `ThermalForge` daemon socket (Python's
    /// `THERMALFORGE_LEGACY_DAEMON_SOCKET`).
    pub legacy_daemon_socket: PathBuf,
    /// `MTPLX_THERMAL_CONTROL_LOG`, trimmed, `None` when empty, `~` expanded.
    pub control_log_override: Option<PathBuf>,
    /// The first non-empty (trimmed) of `MTPLX_FAN_LOCK_PATH` and
    /// `MTPLX_EXTERNAL_FAN_LOCK_PATH`, `~` expanded.
    pub fan_lock_override: Option<PathBuf>,
    /// `env_truthy(MTPLX_IGNORE_EXTERNAL_FAN_LOCK)`.
    pub ignore_external_fan_lock: bool,
    /// `env_truthy` of `MTPLX_THERMALFORGE_FORBID_LIVE` or of
    /// `MTPLX_NO_LIVE_THERMALFORGE`.
    pub forbid_live: bool,
    /// `MTPLX_BUNDLED_THERMALFORGE`, trimmed, `None` when empty.
    pub bundled_thermalforge: Option<String>,
    /// `MTPLX_GPU_CLOCK_ANCHOR` is exactly `"1"` (no trim, as Python).
    pub clock_anchor_enabled: bool,
    /// `MTPLX_SMART_FAN_SOAK_SENSOR`, trimmed, `None` when empty.
    pub soak_sensor: Option<String>,
    /// `MTPLX_DESKTOP_MAC`: `Some(true)` when `env_truthy`, `Some(false)`
    /// when `env_falsy`, else `None`.
    pub desktop_mac_override: Option<bool>,
    /// `MTPLX_SMART_FAN_SENSORLESS_DELAY_S` as Python's `float()` reads it,
    /// 8 when missing or unreadable (the controller clamps it at 0).
    pub smart_sensorless_delay_s: f64,
    /// `MTPLX_SMART_FAN_STALE_LEASE_S`, 120 when missing or unreadable,
    /// clamped at 0.
    pub smart_stale_lease_s: f64,
    /// `MTPLX_SMART_FAN_SOAK_RELEASE_C`, 75 when missing or unreadable.
    pub smart_soak_release_c: f64,
    /// `MTPLX_SMART_FAN_SOAK_HOLD_CAP_S`, 180 when missing or unreadable,
    /// clamped at 0.
    pub smart_soak_hold_cap_s: f64,
    /// The first non-empty (trimmed) of `USER` and `LOGNAME`: the account
    /// Python's `_current_user` names before it asks the password database.
    pub user: Option<String>,
    /// Where temporary files go, as Python's `tempfile.gettempdir` picks it
    /// from the environment: the first non-empty of `TMPDIR`, `TEMP` and
    /// `TMP`, else `/tmp`.
    pub temp_dir: PathBuf,
    /// The sudoers fragment `--grant-sudo` installs and `--revoke-sudo`
    /// removes ([`SUDOERS_FILE`]).
    pub sudoers_file: PathBuf,
    /// The `visudo` to run when none is on the search path
    /// ([`VISUDO_FALLBACK`]).
    pub visudo_fallback: PathBuf,
    /// The `security` tool to run when none is on the search path and this
    /// one exists ([`SECURITY_FALLBACK`]).
    pub security_fallback: PathBuf,
}

/// Python's `float()` of a string: surrounding whitespace ignored, `_`
/// allowed only between two digits, `inf` and `nan` read; anything else is
/// `None` (Python's `ValueError`).
#[must_use]
pub fn py_float(raw: &str) -> Option<f64> {
    let text = raw.trim();
    let bytes = text.as_bytes();
    let mut cleaned = String::with_capacity(text.len());
    for (index, ch) in text.char_indices() {
        if ch == '_' {
            let digit_before = index > 0 && bytes[index - 1].is_ascii_digit();
            let digit_after = bytes.get(index + 1).is_some_and(u8::is_ascii_digit);
            if !(digit_before && digit_after) {
                return None;
            }
        } else {
            cleaned.push(ch);
        }
    }
    cleaned.parse::<f64>().ok()
}

/// Python's `str.isspace` for one character: Unicode white space plus the
/// separators `\x1c`..`\x1f`, which Python also counts.
pub(crate) fn py_isspace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

/// Python's `str.strip()`.
pub(crate) fn py_strip(text: &str) -> &str {
    text.trim_matches(py_isspace)
}

/// Python's `str.split()`: runs of white space separate, and none is empty.
pub(crate) fn py_split(text: &str) -> Vec<&str> {
    text.split(py_isspace)
        .filter(|part| !part.is_empty())
        .collect()
}

/// Python's `str.splitlines()`: lines end at `\n`, `\r`, `\r\n`, `\v`,
/// `\f`, `\x1c`, `\x1d`, `\x1e`, `\x85`, ` ` or ` `, and a final
/// line without an ending still counts.
pub(crate) fn py_splitlines(text: &str) -> Vec<&str> {
    let is_boundary = |ch: char| {
        matches!(
            ch,
            '\n' | '\r'
                | '\u{0b}'
                | '\u{0c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        )
    };
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        if !is_boundary(ch) {
            continue;
        }
        lines.push(&text[start..index]);
        start = index + ch.len_utf8();
        if ch == '\r' && chars.peek().is_some_and(|&(_, next)| next == '\n') {
            chars.next();
            start += 1;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// Python's `round(value, ndigits)` for a float: the exact binary value
/// rounded to `ndigits` decimals, ties to even. Formatting with a precision
/// rounds exactly that way, and parsing the digits back gives the nearest
/// float, as Python does.
pub(crate) fn py_round(value: f64, ndigits: usize) -> f64 {
    format!("{value:.ndigits$}").parse().unwrap_or(value)
}

/// Python 3.12+'s built-in `sum()` of floats from its start value `0`: the
/// first float added to the integer 0, then Neumaier's compensated sum, the
/// compensation added at the end when it is finite and non-zero.
pub(crate) fn py_sum(values: &[f64]) -> f64 {
    let Some((first, rest)) = values.split_first() else {
        return 0.0;
    };
    let mut total = 0.0 + first;
    let mut compensation = 0.0;
    for &value in rest {
        let next = total + value;
        if total.abs() >= value.abs() {
            compensation += (total - next) + value;
        } else {
            compensation += (value - next) + total;
        }
        total = next;
    }
    if compensation != 0.0 && compensation.is_finite() {
        total += compensation;
    }
    total
}

/// Python's `float(n)` of an integer (or `int / int` operand): the nearest
/// `f64`, ties to even, assembled from the integer's bits.
pub(crate) fn wide_f64(value: i128) -> f64 {
    /// The significand's width, the hidden bit included.
    const SIGNIFICAND: u32 = f64::MANTISSA_DIGITS;
    let magnitude = value.unsigned_abs();
    if magnitude == 0 {
        return 0.0;
    }
    let width = u128::BITS - magnitude.leading_zeros();
    let mut exponent = width - 1;
    let mut significand = if width <= SIGNIFICAND {
        magnitude << (SIGNIFICAND - width)
    } else {
        // Drop the low bits, rounding half to even.
        let dropped = width - SIGNIFICAND;
        let kept = magnitude >> dropped;
        let rest = magnitude & ((1_u128 << dropped) - 1);
        let half = 1_u128 << (dropped - 1);
        kept + u128::from(rest > half || (rest == half && kept & 1 == 1))
    };
    if significand >> SIGNIFICAND != 0 {
        // Rounding carried into a new top bit.
        significand >>= 1;
        exponent += 1;
    }
    let fraction = u64::try_from(significand & ((1_u128 << (SIGNIFICAND - 1)) - 1)).unwrap_or(0);
    let sign = u64::from(value < 0) << 63;
    f64::from_bits(sign | (u64::from(exponent + 1023) << (SIGNIFICAND - 1)) | fraction)
}

/// `value` as an `i64` the way `value as i64` converts it: toward zero,
/// saturating past the range, and 0 for NaN, decoded from the float's bits.
pub(crate) fn f64_to_i64(value: f64) -> i64 {
    /// 2^63, the first magnitude past `i64`.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if value.is_nan() {
        return 0;
    }
    if value >= LIMIT {
        return i64::MAX;
    }
    if value <= -LIMIT {
        return i64::MIN;
    }
    let bits = value.abs().to_bits();
    let biased = (bits >> 52) & 0x7ff;
    if biased < 1023 {
        // |value| < 1, subnormals and zero included.
        return 0;
    }
    let power = biased - 1023;
    let significand = (bits & ((1_u64 << 52) - 1)) | (1_u64 << 52);
    let magnitude = if power >= 52 {
        significand << (power - 52)
    } else {
        significand >> (52 - power)
    };
    let magnitude = i64::try_from(magnitude).unwrap_or(i64::MAX);
    if value < 0.0 { -magnitude } else { magnitude }
}

/// Python's `max(0.0, value)`: `value` when it is above 0, else `0.0` (a NaN
/// and `-0.0` included).
pub(crate) fn py_max0(value: f64) -> f64 {
    if value > 0.0 { value } else { 0.0 }
}

/// Python's `bytes.decode("utf-8", errors="ignore")`: invalid sequences are
/// dropped.
pub(crate) fn decode_utf8_ignore(bytes: &[u8]) -> String {
    bytes.utf8_chunks().map(|chunk| chunk.valid()).collect()
}

/// `lookup(key)` read by Python's `float()`, or `default` when missing or
/// unreadable.
fn env_float(lookup: &impl Fn(&str) -> Option<String>, key: &str, default: f64) -> f64 {
    lookup(key)
        .and_then(|raw| py_float(&raw))
        .unwrap_or(default)
}

/// `~` becomes `home`; a value starting `~/` becomes `home` joined with the
/// rest; anything else is used as given.
fn expand_tilde(home: &Path, raw: &str) -> PathBuf {
    if raw == "~" {
        home.to_path_buf()
    } else if let Some(rest) = raw.strip_prefix("~/") {
        home.join(rest)
    } else {
        PathBuf::from(raw)
    }
}

/// The first non-empty (trimmed) lookup over `keys`, `~` expanded under
/// `home` — Python's `or`-chains over `os.environ.get`.
fn first_expanded_override(
    lookup: &impl Fn(&str) -> Option<String>,
    keys: &[&str],
    home: &Path,
) -> Option<PathBuf> {
    for key in keys {
        if let Some(raw) = lookup(key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(expand_tilde(home, trimmed));
            }
        }
    }
    None
}

impl Config {
    /// Build every field from `lookup`, the environment lookup the crate
    /// performs nowhere else.
    #[must_use]
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let home_raw = lookup("HOME").unwrap_or_default();
        let home = if home_raw.is_empty() {
            PathBuf::from("/")
        } else {
            PathBuf::from(home_raw)
        };
        let search_path = match lookup("PATH") {
            Some(path) => path
                .split(':')
                .filter(|entry| !entry.is_empty())
                .map(PathBuf::from)
                .collect(),
            None => vec![PathBuf::from("/bin"), PathBuf::from("/usr/bin")],
        };
        let control_log_override =
            first_expanded_override(&lookup, &["MTPLX_THERMAL_CONTROL_LOG"], &home);
        let fan_lock_override = first_expanded_override(
            &lookup,
            &["MTPLX_FAN_LOCK_PATH", "MTPLX_EXTERNAL_FAN_LOCK_PATH"],
            &home,
        );
        Self {
            home,
            search_path,
            daemon_socket: PathBuf::from(DEFAULT_DAEMON_SOCKET),
            legacy_daemon_socket: PathBuf::from(LEGACY_DAEMON_SOCKET),
            control_log_override,
            fan_lock_override,
            ignore_external_fan_lock: lookup("MTPLX_IGNORE_EXTERNAL_FAN_LOCK")
                .is_some_and(|raw| env_truthy(&raw)),
            forbid_live: [
                "MTPLX_THERMALFORGE_FORBID_LIVE",
                "MTPLX_NO_LIVE_THERMALFORGE",
            ]
            .into_iter()
            .any(|key| lookup(key).is_some_and(|raw| env_truthy(&raw))),
            bundled_thermalforge: lookup("MTPLX_BUNDLED_THERMALFORGE")
                .map(|raw| raw.trim().to_string())
                .filter(|value| !value.is_empty()),
            clock_anchor_enabled: lookup("MTPLX_GPU_CLOCK_ANCHOR").is_some_and(|raw| raw == "1"),
            soak_sensor: lookup("MTPLX_SMART_FAN_SOAK_SENSOR")
                .map(|raw| raw.trim().to_string())
                .filter(|value| !value.is_empty()),
            desktop_mac_override: lookup("MTPLX_DESKTOP_MAC").and_then(|raw| {
                if env_truthy(&raw) {
                    Some(true)
                } else if env_falsy(&raw) {
                    Some(false)
                } else {
                    None
                }
            }),
            smart_sensorless_delay_s: env_float(&lookup, "MTPLX_SMART_FAN_SENSORLESS_DELAY_S", 8.0),
            smart_stale_lease_s: env_float(&lookup, "MTPLX_SMART_FAN_STALE_LEASE_S", 120.0)
                .max(0.0),
            smart_soak_release_c: env_float(&lookup, "MTPLX_SMART_FAN_SOAK_RELEASE_C", 75.0),
            smart_soak_hold_cap_s: env_float(&lookup, "MTPLX_SMART_FAN_SOAK_HOLD_CAP_S", 180.0)
                .max(0.0),
            user: ["USER", "LOGNAME"].into_iter().find_map(|key| {
                lookup(key)
                    .map(|raw| raw.trim().to_owned())
                    .filter(|value| !value.is_empty())
            }),
            temp_dir: ["TMPDIR", "TEMP", "TMP"]
                .into_iter()
                .find_map(|key| lookup(key).filter(|value| !value.is_empty()))
                .map_or_else(|| PathBuf::from("/tmp"), PathBuf::from),
            sudoers_file: PathBuf::from(SUDOERS_FILE),
            visudo_fallback: PathBuf::from(VISUDO_FALLBACK),
            security_fallback: PathBuf::from(SECURITY_FALLBACK),
        }
    }

    /// The only place the crate reads the process environment.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// `~/.mtplx/bin`, where MTPLX installs its own `thermalforge`.
    #[must_use]
    pub fn thermalforge_dir(&self) -> PathBuf {
        self.home.join(".mtplx").join("bin")
    }

    /// `~/.mtplx/bin/thermalforge`: the copy MTPLX owns and installs.
    #[must_use]
    pub fn thermalforge_path(&self) -> PathBuf {
        self.thermalforge_dir().join("thermalforge")
    }

    /// `~/.mtplx/build/ThermalForge`, the source checkout `--install`
    /// builds (Python's `THERMALFORGE_BUILD_DIR`).
    #[must_use]
    pub fn thermalforge_build_dir(&self) -> PathBuf {
        self.home.join(".mtplx").join("build").join("ThermalForge")
    }

    /// `~/.mtplx/max-active.json`, the max-session marker.
    #[must_use]
    pub fn max_marker_path(&self) -> PathBuf {
        self.home.join(".mtplx").join("max-active.json")
    }

    /// `(path, redirected)` for the JSONL fan audit log: the override when
    /// set, else `~/.mtplx/logs/thermal-control.log`.
    #[must_use]
    pub fn control_log_path(&self) -> (PathBuf, bool) {
        match &self.control_log_override {
            Some(path) => (path.clone(), true),
            None => (
                self.home
                    .join(".mtplx")
                    .join("logs")
                    .join("thermal-control.log"),
                false,
            ),
        }
    }

    /// `fan_lock_override`, else
    /// `~/.mtplx/locks/thermalforge-max.lock`.
    #[must_use]
    pub fn fan_lock_path(&self) -> PathBuf {
        self.fan_lock_override.clone().unwrap_or_else(|| {
            self.home
                .join(".mtplx")
                .join("locks")
                .join("thermalforge-max.lock")
        })
    }

    /// The first `dir.join(name)` over `search_path` that is a regular file
    /// (following symlinks) with any execute bit set — Python's
    /// `shutil.which`.
    #[must_use]
    pub fn which(&self, name: &str) -> Option<PathBuf> {
        use std::os::unix::fs::PermissionsExt;
        self.search_path
            .iter()
            .map(|dir| dir.join(name))
            .find(|path| {
                path.metadata()
                    .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
            })
    }
}

/// The thermal control state: the [`Config`] every later call takes, plus the
/// cached detection result Python's `detect_thermal_control` keeps in its
/// `lru_cache`.
pub struct Thermal {
    config: Config,
    detection: Mutex<Option<Value>>,
    sidecar: Option<lifecycle::SidecarSpawner>,
}

impl Thermal {
    /// A thermal controller with an empty detection cache and no sidecar
    /// launcher (a max lease then has no watchdog process).
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self {
            config,
            detection: Mutex::new(None),
            sidecar: None,
        }
    }

    /// The same controller, starting each max lease's fan-restore sidecar
    /// through `spawner` (see [`lifecycle::command_spawner`]).
    #[must_use]
    pub fn with_sidecar(mut self, spawner: lifecycle::SidecarSpawner) -> Self {
        self.sidecar = Some(spawner);
        self
    }

    /// The config every probe and log call takes.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// A clone of the cached detection result, if detection ran.
    #[must_use]
    pub fn cached_detection(&self) -> Option<Value> {
        self.detection
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Drop the cached detection result: Python's
    /// `detect_thermal_control.cache_clear()`.
    pub fn clear_detection_cache(&self) {
        *self
            .detection
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::os::unix::fs::PermissionsExt as _;
    use std::path::PathBuf;

    use super::{
        Config, decode_utf8_ignore, env_falsy, env_truthy, f64_to_i64, py_float, py_max0, py_round,
        py_split, py_splitlines, py_strip, py_sum, wide_f64,
    };

    #[test]
    fn py_round_rounds_like_python() {
        // Each value is what Python 3.14's `round(value, ndigits)` gives.
        for (value, ndigits, want) in [
            (0.125, 2, 0.12),
            (0.375, 2, 0.38),
            (0.25, 1, 0.2),
            (2.5, 0, 2.0),
            (0.5, 0, 0.0),
            (1.005, 2, 1.0),
            (2.675, 2, 2.67),
            (-0.125, 2, -0.12),
            (12.345, 2, 12.35),
            (0.0625, 3, 0.062),
        ] {
            assert_eq!(
                py_round(value, ndigits).to_bits(),
                f64::to_bits(want),
                "round({value}, {ndigits})"
            );
        }
        assert!(py_round(f64::NAN, 2).is_nan());
        assert_eq!(
            py_round(f64::INFINITY, 2).to_bits(),
            f64::INFINITY.to_bits()
        );
    }

    #[test]
    fn py_sum_is_compensated_like_python_312() {
        // Python 3.14: sum([0.1] * 10) == 1.0 and sum([1e16, 1.0, -1e16]) == 1.0.
        assert_eq!(py_sum(&[0.1; 10]).to_bits(), 1.0_f64.to_bits());
        assert_eq!(py_sum(&[1e16, 1.0, -1e16]).to_bits(), 1.0_f64.to_bits());
        assert_eq!(py_sum(&[]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(py_sum(&[-0.0]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(py_max0(-0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(py_max0(f64::NAN).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn integer_float_conversions_round_like_as() {
        let two = 2.0_f64;
        // The nearest float, ties to even, as `as f64` gives.
        for (value, want) in [
            (0_i128, 0.0),
            (1, 1.0),
            (-1, -1.0),
            (9_007_199_254_740_993, two.powi(53)),
            (9_007_199_254_740_995, two.powi(53) + 4.0),
            (9_007_199_254_740_997, two.powi(53) + 4.0),
            (-(1_i128 << 60) - 1, -two.powi(60)),
            (i128::from(i64::MAX), two.powi(63)),
            (i128::MIN, -two.powi(127)),
        ] {
            assert_eq!(wide_f64(value).to_bits(), want.to_bits(), "{value}");
        }
        // Toward zero, saturating, NaN to 0, as `as i64` gives.
        for (value, want) in [
            (2.9, 2),
            (-2.9, -2),
            (0.5, 0),
            (-0.0, 0),
            (f64::NAN, 0),
            (1e300, i64::MAX),
            (-1e300, i64::MIN),
            (f64::INFINITY, i64::MAX),
            (two.powi(52) + 1.0, 4_503_599_627_370_497),
            (two.powi(63) - 1024.0, 9_223_372_036_854_774_784),
            (-two.powi(63), i64::MIN),
        ] {
            assert_eq!(f64_to_i64(value), want, "{value}");
        }
    }

    #[test]
    fn python_text_helpers_split_like_python() {
        assert_eq!(py_strip("\u{1c} a b \u{a0}"), "a b");
        assert_eq!(py_split(" a \u{1f}b\t c "), ["a", "b", "c"]);
        assert_eq!(
            py_splitlines("a\r\nb\rc\u{0b}d\u{1e}e\n\nf"),
            ["a", "b", "c", "d", "e", "", "f"]
        );
        assert_eq!(py_splitlines("x\n"), ["x"]);
        assert!(py_splitlines("").is_empty());
        assert_eq!(decode_utf8_ignore(b"Mac\xff17,7\xc3"), "Mac17,7");
    }

    fn config_from(entries: &[(&str, &str)]) -> Config {
        let map: HashMap<String, String> = entries
            .iter()
            .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
            .collect();
        Config::from_lookup(|key| map.get(key).cloned())
    }

    #[test]
    fn forbid_live_reads_either_env_key() {
        assert!(config_from(&[("MTPLX_NO_LIVE_THERMALFORGE", " ON ")]).forbid_live);
        assert!(config_from(&[("MTPLX_THERMALFORGE_FORBID_LIVE", "yes")]).forbid_live);
        assert!(!config_from(&[("MTPLX_NO_LIVE_THERMALFORGE", "off")]).forbid_live);
        assert!(!config_from(&[]).forbid_live);
    }

    #[test]
    fn tilde_overrides_expand_under_home() {
        let config = config_from(&[
            ("HOME", "/tmp/home-x"),
            ("MTPLX_THERMAL_CONTROL_LOG", "~/x"),
            ("MTPLX_FAN_LOCK_PATH", "~/locks/fan.lock"),
        ]);
        assert_eq!(
            config.control_log_override,
            Some(PathBuf::from("/tmp/home-x/x"))
        );
        assert_eq!(
            config.fan_lock_override,
            Some(PathBuf::from("/tmp/home-x/locks/fan.lock"))
        );
        // The first non-empty key wins; an empty first key falls through.
        let config = config_from(&[
            ("HOME", "/tmp/home-x"),
            ("MTPLX_FAN_LOCK_PATH", "  "),
            ("MTPLX_EXTERNAL_FAN_LOCK_PATH", "/abs/fan.lock"),
        ]);
        assert_eq!(
            config.fan_lock_override,
            Some(PathBuf::from("/abs/fan.lock"))
        );
    }

    #[test]
    fn py_float_reads_what_python_float_reads() {
        assert_eq!(py_float(" 80.5 "), Some(80.5));
        assert_eq!(py_float("1e1"), Some(10.0));
        assert_eq!(py_float("-3"), Some(-3.0));
        assert_eq!(py_float("1_000.5"), Some(1000.5));
        assert_eq!(py_float("+inf"), Some(f64::INFINITY));
        assert!(py_float("NaN").is_some_and(f64::is_nan));
        for bad in ["", "bogus", "_1", "1_", "1__0", "1._5", "0x10", "1 0"] {
            assert_eq!(py_float(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn smart_fan_settings_default_and_clamp() {
        let config = config_from(&[]);
        assert_eq!(config.smart_sensorless_delay_s.to_bits(), 8.0_f64.to_bits());
        assert_eq!(config.smart_stale_lease_s.to_bits(), 120.0_f64.to_bits());
        assert_eq!(config.smart_soak_release_c.to_bits(), 75.0_f64.to_bits());
        assert_eq!(config.smart_soak_hold_cap_s.to_bits(), 180.0_f64.to_bits());
        let config = config_from(&[
            ("MTPLX_SMART_FAN_STALE_LEASE_S", "-1"),
            ("MTPLX_SMART_FAN_SOAK_HOLD_CAP_S", "oops"),
            ("MTPLX_SMART_FAN_SOAK_RELEASE_C", "-4"),
        ]);
        assert_eq!(config.smart_stale_lease_s.to_bits(), 0.0_f64.to_bits());
        assert_eq!(config.smart_soak_hold_cap_s.to_bits(), 180.0_f64.to_bits());
        assert_eq!(config.smart_soak_release_c.to_bits(), (-4.0_f64).to_bits());
    }

    #[test]
    fn desktop_mac_override_is_tristate() {
        assert_eq!(
            config_from(&[("MTPLX_DESKTOP_MAC", "yes")]).desktop_mac_override,
            Some(true)
        );
        assert_eq!(
            config_from(&[("MTPLX_DESKTOP_MAC", "off")]).desktop_mac_override,
            Some(false)
        );
        assert_eq!(
            config_from(&[("MTPLX_DESKTOP_MAC", "maybe")]).desktop_mac_override,
            None
        );
    }

    #[test]
    fn path_split_drops_empty_entries() {
        let config = config_from(&[("PATH", "/a::/b")]);
        assert_eq!(
            config.search_path,
            vec![PathBuf::from("/a"), PathBuf::from("/b")]
        );
        // A missing PATH gives Python's os.defpath.
        let config = config_from(&[]);
        assert_eq!(
            config.search_path,
            vec![PathBuf::from("/bin"), PathBuf::from("/usr/bin")]
        );
    }

    #[test]
    fn which_skips_a_non_executable_file_of_the_same_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let first = dir.path().join("first");
        let second = dir.path().join("second");
        std::fs::create_dir(&first).expect("mkdir first");
        std::fs::create_dir(&second).expect("mkdir second");
        let quiet = first.join("tool");
        std::fs::write(&quiet, b"#!/bin/sh\n").expect("write quiet");
        std::fs::set_permissions(&quiet, std::fs::Permissions::from_mode(0o644))
            .expect("chmod quiet");
        let loud = second.join("tool");
        std::fs::write(&loud, b"#!/bin/sh\n").expect("write loud");
        std::fs::set_permissions(&loud, std::fs::Permissions::from_mode(0o755))
            .expect("chmod loud");
        let config = Config::from_lookup(|key| match key {
            "PATH" => Some(format!("{}:{}", first.display(), second.display())),
            _ => None,
        });
        assert_eq!(config.which("tool"), Some(loud));
        assert_eq!(config.which("missing-tool"), None);
    }

    #[test]
    fn user_and_temp_dir_read_python_order() {
        let config = config_from(&[("USER", "  "), ("LOGNAME", " log.name ")]);
        assert_eq!(config.user.as_deref(), Some("log.name"));
        assert_eq!(config_from(&[]).user, None);
        let config = config_from(&[("TMPDIR", ""), ("TEMP", "/t/temp"), ("TMP", "/t/tmp")]);
        assert_eq!(config.temp_dir, PathBuf::from("/t/temp"));
        assert_eq!(config_from(&[]).temp_dir, PathBuf::from("/tmp"));
        let config = config_from(&[("HOME", "/h")]);
        assert_eq!(
            config.sudoers_file,
            PathBuf::from("/etc/sudoers.d/mtplx-thermalforge")
        );
        assert_eq!(
            config.thermalforge_build_dir(),
            PathBuf::from("/h/.mtplx/build/ThermalForge")
        );
    }

    #[test]
    fn str_repr_matches_python() {
        use super::py_str_repr;
        assert_eq!(py_str_repr("plain"), "'plain'");
        assert_eq!(py_str_repr("it's"), r#""it's""#);
        assert_eq!(py_str_repr(r#"a'b"c"#), r#"'a\'b"c'"#);
        assert_eq!(py_str_repr("t\tn\nr\rb\\"), r"'t\tn\nr\rb\\'");
        assert_eq!(
            py_str_repr("\u{b}\u{7f}\u{a0}\u{200b}\u{e000}\u{10fffd}\u{e9} "),
            "'\\x0b\\x7f\\xa0\\u200b\\ue000\\U0010fffd\u{e9} '"
        );
    }

    #[test]
    fn env_helpers_match_python_sets() {
        assert!(env_truthy("1") && env_truthy("TRUE") && env_truthy(" yes ") && env_truthy("on"));
        assert!(!env_truthy("0") && !env_truthy("") && !env_truthy("maybe"));
        assert!(env_falsy("0") && env_falsy("False") && env_falsy(" no") && env_falsy("OFF "));
        assert!(!env_falsy("1") && !env_falsy("") && !env_falsy("maybe"));
    }
}
