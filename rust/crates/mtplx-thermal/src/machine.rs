//! What kind of Mac this is and how it is powered, for Overdrive: the port of
//! Python's `_sysctlbyname_str`, `_read_hw_model`,
//! `_read_has_internal_battery`, `detect_fan_count`, `detect_chassis_class`,
//! the `pmset` and `IOKit` power-mode readers and
//! `_default_fan_controller_available` (`mtplx/overdrive.py`).
//!
//! Every read is unprivileged and changes nothing: `sysctlbyname` and the
//! `IOKit` power-management preferences are read in-process, and the only
//! programs run are the read-only queries `/usr/sbin/sysctl -n hw.model` and
//! `/usr/bin/pmset -g batt`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use serde_json::Value;

use crate::iokit::{self, PmSection};
use crate::telemetry::{ThermalTelemetry, read_applesmc_telemetry, read_thermalforge_telemetry};
use crate::{Config, Thermal, decode_utf8_ignore, py_split, py_splitlines, py_strip, py_truthy};

/// A `MacBook` Pro: fans, a battery.
pub const CHASSIS_MACBOOK_PRO: &str = "macbook_pro";
/// A `MacBook` Air: fanless, a battery.
pub const CHASSIS_MACBOOK_AIR: &str = "macbook_air";
/// A Mac Studio, mini, Pro or iMac: fans, no battery.
pub const CHASSIS_DESKTOP_STUDIO_MINI: &str = "desktop_studio_mini";
/// Not macOS, or a model that cannot be placed.
pub const CHASSIS_UNKNOWN: &str = "unknown";

const MACBOOK_AIR_MODEL_PREFIXES: [&str; 1] = ["MacBookAir"];
const MACBOOK_PRO_MODEL_PREFIXES: [&str; 1] = ["MacBookPro"];
const DESKTOP_MODEL_PREFIXES: [&str; 4] = ["MacStudio", "Macmini", "MacPro", "iMac"];

/// Python's `_MACBOOK_AIR_MODELS`.
const MACBOOK_AIR_MODELS: [&str; 8] = [
    "Mac14,2", "Mac14,15", "Mac15,12", "Mac15,13", "Mac16,12", "Mac16,13", "Mac17,3", "Mac17,4",
];

/// Python's `_MACBOOK_PRO_MODELS`.
const MACBOOK_PRO_MODELS: [&str; 20] = [
    "Mac14,5", "Mac14,6", "Mac14,7", "Mac14,9", "Mac14,10", "Mac15,3", "Mac15,6", "Mac15,7",
    "Mac15,8", "Mac15,9", "Mac15,10", "Mac15,11", "Mac16,1", "Mac16,5", "Mac16,6", "Mac16,7",
    "Mac16,8", "Mac17,2", "Mac17,6", "Mac17,7",
];

/// Python's `_DESKTOP_MODELS`.
const DESKTOP_MODELS: [&str; 15] = [
    "Mac13,1", "Mac13,2", "Mac14,3", "Mac14,8", "Mac14,12", "Mac14,13", "Mac14,14", "Mac15,4",
    "Mac15,5", "Mac15,14", "Mac16,2", "Mac16,3", "Mac16,9", "Mac16,10", "Mac16,11",
];

/// The timeout Python gives `sysctl` and `pmset`.
const QUERY_TIMEOUT: Duration = Duration::from_millis(1500);

/// Python's `sys.platform` for this build: `darwin` on macOS.
#[must_use]
pub fn sys_platform() -> &'static str {
    if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(windows) {
        "win32"
    } else {
        std::env::consts::OS
    }
}

/// Run a read-only system query (an absolute path, no live fan-control
/// binary) as Python's `subprocess.run`: `Some(stdout)` when it exited 0.
fn query_stdout(command: &[&str]) -> Option<String> {
    static QUERY_CONFIG: OnceLock<Config> = OnceLock::new();
    let config = QUERY_CONFIG.get_or_init(|| Config::from_lookup(|_| None));
    let command: Vec<String> = command.iter().map(|&part| part.to_owned()).collect();
    let result = crate::run_probe(config, &command, QUERY_TIMEOUT);
    if !result.get("ok").is_some_and(py_truthy) {
        return None;
    }
    Some(
        result
            .get("stdout")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
    )
}

/// Python's `_sysctlbyname_str`: a string sysctl read in-process (no
/// subprocess), invalid UTF-8 dropped, stripped; `""` off macOS or when the
/// read fails.
#[must_use]
pub fn sysctlbyname_str(name: &str) -> String {
    if sys_platform() != "darwin" {
        return String::new();
    }
    iokit::sysctl_bytes(name).map_or_else(String::new, |bytes| {
        py_strip(&decode_utf8_ignore(&bytes)).to_owned()
    })
}

/// Python's `_read_hw_model`: `hw.model` in-process, else (when
/// `allow_subprocess`) from `/usr/sbin/sysctl -n hw.model`; `""` off macOS
/// or when both fail.
#[must_use]
pub fn read_hw_model(allow_subprocess: bool) -> String {
    if sys_platform() != "darwin" {
        return String::new();
    }
    let in_proc = sysctlbyname_str("hw.model");
    if !in_proc.is_empty() {
        return in_proc;
    }
    if !allow_subprocess {
        return String::new();
    }
    query_stdout(&["/usr/sbin/sysctl", "-n", "hw.model"])
        .map_or_else(String::new, |stdout| py_strip(&stdout).to_owned())
}

/// Python's `_read_has_internal_battery`: whether `/usr/bin/pmset -g batt`
/// lists an `InternalBattery`; `None` off macOS, without subprocesses, or
/// when `pmset` fails or prints nothing.
#[must_use]
pub fn read_has_internal_battery(allow_subprocess: bool) -> Option<bool> {
    if sys_platform() != "darwin" || !allow_subprocess {
        return None;
    }
    let stdout = query_stdout(&["/usr/bin/pmset", "-g", "batt"])?;
    if py_strip(&stdout).is_empty() {
        return None;
    }
    Some(stdout.contains("InternalBattery"))
}

/// Python's `detect_fan_count`: the fan count from `AppleSMC`, else (when
/// `allow_subprocess`) from `ThermalForge`; `None` off macOS or when neither
/// says.
#[must_use]
pub fn detect_fan_count(thermal: &Thermal, allow_subprocess: bool) -> Option<i64> {
    if sys_platform() != "darwin" {
        return None;
    }
    detect_fan_count_from(allow_subprocess, read_applesmc_telemetry, || {
        read_thermalforge_telemetry(thermal)
    })
}

/// [`detect_fan_count`]'s rule over the two readers, platform check aside:
/// the `AppleSMC` count when it has one, else the `ThermalForge` count when
/// `allow_subprocess` (the reader is not called otherwise).
pub fn detect_fan_count_from(
    allow_subprocess: bool,
    applesmc: impl FnOnce() -> Option<ThermalTelemetry>,
    thermalforge: impl FnOnce() -> Option<ThermalTelemetry>,
) -> Option<i64> {
    if let Some(count) = applesmc().and_then(|smc| smc.fan_count) {
        return Some(count);
    }
    if allow_subprocess {
        return thermalforge().and_then(|tf| tf.fan_count);
    }
    None
}

/// Python's `detect_chassis_class` keyword arguments: each `None` is read
/// from the machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChassisHints {
    /// Stands in for `sys.platform`.
    pub platform: Option<String>,
    /// Stands in for `hw.model`.
    pub hw_model: Option<String>,
    /// Stands in for `pmset -g batt`.
    pub has_battery: Option<bool>,
    /// Stands in for [`detect_fan_count`].
    pub fan_count: Option<i64>,
    /// Whether the readers may run subprocesses.
    pub allow_subprocess: bool,
}

impl Default for ChassisHints {
    /// Every hint `None`, subprocesses allowed: Python's defaults.
    fn default() -> Self {
        Self {
            platform: None,
            hw_model: None,
            has_battery: None,
            fan_count: None,
            allow_subprocess: true,
        }
    }
}

/// Whether `model` is one of `models` or starts with one of `prefixes`.
fn model_matches(model: &str, models: &[&str], prefixes: &[&str]) -> bool {
    models.contains(&model) || prefixes.iter().any(|prefix| model.starts_with(prefix))
}

/// Python's `detect_chassis_class`: [`CHASSIS_MACBOOK_AIR`],
/// [`CHASSIS_MACBOOK_PRO`] or [`CHASSIS_DESKTOP_STUDIO_MINI`] by the model
/// identifier (known ids, then name prefixes, in that order); an unknown
/// model by its battery (none: desktop) and then its fans (none: Air, else
/// Pro); [`CHASSIS_UNKNOWN`] off macOS or when the battery cannot be read.
/// A hint given in `hints` is used instead of reading the machine.
#[must_use]
pub fn detect_chassis_class(thermal: &Thermal, hints: &ChassisHints) -> &'static str {
    let platform = hints.platform.as_deref().unwrap_or(sys_platform());
    if platform != "darwin" {
        return CHASSIS_UNKNOWN;
    }
    let model_raw = hints
        .hw_model
        .clone()
        .unwrap_or_else(|| read_hw_model(hints.allow_subprocess));
    let model = py_strip(&model_raw);
    if model_matches(model, &MACBOOK_AIR_MODELS, &MACBOOK_AIR_MODEL_PREFIXES) {
        return CHASSIS_MACBOOK_AIR;
    }
    if model_matches(model, &MACBOOK_PRO_MODELS, &MACBOOK_PRO_MODEL_PREFIXES) {
        return CHASSIS_MACBOOK_PRO;
    }
    if model_matches(model, &DESKTOP_MODELS, &DESKTOP_MODEL_PREFIXES) {
        return CHASSIS_DESKTOP_STUDIO_MINI;
    }
    // Future or unrecognised model ids: infer from battery and fans.
    match hints
        .has_battery
        .or_else(|| read_has_internal_battery(hints.allow_subprocess))
    {
        Some(false) => CHASSIS_DESKTOP_STUDIO_MINI,
        Some(true) => {
            let fans = hints
                .fan_count
                .or_else(|| detect_fan_count(thermal, hints.allow_subprocess));
            if fans == Some(0) {
                CHASSIS_MACBOOK_AIR
            } else {
                CHASSIS_MACBOOK_PRO
            }
        }
        None => CHASSIS_UNKNOWN,
    }
}

/// Python's `int(text)` for a decimal string: surrounding white space, one
/// sign and single underscores between digits allowed; `None` for anything
/// else (Python's `ValueError`). Non-ASCII digits, which Python also reads,
/// and values past `i64` give `None`.
fn py_int(text: &str) -> Option<i64> {
    let text = py_strip(text);
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
        || !digits.chars().all(|ch| ch.is_ascii_digit() || ch == '_')
    {
        return None;
    }
    let cleaned: String = digits.chars().filter(|&ch| ch != '_').collect();
    let signed = if negative {
        format!("-{cleaned}")
    } else {
        cleaned
    };
    signed.parse().ok()
}

/// Python's `_parse_pmset_section_powermode`: the `powermode` integer of the
/// first section (a line ending in `:`) whose lowercased name starts with
/// `section_prefix`; `None` when there is none or it is not an integer.
#[must_use]
pub fn parse_pmset_section_powermode(
    pmset_custom_output: &str,
    section_prefix: &str,
) -> Option<i64> {
    let prefix = section_prefix.to_lowercase();
    let mut in_section = false;
    for raw_line in py_splitlines(pmset_custom_output) {
        let line = py_strip(raw_line);
        if line.ends_with(':') {
            in_section = line.to_lowercase().starts_with(&prefix);
            continue;
        }
        if in_section {
            let parts = py_split(line);
            if parts.len() >= 2 && parts[0] == "powermode" {
                return py_int(parts[1]);
            }
        }
    }
    None
}

/// Python's `parse_pmset_ac_powermode`: the AC Power `powermode` of `pmset
/// -g custom` output.
#[must_use]
pub fn parse_pmset_ac_powermode(pmset_custom_output: &str) -> Option<i64> {
    parse_pmset_section_powermode(pmset_custom_output, "ac power")
}

/// Python's `parse_pmset_battery_powermode`: the Battery Power `powermode`
/// of `pmset -g custom` output.
#[must_use]
pub fn parse_pmset_battery_powermode(pmset_custom_output: &str) -> Option<i64> {
    parse_pmset_section_powermode(pmset_custom_output, "battery power")
}

/// Python's `_decode_iokit_pm_section_powermode`: `IOKit`'s `LowPowerMode` and
/// `HighPowerMode` as `pmset`'s `powermode` (0 automatic, 1 low, 2 high). A
/// low value of 0, 1 or 2 is the mode, except that 0 with high 1 is 2; with
/// no such low value, high 1 is 2; anything else is `None`.
#[must_use]
pub fn decode_iokit_pm_section_powermode(low_pm: Option<i64>, high_pm: Option<i64>) -> Option<i64> {
    if let Some(low) = low_pm.filter(|low| (0..=2).contains(low)) {
        if low == 0 && high_pm == Some(1) {
            return Some(2);
        }
        return Some(low);
    }
    if high_pm == Some(1) {
        return Some(2);
    }
    None
}

/// Python's `_read_powermodes_iokit`: `(AC powermode, battery powermode)`
/// from the active power-management preferences, read in-process; `(None,
/// None)` off macOS or when they cannot be read.
#[must_use]
pub fn read_powermodes_iokit() -> (Option<i64>, Option<i64>) {
    if sys_platform() != "darwin" {
        return (None, None);
    }
    let Some(sections) = iokit::active_pm_sections(&["AC Power", "Battery Power"]) else {
        return (None, None);
    };
    let decode = |section: Option<&Option<PmSection>>| {
        section.copied().flatten().and_then(|section| {
            decode_iokit_pm_section_powermode(section.low_power_mode, section.high_power_mode)
        })
    };
    (decode(sections.first()), decode(sections.get(1)))
}

/// Python's power-source naming in `_read_active_power_source_iokit`: the
/// stripped, lowercased source type is `"battery"` when it mentions a
/// battery, `"ac"` when it mentions `ac` or `ups`, else `None`.
#[must_use]
pub fn classify_power_source(raw: &str) -> Option<&'static str> {
    let raw = py_strip(raw).to_lowercase();
    if raw.contains("battery") {
        Some("battery")
    } else if raw.contains("ac") || raw.contains("ups") {
        Some("ac")
    } else {
        None
    }
}

/// Python's `_read_active_power_source_iokit`: `"ac"` or `"battery"`, the
/// source `IOKit` says is powering the Mac, read in-process; `None` off macOS,
/// when it cannot be read or names neither.
#[must_use]
pub fn read_active_power_source_iokit() -> Option<String> {
    if sys_platform() != "darwin" {
        return None;
    }
    let raw = iokit::providing_power_source_type()?;
    classify_power_source(&decode_utf8_ignore(&raw)).map(str::to_owned)
}

/// Whether `path` is a regular file this process may execute: Python's
/// `os.path.isfile(path) and os.access(path, os.X_OK)`.
fn is_executable_file(path: &Path) -> bool {
    path.is_file() && iokit::is_executable(path)
}

/// Python's `_default_fan_controller_available`: whether a fan controller
/// is installed. Without subprocesses, whether `thermalforge`, `tgpro` or
/// `tgpro-cli` is on the search path or `thermalforge` is an executable file
/// in `~/.mtplx/bin`, `~/.local/bin`, `/opt/homebrew/bin` or
/// `/usr/local/bin` (nothing is run); with them, the live detection's
/// `available` (which may probe `thermalforge --version` and the daemon
/// socket, both read-only). `false` off macOS.
#[must_use]
pub fn default_fan_controller_available(thermal: &Thermal, allow_subprocess: bool) -> bool {
    if sys_platform() != "darwin" {
        return false;
    }
    let config = thermal.config();
    if !allow_subprocess {
        return ["thermalforge", "tgpro", "tgpro-cli"]
            .iter()
            .any(|name| config.which(name).is_some())
            || [
                config.home.join(".mtplx").join("bin").join("thermalforge"),
                config.home.join(".local").join("bin").join("thermalforge"),
                PathBuf::from("/opt/homebrew/bin/thermalforge"),
                PathBuf::from("/usr/local/bin/thermalforge"),
            ]
            .iter()
            .any(|path| is_executable_file(path));
    }
    let detection = thermal.resolve_live_detection(thermal.detect());
    detection.get("available").is_some_and(py_truthy)
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt as _;

    use super::*;

    fn sandbox_thermal(home: &Path, path: &str) -> Thermal {
        let home = home.display().to_string();
        let path = path.to_owned();
        Thermal::new(Config::from_lookup(move |key| match key {
            "HOME" => Some(home.clone()),
            "PATH" => Some(path.clone()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            _ => None,
        }))
    }

    #[test]
    fn pmset_sections_read_as_python() {
        let custom = "Battery Power:\n lowpowermode 0\n powermode   1\nAC Power:\r\n \
                      powermode 2\n sleep 1\n";
        assert_eq!(parse_pmset_ac_powermode(custom), Some(2));
        assert_eq!(parse_pmset_battery_powermode(custom), Some(1));
        assert_eq!(parse_pmset_ac_powermode("AC Power:\n powermode x\n"), None);
        assert_eq!(parse_pmset_ac_powermode("AC Power:\n powermode\n"), None);
        assert_eq!(
            parse_pmset_ac_powermode("ac power settings:\n powermode +0_1\n"),
            Some(1)
        );
        assert_eq!(parse_pmset_ac_powermode(""), None);
    }

    #[test]
    fn py_int_reads_what_python_int_reads() {
        assert_eq!(py_int(" 42 "), Some(42));
        assert_eq!(py_int("-7"), Some(-7));
        assert_eq!(py_int("1_000"), Some(1000));
        assert_eq!(py_int("007"), Some(7));
        assert_eq!(py_int("-9223372036854775808"), Some(i64::MIN));
        for bad in ["", "-", "+", "1.0", "_1", "1_", "1__0", "0x1", "1e3", "--1"] {
            assert_eq!(py_int(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn iokit_power_modes_decode_as_python() {
        assert_eq!(decode_iokit_pm_section_powermode(Some(0), Some(1)), Some(2));
        assert_eq!(decode_iokit_pm_section_powermode(Some(1), Some(1)), Some(1));
        assert_eq!(decode_iokit_pm_section_powermode(Some(2), None), Some(2));
        assert_eq!(decode_iokit_pm_section_powermode(Some(3), Some(1)), Some(2));
        assert_eq!(decode_iokit_pm_section_powermode(None, Some(0)), None);
        assert_eq!(decode_iokit_pm_section_powermode(Some(-1), None), None);
    }

    #[test]
    fn power_sources_name_as_python() {
        assert_eq!(classify_power_source(" AC Power "), Some("ac"));
        assert_eq!(classify_power_source("Battery Power"), Some("battery"));
        assert_eq!(classify_power_source("UPS Power"), Some("ac"));
        assert_eq!(classify_power_source("Wall"), None);
    }

    #[test]
    fn chassis_hints_decide_without_reading() {
        let dir = tempfile::tempdir().expect("tempdir");
        let thermal = sandbox_thermal(dir.path(), "");
        let hints = |model: &str, battery: Option<bool>, fans: Option<i64>| ChassisHints {
            platform: Some("darwin".to_owned()),
            hw_model: Some(model.to_owned()),
            has_battery: battery,
            fan_count: fans,
            allow_subprocess: false,
        };
        assert_eq!(
            detect_chassis_class(&thermal, &hints(" Mac17,7 ", None, None)),
            CHASSIS_MACBOOK_PRO
        );
        assert_eq!(
            detect_chassis_class(&thermal, &hints("MacBookAir10,1", None, None)),
            CHASSIS_MACBOOK_AIR
        );
        assert_eq!(
            detect_chassis_class(&thermal, &hints("Macmini9,1", None, None)),
            CHASSIS_DESKTOP_STUDIO_MINI
        );
        assert_eq!(
            detect_chassis_class(&thermal, &hints("Mac99,1", Some(false), None)),
            CHASSIS_DESKTOP_STUDIO_MINI
        );
        assert_eq!(
            detect_chassis_class(&thermal, &hints("Mac99,1", Some(true), Some(0))),
            CHASSIS_MACBOOK_AIR
        );
        assert_eq!(
            detect_chassis_class(&thermal, &hints("Mac99,1", Some(true), Some(2))),
            CHASSIS_MACBOOK_PRO
        );
        // No battery hint and no subprocesses: the battery is unknown.
        assert_eq!(
            detect_chassis_class(&thermal, &hints("Mac99,1", None, None)),
            CHASSIS_UNKNOWN
        );
        let linux = ChassisHints {
            platform: Some("linux".to_owned()),
            ..ChassisHints::default()
        };
        assert_eq!(detect_chassis_class(&thermal, &linux), CHASSIS_UNKNOWN);
        assert!(ChassisHints::default().allow_subprocess);
    }

    #[test]
    fn fan_count_prefers_applesmc_then_thermalforge() {
        let with_count = |count: Option<i64>| {
            let mut telemetry = ThermalTelemetry::unavailable();
            telemetry.fan_count = count;
            Some(telemetry)
        };
        assert_eq!(
            detect_fan_count_from(true, || with_count(Some(2)), || with_count(Some(9))),
            Some(2)
        );
        assert_eq!(
            detect_fan_count_from(true, || with_count(None), || with_count(Some(1))),
            Some(1)
        );
        assert_eq!(
            detect_fan_count_from(false, || with_count(None), || panic!("no subprocess")),
            None
        );
        assert_eq!(detect_fan_count_from(true, || None, || None), None);
    }

    #[test]
    fn fan_controller_without_subprocesses_looks_on_disk_only() {
        if sys_platform() != "darwin" {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let empty_bin = dir.path().join("empty-bin");
        std::fs::create_dir(&empty_bin).expect("mkdir");
        let thermal = sandbox_thermal(dir.path(), &empty_bin.display().to_string());
        let system_copy = [
            "/opt/homebrew/bin/thermalforge",
            "/usr/local/bin/thermalforge",
        ]
        .iter()
        .any(|path| is_executable_file(Path::new(path)));
        assert_eq!(
            default_fan_controller_available(&thermal, false),
            system_copy
        );
        let tool = dir.path().join(".mtplx").join("bin");
        std::fs::create_dir_all(&tool).expect("mkdir");
        let binary = tool.join("thermalforge");
        std::fs::write(&binary, b"#!/bin/sh\nexit 1\n").expect("write");
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        assert_eq!(
            default_fan_controller_available(&thermal, false),
            system_copy
        );
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        assert!(default_fan_controller_available(&thermal, false));
    }

    #[test]
    fn live_machine_reads_are_well_formed() {
        if sys_platform() != "darwin" {
            return;
        }
        let model = read_hw_model(false);
        assert_eq!(model, py_strip(&model));
        let (ac, battery) = read_powermodes_iokit();
        for mode in [ac, battery].into_iter().flatten() {
            assert!((0..=2).contains(&mode), "powermode {mode}");
        }
        if let Some(source) = read_active_power_source_iokit() {
            assert!(source == "ac" || source == "battery", "{source}");
        }
    }
}
