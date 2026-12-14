//! Die temperature and fan telemetry for the Overdrive governor, the port of
//! Python's `ThermalTelemetry` (`mtplx/overdrive.py`).
//!
//! Also its readers, all unprivileged and read-only: `AppleSMC` key reads
//! ([`read_applesmc_telemetry`]), `ThermalForge`'s status
//! ([`read_thermalforge_telemetry`], refused under the live-control guard),
//! the `IOHIDEventSystem` PMU sensors ([`read_iohid_die_temp_c`]) and the
//! order Python tries them in ([`read_thermal_telemetry`]).

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::audit::round_i64;
use crate::iokit::{self, SmcConnection};
use crate::machine::sys_platform;
use crate::{Thermal, py_float, py_round, py_str, py_strip, py_sum, py_truthy, wide_f64};

/// One point-in-time reading of the die temperatures, the fans and the GPU
/// and package power, with where it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalTelemetry {
    /// The die temperature the governor steers by.
    pub die_temp_c: Option<f64>,
    /// The fans' speed.
    pub fan_rpm: Option<i64>,
    /// How many fans the Mac has.
    pub fan_count: Option<i64>,
    /// The fans' lowest speed.
    pub fan_min_rpm: Option<i64>,
    /// The fans' highest speed.
    pub fan_max_rpm: Option<i64>,
    /// The fans' mode, as the source names it.
    pub fan_mode: Option<String>,
    /// The sensor `die_temp_c` came from.
    pub temp_sensor: Option<String>,
    /// The reader that answered (`unavailable` when none did).
    pub source: String,
    /// The GPU dies' average temperature.
    pub gpu_temp_avg_c: Option<f64>,
    /// The GPU's power.
    pub gpu_power_w: Option<f64>,
    /// The hottest system-on-chip sensor's temperature.
    pub soc_hotspot_temp_c: Option<f64>,
    /// The hottest system-on-chip sensor.
    pub soc_hotspot_sensor: Option<String>,
    /// The `TCMb` sensor's temperature.
    pub tcmb_c: Option<f64>,
    /// The package's power.
    pub package_w: Option<f64>,
}

impl ThermalTelemetry {
    /// Python's `OverdriveGovernor._unavailable_telemetry`: nothing read.
    #[must_use]
    pub fn unavailable() -> Self {
        Self {
            die_temp_c: None,
            fan_rpm: None,
            fan_count: None,
            fan_min_rpm: None,
            fan_max_rpm: None,
            fan_mode: None,
            temp_sensor: None,
            source: "unavailable".to_owned(),
            gpu_temp_avg_c: None,
            gpu_power_w: None,
            soc_hotspot_temp_c: None,
            soc_hotspot_sensor: None,
            tcmb_c: None,
            package_w: None,
        }
    }
}

/// Python's `_VALID_TEMP_MIN_C`: the coldest plausible die reading.
pub const VALID_TEMP_MIN_C: f64 = 5.0;

/// Python's `_VALID_TEMP_MAX_C`: the hottest plausible die reading.
pub const VALID_TEMP_MAX_C: f64 = 130.0;

/// Python's `_SMC_GPU_TEMP_KEYS`: the GPU die keys read when the live `Tg**`
/// keys cannot be enumerated.
pub const SMC_GPU_TEMP_KEYS: [&str; 4] = ["Tg0j", "Tg08", "Tg0C", "Tg1x"];

/// Python's `_SMC_SOC_TEMP_KEYS`: the system-on-chip keys, `TCMb` first.
pub const SMC_SOC_TEMP_KEYS: [&str; 9] = [
    "TCMb", "Tp09", "Tp0T", "Tp01", "Tp05", "Tp04", "Tp08", "Tp0C", "TCDX",
];

/// Python's `_THERMALFORGE_NEGATIVE_CACHE_TTL_S`: how long a failed
/// `ThermalForge` read keeps the next ones from running.
pub const THERMALFORGE_NEGATIVE_CACHE_TTL: Duration = Duration::from_secs(60);

/// Python's `_is_smc_gpu_die_key`: a live `Tg**` GPU die key (four
/// characters starting `Tg`); `TG**` battery and `Tf**` calibration keys are
/// not.
#[must_use]
pub fn is_smc_gpu_die_key(key: &str) -> bool {
    key.chars().count() == 4 && key.starts_with("Tg")
}

/// Whether `value` is a plausible die temperature (NaN is not).
fn valid_temp(value: f64) -> bool {
    (VALID_TEMP_MIN_C..=VALID_TEMP_MAX_C).contains(&value)
}

/// Python's `dict[key] = value` on an insertion-ordered list: a new key goes
/// last, an existing one keeps its place and takes the new value.
fn dict_insert(map: &mut Vec<(String, f64)>, key: &str, value: f64) {
    match map.iter_mut().find(|(existing, _)| existing == key) {
        Some(entry) => entry.1 = value,
        None => map.push((key.to_owned(), value)),
    }
}

/// Python's `max(pairs, key=value)`: the first pair with the greatest value.
fn first_max<T>(pairs: &[(T, f64)]) -> Option<&(T, f64)> {
    let mut best: Option<&(T, f64)> = None;
    for pair in pairs {
        if best.is_none_or(|best| pair.1 > best.1) {
            best = Some(pair);
        }
    }
    best
}

/// Python's `int(round(sum(values) / len(values)))` for integers; `None`
/// for none.
fn mean_round(values: &[i64]) -> Option<i64> {
    if values.is_empty() {
        return None;
    }
    let sum: i128 = values.iter().map(|&value| i128::from(value)).sum();
    let len = i128::try_from(values.len()).unwrap_or(i128::MAX);
    Some(round_i64(wide_f64(sum) / wide_f64(len)))
}

/// Python's `a or b` over two optional strings: `a` unless it is `None` or
/// empty.
fn or_str(first: Option<String>, second: Option<String>) -> Option<String> {
    match first {
        Some(text) if !text.is_empty() => Some(text),
        _ => second,
    }
}

/// The six readings Python's `_extract_dual_temp_telemetry` returns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DualTempTelemetry {
    /// The GPU die average, else the hotspot.
    pub die_temp_c: Option<f64>,
    /// `Tg_avg`, else the hotspot sensor.
    pub temp_sensor: Option<String>,
    /// The mean of the valid `Tg**` readings, rounded to 2 places.
    pub gpu_temp_avg_c: Option<f64>,
    /// `TCMb`, else the hottest system-on-chip sensor, rounded to 2 places.
    pub soc_hotspot_temp_c: Option<f64>,
    /// The sensor `soc_hotspot_temp_c` came from.
    pub soc_hotspot_sensor: Option<String>,
    /// `TCMb`, rounded to 2 places.
    pub tcmb_c: Option<f64>,
}

/// Python's `_extract_dual_temp_telemetry`: split SMC or `ThermalForge`
/// temperatures (an insertion-ordered mapping) into the GPU die average
/// (`Tg**`) and the system-on-chip hotspot (`TCMb`, else the hottest of the
/// `TC*`/`Tp*` and listed keys, the first on a tie). Readings outside 5..130
/// °C are dropped; `TG**` and `Tf**` belong to neither group. The average is
/// Python 3.12+'s compensated `sum` over the count.
#[must_use]
pub fn extract_dual_temp_telemetry(readings: &[(String, f64)]) -> DualTempTelemetry {
    let mut gpu_vals: Vec<f64> = Vec::new();
    let mut soc_readings: Vec<(String, f64)> = Vec::new();
    for (key, value) in readings {
        let value = *value;
        if !valid_temp(value) {
            continue;
        }
        if is_smc_gpu_die_key(key) {
            gpu_vals.push(value);
        } else if SMC_SOC_TEMP_KEYS.contains(&key.as_str())
            || key.starts_with("TC")
            || key.starts_with("Tp")
        {
            dict_insert(&mut soc_readings, key, value);
        }
    }
    let gpu_temp_avg_c = (!gpu_vals.is_empty()).then(|| {
        let count = i128::try_from(gpu_vals.len()).unwrap_or(i128::MAX);
        py_round(py_sum(&gpu_vals) / wide_f64(count), 2)
    });
    let tcmb = soc_readings
        .iter()
        .find(|(key, _)| key == "TCMb")
        .map(|(_, value)| py_round(*value, 2));
    let (soc_hotspot_sensor, soc_hotspot_temp_c) = if tcmb.is_some() {
        (Some("TCMb".to_owned()), tcmb)
    } else if let Some((sensor, value)) = first_max(&soc_readings) {
        (Some(sensor.clone()), Some(py_round(*value, 2)))
    } else {
        (None, None)
    };
    let (die_temp_c, temp_sensor) = if gpu_temp_avg_c.is_some() {
        (gpu_temp_avg_c, Some("Tg_avg".to_owned()))
    } else if soc_hotspot_temp_c.is_some() {
        (soc_hotspot_temp_c, soc_hotspot_sensor.clone())
    } else {
        (None, None)
    };
    DualTempTelemetry {
        die_temp_c,
        temp_sensor,
        gpu_temp_avg_c,
        soc_hotspot_temp_c,
        soc_hotspot_sensor,
        tcmb_c: tcmb,
    }
}

/// Python's `_decode_smc_numeric`: an SMC value of data type `dtype` as a
/// float. `flt ` (little-endian `f32`, finite only), `ioft` (little-endian
/// 48.16 fixed point), `sp78` (big-endian signed 8.8), `fpe2` (big-endian
/// unsigned 14.2), `ui8 ` and `ui16` (big-endian); `None` for any other
/// type or a payload of the wrong length.
#[must_use]
pub fn decode_smc_numeric(dtype: &str, raw: &[u8]) -> Option<f64> {
    match dtype {
        "flt " => {
            let value = f64::from(f32::from_le_bytes(raw.try_into().ok()?));
            value.is_finite().then_some(value)
        }
        "ioft" => {
            let fixed = i64::from_le_bytes(raw.try_into().ok()?);
            let value = wide_f64(i128::from(fixed)) / 65536.0;
            value.is_finite().then_some(value)
        }
        "sp78" => Some(f64::from(i16::from_be_bytes(raw.try_into().ok()?)) / 256.0),
        "fpe2" => Some(f64::from(u16::from_be_bytes(raw.try_into().ok()?)) / 4.0),
        "ui8 " => match raw {
            &[byte] => Some(f64::from(byte)),
            _ => None,
        },
        "ui16" => Some(f64::from(u16::from_be_bytes(raw.try_into().ok()?))),
        _ => None,
    }
}

/// Python's `UnicodeEncodeError` from an SMC key name that is not ASCII:
/// it aborts what the read was part of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NonAsciiKey;

/// A four-character key as the big-endian `u32` the SMC takes.
fn fourcc(key: &str) -> u32 {
    let bytes = key.as_bytes();
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Python's `struct.pack(">I", code).decode("ascii", errors="replace")`.
fn fourcc_text(code: u32) -> String {
    code.to_be_bytes()
        .iter()
        .map(|&byte| {
            if byte.is_ascii() {
                char::from(byte)
            } else {
                char::REPLACEMENT_CHARACTER
            }
        })
        .collect()
}

/// Python's `read_key`: one SMC key as a float, through key info (size 1 to
/// 32, data type) and a key read. `Ok(None)` when the name is not four
/// characters, a call fails or the type is not numeric.
fn smc_read_key(conn: &SmcConnection, key_name: &str) -> Result<Option<f64>, NonAsciiKey> {
    if key_name.chars().count() != 4 {
        return Ok(None);
    }
    if !key_name.is_ascii() {
        return Err(NonAsciiKey);
    }
    let code = fourcc(key_name);
    let Some(info) = conn.key_info(code) else {
        return Ok(None);
    };
    let size = info.data_size;
    if size == 0 || size > 32 {
        return Ok(None);
    }
    let dtype = fourcc_text(info.data_type);
    let Some(bytes) = conn.read_key(code, size) else {
        return Ok(None);
    };
    let len = usize::try_from(size).unwrap_or(bytes.len());
    Ok(decode_smc_numeric(&dtype, &bytes[..len]))
}

/// Python's `_SMC_LIVE_GPU_KEYS_CACHE`: the GPU die keys found once per
/// process (or the fallback list when none were).
static SMC_LIVE_GPU_KEYS: Mutex<Option<Vec<String>>> = Mutex::new(None);

/// Python's `_discover_live_gpu_keys` scan: every key by index (up to
/// 16384) that is a `Tg**` die key reading a plausible temperature.
fn scan_gpu_die_keys(
    conn: &SmcConnection,
    discovered: &mut Vec<String>,
) -> Result<(), NonAsciiKey> {
    let count_key = fourcc("#KEY");
    let Some(info) = conn.key_info(count_key).filter(|info| info.data_size >= 4) else {
        return Ok(());
    };
    let Some(bytes) = conn.read_key(count_key, info.data_size) else {
        return Ok(());
    };
    let total_keys = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    for index in 0..total_keys.min(16_384) {
        let Some(code) = conn.key_at_index(index) else {
            continue;
        };
        let name = fourcc_text(code);
        if is_smc_gpu_die_key(&name) && smc_read_key(conn, &name)?.is_some_and(valid_temp) {
            discovered.push(name);
        }
    }
    Ok(())
}

/// Python's `_discover_live_gpu_keys`: the process's live GPU die keys,
/// enumerated once; a scan that finds none, or hits a non-ASCII die key,
/// resolves to [`SMC_GPU_TEMP_KEYS`].
fn discover_live_gpu_keys(conn: &SmcConnection) -> Vec<String> {
    let cached = SMC_LIVE_GPU_KEYS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    if let Some(cached) = cached {
        return cached;
    }
    let mut discovered = Vec::new();
    if scan_gpu_die_keys(conn, &mut discovered).is_err() {
        discovered.clear();
    }
    let resolved = if discovered.is_empty() {
        SMC_GPU_TEMP_KEYS.map(str::to_owned).to_vec()
    } else {
        discovered
    };
    SMC_LIVE_GPU_KEYS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert(resolved)
        .clone()
}

/// The fan and temperature reads of [`read_applesmc_telemetry`] over an
/// open connection.
fn applesmc_telemetry(conn: &SmcConnection) -> Result<Option<ThermalTelemetry>, NonAsciiKey> {
    let fan_count = smc_read_key(conn, "FNum")?
        .filter(|&raw| raw >= 0.0)
        .map(round_i64);
    let mut actual_rpms: Vec<i64> = Vec::new();
    let mut min_rpms: Vec<i64> = Vec::new();
    let mut max_rpms: Vec<i64> = Vec::new();
    let mut fan_modes: Vec<i64> = Vec::new();
    if let Some(count) = fan_count {
        for idx in 0..count.min(4) {
            let actual = smc_read_key(conn, &format!("F{idx}Ac"))?;
            let min = smc_read_key(conn, &format!("F{idx}Mn"))?;
            let max = smc_read_key(conn, &format!("F{idx}Mx"))?;
            let mode = smc_read_key(conn, &format!("F{idx}md"))?;
            if let Some(actual) = actual.filter(|rpm| (0.0..=20_000.0).contains(rpm)) {
                actual_rpms.push(round_i64(actual));
            }
            if let Some(min) = min.filter(|&rpm| rpm > 0.0 && rpm <= 20_000.0) {
                min_rpms.push(round_i64(min));
            }
            if let Some(max) = max.filter(|&rpm| rpm > 0.0 && rpm <= 20_000.0) {
                max_rpms.push(round_i64(max));
            }
            if let Some(mode) = mode {
                fan_modes.push(round_i64(mode));
            }
        }
    }
    let gpu_keys = discover_live_gpu_keys(conn);
    let mut readings: Vec<(String, f64)> = Vec::new();
    for key in gpu_keys.iter().map(String::as_str).chain(SMC_SOC_TEMP_KEYS) {
        if let Some(value) = smc_read_key(conn, key)?.filter(|&value| valid_temp(value)) {
            dict_insert(&mut readings, key, value);
        }
    }
    let dual = extract_dual_temp_telemetry(&readings);
    let fan_rpm = mean_round(&actual_rpms).or((fan_count == Some(0)).then_some(0));
    let fan_mode = (!fan_modes.is_empty()).then(|| {
        if fan_modes.iter().any(|&mode| mode != 0) {
            "manual".to_owned()
        } else {
            "auto".to_owned()
        }
    });
    if dual.die_temp_c.is_none() && fan_count.is_none() {
        return Ok(None);
    }
    Ok(Some(ThermalTelemetry {
        die_temp_c: dual.die_temp_c,
        fan_rpm,
        fan_count,
        fan_min_rpm: min_rpms.iter().min().copied(),
        fan_max_rpm: max_rpms.iter().max().copied(),
        fan_mode,
        temp_sensor: dual.temp_sensor,
        source: "applesmc".to_owned(),
        gpu_temp_avg_c: dual.gpu_temp_avg_c,
        gpu_power_w: None,
        soc_hotspot_temp_c: dual.soc_hotspot_temp_c,
        soc_hotspot_sensor: dual.soc_hotspot_sensor,
        tcmb_c: dual.tcmb_c,
        package_w: None,
    }))
}

/// Python's `_read_applesmc_telemetry`: fans (count, mean actual speed,
/// slowest minimum, fastest maximum, `auto` or `manual`) and die
/// temperatures read straight from the `AppleSMC` user client, without
/// privilege. Only key-info, key-read and key-by-index commands are sent;
/// nothing is written. `None` off macOS, when the SMC cannot be opened, or
/// when it gives neither a die temperature nor a fan count.
#[must_use]
pub fn read_applesmc_telemetry() -> Option<ThermalTelemetry> {
    if sys_platform() != "darwin" {
        return None;
    }
    let conn = SmcConnection::open()?;
    applesmc_telemetry(&conn).ok().flatten()
}

/// Python's die-temperature choice in `_read_iohid_die_temp_c`, over the
/// sensors as `(Product, temperature)`: sensors without a reading, outside
/// 5..130 °C or named `tdev`/`tcal` are dropped; the hottest die sensor
/// (`tdie`, `gpu`, `soc` or `die` in its name) wins, else the hottest other
/// one, the first on a tie; rounded to 2 places. An unnamed sensor is
/// `iohid_die` or `iohid`.
#[must_use]
pub fn select_iohid_die_temp(services: &[(String, Option<f64>)]) -> (Option<f64>, Option<String>) {
    let mut die_temps: Vec<(String, f64)> = Vec::new();
    let mut fallback_temps: Vec<(String, f64)> = Vec::new();
    for (name, value) in services {
        let Some(value) = *value else {
            continue;
        };
        if !value.is_finite() || !valid_temp(value) {
            continue;
        }
        let low = name.to_lowercase();
        if low.contains("tdev") || low.contains("tcal") {
            continue;
        }
        let named = |default: &str| {
            if name.is_empty() {
                default.to_owned()
            } else {
                name.clone()
            }
        };
        if ["tdie", "gpu", "soc", "die"]
            .iter()
            .any(|part| low.contains(part))
        {
            die_temps.push((named("iohid_die"), value));
        } else {
            fallback_temps.push((named("iohid"), value));
        }
    }
    let pool = if die_temps.is_empty() {
        &fallback_temps
    } else {
        &die_temps
    };
    match first_max(pool) {
        Some((name, value)) => (Some(py_round(*value, 2)), Some(name.clone())),
        None => (None, None),
    }
}

/// Python's `_read_iohid_die_temp_c`: the die temperature from the
/// `IOHIDEventSystemClient` PMU sensors, unprivileged, as `(°C, sensor)`;
/// `(None, None)` off macOS or when no sensor answers.
#[must_use]
pub fn read_iohid_die_temp_c() -> (Option<f64>, Option<String>) {
    if sys_platform() != "darwin" {
        return (None, None);
    }
    iokit::hid_temperature_services()
        .map_or((None, None), |services| select_iohid_die_temp(&services))
}

/// Python's `float(value)` of a JSON value: a bool is 0 or 1, a number
/// itself, a string as Python's `float` reads it; `None` for anything else
/// (Python's `TypeError` or `ValueError`).
fn float_of(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::Number(number) => number.as_f64(),
        Value::String(text) => py_float(text),
        Value::Null | Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python's `OverflowError` from rounding an infinite speed: it fails the
/// whole `ThermalForge` read.
struct InfiniteSpeed;

/// Python's `int(round(float(value)))` inside `except (TypeError,
/// ValueError)`: `Ok(None)` for what `float` rejects and for NaN,
/// `Err` for an infinity (Python's uncaught `OverflowError`).
fn round_speed(value: &Value) -> Result<Option<i64>, InfiniteSpeed> {
    match float_of(value) {
        None => Ok(None),
        Some(speed) if speed.is_nan() => Ok(None),
        Some(speed) if speed.is_infinite() => Err(InfiniteSpeed),
        Some(speed) => Ok(Some(round_i64(speed))),
    }
}

/// The fan fields of a `ThermalForge` status.
struct FanReadings {
    count: Option<i64>,
    rpm: Option<i64>,
    min_rpm: Option<i64>,
    max_rpm: Option<i64>,
    mode: Option<String>,
}

/// Python's reading of a status's `fans` (`parsed.get("fans") or []`): the
/// count of a list (0 when missing or falsy, `None` for a non-list), the
/// rounded mean actual speed (0 with no fans), the slowest minimum, the
/// fastest maximum and `auto` or `manual`. `Err` for an infinite speed.
fn thermalforge_fans(fans: Option<&Value>) -> Result<FanReadings, InfiniteSpeed> {
    let empty = Value::Array(Vec::new());
    let fans_raw = fans.filter(|value| py_truthy(value)).unwrap_or(&empty);
    let mut actual_rpms: Vec<i64> = Vec::new();
    let mut min_rpms: Vec<i64> = Vec::new();
    let mut max_rpms: Vec<i64> = Vec::new();
    let mut modes: Vec<String> = Vec::new();
    if let Value::Array(entries) = fans_raw {
        for entry in entries {
            let Value::Object(entry) = entry else {
                continue;
            };
            for (key, rpms) in [
                ("actual_rpm", &mut actual_rpms),
                ("min_rpm", &mut min_rpms),
                ("max_rpm", &mut max_rpms),
            ] {
                if let Some(raw) = entry.get(key).filter(|raw| !raw.is_null())
                    && let Some(rpm) = round_speed(raw)?
                {
                    rpms.push(rpm);
                }
            }
            if let Some(mode) = entry.get("mode").filter(|mode| py_truthy(mode)) {
                modes.push(py_strip(&py_str(mode)).to_lowercase());
            }
        }
    }
    let count = match fans_raw {
        Value::Array(entries) => Some(i64::try_from(entries.len()).unwrap_or(i64::MAX)),
        _ => None,
    };
    let mode = if modes
        .iter()
        .any(|mode| !["auto", "system", "default"].contains(&mode.as_str()))
    {
        Some("manual".to_owned())
    } else if modes.is_empty() {
        None
    } else {
        Some("auto".to_owned())
    };
    Ok(FanReadings {
        count,
        rpm: mean_round(&actual_rpms).or((count == Some(0)).then_some(0)),
        min_rpm: min_rpms.iter().min().copied(),
        max_rpm: max_rpms.iter().max().copied(),
        mode,
    })
}

/// Python's `_read_thermalforge_telemetry` after `thermal_status()`: the
/// telemetry in a status result's `status.stdout` JSON (`fans` and
/// `temperatures`), or `None` for a failed status, unreadable JSON or a
/// non-object (the cases Python caches as negative). Fan speeds are read
/// with Python's `float`; a missing `fans` list counts as no fans; a mode
/// other than `auto`, `system` or `default` makes the fans `manual`. With no
/// die reading, the hottest temperature (not `TG*`/`Tf*` when another
/// exists) stands in.
#[must_use]
pub fn thermalforge_telemetry_from_status(status: &Value) -> Option<ThermalTelemetry> {
    if !status.get("ok").is_some_and(py_truthy) {
        return None;
    }
    let stdout = match status.get("status").filter(|value| py_truthy(value)) {
        None => None,
        Some(Value::Object(inner)) => inner.get("stdout").filter(|value| py_truthy(value)),
        // Python's `.get` on a non-dict: `AttributeError`.
        Some(_) => return None,
    };
    let text = match stdout {
        None => "",
        Some(Value::String(text)) => text.as_str(),
        // `json.loads` of a non-string: `TypeError`.
        Some(_) => return None,
    };
    let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(text) else {
        return None;
    };
    let fans = thermalforge_fans(parsed.get("fans")).ok()?;
    let mut readings: Vec<(String, f64)> = Vec::new();
    if let Some(Value::Object(temps)) = parsed.get("temperatures").filter(|value| py_truthy(value))
    {
        for (key, raw) in temps {
            if let Some(celsius) = float_of(raw).filter(|&celsius| valid_temp(celsius)) {
                dict_insert(&mut readings, key, celsius);
            }
        }
    }
    let mut dual = extract_dual_temp_telemetry(&readings);
    if dual.die_temp_c.is_none() && !readings.is_empty() {
        let safe_pool: Vec<(String, f64)> = readings
            .iter()
            .filter(|(key, _)| !key.starts_with("TG") && !key.starts_with("Tf"))
            .cloned()
            .collect();
        let pool = if safe_pool.is_empty() {
            &readings
        } else {
            &safe_pool
        };
        if let Some((sensor, celsius)) = first_max(pool) {
            dual.temp_sensor = Some(sensor.clone());
            dual.die_temp_c = Some(py_round(*celsius, 2));
        }
    }
    Some(ThermalTelemetry {
        die_temp_c: dual.die_temp_c,
        fan_rpm: fans.rpm,
        fan_count: fans.count,
        fan_min_rpm: fans.min_rpm,
        fan_max_rpm: fans.max_rpm,
        fan_mode: fans.mode,
        temp_sensor: dual.temp_sensor,
        source: "thermalforge".to_owned(),
        gpu_temp_avg_c: dual.gpu_temp_avg_c,
        gpu_power_w: None,
        soc_hotspot_temp_c: dual.soc_hotspot_temp_c,
        soc_hotspot_sensor: dual.soc_hotspot_sensor,
        tcmb_c: dual.tcmb_c,
        package_w: None,
    })
}

/// Python's `_THERMALFORGE_NEGATIVE_UNTIL`: no `ThermalForge` read runs
/// before this instant.
static THERMALFORGE_NEGATIVE_UNTIL: Mutex<Option<Instant>> = Mutex::new(None);

/// Python's `_read_thermalforge_telemetry`: fans and die temperature from
/// [`Thermal::thermal_status`]. `None` off macOS, when the live-control
/// guard ([`crate::Config::forbid_live`], Python's
/// `is_live_thermalforge_forbidden`) refuses `ThermalForge`, within
/// [`THERMALFORGE_NEGATIVE_CACHE_TTL`] of a failed read, or when this read
/// fails (which starts that negative window). Only the read-only `status`
/// query is sent.
#[must_use]
pub fn read_thermalforge_telemetry(thermal: &Thermal) -> Option<ThermalTelemetry> {
    if sys_platform() != "darwin" || thermal.config().forbid_live {
        return None;
    }
    let now = Instant::now();
    let negative_until = *THERMALFORGE_NEGATIVE_UNTIL
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if negative_until.is_some_and(|until| now < until) {
        return None;
    }
    let telemetry = thermalforge_telemetry_from_status(&thermal.thermal_status());
    if telemetry.is_none() {
        *THERMALFORGE_NEGATIVE_UNTIL
            .lock()
            .unwrap_or_else(PoisonError::into_inner) =
            Some(Instant::now() + THERMALFORGE_NEGATIVE_CACHE_TTL);
    }
    telemetry
}

/// [`read_thermal_telemetry`]'s order over the three readers, platform
/// check aside: `AppleSMC` when it has a die temperature; else (when
/// `allow_subprocess`) `ThermalForge` when it has a die temperature or a fan
/// speed, merged with the SMC reading when there is one (`ThermalForge`'s
/// temperatures first, the SMC's fans first); else the `IOHID` die
/// temperature with the SMC's fans; else `unavailable`. Each reader runs
/// only when Python would call it.
pub fn read_thermal_telemetry_from(
    allow_subprocess: bool,
    applesmc: impl FnOnce() -> Option<ThermalTelemetry>,
    thermalforge: impl FnOnce() -> Option<ThermalTelemetry>,
    iohid: impl FnOnce() -> (Option<f64>, Option<String>),
) -> ThermalTelemetry {
    let smc = applesmc();
    if let Some(smc) = smc.as_ref().filter(|smc| smc.die_temp_c.is_some()) {
        return smc.clone();
    }
    if allow_subprocess
        && let Some(tf) =
            thermalforge().filter(|tf| tf.die_temp_c.is_some() || tf.fan_rpm.is_some())
    {
        let Some(smc) = smc else {
            return tf;
        };
        return ThermalTelemetry {
            die_temp_c: tf.die_temp_c.or(smc.die_temp_c),
            fan_rpm: smc.fan_rpm.or(tf.fan_rpm),
            fan_count: smc.fan_count.or(tf.fan_count),
            fan_min_rpm: smc.fan_min_rpm.or(tf.fan_min_rpm),
            fan_max_rpm: smc.fan_max_rpm.or(tf.fan_max_rpm),
            fan_mode: smc.fan_mode.or(tf.fan_mode),
            temp_sensor: or_str(tf.temp_sensor, smc.temp_sensor),
            source: "applesmc+thermalforge".to_owned(),
            gpu_temp_avg_c: tf.gpu_temp_avg_c.or(smc.gpu_temp_avg_c),
            gpu_power_w: None,
            soc_hotspot_temp_c: tf.soc_hotspot_temp_c.or(smc.soc_hotspot_temp_c),
            soc_hotspot_sensor: or_str(tf.soc_hotspot_sensor, smc.soc_hotspot_sensor),
            tcmb_c: tf.tcmb_c.or(smc.tcmb_c),
            package_w: None,
        };
    }
    let (hid_temp, hid_sensor) = iohid();
    if let Some(smc) = smc {
        return ThermalTelemetry {
            die_temp_c: hid_temp,
            fan_rpm: smc.fan_rpm,
            fan_count: smc.fan_count,
            fan_min_rpm: smc.fan_min_rpm,
            fan_max_rpm: smc.fan_max_rpm,
            fan_mode: smc.fan_mode,
            temp_sensor: hid_sensor,
            source: if hid_temp.is_some() {
                "applesmc+iohid".to_owned()
            } else {
                smc.source
            },
            ..ThermalTelemetry::unavailable()
        };
    }
    if hid_temp.is_some() {
        return ThermalTelemetry {
            die_temp_c: hid_temp,
            temp_sensor: hid_sensor,
            source: "iohid".to_owned(),
            ..ThermalTelemetry::unavailable()
        };
    }
    ThermalTelemetry::unavailable()
}

/// Python's `read_thermal_telemetry`: live die temperature and fan
/// telemetry without privilege, from `AppleSMC` (in-process), then
/// `ThermalForge` (only when `allow_subprocess`; refused under the
/// live-control guard), then `IOHID`; `unavailable` off macOS.
#[must_use]
pub fn read_thermal_telemetry(thermal: &Thermal, allow_subprocess: bool) -> ThermalTelemetry {
    if sys_platform() != "darwin" {
        return ThermalTelemetry::unavailable();
    }
    read_thermal_telemetry_from(
        allow_subprocess,
        read_applesmc_telemetry,
        || read_thermalforge_telemetry(thermal),
        read_iohid_die_temp_c,
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn pairs(entries: &[(&str, f64)]) -> Vec<(String, f64)> {
        entries
            .iter()
            .map(|(key, value)| ((*key).to_owned(), *value))
            .collect()
    }

    #[test]
    fn dual_temps_split_gpu_and_soc_as_python() {
        let dual = extract_dual_temp_telemetry(&pairs(&[
            ("Tg0j", 60.0),
            ("Tg1x", 61.0),
            ("TG0B", 40.0),
            ("Tf04", 99.0),
            ("Tp09", 70.0),
            ("TCMb", 72.345),
            ("Tg0C", 200.0),
        ]));
        assert_eq!(dual.gpu_temp_avg_c, Some(60.5));
        assert_eq!(dual.temp_sensor.as_deref(), Some("Tg_avg"));
        assert_eq!(dual.tcmb_c, Some(72.34));
        assert_eq!(dual.soc_hotspot_sensor.as_deref(), Some("TCMb"));
        let dual =
            extract_dual_temp_telemetry(&pairs(&[("Tp01", 50.0), ("TC0P", 55.0), ("Tp05", 55.0)]));
        assert_eq!(dual.die_temp_c, Some(55.0));
        assert_eq!(dual.temp_sensor.as_deref(), Some("TC0P"));
        assert_eq!(
            extract_dual_temp_telemetry(&[]),
            DualTempTelemetry::default()
        );
    }

    #[test]
    fn smc_numbers_decode_as_python() {
        assert_eq!(
            decode_smc_numeric("flt ", &1.5_f32.to_le_bytes()),
            Some(1.5)
        );
        assert_eq!(decode_smc_numeric("flt ", &f32::NAN.to_le_bytes()), None);
        assert_eq!(
            decode_smc_numeric("ioft", &(3_i64 << 16).to_le_bytes()),
            Some(3.0)
        );
        assert_eq!(decode_smc_numeric("sp78", &[0xFF, 0x80]), Some(-0.5));
        assert_eq!(decode_smc_numeric("fpe2", &[0x17, 0x70]), Some(1500.0));
        assert_eq!(decode_smc_numeric("ui8 ", &[2]), Some(2.0));
        assert_eq!(decode_smc_numeric("ui16", &[1, 0]), Some(256.0));
        assert_eq!(decode_smc_numeric("ui16", &[1]), None);
        assert_eq!(decode_smc_numeric("si8 ", &[1]), None);
    }

    #[test]
    fn iohid_prefers_die_sensors_and_drops_calibration() {
        let services = vec![
            ("PMU tdev1".to_owned(), Some(90.0)),
            ("PMU tcal".to_owned(), Some(95.0)),
            ("NAND CH0 temp".to_owned(), Some(80.0)),
            ("PMU tdie3".to_owned(), Some(61.234)),
            (String::new(), Some(62.0)),
            ("PMU tdie5".to_owned(), None),
            ("gas gauge".to_owned(), Some(f64::NAN)),
        ];
        assert_eq!(
            select_iohid_die_temp(&services),
            (Some(61.23), Some("PMU tdie3".to_owned()))
        );
        assert_eq!(
            select_iohid_die_temp(&services[2..3]),
            (Some(80.0), Some("NAND CH0 temp".to_owned()))
        );
        assert_eq!(
            select_iohid_die_temp(&[(String::new(), Some(40.0))]),
            (Some(40.0), Some("iohid".to_owned()))
        );
        assert_eq!(select_iohid_die_temp(&[]), (None, None));
    }

    #[test]
    fn thermalforge_status_parses_as_python() {
        let stdout = json!({
            "fans": [
                {"actual_rpm": 1200, "min_rpm": "1000", "max_rpm": 5000.4, "mode": " Auto "},
                {"actual_rpm": 1301, "min_rpm": null, "max_rpm": [1], "mode": "manual"},
                "junk",
            ],
            "temperatures": {"TG0B": 99.0, "Tp01": 50.0, "Tg0j": "nan", "bad": "x"},
        })
        .to_string();
        let status = json!({"ok": true, "status": {"stdout": stdout}});
        let telemetry = thermalforge_telemetry_from_status(&status).expect("telemetry");
        assert_eq!(telemetry.fan_count, Some(3));
        assert_eq!(telemetry.fan_rpm, Some(1250));
        assert_eq!(telemetry.fan_min_rpm, Some(1000));
        assert_eq!(telemetry.fan_max_rpm, Some(5000));
        assert_eq!(telemetry.fan_mode.as_deref(), Some("manual"));
        assert_eq!(telemetry.die_temp_c, Some(50.0));
        assert_eq!(telemetry.temp_sensor.as_deref(), Some("Tp01"));
        assert_eq!(telemetry.source, "thermalforge");
        assert!(thermalforge_telemetry_from_status(&json!({"ok": false})).is_none());
        let infinite =
            json!({"ok": true, "status": {"stdout": "{\"fans\": [{\"actual_rpm\": \"inf\"}]}"}});
        assert!(thermalforge_telemetry_from_status(&infinite).is_none());
        let no_fans = json!({"ok": true, "status": {"stdout": "{}"}});
        let telemetry = thermalforge_telemetry_from_status(&no_fans).expect("telemetry");
        assert_eq!((telemetry.fan_count, telemetry.fan_rpm), (Some(0), Some(0)));
    }

    #[test]
    fn readers_run_in_python_order() {
        let smc_fans = || {
            let mut telemetry = ThermalTelemetry::unavailable();
            telemetry.source = "applesmc".to_owned();
            telemetry.fan_count = Some(2);
            telemetry.fan_rpm = Some(1800);
            Some(telemetry)
        };
        let merged = read_thermal_telemetry_from(
            true,
            smc_fans,
            || {
                let mut tf = ThermalTelemetry::unavailable();
                tf.die_temp_c = Some(70.0);
                tf.temp_sensor = Some(String::new());
                tf.fan_rpm = Some(1000);
                Some(tf)
            },
            || panic!("IOHID is not read when ThermalForge answers"),
        );
        assert_eq!(merged.source, "applesmc+thermalforge");
        assert_eq!(
            (merged.die_temp_c, merged.fan_rpm),
            (Some(70.0), Some(1800))
        );
        assert_eq!(merged.temp_sensor, None);
        let hid = read_thermal_telemetry_from(
            false,
            smc_fans,
            || panic!("ThermalForge is not read without subprocesses"),
            || (Some(55.5), Some("PMU tdie1".to_owned())),
        );
        assert_eq!(hid.source, "applesmc+iohid");
        assert_eq!(hid.fan_count, Some(2));
        let none = read_thermal_telemetry_from(false, || None, || None, || (None, None));
        assert_eq!(none, ThermalTelemetry::unavailable());
    }

    #[test]
    fn the_live_guard_refuses_thermalforge_without_running_it() {
        let thermal = Thermal::new(crate::Config::from_lookup(|key| match key {
            "HOME" => Some("/nonexistent-mtplx-home".to_owned()),
            "PATH" => Some(String::new()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            _ => None,
        }));
        assert!(read_thermalforge_telemetry(&thermal).is_none());
        assert!(thermal.cached_detection().is_none(), "no detection ran");
    }

    #[test]
    fn live_reads_are_plausible_where_the_hardware_answers() {
        if sys_platform() != "darwin" {
            return;
        }
        match read_applesmc_telemetry() {
            Some(smc) => {
                assert_eq!(smc.source, "applesmc");
                if let Some(temp) = smc.die_temp_c {
                    assert!(valid_temp(temp), "SMC die temp {temp}");
                }
                if let Some(count) = smc.fan_count {
                    assert!((0..=16).contains(&count), "fan count {count}");
                }
            }
            None => eprintln!("skip: AppleSMC gave no telemetry"),
        }
        match read_iohid_die_temp_c() {
            (Some(temp), Some(sensor)) => {
                assert!(valid_temp(temp), "IOHID {sensor} {temp}");
            }
            (None, None) => eprintln!("skip: IOHID gave no die temperature"),
            other => panic!("IOHID gave half a reading: {other:?}"),
        }
    }
}
