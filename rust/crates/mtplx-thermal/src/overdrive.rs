//! Overdrive, the port of Python's `OverdriveGovernor` (`mtplx/overdrive.py`):
//! a closed-loop thermal headroom governor for Apple Silicon.
//!
//! Mode `off` (the default) is passive telemetry and never writes hardware.
//! In `balanced` or `max` on supported hardware (a Mac with fans and a fan
//! controller) it holds the fans (`max`, or a balanced fraction of the
//! hardware maximum) and, in `max`, macOS High Power Mode (`powermode 2`)
//! for as long as it runs, with no temperature step-down ladder: Apple's
//! firmware `CLTM` protects the silicon on its own and shows as
//! `thermal_guard_state = "cltm_clamped"`. High Power Mode is released only
//! on a sensor failure lasting more than 10 s, a fan tachometer that does not
//! confirm cooling, or critical macOS thermal pressure (`trapping` or
//! `sleeping`); each recovers on its own.
//!
//! Every reader (temperatures, fans, GPU clock and power, thermal pressure,
//! `CLTM`) and the fan writer are injected, so the state machine runs under
//! test without hardware. A background thread polls once per
//! `poll_interval_s` while the governor runs.

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::gpu::GpuPStateTable;
use crate::power_mode::{
    PowerModeController, PowerModeOptions, PowerModesReader, PowerSourceReader,
};
use crate::telemetry::ThermalTelemetry;
use crate::{
    Profile, RestoreOptions, RpmOptions, Thermal, VerifyOptions, marker, py_float, py_truthy,
};

/// The environment variable that picks the Overdrive mode.
pub const OVERDRIVE_MODE_ENV: &str = "MTPLX_OVERDRIVE_MODE";
/// Turns stepped inter-round thermal pacing on.
pub const THERMAL_PACING_ENV: &str = "MTPLX_OVERDRIVE_THERMAL_PACING";
/// The pacing target temperature.
pub const THERMAL_PACING_TARGET_TEMP_ENV: &str = "MTPLX_OVERDRIVE_TARGET_TEMP_C";
/// The pacing target GPU power.
pub const THERMAL_PACING_TARGET_GPU_W_ENV: &str = "MTPLX_OVERDRIVE_TARGET_GPU_W";
/// The longest pacing delay.
pub const THERMAL_PACING_MAX_MS_ENV: &str = "MTPLX_OVERDRIVE_MAX_PACE_MS";

/// The guard is not holding anything.
pub const GUARD_STATE_OFF: &str = "off";
/// The guard holds the fans (and High Power Mode in `max`).
pub const GUARD_STATE_ACTIVE: &str = "active";
/// As active, while Apple's `CLTM` clamps the GPU.
pub const GUARD_STATE_CLTM_CLAMPED: &str = "cltm_clamped";
/// The guard let go after a sensor failure or critical thermal pressure.
pub const GUARD_STATE_EMERGENCY_RELEASED: &str = "emergency_released";

/// No Overdrive tier: Apple's defaults.
pub const ACTIVE_TIER_STOCK: &str = "stock";
/// The balanced tier.
pub const ACTIVE_TIER_MID: &str = "mid";
/// The max tier.
pub const ACTIVE_TIER_MAX: &str = "max";

/// The control mode of a governor that holds the fans.
pub const CONTROL_MODE_THERMAL_HEADROOM: &str = "thermal_headroom";
/// The control mode of a governor that only reads.
pub const CONTROL_MODE_TELEMETRY_ONLY: &str = "telemetry_only";
/// MTPLX never sets GPU clocks: macOS owns them.
pub const CLOCK_CONTROL_READ_ONLY: &str = "read_only_os_managed";

/// How long a sensor may fail before the guard lets go.
pub const SENSOR_FAILURE_TIMEOUT_S: f64 = 10.0;
/// How long a sensor must read again before the guard re-arms.
pub const SENSOR_RECOVERY_HOLD_S: f64 = 10.0;
/// The die temperature's smoothing factor.
pub const TEMP_EMA_ALPHA: f64 = 0.3;
/// The poll period.
pub const DEFAULT_POLL_INTERVAL_S: f64 = 2.0;
/// How long a passive reading stays fresh.
pub const PASSIVE_TELEMETRY_TTL_S: f64 = 2.0;
/// macOS drops a manual fan override after about 3 minutes; Overdrive
/// re-asserts it every 60 s.
pub const FAN_REASSERT_INTERVAL_S: f64 = 60.0;
/// The tachometer speed that proves the fans spin before High Power Mode.
pub const COOLING_VERIFY_MIN_RPM: i64 = 500;
/// Balanced mode's fan speed, as a fraction of the hardware maximum.
pub const BALANCED_NORMAL_FAN_FRACTION: f64 = 0.80;
/// The pacing target temperature unless set.
pub const DEFAULT_PACING_TARGET_TEMP_C: f64 = 82.0;
/// The pacing target GPU power unless set (0 means none).
pub const DEFAULT_PACING_TARGET_GPU_W: f64 = 0.0;
/// The longest pacing delay unless set.
pub const DEFAULT_PACING_MAX_MS: f64 = 18.0;
/// No pacing delay is ever longer.
pub const MAX_PACING_DELAY_MS_HARD_CAP: f64 = 250.0;
/// Pacing stops once the temperature is this far below its target.
pub const PACING_RELEASE_HYSTERESIS_C: f64 = 4.0;
/// A rung steps down once the temperature is this far below its entry.
pub const PACING_STEP_DOWN_HYSTERESIS_C: f64 = 1.5;

const PACING_RUNG_FRACTIONS: [f64; 5] = [0.0, 1.0 / 9.0, 3.0 / 9.0, 6.0 / 9.0, 1.0];
const PACING_TEMP_OFFSETS_C: [f64; 4] = [0.0, 3.0, 6.0, 9.0];
const PACING_POWER_OFFSETS_W: [f64; 4] = [0.0, 3.0, 7.0, 12.0];
const CRITICAL_THERMAL_PRESSURE_LEVELS: [&str; 2] = ["trapping", "sleeping"];
const CLTM_THROTTLING_PRESSURE_LEVELS: [&str; 4] = ["moderate", "heavy", "trapping", "sleeping"];
const CHASSIS_MACBOOK_AIR: &str = "macbook_air";
const CAUSE_SENSOR_FAILURE: &str = "sensor_failure";
const CAUSE_CRITICAL_PRESSURE: &str = "critical_thermal_pressure";

/// An Overdrive mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverdriveMode {
    /// Passive telemetry, no hardware writes.
    Off,
    /// Balanced fans, no High Power Mode.
    Balanced,
    /// Max fans and High Power Mode.
    Max,
}

impl OverdriveMode {
    /// The mode names, in Python's order.
    pub const CHOICES: [&'static str; 3] = ["off", "balanced", "max"];

    /// The mode's name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Balanced => "balanced",
            Self::Max => "max",
        }
    }

    /// Python's `normalize_overdrive_mode(raw, strict=False)`: a missing,
    /// empty or unknown value is `off`.
    #[must_use]
    pub fn normalize(raw: Option<&str>) -> Self {
        Self::parse_strict(raw).unwrap_or(Self::Off)
    }

    /// Python's `normalize_overdrive_mode(raw, strict=True)`: a missing or
    /// empty value is `off`, an unknown one an error.
    ///
    /// # Errors
    ///
    /// Python's `ValueError` message for an unknown mode.
    pub fn parse_strict(raw: Option<&str>) -> Result<Self, String> {
        let Some(text) = raw else {
            return Ok(Self::Off);
        };
        match text.trim().to_lowercase().as_str() {
            "" | "off" => Ok(Self::Off),
            "balanced" => Ok(Self::Balanced),
            "max" => Ok(Self::Max),
            _ => Err(format!(
                "Unsupported overdrive mode {}; expected one of: {}",
                crate::py_repr(&Value::String(text.to_owned())),
                Self::CHOICES.join(", ")
            )),
        }
    }
}

/// Python's `resolve_overdrive_mode`: the CLI value when given, else
/// `MTPLX_OVERDRIVE_MODE` when it names a mode, else `max` for
/// `fan_mode = overdrive` (or `od`), else `off`.
///
/// # Errors
///
/// An unknown CLI value when `strict_cli`.
pub fn resolve_overdrive_mode(
    cli_value: Option<&str>,
    env: &dyn Fn(&str) -> Option<String>,
    strict_cli: bool,
    fan_mode: Option<&str>,
) -> Result<OverdriveMode, String> {
    if let Some(cli) = cli_value
        && !cli.trim().is_empty()
    {
        return if strict_cli {
            OverdriveMode::parse_strict(Some(cli))
        } else {
            Ok(OverdriveMode::normalize(Some(cli)))
        };
    }
    let env_mode = OverdriveMode::normalize(env(OVERDRIVE_MODE_ENV).as_deref());
    if env_mode != OverdriveMode::Off {
        return Ok(env_mode);
    }
    if fan_mode
        .is_some_and(|mode| matches!(mode.trim().to_lowercase().as_str(), "overdrive" | "od"))
    {
        return Ok(OverdriveMode::Max);
    }
    Ok(OverdriveMode::Off)
}

// ---------------------------------------------------------------------------
// Process-wide pacing delay (read lock-free between decode rounds)
// ---------------------------------------------------------------------------

/// The active delay's `f64` bits (`0` is `0.0`).
static ACTIVE_PACING_BITS: AtomicU64 = AtomicU64::new(0);
/// The governor that owns the active delay.
static PACING_OWNER: Mutex<Option<u64>> = Mutex::new(None);
/// Governor ids, for pacing ownership.
static NEXT_GOVERNOR_ID: AtomicU64 = AtomicU64::new(1);

/// The inter-round thermal pacing delay in milliseconds: `0.0` unless a
/// governor paces. Lock-free.
#[must_use]
pub fn active_pacing_delay_ms() -> f64 {
    f64::from_bits(ACTIVE_PACING_BITS.load(Ordering::Relaxed))
}

fn publish_active_pacing(owner: u64, delay_ms: f64, claim: bool) {
    let clamped = clamp_pacing_ms(delay_ms, MAX_PACING_DELAY_MS_HARD_CAP);
    let mut current = PACING_OWNER.lock().unwrap_or_else(PoisonError::into_inner);
    if claim || current.is_none() {
        *current = Some(owner);
    }
    if *current == Some(owner) {
        ACTIVE_PACING_BITS.store(clamped.to_bits(), Ordering::Relaxed);
    }
}

fn release_active_pacing(owner: u64) {
    let mut current = PACING_OWNER.lock().unwrap_or_else(PoisonError::into_inner);
    if *current == Some(owner) {
        ACTIVE_PACING_BITS.store(0.0_f64.to_bits(), Ordering::Relaxed);
        *current = None;
    }
}

/// Python's `_clamp_pacing_ms`: a finite positive delay, at most `cap`
/// (itself at most the hard cap).
fn clamp_pacing_ms(ms: f64, cap: f64) -> f64 {
    if !ms.is_finite() || ms <= 0.0 {
        return 0.0;
    }
    let upper = py_max(0.0, py_min(cap, MAX_PACING_DELAY_MS_HARD_CAP));
    py_min(ms, upper)
}

/// Python's `min(a, b)`: `b` only when it is smaller.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python's `max(a, b)`: `b` only when it is larger.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python's `round(value, digits)` for a float: the exact value rounded,
/// ties to even.
fn py_round(value: f64, digits: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.digits$}").parse().unwrap_or(value)
}

/// Python's `round(value)` to an integer (ties to even).
fn py_round_int(value: f64) -> i64 {
    crate::audit::round_i64(value)
}

/// Python's `format(value, "g")`: six significant digits, trailing zeros
/// dropped, scientific outside `1e-4 <= |value| < 1e6`.
fn py_g(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.to_owned();
    }
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..6).contains(&exponent) {
        let decimals = usize::try_from(5 - exponent).unwrap_or(0);
        let fixed = format!("{value:.decimals$}");
        strip_zeros(&fixed)
    } else {
        let mantissa = strip_zeros(mantissa);
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
    }
}

fn strip_zeros(text: &str) -> String {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text.to_owned()
    }
}

/// `None`, or Python's `round(value, digits)`, as JSON.
fn rounded(value: Option<f64>, digits: usize) -> Value {
    value.map_or(Value::Null, |value| json!(py_round(value, digits)))
}

/// A finite, non-negative power reading.
fn valid_power(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite() && *value >= 0.0)
}

/// Seconds since an arbitrary start, monotonic.
fn monotonic_s() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Seconds since the Unix epoch.
fn wall_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

// ---------------------------------------------------------------------------
// Injected readers and writers
// ---------------------------------------------------------------------------

/// What the governor asks the fans for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanTarget {
    /// Every fan at its maximum.
    Max,
    /// Apple's automatic curve.
    Auto,
    /// Every fan at this speed.
    Rpm(i64),
}

impl fmt::Display for FanTarget {
    /// Python's `repr` of the target (`'max'`, `'auto'`, `4800`).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Max => f.write_str("'max'"),
            Self::Auto => f.write_str("'auto'"),
            Self::Rpm(rpm) => write!(f, "{rpm}"),
        }
    }
}

/// Reads temperatures and fans.
pub type TelemetryReader = Arc<dyn Fn() -> ThermalTelemetry + Send + Sync>;
/// Reads the GPU clock in MHz.
pub type FreqReader = Arc<dyn Fn() -> Option<i64> + Send + Sync>;
/// Reads a power in watts.
pub type PowerReader = Arc<dyn Fn() -> Option<f64> + Send + Sync>;
/// Reads the macOS thermal pressure level.
pub type PressureReader = Arc<dyn Fn() -> String + Send + Sync>;
/// Reads the `CLTM` clamp: the percentage of time clamped, and the P-state.
pub type CltmReader = Arc<dyn Fn() -> (Option<f64>, Option<String>) + Send + Sync>;
/// Commands the fans; whether the command was accepted.
pub type FanSetter = Arc<dyn Fn(FanTarget) -> bool + Send + Sync>;
/// A clock in seconds.
pub type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;
/// An environment lookup.
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;
/// A log sink, or a hook taking a restore's cause.
pub type GovernorHook = Arc<dyn Fn(&str) + Send + Sync>;

/// The `IOReport` GPU sampler as the governor uses it.
pub trait GpuSampler: Send + Sync {
    /// Take the first baseline now, so the first sample has a window.
    fn prime(&self) {}
    /// The mean GPU clock and active ratio since the last sample.
    fn sample_since_last(&self, pstates: &GpuPStateTable) -> (Option<i64>, Option<f64>);
    /// The `CLTM` clamp since the last sample.
    fn sample_cltm_since_last(&self) -> (Option<f64>, Option<String>);
    /// Release the subscription.
    fn close(&self) {}
}

/// How an [`OverdriveGovernor`] is built: Python's keyword arguments.
/// Every reader left `None` gets Python's default.
#[derive(Clone)]
pub struct GovernorOptions {
    /// The GPU P-state ladder.
    pub pstates: Option<GpuPStateTable>,
    /// The chassis class.
    pub chassis_class: Option<String>,
    /// Whether a fan controller is installed.
    pub fan_controller_available: Option<bool>,
    /// Reads temperatures and fans.
    pub telemetry_reader: Option<TelemetryReader>,
    /// Reads the GPU clock (instead of the `IOReport` sampler).
    pub freq_reader: Option<FreqReader>,
    /// The `IOReport` GPU sampler, used when no `freq_reader` is given.
    pub gpu_sampler: Option<Arc<dyn GpuSampler>>,
    /// Commands the fans; `None` uses `ThermalForge` through the crate.
    pub fan_setter: Option<FanSetter>,
    /// The power mode controller; `None` builds one.
    pub power_mode: Option<Arc<PowerModeController>>,
    /// The monotonic clock.
    pub clock: Option<Clock>,
    /// The wall clock (marker leases, the max-verified age).
    pub wall_clock: Option<Clock>,
    /// The poll period.
    pub poll_interval_s: f64,
    /// How long a sensor may fail before the guard lets go.
    pub sensor_failure_timeout_s: f64,
    /// How long a sensor must read again before the guard re-arms.
    pub sensor_recovery_hold_s: f64,
    /// The die temperature's smoothing factor.
    pub temp_ema_alpha: f64,
    /// How often a held fan command is re-sent.
    pub fan_reassert_interval_s: f64,
    /// Reads the macOS thermal pressure level.
    pub thermal_pressure_reader: Option<PressureReader>,
    /// Reads the GPU power.
    pub gpu_power_reader: Option<PowerReader>,
    /// Reads the package power.
    pub package_power_reader: Option<PowerReader>,
    /// Reads the `CLTM` clamp.
    pub cltm_reader: Option<CltmReader>,
    /// Manage the battery's power mode too.
    pub manage_battery_powermode: bool,
    /// Pacing on or off; `None` reads the environment.
    pub pacing_enabled: Option<bool>,
    /// The pacing target temperature; `None` reads the environment.
    pub pacing_target_temp_c: Option<f64>,
    /// The pacing target GPU power; `None` reads the environment.
    pub pacing_target_gpu_w: Option<f64>,
    /// The longest pacing delay; `None` reads the environment.
    pub pacing_max_ms: Option<f64>,
    /// The max-session marker; `None` is `~/.mtplx/max-active.json`.
    pub marker_path: Option<PathBuf>,
    /// The environment; `None` is the process environment.
    pub env: Option<EnvLookup>,
    /// Called once with the cause when the governor restores the hardware.
    pub on_restore: Option<GovernorHook>,
    /// Where the governor's lines go.
    pub log: Option<GovernorHook>,
    /// The platform (`darwin` on macOS).
    pub platform: Option<String>,
    /// Hold the fans at max in balanced mode too.
    pub pin_max_fans: bool,
    /// Reads the power modes in-process for a built power mode controller.
    pub iokit_powermodes: Option<PowerModesReader>,
    /// Reads the power source for a built power mode controller.
    pub power_source: Option<PowerSourceReader>,
}

impl Default for GovernorOptions {
    fn default() -> Self {
        Self {
            pstates: None,
            chassis_class: None,
            fan_controller_available: None,
            telemetry_reader: None,
            freq_reader: None,
            gpu_sampler: None,
            fan_setter: None,
            power_mode: None,
            clock: None,
            wall_clock: None,
            poll_interval_s: DEFAULT_POLL_INTERVAL_S,
            sensor_failure_timeout_s: SENSOR_FAILURE_TIMEOUT_S,
            sensor_recovery_hold_s: SENSOR_RECOVERY_HOLD_S,
            temp_ema_alpha: TEMP_EMA_ALPHA,
            fan_reassert_interval_s: FAN_REASSERT_INTERVAL_S,
            thermal_pressure_reader: None,
            gpu_power_reader: None,
            package_power_reader: None,
            cltm_reader: None,
            manage_battery_powermode: false,
            pacing_enabled: None,
            pacing_target_temp_c: None,
            pacing_target_gpu_w: None,
            pacing_max_ms: None,
            marker_path: None,
            env: None,
            on_restore: None,
            log: None,
            platform: None,
            pin_max_fans: false,
            iokit_powermodes: None,
            power_source: None,
        }
    }
}

/// Python's `_env_bool`.
fn env_bool(env: &EnvLookup, key: &str, default: bool) -> bool {
    env(key).map_or(default, |raw| {
        matches!(
            raw.trim().to_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Python's `_env_float`: a blank, unreadable or non-finite value is the
/// default; others are clamped to `lo..=hi`.
fn env_float(env: &EnvLookup, key: &str, default: f64, lo: f64, hi: f64) -> f64 {
    let Some(raw) = env(key) else {
        return default;
    };
    if raw.trim().is_empty() {
        return default;
    }
    match py_float(raw.trim()) {
        Some(value) if value.is_finite() => py_max(lo, py_min(hi, value)),
        _ => default,
    }
}

/// Python's `_default_fan_setter`: `ThermalForge` through the crate's
/// verified helpers.
fn default_fan_set(thermal: &Thermal, target: FanTarget) -> bool {
    if !cfg!(target_os = "macos") || thermal.config().forbid_live {
        return false;
    }
    let ok = |value: &Value| value.get("ok").is_some_and(py_truthy);
    match target {
        FanTarget::Max => ok(&thermal.set_thermal_profile_verified(
            Profile::Max,
            &VerifyOptions {
                settle: Duration::from_millis(300),
                require_actual_ramp: false,
                ..VerifyOptions::default()
            },
            None,
        )),
        FanTarget::Auto => {
            let restored = thermal.restore_thermal_profile_verified(
                &RestoreOptions {
                    settle_timeout: Duration::from_secs(3),
                    poll: Duration::from_millis(300),
                },
                None,
            );
            ok(&restored) || ok(&thermal.set_thermal_profile(Profile::Silent, false))
        }
        FanTarget::Rpm(rpm) => ok(&thermal.set_fan_rpm(rpm, &RpmOptions::default())),
    }
}

/// Python's `__init__` sampler pick: when `wanted` (no clock reader, on a
/// Mac) and the P-state ladder is known, the injected sampler or an
/// `IOReport` one, primed at once.
fn primed_gpu_sampler(
    injected: Option<Arc<dyn GpuSampler>>,
    wanted: bool,
    pstates: &GpuPStateTable,
) -> Option<Arc<dyn GpuSampler>> {
    let sampler = if wanted && pstates.available() {
        injected.or_else(|| {
            Some(
                Arc::new(crate::gpu::IoReportGpuSampler::new(Some(pstates.clone())))
                    as Arc<dyn GpuSampler>,
            )
        })
    } else {
        None
    };
    if let Some(sampler) = &sampler {
        sampler.prime();
    }
    sampler
}

/// Python's `__init__` power mode pick: the injected controller, else one
/// over `thermal`'s config that logs through the governor's sink (and
/// recovers an orphaned journal as it is built).
fn injected_or_default_power_mode(
    injected: Option<Arc<PowerModeController>>,
    thermal: &Thermal,
    log: Option<&GovernorHook>,
    manage_battery: bool,
    iokit_powermodes: Option<PowerModesReader>,
    power_source: Option<PowerSourceReader>,
) -> Arc<PowerModeController> {
    injected.unwrap_or_else(|| {
        Arc::new(PowerModeController::new(
            Arc::new(thermal.config().clone()),
            PowerModeOptions {
                log: log.cloned(),
                manage_battery,
                iokit_powermodes,
                power_source,
                ..PowerModeOptions::default()
            },
        ))
    })
}

/// Python's `__init__` telemetry reader: the injected one; else on a Mac
/// the default SMC read (`None` here), elsewhere an unavailable reading.
fn telemetry_reader_for(
    injected: Option<TelemetryReader>,
    darwin: bool,
) -> Option<TelemetryReader> {
    if darwin {
        injected
    } else {
        injected.or_else(|| Some(Arc::new(ThermalTelemetry::unavailable) as TelemetryReader))
    }
}

// ---------------------------------------------------------------------------
// The governor
// ---------------------------------------------------------------------------

/// Where the governor is in a run.
#[derive(Default)]
struct Lifecycle {
    /// `start` ran and `stop` has not (Python's `_started`).
    started: bool,
    /// A poll thread ticks the governor (Python's `_polling`).
    polling: bool,
    /// The restore hook fired in this run (Python's `_restore_invoked`).
    restore_invoked: bool,
}

/// What the governor holds on the fans.
#[derive(Default)]
struct FanHold {
    /// A fan command other than `auto` was accepted and not undone
    /// (Python's `_hw_mutated`).
    hw_mutated: bool,
    /// The tachometer confirmed cooling before High Power Mode (Python's
    /// `_cooling_verified`).
    cooling_verified: bool,
    /// This governor holds the max-session marker's fan lease (Python's
    /// `_owns_marker_fan_lease`).
    owns_marker_fan_lease: bool,
}

/// The governor's view of High Power Mode.
#[derive(Default)]
struct HighPower {
    /// High Power Mode is on (Python's `_high_power_active`).
    active: bool,
    /// The guard paused the High Power Mode this governor turned on
    /// (Python's `_powermode_paused_by_guard`).
    paused_by_guard: bool,
}

/// The governor's mutable state, under its lock.
struct GovState {
    reason: Option<String>,
    pin_max_fans: bool,
    lifecycle: Lifecycle,
    die_temp_c: Option<f64>,
    temp_ema_c: Option<f64>,
    gpu_temp_avg_c: Option<f64>,
    soc_hotspot_temp_c: Option<f64>,
    soc_hotspot_sensor: Option<String>,
    tcmb_c: Option<f64>,
    gpu_power_w: Option<f64>,
    package_w: Option<f64>,
    temp_sensor: Option<String>,
    fan_rpm: Option<i64>,
    fan_count: Option<i64>,
    fan_min_rpm: Option<i64>,
    fan_max_rpm: Option<i64>,
    fan_mode: Option<String>,
    gpu_freq_mhz: Option<i64>,
    gpu_active_ratio: Option<f64>,
    gpu_cltm_clamped_pct: Option<f64>,
    gpu_cltm_pstate: Option<String>,
    thermal_pressure: String,
    last_telemetry_at: Option<f64>,
    guard_state: &'static str,
    active_tier: &'static str,
    emergency_cause: Option<&'static str>,
    sensor_failure_since: Option<f64>,
    sensor_valid_since: Option<f64>,
    fan_hold: FanHold,
    last_fan_command: Option<FanTarget>,
    last_fan_applied_at: Option<f64>,
    high_power: HighPower,
    last_transition: Option<Map<String, Value>>,
    transition_count: u64,
    last_eval_ts: Option<f64>,
    pacing_rung: usize,
    pacing_engaged_count: u64,
    manual_pacing_override: bool,
}

impl GovState {
    /// Python's `__init__` state before the first reading: nothing read,
    /// nothing held, the guard off.
    fn new(pin_max_fans: bool) -> Self {
        Self {
            reason: None,
            pin_max_fans,
            lifecycle: Lifecycle::default(),
            die_temp_c: None,
            temp_ema_c: None,
            gpu_temp_avg_c: None,
            soc_hotspot_temp_c: None,
            soc_hotspot_sensor: None,
            tcmb_c: None,
            gpu_power_w: None,
            package_w: None,
            temp_sensor: None,
            fan_rpm: None,
            fan_count: None,
            fan_min_rpm: None,
            fan_max_rpm: None,
            fan_mode: None,
            gpu_freq_mhz: None,
            gpu_active_ratio: None,
            gpu_cltm_clamped_pct: None,
            gpu_cltm_pstate: None,
            thermal_pressure: String::new(),
            last_telemetry_at: None,
            guard_state: GUARD_STATE_OFF,
            active_tier: ACTIVE_TIER_STOCK,
            emergency_cause: None,
            sensor_failure_since: None,
            sensor_valid_since: None,
            fan_hold: FanHold::default(),
            last_fan_command: None,
            last_fan_applied_at: None,
            high_power: HighPower::default(),
            last_transition: None,
            transition_count: 0,
            last_eval_ts: None,
            pacing_rung: 0,
            pacing_engaged_count: 0,
            manual_pacing_override: false,
        }
    }
}

/// Python's pacing knobs: each an explicit option, else its environment
/// variable, clamped.
struct PacingSettings {
    enabled: bool,
    target_temp_c: f64,
    target_gpu_w: f64,
    max_ms: f64,
}

impl PacingSettings {
    /// Python's `__init__` pacing block: `thermal_pacing`,
    /// `pacing_target_temp_c`, `pacing_target_gpu_w` and `pacing_max_ms`.
    fn resolve(
        env: &EnvLookup,
        enabled: Option<bool>,
        target_temp_c: Option<f64>,
        target_gpu_w: Option<f64>,
        max_ms: Option<f64>,
    ) -> Self {
        let enabled = enabled.unwrap_or_else(|| env_bool(env, THERMAL_PACING_ENV, false));
        let target_temp_c = target_temp_c.map_or_else(
            || {
                env_float(
                    env,
                    THERMAL_PACING_TARGET_TEMP_ENV,
                    DEFAULT_PACING_TARGET_TEMP_C,
                    40.0,
                    95.0,
                )
            },
            |value| py_max(40.0, py_min(95.0, value)),
        );
        let target_gpu_w = target_gpu_w.map_or_else(
            || {
                env_float(
                    env,
                    THERMAL_PACING_TARGET_GPU_W_ENV,
                    DEFAULT_PACING_TARGET_GPU_W,
                    0.0,
                    200.0,
                )
            },
            |value| py_max(0.0, py_min(200.0, value)),
        );
        let max_ms = max_ms.map_or_else(
            || {
                env_float(
                    env,
                    THERMAL_PACING_MAX_MS_ENV,
                    DEFAULT_PACING_MAX_MS,
                    0.0,
                    MAX_PACING_DELAY_MS_HARD_CAP,
                )
            },
            |value| clamp_pacing_ms(value, MAX_PACING_DELAY_MS_HARD_CAP),
        );
        Self {
            enabled,
            target_temp_c,
            target_gpu_w,
            max_ms,
        }
    }
}

/// What `evaluate_temperature` is handed.
struct Reading<'a> {
    die_temp_c: Option<f64>,
    now: Option<f64>,
    gpu_power_w: Option<f64>,
    thermal_pressure: Option<&'a str>,
}

/// One `evaluate_temperature` tick as its steps see it.
struct Tick<'a> {
    /// The tick's time.
    ts: f64,
    /// The thermal pressure level, trimmed and lowercased.
    pressure: &'a str,
    /// The GPU power the governor holds after this reading.
    power: Option<f64>,
    /// The die temperature, if finite and within 0..=150 C.
    valid_temp: Option<f64>,
    /// Whether the pressure is critical (`trapping` or `sleeping`).
    critical: bool,
}

/// The poll thread's stop flag.
#[derive(Default)]
struct PollFlags {
    stop: bool,
    done: bool,
}

/// Shared with one poll thread.
#[derive(Default)]
struct PollControl {
    flags: Mutex<PollFlags>,
    wake: Condvar,
}

impl PollControl {
    fn lock(&self) -> MutexGuard<'_, PollFlags> {
        self.flags.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A running poll thread.
struct PollThread {
    control: Arc<PollControl>,
    handle: JoinHandle<()>,
    id: ThreadId,
}

/// The closed-loop thermal headroom governor; see the module docs.
pub struct OverdriveGovernor {
    id: u64,
    thermal: Arc<Thermal>,
    mode: OverdriveMode,
    platform: String,
    clock: Clock,
    wall_clock: Clock,
    poll_interval_s: f64,
    sensor_failure_timeout_s: f64,
    sensor_recovery_hold_s: f64,
    temp_ema_alpha: f64,
    fan_reassert_interval_s: f64,
    telemetry_reader: Option<TelemetryReader>,
    freq_reader: Option<FreqReader>,
    gpu_sampler: Option<Arc<dyn GpuSampler>>,
    fan_setter: Option<FanSetter>,
    thermal_pressure_reader: Option<PressureReader>,
    gpu_power_reader: Option<PowerReader>,
    package_power_reader: Option<PowerReader>,
    cltm_reader: Option<CltmReader>,
    pacing_enabled: bool,
    pacing_target_temp_c: f64,
    pacing_target_gpu_w: f64,
    pacing_max_ms: f64,
    marker_path: Option<PathBuf>,
    env: EnvLookup,
    on_restore: Option<GovernorHook>,
    log: Option<GovernorHook>,
    pstates: GpuPStateTable,
    power_mode: Arc<PowerModeController>,
    chassis_class: String,
    supported: bool,
    control_mode: &'static str,
    marker_owner_token: String,
    pacing_delay_bits: AtomicU64,
    state: Mutex<GovState>,
    poll: Mutex<Option<PollThread>>,
}

impl OverdriveGovernor {
    /// A governor in `mode` over `thermal` (the fan controller, the live
    /// guard, the marker). Reads the hardware once; never writes it.
    #[must_use]
    pub fn new(mode: OverdriveMode, thermal: Arc<Thermal>, options: GovernorOptions) -> Self {
        let env: EnvLookup = options
            .env
            .unwrap_or_else(|| Arc::new(|key: &str| std::env::var(key).ok()));
        let platform = options.platform.unwrap_or_else(|| {
            if cfg!(target_os = "macos") {
                "darwin"
            } else {
                std::env::consts::OS
            }
            .to_owned()
        });
        let alpha = options.temp_ema_alpha;
        let pacing = PacingSettings::resolve(
            &env,
            options.pacing_enabled,
            options.pacing_target_temp_c,
            options.pacing_target_gpu_w,
            options.pacing_max_ms,
        );
        let darwin = platform == "darwin";
        // Python: hardware discovery is read-only and never fails.
        let pstates = options
            .pstates
            .unwrap_or_else(|| crate::gpu::discover_gpu_pstates_on(Some(&platform)));
        let gpu_sampler = primed_gpu_sampler(
            options.gpu_sampler,
            options.freq_reader.is_none() && darwin,
            &pstates,
        );
        let log = options.log;
        let power_mode = injected_or_default_power_mode(
            options.power_mode,
            &thermal,
            log.as_ref(),
            options.manage_battery_powermode,
            options.iokit_powermodes,
            options.power_source,
        );
        let telemetry_reader = telemetry_reader_for(options.telemetry_reader, darwin);
        let mut governor = Self {
            id: NEXT_GOVERNOR_ID.fetch_add(1, Ordering::Relaxed),
            thermal,
            mode,
            platform,
            clock: options.clock.unwrap_or_else(|| Arc::new(monotonic_s)),
            wall_clock: options.wall_clock.unwrap_or_else(|| Arc::new(wall_s)),
            poll_interval_s: py_max(0.05, options.poll_interval_s),
            sensor_failure_timeout_s: options.sensor_failure_timeout_s,
            sensor_recovery_hold_s: py_max(0.0, options.sensor_recovery_hold_s),
            temp_ema_alpha: if !alpha.is_finite() || alpha <= 0.0 {
                TEMP_EMA_ALPHA
            } else {
                py_min(1.0, alpha)
            },
            fan_reassert_interval_s: py_max(5.0, options.fan_reassert_interval_s),
            telemetry_reader,
            freq_reader: options.freq_reader,
            gpu_sampler,
            fan_setter: options.fan_setter,
            thermal_pressure_reader: options.thermal_pressure_reader,
            gpu_power_reader: options.gpu_power_reader,
            package_power_reader: options.package_power_reader,
            cltm_reader: options.cltm_reader,
            pacing_enabled: pacing.enabled,
            pacing_target_temp_c: pacing.target_temp_c,
            pacing_target_gpu_w: pacing.target_gpu_w,
            pacing_max_ms: pacing.max_ms,
            marker_path: options.marker_path,
            env,
            on_restore: options.on_restore,
            log,
            pstates,
            power_mode,
            chassis_class: String::new(),
            supported: false,
            control_mode: CONTROL_MODE_TELEMETRY_ONLY,
            marker_owner_token: marker::random_hex(8).unwrap_or_default(),
            pacing_delay_bits: AtomicU64::new(0),
            state: Mutex::new(GovState::new(options.pin_max_fans)),
            poll: Mutex::new(None),
        };
        governor.refresh_passive_powermode();
        let fan_count = governor.seed_initial_readings();
        governor.assess_hardware(
            options.chassis_class,
            options.fan_controller_available,
            fan_count,
        );
        governor
    }

    /// Python's `__init__` first reading: temperatures, fans, power and
    /// thermal pressure, stamped with the clock. The fan count it read.
    fn seed_initial_readings(&mut self) -> Option<i64> {
        let initial = self.safe_read_telemetry();
        let thermal_pressure = self.safe_read_thermal_pressure();
        let now = (self.clock)();
        let st = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        st.die_temp_c = initial.die_temp_c;
        st.gpu_temp_avg_c = initial.gpu_temp_avg_c;
        sync_dual_temp_fields(st, &initial);
        st.gpu_power_w = initial.gpu_power_w;
        st.package_w = initial.package_w;
        st.temp_sensor.clone_from(&initial.temp_sensor);
        st.fan_rpm = initial.fan_rpm;
        st.fan_count = initial.fan_count;
        st.fan_min_rpm = initial.fan_min_rpm;
        st.fan_max_rpm = initial.fan_max_rpm;
        st.fan_mode.clone_from(&initial.fan_mode);
        st.thermal_pressure = thermal_pressure;
        st.last_telemetry_at = Some(now);
        initial.fan_count
    }

    /// Python's `__init__` capability step: the chassis class and the fan
    /// controller (given, else detected), then `_assess_capability`.
    fn assess_hardware(
        &mut self,
        chassis_class: Option<String>,
        fan_controller_available: Option<bool>,
        fan_count: Option<i64>,
    ) {
        let chassis_class =
            chassis_class.unwrap_or_else(|| defaults::chassis_class(self, fan_count));
        self.chassis_class = chassis_class;
        let fan_controller_available =
            fan_controller_available.unwrap_or_else(|| defaults::fan_controller_available(self));
        let (supported, control_mode, reason) =
            self.assess_capability(fan_count, fan_controller_available);
        self.supported = supported;
        self.control_mode = control_mode;
        self.state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .reason = reason;
    }

    fn lock(&self) -> MutexGuard<'_, GovState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn darwin(&self) -> bool {
        self.platform == "darwin"
    }

    /// The governor's mode.
    #[must_use]
    pub const fn mode(&self) -> OverdriveMode {
        self.mode
    }

    /// Whether this Mac can be governed (fans and a fan controller).
    #[must_use]
    pub const fn supported(&self) -> bool {
        self.supported
    }

    /// Python's `_overdrive_owns_fans`: not `off`, and supported.
    #[must_use]
    pub fn owns_fans(&self) -> bool {
        self.mode != OverdriveMode::Off && self.supported
    }

    /// The control mode.
    #[must_use]
    pub const fn control_mode(&self) -> &'static str {
        self.control_mode
    }

    /// The chassis class.
    #[must_use]
    pub fn chassis_class(&self) -> &str {
        &self.chassis_class
    }

    /// The GPU P-state ladder.
    #[must_use]
    pub const fn pstates(&self) -> &GpuPStateTable {
        &self.pstates
    }

    /// The power mode controller.
    #[must_use]
    pub const fn power_mode(&self) -> &Arc<PowerModeController> {
        &self.power_mode
    }

    /// Why the governor is not (or no longer) holding, if it says.
    #[must_use]
    pub fn reason(&self) -> Option<String> {
        self.lock().reason.clone()
    }

    /// The guard state.
    #[must_use]
    pub fn thermal_guard_state(&self) -> &'static str {
        self.lock().guard_state
    }

    /// The active tier.
    #[must_use]
    pub fn active_tier(&self) -> &'static str {
        self.lock().active_tier
    }

    /// Whether the fans are pinned at max.
    #[must_use]
    pub fn pin_max_fans(&self) -> bool {
        self.lock().pin_max_fans
    }

    fn emit(&self, message: &str) {
        if let Some(log) = &self.log {
            log(message);
        }
    }

    fn safe_read_telemetry(&self) -> ThermalTelemetry {
        match &self.telemetry_reader {
            Some(read) => read(),
            None => defaults::telemetry(self),
        }
    }

    fn safe_read_thermal_pressure(&self) -> String {
        let raw = match &self.thermal_pressure_reader {
            Some(read) => read(),
            None => defaults::thermal_pressure(),
        };
        let text = raw.trim().to_lowercase();
        if text.is_empty() {
            "unavailable".to_owned()
        } else {
            text
        }
    }

    fn safe_read_gpu_power_w(&self, telemetry: Option<&ThermalTelemetry>) -> Option<f64> {
        if let Some(read) = &self.gpu_power_reader
            && let Some(value) = valid_power(read())
        {
            return Some(value);
        }
        valid_power(telemetry.and_then(|telemetry| telemetry.gpu_power_w))
    }

    fn safe_read_package_power_w(&self, telemetry: Option<&ThermalTelemetry>) -> Option<f64> {
        if let Some(read) = &self.package_power_reader
            && let Some(value) = valid_power(read())
        {
            return Some(value);
        }
        valid_power(telemetry.and_then(|telemetry| telemetry.package_w))
    }

    fn refresh_cltm_locked(&self, st: &mut GovState) {
        if let Some(read) = &self.cltm_reader {
            let (pct, label) = read();
            if let Some(pct) = pct.filter(|pct| pct.is_finite()) {
                st.gpu_cltm_clamped_pct = Some(py_round(py_max(0.0, py_min(100.0, pct)), 1));
                st.gpu_cltm_pstate = label.filter(|label| !label.is_empty());
            }
            return;
        }
        if let Some(sampler) = &self.gpu_sampler {
            let (pct, label) = sampler.sample_cltm_since_last();
            if pct.is_some() {
                st.gpu_cltm_clamped_pct = pct;
                st.gpu_cltm_pstate = label;
            }
        }
    }

    fn restore_power_mode_locked(&self, st: &mut GovState, guard_pause: bool) -> bool {
        let was_mutated = self.power_mode.mutated();
        let ok = self.power_mode.restore();
        if guard_pause {
            if ok && was_mutated {
                st.high_power.paused_by_guard = true;
            } else if !was_mutated && !st.high_power.paused_by_guard {
                st.high_power.paused_by_guard = false;
            }
        } else {
            st.high_power.paused_by_guard = false;
        }
        let live = self.power_mode.live_powermode();
        st.high_power.active = if !was_mutated && live == Some(2) {
            true
        } else {
            ok && live == Some(2)
        };
        ok
    }

    fn is_cltm_clamped(st: &GovState, pressure: &str) -> bool {
        CLTM_THROTTLING_PRESSURE_LEVELS.contains(&pressure)
            || st.gpu_cltm_clamped_pct.is_some_and(|pct| pct > 0.0)
    }

    fn thermal_throttling_source(st: &GovState) -> &'static str {
        if st.high_power.paused_by_guard {
            "mtplx_paused"
        } else if Self::is_cltm_clamped(st, &st.thermal_pressure) {
            "apple_cltm"
        } else {
            "none"
        }
    }

    fn sample_gpu_freq_nonblocking(&self, st: &mut GovState) -> Option<i64> {
        let sampler = self.gpu_sampler.as_ref()?;
        let (freq, ratio) = sampler.sample_since_last(&self.pstates);
        if let Some(ratio) = ratio.filter(|ratio| ratio.is_finite()) {
            st.gpu_active_ratio = Some(py_max(0.0, py_min(1.0, ratio)));
        }
        let (pct, label) = sampler.sample_cltm_since_last();
        if pct.is_some() {
            st.gpu_cltm_clamped_pct = pct;
            st.gpu_cltm_pstate = label;
        }
        freq
    }

    fn read_freq(&self, st: &mut GovState) -> Option<i64> {
        match &self.freq_reader {
            Some(read) => read(),
            None => self.sample_gpu_freq_nonblocking(st),
        }
    }

    fn set_pacing(&self, delay_ms: f64) {
        self.pacing_delay_bits
            .store(delay_ms.to_bits(), Ordering::Relaxed);
    }

    /// This governor's inter-round pacing delay in milliseconds, lock-free.
    #[must_use]
    pub fn pacing_delay_ms(&self) -> f64 {
        f64::from_bits(self.pacing_delay_bits.load(Ordering::Relaxed))
    }

    /// Set (or clear with `0.0`) the pacing delay by hand.
    pub fn set_pacing_delay_ms(&self, ms: f64) -> f64 {
        let clamped = clamp_pacing_ms(ms, MAX_PACING_DELAY_MS_HARD_CAP);
        let mut st = self.lock();
        self.set_pacing(clamped);
        st.manual_pacing_override = clamped > 0.0;
        if clamped > 0.0 {
            st.pacing_engaged_count += 1;
        } else {
            st.pacing_rung = 0;
        }
        publish_active_pacing(self.id, clamped, true);
        clamped
    }

    /// Python's `_apply_auto_pacing_locked`: this tick's stepped pacing
    /// delay, published process-wide.
    fn apply_auto_pacing_locked(
        &self,
        st: &mut GovState,
        smoothed_temp_c: Option<f64>,
        gpu_power_w: Option<f64>,
        pressure: &str,
        guard_state: &str,
    ) -> f64 {
        if st.manual_pacing_override {
            return self.pacing_delay_ms();
        }
        if self.pacing_held_off(st, guard_state) {
            st.pacing_rung = 0;
            self.set_pacing(0.0);
            if self.mode != OverdriveMode::Off {
                publish_active_pacing(self.id, 0.0, false);
            }
            return 0.0;
        }
        let target_c = self.pacing_target_temp_c;
        let target_w = self.pacing_target_gpu_w;
        let release_c = target_c - PACING_RELEASE_HYSTERESIS_C;
        let temp_cool = smoothed_temp_c.is_some_and(|temp| temp <= release_c);
        let power_cool = target_w <= 0.0 || gpu_power_w.is_none_or(|w| w <= target_w * 0.9);
        let pressure_critical = CRITICAL_THERMAL_PRESSURE_LEVELS.contains(&pressure);
        if guard_state != GUARD_STATE_EMERGENCY_RELEASED
            && temp_cool
            && power_cool
            && !pressure_critical
        {
            st.pacing_rung = 0;
            self.set_pacing(0.0);
            publish_active_pacing(self.id, 0.0, st.lifecycle.started);
            return 0.0;
        }
        let temp_rung = self.pacing_temp_rung(st, smoothed_temp_c, guard_state);
        let pressure_rung = self.pacing_pressure_rung(smoothed_temp_c, pressure);
        let power_rung = self.pacing_power_rung(gpu_power_w);
        let desired_rung = temp_rung.max(pressure_rung).max(power_rung);
        let next_rung = self.pacing_next_rung(
            st.pacing_rung,
            desired_rung,
            smoothed_temp_c,
            pressure_rung,
            power_rung,
        );
        st.pacing_rung = next_rung;
        let raw_ms = py_round(self.pacing_max_ms * PACING_RUNG_FRACTIONS[next_rung], 2);
        let delay_ms = clamp_pacing_ms(raw_ms, self.pacing_max_ms);
        self.set_pacing(delay_ms);
        if delay_ms > 0.0 {
            st.pacing_engaged_count += 1;
        }
        publish_active_pacing(self.id, delay_ms, st.lifecycle.started || delay_ms > 0.0);
        delay_ms
    }

    /// Python's `_apply_auto_pacing_locked` off switch: pacing disabled or
    /// capped at zero, no governed mode, the guard off, or a sensor-failure
    /// release.
    fn pacing_held_off(&self, st: &GovState, guard_state: &str) -> bool {
        !self.pacing_enabled
            || self.pacing_max_ms <= 0.0
            || self.mode == OverdriveMode::Off
            || !self.supported
            || guard_state == GUARD_STATE_OFF
            || (guard_state == GUARD_STATE_EMERGENCY_RELEASED
                && st.emergency_cause == Some(CAUSE_SENSOR_FAILURE))
    }

    /// Python's `_apply_auto_pacing_locked` temperature rung: the top rung
    /// in a critical-pressure release that has not cooled, else the highest
    /// offset over the target the temperature reaches.
    fn pacing_temp_rung(
        &self,
        st: &GovState,
        smoothed_temp_c: Option<f64>,
        guard_state: &str,
    ) -> usize {
        let target_c = self.pacing_target_temp_c;
        let release_c = target_c - PACING_RELEASE_HYSTERESIS_C;
        let mut temp_rung = 0;
        if guard_state == GUARD_STATE_EMERGENCY_RELEASED
            && st.emergency_cause == Some(CAUSE_CRITICAL_PRESSURE)
            && smoothed_temp_c.is_none_or(|temp| temp > release_c)
        {
            temp_rung = 4;
        } else if let Some(temp) = smoothed_temp_c {
            let delta_c = temp - target_c;
            for idx in (1..=PACING_TEMP_OFFSETS_C.len()).rev() {
                if delta_c >= PACING_TEMP_OFFSETS_C[idx - 1] {
                    temp_rung = idx;
                    break;
                }
            }
        }
        temp_rung
    }

    /// Python's `_apply_auto_pacing_locked` pressure rung: the top rung on
    /// critical pressure, 2 on `heavy` until cooled, 1 on `moderate` near
    /// the target.
    fn pacing_pressure_rung(&self, smoothed_temp_c: Option<f64>, pressure: &str) -> usize {
        let target_c = self.pacing_target_temp_c;
        let release_c = target_c - PACING_RELEASE_HYSTERESIS_C;
        let mut pressure_rung = 0;
        if CRITICAL_THERMAL_PRESSURE_LEVELS.contains(&pressure) {
            pressure_rung = 4;
        } else if pressure == "heavy" {
            if smoothed_temp_c.is_none_or(|temp| temp > release_c) {
                pressure_rung = 2;
            }
        } else if pressure == "moderate"
            && smoothed_temp_c.is_some_and(|temp| temp - target_c >= -3.0)
        {
            pressure_rung = 1;
        }
        pressure_rung
    }

    /// Python's `_apply_auto_pacing_locked` power rung: the highest offset
    /// the GPU power exceeds its target by.
    fn pacing_power_rung(&self, gpu_power_w: Option<f64>) -> usize {
        let target_w = self.pacing_target_gpu_w;
        let mut power_rung = 0;
        if target_w > 0.0
            && let Some(watts) = gpu_power_w
            && watts > target_w
        {
            let excess_w = watts - target_w;
            for idx in (1..=PACING_POWER_OFFSETS_W.len()).rev() {
                if excess_w > PACING_POWER_OFFSETS_W[idx - 1] {
                    power_rung = idx;
                    break;
                }
            }
        }
        power_rung
    }

    /// Python's `_apply_auto_pacing_locked` hysteresis: climb to the
    /// desired rung at once; step down one rung at a time, and only once
    /// the temperature is below that rung's entry and nothing else holds it.
    fn pacing_next_rung(
        &self,
        prev_rung: usize,
        desired_rung: usize,
        smoothed_temp_c: Option<f64>,
        pressure_rung: usize,
        power_rung: usize,
    ) -> usize {
        if desired_rung >= prev_rung {
            return desired_rung;
        }
        let target_c = self.pacing_target_temp_c;
        let mut next = prev_rung;
        while next > desired_rung {
            let entry_c = target_c + PACING_TEMP_OFFSETS_C[next - 1];
            let temp_below =
                smoothed_temp_c.is_none_or(|temp| temp <= entry_c - PACING_STEP_DOWN_HYSTERESIS_C);
            if temp_below && pressure_rung < next && power_rung < next {
                next -= 1;
            } else {
                break;
            }
        }
        next
    }

    fn fans_pinned_max(st: &GovState) -> bool {
        if st.last_fan_command == Some(FanTarget::Max) {
            return true;
        }
        st.fan_mode.as_deref() == Some("manual")
            && st.fan_max_rpm.is_some_and(|max| max > 0)
            && match (st.fan_rpm, st.fan_max_rpm) {
                (Some(rpm), Some(max)) => rpm >= py_round_int(crate::audit::int_f64(max) * 0.85),
                _ => false,
            }
    }

    fn guard_level_and_label(&self, st: &GovState, fans_pinned_max: bool) -> (String, String) {
        let pair = |level: &str, label: &str| (level.to_owned(), label.to_owned());
        match st.guard_state {
            GUARD_STATE_OFF => {
                if self.mode == OverdriveMode::Off {
                    pair("inactive", "Off")
                } else if !self.supported {
                    pair("inactive", "Telemetry only")
                } else {
                    pair("inactive", "Inactive")
                }
            }
            GUARD_STATE_ACTIVE => pair("nominal", "Active"),
            GUARD_STATE_CLTM_CLAMPED => {
                if st.high_power.paused_by_guard {
                    pair(
                        "high_power_paused_max_fans",
                        "High Power paused - Fans holding Max",
                    )
                } else if let Some(pstate) = st.gpu_cltm_pstate.as_deref().filter(|p| !p.is_empty())
                {
                    (
                        "cltm_clamped".to_owned(),
                        format!("macOS CLTM clamping GPU ({pstate})"),
                    )
                } else {
                    pair("cltm_clamped", "macOS thermal throttling active")
                }
            }
            GUARD_STATE_EMERGENCY_RELEASED => {
                if st.emergency_cause == Some(CAUSE_SENSOR_FAILURE) {
                    pair("tripped", "Sensor timeout - Back on Apple's defaults")
                } else if st.high_power.paused_by_guard {
                    if fans_pinned_max {
                        pair(
                            "high_power_paused_max_fans",
                            "High Power paused - Fans holding Max",
                        )
                    } else {
                        pair("tripped", "High Power paused - Back on Apple's defaults")
                    }
                } else if fans_pinned_max {
                    pair(
                        "cltm_clamped",
                        "macOS thermal throttling active - Fans holding Max",
                    )
                } else {
                    pair("tripped", "Back on Apple's defaults")
                }
            }
            other => ("unknown".to_owned(), other.replace('_', " ")),
        }
    }

    fn recovery_countdown(&self, st: &GovState, now: f64) -> Option<f64> {
        if st.guard_state != GUARD_STATE_EMERGENCY_RELEASED {
            return None;
        }
        let ref_now = st.last_eval_ts.map_or(now, |last| py_max(now, last));
        if st.emergency_cause == Some(CAUSE_SENSOR_FAILURE) {
            let since = st.sensor_valid_since?;
            let elapsed = py_max(0.0, ref_now - since);
            let hold = self.sensor_recovery_hold_s;
            return Some(py_round(py_max(0.0, py_min(hold, hold - elapsed)), 1));
        }
        None
    }

    fn record_transition_locked(
        st: &mut GovState,
        prev_state: &str,
        next_state: &str,
        ts: f64,
        raw_temp_c: Option<f64>,
        cause: &str,
        pressure: &str,
    ) {
        st.transition_count += 1;
        let mut transition = Map::new();
        transition.insert("from".to_owned(), json!(prev_state));
        transition.insert("to".to_owned(), json!(next_state));
        transition.insert("at".to_owned(), json!(py_round(ts, 3)));
        transition.insert("raw_temp_c".to_owned(), rounded(raw_temp_c, 2));
        transition.insert("ema_temp_c".to_owned(), rounded(st.temp_ema_c, 2));
        transition.insert("cause".to_owned(), json!(cause));
        transition.insert(
            "fans_pinned_max".to_owned(),
            json!(Self::fans_pinned_max(st)),
        );
        transition.insert("thermal_pressure".to_owned(), json!(pressure));
        st.last_transition = Some(transition);
    }

    fn assess_capability(
        &self,
        fan_count: Option<i64>,
        fan_controller_available: bool,
    ) -> (bool, &'static str, Option<String>) {
        if !self.darwin() {
            return (
                false,
                CONTROL_MODE_TELEMETRY_ONLY,
                Some(
                    "Overdrive requires Apple Silicon macOS (non-macOS host detected).".to_owned(),
                ),
            );
        }
        if self.chassis_class == CHASSIS_MACBOOK_AIR || fan_count == Some(0) {
            return (
                false,
                CONTROL_MODE_TELEMETRY_ONLY,
                Some(
                    "Fanless chassis detected (MacBook Air); active thermal headroom control is \
                     unavailable (telemetry only)."
                        .to_owned(),
                ),
            );
        }
        if !fan_controller_available {
            return (
                false,
                CONTROL_MODE_TELEMETRY_ONLY,
                Some(
                    "Fan controller (ThermalForge) is not available; running in telemetry-only \
                     mode."
                        .to_owned(),
                ),
            );
        }
        (true, CONTROL_MODE_THERMAL_HEADROOM, None)
    }

    /// Pin (or unpin) max fans while Overdrive holds the fans: pinning
    /// applies `max` at once, unpinning returns balanced mode to its curve.
    /// Whether the fans are where they should be (or no write was needed).
    pub fn set_pin_max_fans(&self, pinned: bool) -> bool {
        let mut st = self.lock();
        st.pin_max_fans = pinned;
        if self.mode == OverdriveMode::Off
            || !self.supported
            || matches!(
                st.guard_state,
                GUARD_STATE_OFF | GUARD_STATE_EMERGENCY_RELEASED
            )
        {
            return true;
        }
        let now = (self.clock)();
        let ok = if pinned || self.mode == OverdriveMode::Max {
            self.apply_fan_target_locked(&mut st, FanTarget::Max, Some(now), pinned)
        } else {
            let rpm = Self::balanced_rpm_for_fraction(&st, BALANCED_NORMAL_FAN_FRACTION);
            self.apply_fan_target_locked(&mut st, FanTarget::Rpm(rpm), Some(now), true)
        };
        if !ok {
            st.reason = Some(
                if pinned {
                    "Failed to apply max fan pin."
                } else {
                    "Failed to restore balanced fan speed after unpinning max fans."
                }
                .to_owned(),
            );
        } else if st.guard_state != GUARD_STATE_EMERGENCY_RELEASED {
            st.reason = None;
        }
        ok
    }

    fn tier_for_guard_state(&self, guard_state: &str) -> &'static str {
        if self.mode == OverdriveMode::Off || !self.supported {
            return ACTIVE_TIER_STOCK;
        }
        if matches!(guard_state, GUARD_STATE_ACTIVE | GUARD_STATE_CLTM_CLAMPED) {
            if self.mode == OverdriveMode::Max {
                ACTIVE_TIER_MAX
            } else {
                ACTIVE_TIER_MID
            }
        } else {
            ACTIVE_TIER_STOCK
        }
    }

    fn balanced_rpm_for_fraction(st: &GovState, fraction: f64) -> i64 {
        if let Some(max) = st.fan_max_rpm.filter(|max| *max > 0) {
            let mut target = py_round_int(crate::audit::int_f64(max) * fraction);
            if let Some(min) = st.fan_min_rpm.filter(|min| *min > 0) {
                target = target.max(min);
            }
            return max.min(target);
        }
        py_round_int(6000.0 * fraction)
    }

    fn marker_target(&self) -> PathBuf {
        self.marker_path
            .clone()
            .unwrap_or_else(|| self.thermal.config().max_marker_path())
    }

    /// Whether the marker lease is ours to keep: with the default fan
    /// writer, or a marker named outright.
    fn marker_in_play(&self) -> bool {
        self.fan_setter.is_none() || self.marker_path.is_some()
    }

    fn refresh_marker_fan_lease_locked(&self, st: &mut GovState) -> bool {
        if !self.marker_in_play() {
            return false;
        }
        let ttl_s = py_max(150.0, 2.5 * self.fan_reassert_interval_s);
        let ok = marker::set_overdrive_fan_owner(
            &self.marker_target(),
            std::process::id(),
            Some(&self.marker_owner_token),
            ttl_s,
            (self.wall_clock)(),
        );
        if ok {
            st.fan_hold.owns_marker_fan_lease = true;
        }
        ok
    }

    fn set_fans(&self, target: FanTarget) -> bool {
        match &self.fan_setter {
            Some(set) => set(target),
            None => default_fan_set(&self.thermal, target),
        }
    }

    fn apply_fan_target_locked(
        &self,
        st: &mut GovState,
        target: FanTarget,
        now: Option<f64>,
        force: bool,
    ) -> bool {
        let ts = now.unwrap_or_else(|| (self.clock)());
        if !force
            && st.last_fan_command == Some(target)
            && (target == FanTarget::Auto
                || st
                    .last_fan_applied_at
                    .is_none_or(|applied| ts - applied < self.fan_reassert_interval_s))
        {
            return true;
        }
        let ok = self.set_fans(target);
        if ok {
            st.last_fan_command = Some(target);
            st.last_fan_applied_at = Some(ts);
            if target == FanTarget::Auto {
                st.fan_mode = Some("auto".to_owned());
            } else {
                st.fan_hold.hw_mutated = true;
                st.fan_mode = Some("manual".to_owned());
                if st.lifecycle.started || st.fan_hold.owns_marker_fan_lease {
                    self.refresh_marker_fan_lease_locked(st);
                }
            }
        }
        ok
    }

    fn cooling_rpm_floor(st: &GovState) -> i64 {
        match st.fan_min_rpm.filter(|min| *min > 0) {
            Some(min) => min.clamp(1, COOLING_VERIFY_MIN_RPM),
            None => COOLING_VERIFY_MIN_RPM,
        }
    }

    /// Read the tachometer before High Power Mode: never trusts a fan
    /// command's acknowledgement alone.
    fn verify_cooling_active_locked(&self, st: &mut GovState) -> (bool, String) {
        let telemetry = self.safe_read_telemetry();
        st.fan_rpm = telemetry.fan_rpm;
        if telemetry.fan_count.is_some() {
            st.fan_count = telemetry.fan_count;
        }
        if telemetry.fan_min_rpm.is_some() {
            st.fan_min_rpm = telemetry.fan_min_rpm;
        }
        if telemetry.fan_max_rpm.is_some() {
            st.fan_max_rpm = telemetry.fan_max_rpm;
        }
        if telemetry.fan_mode.is_some() {
            st.fan_mode.clone_from(&telemetry.fan_mode);
        }
        if telemetry.gpu_temp_avg_c.is_some() {
            st.gpu_temp_avg_c = telemetry.gpu_temp_avg_c;
        }
        if telemetry.soc_hotspot_temp_c.is_some() {
            st.soc_hotspot_temp_c = telemetry.soc_hotspot_temp_c;
            st.soc_hotspot_sensor
                .clone_from(&telemetry.soc_hotspot_sensor);
        }
        if telemetry.tcmb_c.is_some() {
            st.tcmb_c = telemetry.tcmb_c;
        }
        if telemetry.temp_sensor.is_some() {
            st.temp_sensor.clone_from(&telemetry.temp_sensor);
        }
        if telemetry.fan_count == Some(0) {
            return (
                false,
                "Fan tachometer reports 0 active fans; withheld AC High Power Mode.".to_owned(),
            );
        }
        let Some(rpm) = telemetry.fan_rpm else {
            return (
                false,
                "Fan tachometer RPM unavailable; withheld AC High Power Mode.".to_owned(),
            );
        };
        let floor = Self::cooling_rpm_floor(st);
        if rpm <= 0 || rpm < floor {
            return (
                false,
                format!(
                    "Fan tachometer reports {rpm} RPM (below {floor} RPM cooling floor); \
                     withheld AC High Power Mode."
                ),
            );
        }
        (true, String::new())
    }

    fn apply_controls_for_state_locked(
        &self,
        st: &mut GovState,
        guard_state: &str,
        now: Option<f64>,
    ) {
        if self.mode == OverdriveMode::Off || !self.supported {
            return;
        }
        if !matches!(guard_state, GUARD_STATE_ACTIVE | GUARD_STATE_CLTM_CLAMPED) {
            return;
        }
        if self.mode == OverdriveMode::Max {
            if !self.apply_fan_target_locked(st, FanTarget::Max, now, false) {
                st.fan_hold.cooling_verified = false;
                self.restore_power_mode_locked(st, true);
                st.reason = Some("Fan max command failed; withheld AC High Power Mode.".to_owned());
                return;
            }
            let (cooling_ok, cooling_reason) = self.verify_cooling_active_locked(st);
            if !cooling_ok {
                st.fan_hold.cooling_verified = false;
                self.restore_power_mode_locked(st, true);
                self.emit(&format!("[overdrive] {cooling_reason}"));
                st.reason = Some(cooling_reason);
                return;
            }
            st.fan_hold.cooling_verified = true;
            let pm_ok = self.power_mode.enable_high_power_mode();
            st.high_power.active = pm_ok;
            if pm_ok {
                st.high_power.paused_by_guard = false;
            }
            let pm_err = self.power_mode.last_error().filter(|err| !err.is_empty());
            if !pm_ok && pm_err.is_some() {
                st.reason = pm_err;
            } else if st.reason.as_deref().is_some_and(|reason| {
                let lower = reason.to_lowercase();
                [
                    "fan max command failed",
                    "tachometer",
                    "recovery journal",
                    "critical thermal pressure",
                ]
                .iter()
                .any(|marker| lower.contains(marker))
            }) {
                st.reason = None;
            }
        } else if st.pin_max_fans {
            st.high_power.active = false;
            if !self.apply_fan_target_locked(st, FanTarget::Max, now, false) {
                st.reason = Some("Fan max command failed.".to_owned());
            }
        } else {
            st.high_power.active = false;
            let rpm = Self::balanced_rpm_for_fraction(st, BALANCED_NORMAL_FAN_FRACTION);
            if !self.apply_fan_target_locked(st, FanTarget::Rpm(rpm), now, false) {
                st.reason = Some(format!("Balanced fan command ({rpm} RPM) failed."));
            }
        }
    }

    fn append_reason(st: &mut GovState, message: &str) {
        st.reason = Some(match st.reason.take().filter(|reason| !reason.is_empty()) {
            Some(reason) => format!("{reason}; {message}"),
            None => message.to_owned(),
        });
    }

    /// Restore the saved power mode and (unless holding protective cooling
    /// or an external fan lock) the fans.
    fn execute_restore_locked(
        &self,
        st: &mut GovState,
        cause: &str,
        emergency: bool,
        restore_fans: bool,
        guard_pause: bool,
    ) {
        st.fan_hold.cooling_verified = false;
        let skip_fans_for_lock = restore_fans && self.thermal.has_external_fan_lock();
        if skip_fans_for_lock {
            self.emit(&format!(
                "[overdrive] preserving fans: external thermalforge-max.lock held ({cause})"
            ));
        }
        if restore_fans
            && !skip_fans_for_lock
            && (st.fan_hold.hw_mutated
                || emergency
                || st
                    .last_fan_command
                    .is_some_and(|command| command != FanTarget::Auto))
        {
            if self.set_fans(FanTarget::Auto) {
                st.last_fan_command = Some(FanTarget::Auto);
                st.last_fan_applied_at = None;
                st.fan_hold.hw_mutated = false;
                st.fan_mode = Some("auto".to_owned());
            } else {
                // Keep the state so a later stop or retry re-sends auto.
                self.emit(&format!(
                    "[overdrive] fan auto-restore failed ({cause}); keeping state for retry"
                ));
                Self::append_reason(
                    st,
                    &format!("Fan auto-restore failed ({cause}); retry required."),
                );
            }
        }
        if !self.restore_power_mode_locked(st, guard_pause) {
            Self::append_reason(
                st,
                &format!("AC power mode restore failed ({cause}); retry required."),
            );
        }
        if !st.lifecycle.restore_invoked {
            st.lifecycle.restore_invoked = true;
            if let Some(hook) = &self.on_restore {
                hook(cause);
            }
        }
    }

    /// Start governing: writes hardware only in `balanced` or `max` on a
    /// supported Mac. Whether it governs.
    pub fn start(self: &Arc<Self>) -> bool {
        let mut st = self.lock();
        if st.lifecycle.started {
            return self.owns_fans();
        }
        st.lifecycle.started = true;
        st.lifecycle.restore_invoked = false;
        self.refresh_passive_locked(&mut st);
        if self.mode == OverdriveMode::Off {
            st.guard_state = GUARD_STATE_OFF;
            st.active_tier = ACTIVE_TIER_STOCK;
            return false;
        }
        if !self.supported {
            st.guard_state = GUARD_STATE_OFF;
            st.active_tier = ACTIVE_TIER_STOCK;
            self.emit(&format!(
                "[overdrive] requested mode={} running telemetry-only: {}",
                self.mode.as_str(),
                st.reason.as_deref().unwrap_or("None")
            ));
            return false;
        }
        self.reset_for_start_locked(&mut st);

        let now = (self.clock)();
        self.seed_verified_max_locked(&mut st, now);
        st.fan_hold.owns_marker_fan_lease = self.refresh_marker_fan_lease_locked(&mut st);

        let die_temp_c = st.die_temp_c;
        self.evaluate_locked(
            &mut st,
            &Reading {
                die_temp_c,
                now: Some(now),
                gpu_power_w: None,
                thermal_pressure: None,
            },
        );
        if st.guard_state == GUARD_STATE_OFF {
            // The first reading was missing (inside the sensor grace): hold
            // the fans while waiting for the next one.
            let initial = if Self::is_cltm_clamped(&st, &st.thermal_pressure) {
                GUARD_STATE_CLTM_CLAMPED
            } else {
                GUARD_STATE_ACTIVE
            };
            st.guard_state = initial;
            st.active_tier = self.tier_for_guard_state(initial);
            self.apply_controls_for_state_locked(&mut st, initial, Some(now));
        }

        self.spawn_poll_thread_locked(&mut st);
        self.emit_started();
        true
    }

    /// Python's `start` reset before the first evaluation: the guard off, no
    /// emergency or smoothing, cooling unverified, High Power Mode off and
    /// unpaused, pacing zeroed and claimed, no reason.
    fn reset_for_start_locked(&self, st: &mut GovState) {
        st.guard_state = GUARD_STATE_OFF;
        st.active_tier = ACTIVE_TIER_STOCK;
        st.emergency_cause = None;
        st.sensor_failure_since = None;
        st.sensor_valid_since = None;
        st.temp_ema_c = None;
        st.fan_hold.cooling_verified = false;
        st.high_power.active = false;
        st.high_power.paused_by_guard = false;
        self.set_pacing(0.0);
        st.pacing_rung = 0;
        st.manual_pacing_override = false;
        publish_active_pacing(self.id, 0.0, true);
        st.reason = None;
    }

    /// Python's `start` max-session seed: a max session that verified the
    /// fans moments ago seeds the re-assert timer, so start does not send a
    /// second max.
    fn seed_verified_max_locked(&self, st: &mut GovState, now: f64) {
        let verified_flag =
            (self.env)("MTPLX_MAX_ACTUAL_RAMP_VERIFIED").is_some_and(|flag| flag.trim() == "1");
        if self.mode == OverdriveMode::Max
            && verified_flag
            && st.fan_mode.as_deref() == Some("manual")
            && st
                .fan_rpm
                .is_some_and(|rpm| rpm >= Self::cooling_rpm_floor(st))
        {
            let raw = (self.env)("MTPLX_MAX_VERIFIED_AT").unwrap_or_default();
            let verified_age =
                py_float(raw.trim()).map_or(f64::INFINITY, |at| (self.wall_clock)() - at);
            if (0.0..self.fan_reassert_interval_s).contains(&verified_age) {
                st.last_fan_command = Some(FanTarget::Max);
                st.last_fan_applied_at = Some(now - verified_age);
                st.fan_hold.hw_mutated = true;
            }
        }
    }

    /// Python's `start` poll thread: spawned on a weak handle, recorded so
    /// `stop` can wake and join it.
    fn spawn_poll_thread_locked(self: &Arc<Self>, st: &mut GovState) {
        let control = Arc::new(PollControl::default());
        let weak = Arc::downgrade(self);
        let interval = Duration::from_secs_f64(self.poll_interval_s);
        let thread_control = Arc::clone(&control);
        let spawned = thread::Builder::new()
            .name("mtplx-overdrive-governor".to_owned())
            .spawn(move || poll_loop(&weak, &thread_control, interval));
        if let Ok(handle) = spawned {
            let id = handle.thread().id();
            st.lifecycle.polling = true;
            *self.poll.lock().unwrap_or_else(PoisonError::into_inner) = Some(PollThread {
                control,
                handle,
                id,
            });
        }
    }

    /// Python's `start` closing log line: the mode, chassis and P-state
    /// ladder.
    fn emit_started(&self) {
        let ladder =
            |value: Option<u32>| value.map_or_else(|| "None".to_owned(), |v| v.to_string());
        self.emit(&format!(
            "[overdrive] started mode={} chassis={} ladder={}/{}/{} MHz",
            self.mode.as_str(),
            self.chassis_class,
            ladder(self.pstates.floor_freq_mhz),
            ladder(self.pstates.mid_freq_mhz),
            ladder(self.pstates.max_freq_mhz),
        ));
    }

    fn should_preserve_fans_for_reload(
        &self,
        st: &GovState,
        preserve_max_fans: Option<bool>,
    ) -> bool {
        if self.thermal.has_external_fan_lock() {
            return true;
        }
        if let Some(preserve) = preserve_max_fans {
            return preserve;
        }
        if st.last_fan_command != Some(FanTarget::Max) || !self.marker_in_play() {
            return false;
        }
        marker::reload_handoff_remaining_at(&self.marker_target(), (self.wall_clock)()) > 0.0
    }

    /// Stop governing and give the fans and power mode back to Apple,
    /// unless a reload handoff (or `preserve_max_fans`) keeps max fans, or
    /// a replacement governor takes over (`mode_change` with
    /// `preserve_max_fans`).
    pub fn stop(&self, reason: &str, preserve_max_fans: Option<bool>) {
        self.lock().lifecycle.polling = false;
        let poll = self
            .poll
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(poll) = poll {
            let mut flags = poll.control.lock();
            flags.stop = true;
            poll.control.wake.notify_all();
            if poll.id == thread::current().id() {
                drop(flags);
            } else {
                let (flags, _) = poll
                    .control
                    .wake
                    .wait_timeout_while(flags, Duration::from_secs(2), |flags| !flags.done)
                    .unwrap_or_else(PoisonError::into_inner);
                let finished = flags.done;
                drop(flags);
                if finished {
                    let _ = poll.handle.join();
                }
            }
        }

        let mut st = self.lock();
        self.set_pacing(0.0);
        st.pacing_rung = 0;
        st.manual_pacing_override = false;
        release_active_pacing(self.id);
        let keep_fans = self.should_preserve_fans_for_reload(&st, preserve_max_fans);
        let handoff_to_replacement = reason == "mode_change" && preserve_max_fans == Some(true);
        if handoff_to_replacement {
            // The incoming governor owns the journal and the fans.
            self.emit(&format!(
                "[overdrive] preserving max fans and power mode across replacement handoff ({reason})"
            ));
        } else if st.fan_hold.hw_mutated
            || st
                .last_fan_command
                .is_some_and(|command| command != FanTarget::Auto)
        {
            if keep_fans {
                self.emit(&format!(
                    "[overdrive] preserving max fans across reload handoff ({reason})"
                ));
                self.execute_restore_locked(&mut st, reason, false, false, false);
            } else {
                self.execute_restore_locked(&mut st, reason, false, true, false);
            }
        } else {
            self.restore_power_mode_locked(&mut st, false);
        }
        if st.fan_hold.owns_marker_fan_lease {
            if !handoff_to_replacement {
                let _ = marker::clear_overdrive_fan_owner(
                    &self.marker_target(),
                    std::process::id(),
                    Some(&self.marker_owner_token),
                );
            }
            st.fan_hold.owns_marker_fan_lease = false;
        }
        st.fan_hold.cooling_verified = false;
        st.high_power.paused_by_guard = false;
        if st.guard_state != GUARD_STATE_EMERGENCY_RELEASED {
            st.guard_state = GUARD_STATE_OFF;
            st.active_tier = ACTIVE_TIER_STOCK;
        }
        st.lifecycle.started = false;
        if let Some(sampler) = &self.gpu_sampler {
            sampler.close();
        }
    }

    fn refresh_passive_powermode(&self) {
        if self.mode != OverdriveMode::Off || !self.darwin() {
            return;
        }
        self.power_mode.refresh_live_powermodes(false);
    }

    fn refresh_passive_locked(&self, st: &mut GovState) {
        let telemetry = self.safe_read_telemetry();
        st.die_temp_c = telemetry.die_temp_c;
        sync_dual_temp_fields(st, &telemetry);
        st.temp_sensor.clone_from(&telemetry.temp_sensor);
        st.fan_rpm = telemetry.fan_rpm;
        if telemetry.fan_count.is_some() {
            st.fan_count = telemetry.fan_count;
        }
        if telemetry.fan_min_rpm.is_some() {
            st.fan_min_rpm = telemetry.fan_min_rpm;
        }
        if telemetry.fan_max_rpm.is_some() {
            st.fan_max_rpm = telemetry.fan_max_rpm;
        }
        if telemetry.fan_mode.is_some() {
            st.fan_mode.clone_from(&telemetry.fan_mode);
        }
        if let Some(watts) = self.safe_read_gpu_power_w(Some(&telemetry)) {
            st.gpu_power_w = Some(watts);
        }
        if let Some(watts) = self.safe_read_package_power_w(Some(&telemetry)) {
            st.package_w = Some(watts);
        }
        st.thermal_pressure = self.safe_read_thermal_pressure();
        self.refresh_passive_powermode();
        if let Some(freq) = self.read_freq(st) {
            st.gpu_freq_mhz = Some(freq);
        }
        self.refresh_cltm_locked(st);
        st.last_telemetry_at = Some((self.clock)());
    }

    fn update_ema(&self, st: &mut GovState, raw_temp_c: f64) -> f64 {
        let ema = match st.temp_ema_c {
            None => raw_temp_c,
            Some(previous) => {
                let alpha = self.temp_ema_alpha;
                alpha * raw_temp_c + (1.0 - alpha) * previous
            }
        };
        st.temp_ema_c = Some(ema);
        ema
    }

    /// Advance the state machine by one reading; the guard state after it.
    pub fn evaluate_temperature(
        &self,
        die_temp_c: Option<f64>,
        now: Option<f64>,
        gpu_power_w: Option<f64>,
        thermal_pressure: Option<&str>,
    ) -> &'static str {
        let mut st = self.lock();
        self.evaluate_locked(
            &mut st,
            &Reading {
                die_temp_c,
                now,
                gpu_power_w,
                thermal_pressure,
            },
        )
    }

    fn sensor_timeout_reason(&self) -> String {
        format!(
            "Thermal sensor read failure exceeded {}s; restored Apple default thermal control.",
            py_g(self.sensor_failure_timeout_s)
        )
    }

    /// Python's `evaluate_temperature`, under the lock: the guard state after
    /// one reading.
    fn evaluate_locked(&self, st: &mut GovState, reading: &Reading<'_>) -> &'static str {
        let ts = reading.now.unwrap_or_else(|| (self.clock)());
        st.last_eval_ts = Some(ts);
        if self.mode == OverdriveMode::Off || !self.supported {
            st.guard_state = GUARD_STATE_OFF;
            st.active_tier = ACTIVE_TIER_STOCK;
            self.apply_auto_pacing_locked(st, None, None, "unavailable", GUARD_STATE_OFF);
            return st.guard_state;
        }
        let pressure = match reading.thermal_pressure {
            Some(pressure) => pressure.trim().to_lowercase(),
            None => self.safe_read_thermal_pressure(),
        };
        st.thermal_pressure.clone_from(&pressure);
        if let Some(watts) = valid_power(reading.gpu_power_w) {
            st.gpu_power_w = Some(watts);
        }
        let tick = Tick {
            ts,
            pressure: &pressure,
            power: st.gpu_power_w,
            valid_temp: reading
                .die_temp_c
                .filter(|temp| temp.is_finite() && (0.0..=150.0).contains(temp)),
            critical: CRITICAL_THERMAL_PRESSURE_LEVELS.contains(&pressure.as_str()),
        };

        if st.guard_state == GUARD_STATE_EMERGENCY_RELEASED {
            st.active_tier = ACTIVE_TIER_STOCK;
            let cause = st.emergency_cause;
            let settled = match cause {
                Some(CAUSE_CRITICAL_PRESSURE) => self.evaluate_pressure_release_locked(st, &tick),
                Some(CAUSE_SENSOR_FAILURE) => self.evaluate_sensor_release_locked(st, &tick),
                _ => Some(st.guard_state),
            };
            if let Some(state) = settled {
                return state;
            }
        }

        let Some(raw_temp) = tick.valid_temp else {
            return self.evaluate_missing_reading_locked(st, &tick);
        };

        st.die_temp_c = Some(raw_temp);
        st.sensor_failure_since = None;
        let smoothed = self.update_ema(st, raw_temp);
        let raw_prev_state = st.guard_state;

        if tick.critical {
            return self.enter_pressure_release_locked(
                st,
                &tick,
                raw_temp,
                smoothed,
                raw_prev_state,
            );
        }
        self.hold_overdrive_locked(st, &tick, raw_temp, smoothed, raw_prev_state)
    }

    /// Python's `evaluate_temperature` in a critical-pressure release: keep
    /// High Power Mode paused, hold max fans while the pressure stays
    /// critical, re-arm once it clears, and time out a missing sensor.
    /// `Some` guard state when the tick ends here; `None` re-enters active
    /// governance.
    fn evaluate_pressure_release_locked(
        &self,
        st: &mut GovState,
        tick: &Tick<'_>,
    ) -> Option<&'static str> {
        let Tick {
            ts,
            pressure,
            power,
            ..
        } = *tick;
        self.restore_power_mode_locked(st, true);
        if let Some(raw_temp) = tick.valid_temp {
            st.die_temp_c = Some(raw_temp);
            st.sensor_failure_since = None;
            self.update_ema(st, raw_temp);
            if tick.critical {
                let needs_reassert = st.last_fan_command != Some(FanTarget::Max)
                    || st
                        .last_fan_applied_at
                        .is_none_or(|applied| ts - applied >= self.fan_reassert_interval_s);
                if needs_reassert {
                    self.apply_fan_target_locked(st, FanTarget::Max, Some(ts), false);
                }
                let ema = st.temp_ema_c;
                self.apply_auto_pacing_locked(
                    st,
                    ema,
                    power,
                    pressure,
                    GUARD_STATE_EMERGENCY_RELEASED,
                );
                return Some(st.guard_state);
            }
            st.emergency_cause = None;
            st.lifecycle.restore_invoked = false;
            st.reason = None;
            self.emit(&format!(
                "[overdrive] critical thermal pressure cleared ({pressure}); \
                 re-entering active governance"
            ));
        } else if self.time_out_sensor_in_pressure_release_locked(st, tick) {
            return Some(st.guard_state);
        }
        if st.emergency_cause == Some(CAUSE_CRITICAL_PRESSURE) {
            let ema = st.temp_ema_c;
            self.apply_auto_pacing_locked(st, ema, power, pressure, GUARD_STATE_EMERGENCY_RELEASED);
            return Some(st.guard_state);
        }
        None
    }

    /// Python's `evaluate_temperature` sensor timer inside a critical-pressure
    /// release: start it on a missing reading, and past the timeout turn the
    /// release into a sensor failure and restore Apple's defaults. Whether it
    /// timed out.
    fn time_out_sensor_in_pressure_release_locked(
        &self,
        st: &mut GovState,
        tick: &Tick<'_>,
    ) -> bool {
        let Tick {
            ts,
            pressure,
            power,
            ..
        } = *tick;
        st.die_temp_c = None;
        match st.sensor_failure_since {
            None => st.sensor_failure_since = Some(ts),
            Some(since) if ts - since > self.sensor_failure_timeout_s => {
                st.emergency_cause = Some(CAUSE_SENSOR_FAILURE);
                st.temp_ema_c = None;
                st.sensor_valid_since = None;
                let reason = self.sensor_timeout_reason();
                self.emit(&format!("[overdrive] EMERGENCY SENSOR TIMEOUT: {reason}"));
                st.reason = Some(reason);
                st.lifecycle.restore_invoked = false;
                self.execute_restore_locked(st, CAUSE_SENSOR_FAILURE, true, true, true);
                Self::record_transition_locked(
                    st,
                    GUARD_STATE_EMERGENCY_RELEASED,
                    GUARD_STATE_EMERGENCY_RELEASED,
                    ts,
                    None,
                    CAUSE_SENSOR_FAILURE,
                    pressure,
                );
                self.apply_auto_pacing_locked(
                    st,
                    None,
                    power,
                    pressure,
                    GUARD_STATE_EMERGENCY_RELEASED,
                );
                return true;
            }
            Some(_) => {}
        }
        false
    }

    /// Python's `evaluate_temperature` in a sensor-failure release: pace as
    /// released, and re-arm only after valid readings for the whole recovery
    /// hold. `Some` guard state when the tick ends here; `None` re-enters
    /// closed-loop control.
    fn evaluate_sensor_release_locked(
        &self,
        st: &mut GovState,
        tick: &Tick<'_>,
    ) -> Option<&'static str> {
        let Tick {
            ts,
            pressure,
            power,
            ..
        } = *tick;
        self.apply_auto_pacing_locked(st, None, power, pressure, GUARD_STATE_EMERGENCY_RELEASED);
        let Some(raw_temp) = tick.valid_temp else {
            st.die_temp_c = None;
            st.sensor_valid_since = None;
            return Some(st.guard_state);
        };
        st.die_temp_c = Some(raw_temp);
        let Some(since) = st.sensor_valid_since else {
            st.sensor_valid_since = Some(ts);
            return Some(st.guard_state);
        };
        if ts - since < self.sensor_recovery_hold_s {
            return Some(st.guard_state);
        }
        // Valid readings for the whole hold: re-arm.
        st.emergency_cause = None;
        st.sensor_valid_since = None;
        st.sensor_failure_since = None;
        st.lifecycle.restore_invoked = false;
        st.temp_ema_c = None;
        st.reason = None;
        self.emit(&format!(
            "[overdrive] sensor recovered after {}s; re-entering closed-loop control \
             (raw={raw_temp:.1} C)",
            py_g(self.sensor_recovery_hold_s)
        ));
        None
    }

    /// Python's `evaluate_temperature` on a missing reading: start the
    /// fail-safe timer, and past the timeout release to Apple's defaults.
    fn evaluate_missing_reading_locked(&self, st: &mut GovState, tick: &Tick<'_>) -> &'static str {
        let Tick {
            ts,
            pressure,
            power,
            ..
        } = *tick;
        st.die_temp_c = None;
        match st.sensor_failure_since {
            None => {
                st.sensor_failure_since = Some(ts);
                self.emit("[overdrive] thermal sensor read missing; starting fail-safe timer");
            }
            Some(since) if ts - since > self.sensor_failure_timeout_s => {
                let prev = st.guard_state;
                st.guard_state = GUARD_STATE_EMERGENCY_RELEASED;
                st.active_tier = ACTIVE_TIER_STOCK;
                st.emergency_cause = Some(CAUSE_SENSOR_FAILURE);
                st.sensor_valid_since = None;
                st.temp_ema_c = None;
                let reason = self.sensor_timeout_reason();
                self.emit(&format!("[overdrive] EMERGENCY RELEASE: {reason}"));
                st.reason = Some(reason);
                self.execute_restore_locked(st, CAUSE_SENSOR_FAILURE, true, true, true);
                Self::record_transition_locked(
                    st,
                    prev,
                    GUARD_STATE_EMERGENCY_RELEASED,
                    ts,
                    None,
                    CAUSE_SENSOR_FAILURE,
                    pressure,
                );
                self.apply_auto_pacing_locked(
                    st,
                    None,
                    power,
                    pressure,
                    GUARD_STATE_EMERGENCY_RELEASED,
                );
            }
            Some(_) => {}
        }
        st.guard_state
    }

    /// Python's `evaluate_temperature` on critical pressure: release to
    /// Apple's throttling with the fans held at max.
    fn enter_pressure_release_locked(
        &self,
        st: &mut GovState,
        tick: &Tick<'_>,
        raw_temp: f64,
        smoothed: f64,
        raw_prev_state: &str,
    ) -> &'static str {
        let Tick {
            ts,
            pressure,
            power,
            ..
        } = *tick;
        // Keep the fans at max; release High Power Mode only if MTPLX
        // changed it.
        st.guard_state = GUARD_STATE_EMERGENCY_RELEASED;
        st.active_tier = ACTIVE_TIER_STOCK;
        st.emergency_cause = Some(CAUSE_CRITICAL_PRESSURE);
        self.apply_fan_target_locked(st, FanTarget::Max, Some(ts), false);
        self.execute_restore_locked(st, CAUSE_CRITICAL_PRESSURE, true, false, true);
        let reason = if st.high_power.paused_by_guard {
            format!(
                "Critical thermal pressure ({pressure}); High Power Mode paused, fans holding max."
            )
        } else {
            format!(
                "Critical thermal pressure ({pressure}); macOS throttling active, fans holding max."
            )
        };
        self.emit(&format!("[overdrive] EMERGENCY RELEASE: {reason}"));
        st.reason = Some(reason);
        Self::record_transition_locked(
            st,
            raw_prev_state,
            GUARD_STATE_EMERGENCY_RELEASED,
            ts,
            Some(raw_temp),
            CAUSE_CRITICAL_PRESSURE,
            pressure,
        );
        self.apply_auto_pacing_locked(
            st,
            Some(smoothed),
            power,
            pressure,
            GUARD_STATE_EMERGENCY_RELEASED,
        );
        st.guard_state
    }

    /// Python's `evaluate_temperature` hold: active Overdrive whatever the
    /// temperature, with the controls applied on a transition and kept up
    /// in a steady state.
    fn hold_overdrive_locked(
        &self,
        st: &mut GovState,
        tick: &Tick<'_>,
        raw_temp: f64,
        smoothed: f64,
        raw_prev_state: &str,
    ) -> &'static str {
        let Tick {
            ts,
            pressure,
            power,
            ..
        } = *tick;
        // Otherwise hold Overdrive whatever the temperature, telling Apple's
        // CLTM clamping apart from the plain active state.
        let next_state = if Self::is_cltm_clamped(st, pressure) {
            GUARD_STATE_CLTM_CLAMPED
        } else {
            GUARD_STATE_ACTIVE
        };
        st.guard_state = next_state;
        st.active_tier = self.tier_for_guard_state(next_state);
        if next_state == raw_prev_state {
            self.keep_controls_locked(st, next_state, ts);
        } else {
            self.emit(&format!(
                "[overdrive] thermal guard transition {raw_prev_state} -> {next_state} \
                 (ema={smoothed:.1} C, raw={raw_temp:.1} C, pressure={pressure}, active_tier={})",
                st.active_tier
            ));
            self.apply_controls_for_state_locked(st, next_state, Some(ts));
            let cause = if raw_prev_state == GUARD_STATE_EMERGENCY_RELEASED {
                "emergency_auto_recovery"
            } else if next_state == GUARD_STATE_CLTM_CLAMPED {
                "apple_cltm_clamped"
            } else if raw_prev_state == GUARD_STATE_CLTM_CLAMPED {
                "apple_cltm_cleared"
            } else {
                "overdrive_engaged"
            };
            Self::record_transition_locked(
                st,
                raw_prev_state,
                next_state,
                ts,
                Some(raw_temp),
                cause,
                pressure,
            );
        }
        self.apply_auto_pacing_locked(st, Some(smoothed), power, pressure, next_state);
        st.guard_state
    }

    /// Python's `evaluate_temperature` steady state: apply the controls when
    /// the fans are unheld, or in `max` without verified cooling or when due;
    /// else re-send the held fan command once the re-assert interval passes.
    fn keep_controls_locked(&self, st: &mut GovState, guard_state: &str, ts: f64) {
        let due = st
            .last_fan_applied_at
            .is_some_and(|applied| ts - applied >= self.fan_reassert_interval_s);
        let unheld = st
            .last_fan_command
            .is_none_or(|command| command == FanTarget::Auto);
        let max_needs_controls = self.mode == OverdriveMode::Max
            && (!st.fan_hold.cooling_verified
                || st
                    .fan_rpm
                    .is_none_or(|rpm| rpm < Self::cooling_rpm_floor(st))
                || due);
        if unheld || max_needs_controls {
            self.apply_controls_for_state_locked(st, guard_state, Some(ts));
        } else if due && let Some(command) = st.last_fan_command {
            self.apply_fan_target_locked(st, command, Some(ts), false);
        }
    }

    /// A cached thermal and clock snapshot for request receipts; never
    /// spawns. Without a poll thread it takes a fresh `IOReport` sample.
    #[must_use]
    pub fn cached_telemetry_snapshot(&self) -> Value {
        let mut st = self.lock();
        if !st.lifecycle.polling
            && self.gpu_sampler.is_some()
            && let Some(freq) = self.sample_gpu_freq_nonblocking(&mut st)
        {
            st.gpu_freq_mhz = Some(freq);
        }
        json!({
            "gpu_temp_avg_c": rounded(st.gpu_temp_avg_c, 1),
            "soc_hotspot_temp_c": rounded(st.soc_hotspot_temp_c, 1),
            "soc_hotspot_sensor": st.soc_hotspot_sensor,
            "gpu_freq_mhz": st.gpu_freq_mhz,
            "gpu_power_w": rounded(st.gpu_power_w, 2),
            "gpu_cltm_clamped_pct": rounded(st.gpu_cltm_clamped_pct, 1),
            "powermode": self.power_mode.live_powermode(),
        })
    }

    /// Read the sensors and GPU clock and run one tick; the health payload
    /// after it.
    pub fn poll_once(&self, now: Option<f64>) -> Value {
        let ts = now.unwrap_or_else(|| (self.clock)());
        let mut st = self.lock();
        self.refresh_passive_locked(&mut st);
        if self.owns_fans() {
            let die_temp_c = st.die_temp_c;
            let gpu_power_w = st.gpu_power_w;
            let pressure = st.thermal_pressure.clone();
            self.evaluate_locked(
                &mut st,
                &Reading {
                    die_temp_c,
                    now: Some(ts),
                    gpu_power_w,
                    thermal_pressure: Some(&pressure),
                },
            );
        }
        self.health_locked(&mut st, false)
    }

    /// The `/health` `overdrive` payload. Without a poll thread, a reading
    /// older than [`PASSIVE_TELEMETRY_TTL_S`] is refreshed first.
    #[must_use]
    pub fn health_payload(&self, refresh_if_stale: bool) -> Value {
        let mut st = self.lock();
        self.health_locked(&mut st, refresh_if_stale)
    }

    /// Python's `health_payload`, under the lock, key for key.
    fn health_locked(&self, st: &mut GovState, refresh_if_stale: bool) -> Value {
        let now = (self.clock)();
        if refresh_if_stale && !st.lifecycle.polling {
            self.refresh_stale_passive_locked(st, now);
        }
        let mut payload = self.health_reading_keys(st);
        self.put_health_guard_keys(&mut payload, st, now);
        Value::Object(payload)
    }

    /// Python's `health_payload` staleness check: refresh a passive reading
    /// older than the TTL, or one still missing the GPU clock a sampler can
    /// give.
    fn refresh_stale_passive_locked(&self, st: &mut GovState, now: f64) {
        let stale = match st.last_telemetry_at {
            None => true,
            Some(at) => {
                now - at >= PASSIVE_TELEMETRY_TTL_S
                    || (st.gpu_freq_mhz.is_none() && self.gpu_sampler.is_some() && now - at >= 0.05)
            }
        };
        if stale {
            self.refresh_passive_locked(st);
        }
    }

    /// Python's `health_payload` reading keys, `mode` through `fan_mode`.
    fn health_reading_keys(&self, st: &GovState) -> Map<String, Value> {
        let gpu_temp = rounded(st.gpu_temp_avg_c, 1);
        let gpu_w = rounded(st.gpu_power_w, 2);
        let mut payload = Map::new();
        let mut put = |key: &str, value: Value| {
            payload.insert(key.to_owned(), value);
        };
        put("mode", json!(self.mode.as_str()));
        put("active_tier", json!(st.active_tier));
        put("gpu_freq_mhz", json!(st.gpu_freq_mhz));
        put("max_freq_mhz", json!(self.pstates.max_freq_mhz));
        put("mid_freq_mhz", json!(self.pstates.mid_freq_mhz));
        put("floor_freq_mhz", json!(self.pstates.floor_freq_mhz));
        put(
            "cltm_floor_freq_mhz",
            json!(self.pstates.resolved_cltm_floor_freq_mhz()),
        );
        put("min_freq_mhz", json!(self.pstates.resolved_min_freq_mhz()));
        put("die_temp_c", rounded(st.die_temp_c, 1));
        put("die_temp_ema_c", rounded(st.temp_ema_c, 1));
        put("gpu_temp_avg_c", gpu_temp.clone());
        put("gpu_die_c", gpu_temp);
        put("soc_hotspot_temp_c", rounded(st.soc_hotspot_temp_c, 1));
        put("soc_hotspot_sensor", json!(st.soc_hotspot_sensor));
        put("tcmb_c", rounded(st.tcmb_c, 1));
        put("temp_sensor", json!(st.temp_sensor));
        put(
            "gpu_active_residency_pct",
            rounded(st.gpu_active_ratio.map(|ratio| ratio * 100.0), 1),
        );
        put("gpu_power_w", gpu_w.clone());
        put("gpu_w", gpu_w);
        put("package_w", rounded(st.package_w, 2));
        put("gpu_cltm_clamped_pct", rounded(st.gpu_cltm_clamped_pct, 1));
        put("gpu_cltm_pstate", json!(st.gpu_cltm_pstate));
        put("fan_rpm", json!(st.fan_rpm));
        put("fan_max_rpm", json!(st.fan_max_rpm));
        put("fan_mode", json!(st.fan_mode));
        payload
    }

    /// Python's `health_payload` guard, power and pacing keys,
    /// `fans_pinned_max` through `pacing_engaged_count`.
    fn put_health_guard_keys(&self, payload: &mut Map<String, Value>, st: &GovState, now: f64) {
        let fans_pinned_max = Self::fans_pinned_max(st);
        let (guard_level, guard_status_label) = self.guard_level_and_label(st, fans_pinned_max);
        let reassert_age_s = st
            .last_fan_applied_at
            .map(|applied| py_max(0.0, now - applied));
        let active_pm = self.power_mode.active_live_powermode();
        let live_ac_pm = self.power_mode.live_powermode();
        let live_pm = active_pm.or(live_ac_pm);
        let hp_supported = if !self.darwin()
            || self.chassis_class == CHASSIS_MACBOOK_AIR
            || st.fan_count == Some(0)
        {
            false
        } else {
            self.power_mode.supports_high_power_mode()
        };
        let high_power_live = (st.high_power.active
            && matches!(
                st.guard_state,
                GUARD_STATE_ACTIVE | GUARD_STATE_CLTM_CLAMPED
            ))
            || (live_pm == Some(2) && !st.high_power.paused_by_guard);
        let mut put = |key: &str, value: Value| {
            payload.insert(key.to_owned(), value);
        };
        put("fans_pinned_max", json!(fans_pinned_max));
        put("last_fan_reassert_age_s", rounded(reassert_age_s, 1));
        put("thermal_guard_state", json!(st.guard_state));
        put("guard_level", json!(guard_level));
        put("guard_status_label", json!(guard_status_label));
        put("emergency_cause", json!(st.emergency_cause));
        put(
            "recovery_countdown_s",
            json!(self.recovery_countdown(st, now)),
        );
        put("thermal_pressure", json!(st.thermal_pressure));
        put("live_powermode", json!(live_pm));
        put("live_ac_powermode", json!(live_ac_pm));
        put(
            "live_battery_powermode",
            json!(self.power_mode.live_battery_powermode()),
        );
        put("power_source", json!(self.power_mode.live_power_source()));
        put("high_power_mode_supported", json!(hp_supported));
        put(
            "powermode_paused_by_guard",
            json!(st.high_power.paused_by_guard),
        );
        put(
            "thermal_throttling_source",
            json!(Self::thermal_throttling_source(st)),
        );
        put("high_power_mode_active", json!(high_power_live));
        put("clock_control", json!(CLOCK_CONTROL_READ_ONLY));
        put("control_mode", json!(self.control_mode));
        put("chassis_class", json!(self.chassis_class));
        put("supported", json!(self.supported));
        put("reason", json!(st.reason));
        put(
            "last_transition",
            st.last_transition
                .clone()
                .map_or(Value::Null, Value::Object),
        );
        put("transition_count", json!(st.transition_count));
        put("pacing_enabled", json!(self.pacing_enabled));
        put(
            "pacing_delay_ms",
            json!(py_round(self.pacing_delay_ms(), 3)),
        );
        put("pacing_engaged_count", json!(st.pacing_engaged_count));
    }
}

/// Python's `_sync_dual_temp_fields_locked`.
fn sync_dual_temp_fields(st: &mut GovState, telemetry: &ThermalTelemetry) {
    st.gpu_temp_avg_c = telemetry.gpu_temp_avg_c;
    if telemetry.soc_hotspot_temp_c.is_some() {
        st.soc_hotspot_temp_c = telemetry.soc_hotspot_temp_c;
        st.soc_hotspot_sensor
            .clone_from(&telemetry.soc_hotspot_sensor);
    } else if telemetry.tcmb_c.is_some() {
        st.soc_hotspot_temp_c = telemetry.tcmb_c;
        st.soc_hotspot_sensor = Some("TCMb".to_owned());
    } else if telemetry.temp_sensor.as_deref() == Some("TCMb") && telemetry.die_temp_c.is_some() {
        st.soc_hotspot_temp_c = telemetry.die_temp_c;
        st.soc_hotspot_sensor = Some("TCMb".to_owned());
    } else {
        st.soc_hotspot_temp_c = telemetry.soc_hotspot_temp_c;
        st.soc_hotspot_sensor
            .clone_from(&telemetry.soc_hotspot_sensor);
    }
    st.tcmb_c = if telemetry.tcmb_c.is_some() {
        telemetry.tcmb_c
    } else if st.soc_hotspot_sensor.as_deref() == Some("TCMb") && st.soc_hotspot_temp_c.is_some() {
        st.soc_hotspot_temp_c
    } else {
        None
    };
}

/// The poll thread: wait a period (or a stop), then tick, until stopped or
/// the governor is gone.
fn poll_loop(governor: &Weak<OverdriveGovernor>, control: &PollControl, interval: Duration) {
    loop {
        {
            let flags = control.lock();
            let (flags, _) = control
                .wake
                .wait_timeout_while(flags, interval, |flags| !flags.stop)
                .unwrap_or_else(PoisonError::into_inner);
            if flags.stop {
                break;
            }
        }
        let Some(governor) = governor.upgrade() else {
            break;
        };
        let _ = governor.poll_once(None);
    }
    control.lock().done = true;
    control.wake.notify_all();
}

/// The process-wide `off` governor behind [`passive_health_payload`].
static PASSIVE_GOVERNOR: OnceLock<Arc<OverdriveGovernor>> = OnceLock::new();

/// Python's `passive_health_payload`: the `/health` `overdrive` object with
/// no governor running, from one process-wide `off` governor, with `mode`
/// standing in for its own when it is not `off`.
///
/// Python's docstring promises no side effects, but its passive governor's
/// default `PowerModeController` recovers an orphaned `pmset` journal when
/// built. This one keeps the promise: its controller does not recover. The
/// server's own governor, built at startup, still does.
#[must_use]
pub fn passive_health_payload(thermal: &Arc<Thermal>, mode: OverdriveMode) -> Value {
    let governor = PASSIVE_GOVERNOR.get_or_init(|| {
        let power_mode = PowerModeController::new(
            Arc::new(thermal.config().clone()),
            PowerModeOptions {
                recover_on_init: false,
                ..PowerModeOptions::default()
            },
        );
        Arc::new(OverdriveGovernor::new(
            OverdriveMode::Off,
            Arc::clone(thermal),
            GovernorOptions {
                power_mode: Some(Arc::new(power_mode)),
                ..GovernorOptions::default()
            },
        ))
    });
    let mut payload = governor.health_payload(true);
    if mode != OverdriveMode::Off
        && let Value::Object(map) = &mut payload
    {
        map.insert("mode".to_owned(), json!(mode.as_str()));
    }
    payload
}

/// The readers Python builds when none is injected.
mod defaults {
    use super::{OverdriveGovernor, OverdriveMode, ThermalTelemetry};
    use crate::machine::{ChassisHints, default_fan_controller_available, detect_chassis_class};

    /// Python's `read_thermal_telemetry` default: only the unprivileged
    /// `AppleSMC` and `IOHID` reads in `off`, so `/health` never spawns
    /// `thermalforge`.
    pub(super) fn telemetry(governor: &OverdriveGovernor) -> ThermalTelemetry {
        crate::telemetry::read_thermal_telemetry(
            &governor.thermal,
            governor.mode != OverdriveMode::Off,
        )
    }

    /// Python's `_read_cached_thermal_pressure`: the process sampler's level.
    pub(super) fn thermal_pressure() -> String {
        crate::thermal_pressure::current_level()
    }

    /// Python's `detect_chassis_class(platform=..., fan_count=...,
    /// allow_subprocess=mode != off)`.
    pub(super) fn chassis_class(governor: &OverdriveGovernor, fan_count: Option<i64>) -> String {
        detect_chassis_class(
            &governor.thermal,
            &ChassisHints {
                platform: Some(governor.platform.clone()),
                fan_count,
                allow_subprocess: governor.mode != OverdriveMode::Off,
                ..ChassisHints::default()
            },
        )
        .to_owned()
    }

    /// Python's `_default_fan_controller_available(allow_subprocess=mode !=
    /// off)`.
    pub(super) fn fan_controller_available(governor: &OverdriveGovernor) -> bool {
        default_fan_controller_available(&governor.thermal, governor.mode != OverdriveMode::Off)
    }
}

/// Python's `IOReportGPUSampler`, as the governor samples it.
impl GpuSampler for crate::gpu::IoReportGpuSampler {
    /// Python reads `available` eagerly so the first `/health` poll has a
    /// real residency window.
    fn prime(&self) {
        let _ = self.available();
    }

    fn sample_since_last(&self, pstates: &GpuPStateTable) -> (Option<i64>, Option<f64>) {
        let (freq, active) = Self::sample_since_last(self, Some(pstates));
        (freq.map(i64::from), active)
    }

    fn sample_cltm_since_last(&self) -> (Option<f64>, Option<String>) {
        Self::sample_cltm_since_last(self)
    }

    fn close(&self) {
        Self::close(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_round_and_format_as_python() {
        for (value, digits, expected) in [
            (0.125, 2, 0.12),
            (0.375, 2, 0.38),
            (2.5, 0, 2.0),
            (2.675, 2, 2.67),
            (85.25, 1, 85.2),
            (-1.25, 1, -1.2),
        ] {
            assert!(
                (py_round(value, digits) - expected).abs() < f64::EPSILON,
                "round({value}, {digits})"
            );
        }
        for (value, expected) in [
            (10.0, "10"),
            (2.5, "2.5"),
            (0.1, "0.1"),
            (1_234_567.0, "1.23457e+06"),
            (0.000_01, "1e-05"),
            (100_000.0, "100000"),
            (0.0, "0"),
        ] {
            assert_eq!(py_g(value), expected, "{value}");
        }
        assert_eq!(format!("{:.1}", 0.25), "0.2");
    }

    #[test]
    fn modes_resolve_as_python() {
        let no_env = |_: &str| None;
        assert_eq!(OverdriveMode::normalize(Some(" MAX ")), OverdriveMode::Max);
        assert_eq!(OverdriveMode::normalize(Some("turbo")), OverdriveMode::Off);
        assert_eq!(
            OverdriveMode::parse_strict(Some("turbo")),
            Err(
                "Unsupported overdrive mode 'turbo'; expected one of: off, balanced, max"
                    .to_owned()
            )
        );
        assert_eq!(
            resolve_overdrive_mode(None, &no_env, true, Some("overdrive")),
            Ok(OverdriveMode::Max)
        );
        assert_eq!(
            resolve_overdrive_mode(Some(" "), &no_env, true, Some("od")),
            Ok(OverdriveMode::Max)
        );
        let env = |key: &str| (key == OVERDRIVE_MODE_ENV).then(|| "balanced".to_owned());
        assert_eq!(
            resolve_overdrive_mode(None, &env, true, Some("max")),
            Ok(OverdriveMode::Balanced)
        );
        assert_eq!(
            resolve_overdrive_mode(Some("off"), &env, true, Some("overdrive")),
            Ok(OverdriveMode::Off)
        );
    }
}
