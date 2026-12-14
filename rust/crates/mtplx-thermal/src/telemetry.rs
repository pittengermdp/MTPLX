//! Die temperature and fan telemetry for the Overdrive governor, the port of
//! Python's `ThermalTelemetry` (`mtplx/overdrive.py`).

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
