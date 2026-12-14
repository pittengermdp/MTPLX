//! Contract test: the Rust `OverdriveGovernor` and `PowerModeController`
//! against what Python's recorded over the same fake hardware.
//!
//! `rust/tools/contract/governor/record.py` drives Python's governor through
//! each scenario's steps with every reader, the fan writer, the clocks and
//! every `pmset` command answered from the scenario's state, and records
//! each step's answer, fan commands, `pmset` commands, log lines, restore
//! hooks and the process-wide pacing delay, then the audit log. This test
//! replays the same steps against the Rust port over the same fakes and
//! compares every one. Nothing here spawns a program or touches the real
//! home: `pmset` is answered in-process and `HOME` is a temporary directory.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use mtplx_thermal::overdrive::{FanSetter, GovernorHook};
use mtplx_thermal::power_mode::PmsetRunner;
use mtplx_thermal::{
    Config, FanTarget, GovernorOptions, GpuPState, GpuPStateTable, GpuSampler, OverdriveGovernor,
    OverdriveMode, PowerModeController, PowerModeOptions, Thermal, ThermalTelemetry,
    active_pacing_delay_ms, marker,
};
use serde_json::{Map, Value, json};

const WALL: f64 = 1_800_000_000.0;
const CLOCK_START: f64 = 1000.0;
const PID_KEYS: [&str; 4] = ["pid", "armed_by_pid", "owner_pid", "overdrive_owner_pid"];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/contract/governor/fixtures")
}

/// A shared, mutable value.
type Shared<T> = Arc<Mutex<T>>;

fn lock<T>(shared: &Shared<T>) -> std::sync::MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A JSON number, or `NaN`/`inf` from their recorded names.
fn number(value: &Value) -> Option<f64> {
    match value {
        Value::String(text) if text == "nan" => Some(f64::NAN),
        Value::String(text) if text == "inf" => Some(f64::INFINITY),
        other => other.as_f64(),
    }
}

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

fn telemetry_from(value: &Value) -> ThermalTelemetry {
    ThermalTelemetry {
        die_temp_c: number(&value["die_temp_c"]),
        fan_rpm: value["fan_rpm"].as_i64(),
        fan_count: value["fan_count"].as_i64(),
        fan_min_rpm: value["fan_min_rpm"].as_i64(),
        fan_max_rpm: value["fan_max_rpm"].as_i64(),
        fan_mode: text(&value["fan_mode"]),
        temp_sensor: text(&value["temp_sensor"]),
        source: text(&value["source"]).unwrap_or_default(),
        gpu_temp_avg_c: number(&value["gpu_temp_avg_c"]),
        gpu_power_w: number(&value["gpu_power_w"]),
        soc_hotspot_temp_c: number(&value["soc_hotspot_temp_c"]),
        soc_hotspot_sensor: text(&value["soc_hotspot_sensor"]),
        tcmb_c: number(&value["tcmb_c"]),
        package_w: number(&value["package_w"]),
    }
}

fn pstates_from(value: &Value) -> GpuPStateTable {
    if value.is_null() {
        return GpuPStateTable::empty();
    }
    let u32_of = |value: &Value| value.as_u64().and_then(|n| u32::try_from(n).ok());
    GpuPStateTable {
        pstates: value["pstates"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|row| GpuPState {
                index: u32_of(&row[0]).unwrap_or_default(),
                freq_mhz: u32_of(&row[1]).unwrap_or_default(),
                voltage_mv: u32_of(&row[2]).unwrap_or_default(),
            })
            .collect(),
        floor_freq_mhz: u32_of(&value["floor_freq_mhz"]),
        mid_freq_mhz: u32_of(&value["mid_freq_mhz"]),
        max_freq_mhz: u32_of(&value["max_freq_mhz"]),
        source_property: text(&value["source_property"]),
        min_freq_mhz: u32_of(&value["min_freq_mhz"]),
        cltm_floor_freq_mhz: u32_of(&value["cltm_floor_freq_mhz"]),
    }
}

/// Python's `FakePmset`: `pmset` reads and `sudo -n pmset` writes answered
/// from the hardware state.
fn pmset_runner(hw: &Shared<Value>, calls: &Shared<Vec<Value>>) -> PmsetRunner {
    let hw = Arc::clone(hw);
    let calls = Arc::clone(calls);
    Arc::new(move |argv: &[String], _timeout: Duration| {
        let receipt =
            |rc: i64, stdout: String| json!({"returncode": rc, "stdout": stdout, "stderr": ""});
        let mut state = lock(&hw);
        let pm = &mut state["pmset"];
        let args: Vec<&str> = argv.iter().map(String::as_str).collect();
        lock(&calls).push(json!(argv));
        match args.as_slice() {
            ["sudo", "-n", "/usr/bin/pmset", flag, "powermode", target] => {
                let battery = *flag == "-b";
                let ok = pm[if battery {
                    "battery_write_ok"
                } else {
                    "write_ok"
                }]
                .as_bool()
                .unwrap_or(true);
                if ok {
                    pm[if battery { "battery" } else { "ac" }] =
                        json!(target.parse::<i64>().unwrap_or_default());
                }
                receipt(i64::from(!ok), String::new())
            }
            ["/usr/bin/pmset", "-g", "cap"] => {
                let out = if pm["cap"].as_bool().unwrap_or(false) {
                    "Capabilities for AC Power:\n displaysleep\n highpowermode\n"
                } else {
                    "Capabilities for AC Power:\n displaysleep\n"
                };
                receipt(0, out.to_owned())
            }
            ["/usr/bin/pmset", "-g", "custom"] => {
                if !pm["custom_ok"].as_bool().unwrap_or(true) {
                    return receipt(1, String::new());
                }
                let mode = |key: &str| match &pm[key] {
                    Value::Null => "None".to_owned(),
                    other => other.to_string(),
                };
                receipt(
                    0,
                    format!(
                        "Battery Power:\n lowpowermode         0\n powermode            {}\n\
                         AC Power:\n sleep                1\n powermode            {}\n",
                        mode("battery"),
                        mode("ac")
                    ),
                )
            }
            _ => panic!("unexpected command {argv:?}"),
        }
    })
}

/// Python's `FakeSampler`.
struct FakeSampler(Shared<Value>);

impl GpuSampler for FakeSampler {
    fn sample_since_last(&self, _pstates: &GpuPStateTable) -> (Option<i64>, Option<f64>) {
        let hw = lock(&self.0);
        (
            hw["sampler"]["freq"].as_i64(),
            number(&hw["sampler"]["ratio"]),
        )
    }

    fn sample_cltm_since_last(&self) -> (Option<f64>, Option<String>) {
        let hw = lock(&self.0);
        (
            number(&hw["sampler"]["cltm"][0]),
            text(&hw["sampler"]["cltm"][1]),
        )
    }
}

/// The recorder's journal seed: a `backup` record (with `$SELF_PID` as this
/// process) or raw `backup_text`, written before the controller is built.
fn seed_backup(backup: &Path, options: &Value) {
    if let Some(record) = options.get("backup") {
        let mut record = record.clone();
        for value in record
            .as_object_mut()
            .into_iter()
            .flat_map(|map| map.values_mut())
        {
            if value == "$SELF_PID" {
                *value = json!(std::process::id());
            }
        }
        fs::create_dir_all(backup.parent().expect("parent")).expect("mkdir");
        fs::write(backup, record.to_string()).expect("backup");
    }
    if let Some(raw) = options["backup_text"].as_str() {
        fs::create_dir_all(backup.parent().expect("parent")).expect("mkdir");
        fs::write(backup, raw).expect("backup");
    }
}

/// The fake hardware, the test clock, and what the fakes record.
struct Fakes {
    hw: Shared<Value>,
    now: Shared<f64>,
    fans: Shared<Vec<Value>>,
    pmset: Shared<Vec<Value>>,
    logs: Shared<Vec<Value>>,
    restores: Shared<Vec<Value>>,
}

impl Fakes {
    /// The recorder's fakes over a scenario's starting hardware.
    fn new(hw: &Value) -> Self {
        Self {
            hw: Arc::new(Mutex::new(hw.clone())),
            now: Arc::new(Mutex::new(CLOCK_START)),
            fans: Arc::default(),
            pmset: Arc::default(),
            logs: Arc::default(),
            restores: Arc::default(),
        }
    }

    /// A log sink that records each line.
    fn log_sink(&self) -> GovernorHook {
        let logs = Arc::clone(&self.logs);
        Arc::new(move |line: &str| lock(&logs).push(json!(line)))
    }

    /// The recorder's `PowerModeController`: `pmset` and the `IOKit` reads
    /// answered from the fake hardware, the journal at `backup`.
    fn power_controller(
        &self,
        config: Config,
        backup: PathBuf,
        manage_battery: bool,
        log: GovernorHook,
    ) -> Arc<PowerModeController> {
        let iokit_hw = Arc::clone(&self.hw);
        let source_hw = Arc::clone(&self.hw);
        Arc::new(PowerModeController::new(
            Arc::new(config),
            PowerModeOptions {
                log: Some(log),
                backup_path: Some(backup),
                recover_on_init: true,
                manage_battery,
                iokit_powermodes: Some(Arc::new(move || {
                    let hw = lock(&iokit_hw);
                    (
                        hw["pmset"]["iokit"][0].as_i64(),
                        hw["pmset"]["iokit"][1].as_i64(),
                    )
                })),
                power_source: Some(Arc::new(move || text(&lock(&source_hw)["pmset"]["source"]))),
                runner: Some(pmset_runner(&self.hw, &self.pmset)),
                ..PowerModeOptions::default()
            },
        ))
    }

    /// The recorder's fan writer: records each command and answers from
    /// the hardware's `fan_ok` (or `auto_ok`).
    fn fan_setter(&self) -> FanSetter {
        let hw = Arc::clone(&self.hw);
        let fans = Arc::clone(&self.fans);
        Arc::new(move |target: FanTarget| {
            let (name, key) = match target {
                FanTarget::Max => (json!("max"), "fan_ok"),
                FanTarget::Auto => (json!("auto"), "auto_ok"),
                FanTarget::Rpm(rpm) => (json!(rpm), "fan_ok"),
            };
            lock(&fans).push(name);
            lock(&hw)[key].as_bool().unwrap_or(false)
        })
    }

    /// The recorder's governor keywords: every reader, the fan writer, the
    /// clocks, the GPU clock source and the pacing knobs, over the fakes.
    fn governor_options(
        &self,
        options: &Value,
        power: Arc<PowerModeController>,
        log: GovernorHook,
    ) -> GovernorOptions {
        let reader = |key: &'static str| {
            let hw = Arc::clone(&self.hw);
            Arc::new(move || number(&lock(&hw)[key])) as Arc<dyn Fn() -> Option<f64> + Send + Sync>
        };
        let mut opts = GovernorOptions {
            pstates: Some(pstates_from(&options["pstates"])),
            chassis_class: Some(
                options["chassis_class"]
                    .as_str()
                    .unwrap_or("macbook_pro")
                    .to_owned(),
            ),
            fan_controller_available: Some(
                options["fan_controller_available"]
                    .as_bool()
                    .unwrap_or(false),
            ),
            telemetry_reader: Some({
                let hw = Arc::clone(&self.hw);
                Arc::new(move || telemetry_from(&lock(&hw)["telemetry"]))
            }),
            fan_setter: Some(self.fan_setter()),
            power_mode: Some(power),
            clock: Some({
                let now = Arc::clone(&self.now);
                Arc::new(move || *lock(&now))
            }),
            wall_clock: Some(Arc::new(|| WALL)),
            poll_interval_s: 3600.0,
            thermal_pressure_reader: Some({
                let hw = Arc::clone(&self.hw);
                Arc::new(move || text(&lock(&hw)["pressure"]).unwrap_or_default())
            }),
            gpu_power_reader: Some(reader("gpu_w")),
            package_power_reader: Some(reader("pkg_w")),
            manage_battery_powermode: options["manage_battery"].as_bool().unwrap_or(false),
            env: Some({
                let env: HashMap<String, String> = options["env"]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(key, value)| {
                        (key.clone(), value.as_str().unwrap_or_default().to_owned())
                    })
                    .collect();
                Arc::new(move |key: &str| env.get(key).cloned())
            }),
            on_restore: Some({
                let restores = Arc::clone(&self.restores);
                Arc::new(move |cause: &str| lock(&restores).push(json!(cause)))
            }),
            log: Some(log),
            platform: Some(options["platform"].as_str().unwrap_or("darwin").to_owned()),
            pin_max_fans: options["pin_max_fans"].as_bool().unwrap_or(false),
            ..GovernorOptions::default()
        };
        if options["sampler"].as_bool().unwrap_or(false) {
            opts.gpu_sampler = Some(Arc::new(FakeSampler(Arc::clone(&self.hw))));
        } else {
            let freq_hw = Arc::clone(&self.hw);
            opts.freq_reader = Some(Arc::new(move || lock(&freq_hw)["freq"].as_i64()));
            let cltm_hw = Arc::clone(&self.hw);
            opts.cltm_reader = Some(Arc::new(move || {
                let hw = lock(&cltm_hw);
                (number(&hw["cltm"][0]), text(&hw["cltm"][1]))
            }));
        }
        if let Some(pacing) = options.get("pacing") {
            opts.pacing_enabled = pacing["enabled"].as_bool();
            opts.pacing_target_temp_c = number(&pacing["target_temp_c"]);
            opts.pacing_target_gpu_w = number(&pacing["target_gpu_w"]);
            opts.pacing_max_ms = number(&pacing["max_ms"]);
        }
        opts
    }
}

/// One scenario's governor and fake hardware.
struct Run {
    root: tempfile::TempDir,
    hw: Shared<Value>,
    now: Shared<f64>,
    fans: Shared<Vec<Value>>,
    pmset: Shared<Vec<Value>>,
    logs: Shared<Vec<Value>>,
    restores: Shared<Vec<Value>>,
    lock_file: Option<File>,
    gov: Arc<OverdriveGovernor>,
}

impl Run {
    fn home(&self) -> PathBuf {
        self.root.path().join("home")
    }

    fn backup(&self) -> PathBuf {
        self.home()
            .join(".mtplx")
            .join("overdrive-power-backup.json")
    }

    fn marker(&self) -> PathBuf {
        self.home().join(".mtplx").join("max-active.json")
    }

    fn fan_lock(&self) -> PathBuf {
        self.root.path().join("fan.lock")
    }

    /// The recorder's `Run.__init__`: a sandboxed home, the fake hardware
    /// and its recorders, then the governor over them.
    fn new(spec: &Value) -> Self {
        let root = tempfile::tempdir().expect("tempdir");
        let home = root.path().join("home");
        let empty_path = root.path().join("path");
        fs::create_dir_all(&home).expect("home");
        fs::create_dir_all(&empty_path).expect("path");
        let fan_lock = root.path().join("fan.lock");
        let env: HashMap<String, String> = [
            ("HOME", home.display().to_string()),
            ("PATH", empty_path.display().to_string()),
            ("MTPLX_FAN_LOCK_PATH", fan_lock.display().to_string()),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
        let config = Config::from_lookup(|key| env.get(key).cloned());
        let thermal = Arc::new(Thermal::new(config.clone()));
        let options = &spec["options"];
        let fakes = Fakes::new(&spec["hw"]);
        let backup = home.join(".mtplx").join("overdrive-power-backup.json");
        seed_backup(&backup, options);
        let log_sink = fakes.log_sink();
        let manage_battery = options["manage_battery"].as_bool().unwrap_or(false);
        let power = fakes.power_controller(config, backup, manage_battery, log_sink.clone());
        let mut opts = fakes.governor_options(options, power, log_sink);
        if options["marker"].as_bool().unwrap_or(false) {
            opts.marker_path = Some(home.join(".mtplx").join("max-active.json"));
        }
        let mode = OverdriveMode::normalize(options["mode"].as_str());
        let gov = Arc::new(OverdriveGovernor::new(mode, thermal, opts));
        let Fakes {
            hw,
            now,
            fans,
            pmset,
            logs,
            restores,
        } = fakes;
        Self {
            root,
            hw,
            now,
            fans,
            pmset,
            logs,
            restores,
            lock_file: None,
            gov,
        }
    }

    fn drain(&self) -> Map<String, Value> {
        let take = |shared: &Shared<Vec<Value>>| Value::Array(std::mem::take(&mut *lock(shared)));
        let mut out = Map::new();
        out.insert("fans".into(), take(&self.fans));
        out.insert("pmset".into(), take(&self.pmset));
        out.insert("logs".into(), take(&self.logs));
        out.insert("restores".into(), take(&self.restores));
        out.insert("pacing".into(), json!(active_pacing_delay_ms()));
        out
    }

    /// The recorder's `file_view`.
    fn file_view(path: &Path) -> Value {
        let Ok(raw) = fs::read_to_string(path) else {
            return Value::Null;
        };
        let Ok(mut value) = serde_json::from_str::<Value>(&raw) else {
            return json!({"text": raw});
        };
        if let Value::Object(map) = &mut value {
            for key in ["updated_at", "overdrive_owner_token"] {
                if map.contains_key(key) {
                    map.insert(key.to_owned(), json!(format!("${}", key.to_uppercase())));
                }
            }
        }
        value
    }

    fn step(&mut self, step: &Value) -> Value {
        let gov = Arc::clone(&self.gov);
        match step["op"].as_str().unwrap_or_default() {
            "tick" => {
                *lock(&self.now) += step["dt"].as_f64().unwrap_or_default();
                Value::Null
            }
            "set" => {
                let mut hw = lock(&self.hw);
                for (key, value) in step.as_object().into_iter().flatten() {
                    if key == "op" {
                        continue;
                    }
                    if matches!(key.as_str(), "telemetry" | "pmset" | "sampler") {
                        for (field, item) in value.as_object().into_iter().flatten() {
                            hw[key.as_str()][field.as_str()] = item.clone();
                        }
                    } else {
                        hw[key.as_str()] = value.clone();
                    }
                }
                Value::Null
            }
            "start" => json!(gov.start()),
            "stop" => {
                gov.stop(
                    step["reason"].as_str().unwrap_or("stop"),
                    step["preserve"].as_bool(),
                );
                Value::Null
            }
            "poll" => gov.poll_once(None),
            "health" => gov.health_payload(step["refresh"].as_bool().unwrap_or(false)),
            "snapshot" => gov.cached_telemetry_snapshot(),
            "evaluate" => json!(gov.evaluate_temperature(
                number(&step["temp"]),
                None,
                number(&step["power"]),
                step["pressure"].as_str(),
            )),
            "pin" => json!(gov.set_pin_max_fans(step["value"].as_bool().unwrap_or(false))),
            "pace" => {
                let set = gov.set_pacing_delay_ms(number(&step["ms"]).unwrap_or_default());
                json!([set, gov.pacing_delay_ms()])
            }
            "guard" => json!({
                "thermal_guard_state": gov.thermal_guard_state(),
                "active_tier": gov.active_tier(),
                "pin_max_fans": gov.pin_max_fans(),
                "reason": gov.reason(),
                "supported": gov.supported(),
                "control_mode": gov.control_mode(),
                "chassis_class": gov.chassis_class(),
                "owns_fans": gov.owns_fans(),
                "pacing_delay_ms": gov.pacing_delay_ms(),
            }),
            "journal" => Self::file_view(&self.backup()),
            "marker" => Self::file_view(&self.marker()),
            "arm_handoff" => marker::arm_max_reload_handoff(
                &self.marker(),
                "max",
                30.0,
                Some("handoff-token"),
                WALL,
            )
            .unwrap_or_else(|error| json!({"error": error})),
            "lock" => {
                fs::write(self.fan_lock(), "held\n").expect("lock file");
                let file = File::open(self.fan_lock()).expect("open lock");
                file.try_lock().expect("flock");
                self.lock_file = Some(file);
                Value::Null
            }
            other => panic!("unknown op {other}"),
        }
    }

    fn close(&mut self) {
        self.lock_file = None;
        self.gov.stop("recorder_cleanup", None);
    }

    fn audit(&self) -> Value {
        let path = self
            .home()
            .join(".mtplx")
            .join("logs")
            .join("thermal-control.log");
        let Ok(raw) = fs::read_to_string(path) else {
            return json!([]);
        };
        Value::Array(
            raw.lines()
                .map(|line| {
                    let record: Value = serde_json::from_str(line).expect("audit line");
                    let mut row = Map::new();
                    for key in ["caller", "action", "use_sudo", "rc", "mode_after"] {
                        row.insert(
                            key.to_owned(),
                            record.get(key).cloned().unwrap_or(Value::Null),
                        );
                    }
                    Value::Object(row)
                })
                .collect(),
        )
    }
}

/// The recorder's `jsonable` pid masking, and its `$T` for the temp dir.
fn mask(value: Value, root: &Path) -> Value {
    let pid = json!(std::process::id());
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, item)| {
                    let item = if PID_KEYS.contains(&key.as_str()) && item == pid {
                        json!("$SELF_PID")
                    } else {
                        mask(item, root)
                    };
                    (key, item)
                })
                .collect(),
        ),
        Value::Array(items) => {
            Value::Array(items.into_iter().map(|item| mask(item, root)).collect())
        }
        Value::String(text) => Value::String(text.replace(&root.display().to_string(), "$T")),
        other => other,
    }
}

fn diff(path: &str, want: &Value, got: &Value, out: &mut Vec<String>) {
    match (want, got) {
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in a {
                diff(
                    &format!("{path}/{key}"),
                    value,
                    b.get(key).unwrap_or(&Value::Null),
                    out,
                );
            }
            for key in b.keys().filter(|key| !a.contains_key(*key)) {
                out.push(format!("{path}/{key}: unexpected {}", b[key]));
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (index, (x, y)) in a.iter().zip(b).enumerate() {
                diff(&format!("{path}/{index}"), x, y, out);
            }
        }
        _ if want == got => {}
        _ => out.push(format!("{path}: want {want} got {got}")),
    }
}

#[test]
fn governor_matches_python() {
    let index: Vec<String> =
        serde_json::from_str(&fs::read_to_string(fixtures().join("index.json")).expect("index"))
            .expect("index json");
    assert!(!index.is_empty(), "no governor fixtures");
    let mut mismatches = Vec::new();
    let mut compared = 0;
    for name in &index {
        let fixture: Value = serde_json::from_str(
            &fs::read_to_string(fixtures().join(format!("{name}.json"))).expect("fixture"),
        )
        .expect("fixture json");
        let mut run = Run::new(&fixture);
        let root = run.root.path().to_path_buf();
        let mut results = vec![{
            let mut first = Map::new();
            first.insert("op".into(), json!("init"));
            first.insert("result".into(), Value::Null);
            first.extend(run.drain());
            Value::Object(first)
        }];
        for step in fixture["steps"].as_array().expect("steps") {
            let result = run.step(step);
            let mut entry = Map::new();
            entry.insert("op".into(), step["op"].clone());
            entry.insert("result".into(), result);
            entry.extend(run.drain());
            results.push(Value::Object(entry));
        }
        run.close();
        let got = json!({"results": mask(Value::Array(results), &root), "audit": run.audit()});
        let want = json!({"results": fixture["results"], "audit": fixture["audit"]});
        let mut out = Vec::new();
        diff(name, &want, &got, &mut out);
        compared += fixture["results"].as_array().map_or(0, Vec::len);
        mismatches.extend(out);
    }
    println!(
        "{compared} steps compared over {} scenarios, {} mismatched",
        index.len(),
        mismatches.len()
    );
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}
