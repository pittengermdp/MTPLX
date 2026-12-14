//! Contract tests for Overdrive's telemetry, machine and thermal-pressure
//! readers.
//!
//! The pure parts replay what Python answered, as recorded by
//! `rust/tools/contract/overdrive/record.py` into `fixtures/`: SMC value
//! decoding, the dual GPU/SoC temperature split, the `IOHID` die-temperature
//! choice (Python's, recorded over a fake `ctypes.CDLL`), `ThermalForge`
//! status parsing (over a fake `thermal_status`), the reader order of
//! `read_thermal_telemetry` and `detect_fan_count` (over scripted readers),
//! pmset and `IOKit` power-mode decoding, chassis classification from
//! explicit hints, and scripted thermal-pressure samplers. Floats in the
//! fixtures are Python `repr` strings, and the Rust results are compared in
//! the same form.
//!
//! The live tests read this Mac (sysctl, the `pmgr` ladder, the SMC fan
//! count, `pmset -g batt`), unprivileged and read-only, and compare with the
//! recording only on the Mac it was made on. `ThermalForge` is never run:
//! every `Thermal` here sets `MTPLX_THERMALFORGE_FORBID_LIVE=1`.

use std::cell::RefCell;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use mtplx_thermal::machine::{
    ChassisHints, decode_iokit_pm_section_powermode, detect_chassis_class, detect_fan_count,
    detect_fan_count_from, parse_pmset_ac_powermode, parse_pmset_battery_powermode,
    read_has_internal_battery, read_hw_model, sysctlbyname_str,
};
use mtplx_thermal::telemetry::{
    ThermalTelemetry, decode_smc_numeric, extract_dual_temp_telemetry, read_thermal_telemetry_from,
    select_iohid_die_temp, thermalforge_telemetry_from_status,
};
use mtplx_thermal::thermal_pressure::{
    PressureClock, PressureReader, ThermalPressureSampler, is_throttling, level_name,
    prefill_level_with, receipt_fields_with, seconds,
};
use mtplx_thermal::{Config, Thermal};
use serde_json::{Map, Value, json};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/contract/overdrive/fixtures")
        .join(format!("{name}.json"));
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

/// Python's `repr` of a float (see `gpu_contract.rs`).
fn py_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned();
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("an exponent");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(|&ch| ch != '.').collect();
    let decpt = exponent + 1;
    let count = i32::try_from(digits.len()).expect("few digits");
    let zeros = |n: i32| "0".repeat(usize::try_from(n).expect("a positive count"));
    let body = if -4 < decpt && decpt <= 16 {
        if decpt <= 0 {
            format!("0.{}{digits}", zeros(-decpt))
        } else if decpt >= count {
            format!("{digits}{}.0", zeros(decpt - count))
        } else {
            let (whole, fraction) = digits.split_at(usize::try_from(decpt).expect("in range"));
            format!("{whole}.{fraction}")
        }
    } else {
        let (first, rest) = digits.split_at(1);
        let shown = if rest.is_empty() {
            first.to_owned()
        } else {
            format!("{first}.{rest}")
        };
        let exp = decpt - 1;
        format!(
            "{shown}e{}{:02}",
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    };
    format!("{sign}{body}")
}

fn repr(value: Option<f64>) -> Value {
    value.map_or(Value::Null, |value| Value::String(py_repr(value)))
}

fn float(value: &Value) -> Option<f64> {
    value.as_str().map(|text| {
        text.parse()
            .unwrap_or_else(|_| panic!("a float repr: {text:?}"))
    })
}

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).expect("hex"))
        .collect()
}

/// Every case compared, and the ones that differ from Python.
#[derive(Default)]
struct Tally {
    compared: usize,
    mismatches: Vec<String>,
}

impl Tally {
    fn check(&mut self, case: &Value, got: &Value, want: &Value) {
        self.compared += 1;
        if got != want {
            self.mismatches.push(format!(
                "case {case}\n    rust:   {got}\n    python: {want}"
            ));
        }
    }

    fn finish(self, section: &str) {
        assert!(self.compared > 0, "{section}: no cases");
        assert!(
            self.mismatches.is_empty(),
            "{section}: {} of {} cases differ from Python:\n{}",
            self.mismatches.len(),
            self.compared,
            self.mismatches[..self.mismatches.len().min(8)].join("\n")
        );
        eprintln!("{section}: {} cases match Python", self.compared);
    }
}

/// A `Thermal` that can never reach `ThermalForge`: a fresh `HOME`, no
/// `PATH` and the live-control guard on.
fn sandbox() -> (tempfile::TempDir, Thermal) {
    let home = tempfile::tempdir().expect("a temporary HOME");
    let home_path = home.path().to_string_lossy().into_owned();
    let thermal = Thermal::new(Config::from_lookup(move |key| match key {
        "HOME" => Some(home_path.clone()),
        "PATH" => Some(String::new()),
        "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
        _ => None,
    }));
    (home, thermal)
}

fn tele_json(telemetry: Option<&ThermalTelemetry>) -> Value {
    let Some(t) = telemetry else {
        return Value::Null;
    };
    json!({
        "die_temp_c": repr(t.die_temp_c),
        "fan_rpm": t.fan_rpm,
        "fan_count": t.fan_count,
        "fan_min_rpm": t.fan_min_rpm,
        "fan_max_rpm": t.fan_max_rpm,
        "fan_mode": t.fan_mode,
        "temp_sensor": t.temp_sensor,
        "source": t.source,
        "gpu_temp_avg_c": repr(t.gpu_temp_avg_c),
        "gpu_power_w": repr(t.gpu_power_w),
        "soc_hotspot_temp_c": repr(t.soc_hotspot_temp_c),
        "soc_hotspot_sensor": t.soc_hotspot_sensor,
        "tcmb_c": repr(t.tcmb_c),
        "package_w": repr(t.package_w),
    })
}

fn tele_from_json(value: &Value) -> Option<ThermalTelemetry> {
    if value.is_null() {
        return None;
    }
    let telemetry = ThermalTelemetry {
        die_temp_c: float(&value["die_temp_c"]),
        fan_rpm: value["fan_rpm"].as_i64(),
        fan_count: value["fan_count"].as_i64(),
        fan_min_rpm: value["fan_min_rpm"].as_i64(),
        fan_max_rpm: value["fan_max_rpm"].as_i64(),
        fan_mode: text(&value["fan_mode"]),
        temp_sensor: text(&value["temp_sensor"]),
        source: text(&value["source"]).expect("source"),
        gpu_temp_avg_c: float(&value["gpu_temp_avg_c"]),
        gpu_power_w: float(&value["gpu_power_w"]),
        soc_hotspot_temp_c: float(&value["soc_hotspot_temp_c"]),
        soc_hotspot_sensor: text(&value["soc_hotspot_sensor"]),
        tcmb_c: float(&value["tcmb_c"]),
        package_w: float(&value["package_w"]),
    };
    assert_eq!(&tele_json(Some(&telemetry)), value, "telemetry round-trips");
    Some(telemetry)
}

#[test]
fn smc_values_decode_as_python() {
    let fixtures = fixture("telemetry");
    let mut tally = Tally::default();
    for case in fixtures["smc_decode"].as_array().expect("smc_decode") {
        let raw = unhex(case["hex"].as_str().expect("hex"));
        let got = repr(decode_smc_numeric(
            case["dtype"].as_str().expect("dtype"),
            &raw,
        ));
        tally.check(case, &got, &case["result"]);
    }
    tally.finish("_decode_smc_numeric");
}

#[test]
fn dual_temperatures_split_as_python() {
    let fixtures = fixture("telemetry");
    let mut tally = Tally::default();
    for case in fixtures["dual_temp"].as_array().expect("dual_temp") {
        let readings: Vec<(String, f64)> = case["readings"]
            .as_array()
            .expect("readings")
            .iter()
            .map(|pair| {
                (
                    text(&pair[0]).expect("key"),
                    float(&pair[1]).expect("value"),
                )
            })
            .collect();
        let dual = extract_dual_temp_telemetry(&readings);
        let got = json!([
            repr(dual.die_temp_c),
            dual.temp_sensor,
            repr(dual.gpu_temp_avg_c),
            repr(dual.soc_hotspot_temp_c),
            dual.soc_hotspot_sensor,
            repr(dual.tcmb_c),
        ]);
        tally.check(&case["readings"], &got, &case["result"]);
    }
    tally.finish("_extract_dual_temp_telemetry");
}

#[test]
fn iohid_die_temperature_is_chosen_as_python() {
    let fixtures = fixture("telemetry");
    let mut tally = Tally::default();
    for case in fixtures["iohid"].as_array().expect("iohid") {
        let services: Vec<(String, Option<f64>)> = case["services"]
            .as_array()
            .expect("services")
            .iter()
            .map(|service| (text(&service[0]).unwrap_or_default(), float(&service[1])))
            .collect();
        let (temp, sensor) = select_iohid_die_temp(&services);
        tally.check(
            &case["services"],
            &json!([repr(temp), sensor]),
            &case["result"],
        );
    }
    tally.finish("_read_iohid_die_temp_c (selection)");
}

#[test]
fn thermalforge_status_parses_as_python() {
    let fixtures = fixture("telemetry");
    let mut tally = Tally::default();
    for case in fixtures["thermalforge"].as_array().expect("thermalforge") {
        let telemetry = thermalforge_telemetry_from_status(&case["status"]);
        let got = json!({
            "status": case["status"],
            "result": tele_json(telemetry.as_ref()),
            "negative": telemetry.is_none(),
        });
        tally.check(&case["status"], &got, case);
    }
    tally.finish("_read_thermalforge_telemetry (parse)");
}

#[test]
fn readers_run_in_python_order() {
    let fixtures = fixture("telemetry");
    let mut tally = Tally::default();
    for case in fixtures["merge"].as_array().expect("merge") {
        let calls = RefCell::new(Vec::<&str>::new());
        let result = read_thermal_telemetry_from(
            case["allow_subprocess"].as_bool().expect("allow"),
            || {
                calls.borrow_mut().push("applesmc");
                tele_from_json(&case["applesmc"])
            },
            || {
                calls.borrow_mut().push("thermalforge");
                tele_from_json(&case["thermalforge"])
            },
            || {
                calls.borrow_mut().push("iohid");
                (float(&case["iohid"][0]), text(&case["iohid"][1]))
            },
        );
        let got = json!({"calls": calls.into_inner(), "result": tele_json(Some(&result))});
        let want = json!({"calls": case["calls"], "result": case["result"]});
        tally.check(&case["names"], &got, &want);
    }
    tally.finish("read_thermal_telemetry (reader order)");
}

#[test]
fn fan_count_readers_run_in_python_order() {
    let fixtures = fixture("telemetry");
    let mut tally = Tally::default();
    for case in fixtures["fan_count"].as_array().expect("fan_count") {
        let calls = RefCell::new(Vec::<&str>::new());
        let count = detect_fan_count_from(
            case["allow_subprocess"].as_bool().expect("allow"),
            || {
                calls.borrow_mut().push("applesmc");
                tele_from_json(&case["applesmc"])
            },
            || {
                calls.borrow_mut().push("thermalforge");
                tele_from_json(&case["thermalforge"])
            },
        );
        let got = json!({"calls": calls.into_inner(), "result": count});
        let want = json!({"calls": case["calls"], "result": case["result"]});
        tally.check(case, &got, &want);
    }
    tally.finish("detect_fan_count (reader order)");
}

#[test]
fn pmset_output_parses_as_python() {
    let fixtures = fixture("machine");
    let mut tally = Tally::default();
    for case in fixtures["pmset"].as_array().expect("pmset") {
        let output = case["text"].as_str().expect("text");
        let got = json!({
            "text": output,
            "ac": parse_pmset_ac_powermode(output),
            "battery": parse_pmset_battery_powermode(output),
        });
        tally.check(&case["text"], &got, case);
    }
    tally.finish("parse_pmset_*_powermode");
}

#[test]
fn iokit_power_modes_decode_as_python() {
    let fixtures = fixture("machine");
    let mut tally = Tally::default();
    for case in fixtures["iokit_pm_decode"]
        .as_array()
        .expect("iokit_pm_decode")
    {
        let got = decode_iokit_pm_section_powermode(case["low"].as_i64(), case["high"].as_i64());
        tally.check(case, &json!(got), &case["result"]);
    }
    tally.finish("_decode_iokit_pm_section_powermode");
}

#[test]
fn chassis_classes_match_python_given_hints() {
    let fixtures = fixture("machine");
    let (_home, thermal) = sandbox();
    let mut tally = Tally::default();
    for case in fixtures["chassis"].as_array().expect("chassis") {
        let hints = ChassisHints {
            platform: text(&case["platform"]),
            hw_model: text(&case["hw_model"]),
            has_battery: case["has_battery"].as_bool(),
            fan_count: case["fan_count"].as_i64(),
            allow_subprocess: case["allow_subprocess"].as_bool().expect("allow"),
        };
        let got = detect_chassis_class(&thermal, &hints);
        tally.check(case, &json!(got), &case["result"]);
    }
    tally.finish("detect_chassis_class (explicit hints)");
}

#[test]
fn thermal_pressure_names_match_python() {
    let fixtures = fixture("thermal_pressure");
    let mut tally = Tally::default();
    for case in fixtures["level_name"].as_array().expect("level_name") {
        let got = level_name(case[0].as_i64().expect("level"));
        tally.check(&case[0], &json!(got), &case[1]);
    }
    for case in fixtures["is_throttling"].as_array().expect("is_throttling") {
        tally.check(&case[0], &json!(is_throttling(case[0].as_str())), &case[1]);
    }
    for case in fixtures["seconds"].as_array().expect("seconds") {
        tally.check(&case[0], &repr(seconds(&case[0])), &case[1]);
    }
    tally.finish("level_name / is_throttling / _seconds");
}

fn scripted_reader(reads: &[Value]) -> PressureReader {
    let reads: Vec<Result<i64, String>> = reads
        .iter()
        .map(|read| match read.get("error") {
            Some(message) => Err(format!("OSError: {}", message.as_str().expect("message"))),
            None => Ok(read.as_i64().expect("level")),
        })
        .collect();
    let calls = AtomicUsize::new(0);
    Box::new(move || reads[calls.fetch_add(1, Ordering::SeqCst).min(reads.len() - 1)].clone())
}

fn scripted_clock(times: &[Value]) -> PressureClock {
    let times: Vec<f64> = times.iter().map(|t| t.as_f64().expect("time")).collect();
    let calls = AtomicUsize::new(0);
    Box::new(move || times[calls.fetch_add(1, Ordering::SeqCst).min(times.len() - 1)])
}

fn health_json(sampler: &ThermalPressureSampler) -> Value {
    let mut payload = sampler.health_payload();
    for key in ["sampled_age_s", "interval_s"] {
        payload[key] = repr(payload[key].as_f64());
    }
    payload
}

fn pressure_step(sampler: &ThermalPressureSampler, step: &Value) -> Value {
    let mut got = step.clone();
    let result = match step["op"].as_str().expect("op") {
        "current" => json!(sampler.current()),
        "sample" => {
            let name = sampler.sample_once();
            got["current"] = json!(sampler.current());
            got["read_errors"] = json!(sampler.read_errors());
            got["last_error"] = json!(sampler.last_error());
            json!(name)
        }
        "health" => health_json(sampler),
        "worst" => json!(sampler.worst_since(seconds(&step["since"]), float(&step["now"]))),
        "prefill" => json!(prefill_level_with(
            Some(sampler),
            seconds(&step["since"]),
            seconds(&step["ttft"]),
        )),
        "receipt" => Value::Object(receipt_fields_with(
            Some(sampler),
            seconds(&step["since"]),
            seconds(&step["ttft"]),
        )),
        other => panic!("unknown op {other}"),
    };
    got["result"] = result;
    got
}

#[test]
fn thermal_pressure_samplers_match_python() {
    let fixtures = fixture("thermal_pressure");
    let mut tally = Tally::default();
    for scenario in fixtures["samplers"].as_array().expect("samplers") {
        let reads = scenario["reads"].as_array().expect("reads");
        let sampler = ThermalPressureSampler::with_options(
            (scenario["reader"] == true).then(|| scripted_reader(reads)),
            scenario["interval_s"].as_f64().expect("interval"),
            scripted_clock(scenario["clock"].as_array().expect("clock")),
            usize::try_from(scenario["history"].as_u64().expect("history")).expect("history"),
        );
        for step in scenario["steps"].as_array().expect("steps") {
            let got = pressure_step(&sampler, step);
            tally.check(&json!([scenario["name"], step["op"]]), &got, step);
        }
        let no_sampler = json!({
            "receipt": Value::Object(receipt_fields_with(None, Some(1.0), Some(2.0))),
            "prefill": prefill_level_with(None, Some(1.0), Some(2.0)),
        });
        tally.check(&scenario["name"], &no_sampler, &scenario["no_sampler"]);
    }
    let empty: Map<String, Value> = receipt_fields_with(None, None, None);
    assert_eq!(empty.len(), 2);
    tally.finish("ThermalPressureSampler / prefill_level / receipt_fields");
}

#[test]
fn live_machine_reads_match_python_on_the_recording_mac() {
    let live = fixture("live");
    let model = read_hw_model(false);
    if live["platform"] != std::env::consts::OS.replace("macos", "darwin")
        || live["hw_model"] != model.as_str()
    {
        eprintln!(
            "skip: recorded on {}, running on {model:?}",
            live["hw_model"]
        );
        return;
    }
    for pair in live["sysctl"].as_array().expect("sysctl") {
        let name = pair[0].as_str().expect("name");
        assert_eq!(
            sysctlbyname_str(name),
            pair[1].as_str().expect("value"),
            "{name}"
        );
    }
    let (_home, thermal) = sandbox();
    assert_eq!(json!(detect_fan_count(&thermal, false)), live["fan_count"]);
    let hints = ChassisHints {
        allow_subprocess: false,
        ..ChassisHints::default()
    };
    assert_eq!(detect_chassis_class(&thermal, &hints), live["chassis"]);
    assert_eq!(json!(read_has_internal_battery(true)), live["has_battery"]);
}
