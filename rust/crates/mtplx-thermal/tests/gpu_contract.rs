//! Contract tests for Overdrive's GPU and energy readers.
//!
//! The pure parts replay what Python answered, as recorded by
//! `rust/tools/contract/overdrive/record.py` into `fixtures/`: P-state
//! parsing, frequency normalisation and tiers, state names, residency
//! weighting, the CLTM clamp, the `IOReport` channel walk (over fake
//! channels), the energy loop and the live power reader (over a scripted
//! sampler and clock). Floats in the fixtures are Python `repr` strings, and
//! the Rust results are compared in the same form, so equal means equal to
//! the last bit.
//!
//! The live tests read the real `IORegistry` and `IOReport`, unprivileged and
//! read-only, and skip (with a message) where the hardware does not answer.

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use mtplx_thermal::energy::{
    CumulativeEnergy, EnergyChannel, EnergyTotals, IoReportEnergySampler, IoReportLivePowerReader,
};
use mtplx_thermal::gpu::{
    GpuChannel, GpuPState, GpuPStateTable, IoReportGpuSampler, compute_gpu_cltm_clamp,
    compute_weighted_gpu_freq_mhz, derive_frequency_tiers, discover_gpu_pstates,
    normalize_freq_to_mhz, parse_voltage_states_bytes, sample_gpu_freq_mhz, split_gpu_residencies,
};
use serde_json::{Value, json};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/contract/overdrive/fixtures")
        .join(format!("{name}.json"));
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

/// Python's `repr` of a float: the shortest round-trip digits, fixed
/// notation for a decimal point in (-4, 16], scientific otherwise.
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

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).expect("hex"))
        .collect()
}

fn u32_of(value: &Value) -> u32 {
    u32::try_from(value.as_u64().expect("an unsigned integer")).expect("a u32")
}

fn table_json(table: &GpuPStateTable) -> Value {
    json!({
        "pstates": table
            .pstates
            .iter()
            .map(|state| json!([state.index, state.freq_mhz, state.voltage_mv]))
            .collect::<Vec<_>>(),
        "floor_freq_mhz": table.floor_freq_mhz,
        "mid_freq_mhz": table.mid_freq_mhz,
        "max_freq_mhz": table.max_freq_mhz,
        "source_property": table.source_property,
        "min_freq_mhz": table.min_freq_mhz,
        "cltm_floor_freq_mhz": table.cltm_floor_freq_mhz,
        "available": table.available(),
        "resolved_min_freq_mhz": table.resolved_min_freq_mhz(),
        "resolved_cltm_floor_freq_mhz": table.resolved_cltm_floor_freq_mhz(),
        "as_pairs": table.as_pairs(),
    })
}

fn opt_u32(value: &Value) -> Option<u32> {
    (!value.is_null()).then(|| u32_of(value))
}

fn table_from_json(value: &Value) -> GpuPStateTable {
    GpuPStateTable {
        pstates: value["pstates"]
            .as_array()
            .expect("pstates")
            .iter()
            .map(|state| GpuPState {
                index: u32_of(&state[0]),
                freq_mhz: u32_of(&state[1]),
                voltage_mv: u32_of(&state[2]),
            })
            .collect(),
        floor_freq_mhz: opt_u32(&value["floor_freq_mhz"]),
        mid_freq_mhz: opt_u32(&value["mid_freq_mhz"]),
        max_freq_mhz: opt_u32(&value["max_freq_mhz"]),
        source_property: value["source_property"].as_str().map(str::to_owned),
        min_freq_mhz: opt_u32(&value["min_freq_mhz"]),
        cltm_floor_freq_mhz: opt_u32(&value["cltm_floor_freq_mhz"]),
    }
}

fn residencies(value: &Value) -> Vec<(String, i64)> {
    value
        .as_array()
        .expect("residencies")
        .iter()
        .map(|pair| {
            (
                pair[0].as_str().expect("state name").to_owned(),
                pair[1].as_i64().expect("residency"),
            )
        })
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

#[test]
fn py_repr_writes_floats_as_python() {
    for (value, want) in [
        (1.0, "1.0"),
        (0.1, "0.1"),
        (1e16, "1e+16"),
        (1e15, "1000000000000000.0"),
        (123_456.789, "123456.789"),
        (0.0001, "0.0001"),
        (0.000_01, "1e-05"),
        (-2.5e-7, "-2.5e-07"),
        (1.5e300, "1.5e+300"),
        (-0.0, "-0.0"),
    ] {
        assert_eq!(py_repr(value), want);
    }
}

#[test]
fn pstate_parsing_matches_python() {
    let fixtures = fixture("pstates");
    let mut tally = Tally::default();
    for case in fixtures["parse"].as_array().expect("parse") {
        let raw = unhex(case["hex"].as_str().expect("hex"));
        let table =
            parse_voltage_states_bytes(&raw, case["source_property"].as_str().expect("prop"));
        tally.check(&case["name"], &table_json(&table), &case["table"]);
    }
    tally.finish("parse_voltage_states_bytes");
}

#[test]
fn frequency_normalisation_matches_python() {
    let fixtures = fixture("pstates");
    let mut tally = Tally::default();
    for case in fixtures["normalize_freq"]
        .as_array()
        .expect("normalize_freq")
    {
        let got = json!(normalize_freq_to_mhz(u32_of(&case[0])));
        tally.check(&case[0], &got, &case[1]);
    }
    tally.finish("_normalize_freq_to_mhz");
}

#[test]
fn frequency_tiers_match_python() {
    let fixtures = fixture("pstates");
    let mut tally = Tally::default();
    for case in fixtures["tiers"].as_array().expect("tiers") {
        let states: Vec<GpuPState> = case["freqs"]
            .as_array()
            .expect("freqs")
            .iter()
            .zip(1..)
            .map(|(freq, index)| GpuPState {
                index,
                freq_mhz: u32_of(freq),
                voltage_mv: 0,
            })
            .collect();
        let (floor, mid, max) = derive_frequency_tiers(&states);
        tally.check(&case["freqs"], &json!([floor, mid, max]), &case["result"]);
    }
    tally.finish("_derive_frequency_tiers");
}

#[test]
fn state_names_map_to_frequencies_as_python() {
    let fixtures = fixture("pstates");
    let mut tally = Tally::default();
    for group in fixtures["state_names"].as_array().expect("state_names") {
        let table = table_from_json(&group["table"]);
        assert_eq!(table_json(&table), group["table"], "the table round-trips");
        for case in group["names"].as_array().expect("names") {
            let got = json!(table.freq_for_state_name(case[0].as_str().expect("name")));
            tally.check(&case[0], &got, &case[1]);
        }
    }
    tally.finish("GPUPStateTable.freq_for_state_name");
}

fn sampling_tables(fixtures: &Value) -> impl Fn(&Value) -> GpuPStateTable {
    let tables = fixtures["tables"].clone();
    move |name: &Value| table_from_json(&tables[name.as_str().expect("table name")])
}

#[test]
fn residency_weighting_matches_python() {
    let fixtures = fixture("gpu_sampling");
    let table_for = sampling_tables(&fixtures);
    let mut tally = Tally::default();
    for case in fixtures["weighted"].as_array().expect("weighted") {
        let (freq, ratio) = compute_weighted_gpu_freq_mhz(
            &residencies(&case["residencies"]),
            &table_for(&case["table"]),
        );
        tally.check(case, &json!([freq, repr(Some(ratio))]), &case["result"]);
    }
    tally.finish("_compute_weighted_gpu_freq_mhz");
}

#[test]
fn cltm_clamp_matches_python() {
    let fixtures = fixture("gpu_sampling");
    let table_for = sampling_tables(&fixtures);
    let mut tally = Tally::default();
    for case in fixtures["cltm"].as_array().expect("cltm") {
        let (pct, label) = compute_gpu_cltm_clamp(
            &residencies(&case["residencies"]),
            &table_for(&case["table"]),
        );
        tally.check(case, &json!([repr(pct), label]), &case["result"]);
    }
    tally.finish("_compute_gpu_cltm_clamp");
}

#[test]
fn channel_walk_matches_python() {
    let fixtures = fixture("gpu_sampling");
    let mut tally = Tally::default();
    for case in fixtures["channels"].as_array().expect("channels") {
        let channels: Vec<GpuChannel> = case["channels"]
            .as_array()
            .expect("channel list")
            .iter()
            .map(|channel| GpuChannel {
                name: channel["name"].as_str().expect("name").to_owned(),
                states: residencies(&channel["states"]),
            })
            .collect();
        let (gpuph, cltm) = split_gpu_residencies(channels.len(), &channels);
        tally.check(&case["channels"], &json!([gpuph, cltm]), &case["result"]);
    }
    tally.finish("_extract_channel_residencies_from_delta");
}

#[test]
fn energy_totals_match_python() {
    let fixtures = fixture("energy");
    let mut tally = Tally::default();
    for case in fixtures["totals"].as_array().expect("totals") {
        let mut totals = EnergyTotals::default();
        let deltas = case["deltas"].as_array().expect("deltas");
        let results = case["results"].as_array().expect("results");
        for (delta, want) in deltas.iter().zip(results) {
            let channels: Vec<EnergyChannel> = delta
                .as_array()
                .expect("channels")
                .iter()
                .map(|channel| EnergyChannel {
                    name: channel["name"].as_str().expect("name").to_owned(),
                    unit: channel["unit"].as_str().expect("unit").to_owned(),
                    value: channel["value"].as_i64().expect("value"),
                })
                .collect();
            totals.absorb(&channels);
            let (ok, gpu, pkg) = totals.breakdown();
            tally.check(delta, &json!([ok, repr(gpu), repr(pkg)]), want);
        }
    }
    tally.finish("_IOReportEnergySampler.sample_cumulative_breakdown");
}

/// A sampler answering a script, one entry per call (the last repeats).
struct Scripted {
    samples: Vec<(bool, Option<f64>, Option<f64>)>,
    calls: Mutex<usize>,
}

impl CumulativeEnergy for Scripted {
    fn sample_cumulative_breakdown(&self) -> (bool, Option<f64>, Option<f64>) {
        let mut calls = self.calls.lock().unwrap_or_else(PoisonError::into_inner);
        let sample = self.samples[(*calls).min(self.samples.len() - 1)];
        *calls += 1;
        sample
    }
}

#[test]
fn live_power_reader_matches_python_over_a_script() {
    let fixtures = fixture("energy");
    let mut tally = Tally::default();
    for case in fixtures["reader"].as_array().expect("reader") {
        let scripted = Scripted {
            samples: case["samples"]
                .as_array()
                .expect("samples")
                .iter()
                .map(|sample| {
                    (
                        sample[0].as_bool().expect("ok"),
                        float(&sample[1]),
                        float(&sample[2]),
                    )
                })
                .collect(),
            calls: Mutex::new(0),
        };
        let now = Arc::new(Mutex::new(0.0_f64));
        let clock_now = Arc::clone(&now);
        let reader = IoReportLivePowerReader::with_sampler(
            &scripted,
            Box::new(move || *clock_now.lock().unwrap_or_else(PoisonError::into_inner)),
            float(&case["min_window_s"]).expect("min window"),
        );
        for step in case["steps"].as_array().expect("steps") {
            *now.lock().unwrap_or_else(PoisonError::into_inner) =
                float(&step["clock"]).expect("clock");
            let value = if step["op"] == "gpu" {
                reader.read_gpu_w()
            } else {
                reader.read_package_w()
            };
            let calls = *scripted
                .calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let got = json!({
                "clock": step["clock"],
                "op": step["op"],
                "result": repr(value),
                "sampler_calls": calls,
            });
            tally.check(&json!([case["min_window_s"], step]), &got, step);
        }
    }
    tally.finish("_IOReportLivePowerReader");
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn the_readers_are_send_and_sync() {
    assert_send_sync::<IoReportGpuSampler>();
    assert_send_sync::<IoReportEnergySampler>();
    assert_send_sync::<IoReportLivePowerReader>();
}

#[test]
fn live_pstates_match_python_on_the_recording_mac() {
    let live = fixture("live");
    let table = discover_gpu_pstates();
    if live["platform"] != "darwin" || !table.available() {
        eprintln!("skip: no GPU P-state ladder here");
        return;
    }
    let model = mtplx_thermal::machine::read_hw_model(false);
    if live["hw_model"] != model.as_str() {
        eprintln!("skip: recorded on {}, running on {model}", live["hw_model"]);
        return;
    }
    assert_eq!(table_json(&table), live["pstates"]);
    assert_eq!(
        discover_gpu_pstates(),
        table,
        "the cached ladder is the same"
    );
}

#[test]
fn live_gpu_sampler_reads_a_clock_within_the_ladder() {
    let table = discover_gpu_pstates();
    if !table.available() {
        eprintln!("skip: no GPU P-state ladder here");
        return;
    }
    let sampler = IoReportGpuSampler::new(Some(table.clone()));
    if !sampler.available() {
        eprintln!("skip: IOReport GPU Stats did not subscribe");
        return;
    }
    let (freq, ratio) = sampler.sample_window(0.15, None);
    let freq = freq.expect("a clock over a 0.15 s window");
    let ratio = ratio.expect("an active ratio");
    let (low, high) = (
        table.resolved_min_freq_mhz().expect("min"),
        table.max_freq_mhz.expect("max"),
    );
    assert!(
        freq == 0 || (low..=high).contains(&freq),
        "clock {freq} MHz"
    );
    assert!((0.0..=1.0).contains(&ratio), "ratio {ratio}");
    thread::sleep(Duration::from_millis(50));
    if let (Some(freq), Some(ratio)) = sampler.sample_since_last(None) {
        assert!(
            freq == 0 || (low..=high).contains(&freq),
            "clock {freq} MHz"
        );
        assert!((0.0..=1.0).contains(&ratio), "ratio {ratio}");
    }
    let (pct, label) = sampler.sample_cltm_since_last();
    if let Some(pct) = pct {
        assert!((0.0..=100.0).contains(&pct), "CLTM {pct}% {label:?}");
    }
    let freq = sample_gpu_freq_mhz(0.15, Some(&table)).expect("sample_gpu_freq_mhz");
    assert!(
        freq == 0 || (low..=high).contains(&freq),
        "clock {freq} MHz"
    );
    sampler.close();
    assert!(sampler.available(), "a closed sampler subscribes again");
}

#[test]
fn live_energy_totals_never_fall() {
    let sampler = IoReportEnergySampler::new();
    let (ok, gpu, pkg) = sampler.sample_cumulative_breakdown();
    if !ok {
        eprintln!("skip: IOReport Energy Model did not subscribe");
        return;
    }
    thread::sleep(Duration::from_millis(200));
    let (ok_after, gpu_after, pkg_after) = sampler.sample_cumulative_breakdown();
    assert!(ok_after);
    let (gpu, pkg, gpu_after, pkg_after) = (
        gpu.expect("gpu"),
        pkg.expect("pkg"),
        gpu_after.expect("gpu"),
        pkg_after.expect("pkg"),
    );
    assert!(
        gpu_after >= gpu && pkg_after >= pkg,
        "{gpu}->{gpu_after} {pkg}->{pkg_after}"
    );
    assert!(pkg_after >= gpu_after, "the package includes the GPU");
    assert!(sampler.sample_cumulative_joules().0);
}

#[test]
fn live_power_reader_gives_watts_on_the_second_read() {
    if !IoReportEnergySampler::shared()
        .sample_cumulative_breakdown()
        .0
    {
        eprintln!("skip: IOReport Energy Model did not subscribe");
        return;
    }
    let reader = IoReportLivePowerReader::new();
    assert_eq!(
        reader.read_gpu_w(),
        None,
        "the first read only sets the baseline"
    );
    thread::sleep(Duration::from_millis(100));
    let gpu = reader.read_gpu_w().expect("GPU watts on the second read");
    let pkg = reader.read_package_w().expect("package watts (cached)");
    assert!(gpu >= 0.0 && pkg >= gpu, "GPU {gpu} W, package {pkg} W");
}
