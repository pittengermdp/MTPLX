//! Contract test: the Rust pacing hook against what Python's
//! `_apply_thermal_pacing_delay` recorded over the same virtual clock.
//!
//! `rust/tools/contract/pacing/record.py` drives Python's hook for each
//! scenario with `generation`'s `time` faked — `perf_counter` reads a
//! virtual clock, `sleep` records the stretch and advances the clock by
//! exactly the double it was given — and with the scenario's pacing reader
//! and abort check, then records the sleeps asked for and the value
//! returned. This test replays the same scenarios against the Rust port
//! over the same virtual clock and compares the sleeps and the return
//! value, as the other contract fixtures write floats: Python `repr`
//! strings, compared as strings, so the recorded doubles — which carry
//! the clock's own rounding through the slice arithmetic — match the
//! replayed ones bit for bit. The two caps the function ran with are the
//! port's constants.
//!
//! The `inert-default` scenario pins the port's default across the language
//! boundary: Python resolves its real reader over an unconfigured overdrive
//! module, the Rust replay reads the process-wide delay `mtplx-thermal`
//! publishes, and both sleep nothing.

use std::cell::{Cell, RefCell};
use std::fs;
use std::path::{Path, PathBuf};

use mtplx_engine::{
    MAX_THERMAL_PACING_DELAY_MS, THERMAL_PACING_ABORT_SLICE_S, apply_thermal_pacing_delay,
};
use serde_json::Value;

/// The recorder's virtual clock start (its `CLOCK_START`).
const CLOCK_START: f64 = 1000.0;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/contract/pacing/fixtures")
}

/// Python's `repr` of a float: the shortest round-trip digits, fixed
/// notation for a decimal point in (-4, 16], scientific otherwise (the same
/// helper the gpu and readers contracts carry).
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

/// A recorded float: its `repr` text, parsed (Rust's float parse is
/// correctly rounded, so `nan`/`inf` and the long slice digits come back
/// as the doubles Python recorded).
fn float(value: &Value) -> Option<f64> {
    value.as_str().map(|text| {
        text.parse()
            .unwrap_or_else(|_| panic!("a float repr: {text:?}"))
    })
}

/// The recorder's `FakeClock`: virtual seconds, and the stretches the hook
/// asked to sleep, as the doubles it was given.
struct Fake {
    now: Cell<f64>,
    sleeps: RefCell<Vec<f64>>,
}

impl Fake {
    fn new() -> Self {
        Self {
            now: Cell::new(CLOCK_START),
            sleeps: RefCell::new(Vec::new()),
        }
    }

    fn sleep(&self, seconds: f64) {
        self.sleeps.borrow_mut().push(seconds);
        self.now.set(self.now.get() + seconds);
    }
}

/// The scenario's pacing reader: nothing (Python's unresolved reader), the
/// process-wide delay the Rust port reads (the recorded default is inert),
/// or a fixed value.
fn pacing_of(fixture: &Value) -> Option<Box<dyn Fn() -> f64>> {
    match fixture["pacing"]["kind"].as_str().unwrap_or_default() {
        "none" => None,
        "resolve" => Some(Box::new(mtplx_thermal::active_pacing_delay_ms)),
        _ => {
            let ms = float(&fixture["pacing"]["ms"]).expect("a recorded pacing delay");
            Some(Box::new(move || ms))
        }
    }
}

/// The scenario's abort check: `None` where the recorder passed no
/// `abort_check`, else the kind's check over its call count.
fn abort_of(fixture: &Value) -> Option<Box<dyn Fn() -> bool>> {
    match fixture["abort"]["kind"].as_str().unwrap_or_default() {
        "none" => None,
        "immediate" => Some(Box::new(|| true)),
        "after" => {
            let wanted = fixture["abort"]["calls"].as_u64().unwrap_or_default();
            let seen = Cell::new(0u64);
            Some(Box::new(move || {
                let calls = seen.get();
                seen.set(calls + 1);
                calls >= wanted
            }))
        }
        _ => Some(Box::new(|| false)),
    }
}

/// Every recorded scenario, replayed: the same sleeps and the same returned
/// delay, repr for repr, and the caps the port carries as constants.
#[test]
fn the_recorded_pacing_scenarios_sleep_identically() {
    let index: Vec<String> = serde_json::from_str(
        &fs::read_to_string(fixtures().join("index.json")).expect("index.json reads"),
    )
    .expect("index.json is the scenario list");
    assert!(!index.is_empty(), "the recorder left no scenarios");
    for name in &index {
        let raw = fs::read_to_string(fixtures().join(format!("{name}.json")))
            .unwrap_or_else(|error| panic!("{name}.json: {error}"));
        let fixture: Value = serde_json::from_str(&raw).unwrap_or_else(|error| {
            panic!("{name}.json is not JSON: {error}");
        });
        assert_eq!(fixture["name"].as_str(), Some(name.as_str()), "{name}");
        assert_eq!(
            float(&fixture["caps"]["max_ms"]).map(f64::to_bits),
            Some(MAX_THERMAL_PACING_DELAY_MS.to_bits()),
            "{name}: the hard cap moved"
        );
        assert_eq!(
            float(&fixture["caps"]["slice_s"]).map(f64::to_bits),
            Some(THERMAL_PACING_ABORT_SLICE_S.to_bits()),
            "{name}: the abort slice moved"
        );

        let pacing = pacing_of(&fixture);
        let abort = abort_of(&fixture);
        let abort_ref: Option<&dyn Fn() -> bool> =
            abort.as_ref().map(|abort| -> &dyn Fn() -> bool { abort });
        let fake = Fake::new();
        let returned =
            apply_thermal_pacing_delay(pacing, abort_ref, || fake.now.get(), &mut |seconds| {
                fake.sleep(seconds);
            });

        let expected_sleeps: Vec<String> = fixture["sleeps"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no recorded sleeps"))
            .iter()
            .map(|sleep| {
                sleep
                    .as_str()
                    .unwrap_or_else(|| panic!("{name}: a sleep repr"))
                    .to_owned()
            })
            .collect();
        let got_sleeps: Vec<String> = std::mem::take(&mut *fake.sleeps.borrow_mut())
            .iter()
            .map(|seconds| py_repr(*seconds))
            .collect();
        assert_eq!(got_sleeps, expected_sleeps, "{name}: the sleeps moved");
        assert_eq!(
            py_repr(returned),
            fixture["returned"]
                .as_str()
                .unwrap_or_else(|| panic!("{name}: no recorded return")),
            "{name}: the returned delay moved"
        );
    }
    println!("compared {} pacing scenarios", index.len());
}
