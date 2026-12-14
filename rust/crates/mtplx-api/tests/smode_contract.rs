//! S-Mode's compute mode against what the Python server does, recorded by
//! `rust/tools/contract/smode/record.py`: parsing a mode, the per-request
//! check (status, error body and stderr warnings), the `smode_runtime` block
//! and the profile digest.

use std::path::PathBuf;

use mtplx_api::compute_mode::{
    ComputeMode, ProfileIdentity, check_fields_with, profile_digest, smode_runtime,
};
use serde_json::Value;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/contract/smode/fixtures/smode.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("parsing {}: {error}", path.display()))
}

fn cases<'a>(document: &'a Value, key: &str) -> &'a [Value] {
    document[key]
        .as_array()
        .map_or_else(|| panic!("the fixture has no {key} list"), Vec::as_slice)
}

fn text<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(Value::as_str)
}

fn mode(name: &str) -> ComputeMode {
    ComputeMode::from_name(name).unwrap_or_else(|| panic!("{name} is not a mode"))
}

#[test]
fn parse_matches_python() {
    let document = fixture();
    let parse = cases(&document, "parse");
    assert!(parse.len() >= 40, "{} parse cases", parse.len());
    for case in parse {
        let got = ComputeMode::from_value(&case["value"]);
        match (text(case, "mode"), text(case, "error")) {
            (Some(wire), None) => {
                assert_eq!(got.map(ComputeMode::wire_name), Ok(wire), "{case}");
            }
            (None, Some(error)) => assert_eq!(got, Err(error.to_owned()), "{case}"),
            _ => panic!("a parse case needs a mode or an error: {case}"),
        }
    }
}

#[test]
fn request_check_matches_python() {
    let document = fixture();
    let requests = cases(&document, "requests");
    assert!(requests.len() >= 60, "{} request cases", requests.len());
    for case in requests {
        let loaded = mode(text(case, "loaded").unwrap_or_default());
        let mut warnings = Vec::new();
        let body = case["body"].as_object().cloned().unwrap_or_default();
        let outcome = check_fields_with(loaded, &body, &mut |line| warnings.push(line));
        let status = case["status"].as_u64().unwrap_or_default();
        match outcome {
            Ok(()) => assert_eq!(status, 200, "{case}"),
            Err(error) => {
                assert_eq!(u64::from(error.status), status, "{case}");
                assert_eq!(error.body(), case["response"], "{case}");
            }
        }
        let expected: Vec<&str> = case["stderr"]
            .as_array()
            .map(|lines| lines.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        assert_eq!(warnings, expected, "{case}");
    }
}

#[test]
fn smode_runtime_matches_python() {
    let document = fixture();
    for case in cases(&document, "smode_runtime") {
        let args = &case["args"];
        let loaded = ComputeMode::from_value(&args["compute_mode"])
            .unwrap_or_else(|error| panic!("{error}: {case}"));
        let got = smode_runtime(
            loaded,
            text(args, "speculation_active"),
            text(args, "attention_quant_active"),
            text(args, "kv_quant_active").unwrap_or_default(),
            text(args, "ngram_table_active").unwrap_or_default(),
        );
        assert_eq!(got, case["result"], "{case}");
    }
}

#[test]
fn profile_digest_matches_python() {
    let document = fixture();
    for case in cases(&document, "profile_digest") {
        let args = &case["args"];
        let identity = ProfileIdentity {
            model_path: text(args, "model_path").unwrap_or_default(),
            backend_id: text(args, "backend_id").unwrap_or_default(),
            compute_mode: ComputeMode::Lossless,
            paged_kv_quantization: text(args, "paged_kv_quantization").unwrap_or_default(),
            precision: text(args, "precision").unwrap_or_default(),
            attention_quant: text(args, "attention_quant").unwrap_or_default(),
        };
        assert_eq!(
            Some(profile_digest(&identity).as_str()),
            text(case, "digest"),
            "{case}"
        );
    }
}
