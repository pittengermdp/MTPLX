//! The M-RoPE table and the bank's keyed view against Python: the
//! `mrope/` and `keys/` fixtures `tools/vision/make_fixtures.py` writes from
//! `vision/mrope.py`, `vision/splice.py` and `server/openai.py`.

use std::path::{Path, PathBuf};

use mtplx_vision::Grid;
use mtplx_vision::keys::{
    KeyedImage, bank_key_ids, clamp_outside_spans, image_digest, image_key_runs,
    image_safe_restore_len, image_spans, unkeyed_ids,
};
use mtplx_vision::mrope::build_mrope_positions;
use serde_json::{Value, json};

fn fixtures() -> PathBuf {
    std::env::var_os("MTPLX_VISION_FIXTURES").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
        PathBuf::from,
    )
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn ids(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| v.as_i64().unwrap_or_else(|| panic!("not an id: {v}")))
        .collect()
}

fn sizes(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or_else(|| panic!("not a size: {v}"))
        })
        .collect()
}

fn grids(value: &Value) -> Vec<Grid> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .map(|g| {
            let n = |i: usize| {
                g[i].as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or_else(|| panic!("not a grid: {g}"))
            };
            Grid::new(n(0), n(1), n(2))
        })
        .collect()
}

fn spans_json(spans: Option<Vec<(usize, usize)>>) -> Value {
    spans.map_or(Value::Null, |spans| {
        spans.into_iter().map(|(a, b)| json!([a, b])).collect()
    })
}

#[test]
fn mrope_tables_equal_python() {
    let cases = read_json(&fixtures().join("mrope/cases.json"));
    let mut failures = Vec::new();
    for case in cases.as_array().into_iter().flatten() {
        let name = case["name"].as_str().unwrap_or_default();
        let got = build_mrope_positions(
            &ids(&case["ids"]),
            case["image_token_id"].as_i64().unwrap_or_default(),
            case["video_token_id"].as_i64(),
            &grids(&case["image_grids"]),
            u32::try_from(case["spatial_merge_size"].as_u64().unwrap_or(2)).unwrap_or(2),
            i32::try_from(case["start_pos"].as_i64().unwrap_or_default()).unwrap_or(0),
        );
        let got = got.map_or((Value::Null, Value::Null), |(table, delta)| {
            let axis = |a: usize| table.iter().map(|row| row[a]).collect::<Vec<_>>();
            (json!([axis(0), axis(1), axis(2)]), json!(delta))
        });
        if got != (case["table"].clone(), case["delta"].clone()) {
            failures.push(format!("{name}: {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn keyed_view_equals_python() {
    let keys = read_json(&fixtures().join("keys/cases.json"));
    let mut failures = Vec::new();
    for case in keys["digest"].as_array().into_iter().flatten() {
        let hex = case["bytes_hex"].as_str().unwrap_or_default();
        let raw: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap_or(0))
            .collect();
        if Some(image_digest(&raw)) != case["digest"].as_u64() {
            failures.push(format!("digest of {} bytes", raw.len()));
        }
    }
    for case in keys["bank_keys"].as_array().into_iter().flatten() {
        let images: Vec<KeyedImage> = case["digests"]
            .as_array()
            .into_iter()
            .flatten()
            .zip(sizes(&case["pad_counts"]))
            .zip(grids(&case["grids"]))
            .map(|((digest, pads), grid)| KeyedImage {
                digest: digest.as_u64().unwrap_or_default(),
                pads,
                grid,
            })
            .collect();
        let mrope = case["scheme"].as_str() == Some("qwen4_mrope");
        let got = bank_key_ids(
            &ids(&case["prompt_ids"]),
            case["image_pad_id"].as_i64().unwrap_or_default(),
            &images,
            mrope,
        );
        let want = Some(ids(&case["keyed"])).filter(|_| !case["keyed"].is_null());
        if got != want {
            failures.push(format!(
                "bank keys {} {:?}",
                case["scheme"], case["pad_counts"]
            ));
        }
    }
    for case in keys["spans"].as_array().into_iter().flatten() {
        let got = spans_json(image_spans(
            &ids(&case["ids"]),
            case["image_pad_id"].as_i64().unwrap_or_default(),
            &sizes(&case["pad_counts"]),
        ));
        if got != case["spans"] {
            failures.push(format!("spans: {got}"));
        }
    }
    for case in keys["clamp"].as_array().into_iter().flatten() {
        let spans: Vec<(usize, usize)> = case["spans"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|s| (sizes(s)[0], sizes(s)[1]))
            .collect();
        let matched = sizes(&json!([case["matched"]]))[0];
        if json!(clamp_outside_spans(matched, &spans)) != case["result"] {
            failures.push(format!("clamp {matched}"));
        }
    }
    for case in keys["safe_restore"].as_array().into_iter().flatten() {
        let matched = sizes(&json!([case["matched"]]))[0];
        let reforwards = case["reforwards_last_token"].as_bool().unwrap_or_default();
        let got = image_safe_restore_len(&ids(&case["keyed_ids"]), matched, reforwards);
        if json!(got) != case["result"] {
            failures.push(format!("safe restore {matched} {reforwards}: {got}"));
        }
    }
    for case in keys["runs"].as_array().into_iter().flatten() {
        let got = spans_json(Some(image_key_runs(&ids(&case["keyed_ids"]))));
        if got != case["runs"] {
            failures.push(format!("runs: {got}"));
        }
    }
    for case in keys["unkeyed"].as_array().into_iter().flatten() {
        let got = unkeyed_ids(
            &ids(&case["keyed_ids"]),
            case["image_pad_id"].as_i64().unwrap_or_default(),
        );
        if got != ids(&case["ids"]) {
            failures.push("unkeyed".to_owned());
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
