//! Decode, resample and preprocess against Python: the fixtures
//! `tools/vision/make_fixtures.py` writes from Pillow and
//! `vision/processing.py` (`tests/fixtures`, or `MTPLX_VISION_FIXTURES`).
//! Every case must give Python's bytes; each failure is listed.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use mtplx_vision::preprocess::{image_pad_token_count, smart_resize};
use mtplx_vision::resample::bicubic_resize;
use mtplx_vision::{Grid, PreprocessConfig, RgbImage, decode_image, preprocess_image};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixtures() -> Option<PathBuf> {
    let dir = std::env::var_os("MTPLX_VISION_FIXTURES").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
        PathBuf::from,
    );
    if dir.join("decode/cases.json").is_file() {
        Some(dir)
    } else {
        eprintln!("skipped: no fixtures at {}", dir.display());
        None
    }
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn int(value: &Value) -> u32 {
    value
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or_else(|| panic!("not a u32: {value}"))
}

fn cases(path: &Path) -> Vec<Value> {
    read_json(path).as_array().cloned().unwrap_or_default()
}

/// Where two byte strings first differ, and how many bytes differ.
fn differ(got: &[u8], want: &[u8]) -> Option<String> {
    if got == want {
        return None;
    }
    let count = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let first = got.iter().zip(want).position(|(a, b)| a != b);
    Some(format!(
        "{} vs {} bytes, {count} differ, first at {first:?}",
        got.len(),
        want.len()
    ))
}

#[test]
fn bicubic_resize_equals_pillow() {
    let Some(dir) = fixtures() else { return };
    let dir = dir.join("resample");
    let mut failures = Vec::new();
    for case in cases(&dir.join("cases.json")) {
        let name = case["name"].as_str().unwrap_or_default();
        let image = RgbImage {
            width: int(&case["in_w"]),
            height: int(&case["in_h"]),
            pixels: read(&dir.join(case["input"].as_str().unwrap_or_default())),
        };
        let got = bicubic_resize(&image, int(&case["out_w"]), int(&case["out_h"]));
        let want = read(&dir.join(case["output"].as_str().unwrap_or_default()));
        if let Some(why) = differ(&got.pixels, &want) {
            failures.push(format!("{name}: {why}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn smart_resize_and_bounds_equal_python() {
    let Some(dir) = fixtures() else { return };
    let dir = dir.join("preprocess");
    let mut failures = Vec::new();
    for case in cases(&dir.join("smart_resize.json")) {
        let get = |key: &str| case[key].as_u64().unwrap_or_default();
        let got = smart_resize(
            get("height"),
            get("width"),
            get("factor"),
            get("min_pixels"),
            get("max_pixels"),
        )
        .ok()
        .map(|(h, w)| serde_json::json!([h, w]));
        let want = Some(case["result"].clone()).filter(|v| !v.is_null());
        if got != want {
            failures.push(format!("{case}: {got:?}"));
        }
    }
    for case in cases(&dir.join("bounds.json")) {
        let got = mtplx_vision::preprocess::pixel_bounds(&case["config"]).ok();
        let want = Some((
            case["min_pixels"].as_u64().unwrap_or_default(),
            case["max_pixels"].as_u64().unwrap_or_default(),
        ));
        if got != want {
            failures.push(format!("bounds {case}: {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn preprocess_equals_python() {
    let Some(dir) = fixtures() else { return };
    let dir = dir.join("preprocess");
    let mut failures = Vec::new();
    for case in cases(&dir.join("cases.json")) {
        let name = case["name"].as_str().unwrap_or_default();
        let image = RgbImage {
            width: int(&case["in_w"]),
            height: int(&case["in_h"]),
            pixels: read(&dir.join(case["input"].as_str().unwrap_or_default())),
        };
        let config = PreprocessConfig::from_json(&case["config"])
            .unwrap_or_else(|e| panic!("{name}: config: {e}"));
        let (patches, grid) =
            preprocess_image(&image, &config).unwrap_or_else(|e| panic!("{name}: {e}"));
        let want_grid = Grid::new(
            int(&case["grid"][0]),
            int(&case["grid"][1]),
            int(&case["grid"][2]),
        );
        if grid != want_grid {
            failures.push(format!("{name}: grid {grid:?}, want {want_grid:?}"));
            continue;
        }
        if image_pad_token_count(grid, 2) != case["pad_count"].as_u64().unwrap_or_default() {
            failures.push(format!("{name}: pad count"));
        }
        let cols = case["cols"].as_u64().unwrap_or_default();
        let rows = case["rows"].as_u64().unwrap_or_default();
        if patches.len() as u64 != rows * cols {
            failures.push(format!(
                "{name}: {} values for {rows} x {cols}",
                patches.len()
            ));
            continue;
        }
        let bytes: Vec<u8> = patches.iter().flat_map(|v| v.to_le_bytes()).collect();
        let digest = Sha256::digest(&bytes)
            .iter()
            .fold(String::new(), |mut hex, b| {
                let _ = write!(hex, "{b:02x}");
                hex
            });
        if digest != case["patches_sha256"].as_str().unwrap_or_default() {
            let detail = case["patches"]
                .as_str()
                .and_then(|file| differ(&bytes, &read(&dir.join(file))))
                .unwrap_or_default();
            failures.push(format!("{name}: patches differ {detail}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn decode_equals_pillow() {
    let Some(dir) = fixtures() else { return };
    let dir = dir.join("decode");
    let mut failures = Vec::new();
    for case in cases(&dir.join("cases.json")) {
        let name = case["name"].as_str().unwrap_or_default();
        let data = read(&dir.join(case["file"].as_str().unwrap_or_default()));
        let got = decode_image(&data);
        match (case["ok"].as_bool() == Some(true), got) {
            (true, Ok(image)) => {
                let want = read(&dir.join(case["rgb"].as_str().unwrap_or_default()));
                let size = (int(&case["width"]), int(&case["height"]));
                if (image.width, image.height) != size {
                    failures.push(format!(
                        "{name}: {}x{}, want {size:?}",
                        image.width, image.height
                    ));
                } else if let Some(why) = differ(&image.pixels, &want) {
                    failures.push(format!("{name}: {why}"));
                }
            }
            (true, Err(error)) => failures.push(format!("{name}: refused: {error}")),
            (false, Ok(_)) => failures.push(format!("{name}: decoded; Python refuses it")),
            (false, Err(error)) => {
                let kind = if error.to_string().contains("per side") {
                    "dims"
                } else {
                    "decode"
                };
                if Some(kind) != case["error"].as_str() {
                    failures.push(format!("{name}: refused as {kind}: {error}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
