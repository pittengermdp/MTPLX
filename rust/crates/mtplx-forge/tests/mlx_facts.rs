//! What MLX itself writes, against `rust/tools/forge/record.py`'s recordings:
//! the safetensors layout, the golden `mx.quantize` bytes, and the synthetic
//! sources.

use std::fs;
use std::path::{Path, PathBuf};

use mtplx_forge::safetensors::{Dtype, Tensor, mlx_file_order, write_mlx};
use mtplx_forge::synth::{bf16_tensor, write_source};
use mtplx_forge::tensor::quantize;
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture(name: &str) -> Value {
    serde_json::from_str(&fs::read_to_string(fixtures().join(name)).expect("fixture"))
        .expect("fixture parses")
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("mtplx-forge")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch");
    dir
}

fn hex(bytes: &[u8]) -> String {
    mtplx_forge::audit::hex(bytes)
}

fn sha256(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
        .collect()
}

fn shape(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .expect("shape")
        .iter()
        .map(|d| usize::try_from(d.as_u64().expect("dim")).expect("usize"))
        .collect()
}

#[test]
fn mixed_dtype_file_matches_mlx() {
    let recorded = fixture("save_mixed.json");
    let tensors: Vec<(String, Tensor)> = recorded["insertion"]
        .as_array()
        .expect("insertion")
        .iter()
        .map(|item| {
            (
                item["key"].as_str().expect("key").to_string(),
                Tensor {
                    dtype: Dtype::from_name(item["dtype"].as_str().expect("dtype")).expect("dtype"),
                    shape: shape(&item["shape"]),
                    data: unhex(item["hex"].as_str().expect("hex")),
                },
            )
        })
        .collect();
    let path = scratch("mixed").join("mixed.safetensors");
    write_mlx(&path, &tensors, &[("format", "mlx")]).expect("write");
    let raw = fs::read(&path).expect("read");
    let size = usize::try_from(u64::from_le_bytes(raw[..8].try_into().expect("8"))).expect("size");
    assert_eq!(
        std::str::from_utf8(&raw[8..8 + size]).expect("utf8"),
        recorded["header"].as_str().expect("header")
    );
    assert_eq!(raw.len() as u64, recorded["bytes"].as_u64().expect("bytes"));
    assert_eq!(sha256(&raw), recorded["sha256"].as_str().expect("sha"));
}

#[test]
fn file_order_matches_mlx_for_the_35b_tree() {
    let tree = fixture("tree_35b.json");
    let keys: Vec<&str> = tree["post"]
        .as_array()
        .expect("post")
        .iter()
        .map(|entry| entry[0].as_str().expect("key"))
        .collect();
    let expected: Vec<usize> = fixture("save_order.json")["file_order"]
        .as_array()
        .expect("order")
        .iter()
        .map(|i| usize::try_from(i.as_u64().expect("index")).expect("usize"))
        .collect();
    assert_eq!(mlx_file_order(&keys), expected);
}

#[test]
fn quantize_matches_the_golden_bytes() {
    let golden = fixture("quantize_golden.json");
    assert_eq!(
        golden["mlx_version"], "0.32.2",
        "the fixture pins MLX 0.32.2"
    );
    let weight = bf16_tensor(
        golden["input"]["key"].as_str().expect("key"),
        &shape(&golden["input"]["shape"]),
    );
    for case in golden["cases"].as_array().expect("cases") {
        let bits = i32::try_from(case["bits"].as_i64().expect("bits")).expect("i32");
        let group = i32::try_from(case["group_size"].as_i64().expect("group")).expect("i32");
        let (codes, scales, biases) = quantize(&weight, bits, group).expect("quantize");
        for (name, tensor) in [("weight", codes), ("scales", scales), ("biases", biases)] {
            assert_eq!(
                tensor.dtype.name(),
                case[name]["dtype"],
                "{bits}/{group} {name}"
            );
            assert_eq!(
                tensor.shape,
                shape(&case[name]["shape"]),
                "{bits}/{group} {name}"
            );
            assert_eq!(
                sha256(&tensor.data),
                case[name]["sha256"],
                "{bits}/{group} {name}"
            );
        }
    }
}

#[test]
fn synthetic_sources_match_the_recorded_files() {
    for layout in ["hub", "bmm"] {
        let manifest = fixture(&format!("tiny/{layout}/manifest.json"));
        let root = scratch(&format!("source-{layout}")).join("tiny-src");
        write_source(&manifest, &root).expect("source");
        let digests = fixture(&format!("tiny/{layout}/source_sha256.json"));
        for (name, digest) in digests.as_object().expect("digests") {
            let bytes = fs::read(root.join(name)).expect("source file");
            assert_eq!(
                sha256(&bytes),
                digest.as_str().expect("sha"),
                "{layout} {name}"
            );
        }
    }
}
