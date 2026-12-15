//! The tower against Python's, bit for bit, on the fixture
//! `rust/tools/vision/make_tower_fixture.py` writes: a two-block tower whose
//! weights and inputs both sides draw from MLX's generator with the same keys.

use std::collections::HashMap;
use std::path::PathBuf;

use mtplx_mlx::mlx_rs::{Array, Dtype, random};
use mtplx_vision::Grid;
use mtplx_vision::tower::{Tower, TowerConfig};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    weight_seed: u64,
    input_seed: u64,
    input_low: f32,
    input_high: f32,
    scales: HashMap<String, [f32; 2]>,
    vision_config: serde_json::Value,
    tensors: Vec<TensorSpec>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct TensorSpec {
    name: String,
    shape: Vec<i32>,
    kind: String,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    grids: Vec<[u32; 3]>,
    input_index: u64,
    rows: i32,
    output: String,
    output_shape: Vec<i32>,
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures-tower")
}

fn load_fixture() -> Fixture {
    let text = std::fs::read_to_string(fixture_dir().join("cases.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// `draw` in the generator: normal draws from key `weight_seed + index`,
/// times the kind's scale, plus its offset for a norm, in bf16.
fn draw(fixture: &Fixture, index: u64, spec: &TensorSpec) -> Array {
    let key = random::key(fixture.weight_seed + index).unwrap();
    let n = random::normal::<f32>(&spec.shape[..], None, None, &key).unwrap();
    let [scale, offset] = fixture.scales[&spec.kind];
    let scaled = n.multiply(Array::from_f32(scale)).unwrap();
    let value = if spec.kind == "norm" {
        scaled.add(Array::from_f32(offset)).unwrap()
    } else {
        scaled
    };
    value.as_dtype(Dtype::Bfloat16).unwrap()
}

fn tower(fixture: &Fixture) -> Tower {
    let tensors = fixture
        .tensors
        .iter()
        .zip(0_u64..)
        .map(|(spec, index)| (spec.name.clone(), draw(fixture, index, spec)))
        .collect();
    let config = TowerConfig::from_vision_config(&fixture.vision_config).unwrap();
    Tower::from_tensors(config, tensors).unwrap()
}

fn bf16_bytes(array: &Array) -> Vec<u8> {
    let bits = array.view::<u16>().unwrap();
    bits.eval().unwrap();
    bits.as_slice::<u16>()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

#[test]
fn tower_rows_equal_python_bit_for_bit() {
    let fixture = load_fixture();
    let tower = tower(&fixture);
    let width = 3 * 2 * 16 * 16;
    for case in &fixture.cases {
        let key = random::key(fixture.input_seed + case.input_index).unwrap();
        let pixel_values = random::uniform::<f32, f32>(
            fixture.input_low,
            fixture.input_high,
            &[case.rows, width][..],
            &key,
        )
        .unwrap();
        let grids: Vec<Grid> = case
            .grids
            .iter()
            .map(|&[t, h, w]| Grid::new(t, h, w))
            .collect();
        let rows = tower.forward(&pixel_values, &grids).unwrap();
        assert_eq!(rows.shape(), &case.output_shape[..], "{}", case.name);
        assert_eq!(rows.dtype(), Dtype::Bfloat16, "{}", case.name);
        let expected = std::fs::read(fixture_dir().join(&case.output)).unwrap();
        let got = bf16_bytes(&rows);
        assert_eq!(got.len(), expected.len(), "{}", case.name);
        let differing = got
            .chunks(2)
            .zip(expected.chunks(2))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            differing, 0,
            "{}: {differing} rows elements differ from Python",
            case.name
        );
    }
}

#[test]
fn tower_refuses_grids_that_do_not_cover_the_input() {
    let fixture = load_fixture();
    let tower = tower(&fixture);
    let pixel_values = Array::zeros::<f32>(&[24, 1536]).unwrap();
    assert!(tower.forward(&pixel_values, &[Grid::new(1, 4, 4)]).is_err());
    assert!(tower.forward(&pixel_values, &[Grid::new(1, 3, 8)]).is_err());
    assert!(tower.forward(&pixel_values, &[]).is_err());
}

#[test]
fn tower_refuses_a_missing_or_extra_tensor() {
    let fixture = load_fixture();
    let config = TowerConfig::from_vision_config(&fixture.vision_config).unwrap();
    let mut tensors: HashMap<String, Array> = fixture
        .tensors
        .iter()
        .zip(0_u64..)
        .map(|(spec, index)| (spec.name.clone(), draw(&fixture, index, spec)))
        .collect();
    let mut extra = tensors.clone();
    extra.insert(
        "deepstack_merger_list.0.norm.weight".into(),
        Array::from_f32(1.0),
    );
    assert!(Tower::from_tensors(config.clone(), extra).is_err());
    tensors.remove("blocks.1.attn.proj.bias");
    assert!(Tower::from_tensors(config, tensors).is_err());
}
