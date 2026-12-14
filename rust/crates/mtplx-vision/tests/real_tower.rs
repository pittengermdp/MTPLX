//! The real pack's tower against Python's rows, byte for byte, on the record
//! `rust/tools/vision/tower_rows_ref.py` writes: the same float32 patches
//! through the Rust tower. Runs only when `MTPLX_VISION_TOWER_ROWS` names
//! that record's directory (it loads the pack's tower, so it belongs in an
//! MP-M5 window); skipped otherwise.

use std::path::{Path, PathBuf};

use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_vision::Grid;
use mtplx_vision::tower::Tower;
use serde::Deserialize;

#[derive(Deserialize)]
struct Record {
    pack: PathBuf,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    grid: [u32; 3],
    patches: String,
    patches_shape: [i32; 2],
    rows: String,
    rows_shape: Vec<i32>,
}

fn f32s(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn bf16_bits(array: &Array) -> Vec<u16> {
    let bits = array.view::<u16>().expect("a bf16 view");
    bits.eval().expect("evaluates");
    bits.as_slice::<u16>().to_vec()
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[test]
fn real_pack_rows_equal_python() {
    let Some(dir) = std::env::var_os("MTPLX_VISION_TOWER_ROWS").map(PathBuf::from) else {
        eprintln!("skipped: set MTPLX_VISION_TOWER_ROWS to a tower_rows_ref.py record");
        return;
    };
    let text = std::fs::read_to_string(dir.join("cases.json")).expect("the record");
    let record: Record = serde_json::from_str(&text).expect("the record parses");
    let started = std::time::Instant::now();
    let tower = Tower::load(&record.pack).expect("the pack's tower loads");
    eprintln!(
        "tower loaded in {:.1}s, {} bytes resident",
        started.elapsed().as_secs_f64(),
        tower.resident_bytes()
    );
    let mut failures = Vec::new();
    for case in &record.cases {
        let patches = Array::from_slice(&f32s(&dir.join(&case.patches)), &case.patches_shape);
        let [t, h, w] = case.grid;
        let rows = tower
            .forward(&patches, &[Grid::new(t, h, w)])
            .expect("the tower runs");
        assert_eq!(rows.dtype(), Dtype::Bfloat16, "{}", case.name);
        assert_eq!(rows.shape(), &case.rows_shape[..], "{}", case.name);
        let got = bf16_bits(&rows);
        let bytes = std::fs::read(dir.join(&case.rows)).expect("Python's rows");
        let want: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(got.len(), want.len(), "{}", case.name);
        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        let worst = got
            .iter()
            .zip(&want)
            .map(|(&a, &b)| (bf16_value(a) - bf16_value(b)).abs())
            .fold(0.0_f32, f32::max);
        eprintln!(
            "{}: grid {:?}, {} of {} elements differ, largest difference {worst}",
            case.name,
            case.grid,
            differing,
            got.len()
        );
        if differing != 0 {
            failures.push(case.name.clone());
        }
    }
    assert!(failures.is_empty(), "rows differ from Python: {failures:?}");
}
