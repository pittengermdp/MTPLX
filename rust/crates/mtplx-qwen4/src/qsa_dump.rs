//! `MTPLX_QWEN4_QSA_SELECTION_DUMP=<directory>`: a measuring instrument.
//!
//! It writes the block selection of every prefill chunk that takes the sparse
//! lane (`_qsa_large_prefill_enabled`), one file per attention layer:
//! `sel_NNNNNN.safetensors`, numbered in call order. Each file holds `ids`
//! (int32 `[rows, 512]`), `valid` (bool, same shape), and the chunk's `start`,
//! `rows` and `total` as metadata. The selection written is the one the
//! forward attends over:
//! - a tier's blocks when a tier serves the chunk;
//! - otherwise the eager selection the oracle's mask is built from.
//!
//! `rust/tools/parity/selection_dump_ref.py` writes Python's selection in the
//! same form. `rust/tools/parity/compare_selection.py` lines the two up.
//!
//! A diagnostic only. It evaluates the selection in the middle of a forward,
//! so it is never read unless the variable is set, and a run with it set is
//! not a speed measurement.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mtplx_mlx::mlx_rs::Array;

use crate::qsa_lanes::Blocks;
use crate::{Error, Result};

/// The directory the selections go to.
pub const ENV: &str = "MTPLX_QWEN4_QSA_SELECTION_DUMP";

static DIR: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
    std::env::var_os(ENV)
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
});

/// The next file's number, process-wide.
static NEXT: AtomicU64 = AtomicU64::new(0);

/// Whether the variable names a directory (read once).
pub(crate) fn armed() -> bool {
    DIR.is_some()
}

/// Write one chunk's selection when the dump is armed.
///
/// # Errors
///
/// Fails when the directory or the file cannot be written.
pub(crate) fn write(blocks: &Blocks, start: i32, rows: i32, total: i32) -> Result<()> {
    match DIR.as_deref() {
        Some(dir) => write_to(dir, blocks, start, rows, total),
        None => Ok(()),
    }
}

fn write_to(dir: &Path, blocks: &Blocks, start: i32, rows: i32, total: i32) -> Result<()> {
    std::fs::create_dir_all(dir)
        .map_err(|error| Error::Config(format!("{}: {error}", dir.display())))?;
    let path = dir.join(format!(
        "sel_{:06}.safetensors",
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let metadata = HashMap::from([
        ("start".to_owned(), start.to_string()),
        ("rows".to_owned(), rows.to_string()),
        ("total".to_owned(), total.to_string()),
    ]);
    Array::save_safetensors(
        [("ids", &blocks.ids), ("valid", &blocks.valid)],
        &metadata,
        &path,
    )
    .map_err(|error| Error::Config(format!("{}: {error}", path.display())))
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::{Array, Dtype};

    use super::write_to;
    use crate::qsa_lanes::Blocks;

    #[test]
    fn a_selection_round_trips_with_its_chunk() -> crate::Result<()> {
        let dir = std::env::temp_dir().join(format!("mtplx-qsa-dump-{}", std::process::id()));
        let blocks = Blocks {
            ids: Array::from_slice(&[3_i32, 7, 0, 1, 2, 9], &[2, 3]),
            valid: Array::from_slice(&[true, true, false, true, true, true], &[2, 3]),
        };
        write_to(&dir, &blocks, 4096, 2, 4098)?;
        write_to(&dir, &blocks, 6144, 2, 6146)?;
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .map_err(|error| crate::Error::Config(error.to_string()))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .collect();
        files.sort();
        assert_eq!(files.len(), 2);
        let (arrays, metadata) = Array::load_safetensors_with_metadata(&files[1])
            .map_err(|error| crate::Error::Config(error.to_string()))?;
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(metadata["start"], "6144");
        assert_eq!(metadata["rows"], "2");
        assert_eq!(metadata["total"], "6146");
        assert_eq!(arrays["ids"].dtype(), Dtype::Int32);
        assert_eq!(arrays["ids"].as_slice::<i32>(), [3, 7, 0, 1, 2, 9]);
        assert_eq!(
            arrays["valid"].as_slice::<bool>(),
            [true, true, false, true, true, true]
        );
        Ok(())
    }
}
