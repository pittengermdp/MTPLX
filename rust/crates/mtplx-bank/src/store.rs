//! The SSD cold tier: a JSON manifest over content-addressed blobs, so a
//! conversation can resume after its RAM entry was evicted or the server
//! restarted. A tensor is split along the token axis into blocks, so
//! consecutive turns sharing a prefix share their blocks; each distinct
//! block is stored once, under its hash, and the manifest row is the commit
//! point. The store holds bytes only — the engine converts arrays to and
//! from [`TensorBytes`].

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fmt::Write as _;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use xxhash_rust::xxh3::xxh3_64;

use crate::index::{CONTINUE_GAP, Grid, Identity, IndexConfig, common_prefix};
use crate::spans::{RanPlan, ran_at};

/// The on-disk format version a [`Store`] reads and writes. Format 3 adds each
/// checkpoint's prefill plan; a format-2 store still opens (its entries carry
/// no plans, which is what they ran) and is written back as format 3. Any
/// other format is archived on open, so a build that reads only format 2
/// archives a format-3 store instead of misreading its merged checkpoints.
pub const STORE_FORMAT: u32 = 3;

/// The store's directory name under `~/.mtplx`.
pub const STORE_DIR_NAME: &str = "rust-session-bank";

/// A temporary file older than this is garbage from a crashed write.
pub const TEMP_MAX_AGE_SECS: u64 = 3600;

const GIB: u64 = 1 << 30;

/// A temporary file's name suffix gets a per-process counter so two writers
/// never collide.
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// A tensor's element type, as the engine names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    /// One byte, 0 or 1.
    Bool,
    /// One byte, unsigned.
    Uint8,
    /// Four bytes, unsigned.
    Uint32,
    /// Four bytes, signed.
    Int32,
    /// Eight bytes, signed.
    Int64,
    /// Two bytes, IEEE half precision.
    Float16,
    /// Two bytes, bfloat16.
    Bfloat16,
    /// Four bytes, IEEE single precision.
    Float32,
}

impl Dtype {
    /// The element's width in bytes.
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::Uint8 => 1,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Int64 => 8,
            Self::Float16 | Self::Bfloat16 => 2,
        }
    }
}

/// Where a tensor is split for storage: blocks of `block_rows` entries along
/// `axis`, so consecutive turns sharing a prefix share their blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenAxis {
    /// The tensor dimension that holds tokens.
    pub axis: usize,
    /// Entries per block; the last block may be shorter.
    pub block_rows: usize,
}

/// One tensor as raw bytes: row-major little-endian, with `bytes.len()`
/// equal to the product of `shape` times the element's width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorBytes {
    /// The tensor's name.
    pub name: String,
    /// The element type.
    pub dtype: Dtype,
    /// The shape, outermost dimension first.
    pub shape: Vec<usize>,
    /// How the tensor is split along the token axis, if it is.
    pub token_axis: Option<TokenAxis>,
    /// The row-major little-endian bytes.
    pub bytes: Vec<u8>,
}

/// What identifies a stored turn: its tokens, checkpoints and identity, as
/// the manifest records it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryMeta {
    /// The prompt's ids, then the generated ones.
    pub tokens: Vec<i64>,
    /// How many of `tokens` were the prompt.
    pub prompt_len: usize,
    /// Positions with a stored checkpoint, in any order.
    pub checkpoints: Vec<usize>,
    /// The positions among `checkpoints` whose state is not a cold prefill's (a
    /// turn's end, or one taken after an inexact restore): only an inexact
    /// restore resumes from them.
    #[serde(default)]
    pub inexact: Vec<usize>,
    /// The plan each checkpoint's prefill ran, for the checkpoints whose plan
    /// is not [`RanPlan::default`]. An entry written before format 3 has none,
    /// which is what it ran; an entry without plans serializes exactly as it
    /// did in format 2.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plans: Vec<(usize, RanPlan)>,
    /// What a restore must match.
    pub identity: Identity,
    /// The session the turn ran in, if it had one.
    pub session_id: Option<String>,
}

/// The entry's id: lowercase hex of the first 16 bytes of SHA-256 over each
/// token as 8-byte little-endian, then the identity's JSON, then each
/// checkpoint as 8-byte little-endian; and, when there are any, the bytes
/// `inexact` and each inexact checkpoint as 8-byte little-endian, then the
/// bytes `plans` and, per plan, its position and chunk as 8-byte
/// little-endian and whether its last span was a merge as one byte.
#[must_use]
pub fn entry_id(meta: &EntryMeta) -> String {
    let mut hasher = Sha256::new();
    for token in &meta.tokens {
        hasher.update(token.to_le_bytes());
    }
    // A `BTreeMap<String, String>` always serializes; an error here would be
    // a bug, and the id would then simply hash the empty string.
    let identity = serde_json::to_vec(&meta.identity).unwrap_or_default();
    hasher.update(&identity);
    for checkpoint in &meta.checkpoints {
        // `usize` fits a `u64` on every supported target; a wider one would
        // hash as zero rather than panic.
        let value = u64::try_from(*checkpoint).unwrap_or_default();
        hasher.update(value.to_le_bytes());
    }
    if !meta.inexact.is_empty() {
        hasher.update(b"inexact");
        for position in &meta.inexact {
            let value = u64::try_from(*position).unwrap_or_default();
            hasher.update(value.to_le_bytes());
        }
    }
    if !meta.plans.is_empty() {
        hasher.update(b"plans");
        for (position, ran) in &meta.plans {
            let value = u64::try_from(*position).unwrap_or_default();
            hasher.update(value.to_le_bytes());
            let chunk = u64::try_from(ran.chunk).unwrap_or_default();
            hasher.update(chunk.to_le_bytes());
            hasher.update([u8::from(ran.merged)]);
        }
    }
    hex(&hasher.finalize()[..16])
}

/// Lowercase hex of `bytes`.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        // Writing to a `String` cannot fail.
        let _ = write!(out, "{byte:02x}");
        out
    })
}

/// One block's content address: its SHA-256, its size and its xxh3.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BlockRef {
    sha256: String,
    nbytes: u64,
    xxh3: u64,
}

/// Where a stored tensor's blocks live.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorSpec {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    token_axis: Option<TokenAxis>,
    blocks: Vec<BlockRef>,
}

/// One stored entry's manifest row.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Row {
    meta: EntryMeta,
    tensors: Vec<TensorSpec>,
    created: u64,
    last_access: u64,
    corrupt: bool,
}

/// The whole store's manifest.
#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    format: u32,
    entries: BTreeMap<String, Row>,
}

fn empty_manifest() -> Manifest {
    Manifest {
        format: STORE_FORMAT,
        entries: BTreeMap::new(),
    }
}

/// The store's budgets and location.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreConfig {
    /// The store's directory.
    pub dir: PathBuf,
    /// Bytes the store may hold; `None` picks from `ram_bytes`.
    pub max_bytes: Option<u64>,
    /// Free bytes the store keeps unclaimed.
    pub floor_bytes: u64,
    /// The machine's memory, for the automatic cap.
    pub ram_bytes: u64,
}

impl StoreConfig {
    /// The store's budgets for `dir`: `max_bytes` from
    /// `MTPLX_SSD_SESSION_CACHE_MAX_SIZE` (`"auto"`, unset or unparsable
    /// gives `None`), `floor_bytes` 10 GiB.
    #[must_use]
    pub fn from_env(dir: PathBuf, ram_bytes: u64) -> Self {
        let max_bytes = std::env::var("MTPLX_SSD_SESSION_CACHE_MAX_SIZE")
            .ok()
            .and_then(|text| IndexConfig::parse_bytes(&text));
        Self {
            dir,
            max_bytes,
            floor_bytes: 10 * GIB,
            ram_bytes,
        }
    }

    /// `$HOME/.mtplx/rust-session-bank`, or `None` without `HOME`.
    #[must_use]
    pub fn default_dir() -> Option<PathBuf> {
        let home = std::env::var_os("HOME")?;
        Some(PathBuf::from(home).join(".mtplx").join(STORE_DIR_NAME))
    }

    /// The cap an absent `max_bytes` falls back to: 100 GiB once the machine
    /// holds 64 GiB of memory, 50 GiB at 32 GiB, else 16 GiB.
    #[must_use]
    pub fn auto_cap(&self) -> u64 {
        if self.ram_bytes >= 64 * GIB {
            100 * GIB
        } else if self.ram_bytes >= 32 * GIB {
            50 * GIB
        } else {
            16 * GIB
        }
    }
}

/// What a [`Store::put`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PutOutcome {
    /// The entry is stored: `new_bytes` and `reused_bytes` of blocks it
    /// holds, and the ids the budget evicted to make room, in eviction
    /// order.
    Stored {
        /// The entry's id.
        id: String,
        /// Bytes written for blocks the store did not hold.
        new_bytes: u64,
        /// Bytes of blocks the store already held.
        reused_bytes: u64,
        /// Evicted ids, in eviction order.
        evicted: Vec<String>,
    },
    /// The entry was already stored; its `last_access` moved to `now`.
    AlreadyStored {
        /// The entry's id.
        id: String,
    },
    /// The entry was not stored: `"size_cap"`, `"no_disk_room"` or
    /// `"low_disk"`.
    Skipped {
        /// Why.
        reason: &'static str,
    },
}

/// What a [`Store::lookup`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SsdLookup {
    /// Resume entry `id` at `position`; the prompt matches its first
    /// `matched` tokens.
    Hit {
        /// The entry's id.
        id: String,
        /// The checkpoint to restore.
        position: usize,
        /// The prompt's common prefix with the entry's tokens.
        matched: usize,
        /// Whether the restored lane gives a cold run's tokens bit for bit.
        exact: bool,
    },
    /// No restore, and why: `"ssd_empty_lookup"`, `"ssd_prefix_miss"`,
    /// `"ssd_prefix_no_recurrent_boundary"` or
    /// `"ssd_prefix_not_better_than_ram"`.
    Miss(&'static str),
}

/// A stored entry read back from the cold tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedEntry {
    /// The entry's id.
    pub id: String,
    /// What identifies it.
    pub meta: EntryMeta,
    /// Its tensors, joined from their blocks.
    pub tensors: Vec<TensorBytes>,
}

/// What [`Store::open`] cleaned up.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReconcileReport {
    /// The directory an unusable manifest and its blobs were moved to.
    pub archived: Option<PathBuf>,
    /// Blob files no row referenced.
    pub removed_blobs: usize,
    /// Stale `.tmp-` files.
    pub removed_temps: usize,
    /// Rows whose blobs were gone.
    pub dropped_rows: usize,
}

/// What a [`Store`] holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreStats {
    /// Rows held.
    pub entries: usize,
    /// Distinct blobs referenced.
    pub blobs: usize,
    /// Bytes those blobs hold.
    pub bytes: u64,
    /// The configured cap, automatic one included.
    pub cap: u64,
}

/// The free bytes on the filesystem holding `path`, per `statvfs`: the
/// blocks available to unprivileged users times the fragment size.
///
/// # Errors
///
/// [`std::io::Error`] from `statvfs` itself, when `path` holds an interior
/// NUL, or when the product overflows.
pub fn statvfs_free(path: &Path) -> std::io::Result<u64> {
    let c_path = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| {
        std::io::Error::new(ErrorKind::InvalidInput, "path holds an interior NUL byte")
    })?;
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `c_path` points at a NUL-terminated buffer that outlives the
    // call, and `stats` points at writable storage for the whole call.
    let free = unsafe {
        let code = libc::statvfs(c_path.as_ptr(), stats.as_mut_ptr());
        if code != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let stats = stats.assume_init();
        u64::from(stats.f_bavail)
            .checked_mul(stats.f_frsize)
            .ok_or_else(|| std::io::Error::other("statvfs counts overflowed"))?
    };
    Ok(free)
}

/// The blob file holding block `sha256`:
/// `blobs/<first two hex chars>/<sha256>.bin`.
fn blob_path(dir: &Path, sha256: &str) -> PathBuf {
    let prefix: String = sha256.chars().take(2).collect();
    dir.join("blobs").join(prefix).join(format!("{sha256}.bin"))
}

/// The block's content address: lowercase hex of its SHA-256.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex(&hasher.finalize())
}

/// A unique temporary name for `path`: the path plus `".tmp-<pid>-<seq>"`.
fn temporary_name(path: &Path) -> PathBuf {
    let sequence = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".tmp-{}-{sequence}", std::process::id()));
    PathBuf::from(name)
}

/// Whether `path` names the Python server's store: its last two components
/// are `.mtplx` and `session-bank`.
fn is_python_store(path: &Path) -> bool {
    let mut rev = path.components().rev();
    let last = rev.next();
    let second = rev.next();
    matches!(
        (last, second),
        (Some(last), Some(second))
            if last.as_os_str() == "session-bank" && second.as_os_str() == ".mtplx"
    )
}

/// The product of the shape's dimensions outside the token axis, and the
/// bytes one row holds: `outer` entries before the axis, `inner` after it
/// times the element's width. `None` when either product overflows.
fn tensor_layout(shape: &[usize], axis: usize, dtype: Dtype) -> Option<(usize, usize)> {
    let outer = shape[..axis]
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))?;
    let inner = shape[axis + 1..]
        .iter()
        .try_fold(dtype.size(), |acc, &dim| acc.checked_mul(dim))?;
    Some((outer, inner))
}

/// The tensor's bytes split into token-axis blocks: with no token axis the
/// whole tensor is one block, else block `k` holds rows `k * block_rows` up
/// to the next multiple, for every outer position. A tensor with no rows
/// along the axis gives one empty block. Offsets that cannot be represented
/// give no blocks rather than panic.
fn split_blocks(tensor: &TensorBytes) -> Vec<Vec<u8>> {
    let Some(axis) = tensor.token_axis else {
        return vec![tensor.bytes.clone()];
    };
    let rows = tensor.shape.get(axis.axis).copied().unwrap_or(0);
    if rows == 0 {
        return vec![Vec::new()];
    }
    let block_rows = axis.block_rows.max(1);
    let Some((outer, inner)) = tensor_layout(&tensor.shape, axis.axis, tensor.dtype) else {
        return Vec::new();
    };
    let count = rows.div_ceil(block_rows);
    let mut blocks = Vec::with_capacity(count);
    for index in 0..count {
        let start = index * block_rows;
        let end = (start + block_rows).min(rows);
        let mut block = Vec::new();
        for position in 0..outer {
            let Some(first) = (position * rows + start).checked_mul(inner) else {
                return Vec::new();
            };
            let Some(last) = (position * rows + end).checked_mul(inner) else {
                return Vec::new();
            };
            match tensor.bytes.get(first..last) {
                Some(part) => block.extend_from_slice(part),
                None => return Vec::new(),
            }
        }
        blocks.push(block);
    }
    blocks
}

/// The inverse of [`split_blocks`]: the blocks written back into one
/// row-major little-endian buffer. Offsets that cannot be represented give
/// an empty buffer rather than panic.
fn join_blocks(
    shape: &[usize],
    dtype: Dtype,
    token_axis: Option<TokenAxis>,
    blocks: &[Vec<u8>],
) -> Vec<u8> {
    let Some(axis) = token_axis else {
        return blocks.first().cloned().unwrap_or_default();
    };
    let rows = shape.get(axis.axis).copied().unwrap_or(0);
    if rows == 0 {
        return Vec::new();
    }
    let block_rows = axis.block_rows.max(1);
    let Some((outer, inner)) = tensor_layout(shape, axis.axis, dtype) else {
        return Vec::new();
    };
    let Some(total) = outer
        .checked_mul(rows)
        .and_then(|cells| cells.checked_mul(inner))
    else {
        return Vec::new();
    };
    let mut joined = vec![0u8; total];
    let count = rows.div_ceil(block_rows);
    for (index, block) in blocks.iter().take(count).enumerate() {
        let start = index * block_rows;
        let end = (start + block_rows).min(rows);
        let width = end - start;
        let Some(block_width) = width.checked_mul(inner) else {
            return Vec::new();
        };
        for position in 0..outer {
            let Some(source) = position.checked_mul(block_width) else {
                return Vec::new();
            };
            let Some(destination) = (position * rows + start).checked_mul(inner) else {
                return Vec::new();
            };
            let (Some(part), Some(slot)) = (
                block.get(source..).and_then(|tail| tail.get(..block_width)),
                joined
                    .get_mut(destination..)
                    .and_then(|tail| tail.get_mut(..block_width)),
            ) else {
                return Vec::new();
            };
            slot.copy_from_slice(part);
        }
    }
    joined
}

/// Every file under `root`, recursively.
fn walk_files(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(directory) = stack.pop() {
        for entry in std::fs::read_dir(&directory)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(path);
            } else if file_type.is_file() {
                files.push(path);
            }
        }
    }
    Ok(files)
}

/// A `SystemTime` as Unix seconds, or `None` before the epoch.
fn unix_seconds(time: SystemTime) -> Option<u64> {
    time.duration_since(UNIX_EPOCH)
        .ok()
        .map(|age| age.as_secs())
}

/// Remove files under `root` (including `blobs`) whose name holds `".tmp-"`
/// and whose modification time is more than [`TEMP_MAX_AGE_SECS`] before
/// `now`; the count removed.
fn remove_stale_temps(root: &Path, now: u64) -> std::io::Result<usize> {
    let mut removed = 0usize;
    for path in walk_files(root)? {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !name.contains(".tmp-") {
            continue;
        }
        let Ok(modified) = std::fs::metadata(&path).and_then(|meta| meta.modified()) else {
            continue;
        };
        let Some(seconds) = unix_seconds(modified) else {
            continue;
        };
        if seconds
            .checked_add(TEMP_MAX_AGE_SECS)
            .is_some_and(|kept_until| kept_until < now)
        {
            std::fs::remove_file(&path)?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// Delete blob files under `dir/blobs` no row references; the count removed.
fn remove_orphan_blobs(dir: &Path, manifest: &Manifest) -> std::io::Result<usize> {
    let referenced: BTreeSet<String> = manifest
        .entries
        .values()
        .flat_map(|row| &row.tensors)
        .flat_map(|spec| &spec.blocks)
        .map(|block| format!("{}.bin", block.sha256))
        .collect();
    let mut removed = 0usize;
    for path in walk_files(&dir.join("blobs"))? {
        let orphan = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_none_or(|name| !referenced.contains(name));
        if orphan {
            std::fs::remove_file(&path)?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// Move an unusable `manifest.json` and the store's `blobs` into
/// `dir/archive-<now>`, then recreate `blobs`.
fn archive(config: &StoreConfig, now: u64, report: &mut ReconcileReport) -> std::io::Result<()> {
    let archive = config.dir.join(format!("archive-{now}"));
    move_to_archive(config, &archive)?;
    report.archived = Some(archive);
    Ok(())
}

/// Move `manifest.json` and `blobs` into the fresh directory `archive`, then
/// recreate an empty `blobs` under the store's directory.
fn move_to_archive(config: &StoreConfig, archive: &Path) -> std::io::Result<()> {
    std::fs::create_dir(archive)?;
    std::fs::rename(
        config.dir.join("manifest.json"),
        archive.join("manifest.json"),
    )?;
    std::fs::rename(config.dir.join("blobs"), archive.join("blobs"))?;
    std::fs::create_dir_all(config.dir.join("blobs"))?;
    Ok(())
}

/// Write the manifest to a temporary file in the store's directory, then
/// rename it over `manifest.json`.
fn write_manifest(config: &StoreConfig, manifest: &Manifest) -> std::io::Result<()> {
    // Compact: a row holds every token of its turn.
    let text = serde_json::to_vec(manifest)
        .map_err(|error| std::io::Error::new(ErrorKind::InvalidData, error.to_string()))?;
    let path = config.dir.join("manifest.json");
    let temporary = temporary_name(&path);
    std::fs::write(&temporary, text)?;
    std::fs::rename(&temporary, &path)?;
    Ok(())
}

/// What [`Store::put`] would write for a set of tensors: the per-tensor
/// specs, the new blocks to store, and the byte counts.
struct PutPlan {
    specs: Vec<TensorSpec>,
    pending: BTreeMap<String, Vec<u8>>,
    new_bytes: u64,
    reused_bytes: u64,
}

/// The SSD cold tier: a JSON manifest over content-addressed blobs, split
/// along the token axis so consecutive turns share them. Bytes only — the
/// engine converts MLX arrays to and from [`TensorBytes`].
#[derive(Debug)]
pub struct Store {
    config: StoreConfig,
    free_space: fn(&Path) -> std::io::Result<u64>,
    manifest: Manifest,
}

impl Store {
    /// The store at `config.dir`, reconciled: stale temporaries, rows whose
    /// blobs are gone and unreferenced blobs are removed, an unusable
    /// manifest archived. `now` is Unix seconds.
    ///
    /// # Errors
    ///
    /// I/O errors from creating the directories, reading and writing the
    /// manifest and the reconcile renames; `InvalidInput` when `dir` names
    /// the Python server's store.
    pub fn open(config: StoreConfig, now: u64) -> std::io::Result<(Self, ReconcileReport)> {
        Self::open_with(config, now, statvfs_free)
    }

    /// [`Store::open`] with `free_space` instead of [`statvfs_free`].
    ///
    /// # Errors
    ///
    /// As [`Store::open`].
    pub fn open_with(
        config: StoreConfig,
        now: u64,
        free_space: fn(&Path) -> std::io::Result<u64>,
    ) -> std::io::Result<(Self, ReconcileReport)> {
        if is_python_store(&config.dir) {
            return Err(std::io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "refusing the Python server's session bank at {}",
                    config.dir.display()
                ),
            ));
        }
        std::fs::create_dir_all(&config.dir)?;
        std::fs::create_dir_all(config.dir.join("blobs"))?;
        let mut report = ReconcileReport::default();
        let manifest_path = config.dir.join("manifest.json");
        let mut manifest = match std::fs::read_to_string(&manifest_path) {
            Ok(text) => {
                let parsed = serde_json::from_str::<Manifest>(&text)
                    .ok()
                    .filter(|manifest| manifest.format == 2 || manifest.format == STORE_FORMAT)
                    .map(|mut manifest| {
                        // A format-2 store opens: its entries carry no plans,
                        // which is what they ran. It is written back as format
                        // 3 the next time its manifest is written; no write is
                        // forced for the version alone.
                        manifest.format = STORE_FORMAT;
                        manifest
                    });
                if let Some(manifest) = parsed {
                    manifest
                } else {
                    archive(&config, now, &mut report)?;
                    empty_manifest()
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => empty_manifest(),
            Err(error) => return Err(error),
        };
        report.removed_temps = remove_stale_temps(&config.dir, now)?;
        let mut dropped = 0usize;
        manifest.entries.retain(|_, row| {
            let intact = row
                .tensors
                .iter()
                .flat_map(|spec| &spec.blocks)
                .all(|block| blob_path(&config.dir, &block.sha256).is_file());
            if !intact {
                dropped += 1;
            }
            intact
        });
        report.dropped_rows = dropped;
        report.removed_blobs = remove_orphan_blobs(&config.dir, &manifest)?;
        let changed = report.archived.is_some()
            || report.removed_temps > 0
            || report.dropped_rows > 0
            || report.removed_blobs > 0;
        if changed {
            write_manifest(&config, &manifest)?;
        }
        Ok((
            Self {
                config,
                free_space,
                manifest,
            },
            report,
        ))
    }

    /// Store `meta` and its `tensors`: blocks the store does not hold are
    /// written, then the row, within the disk budget. `now` is Unix seconds.
    ///
    /// # Errors
    ///
    /// I/O errors from reading free space, writing blobs and the manifest.
    pub fn put(
        &mut self,
        meta: EntryMeta,
        tensors: Vec<TensorBytes>,
        now: u64,
    ) -> std::io::Result<PutOutcome> {
        let id = entry_id(&meta);
        if self.manifest.entries.contains_key(&id) {
            if let Some(row) = self.manifest.entries.get_mut(&id) {
                row.last_access = now;
            }
            write_manifest(&self.config, &self.manifest)?;
            return Ok(PutOutcome::AlreadyStored { id });
        }
        let plan = self.hash_tensors(tensors);
        let mut store_bytes = self.distinct_blobs().1;
        let free = (self.free_space)(&self.config.dir)?;
        let largest = self
            .largest_row()
            .max(plan.new_bytes.saturating_add(plan.reused_bytes));
        let configured = self
            .config
            .max_bytes
            .unwrap_or_else(|| self.config.auto_cap());
        let ceiling = (store_bytes + free).saturating_sub(self.config.floor_bytes);
        let share = (free + store_bytes) / 4;
        let cap = configured
            .min(ceiling)
            .min(share.max(largest.saturating_mul(2)));
        if plan.new_bytes > cap {
            return Ok(PutOutcome::Skipped { reason: "size_cap" });
        }
        let mut evicted = Vec::new();
        while store_bytes.saturating_add(plan.new_bytes) > cap {
            let Some(victim) = self.victim() else {
                if !evicted.is_empty() {
                    write_manifest(&self.config, &self.manifest)?;
                }
                return Ok(PutOutcome::Skipped {
                    reason: "no_disk_room",
                });
            };
            self.manifest.entries.remove(&victim);
            evicted.push(victim);
            remove_orphan_blobs(&self.config.dir, &self.manifest)?;
            store_bytes = self.distinct_blobs().1;
        }
        if free < plan.new_bytes.saturating_add(self.config.floor_bytes) {
            if !evicted.is_empty() {
                write_manifest(&self.config, &self.manifest)?;
            }
            return Ok(PutOutcome::Skipped { reason: "low_disk" });
        }
        for (sha256, chunk) in &plan.pending {
            let path = blob_path(&self.config.dir, sha256);
            if path.is_file() {
                continue;
            }
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let temporary = temporary_name(&path);
            std::fs::write(&temporary, chunk)?;
            std::fs::rename(&temporary, &path)?;
        }
        let row = Row {
            meta,
            tensors: plan.specs,
            created: now,
            last_access: now,
            corrupt: false,
        };
        self.manifest.entries.insert(id.clone(), row);
        write_manifest(&self.config, &self.manifest)?;
        Ok(PutOutcome::Stored {
            id,
            new_bytes: plan.new_bytes,
            reused_bytes: plan.reused_bytes,
            evicted,
        })
    }

    /// Where `prompt` can resume in the cold tier, for a request with
    /// `identity`: the largest usable checkpoint of a matching entry; else
    /// the miss reason. `floor` is the position RAM already covers.
    #[must_use]
    pub fn lookup(
        &self,
        prompt: &[i64],
        identity: &Identity,
        grid: Grid,
        floor: usize,
    ) -> SsdLookup {
        if self.manifest.entries.is_empty() {
            return SsdLookup::Miss("ssd_empty_lookup");
        }
        let target = grid.target(prompt.len());
        let mut best: Option<(usize, bool, usize, u64, std::cmp::Reverse<&String>)> = None;
        let mut continued = false;
        for (id, row) in &self.manifest.entries {
            if row.corrupt || row.meta.identity != *identity {
                continue;
            }
            let matched = common_prefix(prompt, &row.meta.tokens);
            if matched + CONTINUE_GAP >= row.meta.prompt_len {
                continued = true;
            }
            let usable = row
                .meta
                .checkpoints
                .iter()
                .copied()
                .filter(|&position| position <= matched)
                .filter_map(|position| {
                    let cold = !row.meta.inexact.contains(&position);
                    target
                        .admits(position, cold, ran_at(&row.meta.plans, position))
                        .map(|exact| (position, exact))
                })
                .max();
            if let Some((position, exact)) = usable {
                let key = (
                    position,
                    exact,
                    matched,
                    row.last_access,
                    std::cmp::Reverse(id),
                );
                if best.is_none_or(|current| key > current) {
                    best = Some(key);
                }
            }
        }
        if let Some((position, exact, matched, _, std::cmp::Reverse(id))) = best {
            if position <= floor {
                return SsdLookup::Miss("ssd_prefix_not_better_than_ram");
            }
            return SsdLookup::Hit {
                id: id.clone(),
                position,
                matched,
                exact,
            };
        }
        if continued {
            return SsdLookup::Miss("ssd_prefix_no_recurrent_boundary");
        }
        SsdLookup::Miss("ssd_prefix_miss")
    }

    /// Read entry `id` back: every block, joined. `now` is Unix seconds and
    /// becomes its `last_access`.
    ///
    /// # Errors
    ///
    /// `Err("ssd_payload_missing")` when the id is unknown or a blob file is
    /// gone; `Err("ssd_restore_error:checksum")` when a blob's size or xxh3
    /// does not match; `Err("ssd_restore_error:<kind>")` on another I/O
    /// error. The row is marked corrupt in the first two cases.
    pub fn load(&mut self, id: &str, now: u64) -> Result<LoadedEntry, String> {
        let (meta, specs) = {
            let Some(row) = self.manifest.entries.get(id) else {
                return Err("ssd_payload_missing".to_owned());
            };
            (row.meta.clone(), row.tensors.clone())
        };
        let mut tensors = Vec::with_capacity(specs.len());
        for spec in specs {
            let TensorSpec {
                name,
                dtype,
                shape,
                token_axis,
                blocks,
            } = spec;
            let mut chunks = Vec::with_capacity(blocks.len());
            for reference in &blocks {
                let path = blob_path(&self.config.dir, &reference.sha256);
                let bytes = match std::fs::read(&path) {
                    Ok(bytes) => bytes,
                    Err(error) if error.kind() == ErrorKind::NotFound => {
                        self.mark_corrupt(id);
                        return Err("ssd_payload_missing".to_owned());
                    }
                    Err(error) => return Err(format!("ssd_restore_error:{:?}", error.kind())),
                };
                let size_matches =
                    u64::try_from(bytes.len()).is_ok_and(|len| len == reference.nbytes);
                if !size_matches || xxh3_64(&bytes) != reference.xxh3 {
                    self.mark_corrupt(id);
                    return Err("ssd_restore_error:checksum".to_owned());
                }
                chunks.push(bytes);
            }
            let joined = join_blocks(&shape, dtype, token_axis, &chunks);
            tensors.push(TensorBytes {
                name,
                dtype,
                shape,
                token_axis,
                bytes: joined,
            });
        }
        if let Some(row) = self.manifest.entries.get_mut(id) {
            row.last_access = now;
        }
        write_manifest(&self.config, &self.manifest)
            .map_err(|error| format!("ssd_restore_error:{}", error.kind()))?;
        Ok(LoadedEntry {
            id: id.to_owned(),
            meta,
            tensors,
        })
    }

    /// Delete entry `id` and its unreferenced blobs. `Ok(true)` when a row
    /// was removed.
    ///
    /// # Errors
    ///
    /// I/O errors from deleting blobs and writing the manifest.
    pub fn remove(&mut self, id: &str) -> std::io::Result<bool> {
        if self.manifest.entries.remove(id).is_none() {
            return Ok(false);
        }
        remove_orphan_blobs(&self.config.dir, &self.manifest)?;
        write_manifest(&self.config, &self.manifest)?;
        Ok(true)
    }

    /// The store's directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.config.dir
    }

    /// The number of distinct sessions among the held rows.
    #[must_use]
    pub fn sessions(&self) -> usize {
        self.manifest
            .entries
            .values()
            .filter_map(|row| row.meta.session_id.as_ref())
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// The number of held rows without a session.
    #[must_use]
    pub fn entries_without_session(&self) -> usize {
        self.manifest
            .entries
            .values()
            .filter(|row| row.meta.session_id.is_none())
            .count()
    }

    /// Delete every row of session `session` and its unreferenced blobs.
    /// `Ok(0)` when no row matched, without touching the disk.
    ///
    /// # Errors
    ///
    /// I/O errors from deleting blobs and writing the manifest.
    pub fn remove_session(&mut self, session: &str) -> std::io::Result<usize> {
        let before = self.manifest.entries.len();
        self.manifest
            .entries
            .retain(|_, row| row.meta.session_id.as_deref() != Some(session));
        let removed = before.saturating_sub(self.manifest.entries.len());
        if removed == 0 {
            return Ok(0);
        }
        remove_orphan_blobs(&self.config.dir, &self.manifest)?;
        write_manifest(&self.config, &self.manifest)?;
        Ok(removed)
    }

    /// Move the live store aside and start empty: the manifest is written
    /// first (so a store never written still archives one), `manifest.json`
    /// and `blobs` move into a fresh `archive-<now>` directory, and the
    /// manifest is rewritten empty. A taken `archive-<now>` name falls back
    /// to `archive-<now>-1`, `archive-<now>-2` and so on. Returns the
    /// archive's path.
    ///
    /// # Errors
    ///
    /// I/O errors from writing the manifest and moving the store aside.
    pub fn archive_now(&mut self, now: u64) -> std::io::Result<PathBuf> {
        write_manifest(&self.config, &self.manifest)?;
        let mut path = self.config.dir.join(format!("archive-{now}"));
        let mut suffix = 1;
        while path.exists() {
            path = self.config.dir.join(format!("archive-{now}-{suffix}"));
            suffix += 1;
        }
        move_to_archive(&self.config, &path)?;
        self.manifest = empty_manifest();
        write_manifest(&self.config, &self.manifest)?;
        Ok(path)
    }

    /// What the store holds: rows, distinct blobs, their bytes, and the cap.
    #[must_use]
    pub fn stats(&self) -> StoreStats {
        let (blobs, bytes) = self.distinct_blobs();
        StoreStats {
            entries: self.manifest.entries.len(),
            blobs,
            bytes,
            cap: self
                .config
                .max_bytes
                .unwrap_or_else(|| self.config.auto_cap()),
        }
    }

    /// Split and hash every tensor's blocks, classifying each distinct block
    /// as new (its blob file is absent) or reused.
    fn hash_tensors(&self, tensors: Vec<TensorBytes>) -> PutPlan {
        let mut specs = Vec::with_capacity(tensors.len());
        let mut pending = BTreeMap::new();
        let mut seen = BTreeSet::new();
        let mut new_bytes = 0u64;
        let mut reused_bytes = 0u64;
        for tensor in tensors {
            let mut references = Vec::new();
            for chunk in split_blocks(&tensor) {
                let sha256 = sha256_hex(&chunk);
                let reference = BlockRef {
                    sha256: sha256.clone(),
                    nbytes: u64::try_from(chunk.len()).unwrap_or_default(),
                    xxh3: xxh3_64(&chunk),
                };
                if seen.insert(sha256.clone()) {
                    if blob_path(&self.config.dir, &sha256).is_file() {
                        reused_bytes = reused_bytes.saturating_add(reference.nbytes);
                    } else {
                        new_bytes = new_bytes.saturating_add(reference.nbytes);
                        pending.insert(sha256, chunk);
                    }
                }
                references.push(reference);
            }
            specs.push(TensorSpec {
                name: tensor.name,
                dtype: tensor.dtype,
                shape: tensor.shape,
                token_axis: tensor.token_axis,
                blocks: references,
            });
        }
        PutPlan {
            specs,
            pending,
            new_bytes,
            reused_bytes,
        }
    }

    /// The bytes the manifest's distinct blobs hold, and how many.
    fn distinct_blobs(&self) -> (usize, u64) {
        let mut seen = BTreeSet::new();
        let mut bytes = 0u64;
        for row in self.manifest.entries.values() {
            for spec in &row.tensors {
                for block in &spec.blocks {
                    if seen.insert(block.sha256.clone()) {
                        bytes = bytes.saturating_add(block.nbytes);
                    }
                }
            }
        }
        (seen.len(), bytes)
    }

    /// The largest entry's distinct-blob bytes among the held rows.
    fn largest_row(&self) -> u64 {
        let mut largest = 0u64;
        for row in self.manifest.entries.values() {
            let mut seen = BTreeSet::new();
            let mut bytes = 0u64;
            for spec in &row.tensors {
                for block in &spec.blocks {
                    if seen.insert(block.sha256.clone()) {
                        bytes = bytes.saturating_add(block.nbytes);
                    }
                }
            }
            largest = largest.max(bytes);
        }
        largest
    }

    /// The row the budget evicts next: corrupt rows first, then the least
    /// recently used, then the smaller `created`, then the smaller id.
    fn victim(&self) -> Option<String> {
        self.manifest
            .entries
            .iter()
            .min_by_key(|(id, row)| (!row.corrupt, row.last_access, row.created, id.as_str()))
            .map(|(id, _)| id.clone())
    }

    /// Mark row `id` corrupt and persist it, best-effort.
    fn mark_corrupt(&mut self, id: &str) {
        if let Some(row) = self.manifest.entries.get_mut(id) {
            row.corrupt = true;
        }
        let _ = write_manifest(&self.config, &self.manifest);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spans::PrefillWidth;
    use std::cell::Cell;

    const HUGE_FREE: fn(&Path) -> std::io::Result<u64> = |_| Ok(1u64 << 40);
    const TINY_FREE: fn(&Path) -> std::io::Result<u64> = |_| Ok(0);

    thread_local! {
        static CONTROLLED_FREE: Cell<u64> = const { Cell::new(1u64 << 40) };
    }

    fn controlled_free(_path: &Path) -> std::io::Result<u64> {
        CONTROLLED_FREE.with(|cell| Ok(cell.get()))
    }

    fn set_controlled_free(bytes: u64) {
        CONTROLLED_FREE.with(|cell| cell.set(bytes));
    }

    fn store_config(dir: PathBuf, max_bytes: Option<u64>, floor_bytes: u64) -> StoreConfig {
        StoreConfig {
            dir,
            max_bytes,
            floor_bytes,
            ram_bytes: 8 * GIB,
        }
    }

    fn open_store(
        dir: &Path,
        max_bytes: Option<u64>,
        floor_bytes: u64,
        free: fn(&Path) -> std::io::Result<u64>,
    ) -> Store {
        let config = store_config(dir.to_path_buf(), max_bytes, floor_bytes);
        let (store, _report) = Store::open_with(config, 1_000, free).expect("open store");
        store
    }

    fn base_identity() -> Identity {
        [
            ("model".to_owned(), "m".to_owned()),
            ("template".to_owned(), "t".to_owned()),
        ]
        .into()
    }

    fn meta(tokens: Vec<i64>, prompt_len: usize, checkpoints: &[usize]) -> EntryMeta {
        EntryMeta {
            tokens,
            prompt_len,
            checkpoints: checkpoints.to_vec(),
            inexact: Vec::new(),
            plans: Vec::new(),
            identity: base_identity(),
            session_id: None,
        }
    }

    fn tensor(
        name: &str,
        dtype: Dtype,
        shape: Vec<usize>,
        token_axis: Option<TokenAxis>,
        bytes: Vec<u8>,
    ) -> TensorBytes {
        TensorBytes {
            name: name.to_owned(),
            dtype,
            shape,
            token_axis,
            bytes,
        }
    }

    fn collect_files(root: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    collect_files(&path, out);
                } else if path.extension().is_some_and(|ext| ext == "bin") {
                    out.push(path);
                }
            }
        }
    }

    fn blobs_of(root: &Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        collect_files(&root.join("blobs"), &mut files);
        files
    }

    fn count_files(root: &Path) -> usize {
        let mut count = 0;
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    count += count_files(&path);
                } else {
                    count += 1;
                }
            }
        }
        count
    }

    const FOUR: RanPlan = RanPlan {
        chunk: 4,
        merged: false,
    };

    const GRID: Grid = Grid {
        width: PrefillWidth {
            chunk: 4,
            pinned: true,
            coalesce: true,
        },
        inexact: false,
    };

    #[test]
    fn split_and_join_round_trip() {
        // shape [1, 2, 5, 3] bfloat16, axis 2, block_rows 2 gives 3 blocks;
        // block 0 holds rows 0..2 of both heads.
        let bytes: Vec<u8> = (0..60u8).collect();
        let original = TensorBytes {
            name: "t".to_owned(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, 2, 5, 3],
            token_axis: Some(TokenAxis {
                axis: 2,
                block_rows: 2,
            }),
            bytes: bytes.clone(),
        };
        let blocks = split_blocks(&original);
        assert_eq!(blocks.len(), 3);
        assert_eq!(
            blocks[0],
            [bytes[0..12].to_vec(), bytes[30..42].to_vec()].concat()
        );
        let joined = join_blocks(
            &original.shape,
            original.dtype,
            original.token_axis,
            &blocks,
        );
        assert_eq!(joined, bytes);

        // No axis: the whole tensor is one block.
        let flat = tensor("f", Dtype::Uint8, vec![6], None, vec![1, 2, 3, 4, 5, 6]);
        let blocks = split_blocks(&flat);
        assert_eq!(blocks, vec![vec![1, 2, 3, 4, 5, 6]]);
        let joined = join_blocks(&flat.shape, flat.dtype, flat.token_axis, &blocks);
        assert_eq!(joined, flat.bytes);

        // An empty axis gives one empty block.
        let empty = tensor(
            "e",
            Dtype::Uint8,
            vec![1, 0, 3],
            Some(TokenAxis {
                axis: 1,
                block_rows: 2,
            }),
            vec![],
        );
        let blocks = split_blocks(&empty);
        assert_eq!(blocks, vec![Vec::<u8>::new()]);
        let joined = join_blocks(&empty.shape, empty.dtype, empty.token_axis, &blocks);
        assert_eq!(joined, Vec::<u8>::new());
    }

    #[test]
    fn hostile_shapes_are_refused_not_panicked() {
        // A shape whose block offsets overflow usize must not panic.
        let original = TensorBytes {
            name: "h".to_owned(),
            dtype: Dtype::Uint8,
            shape: vec![1, 3, usize::MAX],
            token_axis: Some(TokenAxis {
                axis: 1,
                block_rows: 2,
            }),
            bytes: vec![0; 4],
        };
        assert!(split_blocks(&original).is_empty());
        let joined = join_blocks(&original.shape, original.dtype, original.token_axis, &[]);
        assert!(joined.is_empty());
    }

    #[test]
    fn entry_id_is_stable_and_sensitive() {
        // The id the rule gives an entry without plans: plans hash in only
        // when held, so every entry written before format 3 keeps its id.
        let a = meta(vec![1, 2, 3], 3, &[1]);
        assert_eq!(entry_id(&a), "073a47ae06957e7b2a1badefc365d5ea");
        let b = meta(vec![1, 2, 3], 3, &[1]);
        assert_eq!(entry_id(&a), entry_id(&b));
        let mut c = a.clone();
        c.tokens[0] += 1;
        assert_ne!(entry_id(&a), entry_id(&c));
        let mut d = a.clone();
        d.inexact = vec![1];
        assert_ne!(entry_id(&a), entry_id(&d));
        let plain = entry_id(&d);
        d.plans = vec![(
            1,
            RanPlan {
                chunk: 2048,
                merged: true,
            },
        )];
        assert_ne!(plain, entry_id(&d));
    }

    #[test]
    fn put_then_load_returns_equal_tensors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let m = meta(vec![1, 2, 3], 3, &[2]);
        let tensors = vec![tensor("k", Dtype::Uint8, vec![4], None, vec![9, 8, 7, 6])];
        let outcome = store.put(m.clone(), tensors.clone(), 1000).expect("put");
        assert!(matches!(outcome, PutOutcome::Stored { .. }));
        let loaded = store.load(&entry_id(&m), 1001).expect("load");
        assert_eq!(loaded.tensors, tensors);
        assert_eq!(loaded.meta, m);
        let again = store.put(m, tensors, 1002).expect("put again");
        assert!(matches!(again, PutOutcome::AlreadyStored { .. }));
    }

    #[test]
    fn a_shared_first_block_is_stored_once() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let axis = Some(TokenAxis {
            axis: 1,
            block_rows: 2,
        });
        let shape = vec![1, 6];
        let ta = tensor(
            "a",
            Dtype::Uint8,
            shape.clone(),
            axis,
            vec![10, 11, 20, 21, 30, 31],
        );
        let ma = meta(vec![1, 2, 3], 3, &[2]);
        let tb = tensor("b", Dtype::Uint8, shape, axis, vec![10, 11, 40, 41, 50, 51]);
        let mb = meta(vec![4, 5, 6], 3, &[2]);
        let first = store.put(ma, vec![ta], 1000).expect("put a");
        match &first {
            PutOutcome::Stored {
                new_bytes,
                reused_bytes,
                ..
            } => {
                assert_eq!(*new_bytes, 6);
                assert_eq!(*reused_bytes, 0);
            }
            other => panic!("expected stored, got {other:?}"),
        }
        let second = store.put(mb, vec![tb], 1001).expect("put b");
        match &second {
            PutOutcome::Stored {
                new_bytes,
                reused_bytes,
                ..
            } => {
                assert!(*reused_bytes > 0);
                assert_eq!(*new_bytes, 4);
            }
            other => panic!("expected stored, got {other:?}"),
        }
        // Six blocks across the two entries, but the shared one is stored
        // once: five blob files.
        assert_eq!(count_files(&dir.path().join("blobs")), 5);
    }

    #[test]
    fn lookup_finds_the_largest_usable_checkpoint() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        // Both checkpoints were produced by the grid's own cold prefill, so
        // the row records the plan that ran them; a planless checkpoint at 8
        // would read as the pre-recording plan and drop off the grid.
        let mut m = meta((1..=10).collect(), 10, &[4, 8]);
        m.plans = vec![(4, FOUR), (8, FOUR)];
        let id = entry_id(&m);
        let t = tensor("k", Dtype::Uint8, vec![1], None, vec![0]);
        store.put(m, vec![t], 1000).expect("put");
        let identity = base_identity();
        let prompt: Vec<i64> = (1..=12).collect();
        assert_eq!(
            store.lookup(&prompt, &identity, GRID, 0),
            SsdLookup::Hit {
                id,
                position: 8,
                matched: 10,
                exact: true
            }
        );
        // A floor at or above the best position is not better than RAM.
        assert_eq!(
            store.lookup(&prompt, &identity, GRID, 12),
            SsdLookup::Miss("ssd_prefix_not_better_than_ram")
        );
    }

    #[test]
    fn lookup_admits_inexact_checkpoints_only_on_an_inexact_grid() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let mut m = meta((1..=10).collect(), 7, &[4, 6, 9]);
        m.inexact = vec![9];
        let id = entry_id(&m);
        let t = tensor("k", Dtype::Uint8, vec![1], None, vec![0]);
        store.put(m, vec![t], 1000).expect("put");
        let identity = base_identity();
        let prompt: Vec<i64> = (1..=12).collect();
        // 6 is the first turn's body: off the 12-token prompt's grid.
        assert_eq!(
            store.lookup(&prompt, &identity, GRID, 0),
            SsdLookup::Hit {
                id: id.clone(),
                position: 4,
                matched: 10,
                exact: true
            }
        );
        let inexact = Grid {
            width: PrefillWidth {
                chunk: 4,
                pinned: true,
                coalesce: true,
            },
            inexact: true,
        };
        assert_eq!(
            store.lookup(&prompt, &identity, inexact, 0),
            SsdLookup::Hit {
                id,
                position: 9,
                matched: 10,
                exact: false
            }
        );
    }

    #[test]
    fn lookup_follows_the_checkpoints_plans() {
        let grid = Grid {
            width: PrefillWidth::default(),
            inexact: false,
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let prompt: Vec<i64> = (1..=4397).collect();
        let identity = base_identity();
        // The body is 4,396 = 2 × 2,048 + 300, whose tail the default width
        // merges: its cold spans end at 2,048 and 4,396.
        {
            let mut store = open_store(root, None, 1024, HUGE_FREE);
            let m = meta((1..=4500).collect(), 4397, &[2048, 4396]);
            let t = tensor("k", Dtype::Uint8, vec![1], None, vec![0]);
            store.put(m.clone(), vec![t], 1000).expect("put");
            // A row written before format 3 carries no plans: the merged
            // forward at 4,396 is not the plan the default reads as, so only
            // 2,048 — where the plans do agree — is a hit.
            assert_eq!(
                store.lookup(&prompt, &identity, grid, 0),
                SsdLookup::Hit {
                    id: entry_id(&m),
                    position: 2048,
                    matched: 4397,
                    exact: true
                }
            );
        }
        // The same entry with the merged plan recorded resumes at the body.
        let mut planned = meta((1..=4500).collect(), 4397, &[2048, 4396]);
        planned.plans = vec![(
            4396,
            RanPlan {
                chunk: 2048,
                merged: true,
            },
        )];
        let mut store = open_store(root, None, 1024, HUGE_FREE);
        let t = tensor("k", Dtype::Uint8, vec![1], None, vec![0]);
        store
            .put(planned.clone(), vec![t], 1001)
            .expect("put planned");
        assert_eq!(
            store.lookup(&prompt, &identity, grid, 0),
            SsdLookup::Hit {
                id: entry_id(&planned),
                position: 4396,
                matched: 4397,
                exact: true
            }
        );
    }

    #[test]
    fn lookup_continued_without_a_checkpoint_has_no_recurrent_boundary() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let m = meta((1..=10).collect(), 10, &[12]);
        let t = tensor("k", Dtype::Uint8, vec![1], None, vec![0]);
        store.put(m, vec![t], 1000).expect("put");
        // The prompt continues the first 9 tokens (9 + 8 >= 10), but the only
        // checkpoint is past the match.
        let mut prompt: Vec<i64> = (1..=9).collect();
        prompt.push(99);
        prompt.push(98);
        assert_eq!(
            store.lookup(&prompt, &base_identity(), GRID, 0),
            SsdLookup::Miss("ssd_prefix_no_recurrent_boundary")
        );
    }

    #[test]
    fn lookup_unrelated_prompt_misses() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let m = meta((1..=10).collect(), 10, &[4]);
        let t = tensor("k", Dtype::Uint8, vec![1], None, vec![0]);
        store.put(m, vec![t], 1000).expect("put");
        let prompt: Vec<i64> = (100..=110).collect();
        assert_eq!(
            store.lookup(&prompt, &base_identity(), GRID, 0),
            SsdLookup::Miss("ssd_prefix_miss")
        );
    }

    #[test]
    fn lookup_on_an_empty_store_is_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let prompt: Vec<i64> = (1..=5).collect();
        assert_eq!(
            store.lookup(&prompt, &base_identity(), GRID, 0),
            SsdLookup::Miss("ssd_empty_lookup")
        );
    }

    #[test]
    fn lookup_another_identity_misses() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let m = meta((1..=10).collect(), 10, &[4, 8]);
        let t = tensor("k", Dtype::Uint8, vec![1], None, vec![0]);
        store.put(m, vec![t], 1000).expect("put");
        let prompt: Vec<i64> = (1..=12).collect();
        let other: Identity = [("model".to_owned(), "other".to_owned())].into();
        assert_eq!(
            store.lookup(&prompt, &other, GRID, 0),
            SsdLookup::Miss("ssd_prefix_miss")
        );
    }

    #[test]
    fn a_corrupt_blob_is_reported_and_marks_the_row() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let m = meta(vec![1, 2, 3], 3, &[2]);
        let t = tensor("k", Dtype::Uint8, vec![4], None, vec![1, 2, 3, 4]);
        store.put(m.clone(), vec![t], 1000).expect("put");
        let id = entry_id(&m);
        let blob = blobs_of(dir.path()).remove(0);
        let mut bytes = std::fs::read(&blob).expect("read blob");
        bytes[0] ^= 0xff;
        std::fs::write(&blob, bytes).expect("write blob");
        let err = store.load(&id, 1001).expect_err("corrupt");
        assert_eq!(err, "ssd_restore_error:checksum");
        // The row is now corrupt, so a lookup that would hit it misses.
        assert_eq!(
            store.lookup(&[1, 2, 3, 4, 5], &base_identity(), GRID, 0),
            SsdLookup::Miss("ssd_prefix_miss")
        );
    }

    #[test]
    fn a_corrupt_row_is_evicted_first() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), Some(32), 1024, HUGE_FREE);
        let ma = meta(vec![1], 1, &[]);
        let ta = tensor("k", Dtype::Uint32, vec![4], None, vec![1; 16]);
        store.put(ma.clone(), vec![ta], 1000).expect("put a");
        let id_a = entry_id(&ma);
        let blob = blobs_of(dir.path()).remove(0);
        let mut bytes = std::fs::read(&blob).expect("read blob");
        bytes[0] ^= 0xff;
        std::fs::write(&blob, bytes).expect("write blob");
        let corrupt_err = store.load(&id_a, 1001).expect_err("corrupt load");
        assert_eq!(corrupt_err, "ssd_restore_error:checksum");
        let mb = meta(vec![2], 1, &[]);
        let tb = tensor("k", Dtype::Uint32, vec![4], None, vec![2; 16]);
        store.put(mb, vec![tb], 1002).expect("put b");
        let mc = meta(vec![3], 1, &[]);
        let tc = tensor("k", Dtype::Uint32, vec![4], None, vec![3; 16]);
        let outcome = store.put(mc, vec![tc], 1003).expect("put c");
        match outcome {
            PutOutcome::Stored { evicted, .. } => assert_eq!(evicted, vec![id_a]),
            other => panic!("expected stored, got {other:?}"),
        }
    }

    #[test]
    fn a_deleted_blob_is_payload_missing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let m = meta(vec![1, 2, 3], 3, &[2]);
        let t = tensor("k", Dtype::Uint8, vec![4], None, vec![1, 2, 3, 4]);
        store.put(m.clone(), vec![t], 1000).expect("put");
        let id = entry_id(&m);
        let blob = blobs_of(dir.path()).remove(0);
        std::fs::remove_file(&blob).expect("remove blob");
        let err = store.load(&id, 1001).expect_err("missing blob");
        assert_eq!(err, "ssd_payload_missing");
    }

    #[test]
    fn the_budget_evicts_the_least_recently_used() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), Some(32), 1024, HUGE_FREE);
        let t = |fill: u8| tensor("k", Dtype::Uint32, vec![4], None, vec![fill; 16]);
        let ma = meta(vec![1], 1, &[]);
        let mb = meta(vec![2], 1, &[]);
        let mc = meta(vec![3], 1, &[]);
        store.put(ma.clone(), vec![t(1)], 1000).expect("put a");
        store.put(mb.clone(), vec![t(2)], 1001).expect("put b");
        let outcome = store.put(mc.clone(), vec![t(3)], 1002).expect("put c");
        let id_a = entry_id(&ma);
        match outcome {
            PutOutcome::Stored { evicted, .. } => assert_eq!(evicted, vec![id_a]),
            other => panic!("expected stored, got {other:?}"),
        }
        assert_eq!(store.stats().entries, 2);
    }

    #[test]
    fn an_oversized_entry_is_skipped() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), Some(8), 1024, HUGE_FREE);
        let m = meta(vec![1], 1, &[]);
        let t = tensor("k", Dtype::Uint32, vec![4], None, vec![1; 16]);
        let outcome = store.put(m, vec![t], 1000).expect("put");
        assert_eq!(outcome, PutOutcome::Skipped { reason: "size_cap" });
    }

    #[test]
    fn low_disk_skips() {
        let dir = tempfile::tempdir().expect("tempdir");
        set_controlled_free(1u64 << 40);
        let mut store = open_store(dir.path(), Some(u64::MAX), 1, controlled_free);
        let t = |fill: u8| tensor("k", Dtype::Uint32, vec![4], None, vec![fill; 16]);
        store
            .put(meta(vec![1], 1, &[]), vec![t(1)], 1000)
            .expect("put a");
        store
            .put(meta(vec![2], 1, &[]), vec![t(2)], 1001)
            .expect("put b");
        set_controlled_free(0);
        let outcome = store
            .put(meta(vec![3], 1, &[]), vec![t(3)], 1002)
            .expect("put c");
        assert_eq!(outcome, PutOutcome::Skipped { reason: "low_disk" });
    }

    #[test]
    fn open_cleans_stale_files_and_gone_blobs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        {
            let mut store = open_store(root, None, 1024, HUGE_FREE);
            let m = meta(vec![1, 2, 3], 3, &[2]);
            let t = tensor("k", Dtype::Uint8, vec![4], None, vec![1, 2, 3, 4]);
            store.put(m, vec![t], 1000).expect("put");
        }
        // Delete the entry's blob so its row is dropped at the next open.
        let blob = blobs_of(root).remove(0);
        std::fs::remove_file(&blob).expect("remove blob");
        // An unreferenced blob.
        let orphan_dir = root.join("blobs").join("ab");
        std::fs::create_dir_all(&orphan_dir).expect("mkdir");
        std::fs::write(
            orphan_dir.join(format!("ab{}0.bin", "0".repeat(62))),
            vec![9],
        )
        .expect("write orphan");
        // A stale `.tmp-` file, two hours before the reopen's `now`.
        let tmp_path = root.join("stale.tmp-42");
        std::fs::write(&tmp_path, b"x").expect("write tmp");
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&tmp_path)
            .expect("open tmp");
        let old = UNIX_EPOCH + std::time::Duration::from_secs(100_000 - 7_200);
        file.set_modified(old).expect("set_modified");

        let config = store_config(root.to_path_buf(), None, 1024);
        let (_store, report) = Store::open_with(config, 100_000, HUGE_FREE).expect("open");
        assert_eq!(report.removed_temps, 1);
        assert_eq!(report.dropped_rows, 1);
        assert_eq!(report.removed_blobs, 1);
        assert_eq!(report.archived, None);
    }

    #[test]
    fn a_foreign_format_manifest_is_archived() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        std::fs::write(
            root.join("manifest.json"),
            r#"{"format": 999, "entries": {}}"#,
        )
        .expect("write manifest");
        std::fs::create_dir_all(root.join("blobs")).expect("mkdir blobs");
        let config = store_config(root.to_path_buf(), None, 1024);
        let (store, report) = Store::open_with(config, 12_345, HUGE_FREE).expect("open");
        let archive = root.join("archive-12345");
        assert_eq!(report.archived, Some(archive.clone()));
        assert!(archive.join("manifest.json").is_file());
        assert!(archive.join("blobs").is_dir());
        assert!(root.join("blobs").is_dir());
        assert_eq!(store.stats().entries, 0);
    }

    #[test]
    fn a_format_two_store_opens_and_is_written_as_three() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let m = meta(vec![1, 2, 3], 3, &[2]);
        {
            let mut store = open_store(root, None, 1024, HUGE_FREE);
            let t = tensor("k", Dtype::Uint8, vec![4], None, vec![9, 8, 7, 6]);
            store.put(m.clone(), vec![t], 1000).expect("put");
        }
        // Rewind the manifest to format 2, the way a pre-format-3 build wrote
        // it: its row carries no plans, which is what it ran.
        let manifest_path = root.join("manifest.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).expect("read"))
                .expect("manifest parses");
        let row = json["entries"].as_object().expect("entries object");
        let row = row.values().next().expect("one row");
        assert!(row["meta"].get("plans").is_none());
        json["format"] = serde_json::json!(2);
        std::fs::write(
            &manifest_path,
            serde_json::to_vec(&json).expect("serialize"),
        )
        .expect("rewrite manifest");
        let config = store_config(root.to_path_buf(), None, 1024);
        let (mut store, report) = Store::open_with(config, 1001, HUGE_FREE).expect("open");
        assert_eq!(report.archived, None);
        let loaded = store.load(&entry_id(&m), 1002).expect("load");
        assert_eq!(loaded.meta, m);
        // A merged entry written into it makes the manifest format 3, so a
        // build that reads only format 2 archives the store instead of
        // reading that checkpoint as unmerged.
        let mut second = meta(vec![4, 5, 6], 3, &[2]);
        second.plans = vec![(
            2,
            RanPlan {
                chunk: 2048,
                merged: true,
            },
        )];
        let t = tensor("k", Dtype::Uint8, vec![4], None, vec![1, 2, 3, 4]);
        store
            .put(second.clone(), vec![t], 1003)
            .expect("put second");
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).expect("read"))
                .expect("manifest parses");
        assert_eq!(json["format"], 3);
        let loaded = store.load(&entry_id(&second), 1004).expect("load second");
        assert_eq!(loaded.meta.plans, second.plans);
    }

    #[test]
    fn open_refuses_the_python_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let python_dir = dir.path().join(".mtplx").join("session-bank");
        let config = store_config(python_dir, None, 1024);
        let err = Store::open(config, 1000).expect_err("refuse");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(err.to_string().contains("session-bank"));
    }

    #[test]
    fn tiny_free_does_not_break_open() {
        // A `free_space` that returns a small constant still opens; puts that
        // cannot fit are skipped rather than crashing.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1, TINY_FREE);
        let m = meta(vec![1], 1, &[]);
        let t = tensor("k", Dtype::Uint32, vec![4], None, vec![1; 16]);
        let outcome = store.put(m, vec![t], 1000).expect("put");
        assert!(matches!(outcome, PutOutcome::Skipped { .. }));
    }

    #[test]
    fn remove_session_drops_only_that_sessions_rows_and_blobs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let mut store = open_store(root, None, 1024, HUGE_FREE);
        let mut m1 = meta(vec![1, 2, 3], 3, &[]);
        m1.session_id = Some("a".into());
        let mut m2 = meta(vec![4, 5, 6], 3, &[]);
        m2.session_id = Some("a".into());
        let mut m3 = meta(vec![7, 8, 9], 3, &[]);
        m3.session_id = Some("b".into());
        let t1 = tensor("k", Dtype::Uint8, vec![4], None, vec![1, 2, 3, 4]);
        let t2 = tensor("k", Dtype::Uint8, vec![4], None, vec![5, 6, 7, 8]);
        let t3 = tensor("k", Dtype::Uint8, vec![4], None, vec![9, 10, 11, 12]);
        store.put(m1, vec![t1], 1000).expect("put a1");
        store.put(m2, vec![t2], 1001).expect("put a2");
        store
            .put(m3.clone(), vec![t3.clone()], 1002)
            .expect("put b");
        assert_eq!(blobs_of(root).len(), 3);
        assert_eq!(store.remove_session("a").expect("remove a"), 2);
        assert_eq!(store.stats().entries, 1);
        assert_eq!(blobs_of(root).len(), 1);
        let loaded = store.load(&entry_id(&m3), 1003).expect("load b");
        assert_eq!(loaded.tensors, vec![t3]);
        assert_eq!(store.remove_session("a").expect("remove a again"), 0);
        assert_eq!(store.remove_session("nobody").expect("remove nobody"), 0);
        let reopened = open_store(root, None, 1024, HUGE_FREE);
        assert_eq!(reopened.stats().entries, 1);
    }

    #[test]
    fn archive_now_sets_the_store_aside_and_starts_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let mut store = open_store(root, None, 1024, HUGE_FREE);
        let m = meta(vec![1, 2, 3], 3, &[2]);
        let t = tensor("k", Dtype::Uint8, vec![4], None, vec![9, 8, 7, 6]);
        store.put(m.clone(), vec![t.clone()], 1000).expect("put");
        let archive = store.archive_now(5_000).expect("archive");
        assert_eq!(archive, root.join("archive-5000"));
        assert!(archive.join("manifest.json").is_file());
        assert_eq!(blobs_of(&archive).len(), 1);
        assert_eq!(store.stats().entries, 0);
        assert_eq!(blobs_of(root).len(), 0);
        let second = store.archive_now(5_000).expect("archive again");
        assert_eq!(second, root.join("archive-5000-1"));
        store
            .put(m.clone(), vec![t.clone()], 1001)
            .expect("put new");
        let loaded = store.load(&entry_id(&m), 1002).expect("load new");
        assert_eq!(loaded.tensors, vec![t]);
        let reopened = open_store(root, None, 1024, HUGE_FREE);
        assert_eq!(reopened.stats().entries, 1);
    }

    #[test]
    fn archive_now_on_a_never_written_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let mut store = open_store(root, None, 1024, HUGE_FREE);
        let archive = store.archive_now(7).expect("archive");
        assert_eq!(archive, root.join("archive-7"));
        assert!(archive.join("manifest.json").is_file());
    }

    #[test]
    fn sessions_count_named_and_unnamed_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut store = open_store(dir.path(), None, 1024, HUGE_FREE);
        let mut m1 = meta(vec![1], 1, &[]);
        m1.session_id = Some("a".into());
        let mut m2 = meta(vec![2], 1, &[]);
        m2.session_id = Some("a".into());
        let mut m3 = meta(vec![3], 1, &[]);
        m3.session_id = Some("b".into());
        let m4 = meta(vec![4], 1, &[]);
        let t = |fill: u8| tensor("k", Dtype::Uint8, vec![4], None, vec![fill; 4]);
        store.put(m1, vec![t(1)], 1000).expect("put a1");
        store.put(m2, vec![t(2)], 1001).expect("put a2");
        store.put(m3, vec![t(3)], 1002).expect("put b");
        store.put(m4, vec![t(4)], 1003).expect("put none");
        assert_eq!(store.sessions(), 2);
        assert_eq!(store.entries_without_session(), 1);
    }
}
