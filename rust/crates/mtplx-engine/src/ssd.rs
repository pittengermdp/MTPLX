//! The session bank's SSD cold tier, on the engine thread.
//!
//! Every entry the RAM bank takes is written through to the store in
//! `~/.mtplx/rust-session-bank` ([`mtplx_bank::Store`]), newest first and the
//! newest per session only. The engine thread turns an entry's arrays into
//! bytes one array at a time while it serves nothing, and hands the finished
//! entry to the background writer ([`mtplx_bank::Writer`]), which pauses
//! while lanes run; so no stream waits behind a save. A lookup the RAM bank
//! cannot serve as far asks the store, and a hit there loads the entry's
//! bytes back into arrays and restores from them as from RAM.

mod admin;
pub use admin::{SsdAdmin, SsdArchived, SsdDescription};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError, TryLockError};
use std::time::{SystemTime, UNIX_EPOCH};

use mtplx_bank::spans::ran_at;
use mtplx_bank::{
    Dtype as DiskDtype, EntryId, EntryInfo, EntryMeta, Grid, Identity, Job, LoadedEntry, SsdLookup,
    Store, StoreConfig, StoreStats, TensorBytes, TokenAxis, Writer, WriterConfig,
};
use mtplx_mlx::mlx_rs::{Array, ArrayElement, Dtype};
use mtplx_qwen4::{Checkpoint, DraftRing, NamedArray, Positional};
use serde::{Deserialize, Serialize};

use crate::bank::{Payload, Saved, inexact_positions, plan_positions};
use crate::{Engine, Error, Result};

/// Rows of a token-axis block on disk: consecutive turns share every block
/// below their common prefix.
const BLOCK_ROWS: usize = 256;
/// Python's default `ssd_session_cache_min_prefix_tokens`.
const DEFAULT_MIN_PREFIX_TOKENS: usize = 512;

/// How the engine uses the SSD tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsdOptions {
    /// The store's directory (never the Python server's).
    pub dir: PathBuf,
    /// Write entries but never restore from them (`write-only`).
    pub write_only: bool,
    /// Entries with fewer tokens than this are not written, Python's
    /// `ssd_session_cache_min_prefix_tokens` (`skipped_too_short`).
    pub min_prefix_tokens: usize,
}

impl SsdOptions {
    /// `MTPLX_RS_SSD_MIN_PREFIX_TOKENS` when it names a positive count, else
    /// Python's 512.
    #[must_use]
    pub fn min_prefix_tokens_from_env() -> usize {
        std::env::var("MTPLX_RS_SSD_MIN_PREFIX_TOKENS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|&tokens| tokens > 0)
            .unwrap_or(DEFAULT_MIN_PREFIX_TOKENS)
    }

    /// Python's `_commit_prompt_prefix_for_request` for a request with
    /// `prompt_tokens` prompt ids and `tools_active`: whether its prompt
    /// prefix may be committed to the bank before decode. The SSD tier is
    /// enabled whenever these options exist (`on` and `write-only` both count
    /// as Python's `tier.enabled`), and the Rust bank is a copying store, so
    /// this passes `one_copy = false`.
    #[must_use]
    pub fn prompt_prefix_commit_admitted(&self, prompt_tokens: usize, tools_active: bool) -> bool {
        mtplx_bank::admission::prompt_prefix_commit_admitted(
            prompt_tokens,
            tools_active,
            true,
            self.min_prefix_tokens,
            false,
        )
    }

    /// Python's production store directory (`~/.mtplx/session-bank`), the
    /// default read-only import source for `mtplx-python-import`. Rust's own
    /// write target is [`SsdOptions::default_dir`]
    /// (`~/.mtplx/rust-session-bank`); the two layouts are different and are
    /// never written into the same directory.
    #[must_use]
    pub fn python_store_dir() -> Option<PathBuf> {
        mtplx_bank::python::default_python_store_dir()
    }

    /// `~/.mtplx/rust-session-bank`, restoring and writing.
    #[must_use]
    pub fn default_dir() -> Option<Self> {
        StoreConfig::default_dir().map(|dir| Self {
            dir,
            write_only: false,
            min_prefix_tokens: Self::min_prefix_tokens_from_env(),
        })
    }
}

/// Python's `_commit_prompt_prefix_for_request` for the engine's bank:
/// `ssd` is `Some` when the SSD cold tier is enabled and `None` when it is
/// off. A tools-active request always commits; a plain chat needs
/// `max(512, min_prefix_tokens)` tokens with the SSD tier, and without it
/// only Python's one-copy store would commit (false here: Rust's bank is a
/// copying store).
///
/// This is the wiring hook for `handle.rs`: a request's `tools_active` and
/// prompt length select whether `Banking::keep` retains prefill checkpoints
/// (Python sets `commit_prompt_prefix_to_bank` from this decision).
#[must_use]
pub fn prompt_prefix_commit_admitted(
    prompt_tokens: usize,
    tools_active: bool,
    ssd: Option<&SsdOptions>,
) -> bool {
    match ssd {
        Some(options) => options.prompt_prefix_commit_admitted(prompt_tokens, tools_active),
        None => mtplx_bank::admission::prompt_prefix_commit_admitted(
            prompt_tokens,
            tools_active,
            false,
            0,
            false,
        ),
    }
}

/// The SSD tier's numbers, for status readers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SsdStats {
    /// Entries on disk.
    pub entries: usize,
    /// Bytes of their blobs.
    pub bytes: u64,
    /// The disk budget.
    pub cap: u64,
    /// RAM entries waiting to be staged (one being staged included).
    pub pending: usize,
    /// Entries handed to the writer.
    pub staged: u64,
    /// Entries the writer wrote.
    pub written: u64,
    /// Entries the writer dropped (queue, backlog or hourly budget).
    pub dropped: u64,
    /// Entries skipped before staging because they hold fewer tokens than
    /// [`SsdStats::min_prefix_tokens`] (Python's `skipped_too_short`).
    pub skipped_short: u64,
    /// The tier's minimum stored token count.
    pub min_prefix_tokens: usize,
    /// Writes that failed.
    pub failed: u64,
    /// Lookups the store served.
    pub hits: u64,
    /// Lookups that skipped the store because the writer held it.
    pub busy_skips: u64,
    /// The last error the tier met.
    pub last_error: Option<String>,
}

/// One entry for the writer.
pub(crate) struct SsdJob {
    id: EntryId,
    session: Option<String>,
    meta: EntryMeta,
    tensors: Vec<TensorBytes>,
    bytes: u64,
}

impl Job for SsdJob {
    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn session(&self) -> Option<&str> {
        self.session.as_deref()
    }
}

/// An entry being turned into bytes.
struct Staging {
    id: EntryId,
    session: Option<String>,
    meta: EntryMeta,
    todo: Vec<NamedArray>,
    done: Vec<TensorBytes>,
    bytes: u64,
}

/// The SSD tier.
pub(crate) struct Cold {
    store: Arc<Mutex<Store>>,
    /// The store's numbers after its last change, readable while the
    /// writer holds the store.
    store_stats: Arc<Mutex<StoreStats>>,
    writer: Writer<SsdJob>,
    write_only: bool,
    min_prefix_tokens: usize,
    /// RAM entries to write, oldest first; one per session.
    pending: VecDeque<(EntryId, Option<String>)>,
    staging: Option<Staging>,
    staged: u64,
    skipped_short: u64,
    hits: u64,
    busy_skips: u64,
    last_error: Option<String>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

impl Cold {
    /// Open the store in `options.dir` (reconciling it) and start the writer.
    ///
    /// # Errors
    ///
    /// When the store cannot be opened (the Python server's directory is
    /// refused) or the writer thread cannot start.
    pub(crate) fn open(options: &SsdOptions, ram_bytes: u64) -> Result<Self> {
        let config = StoreConfig::from_env(options.dir.clone(), ram_bytes);
        let (store, _report) = Store::open(config, unix_now())
            .map_err(|error| Error::Request(format!("the SSD session cache: {error}")))?;
        let store_stats = Arc::new(Mutex::new(store.stats()));
        let store = Arc::new(Mutex::new(store));
        let (sink_store, sink_stats) = (Arc::clone(&store), Arc::clone(&store_stats));
        let writer = Writer::spawn(WriterConfig::from_env(), move |job: SsdJob| {
            let mut store = sink_store.lock().unwrap_or_else(PoisonError::into_inner);
            let outcome = store.put(job.meta, job.tensors, unix_now());
            *sink_stats.lock().unwrap_or_else(PoisonError::into_inner) = store.stats();
            outcome.map(|_| ()).map_err(|error| error.to_string())
        })
        .map_err(|error| Error::Request(format!("the SSD writer: {error}")))?;
        Ok(Self {
            store,
            store_stats,
            writer,
            write_only: options.write_only,
            min_prefix_tokens: options.min_prefix_tokens,
            pending: VecDeque::new(),
            staging: None,
            staged: 0,
            skipped_short: 0,
            hits: 0,
            busy_skips: 0,
            last_error: None,
        })
    }

    /// Queue RAM entry `id` of `session` for writing; it replaces a queued
    /// entry of the same session.
    pub(crate) fn queue(&mut self, id: EntryId, session: Option<String>) {
        if session.is_some() {
            self.pending.retain(|(_, queued)| *queued != session);
        }
        self.pending.push_back((id, session));
    }

    /// Tell the writer whether lanes are running.
    pub(crate) fn set_busy(&self, busy: bool) {
        self.writer.set_busy(busy);
    }

    /// Whether staging has work left.
    pub(crate) fn has_work(&self) -> bool {
        self.staging.is_some() || !self.pending.is_empty()
    }

    /// One unit of staging: start the newest queued entry still in RAM
    /// (`entry` gives its index info and payload), or turn one more array of
    /// the entry being staged into bytes, handing it to the writer when it is
    /// complete.
    pub(crate) fn stage_step<'a>(
        &mut self,
        engine: &Engine,
        entry: impl Fn(EntryId) -> Option<(&'a EntryInfo, &'a Payload)>,
    ) {
        if self.staging.is_none() {
            while let Some((id, session)) = self.pending.pop_back() {
                let Some((info, payload)) = entry(id) else {
                    continue;
                };
                if self.skip_too_short(info.tokens.len()) {
                    continue;
                }
                match staged_arrays(engine, info, payload) {
                    Ok(todo) => {
                        self.staging = Some(Staging {
                            id,
                            session,
                            meta: EntryMeta {
                                tokens: info.tokens.clone(),
                                prompt_len: info.prompt_len,
                                checkpoints: payload.positions(),
                                inexact: inexact_positions(&payload.checkpoints),
                                plans: plan_positions(&payload.checkpoints),
                                identity: info.identity.clone(),
                                session_id: info.session_id.clone(),
                            },
                            todo,
                            done: Vec::new(),
                            bytes: 0,
                        });
                    }
                    Err(error) => self.last_error = Some(error.to_string()),
                }
                break;
            }
            return;
        }
        let Some(staging) = self.staging.as_mut() else {
            return;
        };
        if let Some(named) = staging.todo.pop() {
            match tensor_bytes(&named) {
                Ok(tensor) => {
                    staging.bytes += u64::try_from(tensor.bytes.len()).unwrap_or(u64::MAX);
                    staging.done.push(tensor);
                }
                Err(error) => {
                    self.last_error = Some(error.to_string());
                    self.staging = None;
                }
            }
            return;
        }
        if let Some(staging) = self.staging.take() {
            self.staged += 1;
            self.writer.submit(SsdJob {
                id: staging.id,
                session: staging.session,
                meta: staging.meta,
                tensors: staging.done,
                bytes: staging.bytes,
            });
        }
    }

    /// Drop every queued write for the entries in `removed`: the pending
    /// entries, the one being staged and the writer's queued jobs. Returns
    /// how many writes went. A job the writer is already writing is not
    /// queued and finishes, as a running encode does in Python; the store's
    /// published entries are untouched either way.
    pub(crate) fn cancel_entries(&mut self, removed: &BTreeSet<EntryId>) -> usize {
        if removed.is_empty() {
            return 0;
        }
        let queued = self
            .pending
            .iter()
            .filter(|(id, _)| removed.contains(id))
            .count();
        self.pending.retain(|(id, _)| !removed.contains(id));
        let staging = if self
            .staging
            .as_ref()
            .is_some_and(|staging| removed.contains(&staging.id))
        {
            self.staging = None;
            1
        } else {
            0
        };
        queued + staging + self.writer.cancel(|job| removed.contains(&job.id))
    }

    /// Python's short-prompt prompt-prefix-commit admission for this tier
    /// (`_commit_prompt_prefix_for_request`): whether a request with
    /// `prompt_tokens` prompt ids and `tools_active` may commit its prompt
    /// prefix before decode. The tier's configured `min_prefix_tokens` is the
    /// minimum the SSD branch uses (with Python's 512 floor). `handle.rs`
    /// wires this into `Banking::keep`.
    #[must_use]
    pub(crate) fn admit_prompt_prefix(&self, prompt_tokens: usize, tools_active: bool) -> bool {
        mtplx_bank::admission::prompt_prefix_commit_admitted(
            prompt_tokens,
            tools_active,
            true,
            self.min_prefix_tokens,
            false,
        )
    }

    /// Count and skip an entry shorter than the tier's minimum prefix;
    /// Python's `put_entry` refuses it as `skipped_too_short` before writing.
    fn skip_too_short(&mut self, tokens: usize) -> bool {
        if tokens < self.min_prefix_tokens {
            self.skipped_short += 1;
            true
        } else {
            false
        }
    }

    /// Ask the store for `prompt`, beyond `floor` (where RAM would resume):
    /// the entry's payload and position, and whether the restore is exact, or
    /// the store's reason. The engine thread never waits for the writer: a
    /// store it holds is skipped (`ssd_busy`, counted in [`SsdStats::busy_skips`]).
    pub(crate) fn lookup(
        &mut self,
        engine: &Engine,
        prompt: &[i64],
        identity: &Identity,
        grid: Grid,
        floor: usize,
    ) -> std::result::Result<(Payload, usize, bool), String> {
        if self.write_only {
            return Err("ssd_cache_write_only".to_owned());
        }
        let mut store = match self.store.try_lock() {
            Ok(store) => store,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                self.busy_skips += 1;
                return Err("ssd_busy".to_owned());
            }
        };
        let (id, position, exact) = match store.lookup(prompt, identity, grid, floor) {
            SsdLookup::Hit {
                id,
                position,
                exact,
                ..
            } => (id, position, exact),
            SsdLookup::Miss(reason) => return Err(reason.to_owned()),
        };
        let loaded = store.load(&id, unix_now());
        *self
            .store_stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = store.stats();
        drop(store);
        let loaded = loaded?;
        let payload = payload_of(engine, loaded).map_err(|error| {
            let reason = format!("ssd_restore_error:{error}");
            self.last_error = Some(reason.clone());
            reason
        })?;
        self.hits += 1;
        Ok((payload, position, exact))
    }

    /// The tier's numbers now.
    pub(crate) fn stats(&self) -> SsdStats {
        let store = self
            .store_stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let writer = self.writer.stats();
        SsdStats {
            entries: store.entries,
            bytes: store.bytes,
            cap: store.cap,
            pending: self.pending.len() + usize::from(self.staging.is_some()),
            staged: self.staged,
            written: writer.written,
            dropped: writer.dropped,
            skipped_short: self.skipped_short,
            min_prefix_tokens: self.min_prefix_tokens,
            failed: writer.failed,
            hits: self.hits,
            busy_skips: self.busy_skips,
            last_error: self.last_error.clone().or(writer.last_error),
        }
    }
}

/// Every array of an entry to write, named by where it goes back: `C<p>.`
/// for the checkpoint at `p` (and its hidden row), `P.` for the trunk's
/// positional rows up to the last checkpoint, `H.` for the head's, `D.` for
/// the drafter's ring.
fn staged_arrays(engine: &Engine, info: &EntryInfo, payload: &Payload) -> Result<Vec<NamedArray>> {
    let rows = i32::try_from(payload.positions().last().copied().unwrap_or(0))
        .map_err(|_| Error::Request("an entry past i32 rows".into()))?;
    if rows == 0 || info.tokens.is_empty() {
        return Err(Error::Request("an entry without checkpoints".into()));
    }
    let ratio = engine.model.config().text.indexer_compress_ratio;
    let mut out = Vec::new();
    for saved in &payload.checkpoints {
        let prefix = format!("C{}.", saved.checkpoint.position());
        for named in saved.checkpoint.arrays()? {
            out.push(renamed(&prefix, named));
        }
        if let Some(hidden) = &saved.hidden {
            out.push(NamedArray {
                name: format!("{prefix}hidden"),
                array: hidden.clone(),
                token_axis: None,
            });
        }
    }
    for named in payload.positional.arrays(rows, ratio)? {
        out.push(renamed("P.", named));
    }
    if let Some(head) = &payload.head {
        for named in head.arrays(rows - 1, ratio)? {
            out.push(renamed("H.", named));
        }
    }
    if let Some(ring) = &payload.ring {
        for named in ring.named_arrays(rows)? {
            out.push(renamed("D.", named));
        }
    }
    Ok(out)
}

fn renamed(prefix: &str, named: NamedArray) -> NamedArray {
    NamedArray {
        name: format!("{prefix}{}", named.name),
        ..named
    }
}

/// The payload a loaded entry describes.
fn payload_of(engine: &Engine, loaded: LoadedEntry) -> Result<Payload> {
    let layers = engine.model.config().text.num_hidden_layers;
    let positions = loaded.meta.checkpoints.clone();
    let inexact = loaded.meta.inexact.clone();
    let plans = loaded.meta.plans.clone();
    let rows = i32::try_from(positions.iter().copied().max().unwrap_or(0))
        .map_err(|_| Error::Request("an entry past i32 rows".into()))?;
    let mut checkpoint_maps: BTreeMap<usize, BTreeMap<String, Array>> = BTreeMap::new();
    let mut hidden: BTreeMap<usize, Array> = BTreeMap::new();
    let (mut trunk, mut head, mut ring) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for tensor in loaded.tensors {
        let array = array_of(&tensor)?;
        let name = tensor.name;
        if let Some(rest) = name.strip_prefix('C') {
            let (position, field) = rest
                .split_once('.')
                .and_then(|(p, f)| Some((p.parse::<usize>().ok()?, f)))
                .ok_or_else(|| Error::Request(format!("{name}: not an entry array")))?;
            if field == "hidden" {
                hidden.insert(position, array);
            } else {
                checkpoint_maps
                    .entry(position)
                    .or_default()
                    .insert(field.to_owned(), array);
            }
        } else if let Some(field) = name.strip_prefix("P.") {
            trunk.insert(field.to_owned(), array);
        } else if let Some(field) = name.strip_prefix("H.") {
            head.insert(field.to_owned(), array);
        } else if let Some(field) = name.strip_prefix("D.") {
            ring.insert(field.to_owned(), array);
        } else {
            return Err(Error::Request(format!("{name}: not an entry array")));
        }
    }
    let mut checkpoints = Vec::new();
    for position in positions {
        let arrays = checkpoint_maps.remove(&position).unwrap_or_default();
        let at =
            i32::try_from(position).map_err(|_| Error::Request("a checkpoint past i32".into()))?;
        checkpoints.push(Saved {
            checkpoint: Checkpoint::from_arrays(at, layers, arrays)?,
            hidden: hidden.remove(&position),
            exact: !inexact.contains(&position),
            ran: ran_at(&plans, position),
        });
    }
    let ring = if ring.is_empty() {
        None
    } else {
        let count = engine.model.new_draft_ring()?.layer_count();
        Some(DraftRing::from_named_arrays(rows, count, ring)?)
    };
    Ok(Payload {
        checkpoints,
        positional: Positional::from_arrays(rows, layers, trunk)?,
        head: if head.is_empty() {
            None
        } else {
            Some(Positional::from_arrays(rows - 1, 1, head)?)
        },
        ring,
    })
}

fn disk_dtype(dtype: Dtype) -> Result<DiskDtype> {
    Ok(match dtype {
        Dtype::Bool => DiskDtype::Bool,
        Dtype::Uint8 => DiskDtype::Uint8,
        Dtype::Uint32 => DiskDtype::Uint32,
        Dtype::Int32 => DiskDtype::Int32,
        Dtype::Int64 => DiskDtype::Int64,
        Dtype::Float16 => DiskDtype::Float16,
        Dtype::Bfloat16 => DiskDtype::Bfloat16,
        Dtype::Float32 => DiskDtype::Float32,
        other => return Err(Error::Request(format!("no disk form for {other:?}"))),
    })
}

fn mlx_dtype(dtype: DiskDtype) -> Dtype {
    match dtype {
        DiskDtype::Bool => Dtype::Bool,
        DiskDtype::Uint8 => Dtype::Uint8,
        DiskDtype::Uint32 => Dtype::Uint32,
        DiskDtype::Int32 => Dtype::Int32,
        DiskDtype::Int64 => Dtype::Int64,
        DiskDtype::Float16 => Dtype::Float16,
        DiskDtype::Bfloat16 => Dtype::Bfloat16,
        DiskDtype::Float32 => Dtype::Float32,
    }
}

/// An array's row-major little-endian bytes (Apple silicon is
/// little-endian, so the words are copied as they are).
fn tensor_bytes(named: &NamedArray) -> Result<TensorBytes> {
    let dtype = disk_dtype(named.array.dtype())?;
    let array = named.array.contiguous()?;
    let bytes = match dtype.size() {
        1 => le_bytes(&array, u8::to_le_bytes)?,
        2 => le_bytes(&array, u16::to_le_bytes)?,
        4 => le_bytes(&array, u32::to_le_bytes)?,
        _ => le_bytes(&array, u64::to_le_bytes)?,
    };
    let shape = named
        .array
        .shape()
        .iter()
        .map(|&dim| usize::try_from(dim).unwrap_or(0))
        .collect();
    Ok(TensorBytes {
        name: named.name.clone(),
        dtype,
        shape,
        token_axis: named.token_axis.map(|axis| TokenAxis {
            axis,
            block_rows: BLOCK_ROWS,
        }),
        bytes,
    })
}

/// `array`'s elements read as words `T` of its width, each as `N`
/// little-endian bytes.
fn le_bytes<T: ArrayElement + Copy, const N: usize>(
    array: &Array,
    to_le: fn(T) -> [u8; N],
) -> Result<Vec<u8>> {
    let words = array.view::<T>()?.contiguous()?;
    let words = words
        .try_as_slice::<T>()
        .map_err(|error| Error::Request(format!("an array's bytes: {error}")))?;
    Ok(words.iter().flat_map(|&word| to_le(word)).collect())
}

/// The array `tensor`'s bytes hold.
fn array_of(tensor: &TensorBytes) -> Result<Array> {
    let shape: Vec<i32> = tensor
        .shape
        .iter()
        .map(|&dim| i32::try_from(dim))
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| Error::Request(format!("{}: a dimension past i32", tensor.name)))?;
    let words = match tensor.dtype.size() {
        1 => Array::from_slice(&tensor.bytes, &shape),
        2 => Array::from_slice(
            &words_of::<2, u16>(&tensor.bytes, u16::from_le_bytes),
            &shape,
        ),
        4 => Array::from_slice(
            &words_of::<4, u32>(&tensor.bytes, u32::from_le_bytes),
            &shape,
        ),
        _ => Array::from_slice(
            &words_of::<8, u64>(&tensor.bytes, u64::from_le_bytes),
            &shape,
        ),
    };
    Ok(words.view_dtype(mlx_dtype(tensor.dtype))?)
}

fn words_of<const N: usize, T>(bytes: &[u8], from: fn([u8; N]) -> T) -> Vec<T> {
    bytes
        .chunks_exact(N)
        .map(|chunk| {
            let mut word = [0u8; N];
            word.copy_from_slice(chunk);
            from(word)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;

    fn round_trip(array: &Array, token_axis: Option<usize>) -> Array {
        let named = NamedArray {
            name: "t".into(),
            array: array.clone(),
            token_axis,
        };
        let tensor = tensor_bytes(&named).expect("bytes");
        assert_eq!(
            tensor.bytes.len(),
            array.nbytes(),
            "{:?} bytes",
            array.dtype()
        );
        array_of(&tensor).expect("array")
    }

    #[test]
    fn short_entries_are_skipped_and_counted() {
        let dir = std::env::temp_dir().join(format!(
            "mtplx-engine-ssd-min-prefix-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let options = SsdOptions {
            dir: dir.clone(),
            write_only: false,
            min_prefix_tokens: 512,
        };
        let mut cold = Cold::open(&options, 8 << 30).expect("the SSD tier opens");
        assert!(!cold.skip_too_short(512));
        assert_eq!(cold.stats().skipped_short, 0);
        assert!(cold.skip_too_short(511));
        assert!(cold.skip_too_short(1));
        let stats = cold.stats();
        assert_eq!(stats.skipped_short, 2);
        assert_eq!(stats.min_prefix_tokens, 512);
        drop(cold);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn meta() -> EntryMeta {
        EntryMeta {
            tokens: vec![1, 2],
            prompt_len: 2,
            checkpoints: vec![1],
            inexact: Vec::new(),
            plans: Vec::new(),
            identity: Identity::new(),
            session_id: Some("queued".to_owned()),
        }
    }

    #[test]
    fn cancel_entries_drops_pending_staging_and_queued_writer_jobs() {
        let dir = std::env::temp_dir().join(format!(
            "mtplx-engine-ssd-cancel-entries-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let options = SsdOptions {
            dir: dir.clone(),
            write_only: false,
            min_prefix_tokens: 1,
        };
        let mut cold = Cold::open(&options, 8 << 30).expect("the SSD tier opens");
        // Busy keeps the writer from taking its job before it is cancelled.
        cold.set_busy(true);
        cold.queue(EntryId(1), Some("pending".to_owned()));
        cold.queue(EntryId(4), Some("kept".to_owned()));
        cold.staging = Some(Staging {
            id: EntryId(2),
            session: Some("staging".to_owned()),
            meta: meta(),
            todo: Vec::new(),
            done: Vec::new(),
            bytes: 0,
        });
        assert_eq!(
            cold.writer.submit(SsdJob {
                id: EntryId(3),
                session: Some("writing".to_owned()),
                meta: meta(),
                tensors: Vec::new(),
                bytes: 0,
            }),
            mtplx_bank::SubmitOutcome::Queued
        );
        // Entry 4's pending write and entry 1's pending write, plus staging.
        assert_eq!(cold.stats().pending, 3);
        assert_eq!(cold.writer.stats().queued, 1);
        let removed = BTreeSet::from([EntryId(1), EntryId(2), EntryId(3)]);
        assert_eq!(cold.cancel_entries(&removed), 3);
        assert_eq!(cold.cancel_entries(&removed), 0);
        assert!(cold.staging.is_none());
        assert!(cold.has_work());
        assert_eq!(cold.stats().pending, 1);
        assert_eq!(cold.writer.stats().queued, 0);
        assert_eq!(cold.cancel_all(), 1);
        assert!(!cold.has_work());
        drop(cold);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arrays_round_trip_through_bytes() {
        let floats: Vec<f32> = (0..24u8).map(|v| f32::from(v) * 0.37 - 3.0).collect();
        let f32s = Array::from_slice(&floats, &[2, 3, 4]);
        let back = round_trip(&f32s, Some(1));
        assert_eq!(back.shape(), f32s.shape());
        assert_eq!(back.as_slice::<f32>(), f32s.as_slice::<f32>());

        let bf16 = f32s.as_dtype(Dtype::Bfloat16).expect("bf16");
        let back = round_trip(&bf16, Some(2));
        assert_eq!(back.dtype(), Dtype::Bfloat16);
        let equal = back.eq(&bf16).expect("eq").all(None).expect("all");
        assert!(equal.item_exact::<bool>());

        let ids = Array::from_slice(&[1i64, -2, 3, i64::MAX, i64::MIN, 0], &[2, 3]);
        assert_eq!(
            round_trip(&ids, None).as_slice::<i64>(),
            ids.as_slice::<i64>()
        );

        // A strided view goes out row-major.
        let transposed = f32s.transpose_axes(&[0, 2, 1]).expect("transpose");
        let back = round_trip(&transposed, None);
        let equal = back.eq(&transposed).expect("eq").all(None).expect("all");
        assert!(equal.item_exact::<bool>());
        let column = f32s.index((.., .., 1..2));
        let back = round_trip(&column, None);
        let equal = back.eq(&column).expect("eq").all(None).expect("all");
        assert!(equal.item_exact::<bool>());
    }

    #[test]
    fn short_prompt_prefix_commit_admission_matches_python() {
        let options = SsdOptions {
            dir: std::env::temp_dir().join(format!(
                "mtplx-engine-ssd-admission-options-{}",
                std::process::id()
            )),
            write_only: false,
            min_prefix_tokens: 512,
        };
        // Tools-active requests always commit, even an empty prompt.
        for prompt in [0, 1, 511, 512, 10_000] {
            assert!(options.prompt_prefix_commit_admitted(prompt, true));
            assert!(prompt_prefix_commit_admitted(prompt, true, Some(&options)));
            assert!(prompt_prefix_commit_admitted(prompt, true, None));
        }
        // Plain chat with the SSD tier on: 512 is the floor, 511 is skipped,
        // and an empty prompt never commits.
        assert!(!options.prompt_prefix_commit_admitted(0, false));
        assert!(!options.prompt_prefix_commit_admitted(511, false));
        assert!(options.prompt_prefix_commit_admitted(512, false));
        assert!(options.prompt_prefix_commit_admitted(100_000, false));
        assert!(prompt_prefix_commit_admitted(512, false, Some(&options)));
        assert!(!prompt_prefix_commit_admitted(511, false, Some(&options)));

        // A higher tier minimum raises the plain-chat bar, but not the
        // tools-active one; a lower one still uses the 512 floor.
        let strict = SsdOptions {
            min_prefix_tokens: 1024,
            ..options.clone()
        };
        assert!(!strict.prompt_prefix_commit_admitted(1023, false));
        assert!(strict.prompt_prefix_commit_admitted(1024, false));
        assert!(strict.prompt_prefix_commit_admitted(1, true));
        let loose = SsdOptions {
            min_prefix_tokens: 128,
            ..options.clone()
        };
        assert!(!loose.prompt_prefix_commit_admitted(511, false));
        assert!(loose.prompt_prefix_commit_admitted(512, false));

        // `write-only` still counts as an enabled SSD tier (`tier.enabled`).
        let write_only = SsdOptions {
            write_only: true,
            ..options.clone()
        };
        assert!(write_only.prompt_prefix_commit_admitted(512, false));

        // SSD off: Rust's copying bank commits no plain-chat prompt prefix;
        // only a one-copy store would (Python's branch), and tools still do.
        assert!(!prompt_prefix_commit_admitted(512, false, None));
        assert!(!prompt_prefix_commit_admitted(100_000, false, None));
        assert!(prompt_prefix_commit_admitted(1, true, None));
        assert!(!mtplx_bank::admission::prompt_prefix_commit_admitted(
            100_000, false, false, 512, false
        ));

        // The Cold tier applies the same rule with its configured minimum.
        let dir =
            std::env::temp_dir().join(format!("mtplx-engine-ssd-admission-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cold_options = SsdOptions {
            dir: dir.clone(),
            write_only: false,
            min_prefix_tokens: 1024,
        };
        let cold = Cold::open(&cold_options, 8 << 30).expect("the SSD tier opens");
        assert!(!cold.admit_prompt_prefix(1023, false));
        assert!(cold.admit_prompt_prefix(1024, false));
        assert!(cold.admit_prompt_prefix(1, true));
        assert!(!cold.admit_prompt_prefix(0, false));
        drop(cold);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
