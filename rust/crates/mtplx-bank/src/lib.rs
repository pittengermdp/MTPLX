//! The session bank's bookkeeping, with no MLX: which stored turn a new
//! prompt can resume from and at which position, the Python server's miss
//! reasons when none can, and which entries a budget drops. Alongside the
//! RAM [`Index`], the [`Store`] keeps a cold tier on disk, so a conversation
//! can resume after its entry was evicted or the server restarted, and the
//! [`Writer`] moves entries to it on a background thread.
//!
//! The engine keeps the model state of each entry in its own map, keyed by
//! the [`EntryId`] the [`Index`] hands out.

pub mod admission;
mod index;
pub mod python;
pub mod spans;
mod store;
mod writer;

pub use admission::{MIN_PREFIX_TOKENS as PROMPT_PREFIX_MIN_TOKENS, prompt_prefix_commit_admitted};
pub use index::{
    ACTIVE_PIN, CONTINUE_GAP, Decision, EntryId, EntryInfo, Evicted, Grid, Identity, Index,
    IndexConfig, MissReason, common_prefix, identity_mismatch,
};
pub use python::{
    PythonAcceptance, PythonEntry, PythonEntryOutcome, PythonEntryReport, PythonError,
    PythonImportOptions, PythonImportReport, PythonPayload, PythonRow, PythonStore,
};
pub use store::{
    Dtype, EntryMeta, LoadedEntry, PutOutcome, ReconcileReport, STORE_DIR_NAME, STORE_FORMAT,
    SsdLookup, Store, StoreConfig, StoreStats, TEMP_MAX_AGE_SECS, TensorBytes, TokenAxis, entry_id,
    statvfs_free,
};
pub use writer::{Job, SubmitOutcome, Writer, WriterConfig, WriterStats};
