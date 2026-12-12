//! The session bank's bookkeeping, with no MLX: which stored turn a new
//! prompt can resume from and at which position, the Python server's miss
//! reasons when none can, and which entries a budget drops.
//!
//! The engine keeps the model state of each entry in its own map, keyed by
//! the [`EntryId`] the [`Index`] hands out.

mod index;

pub use index::{
    ACTIVE_PIN, CONTINUE_GAP, Decision, EntryId, EntryInfo, Evicted, Grid, Identity, Index,
    IndexConfig, MissReason, common_prefix, identity_mismatch,
};
