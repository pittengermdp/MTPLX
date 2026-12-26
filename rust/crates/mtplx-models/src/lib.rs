//! MTPLX model packs, without a model.
//!
//! - [`catalog`]: the official catalog, exported from `mtplx/model_catalog.py`
//!   by `rust/tools/catalog/export_catalog.py` into `catalog.json`;
//! - [`local`]: model roots and the local pack listing;
//! - [`resolve`]: a model name, alias, repo or URL to a repository;
//! - [`pull`]: downloads with resume and verification;
//! - [`app_settings`]: the app's `settings.json` (hidden models, model order);
//! - [`library`]: the cached-model library of `mtplx list` and `mtplx models`;
//! - [`drafter`]: the optional block drafter a pack's family pairs with;
//! - [`updates`]: update checks against the models manifest and the Hub
//!   (`mtplx models --check`);
//! - [`pyjson`]: Python's `json.dumps(…, sort_keys=True)` bytes.
//!
//! The CLI (`mtplx-rs pull`, `list`, `models`, `doctor`) and the app share
//! this crate.

pub mod app_settings;
pub mod catalog;
pub mod drafter;
pub mod library;
pub mod local;
pub mod pull;
pub mod pyjson;
pub mod resolve;
pub mod updates;

pub use catalog::{CatalogModel, catalog};

/// Errors of the models crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file or directory could not be read or written.
    #[error("{path}: {source}")]
    Io {
        /// The path.
        path: String,
        /// What went wrong.
        source: std::io::Error,
    },
    /// A document did not parse.
    #[error("{path}: {message}")]
    Parse {
        /// Where the document came from.
        path: String,
        /// What was wrong.
        message: String,
    },
    /// A model name resolves to no repository.
    #[error("{0}")]
    Resolve(String),
    /// A Hub request answered with an HTTP error status.
    #[error("{url}: HTTP {status}")]
    Http {
        /// The URL that was requested.
        url: String,
        /// The status the server answered.
        status: u16,
    },
    /// A request to the Hub failed on the network.
    #[error("{0}")]
    Network(String),
    /// A downloaded file did not match what the Hub declared.
    #[error("{path}: {message}")]
    Verify {
        /// The file that failed verification.
        path: String,
        /// What did not match.
        message: String,
    },
    /// A file asked for by name is not published at the revision.
    #[error("{0}")]
    Unpublished(String),
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;
