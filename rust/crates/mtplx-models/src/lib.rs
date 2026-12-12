//! MTPLX model packs, without a model.
//!
//! - [`catalog`]: the official catalog, exported from `mtplx/model_catalog.py`
//!   by `rust/tools/catalog/export_catalog.py` into `catalog.json`;
//! - [`local`]: model roots and the local pack listing;
//! - [`resolve`]: a model name, alias, repo or URL to a repository;
//! - [`pull`]: downloads with resume and verification.
//!
//! The CLI (`mtplx-rs pull`, `list`, `doctor`) and the app share this crate.

pub mod catalog;
pub mod local;
pub mod pull;
pub mod resolve;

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
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;
