//! Read-only support for the Python server's SSD session-bank store, and a
//! tested importer into Rust's [`Store`].
//!
//! Python's cold tier (`mtplx/cache_bank/cold_tier.py`) keeps a SQLite
//! manifest (`manifest.sqlite`, one row per entry, `format_version` 3) beside
//! `entries/<xx>/<entry_id>/payload.json` and
//! `blobs/<xx>/<sha256>.bin`. Rust's store uses a JSON manifest and
//! content-addressed blocks. This module reads the Python layout without ever
//! modifying it, validates versions, lengths and digests, and converts the
//! compatible part of an entry into Rust's `C<pos>.`, `P.`, `H.` and `D.`
//! tensors ([`layout`]) so it can be written into a Rust store.
//!
//! Coexistence is deliberate: the Python store stays the Python server's
//! write target and is never opened by Rust for writing (`Store::open` still
//! refuses a directory named `.mtplx/session-bank`). The Rust store lives in
//! its own default directory (`~/.mtplx/rust-session-bank`); import is an
//! explicit offline step ([`import_store`] or the `mtplx-python-import`
//! binary). See `PYTHON_SSD_MIGRATION.md` for the operational notes.

pub mod layout;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use flate2::read::ZlibDecoder;
use rusqlite::{Connection, OpenFlags, Row as SqlRow};
use serde_json::{Map as JsonMap, Value};
use sha2::{Digest, Sha256};

use crate::index::Identity;
use crate::spans::RanPlan;
use crate::store::{PutOutcome, Store};

/// The on-disk format version of the Python store this module reads.
pub const PYTHON_FORMAT_VERSION: u32 = 3;

/// The payload-spec codec version whose tensor layout [`layout`] converts.
/// The live format-3 store is written with version 4 (`kvcache-v2`).
pub const PYTHON_CODEC_VERSION: u32 = 4;

/// The Python store's directory name under `~/.mtplx`.
pub const PYTHON_STORE_DIR_NAME: &str = "session-bank";

/// The Rust bank schema (`mtplx-engine`'s `BANK_SCHEMA`), placed in each
/// imported entry's identity beside `model` and the request's template.
pub const RUST_BANK_SCHEMA: &str = "rust-1";

/// Python's default tensor block size along the token axis.
pub const PYTHON_BLOCK_SIZE: usize = 256;

/// The columns a format-3 `entries` table must carry.
const REQUIRED_COLUMNS: &[&str] = &[
    "entry_id",
    "token_hash",
    "prefix_len",
    "token_ids_json",
    "model_path",
    "mtp_enabled",
    "hidden_variant",
    "template_hash",
    "mtp_history_policy",
    "draft_head_identity",
    "policy_fingerprint",
    "session_id",
    "snapshot_epoch",
    "mtp_snapshot_epoch",
    "capabilities_json",
    "block_size",
    "block_hashes_json",
    "entry_dir",
    "nbytes",
    "logical_nbytes",
    "physical_nbytes",
    "deduped_nbytes",
    "created_at_s",
    "last_access_s",
    "hits",
    "format_version",
    "trunk_fingerprint",
];

/// Why a Python store or entry could not be read or converted.
#[derive(Debug)]
pub enum PythonError {
    /// An I/O error on a named file.
    Io {
        /// The path being touched.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A SQLite error from the manifest.
    Sqlite(rusqlite::Error),
    /// A JSON parse error in a named file.
    Json {
        /// The file being parsed.
        path: PathBuf,
        /// The underlying error.
        source: serde_json::Error,
    },
    /// The manifest is not the format this reader understands.
    Format(String),
    /// The store or an entry failed validation.
    Invalid(String),
    /// The entry is well-formed but not convertible to Rust's layout (or
    /// was filtered out by [`PythonImportOptions`]).
    Incompatible(String),
    /// A blob's size or digest did not match its payload descriptor.
    Checksum(String),
    /// An entry id the manifest does not hold.
    NotFound(String),
    /// The Rust store refused a write.
    Store(std::io::Error),
}

impl fmt::Display for PythonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Sqlite(error) => write!(f, "manifest.sqlite: {error}"),
            Self::Json { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Format(reason) => write!(f, "Python session bank: {reason}"),
            Self::Invalid(reason) => write!(f, "invalid Python session-bank entry: {reason}"),
            Self::Incompatible(reason) => {
                write!(f, "Python entry not compatible with Rust: {reason}")
            }
            Self::Checksum(reason) => write!(f, "Python blob check failed: {reason}"),
            Self::NotFound(id) => write!(f, "no Python manifest row for entry {id}"),
            Self::Store(error) => write!(f, "the Rust store: {error}"),
        }
    }
}

impl std::error::Error for PythonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Sqlite(error) => Some(error),
            Self::Json { source, .. } => Some(source),
            Self::Store(error) => Some(error),
            _ => None,
        }
    }
}

impl From<rusqlite::Error> for PythonError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Sqlite(error)
    }
}

impl From<std::io::Error> for PythonError {
    fn from(error: std::io::Error) -> Self {
        Self::Store(error)
    }
}

fn io_error(path: &Path, source: std::io::Error) -> PythonError {
    PythonError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Lowercase hex of `bytes`.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
        out
    })
}

/// Lowercase hex of the SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex(&hasher.finalize())
}

fn check_sha256_hex(value: &str, what: &str) -> Result<(), PythonError> {
    if value.len() != 64
        || !value.bytes().all(|byte| byte.is_ascii_hexdigit())
        || value != value.to_ascii_lowercase()
    {
        return Err(PythonError::Invalid(format!(
            "{what}: {value:?} is not a lowercase SHA-256 hex digest"
        )));
    }
    Ok(())
}

/// Python's `token_hash`: SHA-256 of each token id as 8 little-endian bytes.
#[must_use]
pub fn python_token_hash(tokens: &[i64]) -> String {
    let mut hasher = Sha256::new();
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    hex(&hasher.finalize())
}

/// The identity object Python's `_entry_identity` hashes for `entry_id` and
/// block chains. With `include_session` false it is the block-chain view
/// (`_metadata_for_entry` drops `session_id`).
#[must_use]
pub fn identity_json(row: &PythonRow, include_session: bool) -> String {
    let mut map: BTreeMap<String, Value> = BTreeMap::new();
    map.insert("model_path".into(), Value::String(row.model_path.clone()));
    map.insert("mtp_enabled".into(), Value::Bool(row.mtp_enabled));
    map.insert(
        "hidden_variant".into(),
        opt_string_value(&row.hidden_variant),
    );
    map.insert("template_hash".into(), opt_string_value(&row.template_hash));
    map.insert(
        "mtp_history_policy".into(),
        opt_string_value(&row.mtp_history_policy),
    );
    map.insert(
        "draft_head_identity".into(),
        opt_string_value(&row.draft_head_identity),
    );
    map.insert(
        "policy_fingerprint".into(),
        opt_string_value(&row.policy_fingerprint),
    );
    if include_session {
        map.insert("session_id".into(), opt_string_value(&row.session_id));
    }
    // A `BTreeMap<String, Value>` always serializes; an error here would be a
    // bug and the id would then hash an empty object.
    serde_json::to_string(&map).unwrap_or_else(|_| "{}".to_owned())
}

fn opt_string_value(value: &Option<String>) -> Value {
    value
        .as_ref()
        .map_or(Value::Null, |text| Value::String(text.clone()))
}

/// Python's `entry_id_for`: first 32 hex chars of SHA-256 over the token
/// hash (as text), the compact sorted identity JSON, and the snapshot epochs
/// (the MTP epoch reads as 0 when absent).
#[must_use]
pub fn python_entry_id(row: &PythonRow) -> String {
    let mut hasher = Sha256::new();
    hasher.update(python_token_hash(&row.tokens).as_bytes());
    hasher.update(identity_json(row, true).as_bytes());
    hasher.update(row.snapshot_epoch.to_string().as_bytes());
    hasher.update(row.mtp_snapshot_epoch.unwrap_or(0).to_string().as_bytes());
    hex(&hasher.finalize()[..16])
}

/// Python's `chain_block_hashes`: a SHA-256 chain over blocks of up to
/// `block_size` token ids, each hash covering the identity JSON (without
/// `session_id`), the previous block's hex hash and the block's token bytes.
#[must_use]
pub fn python_block_hashes(row: &PythonRow) -> Vec<String> {
    let block = row.block_size.max(1);
    let identity = identity_json(row, false);
    let mut parent = String::new();
    let mut hashes = Vec::new();
    for chunk in row.tokens.chunks(block) {
        let mut hasher = Sha256::new();
        hasher.update(identity.as_bytes());
        hasher.update(parent.as_bytes());
        for token in chunk {
            hasher.update(token.to_le_bytes());
        }
        parent = hex(&hasher.finalize());
        hashes.push(parent.clone());
    }
    hashes
}

/// One row of Python's `entries` table, parsed from SQLite.
#[derive(Debug, Clone, PartialEq)]
pub struct PythonRow {
    /// The row's primary key (`entry_id_for`).
    pub entry_id: String,
    /// SHA-256 of the token ids (`token_hash`).
    pub token_hash: String,
    /// Prompt length; equals `tokens.len()` for format-3 rows.
    pub prefix_len: usize,
    /// The prompt's token ids (row `token_ids_json`, payload `token_ids`).
    pub tokens: Vec<i64>,
    /// The model pack path the entry ran.
    pub model_path: String,
    /// Whether the draft head (MTP) was enabled.
    pub mtp_enabled: bool,
    /// The hidden-state variant (`post_norm` on the live pack).
    pub hidden_variant: Option<String>,
    /// The chat-template hash.
    pub template_hash: Option<String>,
    /// The MTP history policy (`committed` / `last_window` / ...).
    pub mtp_history_policy: Option<String>,
    /// The draft head identity.
    pub draft_head_identity: Option<String>,
    /// The request-policy fingerprint.
    pub policy_fingerprint: Option<String>,
    /// The session the turn ran in.
    pub session_id: Option<String>,
    /// The snapshot epoch the entry was written at.
    pub snapshot_epoch: i64,
    /// The MTP snapshot epoch, when the entry carries MTP history.
    pub mtp_snapshot_epoch: Option<i64>,
    /// Capability flags (`mtp_full`, `ar_insert`, ...).
    pub capabilities: Vec<String>,
    /// Token-axis block size (`256`).
    pub block_size: usize,
    /// The manifest's token block hash chain.
    pub block_hashes: Vec<String>,
    /// Entry directory relative to the store root (`entries/<xx>/<id>`).
    pub entry_dir: String,
    /// Logical bytes the entry's payload names.
    pub nbytes: u64,
    /// Uncompressed sum of stored blobs.
    pub logical_nbytes: u64,
    /// Bytes actually written to blob files.
    pub physical_nbytes: u64,
    /// Bytes deduplicated against other entries.
    pub deduped_nbytes: u64,
    /// Creation time, Unix seconds.
    pub created_at_s: f64,
    /// Last access time, Unix seconds.
    pub last_access_s: f64,
    /// Hits reported by the manifest.
    pub hits: u64,
    /// The row's format version; must be [`PYTHON_FORMAT_VERSION`].
    pub format_version: u32,
    /// The trunk fingerprint (policy without per-request or MTP keys).
    pub trunk_fingerprint: Option<String>,
}

impl PythonRow {
    /// The entry's format version as an error when it is not
    /// [`PYTHON_FORMAT_VERSION`].
    pub fn check_format(&self) -> Result<(), PythonError> {
        if self.format_version == PYTHON_FORMAT_VERSION {
            Ok(())
        } else {
            Err(PythonError::Incompatible(format!(
                "format_version {} (expected {PYTHON_FORMAT_VERSION})",
                self.format_version
            )))
        }
    }

    /// The manifest's own integrity checks: token hash, entry id, block hash
    /// chain, token length and entry path.
    ///
    /// # Errors
    ///
    /// [`PythonError::Invalid`] when a derived field disagrees with the row.
    pub fn validate_integrity(&self) -> Result<(), PythonError> {
        if self.prefix_len != self.tokens.len() {
            return Err(PythonError::Invalid(format!(
                "entry {}: prefix_len {} but {} token ids",
                self.entry_id,
                self.prefix_len,
                self.tokens.len()
            )));
        }
        if self.block_size == 0 {
            return Err(PythonError::Invalid(format!(
                "entry {}: block_size 0",
                self.entry_id
            )));
        }
        let tokens_hash = python_token_hash(&self.tokens);
        if tokens_hash != self.token_hash {
            return Err(PythonError::Invalid(format!(
                "entry {}: token_hash {} does not match the token ids ({tokens_hash})",
                self.entry_id, self.token_hash
            )));
        }
        let expected_id = python_entry_id(self);
        if expected_id != self.entry_id {
            return Err(PythonError::Invalid(format!(
                "entry {}: entry_id does not match its identity/epochs ({expected_id})",
                self.entry_id
            )));
        }
        let hashes = python_block_hashes(self);
        if hashes != self.block_hashes {
            return Err(PythonError::Invalid(format!(
                "entry {}: block_hashes do not match the token chain ({} listed, {} derived)",
                self.entry_id,
                self.block_hashes.len(),
                hashes.len()
            )));
        }
        safe_entry_dir(Path::new("."), &self.entry_dir)?;
        Ok(())
    }
}

/// One blob descriptor from `payload.json`'s `tensor_blobs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonBlob {
    /// The tensor unit's name (`tensor_00000000`).
    pub name: String,
    /// SHA-256 of the file's bytes as stored (of the uncompressed bytes when
    /// `encoding` is `"zlib"`).
    pub sha256: String,
    /// Uncompressed byte length.
    pub nbytes: u64,
    /// `"zlib"` when the blob file is compressed, else `None`.
    pub encoding: Option<String>,
    /// The compressed file length, when `encoding` is `"zlib"`.
    pub stored_nbytes: Option<u64>,
}

/// The parsed `payload.json` of one Python entry.
#[derive(Debug, Clone)]
pub struct PythonPayload {
    /// Payload format version (must be 3).
    pub format_version: u32,
    /// Payload-spec codec version (`4` for the convertible layout).
    pub codec_version: u32,
    /// The payload's metadata object.
    pub metadata: JsonMap<String, Value>,
    /// The raw `payload_spec` tree.
    pub spec: Value,
    /// Every tensor blob descriptor, by name.
    pub blobs: BTreeMap<String, PythonBlob>,
    /// The payload's `tensor_names` list (all blob names).
    pub tensor_names: Vec<String>,
}

impl PythonPayload {
    /// Parse and validate a `payload.json` document.
    ///
    /// # Errors
    ///
    /// [`PythonError::Json`] for unreadable JSON, [`PythonError::Invalid`] for
    /// a wrong shape, version, missing field or inconsistent tensor leaf.
    pub fn parse(path: &Path, text: &str) -> Result<Self, PythonError> {
        let value: Value = serde_json::from_str(text).map_err(|source| PythonError::Json {
            path: path.to_path_buf(),
            source,
        })?;
        let object = value.as_object().ok_or_else(|| {
            PythonError::Invalid(format!("{}: payload is not an object", path.display()))
        })?;
        let format_version = json_u32(object, "format_version", "payload")?;
        let metadata = object
            .get("metadata")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                PythonError::Invalid(format!(
                    "{}: payload.metadata is not an object",
                    path.display()
                ))
            })?
            .clone();
        let spec = object.get("payload_spec").cloned().ok_or_else(|| {
            PythonError::Invalid(format!("{}: payload has no payload_spec", path.display()))
        })?;
        if !spec.is_object() {
            return Err(PythonError::Invalid(format!(
                "{}: payload_spec is not an object",
                path.display()
            )));
        }
        let codec_version = spec
            .get("codec_version")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| {
                PythonError::Invalid(format!(
                    "{}: payload_spec.codec_version is missing or not an integer",
                    path.display()
                ))
            })?;
        let raw_blobs = object
            .get("tensor_blobs")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                PythonError::Invalid(format!(
                    "{}: payload.tensor_blobs is not an object",
                    path.display()
                ))
            })?;
        let mut blobs = BTreeMap::new();
        for (name, raw) in raw_blobs {
            let blob = parse_blob(name, raw).map_err(|reason| {
                PythonError::Invalid(format!("{}: tensor_blobs.{name}: {reason}", path.display()))
            })?;
            blobs.insert(name.clone(), blob);
        }
        let tensor_names = match object.get("tensor_names") {
            Some(Value::Array(items)) => {
                let mut names = Vec::with_capacity(items.len());
                for item in items {
                    let name = item.as_str().ok_or_else(|| {
                        PythonError::Invalid(format!(
                            "{}: tensor_names holds a non-string",
                            path.display()
                        ))
                    })?;
                    names.push(name.to_owned());
                }
                let unique: BTreeSet<&String> = names.iter().collect();
                if unique.len() != names.len() {
                    return Err(PythonError::Invalid(format!(
                        "{}: tensor_names has duplicates",
                        path.display()
                    )));
                }
                let listed: BTreeSet<&String> = names.iter().collect();
                let known: BTreeSet<&String> = blobs.keys().collect();
                if listed != known {
                    return Err(PythonError::Invalid(format!(
                        "{}: tensor_names and tensor_blobs disagree",
                        path.display()
                    )));
                }
                names
            }
            Some(_) => {
                return Err(PythonError::Invalid(format!(
                    "{}: tensor_names is not an array",
                    path.display()
                )));
            }
            None => blobs.keys().cloned().collect(),
        };
        layout::validate_spec_tensors(&spec, &blobs)?;
        Ok(Self {
            format_version,
            codec_version,
            metadata,
            spec,
            blobs,
            tensor_names,
        })
    }

    /// Check the payload against its manifest row: version, identity fields,
    /// token list, epochs, sizes, capabilities and block hashes.
    ///
    /// # Errors
    ///
    /// [`PythonError::Invalid`] naming the first field that disagrees.
    pub fn check_against_row(&self, row: &PythonRow) -> Result<(), PythonError> {
        let invalid =
            |message: String| PythonError::Invalid(format!("entry {}: {message}", row.entry_id));
        if self.format_version != row.format_version || self.format_version != PYTHON_FORMAT_VERSION
        {
            return Err(invalid(format!(
                "payload format_version {} (row {}, expected {PYTHON_FORMAT_VERSION})",
                self.format_version, row.format_version
            )));
        }
        let meta = &self.metadata;
        let check_str = |key: &str, expected: &str| -> Result<(), PythonError> {
            let actual = meta_str(meta, key)?;
            if actual != expected {
                return Err(invalid(format!(
                    "metadata.{key} {actual:?} does not match the row {expected:?}"
                )));
            }
            Ok(())
        };
        let check_opt = |key: &str, expected: &Option<String>| -> Result<(), PythonError> {
            let actual = meta_opt_str(meta, key)?;
            if &actual != expected {
                return Err(invalid(format!(
                    "metadata.{key} {actual:?} does not match the row {expected:?}"
                )));
            }
            Ok(())
        };
        check_str("entry_id", &row.entry_id)?;
        check_str("token_hash", &row.token_hash)?;
        check_str("model_path", &row.model_path)?;
        check_opt("hidden_variant", &row.hidden_variant)?;
        check_opt("template_hash", &row.template_hash)?;
        check_opt("mtp_history_policy", &row.mtp_history_policy)?;
        check_opt("draft_head_identity", &row.draft_head_identity)?;
        check_opt("policy_fingerprint", &row.policy_fingerprint)?;
        check_opt("trunk_fingerprint", &row.trunk_fingerprint)?;
        check_opt("session_id", &row.session_id)?;
        if meta_bool(meta, "mtp_enabled")? != row.mtp_enabled {
            return Err(invalid(
                "metadata.mtp_enabled disagrees with the row".into(),
            ));
        }
        if meta_u64(meta, "prefix_len")? != row.prefix_len as u64 {
            return Err(invalid("metadata.prefix_len disagrees with the row".into()));
        }
        let tokens = meta_i64_list(meta, "token_ids")?;
        if tokens != row.tokens {
            return Err(invalid("metadata.token_ids disagrees with the row".into()));
        }
        if meta_i64(meta, "snapshot_epoch")? != row.snapshot_epoch {
            return Err(invalid(
                "metadata.snapshot_epoch disagrees with the row".into(),
            ));
        }
        if meta_opt_i64(meta, "mtp_snapshot_epoch")? != row.mtp_snapshot_epoch {
            return Err(invalid(
                "metadata.mtp_snapshot_epoch disagrees with the row".into(),
            ));
        }
        let capabilities: BTreeSet<String> = meta_string_list(meta, "capabilities")?
            .into_iter()
            .collect();
        let row_capabilities: BTreeSet<String> = row.capabilities.iter().cloned().collect();
        if capabilities != row_capabilities {
            return Err(invalid(
                "metadata.capabilities disagrees with the row".into(),
            ));
        }
        if meta_u64(meta, "block_size")? != row.block_size as u64 {
            return Err(invalid("metadata.block_size disagrees with the row".into()));
        }
        if meta_string_list(meta, "block_hashes")? != row.block_hashes {
            return Err(invalid(
                "metadata.block_hashes disagrees with the row".into(),
            ));
        }
        for (key, expected) in [
            ("nbytes", row.nbytes),
            ("logical_nbytes", row.logical_nbytes),
            ("physical_nbytes", row.physical_nbytes),
            ("deduped_nbytes", row.deduped_nbytes),
        ] {
            if meta_u64(meta, key)? != expected {
                return Err(invalid(format!("metadata.{key} disagrees with the row")));
            }
        }
        let created = meta_f64(meta, "created_at_s")?;
        if (created - row.created_at_s).abs() > 1e-6 {
            return Err(invalid(
                "metadata.created_at_s disagrees with the row".into(),
            ));
        }
        let has_recurrent = self
            .spec
            .get("has_recurrent")
            .and_then(Value::as_bool)
            .ok_or_else(|| invalid("payload_spec.has_recurrent is missing or not a bool".into()))?;
        if meta_bool(meta, "has_recurrent")? != has_recurrent {
            return Err(invalid(
                "metadata.has_recurrent disagrees with payload_spec".into(),
            ));
        }
        let boundary_count = self
            .spec
            .get("gdn_boundaries")
            .and_then(Value::as_array)
            .map_or(0, Vec::len) as u64;
        if meta_u64(meta, "gdn_boundary_count")? != boundary_count {
            return Err(invalid(
                "metadata.gdn_boundary_count disagrees with payload_spec.gdn_boundaries".into(),
            ));
        }
        Ok(())
    }
}

fn parse_blob(name: &str, raw: &Value) -> Result<PythonBlob, String> {
    let object = raw.as_object().ok_or("descriptor is not an object")?;
    let sha256 = object
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or("descriptor has no string sha256")?
        .to_owned();
    check_sha256_hex(&sha256, "sha256").map_err(|error| error.to_string())?;
    let nbytes = object
        .get("nbytes")
        .and_then(Value::as_u64)
        .ok_or("descriptor has no integer nbytes")?;
    let encoding = match object.get("encoding") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => return Err("descriptor encoding is not a string".into()),
    };
    let stored_nbytes = match object.get("stored_nbytes") {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => Some(
            number
                .as_u64()
                .ok_or("descriptor stored_nbytes is not a non-negative integer")?,
        ),
        Some(_) => return Err("descriptor stored_nbytes is not an integer".into()),
    };
    match encoding.as_deref() {
        None => {
            if stored_nbytes.is_some() {
                return Err("stored_nbytes is set without encoding".into());
            }
        }
        Some("zlib") => {
            if stored_nbytes.is_none() {
                return Err("zlib descriptor has no stored_nbytes".into());
            }
        }
        Some(other) => return Err(format!("unsupported encoding {other:?}")),
    }
    Ok(PythonBlob {
        name: name.to_owned(),
        sha256,
        nbytes,
        encoding,
        stored_nbytes,
    })
}

/// One validated Python entry: manifest row, payload and locations.
#[derive(Debug, Clone)]
pub struct PythonEntry {
    /// The manifest row.
    pub row: PythonRow,
    /// The parsed payload.
    pub payload: PythonPayload,
    /// The entry's directory (absolute, inside the Python store).
    pub dir: PathBuf,
    /// `dir/payload.json`.
    pub payload_path: PathBuf,
}

impl PythonEntry {
    /// The manifest's entry id.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.row.entry_id
    }
}

/// A read-only handle on one Python SSD store (`manifest.sqlite` beside
/// `entries/` and `blobs/`).
pub struct PythonStore {
    base_dir: PathBuf,
    conn: Connection,
}

impl fmt::Debug for PythonStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PythonStore")
            .field("base_dir", &self.base_dir)
            .finish_non_exhaustive()
    }
}

impl PythonStore {
    /// Open the Python store at `dir` read-only and check its manifest
    /// schema. Nothing is created or modified.
    ///
    /// # Errors
    ///
    /// [`PythonError::Invalid`] when `manifest.sqlite` is missing or not a
    /// format-3 manifest, [`PythonError::Sqlite`] on a SQLite failure.
    pub fn open(dir: &Path) -> Result<Self, PythonError> {
        let manifest = dir.join("manifest.sqlite");
        if !manifest.is_file() {
            return Err(PythonError::Invalid(format!(
                "{}: no manifest.sqlite",
                manifest.display()
            )));
        }
        let conn = Connection::open_with_flags(
            &manifest,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(Duration::from_secs(5))?;
        let store = Self {
            base_dir: dir.to_path_buf(),
            conn,
        };
        store.check_schema()?;
        Ok(store)
    }

    /// The store's root directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.base_dir
    }

    /// `manifest.sqlite`'s path.
    #[must_use]
    pub fn manifest_path(&self) -> PathBuf {
        self.base_dir.join("manifest.sqlite")
    }

    fn check_schema(&self) -> Result<(), PythonError> {
        let mut stmt = self.conn.prepare("PRAGMA table_info(entries)")?;
        let mut rows = stmt.query([])?;
        let mut columns = BTreeSet::new();
        while let Some(row) = rows.next()? {
            let name: String = row.get(1)?;
            columns.insert(name);
        }
        if columns.is_empty() {
            return Err(PythonError::Format(
                "manifest.sqlite has no entries table".into(),
            ));
        }
        let missing: Vec<&str> = REQUIRED_COLUMNS
            .iter()
            .copied()
            .filter(|column| !columns.contains(*column))
            .collect();
        if !missing.is_empty() {
            return Err(PythonError::Format(format!(
                "manifest.sqlite entries table misses columns: {}",
                missing.join(", ")
            )));
        }
        Ok(())
    }

    const SELECT: &'static str = "SELECT entry_id, token_hash, prefix_len, token_ids_json, model_path, \
         mtp_enabled, hidden_variant, template_hash, mtp_history_policy, draft_head_identity, \
         policy_fingerprint, session_id, snapshot_epoch, mtp_snapshot_epoch, capabilities_json, \
         block_size, block_hashes_json, entry_dir, nbytes, logical_nbytes, physical_nbytes, \
         deduped_nbytes, created_at_s, last_access_s, hits, format_version, trunk_fingerprint \
         FROM entries";

    /// Every manifest row, newest `last_access_s` first.
    ///
    /// # Errors
    ///
    /// SQLite or row-parse failures.
    pub fn rows(&self) -> Result<Vec<PythonRow>, PythonError> {
        let sql = format!("{} ORDER BY last_access_s DESC, entry_id ASC", Self::SELECT);
        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(python_row_from_sql(row)?);
        }
        Ok(out)
    }

    /// One manifest row by id.
    ///
    /// # Errors
    ///
    /// SQLite or row-parse failures.
    pub fn row(&self, entry_id: &str) -> Result<Option<PythonRow>, PythonError> {
        let sql = format!("{} WHERE entry_id = ?1", Self::SELECT);
        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows = stmt.query([entry_id])?;
        match rows.next()? {
            Some(row) => Ok(Some(python_row_from_sql(row)?)),
            None => Ok(None),
        }
    }

    /// Number of manifest rows.
    ///
    /// # Errors
    ///
    /// SQLite failures.
    pub fn len(&self) -> Result<usize, PythonError> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM entries", [], |row| row.get(0))?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    /// Whether the manifest has no rows.
    ///
    /// # Errors
    ///
    /// SQLite failures.
    pub fn is_empty(&self) -> Result<bool, PythonError> {
        Ok(self.len()? == 0)
    }

    /// Load and validate entry `entry_id`: manifest integrity, format
    /// version, payload metadata against the row, payload tensor references,
    /// and that every blob file exists at its declared length.
    ///
    /// Blob digests are verified when bytes are read ([`Self::read_blob`]) or
    /// by [`Self::verify_blob_digests`]; this method stats each file.
    ///
    /// # Errors
    ///
    /// [`PythonError::NotFound`] for an unknown id,
    /// [`PythonError::Incompatible`] for a non-format-3 row, and
    /// [`PythonError::Invalid`]/[`PythonError::Io`] for any corruption.
    pub fn load_entry(&self, entry_id: &str) -> Result<PythonEntry, PythonError> {
        let row = self
            .row(entry_id)?
            .ok_or_else(|| PythonError::NotFound(entry_id.to_owned()))?;
        row.validate_integrity()?;
        row.check_format()?;
        let dir = safe_entry_dir(&self.base_dir, &row.entry_dir)?;
        let payload_path = dir.join("payload.json");
        let text = std::fs::read_to_string(&payload_path)
            .map_err(|error| io_error(&payload_path, error))?;
        let payload = PythonPayload::parse(&payload_path, &text)?;
        payload.check_against_row(&row)?;
        for blob in payload.blobs.values() {
            self.check_blob_metadata(blob)?;
        }
        Ok(PythonEntry {
            row,
            payload,
            dir,
            payload_path,
        })
    }

    /// The absolute path of a blob file (`blobs/<xx>/<sha256>.bin`).
    #[must_use]
    pub fn blob_path(&self, sha256: &str) -> PathBuf {
        blob_path(&self.base_dir, sha256)
    }

    fn check_blob_metadata(&self, blob: &PythonBlob) -> Result<(), PythonError> {
        let path = self.blob_path(&blob.sha256);
        let metadata = std::fs::metadata(&path).map_err(|error| io_error(&path, error))?;
        if !metadata.is_file() {
            return Err(PythonError::Invalid(format!(
                "blob {}: {} is not a file",
                blob.name,
                path.display()
            )));
        }
        let expected = blob
            .stored_nbytes
            .filter(|_| blob.encoding.as_deref() == Some("zlib"))
            .unwrap_or(blob.nbytes);
        if metadata.len() != expected {
            return Err(PythonError::Invalid(format!(
                "blob {}: {} holds {} bytes, {} expected",
                blob.name,
                path.display(),
                metadata.len(),
                expected
            )));
        }
        Ok(())
    }

    /// Read, verify and decompress blob `blob`: its file length and SHA-256
    /// are checked against the descriptor before any zlib decode, and the
    /// decoded length against `nbytes`.
    ///
    /// # Errors
    ///
    /// [`PythonError::Io`] for a missing/unreadable file,
    /// [`PythonError::Checksum`] for a size, digest or zlib failure.
    pub fn read_blob(&self, blob: &PythonBlob) -> Result<Vec<u8>, PythonError> {
        let path = self.blob_path(&blob.sha256);
        let raw = std::fs::read(&path).map_err(|error| io_error(&path, error))?;
        let expected = blob
            .stored_nbytes
            .filter(|_| blob.encoding.as_deref() == Some("zlib"))
            .unwrap_or(blob.nbytes);
        if raw.len() as u64 != expected {
            return Err(PythonError::Checksum(format!(
                "blob {}: {} holds {} bytes, {} expected",
                blob.name,
                path.display(),
                raw.len(),
                expected
            )));
        }
        let actual = sha256_hex(&raw);
        if actual != blob.sha256 {
            return Err(PythonError::Checksum(format!(
                "blob {}: {} has SHA-256 {actual}, descriptor says {}",
                blob.name,
                path.display(),
                blob.sha256
            )));
        }
        match blob.encoding.as_deref() {
            None => {
                if raw.len() as u64 != blob.nbytes {
                    return Err(PythonError::Checksum(format!(
                        "blob {}: {} holds {} bytes, {} expected",
                        blob.name,
                        path.display(),
                        raw.len(),
                        blob.nbytes
                    )));
                }
                Ok(raw)
            }
            Some("zlib") => {
                let mut decoder = ZlibDecoder::new(&raw[..]);
                let mut out = Vec::new();
                decoder.read_to_end(&mut out).map_err(|error| {
                    PythonError::Checksum(format!("blob {}: zlib decode: {error}", blob.name))
                })?;
                if out.len() as u64 != blob.nbytes {
                    return Err(PythonError::Checksum(format!(
                        "blob {}: decoded {} bytes, {} expected",
                        blob.name,
                        out.len(),
                        blob.nbytes
                    )));
                }
                Ok(out)
            }
            Some(other) => Err(PythonError::Invalid(format!(
                "blob {}: unsupported encoding {other:?}",
                blob.name
            ))),
        }
    }

    /// Verify every blob of `entry` (length, SHA-256 and decompression).
    ///
    /// # Errors
    ///
    /// Any [`PythonStore::read_blob`] failure.
    pub fn verify_blob_digests(&self, entry: &PythonEntry) -> Result<(), PythonError> {
        for blob in entry.payload.blobs.values() {
            let _ = self.read_blob(blob)?;
        }
        Ok(())
    }

    /// Validate every row without converting or writing anything: metadata,
    /// payload layout and [`PythonImportOptions`] acceptance. With
    /// `options.verify_blob_digests` every blob is read and hashed (slow on a
    /// large store; metadata-only otherwise).
    ///
    /// # Errors
    ///
    /// SQLite failures from listing rows; per-entry problems are reported as
    /// [`PythonEntryOutcome`] values.
    pub fn validate_all(
        &self,
        options: &PythonImportOptions,
    ) -> Result<PythonImportReport, PythonError> {
        let mut rows = self.rows()?;
        if !options.only_entries.is_empty() {
            rows.retain(|row| options.only_entries.iter().any(|id| id == &row.entry_id));
        }
        if let Some(limit) = options.limit {
            rows.truncate(limit);
        }
        let mut report = PythonImportReport {
            source: self.base_dir.clone(),
            target: PathBuf::new(),
            scanned: rows.len(),
            ..PythonImportReport::default()
        };
        for row in rows {
            let mut entry_report = PythonEntryReport {
                entry_id: row.entry_id.clone(),
                prefix_len: row.prefix_len,
                nbytes: row.nbytes,
                outcome: PythonEntryOutcome::Invalid {
                    reason: String::new(),
                },
                notes: Vec::new(),
            };
            let outcome: Result<(PythonEntryOutcome, Vec<String>), PythonError> = (|| {
                if let Some(reason) = options.reject(&row) {
                    return Ok((PythonEntryOutcome::Skipped { reason }, Vec::new()));
                }
                row.validate_integrity()?;
                row.check_format()?;
                let entry = self.load_entry(&row.entry_id)?;
                if options.verify_blob_digests {
                    self.verify_blob_digests(&entry)?;
                }
                let notes = layout::analyze_entry_for_scan(&entry, options)?;
                Ok((PythonEntryOutcome::Validated, notes))
            })();
            match outcome {
                Ok((outcome, notes)) => {
                    match &outcome {
                        PythonEntryOutcome::Skipped { .. } => report.skipped += 1,
                        PythonEntryOutcome::Validated => report.compatible += 1,
                        PythonEntryOutcome::Imported { .. }
                        | PythonEntryOutcome::AlreadyStored { .. } => {}
                        PythonEntryOutcome::Invalid { .. } => report.invalid += 1,
                    }
                    entry_report.outcome = outcome;
                    entry_report.notes = notes;
                }
                Err(PythonError::Incompatible(reason)) => {
                    report.skipped += 1;
                    entry_report.outcome = PythonEntryOutcome::Skipped { reason };
                }
                Err(error) => {
                    report.invalid += 1;
                    entry_report.outcome = PythonEntryOutcome::Invalid {
                        reason: error.to_string(),
                    };
                }
            }
            report.entries.push(entry_report);
        }
        Ok(report)
    }
}

/// `$HOME/.mtplx/session-bank`, or `None` without `HOME`.
#[must_use]
pub fn default_python_store_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".mtplx")
            .join(PYTHON_STORE_DIR_NAME)
    })
}

fn python_row_from_sql(row: &SqlRow<'_>) -> Result<PythonRow, PythonError> {
    let entry_id: String = row.get("entry_id")?;
    let entry_id_for_error = entry_id.clone();
    let invalid =
        |message: String| PythonError::Invalid(format!("entry {entry_id_for_error}: {message}"));
    let token_ids_json: String = row.get("token_ids_json")?;
    let tokens: Vec<i64> = serde_json::from_str(&token_ids_json)
        .map_err(|error| invalid(format!("token_ids_json: {error}")))?;
    let capabilities_json: String = row.get("capabilities_json")?;
    let capabilities: Vec<String> = serde_json::from_str(&capabilities_json)
        .map_err(|error| invalid(format!("capabilities_json: {error}")))?;
    let block_hashes_json: String = row.get("block_hashes_json")?;
    let block_hashes: Vec<String> = serde_json::from_str(&block_hashes_json)
        .map_err(|error| invalid(format!("block_hashes_json: {error}")))?;
    let non_negative = |value: i64, name: &str| -> Result<u64, PythonError> {
        u64::try_from(value).map_err(|_| invalid(format!("{name} is negative ({value})")))
    };
    let prefix_len = usize::try_from(non_negative(row.get("prefix_len")?, "prefix_len")?)
        .map_err(|_| invalid("prefix_len is too large".into()))?;
    let block_size = usize::try_from(non_negative(row.get("block_size")?, "block_size")?)
        .map_err(|_| invalid("block_size is too large".into()))?;
    let format_version = u32::try_from(non_negative(row.get("format_version")?, "format_version")?)
        .map_err(|_| invalid("format_version is too large".into()))?;
    Ok(PythonRow {
        entry_id,
        token_hash: row.get("token_hash")?,
        prefix_len,
        tokens,
        model_path: row.get("model_path")?,
        mtp_enabled: row.get::<_, i64>("mtp_enabled")? != 0,
        hidden_variant: row.get("hidden_variant")?,
        template_hash: row.get("template_hash")?,
        mtp_history_policy: row.get("mtp_history_policy")?,
        draft_head_identity: row.get("draft_head_identity")?,
        policy_fingerprint: row.get("policy_fingerprint")?,
        session_id: row.get("session_id")?,
        snapshot_epoch: row.get("snapshot_epoch")?,
        mtp_snapshot_epoch: row.get("mtp_snapshot_epoch")?,
        capabilities,
        block_size,
        block_hashes,
        entry_dir: row.get("entry_dir")?,
        nbytes: non_negative(row.get("nbytes")?, "nbytes")?,
        logical_nbytes: non_negative(row.get("logical_nbytes")?, "logical_nbytes")?,
        physical_nbytes: non_negative(row.get("physical_nbytes")?, "physical_nbytes")?,
        deduped_nbytes: non_negative(row.get("deduped_nbytes")?, "deduped_nbytes")?,
        created_at_s: row.get("created_at_s")?,
        last_access_s: row.get("last_access_s")?,
        hits: non_negative(row.get("hits")?, "hits")?,
        format_version,
        trunk_fingerprint: row.get("trunk_fingerprint")?,
    })
}

/// Check that `rel` is a relative `entries/...` path with no `..` or root
/// component, and resolve it under `base`.
fn safe_entry_dir(base: &Path, rel: &str) -> Result<PathBuf, PythonError> {
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(PythonError::Invalid(format!(
            "entry_dir {rel:?} is absolute"
        )));
    }
    let mut components = path.components();
    match components.next() {
        Some(Component::Normal(first)) if first == "entries" => {}
        _ => {
            return Err(PythonError::Invalid(format!(
                "entry_dir {rel:?} is not under entries/"
            )));
        }
    }
    for component in components {
        if !matches!(component, Component::Normal(_)) {
            return Err(PythonError::Invalid(format!(
                "entry_dir {rel:?} climbs out of the store"
            )));
        }
    }
    if rel.ends_with('/') || rel.is_empty() {
        return Err(PythonError::Invalid(format!(
            "entry_dir {rel:?} names no directory"
        )));
    }
    Ok(base.join(path))
}

/// The blob file holding `sha256`: `blobs/<first two hex chars>/<sha256>.bin`.
#[must_use]
pub fn blob_path(base: &Path, sha256: &str) -> PathBuf {
    let prefix: String = sha256.chars().take(2).collect();
    base.join("blobs")
        .join(prefix)
        .join(format!("{sha256}.bin"))
}

/// What an import accepts among Python manifest rows. `None` leaves a field
/// unrestricted; a set value must match the row exactly. Python's
/// `policy_fingerprint` carries per-request components (`thinking`, tool
/// contract, ...) as well as server-level ones, so a migration onto Rust's
/// coarser `template` identity should usually filter by `trunk_fingerprint`
/// (the decode-invariant subset) or an exact `policy_fingerprint`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PythonAcceptance {
    /// Expected `model_path` (the pack path).
    pub model_path: Option<String>,
    /// Expected `mtp_enabled`.
    pub mtp_enabled: Option<bool>,
    /// Expected `hidden_variant`.
    pub hidden_variant: Option<String>,
    /// Expected `template_hash`.
    pub template_hash: Option<String>,
    /// Expected `mtp_history_policy`.
    pub mtp_history_policy: Option<String>,
    /// Expected `draft_head_identity`.
    pub draft_head_identity: Option<String>,
    /// Expected exact `policy_fingerprint`.
    pub policy_fingerprint: Option<String>,
    /// Expected `trunk_fingerprint`.
    pub trunk_fingerprint: Option<String>,
    /// Capabilities every accepted row must carry (for example `ar_insert`).
    pub capabilities_required: Vec<String>,
}

impl PythonAcceptance {
    /// The first acceptance rule `row` fails, or `None` when it passes.
    #[must_use]
    pub fn reject(&self, row: &PythonRow) -> Option<String> {
        if let Some(expected) = &self.model_path
            && &row.model_path != expected
        {
            return Some("model_path_mismatch".into());
        }
        if let Some(expected) = self.mtp_enabled
            && row.mtp_enabled != expected
        {
            return Some("mtp_enabled_mismatch".into());
        }
        fn check(name: &str, expected: &Option<String>, actual: &Option<String>) -> Option<String> {
            expected.as_ref().and_then(|expected| {
                (actual.as_deref() != Some(expected.as_str())).then(|| format!("{name}_mismatch"))
            })
        }
        for (name, expected, actual) in [
            ("hidden_variant", &self.hidden_variant, &row.hidden_variant),
            ("template_hash", &self.template_hash, &row.template_hash),
            (
                "mtp_history_policy",
                &self.mtp_history_policy,
                &row.mtp_history_policy,
            ),
            (
                "draft_head_identity",
                &self.draft_head_identity,
                &row.draft_head_identity,
            ),
            (
                "policy_fingerprint",
                &self.policy_fingerprint,
                &row.policy_fingerprint,
            ),
            (
                "trunk_fingerprint",
                &self.trunk_fingerprint,
                &row.trunk_fingerprint,
            ),
        ] {
            if let Some(reason) = check(name, expected, actual) {
                return Some(reason);
            }
        }
        for required in &self.capabilities_required {
            if !row
                .capabilities
                .iter()
                .any(|capability| capability == required)
            {
                return Some(format!("missing_capability_{required}"));
            }
        }
        None
    }
}

/// How an import or validation run treats one Python store.
#[derive(Debug, Clone)]
pub struct PythonImportOptions {
    /// Which manifest rows are accepted.
    pub acceptance: PythonAcceptance,
    /// The Rust bank's `model` identity value (the pack path).
    pub target_model: String,
    /// Extra identity keys the Rust lookup will send (at minimum
    /// `template`); `model` and `schema` are filled in on import.
    pub target_identity: Identity,
    /// The Rust bank schema value (`rust-1`).
    pub schema: String,
    /// Expected model layer count; `None` infers it from the payload.
    pub layers: Option<usize>,
    /// Expected indexer compression ratio for the QSA pooled table;
    /// `0` disables the shape check.
    pub indexer_ratio: usize,
    /// Expected drafter ring layer count; `None` accepts the payload's.
    pub ring_layers: Option<usize>,
    /// The prefill plan recorded for imported checkpoints. Checkpoints on
    /// this plan's span ends can restore exactly; others only under inexact
    /// restore. Defaults to Python's 2,048-row prefill.
    pub prefill_plan: RanPlan,
    /// Prompts shorter than this are skipped (`ssd_session_cache_min_prefix_tokens`).
    pub min_prefix_tokens: usize,
    /// Prompts longer than this are skipped, when set.
    pub max_prefix_tokens: Option<usize>,
    /// Import entries whose MTP head snapshot is windowed (shorter than
    /// `prefix_len - 1`) without the head instead of skipping them. Rust's
    /// head cache has no Python position-base window, so a windowed head
    /// cannot be restored as-is.
    pub allow_windowed_head: bool,
    /// Require a drafter ring (matching `ring_layers` when set) for every
    /// imported entry. Off by default: entries written by MTP lanes may have
    /// no ring.
    pub require_ring: bool,
    /// Read and hash every blob during [`PythonStore::validate_all`]. Import
    /// always verifies the blobs it reads.
    pub verify_blob_digests: bool,
    /// Process at most this many manifest rows (newest `last_access_s` first).
    pub limit: Option<usize>,
    /// Process only these entry ids (empty: all rows).
    pub only_entries: Vec<String>,
}

impl Default for PythonImportOptions {
    fn default() -> Self {
        Self {
            acceptance: PythonAcceptance::default(),
            target_model: String::new(),
            target_identity: Identity::from([("template".to_owned(), "qwen4-chat".to_owned())]),
            schema: RUST_BANK_SCHEMA.to_owned(),
            layers: None,
            indexer_ratio: 4,
            ring_layers: None,
            prefill_plan: RanPlan::default(),
            min_prefix_tokens: 512,
            max_prefix_tokens: None,
            allow_windowed_head: false,
            require_ring: false,
            verify_blob_digests: false,
            limit: None,
            only_entries: Vec::new(),
        }
    }
}

impl PythonImportOptions {
    /// Options for migrating entries of `model` (the pack path) onto the
    /// Rust server's `template=qwen4-chat` identity, accepting only that
    /// model's rows.
    #[must_use]
    pub fn for_model(model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            acceptance: PythonAcceptance {
                model_path: Some(model.clone()),
                ..PythonAcceptance::default()
            },
            target_model: model,
            ..Self::default()
        }
    }

    /// The identity every imported entry is stored under: `target_identity`
    /// plus `model` and `schema` (the keys `Bank::identity` adds).
    #[must_use]
    pub fn target_identity(&self) -> Identity {
        let mut identity = self.target_identity.clone();
        identity.insert("model".into(), self.target_model.clone());
        identity.insert("schema".into(), self.schema.clone());
        identity
    }

    /// Why `row` is filtered out before any payload conversion.
    #[must_use]
    pub fn reject(&self, row: &PythonRow) -> Option<String> {
        if let Some(reason) = self.acceptance.reject(row) {
            return Some(reason);
        }
        if row.prefix_len < self.min_prefix_tokens {
            return Some(format!(
                "prompt_too_short:{}<{}",
                row.prefix_len, self.min_prefix_tokens
            ));
        }
        if let Some(max) = self.max_prefix_tokens
            && row.prefix_len > max
        {
            return Some(format!("prompt_too_long:{}>{}", row.prefix_len, max));
        }
        None
    }
}

/// One entry's outcome from [`import_store`] or [`PythonStore::validate_all`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PythonEntryOutcome {
    /// The entry was imported and stored under `rust_id`.
    Imported {
        /// The Rust store's entry id.
        rust_id: String,
        /// New blob bytes written.
        new_bytes: u64,
        /// Blob bytes reused from the Rust store.
        reused_bytes: u64,
        /// Earlier Rust entries the store's budget evicted to make room.
        evicted: Vec<String>,
    },
    /// The Rust store already held the entry (same id and blobs).
    AlreadyStored {
        /// The Rust store's entry id.
        rust_id: String,
    },
    /// Validation passed and the entry could be imported (scan mode).
    Validated,
    /// The entry was intentionally skipped (filtered or incompatible layout).
    Skipped {
        /// Why.
        reason: String,
    },
    /// The entry failed validation or I/O.
    Invalid {
        /// Why.
        reason: String,
    },
}

/// One entry's report line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonEntryReport {
    /// The Python manifest's entry id.
    pub entry_id: String,
    /// Prompt length.
    pub prefix_len: usize,
    /// The row's `nbytes`.
    pub nbytes: u64,
    /// What happened to it.
    pub outcome: PythonEntryOutcome,
    /// What was deliberately left out of the conversion (windowed ring/head).
    pub notes: Vec<String>,
}

/// The result of validating or importing a store.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PythonImportReport {
    /// The Python store read.
    pub source: PathBuf,
    /// The Rust store written (empty for a validation scan).
    pub target: PathBuf,
    /// Manifest rows seen.
    pub scanned: usize,
    /// Entries whose validation and layout analysis passed.
    pub compatible: usize,
    /// Entries written (store outcomes included).
    pub imported: usize,
    /// Entries the Rust store already held.
    pub already_stored: usize,
    /// Entries skipped by acceptance, config or layout compatibility.
    pub skipped: usize,
    /// Entries that failed validation or I/O.
    pub invalid: usize,
    /// New blob bytes written.
    pub new_bytes: u64,
    /// Blob bytes reused in the Rust store.
    pub reused_bytes: u64,
    /// Earlier Rust entries evicted by the store budget during this import.
    pub evicted: usize,
    /// Per-entry outcomes, in manifest order.
    pub entries: Vec<PythonEntryReport>,
}

impl PythonImportReport {
    /// A one-line summary for CLI output.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "scanned {}: compatible {}, imported {}, already stored {}, skipped {}, invalid {}, evicted {}; new bytes {}, reused bytes {}",
            self.scanned,
            self.compatible,
            self.imported,
            self.already_stored,
            self.skipped,
            self.invalid,
            self.evicted,
            self.new_bytes,
            self.reused_bytes
        )
    }
}

/// Import every accepted, compatible entry from `source` into `store`.
///
/// Each entry is validated (manifest integrity, format version, payload
/// metadata, tensor references, blob file lengths), converted from Python's
/// cache-snapshot layout into Rust's `C<pos>.`, `P.`, `H.` and `D.` tensors,
/// and written through [`Store::put`]. Blobs the conversion reads are
/// digest-verified; others remain untouched in the Python store.
///
/// # Errors
///
/// SQLite failures listing the manifest; per-entry failures are reported as
/// [`PythonEntryOutcome`] values rather than aborting the run.
pub fn import_store(
    source: &PythonStore,
    store: &mut Store,
    options: &PythonImportOptions,
) -> Result<PythonImportReport, PythonError> {
    let mut rows = source.rows()?;
    if !options.only_entries.is_empty() {
        rows.retain(|row| options.only_entries.iter().any(|id| id == &row.entry_id));
    }
    if let Some(limit) = options.limit {
        rows.truncate(limit);
    }
    let mut report = PythonImportReport {
        source: source.dir().to_path_buf(),
        target: store.dir().to_path_buf(),
        scanned: rows.len(),
        ..PythonImportReport::default()
    };
    for row in rows {
        let mut entry_report = PythonEntryReport {
            entry_id: row.entry_id.clone(),
            prefix_len: row.prefix_len,
            nbytes: row.nbytes,
            outcome: PythonEntryOutcome::Invalid {
                reason: String::new(),
            },
            notes: Vec::new(),
        };
        let outcome: Result<(PythonEntryOutcome, Vec<String>), PythonError> = (|| {
            if let Some(reason) = options.reject(&row) {
                return Ok((PythonEntryOutcome::Skipped { reason }, Vec::new()));
            }
            let entry = source.load_entry(&row.entry_id)?;
            let converted = match layout::convert_entry(source, &entry, options) {
                Ok(converted) => converted,
                Err(PythonError::Incompatible(reason)) => {
                    return Ok((PythonEntryOutcome::Skipped { reason }, Vec::new()));
                }
                Err(error) => return Err(error),
            };
            let notes = converted.notes.clone();
            let now = entry.row.last_access_s.max(entry.row.created_at_s).max(0.0) as u64;
            let outcome = store.put(converted.meta, converted.tensors, now)?;
            Ok((
                match outcome {
                    PutOutcome::Stored {
                        id,
                        new_bytes,
                        reused_bytes,
                        evicted,
                    } => PythonEntryOutcome::Imported {
                        rust_id: id,
                        new_bytes,
                        reused_bytes,
                        evicted,
                    },
                    PutOutcome::AlreadyStored { id } => {
                        PythonEntryOutcome::AlreadyStored { rust_id: id }
                    }
                    PutOutcome::Skipped { reason } => PythonEntryOutcome::Skipped {
                        reason: format!("store_{reason}"),
                    },
                },
                notes,
            ))
        })();
        match outcome {
            Ok((outcome, notes)) => {
                match &outcome {
                    PythonEntryOutcome::Imported {
                        new_bytes,
                        reused_bytes,
                        evicted,
                        ..
                    } => {
                        report.compatible += 1;
                        report.imported += 1;
                        report.evicted = report.evicted.saturating_add(evicted.len());
                        report.new_bytes = report.new_bytes.saturating_add(*new_bytes);
                        report.reused_bytes = report.reused_bytes.saturating_add(*reused_bytes);
                    }
                    PythonEntryOutcome::AlreadyStored { .. } => {
                        report.compatible += 1;
                        report.already_stored += 1;
                    }
                    PythonEntryOutcome::Skipped { .. } => report.skipped += 1,
                    PythonEntryOutcome::Validated => report.compatible += 1,
                    PythonEntryOutcome::Invalid { .. } => report.invalid += 1,
                }
                entry_report.outcome = outcome;
                entry_report.notes = notes;
            }
            Err(PythonError::Incompatible(reason)) => {
                report.skipped += 1;
                entry_report.outcome = PythonEntryOutcome::Skipped { reason };
            }
            Err(error) => {
                report.invalid += 1;
                entry_report.outcome = PythonEntryOutcome::Invalid {
                    reason: error.to_string(),
                };
            }
        }
        report.entries.push(entry_report);
    }
    Ok(report)
}

fn meta_value<'a>(meta: &'a JsonMap<String, Value>, key: &str) -> Result<&'a Value, PythonError> {
    meta.get(key)
        .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is missing")))
}

fn meta_str(meta: &JsonMap<String, Value>, key: &str) -> Result<String, PythonError> {
    meta_value(meta, key)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is not a string")))
}

fn meta_opt_str(meta: &JsonMap<String, Value>, key: &str) -> Result<Option<String>, PythonError> {
    match meta_value(meta, key)? {
        Value::Null => Ok(None),
        Value::String(text) => Ok(Some(text.clone())),
        _ => Err(PythonError::Invalid(format!(
            "metadata.{key} is not a string or null"
        ))),
    }
}

fn meta_bool(meta: &JsonMap<String, Value>, key: &str) -> Result<bool, PythonError> {
    meta_value(meta, key)?
        .as_bool()
        .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is not a bool")))
}

fn meta_u64(meta: &JsonMap<String, Value>, key: &str) -> Result<u64, PythonError> {
    meta_value(meta, key)?
        .as_u64()
        .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is not an unsigned integer")))
}

fn meta_i64(meta: &JsonMap<String, Value>, key: &str) -> Result<i64, PythonError> {
    meta_value(meta, key)?
        .as_i64()
        .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is not an integer")))
}

fn meta_opt_i64(meta: &JsonMap<String, Value>, key: &str) -> Result<Option<i64>, PythonError> {
    match meta_value(meta, key)? {
        Value::Null => Ok(None),
        Value::Number(number) => number
            .as_i64()
            .map(Some)
            .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is not an integer"))),
        _ => Err(PythonError::Invalid(format!(
            "metadata.{key} is not an integer or null"
        ))),
    }
}

fn meta_f64(meta: &JsonMap<String, Value>, key: &str) -> Result<f64, PythonError> {
    meta_value(meta, key)?
        .as_f64()
        .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is not a number")))
}

fn meta_string_list(meta: &JsonMap<String, Value>, key: &str) -> Result<Vec<String>, PythonError> {
    let items = meta_value(meta, key)?
        .as_array()
        .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is not an array")))?;
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} holds a non-string")))
        })
        .collect()
}

fn meta_i64_list(meta: &JsonMap<String, Value>, key: &str) -> Result<Vec<i64>, PythonError> {
    let items = meta_value(meta, key)?
        .as_array()
        .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} is not an array")))?;
    items
        .iter()
        .map(|item| {
            item.as_i64()
                .ok_or_else(|| PythonError::Invalid(format!("metadata.{key} holds a non-integer")))
        })
        .collect()
}

fn json_u32(object: &JsonMap<String, Value>, key: &str, what: &str) -> Result<u32, PythonError> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| PythonError::Invalid(format!("{what}.{key} is missing or not an integer")))
}
