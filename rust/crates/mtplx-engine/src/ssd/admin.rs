//! The SSD tier's own operations, for the server's `/admin` routes.
//!
//! The store's work (removing a session's rows, moving the store aside) runs
//! on the caller's thread, through [`SsdAdmin`], which the engine thread hands
//! over once it has answered: the engine thread never waits for the store's
//! lock, so no stream ever waits behind a save or an archive.

use std::sync::{Arc, Mutex, PoisonError};

use mtplx_bank::{Job, Store, StoreStats, statvfs_free};
use serde::{Deserialize, Serialize};

use super::{Cold, unix_now};

/// Where an archived store went, and the directory that holds the new, empty
/// one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SsdArchived {
    /// The directory the old store moved into.
    pub archive_path: String,
    /// The directory that now holds the empty store.
    pub active_dir: String,
}

/// What the SSD tier holds, for a status reader.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SsdDescription {
    /// The store's directory.
    pub dir: String,
    /// The distinct sessions among its rows.
    pub sessions: usize,
    /// Its rows without a session.
    pub entries_without_session: usize,
    /// The free bytes on the filesystem holding it, when `statvfs` answered.
    pub disk_free_bytes: Option<u64>,
}

/// The store's operations, for a thread that is not the engine's.
#[derive(Clone)]
pub struct SsdAdmin {
    store: Arc<Mutex<Store>>,
    store_stats: Arc<Mutex<StoreStats>>,
}

impl SsdAdmin {
    /// Delete every row of session `session` and its unreferenced blobs, then
    /// record the store's new numbers. `Ok(0)` when no row matched, without
    /// touching the disk.
    ///
    /// # Errors
    ///
    /// The store's I/O error, as its message.
    pub fn remove_session(&self, session: &str) -> std::result::Result<usize, String> {
        let mut store = self.store.lock().unwrap_or_else(PoisonError::into_inner);
        let removed = store
            .remove_session(session)
            .map_err(|error| error.to_string());
        *self
            .store_stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = store.stats();
        removed
    }

    /// Move the live store aside and start empty, then record the store's new
    /// numbers.
    ///
    /// # Errors
    ///
    /// The store's I/O error, as its message.
    pub fn archive(&self) -> std::result::Result<SsdArchived, String> {
        let mut store = self.store.lock().unwrap_or_else(PoisonError::into_inner);
        let archived = store
            .archive_now(unix_now())
            .map(|path| SsdArchived {
                archive_path: path.display().to_string(),
                active_dir: store.dir().display().to_string(),
            })
            .map_err(|error| error.to_string());
        *self
            .store_stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = store.stats();
        archived
    }

    /// What the store holds, and how much room its filesystem has.
    #[must_use]
    pub fn describe(&self) -> SsdDescription {
        let store = self.store.lock().unwrap_or_else(PoisonError::into_inner);
        SsdDescription {
            dir: store.dir().display().to_string(),
            sessions: store.sessions(),
            entries_without_session: store.entries_without_session(),
            disk_free_bytes: statvfs_free(store.dir()).ok(),
        }
    }
}

impl Cold {
    /// The store's operations, for the caller's thread: clones of the two
    /// handles the tier shares with its writer.
    pub(crate) fn admin(&self) -> SsdAdmin {
        SsdAdmin {
            store: Arc::clone(&self.store),
            store_stats: Arc::clone(&self.store_stats),
        }
    }

    /// Drop every write queued for `session`: its pending entries, the entry
    /// being staged, and the writer's queue. Returns how many writes went.
    pub(crate) fn cancel_session(&mut self, session: &str) -> usize {
        let queued = self
            .pending
            .iter()
            .filter(|(_, pending)| pending.as_deref() == Some(session))
            .count();
        self.pending
            .retain(|(_, pending)| pending.as_deref() != Some(session));
        let staging = if self
            .staging
            .as_ref()
            .is_some_and(|staging| staging.session.as_deref() == Some(session))
        {
            self.staging = None;
            1
        } else {
            0
        };
        queued + staging + self.writer.cancel(|job| job.session() == Some(session))
    }

    /// Drop every queued write: the pending entries, the one being staged and
    /// the writer's queue. Returns how many writes went.
    pub(crate) fn cancel_all(&mut self) -> usize {
        let queued = self.pending.len();
        self.pending.clear();
        let staging = usize::from(self.staging.take().is_some());
        queued + staging + self.writer.cancel(|_| true)
    }

    /// The store's directory, or `None` while the writer holds the store (or
    /// its lock is poisoned): this never waits.
    pub(crate) fn dir(&self) -> Option<String> {
        self.store
            .try_lock()
            .ok()
            .map(|store| store.dir().display().to_string())
    }

    /// Whether the tier writes entries but never restores from them.
    pub(crate) const fn write_only(&self) -> bool {
        self.write_only
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use mtplx_bank::EntryId;

    use crate::ssd::{Cold, SsdOptions};

    /// A tier on a fresh directory under the temporary directory, named for
    /// this process and `name`; the test removes it when it is done.
    fn open_cold(name: &str) -> (Cold, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "mtplx-engine-ssd-admin-{}-{name}",
            std::process::id()
        ));
        let cold = Cold::open(
            &SsdOptions {
                dir: dir.clone(),
                write_only: false,
                min_prefix_tokens: 512,
            },
            8 << 30,
        )
        .expect("the SSD tier opens");
        (cold, dir)
    }

    #[test]
    fn cancel_session_drops_that_sessions_pending_writes() {
        let (mut cold, dir) = open_cold("cancel-session");
        cold.queue(EntryId(1), Some("a".to_owned()));
        cold.queue(EntryId(2), Some("b".to_owned()));
        assert_eq!(cold.cancel_session("a"), 1);
        assert_eq!(cold.cancel_session("a"), 0);
        assert_eq!(cold.cancel_all(), 1);
        assert!(!cold.has_work());
        std::fs::remove_dir_all(&dir).expect("the store's directory goes");
    }

    #[test]
    fn archive_moves_the_store_aside() {
        let (cold, dir) = open_cold("archive");
        let admin = cold.admin();
        let archived = admin.archive().expect("the store archives");
        let archive = Path::new(&archived.archive_path);
        assert!(archive.is_dir(), "{}", archive.display());
        assert!(archive.join("manifest.json").is_file());
        assert_eq!(admin.describe().sessions, 0);
        assert_eq!(admin.remove_session("nobody"), Ok(0));
        std::fs::remove_dir_all(&dir).expect("the store's directory goes");
    }
}
