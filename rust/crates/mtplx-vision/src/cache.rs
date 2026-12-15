//! The tower-row cache (`_VISION_EMBED_CACHE` of `server/openai.py`): each
//! image's merged rows by content digest, least recently used first out,
//! within a budget of rows, never evicting an image of the prompt being
//! built.

use std::collections::BTreeSet;

use mtplx_mlx::mlx_rs::Array;

/// `_VISION_EMBED_CACHE_MAX_ROWS`: the rows the cache keeps past a prompt's.
pub const MAX_ROWS: usize = 32_768;

/// The tower rows of recently seen images, by [`crate::keys::image_digest`].
#[derive(Debug, Default)]
pub struct RowCache {
    /// Oldest first: `(digest, rows [n, hidden], n)`.
    entries: Vec<(u64, Array, usize)>,
    budget: usize,
}

impl RowCache {
    /// An empty cache keeping at most `budget` rows past a prompt's own.
    #[must_use]
    pub const fn new(budget: usize) -> Self {
        Self {
            entries: Vec::new(),
            budget,
        }
    }

    /// The rows of the image `digest`, now the most recently used.
    pub fn get(&mut self, digest: u64) -> Option<Array> {
        let at = self.entries.iter().position(|(d, _, _)| *d == digest)?;
        let entry = self.entries.remove(at);
        let rows = entry.1.clone();
        self.entries.push(entry);
        Some(rows)
    }

    /// Keep `rows` for `digest`, then evict the oldest images not in
    /// `pinned` while the cache holds more than its budget and more than one
    /// image (`_vision_embed_cache_evict_locked`).
    pub fn insert(&mut self, digest: u64, rows: Array, pinned: &BTreeSet<u64>) {
        self.entries.retain(|(d, _, _)| *d != digest);
        let count = usize::try_from(rows.shape().first().copied().unwrap_or(0)).unwrap_or(0);
        self.entries.push((digest, rows, count));
        let mut held = self.rows();
        let mut index = 0;
        while held > self.budget && self.entries.len() > 1 && index < self.entries.len() {
            if pinned.contains(&self.entries[index].0) {
                index += 1;
                continue;
            }
            held -= self.entries.remove(index).2;
        }
    }

    /// Rows the cache holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.entries.iter().map(|(_, _, n)| n).sum()
    }

    /// Bytes the cached rows hold.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|(_, rows, _)| rows.nbytes() as u64)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: i32) -> Array {
        Array::zeros::<f32>(&[n, 2]).expect("zeros")
    }

    #[test]
    fn evicts_the_oldest_unpinned_image_past_the_budget() {
        let mut cache = RowCache::new(10);
        let none = BTreeSet::new();
        cache.insert(1, rows(4), &none);
        cache.insert(2, rows(4), &none);
        assert!(cache.get(1).is_some());
        // 1 is now newer than 2: 2 goes first.
        cache.insert(3, rows(4), &none);
        assert!(cache.get(2).is_none());
        assert_eq!(cache.rows(), 8);
        // A pinned image survives, even past the budget.
        let pinned: BTreeSet<u64> = [1, 3, 4].into_iter().collect();
        cache.insert(4, rows(8), &pinned);
        assert_eq!(cache.rows(), 16);
        // One image over the budget stays.
        let mut lone = RowCache::new(2);
        lone.insert(9, rows(5), &none);
        assert_eq!(lone.rows(), 5);
        assert_eq!(lone.resident_bytes(), 40);
    }
}
