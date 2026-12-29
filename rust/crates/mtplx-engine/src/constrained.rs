//! Token masks for constrained decoding (`response_format`).
//!
//! The schema grammar lives in [`mtplx_api::constrained`] and works on
//! bytes. This module binds it to a request's tokenizer: it maps every
//! vocabulary token to the bytes the model would emit for it, and answers
//! each step with the set of token ids whose bytes legally continue the
//! document. [`crate::Sampler`] applies that set to the logits row before
//! the greedy or sampled draw, and advances the matcher with the token it
//! chose, so every committed token is grammar-legal.
//!
//! Only ByteLevel tokenizers (the Qwen packs) are supported. Added/special
//! tokens never count as text; stop ids are legal only when the document is
//! complete (or after the thinking prelude closes). Padded logits rows wider
//! than the tokenizer are masked out entirely beyond the vocabulary.
//!
//! When the prompt ends inside an open `<think>` block (the Qwen thinking
//! template opens it in the prompt), generation starts with a bounded
//! free-text prelude that may end with the `</think>` token before the JSON
//! document begins — Python's `grammar_with_prelude`. The bound is
//! `MTPLX_THINK_PRELUDE_MAX_CHARS` (default 4000; 0 or negative disables it),
//! counted in token bytes rather than Unicode characters, which is
//! conservative for non-ASCII reasoning.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex, Weak};

use mtplx_api::constrained::{ConstraintSpec, Matcher};
use tokenizers::Tokenizer;
use tokenizers::decoders::DecoderWrapper;

use crate::{Error, Result};

/// How many distinct grammar states a request caches masks for.
const MAX_CACHED_STATES: usize = 1024;
/// Python's `_THINK_PRELUDE_DEFAULT_MAX_CHARS`.
const DEFAULT_THINK_PRELUDE_MAX_CHARS: usize = 4000;
/// The switch Python reads for the thinking-prelude bound.
const THINK_PRELUDE_ENV: &str = "MTPLX_THINK_PRELUDE_MAX_CHARS";
/// The thinking markers Qwen's template uses.
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";

// ---------------------------------------------------------------------------
// Token bytes
// ---------------------------------------------------------------------------

/// One tokenizer's vocabulary reduced to the bytes each token emits, with
/// indexes for the masker's fast paths. Built once per tokenizer identity
/// and shared across requests.
#[derive(Debug)]
pub(crate) struct TokenTable {
    offsets: Vec<u32>,
    data: Vec<u8>,
    /// Every base token with non-empty bytes, in id order.
    base_ids: Vec<u32>,
    /// Base tokens whose bytes are plain string content: complete UTF-8 with
    /// no quote, backslash or control byte. These leave a free-string state
    /// unchanged.
    plain_safe_ids: Vec<u32>,
    /// Base tokens that need per-token simulation in a free string (quotes,
    /// backslashes, controls, partial UTF-8).
    needs_sim: Vec<u32>,
    /// Base token ids grouped by their first byte.
    buckets: Vec<Vec<u32>>,
    /// Longest base token's byte length.
    max_token_len: usize,
    /// Tokenizer vocabulary size (base plus added tokens).
    vocab: usize,
}

impl TokenTable {
    fn from_entries(entries: &[(&[u8], bool)]) -> Self {
        let mut offsets = Vec::with_capacity(entries.len() + 1);
        offsets.push(0);
        let mut data = Vec::new();
        for (bytes, special) in entries {
            if !special {
                data.extend_from_slice(bytes);
            }
            offsets.push(u32::try_from(data.len()).unwrap_or(u32::MAX));
        }
        let mut table = Self {
            offsets,
            data,
            base_ids: Vec::new(),
            plain_safe_ids: Vec::new(),
            needs_sim: Vec::new(),
            buckets: (0..256).map(|_| Vec::new()).collect(),
            max_token_len: 0,
            vocab: entries.len(),
        };
        for id in 0..entries.len() {
            let info = table
                .bytes(u32::try_from(id).unwrap_or(u32::MAX))
                .map(|bytes| (bytes.len(), bytes[0], plain_safe(bytes)));
            let Some((len, first, safe)) = info else {
                continue;
            };
            if len == 0 {
                continue;
            }
            let id = u32::try_from(id).unwrap_or(u32::MAX);
            let first = usize::from(first);
            table.max_token_len = table.max_token_len.max(len);
            table.base_ids.push(id);
            table.buckets[first].push(id);
            if safe {
                table.plain_safe_ids.push(id);
            } else {
                table.needs_sim.push(id);
            }
        }
        table
    }

    fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Self> {
        if !is_byte_level(tokenizer) {
            return Err(Error::Request(
                "response_format constrained decoding requires a ByteLevel tokenizer; \
                 this model's tokenizer is not supported"
                    .into(),
            ));
        }
        let added: HashSet<u32> = tokenizer
            .get_added_tokens_decoder()
            .keys()
            .copied()
            .collect();
        let base = tokenizer.get_vocab(false);
        let mut vocab = tokenizer.get_vocab_size(true);
        if let Some(max_id) = base.values().copied().chain(added.iter().copied()).max() {
            vocab = vocab.max(usize::try_from(max_id).unwrap_or(usize::MAX - 1) + 1);
        }
        let mut texts: Vec<Option<Vec<u8>>> = vec![None; vocab];
        for (text, id) in base {
            let index = usize::try_from(id).unwrap_or(usize::MAX);
            if index >= vocab || added.contains(&id) {
                continue;
            }
            texts[index] = Some(byte_level_bytes(&text));
        }
        let mut entries: Vec<(&[u8], bool)> = Vec::with_capacity(vocab);
        for (index, bytes) in texts.iter().enumerate() {
            let special =
                bytes.is_none() || added.contains(&u32::try_from(index).unwrap_or(u32::MAX));
            let slice: &[u8] = bytes.as_deref().unwrap_or(&[]);
            entries.push((slice, special));
        }
        Ok(Self::from_entries(&entries))
    }

    /// The bytes token `id` emits, or `None` for a special/added token, an
    /// out-of-range id or a token that decodes to nothing.
    pub(crate) fn bytes(&self, id: u32) -> Option<&[u8]> {
        let index = usize::try_from(id).ok()?;
        if index >= self.vocab {
            return None;
        }
        let start = usize::try_from(*self.offsets.get(index)?).ok()?;
        let end = usize::try_from(*self.offsets.get(index + 1)?).ok()?;
        let bytes = self.data.get(start..end)?;
        (!bytes.is_empty()).then_some(bytes)
    }

    #[cfg(test)]
    fn is_special(&self, id: u32) -> bool {
        self.bytes(id).is_none()
    }
}

fn is_byte_level(tokenizer: &Tokenizer) -> bool {
    match tokenizer.get_decoder() {
        Some(DecoderWrapper::ByteLevel(_)) => true,
        Some(DecoderWrapper::Sequence(sequence)) => {
            matches!(sequence.get_decoders(), [DecoderWrapper::ByteLevel(_)])
        }
        _ => false,
    }
}

/// The GPT-2 byte-to-Unicode alphabet's inverse, matching tokenizers'
/// ByteLevel decoder (`bytes_char`).
fn char_to_byte() -> &'static HashMap<char, u8> {
    static MAP: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend(b'!'..=b'~');
        bytes.extend(0xA1..=0xAC);
        bytes.extend(0xAE..=0xFF);
        let mut chars: Vec<u32> = bytes.iter().map(|&byte| u32::from(byte)).collect();
        let mut next = 0u32;
        for byte in 0..=u8::MAX {
            if !bytes.contains(&byte) {
                bytes.push(byte);
                chars.push(256 + next);
                next += 1;
            }
        }
        bytes
            .into_iter()
            .zip(chars)
            .filter_map(|(byte, scalar)| char::from_u32(scalar).map(|ch| (ch, byte)))
            .collect()
    });
    &MAP
}

/// A ByteLevel token's raw bytes. Tokens with characters outside the
/// ByteLevel alphabet fall back to their UTF-8 bytes, as the decoder's
/// `decode_chain` does.
fn byte_level_bytes(token: &str) -> Vec<u8> {
    let map = char_to_byte();
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        match map.get(&ch) {
            Some(byte) => out.push(*byte),
            None => return token.as_bytes().to_vec(),
        }
    }
    out
}

/// Bytes that can never change a free-string matcher state when appended.
fn plain_safe(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && !bytes
            .iter()
            .any(|&byte| byte < 0x20 || byte == b'"' || byte == b'\\')
        && std::str::from_utf8(bytes).is_ok()
}

type TableCache = Mutex<HashMap<(usize, usize), (Weak<Tokenizer>, Arc<TokenTable>)>>;

fn table_cache() -> &'static TableCache {
    static CACHE: LazyLock<TableCache> = LazyLock::new(|| Mutex::new(HashMap::new()));
    &CACHE
}

/// The shared token table for `tokenizer`. The cache keys by tokenizer
/// identity and vocabulary size and holds a weak reference, so a dropped
/// tokenizer cannot alias a new one at the same address.
pub(crate) fn token_table(tokenizer: &Arc<Tokenizer>) -> Result<Arc<TokenTable>> {
    let key = (
        Arc::as_ptr(tokenizer) as usize,
        tokenizer.get_vocab_size(true),
    );
    if let Ok(cache) = table_cache().lock()
        && let Some((weak, table)) = cache.get(&key)
        && weak
            .upgrade()
            .is_some_and(|held| Arc::ptr_eq(&held, tokenizer))
    {
        return Ok(Arc::clone(table));
    }
    let table = Arc::new(TokenTable::from_tokenizer(tokenizer)?);
    if let Ok(mut cache) = table_cache().lock() {
        if cache.len() >= 8 {
            cache.retain(|_, (weak, _)| weak.strong_count() > 0);
        }
        cache.insert(key, (Arc::downgrade(tokenizer), Arc::clone(&table)));
    }
    Ok(table)
}

// ---------------------------------------------------------------------------
// Allowed-token set and runtime
// ---------------------------------------------------------------------------

/// One step's legal token ids. Applying the mask copies legal logits and
/// sets every other vocabulary entry to `-inf`, so the sampled or greedy
/// draw can only pick a legal token.
pub(crate) struct AllowedTokens {
    ids: Vec<u32>,
}

impl AllowedTokens {
    fn new(mut ids: Vec<u32>) -> Self {
        ids.sort_unstable();
        ids.dedup();
        Self { ids }
    }

    /// The legal ids, ascending.
    #[cfg(test)]
    pub(crate) fn ids(&self) -> &[u32] {
        &self.ids
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, id: u32) -> bool {
        self.ids.binary_search(&id).is_ok()
    }

    /// `raw` with every id not in this set set to `-inf`. The returned row
    /// has `raw.len()` entries; ids past the tokenizer's vocabulary are
    /// always masked out.
    pub(crate) fn apply(&self, raw: &[f32]) -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; raw.len()];
        for &id in &self.ids {
            if let Ok(index) = usize::try_from(id)
                && let Some(slot) = out.get_mut(index)
            {
                *slot = raw[index];
            }
        }
        out
    }
}

impl std::fmt::Debug for AllowedTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AllowedTokens")
            .field("count", &self.ids.len())
            .finish()
    }
}

/// Whether the prompt leaves a `<think>` block open: Python's
/// `_prompt_ends_inside_think`, scanning back from the end.
fn prompt_ends_inside_think(prompt: &[i64], start: i64, end: i64) -> bool {
    for &token in prompt.iter().rev() {
        if token == start {
            return true;
        }
        if token == end {
            return false;
        }
    }
    false
}

/// `MTPLX_THINK_PRELUDE_MAX_CHARS`: a positive bound, or `usize::MAX` for
/// 0/negative (Python's `0` disables the bound); unset, blank or non-integer
/// keeps the default.
fn think_prelude_max_chars() -> usize {
    parse_think_prelude_bound(std::env::var(THINK_PRELUDE_ENV).ok().as_deref())
}

fn parse_think_prelude_bound(raw: Option<&str>) -> usize {
    match raw.and_then(|value| value.trim().parse::<i64>().ok()) {
        Some(value) if value > 0 => usize::try_from(value).unwrap_or(usize::MAX),
        Some(_) => usize::MAX,
        None => DEFAULT_THINK_PRELUDE_MAX_CHARS,
    }
}

enum RuntimeState {
    /// Free reasoning text up to `</think>`; bytes counted so far and bound.
    Prelude { bytes: usize, max_bytes: usize },
    /// The JSON document grammar.
    Base(Matcher),
}

/// One generation's grammar state and token-mask cache.
pub(crate) struct ConstraintRuntime {
    spec: ConstraintSpec,
    tokens: Arc<TokenTable>,
    stop_ids: BTreeSet<i64>,
    state: RuntimeState,
    cache: HashMap<Vec<u8>, Arc<AllowedTokens>>,
    /// The mask for an unbounded (or not-yet-near-bound) thinking prelude.
    prelude_all: Option<Arc<AllowedTokens>>,
    think_end_id: Option<i64>,
    finished: bool,
}

impl std::fmt::Debug for ConstraintRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstraintRuntime")
            .field("source", &self.spec.source_type())
            .field("finished", &self.finished)
            .field("cached_states", &self.cache.len())
            .finish()
    }
}

impl ConstraintRuntime {
    /// Bind `spec` to `tokenizer` for a generation from `prompt`, masking
    /// `stop_ids` as end-of-document tokens. When the prompt ends inside an
    /// open thinking block, generation begins with the prelude grammar.
    ///
    /// # Errors
    ///
    /// Fails with a clear request error when the tokenizer is not ByteLevel.
    pub(crate) fn new(
        spec: &ConstraintSpec,
        tokenizer: &Arc<Tokenizer>,
        prompt: &[i64],
        stop_ids: &BTreeSet<i64>,
    ) -> Result<Self> {
        Self::new_bounded(spec, tokenizer, prompt, stop_ids, think_prelude_max_chars())
    }

    /// [`ConstraintRuntime::new`] with an explicit thinking-prelude bound,
    /// so tests do not mutate the process environment.
    fn new_bounded(
        spec: &ConstraintSpec,
        tokenizer: &Arc<Tokenizer>,
        prompt: &[i64],
        stop_ids: &BTreeSet<i64>,
        max_prelude: usize,
    ) -> Result<Self> {
        let tokens = token_table(tokenizer)?;
        let think_start_id = tokenizer.token_to_id(THINK_START).map(i64::from);
        let think_end_id = tokenizer.token_to_id(THINK_END).map(i64::from);
        let state = match (think_start_id, think_end_id) {
            (Some(start), Some(end)) if prompt_ends_inside_think(prompt, start, end) => {
                RuntimeState::Prelude {
                    bytes: 0,
                    max_bytes: max_prelude,
                }
            }
            _ => RuntimeState::Base(spec.matcher()),
        };
        Ok(Self {
            spec: spec.clone(),
            tokens,
            stop_ids: stop_ids.clone(),
            state,
            cache: HashMap::new(),
            prelude_all: None,
            think_end_id,
            finished: false,
        })
    }

    /// A runtime over an explicit token list, for tests.
    #[cfg(test)]
    pub(crate) fn for_test(
        spec: &ConstraintSpec,
        entries: &[(&[u8], bool)],
        stop_ids: &[i64],
    ) -> Self {
        Self {
            spec: spec.clone(),
            tokens: Arc::new(TokenTable::from_entries(entries)),
            stop_ids: stop_ids.iter().copied().collect(),
            state: RuntimeState::Base(spec.matcher()),
            cache: HashMap::new(),
            prelude_all: None,
            think_end_id: None,
            finished: false,
        }
    }

    /// Whether the document is complete (the next stop token is legal).
    #[cfg(test)]
    pub(crate) fn is_accepting(&self) -> bool {
        matches!(&self.state, RuntimeState::Base(matcher) if matcher.is_accepting())
    }

    /// Whether the runtime is still in the thinking prelude.
    #[cfg(test)]
    pub(crate) fn in_prelude(&self) -> bool {
        matches!(&self.state, RuntimeState::Prelude { .. })
    }

    /// The legal token ids for the current state, cached by grammar state.
    pub(crate) fn allowed(&mut self) -> Result<Arc<AllowedTokens>> {
        if self.finished {
            return Err(Error::Request(
                "constrained decoding already ended at a stop token".into(),
            ));
        }
        let base_key = match &self.state {
            RuntimeState::Base(matcher) => Some(matcher.state_key()),
            RuntimeState::Prelude { .. } => None,
        };
        let Some(key) = base_key else {
            return self.allowed_prelude();
        };
        if let Some(cached) = self.cache.get(&key) {
            return Ok(Arc::clone(cached));
        }
        let allowed = {
            let RuntimeState::Base(matcher) = &self.state else {
                unreachable!("the base state was just matched");
            };
            self.compute_base(matcher)?
        };
        let allowed = Arc::new(allowed);
        if self.cache.len() >= MAX_CACHED_STATES {
            self.cache.clear();
        }
        self.cache.insert(key, Arc::clone(&allowed));
        Ok(allowed)
    }

    /// The mask for the current state applied to a raw logits row.
    pub(crate) fn mask(&mut self, raw: &[f32]) -> Result<Vec<f32>> {
        let allowed = self.allowed()?;
        Ok(allowed.apply(raw))
    }

    /// Advance the grammar by one committed token.
    ///
    /// # Errors
    ///
    /// A token the current state does not allow is a desync: the caller must
    /// fail the request rather than emit unconstrained output labelled as
    /// completed.
    pub(crate) fn advance(&mut self, token_id: i64) -> Result<()> {
        if self.finished {
            return Err(Error::Request(
                "constrained decoding already ended at a stop token".into(),
            ));
        }
        if matches!(&self.state, RuntimeState::Prelude { .. }) {
            if self.think_end_id == Some(token_id) {
                self.state = RuntimeState::Base(self.spec.matcher());
                return Ok(());
            }
            if self.stop_ids.contains(&token_id) {
                return Err(Error::Request(format!(
                    "constrained decoding rejected stop token {token_id} inside the thinking prelude"
                )));
            }
            let id = u32::try_from(token_id)
                .map_err(|_| Error::Request(format!("token id {token_id}")))?;
            let Some(bytes) = self.tokens.bytes(id) else {
                return Err(Error::Request(format!(
                    "constrained decoding rejected special token {token_id} inside the thinking prelude"
                )));
            };
            let RuntimeState::Prelude {
                bytes: used,
                max_bytes,
            } = &mut self.state
            else {
                unreachable!("the prelude state was just matched");
            };
            let len = bytes.len();
            if used.checked_add(len).is_none_or(|next| next > *max_bytes) {
                return Err(Error::Request(format!(
                    "thinking prelude exceeded {max_bytes} bytes before </think>"
                )));
            }
            *used += len;
            return Ok(());
        }
        let is_stop = self.stop_ids.contains(&token_id);
        let RuntimeState::Base(matcher) = &mut self.state else {
            unreachable!("the base state was just matched");
        };
        if is_stop {
            if matcher.is_accepting() {
                self.finished = true;
                return Ok(());
            }
            return Err(Error::Request(format!(
                "constrained decoding rejected stop token {token_id} before the JSON document was complete"
            )));
        }
        let id =
            u32::try_from(token_id).map_err(|_| Error::Request(format!("token id {token_id}")))?;
        let Some(bytes) = self.tokens.bytes(id) else {
            return Err(Error::Request(format!(
                "constrained decoding rejected non-text token {token_id}"
            )));
        };
        if matcher.feed(bytes) {
            Ok(())
        } else {
            Err(Error::Request(format!(
                "constrained decoding desync on token {token_id}"
            )))
        }
    }

    fn allowed_prelude(&mut self) -> Result<Arc<AllowedTokens>> {
        let RuntimeState::Prelude { bytes, max_bytes } = &self.state else {
            unreachable!("the prelude state was just matched");
        };
        let remaining = max_bytes.saturating_sub(*bytes);
        if let Some(all) = &self.prelude_all
            && remaining >= self.tokens.max_token_len
        {
            return Ok(Arc::clone(all));
        }
        let mut ids = Vec::new();
        if let Some(end) = self.think_end_id
            && end >= 0
        {
            ids.push(u32::try_from(end).unwrap_or(0));
        }
        for &id in &self.tokens.base_ids {
            if self.stop_ids.contains(&i64::from(id)) {
                continue;
            }
            let Some(token) = self.tokens.bytes(id) else {
                continue;
            };
            if token.len() <= remaining {
                ids.push(id);
            }
        }
        let allowed = Arc::new(AllowedTokens::new(ids));
        if self.prelude_all.is_none() && remaining >= self.tokens.max_token_len {
            self.prelude_all = Some(Arc::clone(&allowed));
        }
        Ok(allowed)
    }

    fn compute_base(&self, matcher: &Matcher) -> Result<AllowedTokens> {
        let accepting = matcher.is_accepting();
        let first = matcher.allowed_first_bytes();
        let is_stop = |id: u32| self.stop_ids.contains(&i64::from(id));
        let mut ids = Vec::new();
        if matcher.is_free_string_content() {
            // Plain string content leaves the state unchanged: every
            // plain-safe token is legal without simulation. Only quotes,
            // backslashes, controls and partial UTF-8 need a state check.
            for &id in &self.tokens.plain_safe_ids {
                if !is_stop(id) {
                    ids.push(id);
                }
            }
            for &id in &self.tokens.needs_sim {
                if is_stop(id) {
                    continue;
                }
                let Some(bytes) = self.tokens.bytes(id) else {
                    continue;
                };
                if !first[usize::from(bytes[0])] {
                    continue;
                }
                if matcher.try_feed(bytes).is_some() {
                    ids.push(id);
                }
            }
        } else {
            for byte in 0..=u8::MAX {
                if !first[usize::from(byte)] {
                    continue;
                }
                for &id in &self.tokens.buckets[usize::from(byte)] {
                    if is_stop(id) {
                        continue;
                    }
                    let Some(bytes) = self.tokens.bytes(id) else {
                        continue;
                    };
                    if matcher.try_feed(bytes).is_some() {
                        ids.push(id);
                    }
                }
            }
        }
        if accepting {
            for &stop in &self.stop_ids {
                if let Ok(id) = u32::try_from(stop) {
                    ids.push(id);
                }
            }
        }
        if ids.is_empty() {
            return Err(Error::Request(
                "constrained decoding found no legal next token for this tokenizer".into(),
            ));
        }
        Ok(AllowedTokens::new(ids))
    }

    /// Whether token `id` is a stop id of this runtime.
    #[cfg(test)]
    pub(crate) fn is_stop(&self, id: i64) -> bool {
        self.stop_ids.contains(&id)
    }

    /// Whether the token table marks `id` special (tests).
    #[cfg(test)]
    pub(crate) fn token_is_special(&self, id: u32) -> bool {
        self.tokens.is_special(id)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use mtplx_api::constrained::{ConstraintSpec, parse_response_format};
    use serde_json::json;
    use tokenizers::Tokenizer;

    use super::{ConstraintRuntime, TokenTable, byte_level_bytes, table_cache, token_table};

    /// The GPT-2 byte alphabet: the character a ByteLevel tokenizer uses for
    /// each byte, inverted from the engine's own mapping.
    fn byte_chars() -> Vec<char> {
        let mut chars = vec!['\0'; 256];
        for (&ch, &byte) in super::char_to_byte() {
            chars[usize::from(byte)] = ch;
        }
        chars
    }

    /// A tiny real ByteLevel BPE tokenizer: all 256 single bytes plus a few
    /// multi-byte tokens and the special tokens the chat template uses.
    fn tiny_tokenizer() -> Arc<Tokenizer> {
        let chars = byte_chars();
        let mut vocab = serde_json::Map::new();
        for (byte, ch) in chars.iter().enumerate() {
            vocab.insert(ch.to_string(), json!(byte));
        }
        for (token, id) in [("hello", 256usize), ("123", 257), ("ll", 258)] {
            vocab.insert(token.to_owned(), json!(id));
        }
        let added = [("<|im_end|>", 259u32), ("<think>", 260), ("</think>", 261)];
        let added_tokens: Vec<serde_json::Value> = added
            .iter()
            .map(|(content, id)| {
                json!({
                    "id": id,
                    "content": content,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();
        let document = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        Arc::new(
            Tokenizer::from_bytes(document.to_string().as_bytes()).expect("tiny tokenizer parses"),
        )
    }

    fn byte_id(tokenizer: &Tokenizer, byte: u8) -> i64 {
        let ch = byte_chars()[usize::from(byte)];
        i64::from(
            tokenizer
                .token_to_id(&ch.to_string())
                .unwrap_or_else(|| panic!("no token for byte {byte}")),
        )
    }

    fn token_id(tokenizer: &Tokenizer, text: &str) -> i64 {
        i64::from(
            tokenizer
                .token_to_id(text)
                .unwrap_or_else(|| panic!("no token {text:?}")),
        )
    }

    fn object_spec() -> ConstraintSpec {
        parse_response_format(Some(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "x",
                "schema": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}},
                    "required": ["a"],
                    "additionalProperties": false
                }
            }
        })))
        .expect("parses")
        .expect("constraint")
    }

    #[test]
    fn token_table_maps_byte_level_tokens_and_marks_added_special() {
        let tokenizer = tiny_tokenizer();
        let table = token_table(&tokenizer).expect("table");
        let hello = u32::try_from(token_id(&tokenizer, "hello")).unwrap();
        assert_eq!(table.bytes(hello), Some(&b"hello"[..]));
        // The space byte is the ByteLevel character U+0120.
        assert_eq!(
            table.bytes(u32::try_from(byte_id(&tokenizer, b' ')).unwrap()),
            Some(&b" "[..])
        );
        let end = u32::try_from(token_id(&tokenizer, "<|im_end|>")).unwrap();
        assert_eq!(table.bytes(end), None);
        assert!(table.is_special(end));
        assert!(table.plain_safe_ids.contains(&hello));
        assert!(table.base_ids.contains(&hello));
        // 256 single bytes + 3 multi-byte tokens.
        assert_eq!(table.base_ids.len(), 259);
        // The cache returns the same table for the same tokenizer.
        let cached = token_table(&tokenizer).expect("cached");
        assert!(Arc::ptr_eq(&table, &cached));
        assert!(table_cache().lock().is_ok());
    }

    #[test]
    fn byte_level_bytes_matches_the_decoder_fallback() {
        assert_eq!(byte_level_bytes("hello"), b"hello");
        // U+0120 is the ByteLevel form of a space; an unmapped char falls
        // back to its UTF-8 bytes, as the decoder does.
        assert_eq!(byte_level_bytes("\u{0120}"), b" ");
        assert_eq!(byte_level_bytes("\u{4e2d}"), "\u{4e2d}".as_bytes());
    }

    #[test]
    fn mask_follows_object_grammar_and_allows_stop_only_when_complete() {
        let tokenizer = tiny_tokenizer();
        let stop = token_id(&tokenizer, "<|im_end|>");
        let stop_ids = std::collections::BTreeSet::from([stop]);
        let mut runtime =
            ConstraintRuntime::new(&object_spec(), &tokenizer, &[], &stop_ids).expect("runtime");
        let open = u32::try_from(byte_id(&tokenizer, b'{')).unwrap();
        let close = u32::try_from(byte_id(&tokenizer, b'}')).unwrap();
        let quote = u32::try_from(byte_id(&tokenizer, b'"')).unwrap();
        let key_a = u32::try_from(byte_id(&tokenizer, b'a')).unwrap();
        let colon = u32::try_from(byte_id(&tokenizer, b':')).unwrap();
        let one = u32::try_from(byte_id(&tokenizer, b'1')).unwrap();
        let space = u32::try_from(byte_id(&tokenizer, b' ')).unwrap();
        let hello = u32::try_from(token_id(&tokenizer, "hello")).unwrap();
        let im_start = u32::try_from(token_id(&tokenizer, "<think>")).unwrap();

        // Start: `{` or whitespace, but not `}`, a key, a value or a stop.
        let allowed = runtime.allowed().expect("start mask");
        assert!(allowed.contains(open));
        assert!(allowed.contains(space));
        assert!(!allowed.contains(close));
        assert!(!allowed.contains(quote));
        assert!(!allowed.contains(hello));
        assert!(!allowed.contains(im_start));
        assert!(!allowed.contains(u32::try_from(stop).unwrap()));
        // Feed `{`.
        runtime.advance(i64::from(open)).expect("open");
        let allowed = runtime.allowed().expect("key mask");
        assert!(allowed.contains(quote));
        assert!(!allowed.contains(close)); // `a` is required
        runtime.advance(i64::from(quote)).expect("quote");
        let allowed = runtime.allowed().expect("key start");
        assert!(allowed.contains(key_a));
        assert!(!allowed.contains(byte_a(&tokenizer, b'b')));
        runtime.advance(i64::from(key_a)).expect("key");
        runtime.advance(i64::from(quote)).expect("key close");
        let allowed = runtime.allowed().expect("colon");
        assert!(allowed.contains(colon));
        assert!(!allowed.contains(one));
        runtime.advance(i64::from(colon)).expect("colon");
        let allowed = runtime.allowed().expect("value");
        assert!(allowed.contains(one));
        assert!(!allowed.contains(close));
        runtime.advance(i64::from(one)).expect("value");
        let allowed = runtime.allowed().expect("after value");
        assert!(allowed.contains(close));
        assert!(allowed.contains(space));
        assert!(!allowed.contains(u32::try_from(stop).unwrap()));
        runtime.advance(i64::from(close)).expect("close");
        assert!(runtime.is_accepting());
        let allowed = runtime.allowed().expect("accepting");
        assert!(allowed.contains(u32::try_from(stop).unwrap()));
        assert!(allowed.contains(space));
        assert!(!allowed.contains(open));
        assert!(!allowed.contains(hello));
        runtime.advance(stop).expect("stop");
        assert!(runtime.allowed().is_err());
    }

    fn byte_a(tokenizer: &Tokenizer, byte: u8) -> u32 {
        u32::try_from(byte_id(tokenizer, byte)).unwrap()
    }

    #[test]
    fn dispatch_mask_considers_allowed_tokens_and_sizes_correctly() {
        let tokenizer = tiny_tokenizer();
        let mut runtime = ConstraintRuntime::new(
            &object_spec(),
            &tokenizer,
            &[],
            &std::collections::BTreeSet::from([token_id(&tokenizer, "<|im_end|>")]),
        )
        .expect("runtime");
        let allowed = runtime.allowed().expect("mask");
        let mut raw = vec![0.0f32; 300];
        raw[u32::try_from(byte_id(&tokenizer, b'{')).unwrap() as usize] = 5.0;
        raw[0] = 100.0; // illegal token with the biggest logit
        let masked = runtime.mask(&raw).expect("masked");
        assert_eq!(masked.len(), 300);
        assert_eq!(
            masked[u32::try_from(byte_id(&tokenizer, b'{')).unwrap() as usize],
            5.0
        );
        assert!(masked[0].is_infinite() && masked[0].is_sign_negative());
        // Padded slots past the tokenizer vocabulary stay masked even though
        // the tokenizer knows only 262 ids.
        assert!(masked[299].is_infinite() && masked[299].is_sign_negative());
        assert!(allowed.ids().iter().all(|&id| id < 262));
    }

    #[test]
    fn thinking_prompt_gets_a_prelude_that_closes_into_json() {
        let tokenizer = tiny_tokenizer();
        let think = token_id(&tokenizer, "<think>");
        let think_end = token_id(&tokenizer, "</think>");
        let stop = token_id(&tokenizer, "<|im_end|>");
        let stop_ids = std::collections::BTreeSet::from([stop]);
        let mut runtime =
            ConstraintRuntime::new(&object_spec(), &tokenizer, &[100, think], &stop_ids)
                .expect("runtime");
        assert!(runtime.in_prelude());
        let allowed = runtime.allowed().expect("prelude mask");
        assert!(allowed.contains(u32::try_from(think_end).unwrap()));
        assert!(allowed.contains(u32::try_from(byte_id(&tokenizer, b'{')).unwrap()));
        assert!(!allowed.contains(u32::try_from(think).unwrap()));
        assert!(!allowed.contains(u32::try_from(stop).unwrap()));
        // A text token stays in the prelude; `</think>` transitions to JSON.
        runtime
            .advance(byte_id(&tokenizer, b'h'))
            .expect("prelude text");
        assert!(runtime.in_prelude());
        runtime.advance(think_end).expect("close think");
        assert!(!runtime.in_prelude());
        let allowed = runtime.allowed().expect("json mask");
        assert!(allowed.contains(u32::try_from(byte_id(&tokenizer, b'{')).unwrap()));
        assert!(!allowed.contains(u32::try_from(think_end).unwrap()));
        runtime.advance(byte_id(&tokenizer, b'{')).expect("open");

        // A prompt with the think block already closed does not get a prelude.
        let runtime = ConstraintRuntime::new(
            &object_spec(),
            &tokenizer,
            &[think, 100, think_end, 101],
            &stop_ids,
        )
        .expect("runtime");
        assert!(!runtime.in_prelude());
        // A prompt with no thinking markers at all either.
        let runtime = ConstraintRuntime::new(&object_spec(), &tokenizer, &[1, 2], &stop_ids)
            .expect("runtime");
        assert!(!runtime.in_prelude());
    }

    #[test]
    fn prelude_bound_parses_like_python() {
        assert_eq!(super::parse_think_prelude_bound(None), 4000);
        assert_eq!(super::parse_think_prelude_bound(Some("")), 4000);
        assert_eq!(super::parse_think_prelude_bound(Some(" 7 ")), 7);
        assert_eq!(super::parse_think_prelude_bound(Some("0")), usize::MAX);
        assert_eq!(super::parse_think_prelude_bound(Some("-3")), usize::MAX);
        assert_eq!(super::parse_think_prelude_bound(Some("nonsense")), 4000);
    }

    #[test]
    fn prelude_bound_stops_text_and_forces_think_close() {
        let tokenizer = tiny_tokenizer();
        let think = token_id(&tokenizer, "<think>");
        let stop = token_id(&tokenizer, "<|im_end|>");
        let stop_ids = std::collections::BTreeSet::from([stop]);
        let mut runtime =
            ConstraintRuntime::new_bounded(&object_spec(), &tokenizer, &[think], &stop_ids, 2)
                .expect("runtime");
        assert!(runtime.in_prelude());
        // "hello" is 5 bytes > bound 2, so only 1-byte tokens are legal.
        let allowed = runtime.allowed().expect("prelude mask");
        assert!(!allowed.contains(u32::try_from(token_id(&tokenizer, "hello")).unwrap()));
        assert!(allowed.contains(u32::try_from(byte_id(&tokenizer, b'h')).unwrap()));
        runtime.advance(byte_id(&tokenizer, b'h')).expect("h");
        runtime.advance(byte_id(&tokenizer, b'i')).expect("i");
        // At the bound only `</think>` remains.
        let allowed = runtime.allowed().expect("bound mask");
        assert_eq!(
            allowed.ids(),
            &[u32::try_from(token_id(&tokenizer, "</think>")).unwrap()]
        );
        assert!(runtime.advance(byte_id(&tokenizer, b'x')).is_err());
        runtime
            .advance(token_id(&tokenizer, "</think>"))
            .expect("close think");
        assert!(!runtime.in_prelude());
    }

    #[test]
    fn free_string_content_uses_the_plain_fast_path_but_escapes_are_checked() {
        let tokenizer = tiny_tokenizer();
        let stop = token_id(&tokenizer, "<|im_end|>");
        let stop_ids = std::collections::BTreeSet::from([stop]);
        let spec = parse_response_format(Some(&json!({
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"type": "string"}}
        })))
        .expect("parses")
        .expect("constraint");
        let mut runtime =
            ConstraintRuntime::new(&spec, &tokenizer, &[], &stop_ids).expect("runtime");
        runtime
            .advance(byte_id(&tokenizer, b'"'))
            .expect("open string");
        let allowed = runtime.allowed().expect("in string");
        // Ordinary content, including structural-looking bytes, is legal.
        assert!(allowed.contains(u32::try_from(token_id(&tokenizer, "hello")).unwrap()));
        assert!(allowed.contains(u32::try_from(byte_id(&tokenizer, b'{')).unwrap()));
        assert!(allowed.contains(u32::try_from(byte_id(&tokenizer, b'"')).unwrap()));
        assert!(allowed.contains(u32::try_from(byte_id(&tokenizer, b'\\')).unwrap()));
        // A raw control byte is not legal string content.
        assert!(!allowed.contains(u32::try_from(byte_id(&tokenizer, 0x01)).unwrap()));
        assert!(!allowed.contains(u32::try_from(stop).unwrap()));
        // The plain token keeps the string open; `"` closes it and the root
        // document is complete, so the stop token becomes legal.
        runtime
            .advance(token_id(&tokenizer, "hello"))
            .expect("text");
        runtime.advance(byte_id(&tokenizer, b'"')).expect("close");
        assert!(runtime.is_accepting());
        let allowed = runtime.allowed().expect("accepting");
        assert!(allowed.contains(u32::try_from(stop).unwrap()));
        assert!(!allowed.contains(u32::try_from(byte_id(&tokenizer, b'{')).unwrap()));
    }

    #[test]
    fn token_table_rejects_non_byte_level_tokenizers_cleanly() {
        // A WordPiece tokenizer is not supported; the error names the reason.
        let document = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": {"a": 0},
                "merges": []
            }
        });
        let tokenizer =
            Arc::new(Tokenizer::from_bytes(document.to_string().as_bytes()).expect("parses"));
        let error = TokenTable::from_tokenizer(&tokenizer).unwrap_err();
        assert!(error.to_string().contains("ByteLevel tokenizer"));
    }

    #[test]
    fn for_test_runtime_masks_by_explicit_bytes() {
        let spec = parse_response_format(Some(&json!({"type": "json_object"})))
            .unwrap()
            .unwrap();
        let mut runtime = ConstraintRuntime::for_test(
            &spec,
            &[
                (b"{".as_slice(), false),
                (b"}".as_slice(), false),
                (b"\"a\"".as_slice(), false),
                (b">\"<".as_slice(), false),
                (b"<end>".as_slice(), true),
            ],
            &[4],
        );
        // At the start only `{` can begin a JSON object.
        let allowed = runtime.allowed().expect("mask");
        assert_eq!(allowed.ids(), &[0]);
        assert!(runtime.is_stop(4));
        assert!(runtime.token_is_special(4));
        runtime.advance(0).expect("open");
        let allowed = runtime.allowed().expect("key or close");
        assert_eq!(allowed.ids(), &[1, 2]);
        runtime.advance(2).expect("key");
        // After a key the object still needs `: value`; no token can start it.
        assert!(!runtime.is_accepting());
    }
}
