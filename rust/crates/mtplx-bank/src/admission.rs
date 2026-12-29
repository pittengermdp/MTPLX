//! Python's request-level session-bank admission rules.
//!
//! Python decides whether a request may bank its prompt prefix before decode
//! in `_commit_prompt_prefix_for_request` (`mtplx/server/openai.py`). The SSD
//! tier's own `min_prefix_tokens` still bounds what the tier persists, but
//! this separate request-level gate runs first: tools-active requests always
//! commit, plain chats need a long enough prompt, and without the SSD tier a
//! copying store commits nothing for plain chat at all.
//!
//! The rule lives here, with no engine types, so the engine's bank/SSD path
//! and any future server-side wiring share one tested definition.

/// Python's `DEFAULT_COLD_TIER_MIN_PREFIX_TOKENS`, also the floor the
/// admission rule uses when the SSD tier's minimum is lower.
pub const MIN_PREFIX_TOKENS: usize = 512;

/// Python's `_commit_prompt_prefix_for_request`: whether a request with
/// `prompt_tokens` prompt ids may commit its prompt prefix to the session
/// bank.
///
/// `ssd_enabled` is Python's `tier.enabled` (the tier exists and its mode is
/// `on` or `write-only`), `min_prefix_tokens` is its
/// `min_prefix_tokens`, and `one_copy` says whether the runtime keeps its
/// conversation in a one-copy store (`mtplx/one_copy.py`). The Rust bank is a
/// copying store, so its callers pass `one_copy = false`; the parameter is
/// kept so this function mirrors Python's branches exactly.
///
/// - A tools-active request always commits, whatever its prompt length.
/// - An empty prompt never commits.
/// - With the SSD tier enabled, a prompt commits when
///   `prompt_tokens >= max(512, min_prefix_tokens)` (a zero or unset tier
///   minimum reads as Python's `or 512` fallback).
/// - Without the SSD tier, only a one-copy store commits, and only from 512
///   tokens: a copying store would snapshot views the answer's first decode
///   write then copies.
#[must_use]
pub fn prompt_prefix_commit_admitted(
    prompt_tokens: usize,
    tools_active: bool,
    ssd_enabled: bool,
    min_prefix_tokens: usize,
    one_copy: bool,
) -> bool {
    if tools_active {
        return true;
    }
    if prompt_tokens == 0 {
        return false;
    }
    if ssd_enabled {
        // Python: `int(getattr(tier, "min_prefix_tokens", 512) or 512)` then
        // `max(512, min_prefix_tokens)`.
        let minimum = if min_prefix_tokens == 0 {
            MIN_PREFIX_TOKENS
        } else {
            min_prefix_tokens.max(MIN_PREFIX_TOKENS)
        };
        return prompt_tokens >= minimum;
    }
    one_copy && prompt_tokens >= MIN_PREFIX_TOKENS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_active_always_commits() {
        for prompt in [0, 1, 511, 512, 10_000] {
            assert!(prompt_prefix_commit_admitted(
                prompt, true, true, 512, false
            ));
            assert!(prompt_prefix_commit_admitted(
                prompt, true, false, 512, false
            ));
            assert!(prompt_prefix_commit_admitted(prompt, true, false, 0, true));
        }
    }

    #[test]
    fn an_empty_prompt_never_commits() {
        assert!(!prompt_prefix_commit_admitted(0, false, true, 0, true));
        assert!(!prompt_prefix_commit_admitted(0, false, true, 512, true));
    }

    #[test]
    fn ssd_on_uses_the_tier_minimum_with_a_512_floor() {
        // Default minimum: 511 does not commit, 512 does.
        assert!(!prompt_prefix_commit_admitted(511, false, true, 512, false));
        assert!(prompt_prefix_commit_admitted(512, false, true, 512, false));
        // A lower tier minimum still uses the 512 floor.
        assert!(!prompt_prefix_commit_admitted(511, false, true, 128, false));
        assert!(prompt_prefix_commit_admitted(512, false, true, 128, false));
        // A zero minimum reads as Python's `or 512` fallback.
        assert!(!prompt_prefix_commit_admitted(511, false, true, 0, false));
        assert!(prompt_prefix_commit_admitted(512, false, true, 0, false));
        // A higher tier minimum raises the bar for plain chats...
        assert!(!prompt_prefix_commit_admitted(
            1023, false, true, 1024, false
        ));
        assert!(prompt_prefix_commit_admitted(
            1024, false, true, 1024, false
        ));
        // ...but never stops a tools-active request.
        assert!(prompt_prefix_commit_admitted(1, true, true, 1024, false));
    }

    #[test]
    fn ssd_off_needs_a_one_copy_store_and_512_tokens() {
        assert!(!prompt_prefix_commit_admitted(
            512, false, false, 512, false
        ));
        assert!(!prompt_prefix_commit_admitted(
            100_000, false, false, 512, false
        ));
        assert!(!prompt_prefix_commit_admitted(511, false, false, 512, true));
        assert!(prompt_prefix_commit_admitted(512, false, false, 512, true));
        assert!(prompt_prefix_commit_admitted(10_000, false, false, 0, true));
        // An SSD tier that is enabled ignores `one_copy` and its floor; the
        // tier's own minimum decides.
        assert!(prompt_prefix_commit_admitted(512, false, true, 512, true));
        assert!(!prompt_prefix_commit_admitted(511, false, true, 512, true));
    }
}
