//! Ids in Python's formats: `uuid.uuid4().hex`, cut where Python cuts it.
//!
//! | Id | Python |
//! |---|---|
//! | `chatcmpl-<32 hex>` | chat completion |
//! | `cmpl-<32 hex>` | text completion (`openai.py:61860`) |
//! | `resp_<32 hex>`, `msg_<32 hex>`, `fc_<32 hex>` | Responses (`openai.py:61647`, `responses.py`) |
//! | `msg_<32 hex>` | Anthropic message |
//! | `call_<24 hex>` | tool call (`openai.py:13708`) |
//!
//! The randomness comes from the standard library's per-instance hash keys,
//! which the operating system seeds, mixed with a counter and the clock: ids
//! only have to be unique, not secret.

use std::collections::hash_map::RandomState;
use std::fmt::Write as _;
use std::hash::{BuildHasher as _, Hasher as _};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// 64 random bits.
fn random_u64() -> u64 {
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    hasher.write_u128(nanos);
    hasher.finish()
}

/// `n` random lowercase hex digits.
#[must_use]
pub fn random_hex(n: usize) -> String {
    let mut text = String::with_capacity(n + 16);
    while text.len() < n {
        let _ = write!(text, "{:016x}", random_u64());
    }
    text.truncate(n);
    text
}

/// `prefix` and 32 hex digits, as `prefix + uuid.uuid4().hex`.
#[must_use]
pub fn uuid_hex(prefix: &str) -> String {
    format!("{prefix}{}", random_hex(32))
}

/// `call_` and 24 hex digits: a tool call's id.
#[must_use]
pub fn tool_call_id() -> String {
    format!("call_{}", random_hex(24))
}

/// The current Unix time in whole seconds (`int(time.time())`).
#[must_use]
pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::{random_hex, tool_call_id, uuid_hex};

    #[test]
    fn ids_have_python_shapes() {
        let id = uuid_hex("chatcmpl-");
        assert_eq!(id.len(), "chatcmpl-".len() + 32);
        assert!(
            id["chatcmpl-".len()..]
                .chars()
                .all(|c| c.is_ascii_hexdigit())
        );
        let call = tool_call_id();
        assert!(call.starts_with("call_") && call.len() == 29);
        assert_ne!(random_hex(24), random_hex(24));
        assert_eq!(random_hex(5).len(), 5);
    }
}
