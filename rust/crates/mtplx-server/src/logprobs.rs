//! Logprobs on the chat and completions routes, first-token and prompt
//! scoring: each token's text and bytes from the tokenizer, around
//! `mtplx_api::logprobs`'s shapes.

use mtplx_api::ApiError;
use mtplx_api::logprobs::{self, FirstToken, PromptScoring, ScoredRowView};
use mtplx_engine::{FirstLogprobs, PromptScores};
use serde_json::Value;
use tokenizers::Tokenizer;
use tokenizers::decoders::DecoderWrapper;

/// The engine's first-token distribution, or Python's 500 when a request
/// that asked for logprobs came back without them.
pub(crate) fn first_token(first: Option<&FirstLogprobs>) -> Result<FirstToken<'_>, ApiError> {
    let first = first.ok_or_else(|| {
        ApiError::server("generation produced no first-token logprobs for this request")
    })?;
    Ok(FirstToken {
        id: first.id,
        logprob: first.logprob,
        top_ids: &first.top_ids,
        top_logprobs: &first.top_logprobs,
    })
}

/// `/v1/chat/completions` `choices[0].logprobs`.
pub(crate) fn chat(tokenizer: &Tokenizer, first: &FirstToken<'_>) -> Value {
    logprobs::chat(
        first,
        |id| token_text(tokenizer, id),
        |id| token_bytes(tokenizer, id),
    )
}

/// `/v1/completions` `choices[0].logprobs`.
pub(crate) fn completion(tokenizer: &Tokenizer, first: &FirstToken<'_>) -> Value {
    logprobs::completion(first, |id| token_text(tokenizer, id))
}

/// `/v1/completions` prompt scoring's echoed text and `choices[0].logprobs`
/// for `prompt` and the engine's `scores` of it.
pub(crate) fn prompt_scoring(
    tokenizer: &Tokenizer,
    prompt: &[i64],
    scores: &PromptScores,
    top_k: usize,
) -> PromptScoring {
    let rows: Vec<ScoredRowView<'_>> = scores
        .rows
        .iter()
        .map(|row| ScoredRowView {
            logprob: row.logprob,
            top: &row.top,
        })
        .collect();
    logprobs::prompt_scoring(prompt, &rows, top_k, |id| token_text(tokenizer, id))
}

/// One token decoded alone, special tokens kept (`tokenizer.decode([id])`).
fn token_text(tokenizer: &Tokenizer, id: i64) -> String {
    u32::try_from(id)
        .ok()
        .and_then(|id| tokenizer.decode(&[id], false).ok())
        .unwrap_or_default()
}

/// The bytes a token stands for (`_token_bytes_reader`), or `None` when they
/// cannot be established. A `ByteLevel` decoder maps each character of the
/// token's string back through the GPT-2 byte table (a string with a
/// character outside it passes as its UTF-8), and the result must decode to
/// the decoder's own text for the token; no decoder leaves the string as its
/// text. Other decoders are not read here, so their tokens get `None`, as
/// Python gives a configuration it does not model.
fn token_bytes(tokenizer: &Tokenizer, id: i64) -> Option<Vec<u8>> {
    let id = u32::try_from(id).ok()?;
    let piece = tokenizer.id_to_token(id)?;
    match tokenizer.get_decoder() {
        None => Some(piece.into_bytes()),
        Some(DecoderWrapper::ByteLevel(_)) => {
            let mapped: Option<Vec<u8>> = piece.chars().map(gpt2_byte).collect();
            let data = mapped.unwrap_or_else(|| piece.into_bytes());
            let decoded = tokenizer.decode(&[id], false).ok()?;
            (String::from_utf8_lossy(&data) == decoded).then_some(data)
        }
        Some(_) => None,
    }
}

/// Whether GPT-2's `bytes_to_unicode` keeps byte `byte` as its own
/// character.
fn printable(byte: u32) -> bool {
    (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte)
}

/// The byte a byte-level vocabulary's character stands for: printable
/// bytes are themselves, the other 68 follow in order from U+0100.
fn gpt2_byte(character: char) -> Option<u8> {
    let code = u32::from(character);
    if printable(code) {
        return u8::try_from(code).ok();
    }
    let index = usize::try_from(code.checked_sub(256)?).ok()?;
    (0..=255_u32)
        .filter(|&byte| !printable(byte))
        .nth(index)
        .and_then(|byte| u8::try_from(byte).ok())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{gpt2_byte, printable, token_bytes, token_text};

    /// Every byte has one character and back; characters outside the table
    /// have no byte.
    #[test]
    fn the_gpt2_table_inverts() {
        let mut next = 256_u32;
        for byte in 0..=255_u32 {
            let character = if printable(byte) {
                byte
            } else {
                next += 1;
                next - 1
            };
            let character = char::from_u32(character).expect("a character");
            assert_eq!(gpt2_byte(character).map(u32::from), Some(byte));
        }
        assert_eq!(next, 256 + 68);
        assert_eq!(gpt2_byte('\u{0144}'), None);
        assert_eq!(gpt2_byte('\u{4e2d}'), None);
    }

    /// The recorded chat answer's sampled token: "Green" (18978) and its own
    /// bytes; " " (220) is the byte-level "Ġ".
    #[test]
    fn the_packs_tokens_have_their_recorded_bytes() {
        let pack: PathBuf = std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            PathBuf::from,
        );
        if mtplx_pack::tokenizer_json_path(&pack).is_err() {
            eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
            return;
        }
        let tokenizer = mtplx_engine::load_tokenizer(&pack).expect("the tokenizer loads");
        assert_eq!(token_text(&tokenizer, 18978), "Green");
        assert_eq!(token_bytes(&tokenizer, 18978), Some(b"Green".to_vec()));
        assert_eq!(token_text(&tokenizer, 220), " ");
        assert_eq!(token_bytes(&tokenizer, 220), Some(vec![32]));
        assert_eq!(token_bytes(&tokenizer, -1), None);
    }
}
