//! Times `ChatEncoder::encode` on four conversations: a short exchange,
//! eight alternating turns, one long user turn and a user turn with four tool
//! specs. Every conversation is timed with a synthetic word-level tokenizer,
//! and with a Qwen4 pack's tokenizer when one is found.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use criterion::{Criterion, criterion_group, criterion_main};
use mtplx_pack::{ChatEncoder, ChatOptions, tokenizer_json_path};
use serde_json::{Value, json};

/// The control tokens the encoder emits: ids 0 to 12 of the synthetic vocab.
const CONTROL_TOKENS: [&str; 13] = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_end|>",
    "<|audio_start|>",
    "<|audio_pad|>",
    "<|audio_end|>",
];

/// The words of the synthetic vocab, after the control tokens, `<unk>` and
/// the punctuation.
const WORDS: [&str; 48] = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "you",
    "that",
    "it",
    "for",
    "on",
    "are",
    "with",
    "as",
    "be",
    "at",
    "this",
    "have",
    "from",
    "or",
    "one",
    "by",
    "word",
    "what",
    "all",
    "when",
    "can",
    "there",
    "use",
    "each",
    "which",
    "how",
    "will",
    "water",
    "number",
    "people",
    "time",
    "day",
    "user",
    "assistant",
    "system",
    "tool",
    "name",
    "value",
    "city",
    "weather",
    "answer",
    "question",
];

/// A word-level tokenizer for the synthetic pack: the 13 control tokens at
/// ids 0 to 12, `<unk>` at 13, nine punctuation tokens, then `WORDS`.
fn synthetic_tokenizer_json() -> Value {
    let punctuation = [".", ",", "?", ":", "{", "}", "\"", "(", ")"];
    let mut vocab = serde_json::Map::new();
    let mut next = 0;
    for token in CONTROL_TOKENS {
        vocab.insert(token.to_owned(), json!(next));
        next += 1;
    }
    vocab.insert("<unk>".to_owned(), json!(next));
    next += 1;
    for token in punctuation {
        vocab.insert(token.to_owned(), json!(next));
        next += 1;
    }
    for word in WORDS {
        vocab.insert(word.to_owned(), json!(next));
        next += 1;
    }
    let added_tokens: Vec<Value> = CONTROL_TOKENS
        .iter()
        .enumerate()
        .map(|(id, token)| {
            json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>",
        },
    })
}

/// `words` words cycling through `WORDS`, joined with spaces, with a `.`
/// after every 16th word.
fn text(words: usize) -> String {
    let mut out = String::new();
    for (index, word) in WORDS.iter().copied().cycle().take(words).enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(word);
        if (index + 1).is_multiple_of(16) {
            out.push('.');
        }
    }
    out
}

/// The four benchmarked conversations: their id, their messages and their
/// options.
fn conversations() -> Vec<(&'static str, Vec<Value>, ChatOptions)> {
    let short = vec![
        json!({"role": "system", "content": "You are a terse assistant."}),
        json!({"role": "user", "content": text(12)}),
    ];
    let mut multi_turn_8 = Vec::new();
    for turn in 0..8u32 {
        let role = if turn.is_multiple_of(2) {
            "user"
        } else {
            "assistant"
        };
        let mut message = json!({"role": role, "content": text(40)});
        if role == "assistant" {
            message["reasoning_content"] = json!(text(24));
        }
        multi_turn_8.push(message);
    }
    multi_turn_8.push(json!({"role": "user", "content": text(12)}));
    let long_2k_words = vec![json!({"role": "user", "content": text(2048)})];
    let tools: Vec<Value> = (0..4)
        .map(|n| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("tool_{n}"),
                    "description": text(10),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                        "required": ["city"],
                    },
                },
            })
        })
        .collect();
    let with_tools = ChatOptions {
        tools,
        ..ChatOptions::default()
    };
    vec![
        ("short", short, ChatOptions::default()),
        ("multi_turn_8", multi_turn_8, ChatOptions::default()),
        ("long_2k_words", long_2k_words, ChatOptions::default()),
        (
            "tools_4",
            vec![json!({"role": "user", "content": text(12)})],
            with_tools,
        ),
    ]
}

/// The encoder of a synthetic pack: its `tokenizer.json` goes to the temp
/// directory, the encoder reads it once, and the directory is removed again.
fn synthetic_encoder() -> ChatEncoder {
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("mtplx-encoder-bench-{pid}"));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let path = dir.join("tokenizer.json");
    let serialized = serde_json::to_string(&synthetic_tokenizer_json())
        .unwrap_or_else(|e| panic!("serialize tokenizer.json: {e}"));
    std::fs::write(&path, serialized).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let tokenizer =
        tokenizers::Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("tokenizer: {e}"));
    let encoder =
        ChatEncoder::new(&dir, Arc::new(tokenizer)).unwrap_or_else(|e| panic!("encoder: {e}"));
    std::fs::remove_dir_all(&dir).ok();
    encoder
}

/// The encoder of a real Qwen4 pack, found as `tests/encoder_parity.rs` finds
/// one: `MTPLX_PARITY_PACK`, or the Optimized-Quality pack under `$HOME`.
fn pack_encoder() -> Option<ChatEncoder> {
    let path = std::env::var_os("MTPLX_PARITY_PACK")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| {
                Path::new(&home)
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            })
        })?;
    let tokenizer_file = tokenizer_json_path(&path).ok()?;
    let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_file)
        .unwrap_or_else(|e| panic!("tokenizer: {e}"));
    let encoder =
        ChatEncoder::new(&path, Arc::new(tokenizer)).unwrap_or_else(|e| panic!("encoder: {e}"));
    Some(encoder)
}

/// Registers every conversation of `cases` against `encoder` in the group
/// `group_name`.
fn bench_group(
    c: &mut Criterion,
    group_name: &str,
    encoder: &ChatEncoder,
    cases: &[(&'static str, Vec<Value>, ChatOptions)],
) {
    let mut group = c.benchmark_group(group_name);
    for (case, messages, options) in cases {
        group.bench_function(*case, |b| {
            b.iter(|| {
                let prompt = encoder
                    .encode(black_box(messages), options)
                    .unwrap_or_else(|e| panic!("{case}: {e}"));
                black_box(prompt.token_ids.len());
            });
        });
    }
    group.finish();
}

fn bench_encoder(c: &mut Criterion) {
    let cases = conversations();
    bench_group(c, "encoder_synthetic", &synthetic_encoder(), &cases);
    match pack_encoder() {
        Some(encoder) => bench_group(c, "encoder_pack", &encoder, &cases),
        None => {
            eprintln!("skipped encoder_pack: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        }
    }
}

criterion_group!(benches, bench_encoder);
criterion_main!(benches);
