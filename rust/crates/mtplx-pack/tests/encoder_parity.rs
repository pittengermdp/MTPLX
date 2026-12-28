//! The Rust encoder against the Python one: `tools/parity/encode-ref.json`
//! holds the ids `encode_qwen4_chat` gave for `tools/parity/cases.json`.
//!
//! The test needs a Qwen4 pack's tokenizer: `MTPLX_PARITY_PACK`, or the
//! Optimized-Quality pack under `~/.mtplx/models`. Without one it says so and
//! passes.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use mtplx_pack::{ChatEncoder, ChatOptions, tokenizer_json_path};
use serde_json::Value;

fn pack() -> Option<PathBuf> {
    let path = std::env::var_os("MTPLX_PARITY_PACK")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| {
                Path::new(&home)
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            })
        })?;
    tokenizer_json_path(&path).is_ok().then_some(path)
}

fn read(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn encoder_matches_python_on_every_case() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity");
    let cases = read(&tools.join("cases.json"));
    let reference = read(&tools.join("encode-ref.json"));
    let tokenizer =
        tokenizers::Tokenizer::from_file(tokenizer_json_path(&pack).unwrap_or_default())
            .unwrap_or_else(|e| panic!("tokenizer: {e}"));
    let encoder =
        ChatEncoder::new(&pack, Arc::new(tokenizer)).unwrap_or_else(|e| panic!("encoder: {e}"));

    let expected: Vec<(String, Vec<u32>)> = reference["results"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|r| {
            let ids = r["prompt_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
                .filter_map(|id| u32::try_from(id).ok())
                .collect();
            (r["name"].as_str().unwrap_or_default().to_owned(), ids)
        })
        .collect();
    let mut failures = Vec::new();
    let all_cases = cases["cases"].as_array().cloned().unwrap_or_default();
    assert_eq!(all_cases.len(), expected.len(), "case count");
    for (case, (name, want)) in all_cases.iter().zip(&expected) {
        assert_eq!(case["name"].as_str(), Some(name.as_str()));
        let options = ChatOptions {
            reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
            enable_thinking: case["enable_thinking"].as_bool(),
            ..ChatOptions::default()
        };
        let messages = case["messages"].as_array().cloned().unwrap_or_default();
        let got = encoder
            .encode(&messages, &options)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .token_ids;
        if got != *want {
            let at = got
                .iter()
                .zip(want)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            failures.push(format!(
                "{name}: first difference at {at} ({} vs {} ids)",
                got.len(),
                want.len()
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Image conversations: `tools/vision/encode-image-ref.json` holds the ids
/// `encode_qwen4_chat` gave (one `<|image_pad|>` per image) and the order
/// the server collected the images in, which the encoder's `images` must
/// follow, tool results reordered by their calls first.
#[test]
fn image_parts_encode_as_python_does_in_pad_order() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let reference = read(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/vision/encode-image-ref.json"),
    );
    let tokenizer =
        tokenizers::Tokenizer::from_file(tokenizer_json_path(&pack).unwrap_or_default())
            .unwrap_or_else(|e| panic!("tokenizer: {e}"));
    let encoder =
        ChatEncoder::new(&pack, Arc::new(tokenizer)).unwrap_or_else(|e| panic!("encoder: {e}"));
    let results = reference["results"].as_array().cloned().unwrap_or_default();
    assert_eq!(results.len(), 3, "case count");
    for case in &results {
        let name = case["name"].as_str().unwrap_or_default();
        let messages = case["messages"].as_array().cloned().unwrap_or_default();
        let prompt = encoder
            .encode(&messages, &ChatOptions::default())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let want: Vec<u32> = case["prompt_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .filter_map(|id| u32::try_from(id).ok())
            .collect();
        assert_eq!(prompt.token_ids, want, "{name}: ids");
        let urls: Vec<&str> = case["urls"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let order: Vec<String> = case["image_order"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .filter_map(|i| urls.get(usize::try_from(i).ok()?).map(|u| (*u).to_owned()))
            .collect();
        assert_eq!(prompt.images, order, "{name}: image order");
    }
}

#[test]
fn video_and_url_less_images_are_refused() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tokenizer =
        tokenizers::Tokenizer::from_file(tokenizer_json_path(&pack).unwrap_or_default())
            .unwrap_or_else(|e| panic!("tokenizer: {e}"));
    let encoder =
        ChatEncoder::new(&pack, Arc::new(tokenizer)).unwrap_or_else(|e| panic!("encoder: {e}"));
    for part in [
        serde_json::json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}),
        serde_json::json!({"type": "image_url", "image_url": {"detail": "high"}}),
        serde_json::json!({"type": "image_url", "image_url": ""}),
    ] {
        let messages = vec![serde_json::json!({"role": "user", "content": [part]})];
        assert!(
            encoder.encode(&messages, &ChatOptions::default()).is_err(),
            "{messages:?}"
        );
    }
}

/// Tool requests: the live Qwen4 clean-room encoder returns before the shared
/// `tool_prompt_mode` injection, so these prompts carry the native XML tool
/// section and no soft-schema contract. The Rust encoder must produce the
/// same ids, including with a forced tool choice.
#[test]
fn tool_prompts_match_the_served_qwen4_encoder() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let reference = read(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/tool-prompts-ref.json"),
    );
    let tokenizer =
        tokenizers::Tokenizer::from_file(tokenizer_json_path(&pack).unwrap_or_default())
            .unwrap_or_else(|e| panic!("tokenizer: {e}"));
    let encoder =
        ChatEncoder::new(&pack, Arc::new(tokenizer)).unwrap_or_else(|e| panic!("encoder: {e}"));
    let results = reference["results"].as_array().cloned().unwrap_or_default();
    assert_eq!(results.len(), 6, "case count");
    for case in &results {
        let name = case["name"].as_str().unwrap_or_default();
        let messages = case["messages"].as_array().cloned().unwrap_or_default();
        let tools = case["tools"].as_array().cloned().unwrap_or_default();
        let options = ChatOptions {
            reasoning_effort: None,
            enable_thinking: reference["enable_thinking"].as_bool(),
            tools,
            ..ChatOptions::default()
        };
        let got = encoder
            .encode(&messages, &options)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .token_ids;
        let want: Vec<u32> = case["prompt_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .filter_map(|id| u32::try_from(id).ok())
            .collect();
        assert_eq!(got.len(), want.len(), "{name}: prompt length");
        assert_eq!(got, want, "{name}: prompt ids");
    }
}
