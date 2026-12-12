//! `mtplx-rs encode`: the prompt ids of a chat request, as the chat route
//! encodes them.
//!
//! The contract recorder (`rust/tools/contract/record.py`) sends these ids to
//! Python's `/v1/completions` to get the raw text a chat case generates, with
//! its `</think>` and tool-call markup, for the fake backend to replay.

use std::io::Read as _;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context as _, Result};
use clap::Args;
use mtplx_api::request::normalize_tool_specs;
use mtplx_pack::{ChatEncoder, ChatOptions};
use serde_json::{Value, json};

/// Arguments of `mtplx-rs encode`.
#[derive(Args)]
pub struct EncodeArgs {
    /// The model pack directory.
    #[arg(long)]
    pack: PathBuf,
    /// A chat request body (a JSON file), or `-` for standard input.
    #[arg(long)]
    request: PathBuf,
}

/// Print `{"prompt_ids": [...], "thinking_open": bool, "effort": level}`.
///
/// # Errors
///
/// Fails when the request cannot be read or parsed, has no `messages` array,
/// or the pack's tokenizer or encoder fails.
pub fn run(args: &EncodeArgs) -> Result<()> {
    let text = if args.request.as_os_str() == "-" {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .context("reading the request from standard input")?;
        text
    } else {
        std::fs::read_to_string(&args.request)
            .with_context(|| format!("reading {}", args.request.display()))?
    };
    let request: Value = serde_json::from_str(&text).context("the request is not JSON")?;
    let messages = request
        .get("messages")
        .and_then(Value::as_array)
        .context("the request has no messages array")?;
    let tokenizer = Arc::new(mtplx_engine::load_tokenizer(&args.pack)?);
    let encoder = ChatEncoder::new(&args.pack, tokenizer)?;
    let prompt = encoder.encode(messages, &chat_options(&request)?)?;
    let out = json!({
        "prompt_ids": prompt.token_ids,
        "thinking_open": prompt.thinking_open,
        "effort": prompt.effort.level,
    });
    println!("{out}");
    Ok(())
}

/// The encoder options of a chat request, read as Python's chat route reads
/// them: `reasoning_effort`, else `chat_template_kwargs.reasoning_effort`
/// (`_request_raw_reasoning_effort`); `enable_thinking`, else a boolean
/// `chat_template_kwargs.enable_thinking` (`_request_explicit_enable_thinking`);
/// the tools with their keys sorted (`_normalize_tool_specs`).
fn chat_options(request: &Value) -> Result<ChatOptions> {
    let kwargs = request.get("chat_template_kwargs");
    let from_kwargs = |key: &str| kwargs.and_then(|k| k.get(key)).filter(|v| !v.is_null());
    let reasoning_effort = request
        .get("reasoning_effort")
        .filter(|v| !v.is_null())
        .or_else(|| from_kwargs("reasoning_effort"))
        .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned));
    let enable_thinking = request
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .or_else(|| from_kwargs("enable_thinking").and_then(Value::as_bool));
    let tools = match request.get("tools").and_then(Value::as_array) {
        Some(tools) => normalize_tool_specs(tools)?,
        None => Vec::new(),
    };
    Ok(ChatOptions {
        reasoning_effort,
        enable_thinking,
        tools,
        ..ChatOptions::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_follow_the_python_lookup_order() {
        let request = json!({
            "messages": [],
            "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": false},
            "tools": [{"type": "function", "function": {"name": "f"}}],
        });
        let options = chat_options(&request).unwrap();
        assert_eq!(options.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(options.enable_thinking, Some(false));
        assert_eq!(
            serde_json::to_string(&options.tools).unwrap(),
            r#"[{"function":{"name":"f"},"type":"function"}]"#
        );

        let request = json!({
            "messages": [],
            "reasoning_effort": "xhigh",
            "enable_thinking": true,
            "reasoning": {"effort": "off"},
            "chat_template_kwargs": {"reasoning_effort": "low"},
        });
        let options = chat_options(&request).unwrap();
        assert_eq!(options.reasoning_effort.as_deref(), Some("xhigh"));
        assert_eq!(options.enable_thinking, Some(true));
        assert!(options.tools.is_empty());
    }
}
