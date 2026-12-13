//! `mtplx-rs settings`: read or change a running server's live settings
//! over `/v1/mtplx/settings`, as Python's `mtplx settings` does.
//!
//! ```text
//! mtplx-rs settings                      read them
//! mtplx-rs settings set temperature=0.7  change them (values parse as JSON,
//! mtplx-rs settings top_k=40 reasoning_effort=low   else as text)
//! ```

use std::process::ExitCode;
use std::time::Duration;

use anyhow::Result;
use serde_json::{Map, Value};

use crate::client::{self, ServerArgs};

#[derive(clap::Args)]
pub struct SettingsArgs {
    /// `get` (the default), `set`, or a first `key=value` pair.
    action: Option<String>,
    /// `key=value` pairs to set.
    pairs: Vec<String>,
    #[command(flatten)]
    server: ServerArgs,
    /// Print the server's JSON.
    #[arg(long)]
    json: bool,
}

/// The pairs parsed (values as JSON, else as text) and the ones that are
/// not `key=value`.
fn parse_pairs(pairs: &[String]) -> (Map<String, Value>, Vec<String>) {
    let mut update = Map::new();
    let mut malformed = Vec::new();
    for pair in pairs {
        match pair.split_once('=') {
            Some((key, raw)) if !key.trim().is_empty() => {
                let raw = raw.trim();
                let value = serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into()));
                update.insert(key.trim().to_owned(), value);
            }
            _ => malformed.push(pair.clone()),
        }
    }
    (update, malformed)
}

/// Whether to set, and the pairs: only a bare `settings` or `settings get`
/// reads; `settings k=v`, `settings get k=v` and any other action set.
fn plan(action: Option<&str>, pairs: &[String]) -> (bool, Vec<String>) {
    match action {
        Some(first) if first.contains('=') => {
            let mut all = vec![first.to_owned()];
            all.extend_from_slice(pairs);
            (true, all)
        }
        None | Some("get") => (!pairs.is_empty(), pairs.to_vec()),
        Some(_) => (true, pairs.to_vec()),
    }
}

fn shown(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

fn unreachable(base: &str) -> ExitCode {
    println!("No MTPLX server is responding on {base}.");
    println!("Start one with the MTPLX app or: mtplx-rs serve --pack <pack>");
    ExitCode::from(1)
}

/// The error's structured detail (`restart_required`, `unknown_settings`)
/// or message, from the server's error envelope.
fn explain_error(body: &Value) -> Option<(ExitCode, Vec<String>)> {
    let error = body.get("error").unwrap_or(body);
    let detail = error.get("detail");
    let keys = |d: &Value, field: &str| -> String {
        d.get(field)
            .and_then(Value::as_array)
            .map(|k| {
                k.iter()
                    .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default()
    };
    if let Some(d) = detail.filter(|d| d.is_object()) {
        match d.get("error").and_then(Value::as_str) {
            Some("restart_required") => {
                return Some((
                    ExitCode::from(2),
                    vec![
                        format!("error: these settings need a server restart: {}", keys(d, "keys")),
                        "Change them in the MTPLX app's settings, or restart `mtplx-rs serve` with the matching flags.".into(),
                    ],
                ));
            }
            Some("unknown_settings") => {
                let mut lines = vec![format!("error: unknown settings: {}", keys(d, "keys"))];
                let supported = keys(d, "supported");
                if !supported.is_empty() {
                    lines.push(format!("supported: {supported}"));
                }
                return Some((ExitCode::from(2), lines));
            }
            _ => {}
        }
    }
    let message = detail
        .and_then(Value::as_str)
        .or_else(|| error.get("message").and_then(Value::as_str))
        .filter(|m| !m.is_empty())?;
    Some((ExitCode::from(2), vec![format!("error: {message}")]))
}

pub fn run(args: &SettingsArgs) -> Result<ExitCode> {
    let base = args.server.base();
    let url = format!("{base}/v1/mtplx/settings");
    let (set, pairs) = plan(args.action.as_deref(), &args.pairs);
    if !set {
        let reply = client::get(&url, Duration::from_secs(5))?;
        if !reply.ok() {
            if reply.status.is_none() {
                return Ok(unreachable(&base));
            }
            if let Some((code, lines)) = explain_error(&reply.body) {
                for line in &lines {
                    println!("{line}");
                }
                return Ok(code);
            }
            return Ok(unreachable(&base));
        }
        if args.json {
            println!("{}", serde_json::to_string_pretty(&reply.body)?);
            return Ok(ExitCode::SUCCESS);
        }
        println!("MTPLX server settings  ·  {base}");
        if let Some(settings) = reply.body.as_object() {
            let mut keys: Vec<&String> = settings.keys().filter(|k| *k != "ok").collect();
            keys.sort();
            for key in keys {
                println!("  {key} = {}", shown(&settings[key]));
            }
        }
        return Ok(ExitCode::SUCCESS);
    }

    let (update, malformed) = parse_pairs(&pairs);
    if !malformed.is_empty() || update.is_empty() {
        for pair in &malformed {
            println!("error: not a key=value pair: {pair:?}");
        }
        if update.is_empty() {
            println!("usage: mtplx-rs settings set key=value [key=value ...]");
            println!("example: mtplx-rs settings set temperature=0.7 reasoning_effort=low");
        }
        return Ok(ExitCode::from(2));
    }
    let reply = client::post(&url, &Value::Object(update), Duration::from_secs(10))?;
    if reply.ok() {
        if args.json {
            println!("{}", serde_json::to_string_pretty(&reply.body)?);
            return Ok(ExitCode::SUCCESS);
        }
        match reply.body.get("applied").and_then(Value::as_object) {
            Some(applied) if !applied.is_empty() => {
                let mut keys: Vec<&String> = applied.keys().collect();
                keys.sort();
                for key in keys {
                    println!("applied: {key} = {}", shown(&applied[key]));
                }
            }
            _ => println!("nothing to apply"),
        }
        return Ok(ExitCode::SUCCESS);
    }
    let Some(status) = reply.status else {
        return Ok(unreachable(&base));
    };
    if let Some((code, lines)) = explain_error(&reply.body) {
        for line in &lines {
            println!("{line}");
        }
        return Ok(code);
    }
    println!("error: settings update failed ({status})");
    Ok(ExitCode::from(1))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{explain_error, parse_pairs, plan};

    #[test]
    fn pairs_parse_as_json_then_text() {
        let pairs = [
            "top_k=40".to_owned(),
            "reasoning_effort=low".to_owned(),
            "cap=null".to_owned(),
            "oops".to_owned(),
        ];
        let (update, malformed) = parse_pairs(&pairs);
        assert_eq!(
            serde_json::Value::Object(update),
            json!({"top_k": 40, "reasoning_effort": "low", "cap": null})
        );
        assert_eq!(malformed, ["oops"]);
    }

    #[test]
    fn a_pair_in_the_action_slot_means_set() {
        assert_eq!(
            plan(Some("top_k=4"), &[]),
            (true, vec!["top_k=4".to_owned()])
        );
        assert_eq!(plan(None, &[]), (false, vec![]));
        assert_eq!(plan(Some("oops"), &[]), (true, vec![]));
        assert!(plan(Some("get"), &["a=1".to_owned()]).0);
    }

    #[test]
    fn errors_explain_themselves() {
        let body = json!({"error": {"message": "x", "detail": {"error": "restart_required", "keys": ["model"]}}});
        let (_, lines) = explain_error(&body).expect("explained");
        assert!(lines[0].ends_with("restart: model"));
        let body = json!({"error": {"message": "bad top_k"}});
        assert_eq!(
            explain_error(&body).expect("explained").1,
            ["error: bad top_k"]
        );
    }
}
