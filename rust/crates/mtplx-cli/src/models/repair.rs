//! `--repair-file REL_PATH`: the files `pull` and `models --update` download
//! again whatever is on disk. Which paths are allowed
//! (`normalize_repair_files`, `mtplx/hf_loader.py:2539`), and how a refused
//! request is reported.

use std::process::ExitCode;

use mtplx_api::request::py_repr;
use mtplx_models::pyjson;
use serde_json::{Value, json};

/// Python's exit code for a request it refuses.
const INVALID_REQUEST_EXIT: u8 = 2;

/// The files `given` names, as paths inside the pack: `/`-separated, no `.`
/// or empty parts, each once, in the order given.
///
/// # Errors
///
/// Python's message for the first value that names no file inside the pack.
pub(crate) fn normalize(given: &[String]) -> Result<Vec<String>, String> {
    let mut files = Vec::new();
    for raw in given {
        let file = normalize_one(raw)?;
        if !files.contains(&file) {
            files.push(file);
        }
    }
    Ok(files)
}

fn normalize_one(raw: &str) -> Result<String, String> {
    let text = raw.trim_matches(is_python_space);
    if text.is_empty() || text.contains(['\0', '\\']) {
        return Err(format!("invalid --repair-file path: {}", py_repr(raw)));
    }
    // `PureWindowsPath(text).drive`: any character before a colon.
    let has_drive = text.chars().nth(1) == Some(':');
    if text.starts_with(['/', '~']) || text.ends_with('/') || has_drive {
        return Err(format!(
            "--repair-file must be a relative path inside the pack root: {}",
            py_repr(raw)
        ));
    }
    if text.split('/').any(|part| part == "..") {
        return Err(format!(
            "--repair-file must not contain '..' path traversal: {}",
            py_repr(raw)
        ));
    }
    let parts: Vec<&str> = text
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if parts.is_empty() {
        return Err(format!(
            "--repair-file must name a file inside the pack root: {}",
            py_repr(raw)
        ));
    }
    Ok(parts.join("/"))
}

/// What Python's `str.strip()` strips: Unicode white space and the four
/// ASCII separators.
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// A request refused before anything is asked of the Hub.
pub(crate) struct Refusal<'a> {
    /// Why, in Python's words.
    pub(crate) message: &'a str,
    /// Whether the `failed` event carries the message as `detail` too
    /// (`pull`'s does, `models --update`'s does not).
    pub(crate) event_detail: bool,
}

impl Refusal<'_> {
    /// Report the refusal: a `failed` event with `progress_json` (which wins
    /// over `json`), one document with `json`, else a line on stderr. The
    /// command's exit code is 2.
    pub(crate) fn report(&self, json: bool, progress_json: bool) -> ExitCode {
        let message = self.message;
        if progress_json {
            let mut event =
                json!({"event": "failed", "error": "invalid_request", "message": message});
            if self.event_detail {
                event["detail"] = Value::from(message);
            }
            println!("{}", pyjson::compact(&event));
        } else if json {
            let document = json!({"error": "invalid_request", "detail": message});
            println!("{}", pyjson::pretty(&document));
        } else {
            eprintln!("error: {message}");
        }
        ExitCode::from(INVALID_REQUEST_EXIT)
    }
}

#[cfg(test)]
mod tests {
    use super::normalize;
    use serde_json::Value;

    /// Python's answers, recorded by `rust/tools/contract/record_cli_update.py`.
    const PYTHON: &str = include_str!("../../tests/fixtures/cli/update/repair_paths.json");

    #[test]
    fn paths_are_taken_and_refused_as_python_does() {
        let rows: Vec<Value> = serde_json::from_str(PYTHON).expect("the recorded table");
        assert!(rows.len() >= 30, "the recorder's rows are all there");
        let strings = |value: &Value| -> Vec<String> {
            serde_json::from_value(value.clone()).expect("a list of strings")
        };
        for row in &rows {
            let expected = match row["error"].as_str() {
                Some(error) => Err(error.to_owned()),
                None => Ok(strings(&row["files"])),
            };
            assert_eq!(normalize(&strings(&row["given"])), expected, "{row}");
        }
    }
}
