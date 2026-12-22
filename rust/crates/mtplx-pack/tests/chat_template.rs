//! The pack's Jinja chat template must produce Python's bytes, not Python's
//! bytes modulo a rewrite.
//!
//! `golden.json` comes from `rust/tools/parity/chat_template_golden.py`, which
//! renders `cases.json` through the same jinja2 environment transformers builds.
//! Run that script to refresh it; do not hand-edit the goldens.

use std::path::Path;

use mtplx_pack::ChatTemplate;
use serde_json::{Map, Value, json};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat_template");

fn load(name: &str) -> Value {
    let path = Path::new(FIXTURES).join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The template context transformers passes: `messages`, `tools`, and the
/// request's keywords, with a keyword that is absent staying absent so the
/// template's own `is undefined` branches run.
fn context(case: &Value) -> Map<String, Value> {
    let mut ctx = Map::new();
    ctx.insert(
        "messages".to_owned(),
        case.get("messages").cloned().unwrap_or(Value::Null),
    );
    if let Some(tools) = case.get("tools") {
        ctx.insert("tools".to_owned(), tools.clone());
    }
    if let Some(kwargs) = case.get("kwargs").and_then(Value::as_object) {
        for (key, value) in kwargs {
            ctx.insert(key.clone(), value.clone());
        }
    }
    ctx
}

#[test]
fn shipped_template_matches_python_bytes() {
    let source = std::fs::read_to_string(Path::new(FIXTURES).join("qwen38_chat_template.jinja"))
        .expect("template fixture");
    let template = ChatTemplate::from_source(source).expect("compile shipped template");
    let cases = load("cases.json");
    let golden = load("golden.json");
    let golden: Map<String, Value> = golden
        .as_array()
        .expect("golden array")
        .iter()
        .map(|entry| {
            (
                entry["name"].as_str().expect("golden name").to_owned(),
                entry.clone(),
            )
        })
        .collect();

    let mut text_ok = 0usize;
    let mut raise_ok = 0usize;
    let mut problems = Vec::new();
    for case in cases.as_array().expect("cases array") {
        let name = case["name"].as_str().expect("case name").to_owned();
        let want = golden
            .get(&name)
            .unwrap_or_else(|| panic!("{name}: no golden entry; rerun chat_template_golden.py"));
        let got = template.render(&context(case));
        match (want.get("text").and_then(Value::as_str), got) {
            (Some(want_text), Ok(got_text)) => {
                if want_text == got_text {
                    text_ok += 1;
                } else {
                    problems.push(format!(
                        "{name}: bytes differ\n  want {:?}\n  got  {:?}",
                        head(want_text),
                        head(&got_text)
                    ));
                }
            }
            (Some(want_text), Err(e)) => problems.push(format!(
                "{name}: Python rendered {} bytes, the port refused: {e}",
                want_text.len()
            )),
            (None, Ok(got_text)) => problems.push(format!(
                "{name}: Python refused ({}), the port rendered {:?}",
                want["python_error"].as_str().unwrap_or("?"),
                head(&got_text)
            )),
            (None, Err(_)) => raise_ok += 1,
        }
    }
    for problem in &problems {
        eprintln!("{problem}");
    }
    assert!(
        problems.is_empty(),
        "{} of {} chat-template cases differ from Python",
        problems.len(),
        text_ok + raise_ok + problems.len()
    );
    assert!(text_ok + raise_ok > 0, "no case was checked");
    eprintln!("{text_ok} byte-exact renders, {raise_ok} matching refusals");
}

#[test]
fn a_template_that_cannot_be_matched_is_refused() {
    // Not approximated: the constructs below change prompt bytes or depend on
    // state the port does not carry.
    for (label, source) in [
        ("generation", "{% generation %}x{% endgeneration %}"),
        ("include", "{% include 'other.jinja' %}"),
        ("extends", "{% extends 'base.jinja' %}"),
        ("import", "{% import 'macros.jinja' as m %}"),
        ("from", "{% from 'macros.jinja' import row %}"),
        ("strftime", "{{ strftime_now('%Y') }}"),
        ("tojson args", "{{ tools | tojson(indent=2) }}"),
    ] {
        let result = ChatTemplate::from_source(source.to_owned());
        assert!(
            result.is_err(),
            "{label}: expected a refusal, got a compilable template"
        );
        let message = result.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(
            message.contains("chat template"),
            "{label}: odd error: {message}"
        );
    }
}

#[test]
fn a_missing_pack_template_selects_nothing() {
    // A Qwen4 pack keeps its template under `tokenizer-compat/`, which is not the
    // root file `_state_has_own_jinja_chat_template` looks for.
    let empty = Path::new(FIXTURES).join("no-such-pack-dir");
    let found = ChatTemplate::for_pack(&empty).expect("no io error for an absent file");
    assert!(
        found.is_none(),
        "an absent pack template must not select the jinja path"
    );
}

#[test]
fn a_pack_root_template_is_found() {
    let dir = std::env::temp_dir().join("mtplx-pack-template-probe");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("chat_template.jinja");
    std::fs::write(&file, "{{ messages }}").expect("write");
    let found = ChatTemplate::for_pack(&dir).expect("read");
    assert!(
        found.is_some(),
        "a root chat_template.jinja must select the jinja path"
    );
    let rendered = found
        .expect("template")
        .render(&Map::from_iter([("messages".to_owned(), json!("m"))]))
        .expect("render");
    assert_eq!(rendered, "m");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Enough of a render to identify a mismatch without dumping a whole prompt.
fn head(text: &str) -> String {
    let chars: Vec<char> = text.chars().take(160).collect();
    let mut out: String = chars.into_iter().collect();
    if text.chars().count() > 160 {
        out.push('…');
    }
    out
}
