//! The Messages request translation against the cases recorded from the
//! Python server's own function on the runtime venv.

use mtplx_api::messages::to_chat_request;
use serde_json::{Value, json};

#[test]
fn messages_requests_translate_as_python_does() {
    let text = include_str!("fixtures/anthropic_translation.json");
    let fixture: Value = serde_json::from_str(text).expect("the fixture parses");
    let cases = fixture["cases"].as_array().expect("cases");
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let defer = case["defer_tools"].as_bool().unwrap_or(true);
        let fold = case["fold_client_metadata"].as_bool().unwrap_or(false);
        let body = case["request"].as_object().expect("a request object");
        let expected = &case["expected"];
        let got = match to_chat_request(body, defer, fold) {
            Ok(translation) => json!({
                "chat": translation.chat,
                "deferred": translation.deferred,
                "loaded": translation.loaded,
            }),
            Err(error) => json!({"error": [error.status, error.message]}),
        };
        if &got != expected {
            failures.push(format!(
                "{name} (defer {defer}, fold {fold}):\n  want {expected}\n  got  {got}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}
