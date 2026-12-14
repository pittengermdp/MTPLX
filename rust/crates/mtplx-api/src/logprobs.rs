//! Logprob shapes for chat and completions: the `choices[0].logprobs` that
//! `_chat_first_token_logprobs` and `_completion_first_token_logprobs` build
//! from the engine's first-token distribution, and the one
//! `_prompt_scoring_response` builds from a scored prompt. The caller
//! supplies each token's text and bytes, so this module needs no tokenizer.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

/// The distribution behind a generation's first token, as the engine
/// reports it: the sampled id and its logprob, and the best alternatives,
/// best first.
#[derive(Debug, Clone, Copy)]
pub struct FirstToken<'a> {
    /// The sampled token.
    pub id: i64,
    /// Its log-probability.
    pub logprob: f32,
    /// The alternatives' ids, best first.
    pub top_ids: &'a [i64],
    /// Their log-probabilities.
    pub top_logprobs: &'a [f32],
}

impl FirstToken<'_> {
    fn top(&self) -> impl Iterator<Item = (i64, f32)> + '_ {
        self.top_ids
            .iter()
            .copied()
            .zip(self.top_logprobs.iter().copied())
    }
}

/// A float32 logprob as Python's `float()` of it writes it: the same value,
/// widened.
fn number(logprob: f32) -> Value {
    json!(f64::from(logprob))
}

/// `/v1/chat/completions` `choices[0].logprobs`: one entry for the sampled
/// token with its alternatives. `text` is a token's own decoded text and
/// `bytes` its own bytes, `None` (written `null`) when they cannot be
/// established.
#[must_use]
pub fn chat(
    first: &FirstToken<'_>,
    text: impl Fn(i64) -> String,
    bytes: impl Fn(i64) -> Option<Vec<u8>>,
) -> Value {
    let entry = |id: i64, logprob: f32| {
        let mut entry = Map::new();
        entry.insert("token".into(), Value::String(text(id)));
        entry.insert("logprob".into(), number(logprob));
        entry.insert("bytes".into(), json!(bytes(id)));
        entry
    };
    let mut sampled = entry(first.id, first.logprob);
    sampled.insert(
        "top_logprobs".into(),
        Value::Array(
            first
                .top()
                .map(|(id, logprob)| Value::Object(entry(id, logprob)))
                .collect(),
        ),
    );
    json!({"content": [Value::Object(sampled)], "refusal": null})
}

/// `/v1/completions` `choices[0].logprobs` for one generated token. The
/// alternatives are keyed by text, the best of colliding keys kept, and
/// always hold the sampled token with its own value ("up to logprobs+1
/// entries"); `token_ids` rides along.
#[must_use]
pub fn completion(first: &FirstToken<'_>, text: impl Fn(i64) -> String) -> Value {
    let token_text = text(first.id);
    let mut top = Map::new();
    for (id, logprob) in first.top() {
        top.entry(text(id)).or_insert_with(|| number(logprob));
    }
    top.insert(token_text.clone(), number(first.logprob));
    json!({
        "tokens": [token_text],
        "token_logprobs": [number(first.logprob)],
        "top_logprobs": [Value::Object(top)],
        "text_offset": [0],
        "token_ids": [first.id],
    })
}

/// One scored prompt position as the engine reports it: the logprob of the
/// prompt token that follows it, and its best alternatives, best first.
#[derive(Debug, Clone, Copy)]
pub struct ScoredRowView<'a> {
    /// The next prompt token's log-probability.
    pub logprob: f32,
    /// The alternatives' ids and log-probabilities, best first; empty for
    /// `logprobs: 0`.
    pub top: &'a [(i64, f32)],
}

/// A scored prompt's echoed text and its `choices[0].logprobs`.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptScoring {
    /// The prompt as the concatenation of its tokens' own texts.
    pub text: String,
    /// `tokens`, `token_logprobs`, `top_logprobs`, `text_offset`,
    /// `token_ids`.
    pub logprobs: Value,
}

/// `/v1/completions` prompt scoring's `choices[0].logprobs`, as
/// `_prompt_scoring_response` builds it from `prompt` and its `rows`
/// (`rows[i]` is the distribution after `prompt[..=i]`). Index `i` of
/// `tokens`, `text_offset` and `token_ids` describes prompt token `i`;
/// index `i` of `token_logprobs` and `top_logprobs` describes the
/// distribution that predicted it, so index 0 is `null` and `{}`. A row
/// keeps the best of colliding texts, and always holds the actual token with
/// its own value, written over a colliding key in place. `text` decodes one
/// id; it is called once per distinct id.
#[must_use]
pub fn prompt_scoring(
    prompt: &[i64],
    rows: &[ScoredRowView<'_>],
    top_k: usize,
    mut text: impl FnMut(i64) -> String,
) -> PromptScoring {
    let mut memo: HashMap<i64, String> = HashMap::new();
    let mut token_text = |id: i64| memo.entry(id).or_insert_with(|| text(id)).clone();
    let tokens: Vec<String> = prompt.iter().map(|&id| token_text(id)).collect();
    let mut offset = 0;
    let offsets: Vec<usize> = tokens
        .iter()
        .map(|token| {
            let start = offset;
            offset += token.chars().count();
            start
        })
        .collect();
    let mut token_logprobs = vec![Value::Null];
    let mut top_logprobs = vec![Value::Object(Map::new())];
    for (row, actual) in rows.iter().zip(tokens.iter().skip(1)) {
        let mut entries = Map::new();
        if top_k > 0 {
            for &(id, logprob) in row.top {
                entries
                    .entry(token_text(id))
                    .or_insert_with(|| number(logprob));
            }
        }
        entries.insert(actual.clone(), number(row.logprob));
        token_logprobs.push(number(row.logprob));
        top_logprobs.push(Value::Object(entries));
    }
    PromptScoring {
        text: tokens.concat(),
        logprobs: json!({
            "tokens": tokens,
            "token_logprobs": token_logprobs,
            "top_logprobs": top_logprobs,
            "text_offset": offsets,
            "token_ids": prompt,
        }),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{FirstToken, ScoredRowView, chat, completion, prompt_scoring};

    fn text(id: i64) -> String {
        match id {
            220 => " ".into(),
            30 => "?".into(),
            31 => " ?".into(),
            _ => format!("t{id}"),
        }
    }

    /// The shape of the recorded `cmpl-logprobs` answer: the sampled token
    /// first, keys by text, float32 values widened as Python's `float()`
    /// writes them.
    #[test]
    fn a_completion_keys_the_alternatives_by_text() {
        let first = FirstToken {
            id: 220,
            logprob: -0.1,
            top_ids: &[220, 31, 30],
            top_logprobs: &[-0.1, -2.5, -4.75],
        };
        let answer = completion(&first, text);
        assert_eq!(answer["tokens"], json!([" "]));
        assert_eq!(answer["token_ids"], json!([220]));
        assert_eq!(answer["text_offset"], json!([0]));
        assert_eq!(
            answer["token_logprobs"].to_string(),
            "[-0.10000000149011612]"
        );
        let top = answer["top_logprobs"][0].as_object().expect("an object");
        let keys: Vec<&str> = top.keys().map(String::as_str).collect();
        assert_eq!(keys, [" ", " ?", "?"]);
    }

    /// K 0: the alternatives hold the sampled token alone.
    #[test]
    fn a_completion_without_alternatives_still_names_the_sampled_token() {
        let first = FirstToken {
            id: 220,
            logprob: -0.5,
            top_ids: &[],
            top_logprobs: &[],
        };
        assert_eq!(
            completion(&first, text)["top_logprobs"],
            json!([{" ": -0.5}])
        );
    }

    /// Colliding texts keep the first (best) value; the sampled token keeps
    /// its own value and its place.
    #[test]
    fn colliding_texts_keep_the_best_value() {
        let first = FirstToken {
            id: 31,
            logprob: -1.0,
            top_ids: &[220, 7, 31],
            top_logprobs: &[-0.5, -0.75, -1.0],
        };
        let alias = |id: i64| if id == 7 { " ".into() } else { text(id) };
        assert_eq!(
            completion(&first, alias)["top_logprobs"],
            json!([{" ": -0.5, " ?": -1.0}])
        );
    }

    /// Chat: token, logprob and bytes for the sampled token and each
    /// alternative, `null` bytes where they are unknown, then `refusal`.
    #[test]
    fn a_chat_answer_lists_entries_with_bytes() {
        let first = FirstToken {
            id: 220,
            logprob: -0.25,
            top_ids: &[220, 30],
            top_logprobs: &[-0.25, -1.5],
        };
        let bytes = |id: i64| (id == 220).then(|| vec![32]);
        let answer = chat(&first, text, bytes);
        assert_eq!(
            answer,
            json!({"content": [{
                "token": " ", "logprob": -0.25, "bytes": [32],
                "top_logprobs": [
                    {"token": " ", "logprob": -0.25, "bytes": [32]},
                    {"token": "?", "logprob": -1.5, "bytes": null},
                ],
            }], "refusal": null})
        );
    }

    /// `_prompt_scoring_response`'s rows: index 0 is `null` and `{}`, the
    /// best of two colliding texts keeps the key and the actual token's own
    /// value is written over it in place, offsets count code points, and
    /// each distinct id is decoded once.
    #[test]
    fn a_scored_prompt_keys_its_rows_as_python_does() {
        let texts = |id: i64| match id {
            1 => "é".to_owned(),
            2 | 3 => "\u{fffd}".to_owned(),
            4 => " ok".to_owned(),
            _ => format!("t{id}"),
        };
        let mut calls = Vec::new();
        let prompt = [1, 2, 4];
        let rows = [
            ScoredRowView {
                logprob: -2.0,
                top: &[(3, -0.5), (9, -1.0), (2, -2.0)],
            },
            ScoredRowView {
                logprob: -0.25,
                top: &[(9, -1.5)],
            },
        ];
        let scored = prompt_scoring(&prompt, &rows, 3, |id| {
            calls.push(id);
            texts(id)
        });
        assert_eq!(scored.text, "é\u{fffd} ok");
        let expected = json!({
            "tokens": ["é", "\u{fffd}", " ok"],
            "token_logprobs": [null, -2.0, -0.25],
            "top_logprobs": [{}, {"\u{fffd}": -2.0, "t9": -1.0}, {"t9": -1.5, " ok": -0.25}],
            "text_offset": [0, 1, 2],
            "token_ids": [1, 2, 4],
        });
        assert_eq!(scored.logprobs, expected);
        let first_row: Vec<&String> = scored.logprobs["top_logprobs"][1]
            .as_object()
            .expect("a row")
            .keys()
            .collect();
        assert_eq!(
            first_row,
            ["\u{fffd}", "t9"],
            "the overwrite keeps its place"
        );
        calls.sort_unstable();
        assert_eq!(calls, [1, 2, 3, 4, 9], "one decode per distinct id");

        // logprobs 0: each row holds the actual token alone; one token
        // scores nothing.
        let scored = prompt_scoring(&prompt, &rows, 0, texts);
        assert_eq!(
            scored.logprobs["top_logprobs"],
            json!([{}, {"\u{fffd}": -2.0}, {" ok": -0.25}])
        );
        let scored = prompt_scoring(&[4], &[], 5, texts);
        assert_eq!(
            scored.logprobs,
            json!({"tokens": [" ok"], "token_logprobs": [null], "top_logprobs": [{}],
                   "text_offset": [0], "token_ids": [4]})
        );
    }
}
