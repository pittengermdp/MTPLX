//! Refusing a request whose text spells a reserved control marker.
//!
//! `docs/chat-template-encoder-selection.md` explains why this exists. The short
//! version: the Qwen4 clean-room encoder guarantees that untrusted text never
//! becomes a control-token id (`_encode_text_anti_injection`,
//! `mtplx/tokenizers/qwen4_encoder.py:768`), and a Jinja chat template cannot — it
//! flattens the whole conversation into one string and tokenizes that once, so the
//! boundary between the template's own scaffolding and the caller's text is gone
//! before tokenization runs. Measured on the installed Qwen3.8-27B pack, one hostile
//! user message left 4 `im_start` and 3 `im_end` real marker ids in the prompt.
//!
//! This module is the guard that makes the Jinja path acceptable to turn on. It
//! refuses rather than rewriting, for two reasons:
//!
//!   * a benign request is untouched, so prompt bytes stay identical to Python's and
//!     every existing parity gate keeps measuring the same thing;
//!   * a refusal is auditable, while a rewritten prompt ships the caller something
//!     other than what they sent and leaves no trace of it.
//!
//! The scan is **complete, not heuristic**. An added token can only produce its id if
//! its exact literal text appears in the input, and BPE cannot assemble that literal
//! from characters that do not spell it. So checking for the literals admits no false
//! negatives — which is the property that makes refusing on detection sound.

use serde_json::{Map, Value};
use tokenizers::Tokenizer;

use crate::{Error, Result};

/// A marker literal and where it was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerHit<'a> {
    /// The reserved literal, as the tokenizer spells it.
    pub marker: &'a str,
    /// A JSON path such as `messages[1].content`, or `messages[0].arguments.<key>`
    /// when the marker is in an object key rather than a value.
    pub path: String,
}

/// The literals a tokenizer turns into reserved control-token ids.
pub struct ControlMarkers {
    literals: Vec<String>,
}

impl ControlMarkers {
    /// Every added token of `tokenizer`, which is exactly the set whose literals
    /// `tokenizer.encode(..)` can turn back into special ids.
    #[must_use]
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let mut literals: Vec<String> = tokenizer
            .get_added_tokens_decoder()
            .values()
            .map(|token| token.content.clone())
            .collect();
        literals.sort();
        Self { literals }
    }

    /// A guard from an explicit list, for tests and for callers that know the
    /// vocabulary from the pack's metadata rather than a loaded tokenizer.
    #[must_use]
    pub fn from_literals<I, S>(literals: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut literals: Vec<String> = literals.into_iter().map(Into::into).collect();
        literals.sort();
        literals.dedup();
        Self { literals }
    }

    /// No markers means nothing is reserved, so nothing can be refused.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.literals.is_empty()
    }

    /// The number of literals this guard checks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.literals.len()
    }

    /// The reserved literals, sorted.
    #[must_use]
    pub fn literals(&self) -> &[String] {
        &self.literals
    }

    /// The first marker occurrence anywhere in `value`, walking strings, object keys
    /// and array elements.
    ///
    /// Object keys are scanned because a caller controls them too: a tool-call
    /// `arguments` object can carry a marker as a key, and the template emits keys
    /// verbatim inside `<parameter=…>`.
    #[must_use]
    pub fn find<'a>(&'a self, value: &'a Value) -> Option<MarkerHit<'a>> {
        self.find_at(value, String::new())
    }

    /// The same walk rooted at a render context, without materialising it as a
    /// `Value` the way [`ControlMarkers::find`] would.
    fn find_in_context<'a>(&'a self, context: &'a Map<String, Value>) -> Option<MarkerHit<'a>> {
        context
            .iter()
            .find_map(|(key, value)| match self.first_in(key) {
                Some(marker) => Some(MarkerHit {
                    marker,
                    path: format!(".{key}<key>"),
                }),
                None => self.find_at(value, format!(".{key}")),
            })
    }

    fn find_at<'a>(&'a self, value: &'a Value, path: String) -> Option<MarkerHit<'a>> {
        match value {
            Value::String(text) => self.first_in(text).map(|marker| MarkerHit { marker, path }),
            Value::Array(items) => items
                .iter()
                .enumerate()
                .find_map(|(index, item)| self.find_at(item, format!("{path}[{index}]"))),
            Value::Object(object) => {
                object
                    .iter()
                    .find_map(|(key, item)| match self.first_in(key) {
                        Some(marker) => Some(MarkerHit {
                            marker,
                            path: format!("{path}.{key}<key>"),
                        }),
                        None => self.find_at(item, format!("{path}.{key}")),
                    })
            }
            _ => None,
        }
    }

    fn first_in<'a>(&'a self, text: &str) -> Option<&'a str> {
        self.literals
            .iter()
            .filter_map(|literal| text.contains(literal.as_str()).then_some(literal.as_str()))
            .min_by_key(|literal| (text.find(literal).unwrap_or(usize::MAX), literal.len()))
    }

    /// Refuse `context` if any part of it spells a reserved marker, as a request
    /// error naming the path — never echoing the caller's surrounding text.
    ///
    /// # Errors
    ///
    /// [`Error::Request`] naming the marker and its location.
    pub fn ensure_absent(&self, context: &Map<String, Value>) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        match self.find_in_context(context) {
            Some(hit) => Err(Error::Request(format!(
                "{} contains the reserved control marker {:?} at {}, which would be \
                 tokenized as a real chat marker",
                path_label(&hit.path),
                hit.marker,
                hit.path
            ))),
            None => Ok(()),
        }
    }
}

/// A readable name for the top-level context key a path starts with.
fn path_label(path: &str) -> &'static str {
    if path.starts_with(".messages") {
        "the conversation"
    } else if path.starts_with(".tools") {
        "a tool schema"
    } else {
        "the request"
    }
}
