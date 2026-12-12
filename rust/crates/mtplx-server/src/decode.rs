//! Turning generated ids into the text deltas of a chat completion.
//!
//! The generation prompt opens a `<think>` block when thinking is on, so the
//! first tokens are reasoning until `</think>` (or a `<tool_call>`, which
//! closes it implicitly as `split_qwen4_reasoning_text` does); the rest is
//! content. Stop ids never reach the text. Content is held back while its tail
//! could still be the start of a stop string.

use std::collections::BTreeSet;
use std::sync::Arc;

use tokenizers::Tokenizer;

/// Which part of the message a delta belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// `reasoning_content`.
    Reasoning,
    /// `content`.
    Content,
}

/// New text for one part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Delta {
    /// The part.
    pub part: Part,
    /// The text.
    pub text: String,
}

/// Incremental detokenization of one part.
struct Detokenizer {
    ids: Vec<u32>,
    text: String,
}

impl Detokenizer {
    fn new() -> Self {
        Self {
            ids: Vec::new(),
            text: String::new(),
        }
    }

    /// Add `id`; the text grows only once it no longer ends inside a
    /// multi-token character.
    fn push(&mut self, tokenizer: &Tokenizer, id: u32) {
        self.ids.push(id);
        if let Ok(text) = tokenizer.decode(&self.ids, true)
            && !text.ends_with('\u{fffd}')
        {
            self.text = text;
        }
    }
}

/// How a completion ended, as far as its text goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextEnd {
    /// The text continues.
    Open,
    /// A stop string was found; generation should stop.
    StopString,
}

/// Splits generated ids into reasoning and content deltas.
pub struct DeltaDecoder {
    tokenizer: Arc<Tokenizer>,
    think_close: Option<u32>,
    tool_call_open: Option<u32>,
    stop_ids: BTreeSet<i64>,
    stop_strings: Vec<String>,
    holdback: usize,
    part: Part,
    reasoning: Detokenizer,
    reasoning_sent: usize,
    content: Detokenizer,
    content_sent: usize,
    stopped: bool,
}

impl DeltaDecoder {
    /// A decoder for one completion.
    #[must_use]
    pub fn new(
        tokenizer: Arc<Tokenizer>,
        thinking_open: bool,
        stop_ids: BTreeSet<i64>,
        stop_strings: Vec<String>,
    ) -> Self {
        let think_close = tokenizer.token_to_id("</think>");
        let tool_call_open = tokenizer.token_to_id("<tool_call>");
        let stop_strings: Vec<String> =
            stop_strings.into_iter().filter(|s| !s.is_empty()).collect();
        let holdback = stop_strings.iter().map(String::len).max().unwrap_or(1) - 1;
        Self {
            tokenizer,
            think_close,
            tool_call_open,
            stop_ids,
            stop_strings,
            holdback,
            part: if thinking_open {
                Part::Reasoning
            } else {
                Part::Content
            },
            reasoning: Detokenizer::new(),
            reasoning_sent: 0,
            content: Detokenizer::new(),
            content_sent: 0,
            stopped: false,
        }
    }

    /// Take one generated id; returns the deltas it releases.
    pub fn push(&mut self, id: i64) -> (Vec<Delta>, TextEnd) {
        let mut deltas = Vec::new();
        if self.stopped {
            return (deltas, TextEnd::StopString);
        }
        if self.stop_ids.contains(&id) {
            return (deltas, TextEnd::Open);
        }
        let Ok(id) = u32::try_from(id) else {
            return (deltas, TextEnd::Open);
        };
        if self.part == Part::Reasoning {
            if Some(id) == self.think_close {
                self.part = Part::Content;
                self.flush_reasoning(&mut deltas);
                return (deltas, TextEnd::Open);
            }
            if Some(id) == self.tool_call_open {
                self.part = Part::Content;
                self.flush_reasoning(&mut deltas);
            } else {
                self.reasoning.push(&self.tokenizer, id);
                self.flush_reasoning(&mut deltas);
                return (deltas, TextEnd::Open);
            }
        }
        self.content.push(&self.tokenizer, id);
        let end = self.release_content(&mut deltas, false);
        (deltas, end)
    }

    /// Whether `id` is one of the stop ids.
    #[must_use]
    pub fn is_stop_id(&self, id: i64) -> bool {
        self.stop_ids.contains(&id)
    }

    /// The tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// How many generated ids were reasoning (the close tag not counted).
    #[must_use]
    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning.ids.len()
    }

    /// Release whatever is held back, at the end of the generation.
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut deltas = Vec::new();
        self.flush_reasoning(&mut deltas);
        if !self.stopped {
            self.release_content(&mut deltas, true);
        }
        deltas
    }

    fn flush_reasoning(&mut self, deltas: &mut Vec<Delta>) {
        let text = &self.reasoning.text;
        if text.len() > self.reasoning_sent && text.is_char_boundary(self.reasoning_sent) {
            deltas.push(Delta {
                part: Part::Reasoning,
                text: text[self.reasoning_sent..].to_owned(),
            });
            self.reasoning_sent = text.len();
        }
    }

    fn release_content(&mut self, deltas: &mut Vec<Delta>, last: bool) -> TextEnd {
        let text = &self.content.text;
        if !text.is_char_boundary(self.content_sent) {
            return TextEnd::Open;
        }
        // A stop string may start in the held-back tail of what was sent before.
        let search_from = floor_boundary(text, self.content_sent.saturating_sub(self.holdback));
        let found = self
            .stop_strings
            .iter()
            .filter_map(|stop| {
                text[search_from..]
                    .find(stop.as_str())
                    .map(|at| search_from + at)
            })
            .min();
        let (until, end) = match found {
            Some(at) => (at.max(self.content_sent), TextEnd::StopString),
            None if last => (text.len(), TextEnd::Open),
            None => (
                floor_boundary(text, text.len().saturating_sub(self.holdback))
                    .max(self.content_sent),
                TextEnd::Open,
            ),
        };
        if until > self.content_sent {
            deltas.push(Delta {
                part: Part::Content,
                text: text[self.content_sent..until].to_owned(),
            });
            self.content_sent = until;
        }
        if end == TextEnd::StopString {
            self.stopped = true;
        }
        end
    }
}

/// The largest char boundary at or below `at`.
fn floor_boundary(text: &str, at: usize) -> usize {
    let mut at = at.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

#[cfg(test)]
mod tests {
    use super::floor_boundary;

    #[test]
    fn floor_boundary_steps_back_inside_a_character() {
        let text = "aü";
        assert_eq!(floor_boundary(text, 2), 1);
        assert_eq!(floor_boundary(text, 3), 3);
        assert_eq!(floor_boundary(text, 9), 3);
    }
}
