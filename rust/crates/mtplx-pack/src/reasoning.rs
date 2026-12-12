//! `mtplx.reasoning_codecs.split_qwen4_reasoning_text` with thinking on:
//! compact `<think>…</think>content` text split into its two parts.

use std::sync::LazyLock;

use regex::Regex;

const TAG_NAMES: &str = "think|thinks|thinking|thought|thoughts|reason|reasoning";

static OPEN: LazyLock<Regex> =
    LazyLock::new(|| compile(&format!(r"(?i)<\s*(?:{TAG_NAMES})\b[^>\n]*>")));
static CLOSE_OR_TOOL: LazyLock<Regex> = LazyLock::new(|| {
    compile(&format!(
        r"(?i)(?P<close></\s*(?:{TAG_NAMES})\b[^>\n]*>)|(?P<tool><\s*tool_call\b[^>]*>)"
    ))
});
static CONTROL: LazyLock<Regex> =
    LazyLock::new(|| compile(&format!(r"(?i)</?\s*(?:{TAG_NAMES})\b[^>\n]*>")));

fn compile(pattern: &str) -> Regex {
    // The patterns are constants; a failure is a bug caught by the tests.
    Regex::new(pattern).unwrap_or_else(|e| panic!("reasoning pattern {pattern:?}: {e}"))
}

fn strip_control(text: &str) -> String {
    CONTROL.replace_all(text, "").into_owned()
}

/// The two parts of an assistant message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningParts {
    /// The thought, trimmed.
    pub reasoning: String,
    /// The visible answer, trimmed.
    pub content: String,
}

/// Split `text` with thinking enabled and no prefilled open tag.
#[must_use]
pub fn split_reasoning(text: &str) -> ReasoningParts {
    let mut reasoning = Vec::new();
    let mut content = Vec::new();
    let mut pos = 0;
    // A close tag before any open tag means the open was prefilled.
    let mut inside = match (CLOSE_OR_TOOL.captures(text), OPEN.find(text)) {
        (Some(caps), open) => {
            let start = caps.get(0).map_or(usize::MAX, |m| m.start());
            caps.name("close").is_some() && open.is_none_or(|o| start < o.start())
        }
        (None, _) => false,
    };
    while pos < text.len() {
        if inside {
            let Some(caps) = CLOSE_OR_TOOL.captures_at(text, pos) else {
                reasoning.push(strip_control(&text[pos..]));
                break;
            };
            let whole = caps.get(0).map_or(pos..text.len(), |m| m.range());
            reasoning.push(strip_control(&text[pos..whole.start]));
            // An implicit close on <tool_call> keeps the tag in the content.
            pos = if caps.name("tool").is_some() {
                whole.start
            } else {
                whole.end
            };
            inside = false;
            continue;
        }
        let Some(open) = OPEN.find_at(text, pos) else {
            content.push(strip_control(&text[pos..]));
            break;
        };
        content.push(strip_control(&text[pos..open.start()]));
        pos = open.end();
        inside = true;
    }
    let reasoning: Vec<&str> = reasoning
        .iter()
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();
    ReasoningParts {
        reasoning: reasoning.join("\n").trim().to_owned(),
        content: content.concat().trim().to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::split_reasoning;

    #[test]
    fn splits_compact_think() {
        let parts = split_reasoning("<think>17 * 23 = 391.</think>17 × 23 = 391.");
        assert_eq!(parts.reasoning, "17 * 23 = 391.");
        assert_eq!(parts.content, "17 × 23 = 391.");
    }

    #[test]
    fn prefilled_open_and_tool_call() {
        let parts = split_reasoning("plan it</think>ok");
        assert_eq!(
            (parts.reasoning.as_str(), parts.content.as_str()),
            ("plan it", "ok")
        );
        let parts = split_reasoning("<think>call it<tool_call>{}</tool_call>");
        assert_eq!(parts.reasoning, "call it");
        assert_eq!(parts.content, "<tool_call>{}</tool_call>");
    }
}
