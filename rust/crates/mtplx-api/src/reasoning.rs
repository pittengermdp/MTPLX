//! The parts of the non-stream reasoning split that `mtplx-pack` does not
//! hold: the thinking-off strip (`strip_qwen_style_reasoning_from_content`),
//! the chat-template sentinel strip of `openai.py`, and Python's `strip()`.
//! The thinking-on split is `mtplx_pack::split_reasoning`
//! (`split_qwen4_reasoning_text`).

use std::sync::LazyLock;

use regex::Regex;

/// The tag names Qwen-style reasoning parsers treat as thinking tags.
const TAG_NAMES: &str = "think|thinks|thinking|thought|thoughts|reason|reasoning";

fn compile(pattern: &str) -> Regex {
    Regex::new(pattern).expect("a fixed pattern compiles")
}

/// `QWEN_STYLE_REASONING_CLOSE_RE`.
static CLOSE: LazyLock<Regex> =
    LazyLock::new(|| compile(&format!(r"(?i)</\s*(?:{TAG_NAMES})\b[^>\n]*>")));
/// `QWEN_STYLE_REASONING_CONTROL_RE`.
static CONTROL: LazyLock<Regex> =
    LazyLock::new(|| compile(&format!(r"(?i)</?\s*(?:{TAG_NAMES})\b[^>\n]*>")));
/// `QWEN_STYLE_REASONING_BLOCK_RE` (`re.DOTALL`, lazy body).
static BLOCK: LazyLock<Regex> = LazyLock::new(|| {
    compile(&format!(
        r"(?is)<\s*(?:{TAG_NAMES})\b[^>\n]*>.*?</\s*(?:{TAG_NAMES})\b[^>\n]*>"
    ))
});
/// `CHAT_TEMPLATE_SENTINEL_RE`.
static SENTINELS: LazyLock<Regex> = LazyLock::new(|| {
    compile(
        r"(?i)<\|im_start\|>\s*(?:system|user|assistant|tool)?\s*|<\|im_end\|>|<\|third_empty\|>",
    )
});

/// Whether Python's `str.isspace` holds for `c`: Unicode white space plus
/// the four information separators U+001C to U+001F.
const fn py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Python's `str.strip()`.
#[must_use]
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(py_space)
}

/// `strip_qwen_style_reasoning_control_markup`: every thinking tag removed.
#[must_use]
pub fn strip_control_markup(text: &str) -> String {
    CONTROL.replace_all(text, "").into_owned()
}

/// `_strip_generated_chat_template_sentinels`: `<|im_start|>role`,
/// `<|im_end|>` and `<|third_empty|>` removed.
#[must_use]
pub fn strip_template_sentinels(text: &str) -> String {
    SENTINELS.replace_all(text, "").into_owned()
}

/// `strip_qwen_style_reasoning_from_content`, the visible text when thinking
/// is off: whole thinking blocks removed; when a close tag remains and text
/// follows the last one, only that text; then the remaining tags removed and
/// the result stripped.
#[must_use]
pub fn strip_reasoning_from_content(text: &str) -> String {
    let cleaned = BLOCK.replace_all(text, "").into_owned();
    let after_last_close = CLOSE
        .find_iter(&cleaned)
        .last()
        .map(|close| cleaned[close.end()..].to_owned());
    let cleaned = match after_last_close {
        Some(after) if !py_strip(&after).is_empty() => after,
        _ => cleaned,
    };
    py_strip(&strip_control_markup(&cleaned)).to_owned()
}

#[cfg(test)]
mod tests {
    use super::{py_strip, strip_reasoning_from_content, strip_template_sentinels};

    #[test]
    fn thinking_off_keeps_the_text_after_the_last_close() {
        // Measured on Python's strip_qwen_style_reasoning_from_content.
        assert_eq!(strip_reasoning_from_content("hidden</think>shown"), "shown");
        assert_eq!(
            strip_reasoning_from_content("<think>a</think> b </think>  "),
            "b"
        );
        assert_eq!(strip_reasoning_from_content(" plain "), "plain");
    }

    #[test]
    fn sentinels_and_python_whitespace() {
        assert_eq!(
            strip_template_sentinels("hi<|im_end|>\n<|im_start|>assistant\nyo"),
            "hi\nyo"
        );
        assert_eq!(py_strip("\u{1c}\u{a0} x \u{2003}"), "x");
    }
}
