//! `mtplx.reasoning_effort.resolve_qwen4_reasoning_effort`: Qwen4's
//! `{off, low, high, xhigh}` effort ladder.

use crate::{Error, Result};

/// Qwen4's default effort.
pub const DEFAULT_EFFORT: &str = "high";

const LEVELS: [&str; 4] = ["off", "low", "high", "xhigh"];
const OFF_ALIASES: [&str; 4] = ["off", "none", "disable", "disabled"];

/// A resolved effort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Effort {
    /// One of `off`, `low`, `high`, `xhigh`.
    pub level: &'static str,
    /// What the request asked for, when it was mapped to another level.
    pub mapped_from: Option<String>,
    /// Why it was mapped.
    pub note: Option<String>,
}

impl Effort {
    /// Whether the model thinks before answering.
    #[must_use]
    pub fn thinking(&self) -> bool {
        self.level != "off"
    }

    /// The system preamble line naming the effort.
    #[must_use]
    pub fn system_directive(&self) -> String {
        format!("Reasoning effort is set to {}.", self.level)
    }
}

fn level(name: &str) -> Option<&'static str> {
    LEVELS.into_iter().find(|l| *l == name)
}

/// Resolve `reasoning_effort` and `enable_thinking` as the Python runtime does
/// (not strict: conflicts resolve with a note).
///
/// # Errors
///
/// Fails for an effort outside the ladder and its aliases.
pub fn resolve_effort(
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
) -> Result<Effort> {
    let default = DEFAULT_EFFORT;
    let raw = reasoning_effort
        .map(|e| e.trim().to_lowercase())
        .filter(|e| !e.is_empty() && e != "auto");
    let mut mapped_from = None;
    let mut notes = Vec::new();
    let mut effort = match raw.as_deref() {
        None => {
            if enable_thinking == Some(false) {
                "off"
            } else {
                default
            }
        }
        Some(name) => {
            if let Some(found) = level(name) {
                found
            } else if name == "medium" {
                mapped_from = Some("medium".to_owned());
                notes.push(
                    "Qwen4 reasoning_effort ladder is {xhigh, high, low, off}; \
                     mapped requested 'medium' to 'high'."
                        .to_owned(),
                );
                "high"
            } else if OFF_ALIASES.contains(&name) {
                mapped_from = Some(name.to_owned());
                notes.push(format!(
                    "Mapped requested reasoning_effort '{name}' to 'off'."
                ));
                "off"
            } else if name == "minimal" {
                mapped_from = Some("minimal".to_owned());
                notes.push("Mapped requested reasoning_effort 'minimal' to 'low'.".to_owned());
                "low"
            } else if name == "max" {
                mapped_from = Some("max".to_owned());
                notes.push("Mapped requested reasoning_effort 'max' to 'xhigh'.".to_owned());
                "xhigh"
            } else {
                return Err(Error::Request(format!(
                    "Unsupported Qwen4 reasoning_effort {name:?}; expected one of off, low, high, \
                     xhigh (or 'auto'/'medium')."
                )));
            }
        }
    };
    if enable_thinking == Some(false) && effort != "off" {
        notes.push(format!(
            "Conflicting enable_thinking=False with reasoning_effort={raw:?}; resolved to \
             reasoning_effort='off'."
        ));
        mapped_from = mapped_from.or(raw.clone());
        effort = "off";
    } else if enable_thinking == Some(true) && effort == "off" {
        notes.push(format!(
            "Conflicting enable_thinking=True with reasoning_effort={raw:?}; resolved to \
             reasoning_effort='{default}'."
        ));
        mapped_from = mapped_from.or(raw);
        effort = default;
    }
    Ok(Effort {
        level: effort,
        mapped_from,
        note: (!notes.is_empty()).then(|| notes.join(" ")),
    })
}

#[cfg(test)]
mod tests {
    use super::resolve_effort;

    #[test]
    fn ladder_and_aliases() {
        let level = |e: Option<&str>, t: Option<bool>| resolve_effort(e, t).map(|r| r.level).ok();
        assert_eq!(level(None, None), Some("high"));
        assert_eq!(level(None, Some(false)), Some("off"));
        assert_eq!(level(Some("medium"), None), Some("high"));
        assert_eq!(level(Some("minimal"), None), Some("low"));
        assert_eq!(level(Some("max"), None), Some("xhigh"));
        assert_eq!(level(Some("disabled"), None), Some("off"));
        assert_eq!(level(Some("low"), Some(false)), Some("off"));
        assert_eq!(level(Some("off"), Some(true)), Some("high"));
        assert_eq!(level(Some("AUTO"), None), Some("high"));
        assert_eq!(level(Some("extreme"), None), None);
    }
}
