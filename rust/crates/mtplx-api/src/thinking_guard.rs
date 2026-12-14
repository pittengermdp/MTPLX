//! The thinking-budget guard, ported from Python's `mtplx/thinking_guard.py`.
//!
//! A per-request cap on reasoning tokens. The guard counts the committed
//! completion tokens inside `<think>`. Once the count reaches the budget, it
//! forces a bridge text and `</think>`, one position at a time. After that
//! close it bans `<think>` for a window of positions (never inside a
//! `<tool_call>` payload), then goes dormant. Below the budget it asks for
//! nothing, so decode stays bit-exact.
//!
//! A force or a ban is a sparse overlay: a value subtracted from one id's raw
//! logit before temperature, top-k and top-p ([`FORCE_BOOST`] boosts,
//! [`REENTRY_BAN`] bans), as Python's `penalty_overlay`.
//!
//! Python quirks this port keeps, on purpose:
//! - the forced `</think>` counts in `natural_closes`;
//! - a dormant guard never closes a later `<think>` again, whatever Python's
//!   module docstring says (`tests/test_thinking_guard.py` asserts it);
//! - `think_tokens` counts across reopened blocks, bridge tokens included;
//! - `reentry_banned_positions` counts the calls that returned a ban.
//!
//! Nothing here reads the process environment or a tokenizer: both come in as
//! functions, so every case is a plain unit test.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

/// The overlay value that forces an id: subtracted from its raw logit, so it
/// beats every finite logit.
pub const FORCE_BOOST: f32 = -1.0e4;

/// The overlay value that bans an id.
pub const REENTRY_BAN: f32 = 1.0e4;

/// The budget a config falls back to, in think tokens.
pub const DEFAULT_BUDGET_TOKENS: usize = 3072;

/// The text forced before `</think>` unless `MTPLX_THINKING_BRIDGE` names
/// another.
pub const DEFAULT_BRIDGE: &str = "\n\nI have enough analysis — deciding now and acting.\n";

/// The values `MTPLX_THINKING_BUDGET` and `MTPLX_THINKING_NOVELTY_CLOSE` read
/// as off. "none" is not one of them: Python's config path ignores it.
const DISABLED_VALUES: [&str; 4] = ["0", "false", "off", "no"];

/// A function that encodes text without special tokens, `None` when the
/// tokenizer fails.
pub type Encode<'a> = &'a dyn Fn(&str) -> Option<Vec<i64>>;

/// A function that reads one environment variable.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// Python's `ThinkingGuardConfig`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardConfig {
    /// Whether the guard runs at all.
    pub enabled: bool,
    /// The single id of `<think>`.
    pub think_open_token: Option<i64>,
    /// The single id of `</think>`.
    pub think_close_token: Option<i64>,
    /// The request's cumulative think-token budget; 0 turns the budget lane
    /// off.
    pub budget_tokens: usize,
    /// The bridge's ids then `</think>`, forced one per position.
    pub forced_close_ids: Vec<i64>,
    /// Whether generation starts inside an open `<think>`.
    pub starts_in_think: bool,
    /// Committed tokens after the forced close during which `<think>` is
    /// banned.
    pub reentry_ban_tokens: usize,
    /// The single id of `<tool_call>`: no ban inside a tool-call payload.
    pub mask_open_token: Option<i64>,
    /// The single id of `</tool_call>`.
    pub mask_close_token: Option<i64>,
    /// Whether the opt-in novelty close runs.
    pub novelty_close: bool,
    /// The novelty close's shingle length.
    pub novelty_ngram: usize,
    /// How often one shingle must recur to close.
    pub novelty_occurrences: usize,
    /// How many trailing think tokens the novelty close looks at.
    pub novelty_window: usize,
    /// Think tokens before the novelty close first looks.
    pub novelty_min_tokens: usize,
    /// Think tokens between two novelty scans.
    pub novelty_scan_interval: usize,
}

impl Default for GuardConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            think_open_token: None,
            think_close_token: None,
            budget_tokens: DEFAULT_BUDGET_TOKENS,
            forced_close_ids: Vec::new(),
            starts_in_think: false,
            reentry_ban_tokens: 64,
            mask_open_token: None,
            mask_close_token: None,
            novelty_close: false,
            novelty_ngram: 24,
            novelty_occurrences: 3,
            novelty_window: 4096,
            novelty_min_tokens: 1024,
            novelty_scan_interval: 64,
        }
    }
}

/// Python's `_env_int`: the variable as an integer, or `default` when it is
/// unset, blank or not an integer.
fn env_int(env: Env<'_>, name: &str, default: i64) -> i64 {
    env(name)
        .and_then(|raw| raw.trim().parse::<i64>().ok())
        .unwrap_or(default)
}

/// `env_int` floored at `floor`, as a count.
fn env_count(env: Env<'_>, name: &str, default: i64, floor: i64) -> usize {
    usize::try_from(env_int(env, name, default).max(floor)).unwrap_or(usize::MAX)
}

/// The id `text` encodes to when it is exactly one token.
fn single_id(encode: Encode<'_>, text: &str) -> Option<i64> {
    match encode(text)?.as_slice() {
        [id] => Some(*id),
        _ => None,
    }
}

/// Two single-token marker ids, when both exist and differ.
fn marker_pair(encode: Encode<'_>, open: &str, close: &str) -> Option<(i64, i64)> {
    let open = single_id(encode, open)?;
    let close = single_id(encode, close)?;
    (open != close).then_some((open, close))
}

/// Python's `think_marker_ids`: the single ids of `<think>` and `</think>`.
#[must_use]
pub fn think_marker_ids(encode: Encode<'_>) -> Option<(i64, i64)> {
    marker_pair(encode, "<think>", "</think>")
}

/// Python's `tool_call_marker_ids` (`mtplx/loop_guard.py`): the single ids of
/// `<tool_call>` and `</tool_call>`.
#[must_use]
pub fn tool_call_marker_ids(encode: Encode<'_>) -> Option<(i64, i64)> {
    marker_pair(encode, "<tool_call>", "</tool_call>")
}

impl GuardConfig {
    /// Python's `thinking_guard_config_from_env`. `enabled` and
    /// `budget_tokens` are the caller's resolved policy.
    /// `MTPLX_THINKING_BUDGET` overrides them ("0", "false", "off" or "no"
    /// switches the guard off, an integer replaces the budget, anything else
    /// is ignored). `MTPLX_THINKING_NOVELTY_CLOSE` switches the novelty
    /// close. A tokenizer without single-token think markers gives a
    /// disabled config.
    #[must_use]
    pub fn from_env(
        mut enabled: bool,
        mut budget_tokens: i64,
        starts_in_think: bool,
        mut novelty_close: bool,
        encode: Encode<'_>,
        env: Env<'_>,
    ) -> Self {
        if let Some(raw) = env("MTPLX_THINKING_BUDGET") {
            let lowered = raw.trim().to_lowercase();
            if DISABLED_VALUES.contains(&lowered.as_str()) {
                enabled = false;
            } else if !lowered.is_empty()
                && let Ok(budget) = lowered.parse::<i64>()
            {
                budget_tokens = budget;
                enabled = budget > 0;
            }
        }
        let novelty = env("MTPLX_THINKING_NOVELTY_CLOSE")
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        if !novelty.is_empty() {
            novelty_close = !DISABLED_VALUES.contains(&novelty.as_str());
        }
        let Some(budget) = usize::try_from(budget_tokens).ok().filter(|_| enabled) else {
            return Self::default();
        };
        if budget == 0 {
            return Self::default();
        }
        let Some((open, close)) = think_marker_ids(encode) else {
            return Self::default();
        };
        let bridge = env("MTPLX_THINKING_BRIDGE").unwrap_or_else(|| DEFAULT_BRIDGE.to_owned());
        let mut forced = if bridge.is_empty() {
            Vec::new()
        } else {
            encode(&bridge).unwrap_or_default()
        };
        forced.push(close);
        let mask = tool_call_marker_ids(encode);
        Self {
            enabled: true,
            think_open_token: Some(open),
            think_close_token: Some(close),
            budget_tokens: budget,
            forced_close_ids: forced,
            starts_in_think,
            reentry_ban_tokens: env_count(env, "MTPLX_THINKING_REENTRY_BAN", 64, 0),
            mask_open_token: mask.map(|(open, _)| open),
            mask_close_token: mask.map(|(_, close)| close),
            novelty_close,
            novelty_ngram: env_count(env, "MTPLX_THINKING_NOVELTY_NGRAM", 24, 8),
            novelty_occurrences: env_count(env, "MTPLX_THINKING_NOVELTY_OCCURRENCES", 3, 2),
            novelty_window: env_count(env, "MTPLX_THINKING_NOVELTY_WINDOW", 4096, 512),
            novelty_min_tokens: env_count(env, "MTPLX_THINKING_NOVELTY_MIN_TOKENS", 1024, 256),
            novelty_scan_interval: env_count(env, "MTPLX_THINKING_NOVELTY_SCAN_INTERVAL", 64, 16),
        }
    }
}

/// Why the guard engaged its forced close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engaged {
    /// The think tokens reached the budget.
    Budget,
    /// The trailing think tokens recur.
    Novelty,
}

impl Engaged {
    /// The summary's spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Budget => "budget",
            Self::Novelty => "novelty",
        }
    }
}

/// A change of state [`ThinkingGuard::observe`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transition {
    /// The budget lane engaged the forced close.
    BudgetCloseEngaged,
    /// The novelty lane engaged the forced close.
    NoveltyCloseEngaged,
    /// The forced sequence is committed; the ban window starts.
    Closed,
    /// The ban window ended; the guard does nothing more.
    Dormant,
}

impl Transition {
    /// Python's marker string.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BudgetCloseEngaged => "budget_close_engaged",
            Self::NoveltyCloseEngaged => "novelty_close_engaged",
            Self::Closed => "closed",
            Self::Dormant => "dormant",
        }
    }
}

/// Python's `_State`: what the committed completion tokens say.
#[derive(Debug, Clone, Default)]
struct State {
    count: usize,
    in_think: bool,
    in_tool_span: bool,
    think_tokens: usize,
    think_block_tokens: Vec<i64>,
    natural_closes: usize,
    reopens: usize,
}

impl State {
    /// A state before any token.
    fn new(config: &GuardConfig) -> Self {
        Self {
            in_think: config.starts_in_think,
            ..Self::default()
        }
    }

    /// Python's `_consume`: take `tokens[start..end]`.
    fn consume(&mut self, config: &GuardConfig, tokens: &[i64], start: usize, end: usize) {
        for (index, &token) in tokens.iter().enumerate().take(end).skip(start) {
            if Some(token) == config.think_open_token && !self.in_tool_span {
                if self.count > 0 && !self.in_think {
                    self.reopens += 1;
                }
                self.in_think = true;
            } else if Some(token) == config.think_close_token && !self.in_tool_span {
                if self.in_think {
                    self.natural_closes += 1;
                }
                self.in_think = false;
            } else if self.in_think {
                self.think_tokens += 1;
                self.think_block_tokens.push(token);
            }
            if Some(token) == config.mask_open_token {
                self.in_tool_span = true;
            } else if Some(token) == config.mask_close_token {
                self.in_tool_span = false;
            }
            self.count = index + 1;
        }
    }
}

/// Python's `ThinkingGuard`: one per request.
#[derive(Debug, Clone)]
pub struct ThinkingGuard {
    config: GuardConfig,
    state: State,
    engaged: Option<Engaged>,
    engaged_at: usize,
    forced_done: bool,
    closed_at: Option<usize>,
    dormant: bool,
    forced_emitted: usize,
    reentry_banned_positions: usize,
    last_novelty_scan: Option<usize>,
}

impl ThinkingGuard {
    /// A guard before any token.
    #[must_use]
    pub fn new(config: GuardConfig) -> Self {
        Self {
            state: State::new(&config),
            config,
            engaged: None,
            engaged_at: 0,
            forced_done: false,
            closed_at: None,
            dormant: false,
            forced_emitted: 0,
            reentry_banned_positions: 0,
            last_novelty_scan: None,
        }
    }

    /// The guard's config.
    #[must_use]
    pub fn config(&self) -> &GuardConfig {
        &self.config
    }

    /// How many completion tokens it has observed.
    #[must_use]
    pub fn observed(&self) -> usize {
        self.state.count
    }

    /// Python's `observe`: advance to the committed completion `tokens`. A
    /// shorter list than last time is replayed from the start.
    pub fn observe(&mut self, tokens: &[i64]) -> Option<Transition> {
        if !self.config.enabled || self.dormant {
            return None;
        }
        let count = tokens.len();
        if count < self.state.count {
            let mut state = State::new(&self.config);
            state.consume(&self.config, tokens, 0, count);
            self.state = state;
        } else if count > self.state.count {
            let start = self.state.count;
            self.state.consume(&self.config, tokens, start, count);
        }

        let forced = self.config.forced_close_ids.len();
        if self.engaged.is_some() && !self.forced_done {
            let done = count.saturating_sub(self.engaged_at);
            self.forced_emitted = done.min(forced);
            if self.forced_emitted >= forced {
                self.forced_done = true;
                self.closed_at = Some(count);
                return Some(Transition::Closed);
            }
            return None;
        }
        if self.forced_done {
            let window_over = self.closed_at.is_some_and(|closed| {
                count
                    .checked_sub(closed)
                    .is_some_and(|since| since >= self.config.reentry_ban_tokens)
            });
            if window_over && !self.state.in_think {
                self.dormant = true;
                return Some(Transition::Dormant);
            }
            if self.state.in_think {
                self.engaged = Some(Engaged::Budget);
                self.engaged_at = count;
                self.forced_done = false;
                self.forced_emitted = 0;
                return Some(Transition::BudgetCloseEngaged);
            }
            return None;
        }
        if !self.state.in_think {
            return None;
        }
        let think = self.state.think_tokens;
        if self.config.budget_tokens > 0 && think >= self.config.budget_tokens {
            self.engaged = Some(Engaged::Budget);
            self.engaged_at = count;
            return Some(Transition::BudgetCloseEngaged);
        }
        let scan_due = self
            .last_novelty_scan
            .is_none_or(|last| think.saturating_sub(last) >= self.config.novelty_scan_interval);
        if self.config.novelty_close && think >= self.config.novelty_min_tokens && scan_due {
            self.last_novelty_scan = Some(think);
            if self.novelty_recurrence() {
                self.engaged = Some(Engaged::Novelty);
                self.engaged_at = count;
                return Some(Transition::NoveltyCloseEngaged);
            }
        }
        None
    }

    /// Python's `_novelty_recurrence`: whether some shingle of the trailing
    /// think tokens occurs at least `novelty_occurrences` times.
    fn novelty_recurrence(&self) -> bool {
        let tokens = &self.state.think_block_tokens;
        // Python's `tokens[-window:]`, where a window of 0 keeps them all.
        let start = match self.config.novelty_window {
            0 => 0,
            window => tokens.len().saturating_sub(window),
        };
        let window = &tokens[start..];
        let ngram = self.config.novelty_ngram;
        let occurrences = self.config.novelty_occurrences;
        if ngram == 0 || window.len() < ngram.saturating_mul(occurrences) {
            return false;
        }
        let mut counts: HashMap<&[i64], usize> = HashMap::new();
        for shingle in window.windows(ngram) {
            let seen = counts.entry(shingle).or_insert(0);
            *seen += 1;
            if *seen >= occurrences {
                return true;
            }
        }
        false
    }

    /// Python's `steering_active`: whether an overlay may be asked for.
    #[must_use]
    pub fn steering_active(&self) -> bool {
        self.config.enabled && !self.dormant && (self.engaged.is_some() || self.forced_done)
    }

    /// Python's `overlay_for`: the overlay `(id, value)` for the position
    /// right after `working`, `None` for no overlay.
    pub fn overlay_for(&mut self, working: &[i64]) -> Option<(i64, f32)> {
        if !self.config.enabled || self.dormant {
            return None;
        }
        if self.engaged.is_some() && !self.forced_done {
            let index = working.len().checked_sub(self.engaged_at)?;
            return match self.config.forced_close_ids.get(index) {
                Some(&id) => Some((id, FORCE_BOOST)),
                None => self.ban_overlay(working),
            };
        }
        if self.forced_done {
            return self.ban_overlay(working);
        }
        None
    }

    /// Python's `_ban_overlay`: ban `<think>`, except inside a tool-call
    /// payload.
    fn ban_overlay(&mut self, working: &[i64]) -> Option<(i64, f32)> {
        let open = self.config.think_open_token?;
        if self.config.reentry_ban_tokens == 0 {
            return None;
        }
        if let (Some(mask_open), Some(mask_close)) =
            (self.config.mask_open_token, self.config.mask_close_token)
        {
            let mut in_span = self.state.in_tool_span;
            for &token in working.get(self.state.count..).unwrap_or_default() {
                if token == mask_open {
                    in_span = true;
                } else if token == mask_close {
                    in_span = false;
                }
            }
            if in_span {
                return None;
            }
        }
        self.reentry_banned_positions += 1;
        Some((open, REENTRY_BAN))
    }

    /// How many positions from the last observed count on cannot need an
    /// overlay, at least 1; `usize::MAX` when none ever will. Valid while
    /// [`steering_active`](Self::steering_active) is false: `think_tokens`
    /// grows by at most one per token, so no observe before the next
    /// threshold (the budget or the next novelty scan) can engage.
    #[must_use]
    pub fn quiet_for(&self) -> usize {
        if !self.config.enabled || self.dormant {
            return usize::MAX;
        }
        let mut next = if self.config.budget_tokens > 0 {
            self.config.budget_tokens
        } else {
            usize::MAX
        };
        if self.config.novelty_close {
            let first = self.config.novelty_min_tokens;
            let scan = self.last_novelty_scan.map_or(first, |last| {
                first.max(last.saturating_add(self.config.novelty_scan_interval))
            });
            next = next.min(scan);
        }
        if next == usize::MAX {
            return usize::MAX;
        }
        next.saturating_sub(self.state.think_tokens).max(1)
    }

    /// Python's `summary`, in Python's key order.
    #[must_use]
    pub fn summary(&self) -> Map<String, Value> {
        let mut out = Map::new();
        out.insert("enabled".to_owned(), json!(self.config.enabled));
        out.insert("budget_tokens".to_owned(), json!(self.config.budget_tokens));
        out.insert("think_tokens".to_owned(), json!(self.state.think_tokens));
        out.insert(
            "engaged".to_owned(),
            json!(self.engaged.map(Engaged::as_str)),
        );
        out.insert("forced_emitted".to_owned(), json!(self.forced_emitted));
        out.insert("closed_at".to_owned(), json!(self.closed_at));
        out.insert("dormant".to_owned(), json!(self.dormant));
        out.insert(
            "natural_closes".to_owned(),
            json!(self.state.natural_closes),
        );
        out.insert("reopens".to_owned(), json!(self.state.reopens));
        out.insert("novelty_close".to_owned(), json!(self.config.novelty_close));
        out.insert(
            "reentry_banned_positions".to_owned(),
            json!(self.reentry_banned_positions),
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: i64 = 100;
    const CLOSE: i64 = 101;
    const TOOL_OPEN: i64 = 102;
    const TOOL_CLOSE: i64 = 103;
    const BRIDGE: [i64; 3] = [7, 8, 9];

    /// Python's `_FakeTokenizer`: the markers are single ids, any prose
    /// encodes to the bridge stand-in.
    const FAKE_ENCODE: fn(&str) -> Option<Vec<i64>> = |text| {
        Some(match text {
            "<think>" => vec![OPEN],
            "</think>" => vec![CLOSE],
            "<tool_call>" => vec![TOOL_OPEN],
            "</tool_call>" => vec![TOOL_CLOSE],
            _ => BRIDGE.to_vec(),
        })
    };

    fn no_env(_: &str) -> Option<String> {
        None
    }

    /// Python's test `_config`.
    fn config() -> GuardConfig {
        GuardConfig {
            enabled: true,
            think_open_token: Some(OPEN),
            think_close_token: Some(CLOSE),
            budget_tokens: 8,
            forced_close_ids: vec![7, 8, 9, CLOSE],
            starts_in_think: false,
            reentry_ban_tokens: 4,
            mask_open_token: Some(TOOL_OPEN),
            mask_close_token: Some(TOOL_CLOSE),
            ..GuardConfig::default()
        }
    }

    /// Python's `_drive`: commit one token at a time, taking a forced id
    /// when the overlay boosts one.
    fn drive(guard: &mut ThinkingGuard, tokens: &[i64]) -> Vec<Transition> {
        let mut committed = Vec::new();
        let mut transitions = Vec::new();
        let mut queue = tokens.iter().copied();
        loop {
            let forced = guard
                .overlay_for(&committed)
                .filter(|&(_, value)| value < 0.0)
                .map(|(id, _)| id);
            let Some(token) = forced.or_else(|| queue.next()) else {
                break;
            };
            committed.push(token);
            transitions.extend(guard.observe(&committed));
        }
        transitions
    }

    /// Commit the forced sequence one token at a time.
    fn force_close(guard: &mut ThinkingGuard, committed: &mut Vec<i64>) {
        for expected in [7, 8, 9, CLOSE] {
            assert_eq!(guard.overlay_for(committed), Some((expected, FORCE_BOOST)));
            committed.push(expected);
            guard.observe(committed);
        }
    }

    #[test]
    fn a_disabled_guard_never_steers() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            enabled: false,
            ..config()
        });
        assert_eq!(guard.observe(&[OPEN, 1, 2, 3]), None);
        assert_eq!(guard.overlay_for(&[OPEN, 1, 2, 3]), None);
        assert!(!guard.steering_active());
    }

    #[test]
    fn below_the_budget_it_is_inert() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 100,
            ..config()
        });
        let tokens: Vec<i64> = std::iter::once(OPEN).chain(1..50).collect();
        for end in 1..=tokens.len() {
            assert_eq!(guard.observe(&tokens[..end]), None);
            assert_eq!(guard.overlay_for(&tokens[..end]), None);
        }
        assert!(!guard.steering_active());
        assert_eq!(guard.summary()["think_tokens"], 49);
    }

    #[test]
    fn the_budget_forces_the_bridge_the_close_then_dormancy() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 4,
            reentry_ban_tokens: 3,
            ..config()
        });
        let mut committed = vec![OPEN, 1, 2, 3, 4];
        assert_eq!(
            guard.observe(&committed),
            Some(Transition::BudgetCloseEngaged)
        );
        assert!(guard.steering_active());
        force_close(&mut guard, &mut committed);
        assert_eq!(guard.summary()["closed_at"], json!(committed.len()));
        assert_eq!(guard.overlay_for(&committed), Some((OPEN, REENTRY_BAN)));
        committed.extend([11, 12, 13]);
        assert_eq!(guard.observe(&committed), Some(Transition::Dormant));
        assert!(!guard.steering_active());
        assert_eq!(guard.overlay_for(&committed), None);
    }

    #[test]
    fn a_prompt_that_opens_think_counts_from_the_first_token() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 3,
            starts_in_think: true,
            ..config()
        });
        assert_eq!(guard.observe(&[1, 2]), None);
        assert_eq!(
            guard.observe(&[1, 2, 3]),
            Some(Transition::BudgetCloseEngaged)
        );
    }

    #[test]
    fn a_natural_close_below_the_budget_never_fires() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 5,
            ..config()
        });
        let tokens: Vec<i64> = [OPEN, 1, 2, CLOSE].into_iter().chain(10..40).collect();
        assert!(drive(&mut guard, &tokens).is_empty());
        assert_eq!(guard.summary()["natural_closes"], 1);
        assert!(!guard.steering_active());
    }

    #[test]
    fn a_dormant_guard_stays_dormant_after_a_reopen() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 2,
            reentry_ban_tokens: 2,
            ..config()
        });
        let mut committed = vec![OPEN, 1, 2];
        assert_eq!(
            guard.observe(&committed),
            Some(Transition::BudgetCloseEngaged)
        );
        for token in [7, 8, 9, CLOSE] {
            committed.push(token);
            guard.observe(&committed);
        }
        committed.extend([21, 22]);
        assert_eq!(guard.observe(&committed), Some(Transition::Dormant));
        committed.extend([OPEN, 31, 32, 33]);
        assert_eq!(guard.observe(&committed), None);
    }

    #[test]
    fn a_reopen_inside_the_ban_window_engages_again() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 2,
            reentry_ban_tokens: 50,
            ..config()
        });
        let mut committed = vec![OPEN, 1, 2];
        assert_eq!(
            guard.observe(&committed),
            Some(Transition::BudgetCloseEngaged)
        );
        for token in [7, 8, 9, CLOSE] {
            committed.push(token);
            guard.observe(&committed);
        }
        committed.push(OPEN);
        assert_eq!(
            guard.observe(&committed),
            Some(Transition::BudgetCloseEngaged)
        );
    }

    #[test]
    fn no_ban_inside_a_tool_call_payload() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 2,
            reentry_ban_tokens: 100,
            ..config()
        });
        let mut committed = vec![OPEN, 1, 2];
        guard.observe(&committed);
        force_close(&mut guard, &mut committed);
        assert_eq!(guard.overlay_for(&committed), Some((OPEN, REENTRY_BAN)));
        committed.push(TOOL_OPEN);
        guard.observe(&committed);
        assert_eq!(guard.overlay_for(&committed), None);
        committed.push(TOOL_CLOSE);
        guard.observe(&committed);
        assert_eq!(guard.overlay_for(&committed), Some((OPEN, REENTRY_BAN)));
        // An uncommitted tail that opens a payload suppresses the ban too.
        let mut working = committed.clone();
        working.push(TOOL_OPEN);
        assert_eq!(guard.overlay_for(&working), None);
    }

    #[test]
    fn a_trimmed_completion_is_replayed() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 50,
            ..config()
        });
        let tokens: Vec<i64> = std::iter::once(OPEN).chain(1..20).collect();
        guard.observe(&tokens);
        assert_eq!(guard.summary()["think_tokens"], 19);
        guard.observe(&tokens[..8]);
        assert_eq!(guard.summary()["think_tokens"], 7);
    }

    fn novelty() -> GuardConfig {
        GuardConfig {
            budget_tokens: 100_000,
            novelty_close: true,
            novelty_ngram: 8,
            novelty_occurrences: 3,
            novelty_window: 4096,
            novelty_min_tokens: 64,
            novelty_scan_interval: 16,
            ..config()
        }
    }

    #[test]
    fn the_novelty_close_fires_on_recurring_shingles() {
        let mut guard = ThinkingGuard::new(novelty());
        let mut committed = vec![OPEN];
        let mut fired = None;
        for _ in 0..30 {
            committed.extend(1..=10);
            fired = guard.observe(&committed);
            if fired.is_some() {
                break;
            }
        }
        assert_eq!(fired, Some(Transition::NoveltyCloseEngaged));
        assert_eq!(guard.summary()["engaged"], "novelty");
    }

    #[test]
    fn the_novelty_close_stays_quiet_on_fresh_content() {
        let mut guard = ThinkingGuard::new(novelty());
        let committed: Vec<i64> = std::iter::once(OPEN).chain(1000..1600).collect();
        for end in 2..=committed.len() {
            assert_eq!(guard.observe(&committed[..end]), None);
        }
    }

    #[test]
    fn markers_must_be_single_distinct_ids() {
        assert_eq!(think_marker_ids(&FAKE_ENCODE), Some((OPEN, CLOSE)));
        assert_eq!(
            tool_call_marker_ids(&FAKE_ENCODE),
            Some((TOOL_OPEN, TOOL_CLOSE))
        );
        assert_eq!(think_marker_ids(&|_| Some(vec![1, 2])), None);
        assert_eq!(think_marker_ids(&|_| Some(vec![5])), None);
        assert_eq!(think_marker_ids(&|_| None), None);
    }

    #[test]
    fn the_budget_env_replaces_or_switches_off() {
        let env = |name: &str| (name == "MTPLX_THINKING_BUDGET").then(|| "512".to_owned());
        let config = GuardConfig::from_env(false, 3072, false, false, &FAKE_ENCODE, &env);
        assert!(config.enabled);
        assert_eq!(config.budget_tokens, 512);
        for value in ["off", " OFF ", "0", "false", "no"] {
            let env = |name: &str| (name == "MTPLX_THINKING_BUDGET").then(|| value.to_owned());
            let config = GuardConfig::from_env(true, 3072, false, false, &FAKE_ENCODE, &env);
            assert!(!config.enabled, "{value}");
        }
        // "none", text and blanks are ignored, as in Python's config path.
        for value in ["none", "abc", "  ", "1.5"] {
            let env = |name: &str| (name == "MTPLX_THINKING_BUDGET").then(|| value.to_owned());
            let config = GuardConfig::from_env(true, 3072, false, false, &FAKE_ENCODE, &env);
            assert!(config.enabled, "{value}");
            assert_eq!(config.budget_tokens, 3072, "{value}");
        }
        let env = |name: &str| (name == "MTPLX_THINKING_BUDGET").then(|| "-4".to_owned());
        assert!(!GuardConfig::from_env(true, 3072, false, false, &FAKE_ENCODE, &env).enabled);
        assert!(!GuardConfig::from_env(true, 0, false, false, &FAKE_ENCODE, &no_env).enabled);
        assert!(!GuardConfig::from_env(true, -5, false, false, &FAKE_ENCODE, &no_env).enabled);
    }

    #[test]
    fn the_config_encodes_the_bridge_then_the_close() {
        let config = GuardConfig::from_env(true, 1024, true, false, &FAKE_ENCODE, &no_env);
        assert!(config.enabled);
        assert_eq!(config.forced_close_ids, vec![7, 8, 9, CLOSE]);
        assert!(config.starts_in_think);
        assert_eq!(config.mask_open_token, Some(TOOL_OPEN));
        assert_eq!(config.reentry_ban_tokens, 64);
        assert_eq!(config.novelty_ngram, 24);
        // An empty bridge forces the close alone; floors apply to the knobs.
        let env = |name: &str| match name {
            "MTPLX_THINKING_BRIDGE" => Some(String::new()),
            "MTPLX_THINKING_REENTRY_BAN" => Some("-3".to_owned()),
            "MTPLX_THINKING_NOVELTY_NGRAM" => Some(" 2 ".to_owned()),
            "MTPLX_THINKING_NOVELTY_CLOSE" => Some("yes".to_owned()),
            _ => None,
        };
        let config = GuardConfig::from_env(true, 1024, false, false, &FAKE_ENCODE, &env);
        assert_eq!(config.forced_close_ids, vec![CLOSE]);
        assert_eq!(config.reentry_ban_tokens, 0);
        assert_eq!(config.novelty_ngram, 8);
        assert!(config.novelty_close);
        // A failing bridge encode also forces the close alone.
        let failing = |text: &str| {
            if text.starts_with('<') {
                FAKE_ENCODE(text)
            } else {
                None
            }
        };
        let config = GuardConfig::from_env(true, 1024, false, false, &failing, &no_env);
        assert_eq!(config.forced_close_ids, vec![CLOSE]);
    }

    #[test]
    fn a_tokenizer_without_markers_disables_the_guard() {
        let config =
            GuardConfig::from_env(true, 1024, false, false, &|_| Some(vec![1, 2]), &no_env);
        assert!(!config.enabled);
    }

    /// The spec's worked trace, measured with Python's own class on the AR
    /// cadence: budget 5, ban 4, forced (10, 11, 12, CLOSE), starts in
    /// think, and a natural stream that never closes.
    #[test]
    fn the_ar_trace_matches_python() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            think_open_token: Some(900),
            think_close_token: Some(901),
            budget_tokens: 5,
            forced_close_ids: vec![10, 11, 12, 901],
            starts_in_think: true,
            reentry_ban_tokens: 4,
            mask_open_token: Some(800),
            mask_close_token: Some(801),
            ..config()
        });
        let natural = [1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
        let mut tokens = Vec::new();
        let mut transitions = Vec::new();
        for &token in &natural {
            if let Some(transition) = guard.observe(&tokens) {
                transitions.push((tokens.len(), transition));
            }
            let overlay = guard
                .steering_active()
                .then(|| guard.overlay_for(&tokens))
                .flatten();
            tokens.push(match overlay {
                Some((id, value)) if value < 0.0 => id,
                Some((id, _)) if id == token => 777,
                _ => token,
            });
        }
        guard.observe(&tokens);
        assert_eq!(
            transitions,
            vec![
                (5, Transition::BudgetCloseEngaged),
                (9, Transition::Closed),
                (13, Transition::Dormant),
            ]
        );
        assert_eq!(&tokens[..9], &[1, 2, 3, 4, 5, 10, 11, 12, 901]);
        let summary = Value::Object(guard.summary());
        assert_eq!(
            summary,
            json!({"enabled": true, "budget_tokens": 5, "think_tokens": 8, "engaged": "budget",
                   "forced_emitted": 4, "closed_at": 9, "dormant": true, "natural_closes": 1,
                   "reopens": 0, "novelty_close": false, "reentry_banned_positions": 4})
        );
        let keys: Vec<String> = guard.summary().keys().cloned().collect();
        assert_eq!(keys.first().map(String::as_str), Some("enabled"));
        assert_eq!(
            keys.last().map(String::as_str),
            Some("reentry_banned_positions")
        );
    }

    #[test]
    fn quiet_for_counts_to_the_next_threshold() {
        let mut guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 10,
            starts_in_think: true,
            ..config()
        });
        assert_eq!(guard.quiet_for(), 10);
        guard.observe(&[1, 2, 3]);
        assert_eq!(guard.quiet_for(), 7);
        // Out of think the count stands still but stays a lower bound.
        guard.observe(&[1, 2, 3, CLOSE, 5]);
        assert_eq!(guard.quiet_for(), 7);
        // A novelty scan due earlier than the budget wins.
        let guard = ThinkingGuard::new(GuardConfig {
            starts_in_think: true,
            ..novelty()
        });
        assert_eq!(guard.quiet_for(), 64);
        // A disabled or budget-free guard never needs an overlay.
        let guard = ThinkingGuard::new(GuardConfig {
            budget_tokens: 0,
            ..config()
        });
        assert_eq!(guard.quiet_for(), usize::MAX);
    }

    /// Observing in rounds capped by `quiet_for` gives the transitions and
    /// the summary that per-token observes give: the chunked engine lanes
    /// rest on this.
    #[test]
    fn rounds_capped_by_quiet_for_match_per_token_observes() {
        let streams: [Vec<i64>; 3] = [
            (1..60).collect(),
            [1, 2, CLOSE, 3, OPEN].into_iter().chain(10..80).collect(),
            std::iter::repeat_n([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 20)
                .flatten()
                .collect(),
        ];
        // Each stream engages its own way, so the test is not vacuous: fresh
        // thoughts reach the budget, recurring ones the novelty close.
        let engaged = [
            Transition::BudgetCloseEngaged,
            Transition::BudgetCloseEngaged,
            Transition::NoveltyCloseEngaged,
        ];
        let base = GuardConfig {
            budget_tokens: 45,
            starts_in_think: true,
            novelty_min_tokens: 20,
            ..novelty()
        };
        for (natural, engaged) in streams.iter().zip(engaged) {
            let reference = run(base.clone(), natural, 1);
            assert_eq!(reference.1.first().map(|(_, t)| *t), Some(engaged));
            assert!(
                reference
                    .1
                    .contains(&(reference.1[0].0 + 4, Transition::Closed))
            );
            for chunk in [2, 4, 7] {
                assert_eq!(
                    reference,
                    run(base.clone(), natural, chunk),
                    "chunk {chunk}"
                );
            }
        }
        // Two think tokens short of the budget, a round may take two positions.
        let mut guard = ThinkingGuard::new(base);
        guard.observe(&(1..44).collect::<Vec<i64>>());
        assert_eq!(guard.quiet_for(), 2);
    }

    /// What a run committed, the transitions with their counts, and the
    /// final summary.
    type Outcome = (Vec<i64>, Vec<(usize, Transition)>, Map<String, Value>);

    /// Commit `natural` in rounds of at most `chunk` positions, each capped
    /// by the guard's answer, forcing and banning one position at a time as
    /// the engine would.
    fn run(config: GuardConfig, natural: &[i64], chunk: usize) -> Outcome {
        let mut guard = ThinkingGuard::new(config);
        let mut tokens: Vec<i64> = Vec::new();
        let mut transitions = Vec::new();
        let mut source = natural.iter().copied();
        loop {
            if let Some(transition) = guard.observe(&tokens) {
                transitions.push((tokens.len(), transition));
            }
            if guard.steering_active() {
                let overlay = guard.overlay_for(&tokens);
                let Some(token) = source.next() else {
                    break;
                };
                tokens.push(match overlay {
                    Some((id, value)) if value < 0.0 => id,
                    Some((id, _)) if id == token => 777,
                    _ => token,
                });
                continue;
            }
            let before = tokens.len();
            tokens.extend(source.by_ref().take(chunk.min(guard.quiet_for())));
            if tokens.len() == before {
                break;
            }
        }
        (tokens, transitions, guard.summary())
    }
}
