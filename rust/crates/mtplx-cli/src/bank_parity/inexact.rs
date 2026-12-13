//! The `--restore inexact` suite of `mtplx-rs bank-parity`: with inexact
//! restores on, conversations of several lengths, each served turn by turn
//! twice, cold (no session) and in a session.
//!
//! A first turn must miss and match its cold run; asked again, it must
//! restore exactly at its body and match. Each later turn adds the reply of
//! the turn before and new tokens, and must restore at or past the end of
//! the turn before. Where an inexact restore changes the tokens, the report
//! gives the first generated position that differs, both runs' top-1 margins
//! there and how far their top-1 logits drifted before it, with both runs'
//! time to the first token. Those logits must stay within
//! `--inexact-tolerance`, and a run without an inexact restore must not move
//! them at all; the suite needs `MTPLX_RS_LANE_TRACE=1` to see them. One more
//! conversation opts out of inexact restores per request and must miss
//! where an exact server misses. With `--ssd-dir` the engine restarts on the
//! SSD tier, and a fourth turn of every conversation, continuing its newest
//! turn (the SSD tier keeps a session's newest entry only), must restore from
//! disk at or past that turn's end.

use anyhow::{Context as _, Result, bail, ensure};
use mtplx_engine::{
    EngineHandle, Generation, PREFILL_CHUNK_ROWS, SessionKey, SsdOptions, SsdStats, TopLogits,
};
use serde::Serialize;

use super::{
    BankParityArgs, Mode, Served, cyclic, key, serve_keyed, spawn, token_ids, wait_for_staging,
};

/// New tokens each later turn adds after the reply of the turn before.
const ADDED: usize = 32;

/// The first turn of the conversation that opts out of inexact restores.
const OPT_OUT_LEN: usize = 160;

/// One turn of a conversation: its banked run against its cold run.
#[derive(Debug, Serialize)]
struct Turn {
    conversation: String,
    case: String,
    prompt_tokens: usize,
    /// The tokens the turn before committed (its prompt and reply); 0 for a
    /// first turn.
    previous_committed: usize,
    hit: bool,
    source: String,
    cached_tokens: usize,
    precision: Option<String>,
    same_tokens: bool,
    /// The first generated position where the banked tokens differ from the
    /// cold run's.
    first_divergence: Option<usize>,
    /// The cold run's top-1 minus top-2 logit at the divergence.
    cold_margin: Option<f32>,
    /// The banked run's top-1 minus top-2 logit at the divergence.
    banked_margin: Option<f32>,
    /// The largest difference between the runs' top-1 logits before the
    /// divergence (over every position when the tokens match).
    max_top1_drift: Option<f32>,
    cold_first_token_ms: f64,
    banked_first_token_ms: f64,
    restore_ms: f64,
}

/// What the inexact restores did, over every turn.
#[derive(Debug, Serialize)]
struct Summary {
    /// Turns restored inexactly.
    inexact_turns: usize,
    /// How many of them gave the cold run's tokens.
    inexact_same: usize,
    /// The middle first divergence (the upper of two) among those that did not.
    median_first_divergence: Option<usize>,
    /// Cold minus banked time to the first token, averaged over the turns
    /// that continued a conversation and hit.
    mean_first_token_saved_ms: f64,
}

#[derive(Debug, Serialize)]
struct Report {
    mode: Mode,
    restore: &'static str,
    chunk_rows: usize,
    load_seconds: f64,
    lengths: Vec<usize>,
    variants: usize,
    /// `--inexact-tolerance`, in logits.
    tolerance: f32,
    /// Whether the runs recorded their top logits (`MTPLX_RS_LANE_TRACE=1`).
    traced: bool,
    turns: Vec<Turn>,
    summary: Summary,
    /// The SSD tier when the first engine stopped.
    ssd: Option<SsdStats>,
    ssd_load_seconds: Option<f64>,
    served: Vec<Served>,
    failures: Vec<String>,
}

/// What a turn's banked run must do.
enum Expect {
    /// Miss, and give the cold tokens.
    Miss,
    /// Restore exactly at `at`, and give the cold tokens.
    Exact { at: usize },
    /// Restore from `source`, with a precision, at or past the end of the
    /// turn before.
    Continued { source: &'static str },
}

/// Where a banked run first differs from its cold run.
#[derive(Debug, PartialEq)]
struct Divergence {
    /// The first generated position that differs; where one run ended
    /// early, the shorter run's length.
    first: Option<usize>,
    cold_margin: Option<f32>,
    banked_margin: Option<f32>,
    max_top1_drift: Option<f32>,
}

/// The top-1 minus top-2 logit of one position.
fn margin(top: &TopLogits) -> Option<f32> {
    match top.top_logits.as_slice() {
        [first, second, ..] => Some(first - second),
        _ => None,
    }
}

/// Compare the banked run's tokens and top logits with the cold run's (the
/// margins and the drift are `None` without both traces).
fn compare(
    cold_tokens: &[i64],
    cold_trace: &[TopLogits],
    banked_tokens: &[i64],
    banked_trace: &[TopLogits],
) -> Divergence {
    let common = cold_tokens.len().min(banked_tokens.len());
    let first = cold_tokens
        .iter()
        .zip(banked_tokens)
        .position(|(cold, banked)| cold != banked)
        .or((cold_tokens.len() != banked_tokens.len()).then_some(common));
    let traced = !cold_trace.is_empty() && !banked_trace.is_empty();
    let at = |trace: &[TopLogits]| {
        first
            .filter(|_| traced)
            .and_then(|position| trace.get(position))
            .and_then(margin)
    };
    let max_top1_drift = traced.then(|| {
        cold_trace
            .iter()
            .zip(banked_trace)
            .take(first.unwrap_or(common))
            .filter_map(|(cold, banked)| {
                Some((cold.top_logits.first()? - banked.top_logits.first()?).abs())
            })
            .fold(0.0_f32, f32::max)
    });
    Divergence {
        first,
        cold_margin: at(cold_trace),
        banked_margin: at(banked_trace),
        max_top1_drift,
    }
}

/// Turn `case` of `conversation`, from its cold and banked runs and what the
/// turn before committed.
fn turn(
    conversation: &str,
    case: &str,
    previous_committed: usize,
    cold: &(Served, Generation),
    banked: &(Served, Generation),
) -> Turn {
    let outcome = banked.0.session.as_ref();
    let divergence = compare(
        &cold.1.tokens,
        &cold.1.trace,
        &banked.1.tokens,
        &banked.1.trace,
    );
    Turn {
        conversation: conversation.to_owned(),
        case: case.to_owned(),
        prompt_tokens: banked.0.prompt_tokens,
        previous_committed,
        hit: outcome.is_some_and(|o| o.hit),
        source: outcome.map_or_else(|| "none".to_owned(), |o| o.source.clone()),
        cached_tokens: outcome.map_or(0, |o| o.cached_tokens),
        precision: outcome.and_then(|o| o.precision.clone()),
        same_tokens: divergence.first.is_none(),
        first_divergence: divergence.first,
        cold_margin: divergence.cold_margin,
        banked_margin: divergence.banked_margin,
        max_top1_drift: divergence.max_top1_drift,
        cold_first_token_ms: cold.0.first_token_ms,
        banked_first_token_ms: banked.0.first_token_ms,
        restore_ms: outcome.map_or(0.0, |o| o.restore_seconds * 1000.0),
    }
}

/// What `turn` got wrong against `expect`. Any exact restore must also give
/// the cold tokens. An inexact restore's top-1 logit must stay within
/// `tolerance` of the cold run's before the first divergence, which must fall
/// where the cold run's top two logits are within twice that; without an
/// inexact restore the logits must not move.
fn failures_of(turn: &Turn, expect: &Expect, tolerance: f32) -> Vec<String> {
    let name = format!("{} {}", turn.conversation, turn.case);
    let mut failures = Vec::new();
    match expect {
        Expect::Miss => {
            if turn.hit {
                failures.push(format!(
                    "{name}: restored at {}, expected a miss",
                    turn.cached_tokens
                ));
            }
            if !turn.same_tokens {
                failures.push(format!(
                    "{name}: the banked tokens differ from the cold run's"
                ));
            }
        }
        Expect::Exact { at } => {
            if !turn.hit || turn.cached_tokens != *at || turn.precision.as_deref() != Some("exact")
            {
                failures.push(format!(
                    "{name}: restored at {} ({:?}), expected an exact restore at {at}",
                    turn.cached_tokens, turn.precision
                ));
            }
        }
        Expect::Continued { source } => {
            if !turn.hit || turn.cached_tokens + 1 < turn.previous_committed {
                failures.push(format!(
                    "{name}: restored at {}, expected at least {}",
                    turn.cached_tokens,
                    turn.previous_committed.saturating_sub(1)
                ));
            }
            if turn.source != *source {
                failures.push(format!(
                    "{name}: restored from {}, expected {source}",
                    turn.source
                ));
            }
            if turn.hit && turn.precision.is_none() {
                failures.push(format!("{name}: a hit without its precision"));
            }
        }
    }
    if turn.precision.as_deref() == Some("exact") && !turn.same_tokens {
        failures.push(format!("{name}: an exact restore changed the tokens"));
    }
    let inexact = turn.precision.as_deref() == Some("inexact");
    if let Some(drift) = turn.max_top1_drift {
        if inexact && drift > tolerance {
            failures.push(format!(
                "{name}: the top-1 logit drifted {drift:.3} before the first divergence, more \
                 than the tolerance {tolerance}"
            ));
        } else if !inexact && drift > 0.0 {
            failures.push(format!(
                "{name}: the top-1 logit moved {drift:.3} without an inexact restore"
            ));
        }
    }
    if inexact
        && let (Some(position), Some(margin)) = (turn.first_divergence, turn.cold_margin)
        && margin > 2.0 * tolerance
    {
        failures.push(format!(
            "{name}: diverged at {position}, where the cold run's top two logits were \
             {margin:.3} apart, more than twice the tolerance"
        ));
    }
    failures
}

/// The turns, runs and failures so far.
#[derive(Default)]
struct Run {
    turns: Vec<Turn>,
    served: Vec<Served>,
    failures: Vec<String>,
    traced: bool,
    tolerance: f32,
}

impl Run {
    /// Check `turn` against `expect`, and keep it with its runs.
    fn record(&mut self, turn: Turn, expect: &Expect, runs: impl IntoIterator<Item = Served>) {
        self.failures
            .extend(failures_of(&turn, expect, self.tolerance));
        self.turns.push(turn);
        self.served.extend(runs);
    }
}

/// Where a conversation stopped: its session, its newest turn's prompt and
/// reply, and the new tokens of the turn after. The newest turn is the first
/// asked again, as the SSD tier keeps only a session's newest entry.
struct Ended {
    name: String,
    session: String,
    prompt: Vec<i64>,
    reply: Vec<i64>,
    next: Vec<i64>,
}

/// Serve one prompt, with `session` or cold.
fn once(
    handle: &EngineHandle,
    case: &str,
    prompt: &[i64],
    session: Option<&SessionKey>,
    max_tokens: usize,
) -> Result<(Served, Generation)> {
    serve_keyed(handle, &[(case, prompt)], session, max_tokens)?
        .pop()
        .context("a request without its result")
}

/// The new tokens of later turn `index` (0 for the second turn), from the
/// conversation's `text` after its first `first_len` tokens.
fn added(text: &[i64], first_len: usize, index: usize) -> &[i64] {
    &text[first_len + index * ADDED..first_len + (index + 1) * ADDED]
}

/// Serve conversation `name`: its first turn (`text`'s first `first_len`
/// tokens), two later turns, and the first turn again. Its requests ask for
/// the restore mode `restore` (`SessionKey::inexact`); with `Some(false)` its
/// later turns must miss, as on an exact server, when they are short.
fn conversation(
    handle: &EngineHandle,
    max_tokens: usize,
    name: &str,
    text: &[i64],
    first_len: usize,
    restore: Option<bool>,
    run: &mut Run,
) -> Result<Ended> {
    let session = format!("inexact-{name}");
    let keyed = SessionKey {
        inexact: restore,
        ..key(&session)
    };
    let later = if restore == Some(false) {
        Expect::Miss
    } else {
        Expect::Continued { source: "ram" }
    };
    let first = &text[..first_len];
    let cold_first = once(handle, "turn-1", first, None, max_tokens)?;
    ensure!(
        !cold_first.1.trace.is_empty(),
        "the inexact suite compares logits: run it with MTPLX_RS_LANE_TRACE=1"
    );
    let banked_first = once(handle, "turn-1", first, Some(&keyed), max_tokens)?;
    run.traced = true;
    let mut prompt = first.to_vec();
    let mut reply = banked_first.1.tokens.clone();
    run.record(
        turn(name, "turn-1", 0, &cold_first, &banked_first),
        &Expect::Miss,
        [banked_first.0],
    );
    for (index, case) in ["turn-2", "turn-3"].into_iter().enumerate() {
        let previous = prompt.len() + reply.len();
        prompt = [prompt.as_slice(), &reply, added(text, first_len, index)].concat();
        let cold = once(handle, case, &prompt, None, max_tokens)?;
        let banked = once(handle, case, &prompt, Some(&keyed), max_tokens)?;
        reply.clone_from(&banked.1.tokens);
        run.record(
            turn(name, case, previous, &cold, &banked),
            &later,
            [cold.0, banked.0],
        );
    }
    let again = once(handle, "turn-1-again", first, Some(&keyed), max_tokens)?;
    run.record(
        turn(name, "turn-1-again", 0, &cold_first, &again),
        &Expect::Exact { at: first_len - 1 },
        [cold_first.0, again.0],
    );
    Ok(Ended {
        name: name.to_owned(),
        session,
        prompt: first.to_vec(),
        reply: again.1.tokens.clone(),
        next: added(text, first_len, 2).to_vec(),
    })
}

/// Stop the first engine once its entries are staged, start a second on the
/// SSD tier it wrote, and serve a fourth turn of every conversation after its
/// newest turn: the SSD tier when the first engine stopped, and the second
/// engine's load time.
fn from_ssd(
    args: &BankParityArgs,
    handle: EngineHandle,
    ssd: SsdOptions,
    ended: &[Ended],
    run: &mut Run,
) -> Result<(Option<SsdStats>, f64)> {
    let stats = wait_for_staging(&handle)?;
    handle.shutdown().context("stopping the first engine")?;
    mtplx_mlx::mlx_rs::memory::clear_cache().context("clearing MLX's cache")?;
    let (handle, load) = spawn(args, Some(ssd))?;
    for end in ended {
        let previous = end.prompt.len() + end.reply.len();
        let prompt = [end.prompt.as_slice(), &end.reply, &end.next].concat();
        let cold = once(&handle, "turn-4-ssd", &prompt, None, args.max_tokens)?;
        let banked = once(
            &handle,
            "turn-4-ssd",
            &prompt,
            Some(&key(&end.session)),
            args.max_tokens,
        )?;
        run.record(
            turn(&end.name, "turn-4-ssd", previous, &cold, &banked),
            &Expect::Continued { source: "ssd" },
            [cold.0, banked.0],
        );
    }
    Ok((stats, load))
}

/// The summary of `turns`.
fn summarize(turns: &[Turn]) -> Summary {
    let inexact: Vec<&Turn> = turns
        .iter()
        .filter(|turn| turn.precision.as_deref() == Some("inexact"))
        .collect();
    let mut divergences: Vec<usize> = inexact
        .iter()
        .filter_map(|turn| turn.first_divergence)
        .collect();
    divergences.sort_unstable();
    let saved: Vec<f64> = turns
        .iter()
        .filter(|turn| turn.hit && turn.previous_committed > 0)
        .map(|turn| turn.cold_first_token_ms - turn.banked_first_token_ms)
        .collect();
    let mean_first_token_saved_ms = if saved.is_empty() {
        0.0
    } else {
        saved.iter().sum::<f64>() / f64::from(u32::try_from(saved.len()).unwrap_or(u32::MAX))
    };
    Summary {
        inexact_turns: inexact.len(),
        inexact_same: inexact.iter().filter(|turn| turn.same_tokens).count(),
        median_first_divergence: divergences.get(divergences.len() / 2).copied(),
        mean_first_token_saved_ms,
    }
}

fn print_turns(mode: Mode, load_seconds: f64, run: &Run, summary: &Summary) {
    let number = |value: Option<f32>| value.map_or_else(|| "-".to_owned(), |v| format!("{v:.3}"));
    println!("mode {mode:?}, inexact restores on: loaded in {load_seconds:.1}s");
    println!(
        "  {:<10} {:<13} {:>6} {:>5} {:>4} {:>6} {:>6} {:>9} {:>5} {:>4} {:>7} {:>7} {:>7} {:>10} {:>10}",
        "conv",
        "case",
        "prompt",
        "hit",
        "from",
        "cached",
        "prev",
        "precision",
        "same",
        "div",
        "c-gap",
        "b-gap",
        "drift",
        "cold ttft",
        "bank ttft"
    );
    for t in &run.turns {
        println!(
            "  {:<10} {:<13} {:>6} {:>5} {:>4} {:>6} {:>6} {:>9} {:>5} {:>4} {:>7} {:>7} {:>7} {:>8.1}ms {:>8.1}ms",
            t.conversation,
            t.case,
            t.prompt_tokens,
            t.hit,
            t.source,
            t.cached_tokens,
            t.previous_committed,
            t.precision.as_deref().unwrap_or("-"),
            t.same_tokens,
            t.first_divergence
                .map_or_else(|| "-".to_owned(), |d| d.to_string()),
            number(t.cold_margin),
            number(t.banked_margin),
            number(t.max_top1_drift),
            t.cold_first_token_ms,
            t.banked_first_token_ms
        );
    }
    println!(
        "  inexact restores: {} of {} gave the cold tokens; median first divergence {}; mean TTFT saved {:.1}ms",
        summary.inexact_same,
        summary.inexact_turns,
        summary
            .median_first_divergence
            .map_or_else(|| "-".to_owned(), |d| d.to_string()),
        summary.mean_first_token_saved_ms
    );
    if !run.traced {
        println!(
            "  (no logit trace: run with MTPLX_RS_LANE_TRACE=1 for the margins and the drift)"
        );
    }
}

/// Run the suite, on an SSD tier in `ssd` if given.
///
/// # Errors
///
/// When the model fails to load, a request fails, or a check fails.
pub(super) fn run(args: &BankParityArgs, ssd: Option<SsdOptions>) -> Result<()> {
    ensure!(
        !args.inexact_lengths.is_empty() && args.inexact_variants > 0,
        "the inexact suite needs a length and a variant"
    );
    ensure!(
        args.inexact_lengths.iter().all(|&len| len >= 2),
        "every --inexact-lengths value must be at least 2"
    );
    let (handle, load_seconds) = spawn(args, ssd.clone())?;
    let ids = token_ids(&handle, args)?;
    ensure!(!ids.is_empty(), "the text has no tokens");
    let count = args.inexact_lengths.len() * args.inexact_variants;
    let conversations = args
        .inexact_lengths
        .iter()
        .flat_map(|&len| (0..args.inexact_variants).map(move |variant| (len, variant)));
    let mut run = Run {
        tolerance: args.inexact_tolerance,
        ..Run::default()
    };
    let mut ended = Vec::new();
    for (index, (len, variant)) in conversations.enumerate() {
        let text = cyclic(&ids, index * ids.len() / count, len + 3 * ADDED);
        let name = format!("L{len}-v{variant}");
        ended.push(conversation(
            &handle,
            args.max_tokens,
            &name,
            &text,
            len,
            None,
            &mut run,
        )?);
    }
    // A conversation that opts out of inexact restores per request: its
    // short later turns miss, as on an exact server.
    let text = cyclic(&ids, ids.len() / (2 * count), OPT_OUT_LEN + 3 * ADDED);
    conversation(
        &handle,
        args.max_tokens,
        &format!("L{OPT_OUT_LEN}-exact"),
        &text,
        OPT_OUT_LEN,
        Some(false),
        &mut run,
    )?;
    let (ssd_stats, ssd_load_seconds) = match ssd {
        Some(ssd) => {
            let (stats, load) = from_ssd(args, handle, ssd, &ended, &mut run)?;
            (stats, Some(load))
        }
        None => (None, None),
    };
    let summary = summarize(&run.turns);
    print_turns(args.mode, load_seconds, &run, &summary);
    let report = Report {
        mode: args.mode,
        restore: "inexact",
        chunk_rows: PREFILL_CHUNK_ROWS,
        load_seconds,
        lengths: args.inexact_lengths.clone(),
        variants: args.inexact_variants,
        tolerance: args.inexact_tolerance,
        traced: run.traced,
        turns: run.turns,
        summary,
        ssd: ssd_stats,
        ssd_load_seconds,
        served: run.served,
        failures: run.failures,
    };
    if let Some(path) = &args.json_out {
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    if report.failures.is_empty() {
        println!(
            "bank parity ({:?}, inexact restores): every check passed",
            args.mode
        );
        Ok(())
    } else {
        for failure in &report.failures {
            println!("FAIL {failure}");
        }
        bail!("{} check(s) failed", report.failures.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn top(logits: &[f32]) -> TopLogits {
        TopLogits {
            top_ids: (0..).take(logits.len()).collect(),
            top_logits: logits.to_vec(),
            logsumexp: None,
        }
    }

    fn checked(precision: Option<&str>, first_divergence: Option<usize>, ms: [f64; 2]) -> Turn {
        Turn {
            conversation: "L48-v0".into(),
            case: "turn-2".into(),
            prompt_tokens: 150,
            previous_committed: 112,
            hit: true,
            source: "ram".into(),
            cached_tokens: 111,
            precision: precision.map(str::to_owned),
            same_tokens: first_divergence.is_none(),
            first_divergence,
            cold_margin: None,
            banked_margin: None,
            max_top1_drift: None,
            cold_first_token_ms: ms[0],
            banked_first_token_ms: ms[1],
            restore_ms: 1.0,
        }
    }

    #[test]
    fn matching_runs_report_only_the_drift() {
        let trace = [top(&[5.0, 3.0]), top(&[4.0, 1.0])];
        let shifted = [top(&[5.25, 3.0]), top(&[3.5, 1.0])];
        let divergence = compare(&[1, 2], &trace, &[1, 2], &shifted);
        assert_eq!(
            divergence,
            Divergence {
                first: None,
                cold_margin: None,
                banked_margin: None,
                max_top1_drift: Some(0.5),
            }
        );
    }

    #[test]
    fn a_divergence_reports_both_margins_and_the_drift_before_it() {
        let cold = [top(&[5.0, 3.0]), top(&[4.0, 3.5]), top(&[9.0, 0.0])];
        let banked = [top(&[5.5, 3.0]), top(&[4.0, 3.75]), top(&[0.0, 0.0])];
        let divergence = compare(&[1, 2, 3], &cold, &[1, 7, 3], &banked);
        assert_eq!(divergence.first, Some(1));
        assert_eq!(divergence.cold_margin, Some(0.5));
        assert_eq!(divergence.banked_margin, Some(0.25));
        assert_eq!(divergence.max_top1_drift, Some(0.5));
    }

    #[test]
    fn a_run_that_ends_early_diverges_at_its_end_and_untraced_runs_give_no_logits() {
        let divergence = compare(&[1, 2, 3], &[], &[1, 2], &[]);
        assert_eq!(
            divergence,
            Divergence {
                first: Some(2),
                cold_margin: None,
                banked_margin: None,
                max_top1_drift: None,
            }
        );
    }

    #[test]
    fn the_summary_counts_inexact_turns_and_the_time_saved() {
        let turns = [
            checked(Some("inexact"), None, [100.0, 40.0]),
            checked(Some("inexact"), Some(9), [200.0, 60.0]),
            checked(Some("inexact"), Some(3), [100.0, 100.0]),
            checked(Some("exact"), None, [100.0, 80.0]),
        ];
        let summary = summarize(&turns);
        assert_eq!(summary.inexact_turns, 3);
        assert_eq!(summary.inexact_same, 1);
        assert_eq!(summary.median_first_divergence, Some(9));
        assert!((summary.mean_first_token_saved_ms - 55.0).abs() < 1e-9);
    }

    #[test]
    fn a_continued_turn_must_reach_the_end_of_the_turn_before() {
        let reached = checked(Some("inexact"), Some(4), [1.0, 1.0]);
        assert!(failures_of(&reached, &Expect::Continued { source: "ram" }, 1.0).is_empty());
        let short = Turn {
            cached_tokens: 47,
            ..checked(Some("inexact"), None, [1.0, 1.0])
        };
        assert_eq!(
            failures_of(&short, &Expect::Continued { source: "ram" }, 1.0),
            ["L48-v0 turn-2: restored at 47, expected at least 111"]
        );
        let changed = checked(Some("exact"), Some(0), [1.0, 1.0]);
        assert_eq!(
            failures_of(&changed, &Expect::Exact { at: 111 }, 1.0),
            ["L48-v0 turn-2: an exact restore changed the tokens"]
        );
    }

    #[test]
    fn logits_stay_within_the_tolerance_and_move_only_after_an_inexact_restore() {
        let tolerance = 1.0;
        let continued = Expect::Continued { source: "ram" };
        let drifted = |precision, drift, divergence, margin| Turn {
            max_top1_drift: Some(drift),
            cold_margin: margin,
            ..checked(precision, divergence, [1.0, 1.0])
        };
        let near = drifted(Some("inexact"), 0.5, Some(3), Some(1.5));
        assert!(failures_of(&near, &continued, tolerance).is_empty());
        let far = drifted(Some("inexact"), 1.5, None, None);
        assert_eq!(
            failures_of(&far, &continued, tolerance),
            [
                "L48-v0 turn-2: the top-1 logit drifted 1.500 before the first divergence, \
              more than the tolerance 1"
            ]
        );
        let decided = drifted(Some("inexact"), 0.25, Some(3), Some(2.5));
        assert_eq!(
            failures_of(&decided, &continued, tolerance),
            [
                "L48-v0 turn-2: diverged at 3, where the cold run's top two logits were 2.500 \
              apart, more than twice the tolerance"
            ]
        );
        let exact = drifted(Some("exact"), 0.125, None, None);
        assert_eq!(
            failures_of(&exact, &Expect::Exact { at: 111 }, tolerance),
            ["L48-v0 turn-2: the top-1 logit moved 0.125 without an inexact restore"]
        );
    }
}
