//! `mtplx-rs bank-parity`: check that a request restored from the session
//! bank gets the tokens it gets from a cold prefill, in one decoding mode.
//!
//! Prompts are cut from one long text's token ids, so they share prefixes of
//! chosen lengths: a first turn, its continuation (the next turn of the
//! conversation), the first turn asked again, a prompt that diverges past the
//! first chunk, one that diverges inside it, and the continuation and the
//! divergent prompt served together. Each runs cold first (no session), then
//! in a session; the banked run must give the cold run's tokens and resume
//! where the bank's grid allows.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use clap::{Args, ValueEnum};
use mtplx_engine::{
    BankOptions, EngineConfig, EngineHandle, Event, Generation, Identity, Priority, Request,
    SamplingParams, SessionKey, SessionOutcome,
};
use serde::Serialize;

use crate::concurrency::wait_until_ready;

/// The decoding mode a run checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// One token at a time.
    Ar,
    /// MTP drafts.
    Mtp,
    /// Block-drafter rounds.
    Block,
}

#[derive(Args)]
pub struct BankParityArgs {
    /// The model pack directory.
    #[arg(long)]
    pack: PathBuf,
    /// A long text whose token ids the prompts are cut from (at least
    /// 9000 tokens).
    #[arg(long)]
    text: PathBuf,
    /// The decoding mode.
    #[arg(long, value_enum)]
    mode: Mode,
    /// MTP drafts per round (`--mode mtp`).
    #[arg(long, default_value_t = 3)]
    mtp_depth: usize,
    /// Block-drafter rows per round (`--mode block`).
    #[arg(long, default_value_t = 8)]
    block_width: usize,
    /// Most tokens to generate per request.
    #[arg(long, default_value_t = 64)]
    max_tokens: usize,
    /// Write every request's tokens, outcome and timings here as JSON.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

/// One request of the run.
#[derive(Debug, Serialize)]
struct Served {
    case: String,
    banked: bool,
    prompt_tokens: usize,
    tokens: Vec<i64>,
    /// From submission to the first token.
    first_token_ms: f64,
    total_ms: f64,
    session: Option<SessionOutcome>,
}

/// One case's check.
#[derive(Debug, Serialize)]
struct Check {
    case: String,
    hit: bool,
    miss_reason: Option<String>,
    cached_tokens: usize,
    expected_cached_tokens: usize,
    same_tokens: bool,
    cold_first_token_ms: f64,
    banked_first_token_ms: f64,
    restore_ms: f64,
}

#[derive(Debug, Serialize)]
struct Report {
    mode: Mode,
    load_seconds: f64,
    /// The bank after the first turn: entries and bytes.
    entry_bytes_after_first_turn: u64,
    checks: Vec<Check>,
    served: Vec<Served>,
    failures: Vec<String>,
}

/// A case: its prompt, and where a banked run of it should resume (0 for a
/// miss) with which reason.
struct Case {
    name: &'static str,
    prompt: Vec<i64>,
    cached: usize,
    reason: Option<&'static str>,
}

const SESSION: &str = "bank-parity";

fn key() -> SessionKey {
    SessionKey {
        named: Some((SESSION.to_owned(), "header.x-mtplx-session-id".to_owned())),
        identity: Identity::new(),
        bypass: None,
    }
}

/// Submit `prompts` together (each with `session`, or none) and wait for all.
fn serve(
    handle: &EngineHandle,
    prompts: &[(&str, &[i64])],
    banked: bool,
    max_tokens: usize,
) -> Result<Vec<(Served, Generation)>> {
    let (events, received) = mpsc::channel::<(usize, Event)>();
    let started = Instant::now();
    for (index, (_, prompt)) in prompts.iter().enumerate() {
        let sender = events.clone();
        handle
            .submit(Request {
                prompt: prompt.to_vec(),
                max_tokens,
                stop_ids: None,
                sampling: SamplingParams::greedy(),
                priority: Priority::Normal,
                sink: Box::new(move |event| sender.send((index, event)).is_ok()),
                cancelled: Box::new(|| false),
                session: banked.then(key),
            })
            .context("submitting a request")?;
    }
    let mut first: Vec<Option<Instant>> = vec![None; prompts.len()];
    let mut done: Vec<Option<(Instant, Generation)>> = prompts.iter().map(|_| None).collect();
    while done.iter().any(Option::is_none) {
        let (index, event) = received
            .recv_timeout(Duration::from_secs(600))
            .context("waiting for the engine")?;
        match event {
            Event::Token(_) => {
                first[index].get_or_insert_with(Instant::now);
            }
            Event::Done(generation) => done[index] = Some((Instant::now(), generation)),
            Event::Failed(message) => bail!("{} failed: {message}", prompts[index].0),
        }
    }
    prompts
        .iter()
        .zip(first)
        .zip(done)
        .map(|(((name, prompt), first), done)| {
            let (end, generation) = done.context("a request without its end")?;
            let first = first.unwrap_or(end);
            Ok((
                Served {
                    case: (*name).to_owned(),
                    banked,
                    prompt_tokens: prompt.len(),
                    tokens: generation.tokens.clone(),
                    first_token_ms: first.duration_since(started).as_secs_f64() * 1000.0,
                    total_ms: end.duration_since(started).as_secs_f64() * 1000.0,
                    session: generation.session.as_deref().cloned(),
                },
                generation,
            ))
        })
        .collect()
}

/// Compare a banked request with its cold run.
fn check(case: &Case, cold: &Served, banked: &Served, failures: &mut Vec<String>) -> Check {
    let outcome = banked.session.clone();
    let hit = outcome.as_ref().is_some_and(|o| o.hit);
    let cached = outcome.as_ref().map_or(0, |o| o.cached_tokens);
    let miss_reason = outcome.as_ref().and_then(|o| o.miss_reason.clone());
    let same = cold.tokens == banked.tokens;
    if !same {
        failures.push(format!(
            "{}: the banked tokens differ from the cold run's",
            case.name
        ));
    }
    if cached != case.cached {
        failures.push(format!(
            "{}: resumed at {cached}, expected {}",
            case.name, case.cached
        ));
    }
    if miss_reason.as_deref() != case.reason {
        failures.push(format!(
            "{}: miss reason {miss_reason:?}, expected {:?}",
            case.name, case.reason
        ));
    }
    Check {
        case: case.name.to_owned(),
        hit,
        miss_reason,
        cached_tokens: cached,
        expected_cached_tokens: case.cached,
        same_tokens: same,
        cold_first_token_ms: cold.first_token_ms,
        banked_first_token_ms: banked.first_token_ms,
        restore_ms: outcome.map_or(0.0, |o| o.restore_seconds * 1000.0),
    }
}

/// Start the engine for `args.mode` with the bank on, and cut the text into
/// token ids while the model loads.
fn load(args: &BankParityArgs) -> Result<(EngineHandle, Vec<i64>, f64)> {
    let config = EngineConfig {
        mtp_depth: if args.mode == Mode::Mtp {
            args.mtp_depth
        } else {
            0
        },
        block_width: if args.mode == Mode::Block {
            args.block_width
        } else {
            0
        },
        ..EngineConfig::default()
    };
    let loading = Instant::now();
    let handle =
        EngineHandle::spawn_banked(args.pack.clone(), config, BankOptions { enabled: true })
            .context("starting the engine")?;
    let text = std::fs::read_to_string(&args.text)
        .with_context(|| format!("reading {}", args.text.display()))?;
    let encoding = handle
        .tokenizer()
        .encode(text, false)
        .map_err(|error| anyhow::anyhow!("tokenizing the text: {error}"))?;
    let ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
    ensure!(
        ids.len() >= 9000,
        "the text has {} tokens; the cases need 9000",
        ids.len()
    );
    wait_until_ready(&handle)?;
    let load_seconds = loading.elapsed().as_secs_f64();
    Ok((handle, ids, load_seconds))
}

/// The cases after the first turn, given its prompt and the next turn's.
fn later_cases(ids: &[i64], first: &[i64], continued: Vec<i64>) -> [Case; 4] {
    [
        Case {
            name: "next-turn",
            prompt: continued,
            cached: 4096,
            reason: None,
        },
        // Asked again: the same prompt resumes at its body.
        Case {
            name: "asked-again",
            prompt: first.to_vec(),
            cached: 4999,
            reason: None,
        },
        // Shares 3000 tokens, then other text: resumes at 2048.
        Case {
            name: "diverges-at-3000",
            prompt: [&ids[..3000], &ids[7000..8500]].concat(),
            cached: 2048,
            reason: None,
        },
        // Shares 1500 tokens: below the first chunk there is no exact
        // checkpoint, and it does not continue a stored prompt.
        Case {
            name: "diverges-at-1500",
            prompt: [&ids[..1500], &ids[7000..8000]].concat(),
            cached: 0,
            reason: Some("prefix_divergence_at_token"),
        },
    ]
}

/// Run the check.
///
/// # Errors
///
/// When the model fails to load, a request fails, or a check fails.
pub fn run(args: &BankParityArgs) -> Result<()> {
    let (handle, ids, load_seconds) = load(args)?;

    let mut served = Vec::new();
    let mut checks = Vec::new();
    let mut failures = Vec::new();

    // Turn 1: a 5000-token prompt; the bank is empty.
    let first = Case {
        name: "first-turn",
        prompt: ids[..5000].to_vec(),
        cached: 0,
        reason: Some("new_session"),
    };
    let cold = serve(
        &handle,
        &[(first.name, &first.prompt)],
        false,
        args.max_tokens,
    )?;
    let banked = serve(
        &handle,
        &[(first.name, &first.prompt)],
        true,
        args.max_tokens,
    )?;
    let reply = banked[0].1.tokens.clone();
    checks.push(check(&first, &cold[0].0, &banked[0].0, &mut failures));
    let entry_bytes = handle.status().session_bank.map_or(0, |bank| bank.bytes);
    served.extend(cold.into_iter().chain(banked).map(|(s, _)| s));

    // The next turn: the first turn, its reply and 300 new tokens. Its cold
    // prefill ends forwards at 2048, 4096 and its body; the first turn's
    // body (4999) is none of them, so it resumes at 4096.
    let mut continued = first.prompt.clone();
    continued.extend_from_slice(&reply);
    continued.extend_from_slice(&ids[5000..5300]);
    let cases = later_cases(&ids, &first.prompt, continued);
    for case in &cases {
        let cold = serve(
            &handle,
            &[(case.name, &case.prompt)],
            false,
            args.max_tokens,
        )?;
        let banked = serve(&handle, &[(case.name, &case.prompt)], true, args.max_tokens)?;
        checks.push(check(case, &cold[0].0, &banked[0].0, &mut failures));
        served.extend(cold.into_iter().chain(banked).map(|(s, _)| s));
    }

    // Two banked requests at once must still get their cold tokens.
    let together: Vec<(&str, &[i64])> = vec![
        ("together-next-turn", &cases[0].prompt),
        ("together-diverges-at-3000", &cases[2].prompt),
    ];
    let banked = serve(&handle, &together, true, args.max_tokens)?;
    for ((name, _), (served_now, _)) in together.iter().zip(&banked) {
        let solo = served
            .iter()
            .find(|s| !s.banked && name.ends_with(s.case.as_str()))
            .context("the solo run of a concurrent case")?;
        if solo.tokens != served_now.tokens {
            failures.push(format!(
                "{name}: the concurrent tokens differ from the cold run's"
            ));
        }
    }
    served.extend(banked.into_iter().map(|(s, _)| s));

    print_checks(args.mode, load_seconds, entry_bytes, &checks);
    let report = Report {
        mode: args.mode,
        load_seconds,
        entry_bytes_after_first_turn: entry_bytes,
        checks,
        served,
        failures,
    };
    if let Some(path) = &args.json_out {
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    if report.failures.is_empty() {
        println!("bank parity ({:?}): every check passed", args.mode);
        Ok(())
    } else {
        for failure in &report.failures {
            println!("FAIL {failure}");
        }
        bail!("{} check(s) failed", report.failures.len())
    }
}

fn print_checks(mode: Mode, load_seconds: f64, entry_bytes: u64, checks: &[Check]) {
    println!(
        "mode {mode:?}: loaded in {load_seconds:.1}s; the first turn's entry holds {:.1} MiB",
        f64::from(u32::try_from(entry_bytes >> 10).unwrap_or(u32::MAX)) / 1024.0
    );
    println!(
        "  {:<20} {:>5} {:>7} {:>8} {:>6} {:>10} {:>10} {:>9}  reason",
        "case", "hit", "cached", "expected", "same", "cold ttft", "bank ttft", "restore"
    );
    for c in checks {
        println!(
            "  {:<20} {:>5} {:>7} {:>8} {:>6} {:>8.1}ms {:>8.1}ms {:>7.1}ms  {}",
            c.case,
            c.hit,
            c.cached_tokens,
            c.expected_cached_tokens,
            c.same_tokens,
            c.cold_first_token_ms,
            c.banked_first_token_ms,
            c.restore_ms,
            c.miss_reason.as_deref().unwrap_or("-")
        );
    }
}
