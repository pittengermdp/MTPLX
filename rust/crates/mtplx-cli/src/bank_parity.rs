//! `mtplx-rs bank-parity`: check that a request restored from the session
//! bank gets the tokens it gets from a cold prefill, in one decoding mode.
//!
//! Prompts are cut from one long text's token ids, so they share prefixes of
//! chosen lengths (in units of the prefill chunk, [`PREFILL_CHUNK_ROWS`]): a
//! first turn, its continuation (the next turn of the conversation), the
//! first turn asked again, a prompt that diverges past the first chunk, one
//! that diverges inside it, and the continuation and the divergent prompt
//! served together. Each runs cold first (no session), then in a session;
//! the banked run must give the cold run's tokens and resume where the
//! bank's grid allows.
//!
//! It also times a long prefill with and without the bank taking
//! checkpoints, and with `--ssd-dir` it restarts the engine on the SSD tier
//! the first engine wrote, where a third turn must restore from disk.
//!
//! With `--restore inexact` it turns inexact restores on and serves the
//! conversations of [`inexact`] instead.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use clap::{Args, ValueEnum};
use mtplx_engine::{
    BankOptions, EngineConfig, EngineHandle, EngineState, EntryBytes, Event, Generation, Identity,
    PREFILL_CHUNK_ROWS, Priority, Request, SamplingParams, SessionKey, SessionOutcome, SsdOptions,
    SsdStats,
};
use serde::Serialize;

use crate::concurrency::wait_until_ready;

mod inexact;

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

/// Where the bank may restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RestoreMode {
    /// Only where the tokens match a cold run's bit for bit: the exactness
    /// checks.
    Exact,
    /// Also inexactly: conversations served turn by turn, measured against
    /// their cold runs.
    Inexact,
}

#[derive(Args)]
pub struct BankParityArgs {
    /// The model pack directory.
    #[arg(long)]
    pack: PathBuf,
    /// A long text whose token ids the prompts are cut from (about 4.3
    /// prefill chunks: 8704 tokens at 2048-row chunks).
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
    /// Tokens of the long prompts timed with and without the bank taking
    /// checkpoints (the text repeats to reach it); 0 skips them.
    #[arg(long, default_value_t = 11 * PREFILL_CHUNK_ROWS)]
    prefill_tokens: usize,
    /// Also write the entries to an SSD tier in this new (or empty)
    /// directory, restart the engine on it, and check a restore from disk.
    #[arg(long)]
    ssd_dir: Option<PathBuf>,
    /// Write every request's tokens, outcome and timings here as JSON.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// `exact` runs the exactness checks; `inexact` turns inexact restores
    /// on and serves conversations turn by turn instead (with
    /// `MTPLX_RS_LANE_TRACE=1` it also compares the runs' top logits).
    #[arg(long, value_enum, default_value_t = RestoreMode::Exact)]
    restore: RestoreMode,
    /// The first-turn lengths of the inexact conversations, in tokens.
    #[arg(long, value_delimiter = ',', default_values_t = [48, 160, 700, 2600, 5200])]
    inexact_lengths: Vec<usize>,
    /// Inexact conversations per length, each cut from its own part of the
    /// text.
    #[arg(long, default_value_t = 2)]
    inexact_variants: usize,
    /// The inexact suite's logit tolerance: before the first divergence an
    /// inexact restore's top-1 logit stays within this of the cold run's, and
    /// a divergence falls only where the cold run's top two logits are within
    /// twice this. Without an inexact restore the logits must not move. On
    /// MP-M5 (2026-12-12) the largest drift over 90 inexact restores was
    /// 3.75 (AR), and the largest cold gap at a divergence 2.125.
    #[arg(long, default_value_t = 5.0)]
    inexact_tolerance: f32,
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
    /// Tokens after the first, per second.
    decode_tok_s: f64,
    session: Option<SessionOutcome>,
}

/// One case's check.
#[derive(Debug, Serialize)]
struct Check {
    case: String,
    hit: bool,
    source: String,
    miss_reason: Option<String>,
    cached_tokens: usize,
    expected_cached_tokens: usize,
    same_tokens: bool,
    cold_first_token_ms: f64,
    banked_first_token_ms: f64,
    cold_decode_tok_s: f64,
    banked_decode_tok_s: f64,
    restore_ms: f64,
}

/// A long prompt's prefill, cold and with the bank taking checkpoints.
#[derive(Debug, Serialize)]
struct Prefill {
    case: String,
    prompt_tokens: usize,
    cold_first_token_ms: f64,
    banked_first_token_ms: f64,
    same_tokens: bool,
    /// The entry the banked run committed.
    entry: Option<EntryBytes>,
}

#[derive(Debug, Serialize)]
struct Report {
    mode: Mode,
    chunk_rows: usize,
    load_seconds: f64,
    /// The entry the first turn committed.
    first_turn_entry: Option<EntryBytes>,
    checks: Vec<Check>,
    prefills: Vec<Prefill>,
    /// The SSD tier when the first engine stopped.
    ssd: Option<SsdStats>,
    ssd_load_seconds: Option<f64>,
    served: Vec<Served>,
    failures: Vec<String>,
}

/// A case: its prompt, and where a banked run of it should resume (0 for a
/// miss) from which tier, or with which reason.
struct Case {
    name: &'static str,
    prompt: Vec<i64>,
    cached: usize,
    source: &'static str,
    reason: Option<&'static str>,
}

/// The cases' lengths, in units of the prefill chunk `c`.
struct Sizes {
    c: usize,
    /// The first turn: two chunks and a half.
    first: usize,
    /// New tokens each later turn adds.
    added: usize,
    /// Where unrelated text is cut from.
    other: usize,
}

impl Sizes {
    fn new(c: usize) -> Self {
        Self {
            c,
            first: 2 * c + c / 2,
            added: c / 8,
            other: 3 * c + c / 2,
        }
    }

    /// Tokens the text must hold.
    fn needed(&self) -> usize {
        (self.other + self.c * 3 / 4).max(self.first + 2 * self.added)
    }
}

/// What the run served, checked and found wrong so far.
#[derive(Default)]
struct Tally {
    served: Vec<Served>,
    checks: Vec<Check>,
    failures: Vec<String>,
}

const SESSION: &str = "bank-parity";

fn key(session: &str) -> SessionKey {
    SessionKey {
        named: Some((session.to_owned(), "header.x-mtplx-session-id".to_owned())),
        identity: Identity::new(),
        bypass: None,
        inexact: None,
    }
}

/// Submit `prompts` together (each in `session`, or none) and wait for all.
fn serve(
    handle: &EngineHandle,
    prompts: &[(&str, &[i64])],
    session: Option<&str>,
    max_tokens: usize,
) -> Result<Vec<(Served, Generation)>> {
    serve_keyed(handle, prompts, session.map(key).as_ref(), max_tokens)
}

/// Submit `prompts` together (each with `session`, or none) and wait for all.
fn serve_keyed(
    handle: &EngineHandle,
    prompts: &[(&str, &[i64])],
    session: Option<&SessionKey>,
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
                logprobs_top_k: None,
                sink: Box::new(move |event| sender.send((index, event)).is_ok()),
                cancelled: Box::new(|| false),
                session: session.cloned(),
                policy: None,
                score_top_k: None,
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
            let decode_seconds = end.duration_since(first).as_secs_f64();
            let after_first = generation.tokens.len().saturating_sub(1);
            Ok((
                Served {
                    case: (*name).to_owned(),
                    banked: session.is_some(),
                    prompt_tokens: prompt.len(),
                    tokens: generation.tokens.clone(),
                    first_token_ms: first.duration_since(started).as_secs_f64() * 1000.0,
                    total_ms: end.duration_since(started).as_secs_f64() * 1000.0,
                    decode_tok_s: if decode_seconds > 0.0 {
                        f64::from(u32::try_from(after_first).unwrap_or(u32::MAX)) / decode_seconds
                    } else {
                        0.0
                    },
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
    let source = outcome
        .as_ref()
        .map_or_else(|| "none".to_owned(), |o| o.source.clone());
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
    if source != case.source {
        failures.push(format!(
            "{}: restored from {source}, expected {}",
            case.name, case.source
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
        source,
        miss_reason,
        cached_tokens: cached,
        expected_cached_tokens: case.cached,
        same_tokens: same,
        cold_first_token_ms: cold.first_token_ms,
        banked_first_token_ms: banked.first_token_ms,
        cold_decode_tok_s: cold.decode_tok_s,
        banked_decode_tok_s: banked.decode_tok_s,
        restore_ms: outcome.map_or(0.0, |o| o.restore_seconds * 1000.0),
    }
}

/// Serve `case` cold, then in the parity session, and check it.
fn cold_then_banked(
    handle: &EngineHandle,
    case: &Case,
    max_tokens: usize,
    tally: &mut Tally,
) -> Result<()> {
    let prompt = [(case.name, case.prompt.as_slice())];
    let cold = serve(handle, &prompt, None, max_tokens)?;
    let banked = serve(handle, &prompt, Some(SESSION), max_tokens)?;
    let check = check(case, &cold[0].0, &banked[0].0, &mut tally.failures);
    tally.checks.push(check);
    tally
        .served
        .extend(cold.into_iter().chain(banked).map(|(s, _)| s));
    Ok(())
}

/// Serve the next turn and the mid divergence together, banked: each must
/// still get its cold tokens.
fn served_together(
    handle: &EngineHandle,
    cases: &[Case; 4],
    max_tokens: usize,
    tally: &mut Tally,
) -> Result<()> {
    let together: Vec<(&str, &[i64])> = vec![
        ("together-next-turn", &cases[0].prompt),
        ("together-diverges-mid", &cases[2].prompt),
    ];
    let banked = serve(handle, &together, Some(SESSION), max_tokens)?;
    for ((name, _), (served_now, _)) in together.iter().zip(&banked) {
        let solo = tally
            .served
            .iter()
            .find(|s| !s.banked && name.ends_with(s.case.as_str()))
            .context("the solo run of a concurrent case")?;
        if solo.tokens != served_now.tokens {
            tally.failures.push(format!(
                "{name}: the concurrent tokens differ from the cold run's"
            ));
        }
    }
    tally.served.extend(banked.into_iter().map(|(s, _)| s));
    Ok(())
}

/// Stop the first engine once its entries are staged, start a second on
/// the SSD tier it wrote, and check a third turn (the next turn, its reply
/// and `added`) restores from disk: the SSD tier when the first engine
/// stopped, and the second engine's load time.
fn ssd_restart(
    args: &BankParityArgs,
    handle: EngineHandle,
    ssd: SsdOptions,
    next: &Case,
    added: &[i64],
    tally: &mut Tally,
) -> Result<(Option<SsdStats>, f64)> {
    let stats = wait_for_staging(&handle)?;
    handle.shutdown().context("stopping the first engine")?;
    mtplx_mlx::mlx_rs::memory::clear_cache().context("clearing MLX's cache")?;
    let (handle, load) = spawn(args, Some(ssd))?;
    let next_reply = banked_tokens(&tally.served, next.name)?;
    let third = Case {
        name: "third-turn-from-ssd",
        prompt: [next.prompt.as_slice(), &next_reply, added].concat(),
        cached: 2 * PREFILL_CHUNK_ROWS,
        source: "ssd",
        reason: None,
    };
    cold_then_banked(&handle, &third, args.max_tokens, tally)?;
    Ok((stats, load))
}

/// Start the engine for `args.mode` with the bank on (and the SSD tier in
/// `ssd`), and wait for the model.
fn spawn(args: &BankParityArgs, ssd: Option<SsdOptions>) -> Result<(EngineHandle, f64)> {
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
    let handle = EngineHandle::spawn_banked(
        args.pack.clone(),
        config,
        BankOptions {
            enabled: true,
            ssd,
            inexact: args.restore == RestoreMode::Inexact,
        },
    )
    .context("starting the engine")?;
    wait_until_ready(&handle)?;
    if let Some(error) = handle.status().session_bank.and_then(|bank| bank.ssd_error) {
        bail!("the SSD tier did not open: {error}");
    }
    Ok((handle, loading.elapsed().as_secs_f64()))
}

/// The text's token ids.
fn token_ids(handle: &EngineHandle, args: &BankParityArgs) -> Result<Vec<i64>> {
    let text = std::fs::read_to_string(&args.text)
        .with_context(|| format!("reading {}", args.text.display()))?;
    let encoding = handle
        .tokenizer()
        .encode(text, false)
        .map_err(|error| anyhow::anyhow!("tokenizing the text: {error}"))?;
    Ok(encoding.get_ids().iter().map(|&id| i64::from(id)).collect())
}

/// The cases after the first turn, given its prompt and the next turn's.
fn later_cases(ids: &[i64], sizes: &Sizes, first: &[i64], continued: Vec<i64>) -> [Case; 4] {
    let c = sizes.c;
    let other = &ids[sizes.other..];
    [
        // The first turn's body ends no forward of the next turn's cold
        // prefill, so it resumes at the last chunk boundary.
        Case {
            name: "next-turn",
            prompt: continued,
            cached: 2 * c,
            source: "ram",
            reason: None,
        },
        // Asked again: the same prompt resumes at its body.
        Case {
            name: "asked-again",
            prompt: first.to_vec(),
            cached: first.len() - 1,
            source: "ram",
            reason: None,
        },
        // Shares a chunk and a half, then other text: resumes at a chunk.
        Case {
            name: "diverges-mid",
            prompt: [&ids[..c + c / 2], &other[..c * 3 / 4]].concat(),
            cached: c,
            source: "ram",
            reason: None,
        },
        // Shares three quarters of a chunk: no exact checkpoint lies below,
        // and it does not continue a stored prompt.
        Case {
            name: "diverges-early",
            prompt: [&ids[..c * 3 / 4], &other[..c / 2]].concat(),
            cached: 0,
            source: "none",
            reason: Some("prefix_divergence_at_token"),
        },
    ]
}

/// `len` tokens of `ids` from `start` on, repeating the text as needed.
fn cyclic(ids: &[i64], start: usize, len: usize) -> Vec<i64> {
    ids.iter().cycle().skip(start).take(len).copied().collect()
}

/// Two long prompts no other case shares a prefix with, each cold and then
/// banked (a miss that takes checkpoints all the way).
fn long_prefills(
    handle: &EngineHandle,
    ids: &[i64],
    tokens: usize,
    tally: &mut Tally,
) -> Result<Vec<Prefill>> {
    let mut prefills = Vec::new();
    for (name, start) in [("long-prefill-a", 101), ("long-prefill-b", 211)] {
        let prompt = cyclic(ids, start, tokens);
        let prompts = [(name, prompt.as_slice())];
        let cold = serve(handle, &prompts, None, 16)?;
        let banked = serve(handle, &prompts, Some(name), 16)?;
        let same = cold[0].0.tokens == banked[0].0.tokens;
        if !same {
            tally
                .failures
                .push(format!("{name}: the banked tokens differ"));
        }
        prefills.push(Prefill {
            case: name.to_owned(),
            prompt_tokens: tokens,
            cold_first_token_ms: cold[0].0.first_token_ms,
            banked_first_token_ms: banked[0].0.first_token_ms,
            same_tokens: same,
            entry: last_entry(handle)?,
        });
        tally
            .served
            .extend(cold.into_iter().chain(banked).map(|(s, _)| s));
    }
    Ok(prefills)
}

/// The bank's report on the entry the last request committed. The engine
/// commits before the request's last event but publishes its status after
/// the round, so this waits for a status with no request running.
fn last_entry(handle: &EngineHandle) -> Result<Option<EntryBytes>> {
    let started = Instant::now();
    loop {
        let status = handle.status();
        if matches!(status.state, EngineState::Ready) && status.active_requests == 0 {
            return Ok(status.session_bank.and_then(|bank| bank.last_entry));
        }
        ensure!(
            started.elapsed() < Duration::from_secs(10),
            "the engine did not go idle within 10 s"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Wait until the engine has staged every entry for the SSD writer.
fn wait_for_staging(handle: &EngineHandle) -> Result<Option<SsdStats>> {
    let started = Instant::now();
    loop {
        let ssd = handle.status().session_bank.and_then(|bank| bank.ssd);
        if ssd.as_ref().is_none_or(|ssd| ssd.pending == 0) {
            return Ok(ssd);
        }
        ensure!(
            started.elapsed() < Duration::from_secs(600),
            "the SSD entries were not staged within 10 minutes"
        );
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// Run the check.
///
/// # Errors
///
/// When the model fails to load, a request fails, or a check fails.
pub fn run(args: &BankParityArgs) -> Result<()> {
    let sizes = Sizes::new(PREFILL_CHUNK_ROWS);
    let ssd = match &args.ssd_dir {
        Some(dir) => {
            let empty = !dir.exists() || dir.read_dir()?.next().is_none();
            ensure!(empty, "--ssd-dir {} is not empty", dir.display());
            Some(SsdOptions {
                dir: dir.clone(),
                write_only: false,
            })
        }
        None => None,
    };
    if args.restore == RestoreMode::Inexact {
        return inexact::run(args, ssd);
    }
    let (handle, load_seconds) = spawn(args, ssd.clone())?;
    let ids = token_ids(&handle, args)?;
    ensure!(
        ids.len() >= sizes.needed(),
        "the text has {} tokens; the cases need {}",
        ids.len(),
        sizes.needed()
    );

    let mut tally = Tally::default();

    // Turn 1: the bank is empty.
    let first = Case {
        name: "first-turn",
        prompt: ids[..sizes.first].to_vec(),
        cached: 0,
        source: "none",
        reason: Some("new_session"),
    };
    cold_then_banked(&handle, &first, args.max_tokens, &mut tally)?;
    let first_turn_entry = last_entry(&handle)?;
    let reply = banked_tokens(&tally.served, first.name)?;

    // The next turn: the first turn, its reply and new tokens.
    let added = sizes.first..sizes.first + sizes.added;
    let continued = [first.prompt.as_slice(), &reply, &ids[added]].concat();
    let cases = later_cases(&ids, &sizes, &first.prompt, continued);
    for case in &cases {
        cold_then_banked(&handle, case, args.max_tokens, &mut tally)?;
    }
    served_together(&handle, &cases, args.max_tokens, &mut tally)?;

    let prefills = if args.prefill_tokens > 0 {
        long_prefills(&handle, &ids, args.prefill_tokens, &mut tally)?
    } else {
        Vec::new()
    };

    // The SSD tier: restart on what the first engine wrote; a third turn
    // finds nothing in RAM and restores from disk.
    let (ssd_stats, ssd_load_seconds) = match ssd {
        Some(ssd) => {
            let added = &ids[sizes.first + sizes.added..sizes.first + 2 * sizes.added];
            let (stats, load) = ssd_restart(args, handle, ssd, &cases[0], added, &mut tally)?;
            (stats, Some(load))
        }
        None => (None, None),
    };

    print_checks(args.mode, load_seconds, &tally.checks, &prefills);
    let report = Report {
        mode: args.mode,
        chunk_rows: sizes.c,
        load_seconds,
        first_turn_entry,
        checks: tally.checks,
        prefills,
        ssd: ssd_stats,
        ssd_load_seconds,
        served: tally.served,
        failures: tally.failures,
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

/// The tokens the banked run of `case` generated.
fn banked_tokens(served: &[Served], case: &str) -> Result<Vec<i64>> {
    served
        .iter()
        .find(|s| s.banked && s.case == case)
        .map(|s| s.tokens.clone())
        .with_context(|| format!("the banked run of {case}"))
}

fn print_checks(mode: Mode, load_seconds: f64, checks: &[Check], prefills: &[Prefill]) {
    println!("mode {mode:?}: loaded in {load_seconds:.1}s");
    println!(
        "  {:<20} {:>5} {:>4} {:>7} {:>8} {:>6} {:>10} {:>10} {:>9} {:>8} {:>8}  reason",
        "case",
        "hit",
        "from",
        "cached",
        "expected",
        "same",
        "cold ttft",
        "bank ttft",
        "restore",
        "cold t/s",
        "bank t/s"
    );
    for c in checks {
        println!(
            "  {:<20} {:>5} {:>4} {:>7} {:>8} {:>6} {:>8.1}ms {:>8.1}ms {:>7.1}ms {:>8.1} {:>8.1}  {}",
            c.case,
            c.hit,
            c.source,
            c.cached_tokens,
            c.expected_cached_tokens,
            c.same_tokens,
            c.cold_first_token_ms,
            c.banked_first_token_ms,
            c.restore_ms,
            c.cold_decode_tok_s,
            c.banked_decode_tok_s,
            c.miss_reason.as_deref().unwrap_or("-")
        );
    }
    for p in prefills {
        println!(
            "  {:<20} {} tokens: cold {:.1}ms, banked {:.1}ms, same {}",
            p.case, p.prompt_tokens, p.cold_first_token_ms, p.banked_first_token_ms, p.same_tokens
        );
    }
}
