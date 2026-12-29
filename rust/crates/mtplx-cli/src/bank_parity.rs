//! `mtplx-rs bank-parity`: check that a request restored from the session
//! bank gets the tokens it gets from a cold prefill, in one decoding mode.
//!
//! Prompts are cut from one long text's token ids, so they share prefixes of
//! chosen lengths (in units of the prefill chunk, [`PREFILL_CHUNK_ROWS`]): a
//! first turn ending `--first-tail` rows past two chunks (its prompt is
//! `2 * chunk + first_tail` tokens), its continuation (the next turn of the
//! conversation), the first turn asked again, a prompt that diverges past the
//! first chunk, one that diverges inside it, and the continuation and the
//! divergent prompt served together. Each runs cold first (no session), then
//! in a session; the banked run must give the cold run's tokens and resume
//! where the bank's grid allows. Each case's expected resume position follows
//! the width the engine's prefill actually runs at: it is computed from
//! `mtplx_bank::spans`' plan for the two prompts' bodies, so a first tail the
//! engine merges into the chunk before it is expected where the merged grid
//! resumes, not at a plain chunk boundary.
//!
//! It also times a long prefill with and without the bank taking
//! checkpoints, and with `--ssd-dir` it restarts the engine on the SSD tier
//! the first engine wrote, where a third turn must restore from disk.
//!
//! With `--restore inexact` it turns inexact restores on and serves the
//! conversations of [`inexact`] instead.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use clap::{Args, ValueEnum};
use mtplx_bank::common_prefix;
use mtplx_bank::spans::{PrefillWidth, ends_agree_through, spans};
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
    /// Rows past two prefill chunks the first turn ends at (its prompt is
    /// `2 * chunk + first_tail` tokens). The default, half a chunk, never
    /// merges; 1 to 512 rows past two 2,048-row chunks make a body whose tail
    /// the engine's prefill merges into the chunk before it.
    #[arg(long, default_value_t = PREFILL_CHUNK_ROWS / 2)]
    first_tail: usize,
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
    /// Rows past two chunks the first turn ends at (`--first-tail`).
    first_tail: usize,
    /// The width the engine's prefill runs at.
    prefill_width: PrefillWidth,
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

/// The cases' lengths: the first turn is two chunks and `first_tail` rows,
/// the rest in units of the prefill chunk `c`.
struct Sizes {
    c: usize,
    /// The first turn: two chunks and `first_tail` rows.
    first: usize,
    /// New tokens each later turn adds.
    added: usize,
    /// Where unrelated text is cut from.
    other: usize,
}

impl Sizes {
    fn new(c: usize, first_tail: usize) -> Self {
        Self {
            c,
            first: 2 * c + first_tail,
            added: c / 8,
            other: 3 * c + c / 2,
        }
    }

    /// Tokens the text must hold.
    fn needed(&self) -> usize {
        (self.other + self.c * 3 / 4).max(self.first + 2 * self.added)
    }
}

/// A prompt's body: its length minus one, the token position a full restore
/// of it reaches.
fn body(prompt: &[i64]) -> usize {
    prompt.len() - 1
}

/// Where a banked run of the later prompt resumes from checkpoints the
/// earlier prompt's prefill left at its own forward ends: the largest end `e`
/// of `spans(later_body, width)` with `e <= matched` and
/// `ends_agree_through` on the two bodies' spans, or 0 when there is none.
fn resume_at(width: PrefillWidth, earlier_body: usize, later_body: usize, matched: usize) -> usize {
    let earlier = spans(earlier_body, width);
    let later = spans(later_body, width);
    later
        .iter()
        .map(|&(_, end)| end)
        .filter(|&end| end <= matched && ends_agree_through(&earlier, &later, end))
        .max()
        .unwrap_or(0)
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
                pressure_abort: None,
                session: session.cloned(),
                policy: None,
                score_top_k: None,
                vision: None,
                constraint: None,
                prefill_chunk_tokens: None,
                prefill_guard: None,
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

/// Stop the first engine once its entries are staged, and start a second on
/// the SSD tier it wrote: the SSD tier when the first engine stopped, and the
/// second engine's load time.
fn restart_on_ssd(
    args: &BankParityArgs,
    handle: EngineHandle,
    ssd: SsdOptions,
) -> Result<(Option<SsdStats>, f64, EngineHandle)> {
    let stats = wait_for_staging(&handle)?;
    handle.shutdown().context("stopping the first engine")?;
    mtplx_mlx::mlx_rs::memory::clear_cache().context("clearing MLX's cache")?;
    let (handle, load) = spawn(args, Some(ssd))?;
    Ok((stats, load, handle))
}

/// Check a third turn (the next turn, its reply and `added`) on the engine
/// restarted on the SSD tier restores from disk. The third turn continues the
/// next turn's stored entry, its prompt and its reply; the expected resume
/// follows the engine's grid over the two prompts' bodies.
fn ssd_restart(
    args: &BankParityArgs,
    handle: &EngineHandle,
    next: &Case,
    next_reply: &[i64],
    added: &[i64],
    width: PrefillWidth,
    tally: &mut Tally,
) -> Result<()> {
    let third_prompt = [next.prompt.as_slice(), next_reply, added].concat();
    let stored = [next.prompt.as_slice(), next_reply].concat();
    let matched = common_prefix(&stored, &third_prompt);
    let third_body = body(&third_prompt);
    let third = Case {
        name: "third-turn-from-ssd",
        prompt: third_prompt,
        cached: resume_at(width, body(&next.prompt), third_body, matched),
        source: "ssd",
        reason: None,
    };
    cold_then_banked(handle, &third, args.max_tokens, tally)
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

/// The cases after the first turn, given its prompt, the reply its banked
/// run generated, the next turn's prompt and the width the engine's prefill
/// runs at. The expected resumes follow `resume_at` over the bodies' spans,
/// except `diverges-early`, which matches no stored prompt's grid.
fn later_cases(
    ids: &[i64],
    sizes: &Sizes,
    width: PrefillWidth,
    first: &[i64],
    continued: Vec<i64>,
    reply: &[i64],
) -> [Case; 4] {
    let c = sizes.c;
    let other = &ids[sizes.other..];
    // The first turn's stored entry: its prompt and the reply it generated.
    let stored = [first, reply].concat();
    // The next turn continues the stored entry, so the two prompts match for
    // the entry's whole length; the expected resume is where the engine's
    // grid allows within the matched prefix.
    let matched = common_prefix(&stored, &continued);
    let next_body = body(&continued);
    // Asked again: the same prompt resumes at its body, which the grid agrees
    // with.
    let again = body(first);
    assert_eq!(resume_at(width, again, again, first.len()), again);
    // Shares a chunk and a half, then other text: resumes at a chunk, which
    // the grid agrees with.
    let diverges_mid = [&ids[..c + c / 2], &other[..c * 3 / 4]].concat();
    assert_eq!(
        resume_at(width, body(first), body(&diverges_mid), c + c / 2),
        c
    );
    [
        Case {
            name: "next-turn",
            prompt: continued,
            cached: resume_at(width, body(first), next_body, matched),
            source: "ram",
            reason: None,
        },
        Case {
            name: "asked-again",
            prompt: first.to_vec(),
            cached: again,
            source: "ram",
            reason: None,
        },
        Case {
            name: "diverges-mid",
            prompt: diverges_mid,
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

/// The SSD tier `--ssd-dir` names, when given: its directory must be new or
/// empty, so the restart reads only what this run writes.
fn ssd_options(dir: Option<&Path>) -> Result<Option<SsdOptions>> {
    let Some(dir) = dir else {
        return Ok(None);
    };
    let empty = !dir.exists() || dir.read_dir()?.next().is_none();
    ensure!(empty, "--ssd-dir {} is not empty", dir.display());
    Ok(Some(SsdOptions {
        dir: dir.to_path_buf(),
        write_only: false,
        min_prefix_tokens: 0,
    }))
}

/// The first turn served cold, then in the parity session against the empty
/// bank: its case, the entry the banked run committed, and the tokens that
/// run generated.
fn first_turn(
    handle: &EngineHandle,
    ids: &[i64],
    sizes: &Sizes,
    max_tokens: usize,
    tally: &mut Tally,
) -> Result<(Case, Option<EntryBytes>, Vec<i64>)> {
    let first = Case {
        name: "first-turn",
        prompt: ids[..sizes.first].to_vec(),
        cached: 0,
        source: "none",
        reason: Some("new_session"),
    };
    cold_then_banked(handle, &first, max_tokens, tally)?;
    let entry = last_entry(handle)?;
    let reply = banked_tokens(&tally.served, first.name)?;
    Ok((first, entry, reply))
}

/// Run the check.
///
/// # Errors
///
/// When the model fails to load, a request fails, or a check fails.
pub fn run(args: &BankParityArgs) -> Result<()> {
    ensure!(
        (1..PREFILL_CHUNK_ROWS).contains(&args.first_tail),
        "--first-tail must be from 1 to {}, got {}",
        PREFILL_CHUNK_ROWS - 1,
        args.first_tail
    );
    let sizes = Sizes::new(PREFILL_CHUNK_ROWS, args.first_tail);
    let ssd = ssd_options(args.ssd_dir.as_deref())?;
    if args.restore == RestoreMode::Inexact {
        return inexact::run(args, ssd);
    }
    let (handle, load_seconds) = spawn(args, ssd.clone())?;
    let width = handle
        .status()
        .prefill_width
        .context("the engine did not report its prefill width")?;
    let ids = token_ids(&handle, args)?;
    ensure!(
        ids.len() >= sizes.needed(),
        "the text has {} tokens; the cases need {}",
        ids.len(),
        sizes.needed()
    );

    let mut tally = Tally::default();

    // Turn 1: the bank is empty.
    let (first, first_turn_entry, reply) =
        first_turn(&handle, &ids, &sizes, args.max_tokens, &mut tally)?;

    // The next turn: the first turn, its reply and new tokens.
    let added = sizes.first..sizes.first + sizes.added;
    let continued = [first.prompt.as_slice(), &reply, &ids[added]].concat();
    let cases = later_cases(&ids, &sizes, width, &first.prompt, continued, &reply);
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
            let next_reply = banked_tokens(&tally.served, cases[0].name)?;
            let (stats, load, handle) = restart_on_ssd(args, handle, ssd)?;
            ssd_restart(
                args,
                &handle,
                &cases[0],
                &next_reply,
                added,
                width,
                &mut tally,
            )?;
            (stats, Some(load))
        }
        None => (None, None),
    };

    print_checks(args.mode, load_seconds, width, &tally.checks, &prefills);
    let report = Report {
        mode: args.mode,
        chunk_rows: sizes.c,
        first_tail: args.first_tail,
        prefill_width: width,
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

fn print_checks(
    mode: Mode,
    load_seconds: f64,
    width: PrefillWidth,
    checks: &[Check],
    prefills: &[Prefill],
) {
    println!(
        "mode {mode:?}: loaded in {load_seconds:.1}s; prefill width {} rows (pinned: {}, coalesce: {})",
        width.chunk, width.pinned, width.coalesce
    );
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A width that holds its chunk: a pinned knob refuses the tail merge.
    fn pinned() -> PrefillWidth {
        PrefillWidth {
            chunk: PREFILL_CHUNK_ROWS,
            pinned: true,
            coalesce: true,
        }
    }

    /// Today's sizes at the default width: plain chunks, so the next turn
    /// resumes at two chunks, as it always expected.
    #[test]
    fn default_first_tail_resumes_at_two_chunks() {
        let width = PrefillWidth::default();
        let sizes = Sizes::new(PREFILL_CHUNK_ROWS, PREFILL_CHUNK_ROWS / 2);
        assert_eq!(sizes.first, 5120);
        let first_body = 5119;
        let next_body = 5119 + 64 + 256;
        let matched = 5184;
        assert_eq!(sizes.first - 1, first_body);
        assert_eq!(sizes.added, 256);
        assert_eq!(next_body, 5439);
        assert_eq!(matched, 5184);
        assert_eq!(
            resume_at(width, first_body, next_body, matched),
            2 * PREFILL_CHUNK_ROWS
        );
    }

    /// A first tail the default width merges into the chunk before it: the
    /// next turn's grid stops at the first chunk, while a pinned width's
    /// plain chunks reach the second.
    #[test]
    fn merged_first_tail_changes_where_the_grid_resumes() {
        let sizes = Sizes::new(PREFILL_CHUNK_ROWS, 256);
        let first_body = sizes.first - 1;
        assert_eq!(first_body, 4351);
        let width = PrefillWidth::default();
        // The merged body's spans end 2048 and 4351.
        let ends: Vec<usize> = spans(first_body, width)
            .into_iter()
            .map(|(_, end)| end)
            .collect();
        assert_eq!(ends, vec![2048, 4351]);
        let next_body = first_body + 64 + sizes.added;
        let matched = sizes.first + 64;
        assert_eq!(next_body, 4671);
        assert_eq!(matched, 4416);
        // The next body's spans end 2048, 4096 and 4671.
        let ends: Vec<usize> = spans(next_body, width)
            .into_iter()
            .map(|(_, end)| end)
            .collect();
        assert_eq!(ends, vec![2048, 4096, 4671]);
        // The earlier body's second forward ends at 4351, not 4096, so the
        // grid agrees only through 2048.
        assert_eq!(resume_at(width, first_body, next_body, matched), 2048);
        // A pinned width refuses the merge, so both bodies' spans end 2048,
        // 4096 and 4351, and the grid reaches 4096.
        let ends: Vec<usize> = spans(first_body, pinned())
            .into_iter()
            .map(|(_, end)| end)
            .collect();
        assert_eq!(ends, vec![2048, 4096, 4351]);
        assert_eq!(resume_at(pinned(), first_body, next_body, matched), 4096);
    }

    /// Asked again with a merged first tail: the whole prompt matches, so
    /// both widths resume at the body's end.
    #[test]
    fn asked_again_with_merged_first_tail() {
        assert_eq!(resume_at(PrefillWidth::default(), 4351, 4351, 4352), 4351);
        assert_eq!(resume_at(pinned(), 4351, 4351, 4352), 4351);
    }

    /// The diverges-early shape with a merged first tail: the later body's
    /// first span end lies past the matched prefix, so nothing resumes.
    #[test]
    fn diverges_early_with_merged_first_tail() {
        assert_eq!(resume_at(PrefillWidth::default(), 4351, 2559, 1536), 0);
        assert_eq!(resume_at(pinned(), 4351, 2559, 1536), 0);
    }
}
