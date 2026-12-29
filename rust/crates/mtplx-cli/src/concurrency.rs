//! `mtplx-rs concurrency`: serve a results file's prompts through the engine
//! thread one at a time, then together, and check that every request got the
//! tokens it got alone. Prints both runs' timings.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use clap::Args;
use mtplx_engine::{
    BankOptions, BankStats, DecodeBatching, EngineConfig, EngineHandle, EngineState, EngineStatus,
    Event, Identity, Priority, Request, SamplingParams, SessionKey,
};
use serde::Serialize;

use crate::parity::{Prompt, read_prompts};

#[derive(Args)]
pub struct ConcurrencyArgs {
    /// The model pack directory.
    #[arg(long)]
    pack: PathBuf,
    /// A results file (`reference.py --out` or `mtplx-rs parity --out`) whose
    /// prompts to serve.
    #[arg(long)]
    prompts: PathBuf,
    /// Only these cases (repeatable); default every case in the file.
    #[arg(long = "case")]
    cases: Vec<String>,
    /// Serve each prompt this many times in the concurrent run.
    #[arg(long, default_value_t = 1)]
    copies: usize,
    /// Submit the concurrent run's requests this far apart, so later ones
    /// arrive while earlier ones prefill or decode.
    #[arg(long, default_value_t = 0)]
    stagger_ms: u64,
    /// Most tokens to generate per request.
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Serve greedy requests with MTP drafts of up to this many tokens.
    #[arg(long, default_value_t = 0)]
    mtp_depth: usize,
    /// Serve greedy requests with block-drafter rounds this many rows wide.
    #[arg(long, default_value_t = 0, conflicts_with = "mtp_depth")]
    block_width: usize,
    /// How decode rounds run one-token lanes: `interleave` (one forward per
    /// lane), `row-stable` (one forward, solo numerics) or `stock` (one
    /// forward, MLX's multi-row kernels). Default: the
    /// `MTPLX_BATCHED_DECODE` and `MTPLX_ROW_STABLE_BATCHED_DECODE` switches.
    #[arg(long, value_parser = parse_batching)]
    batching: Option<DecodeBatching>,
    /// Serve with the session bank on, each case in its own session: the
    /// solo runs commit, so the concurrent run's requests restore from the
    /// bank and must still get their solo tokens.
    #[arg(long)]
    session_bank: bool,
    /// Write every request's tokens and timings here as JSON.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

fn parse_batching(word: &str) -> std::result::Result<DecodeBatching, String> {
    DecodeBatching::parse(word)
        .ok_or_else(|| format!("{word:?}: expected interleave, row-stable or stock"))
}

/// One request of a run.
#[derive(Debug, Serialize)]
struct Served {
    case: String,
    copy: usize,
    prompt_tokens: usize,
    tokens: Vec<i64>,
    finish: String,
    /// From submission to the first token.
    first_token_ms: Option<f64>,
    /// From submission to the end.
    total_ms: f64,
    /// After the first token.
    decode_tokens_per_second: Option<f64>,
}

#[derive(Debug, Serialize)]
struct Run {
    wall_seconds: f64,
    tokens: usize,
    tokens_per_second: f64,
    requests: Vec<Served>,
}

#[derive(Debug, Serialize)]
struct Report {
    mtp_depth: usize,
    block_width: usize,
    stagger_ms: u64,
    batching: DecodeBatching,
    /// Decode forwards that ran two or more one-token lanes.
    batched_forwards: u64,
    /// MTP rounds that ran two or more lanes together; block lanes are
    /// never batched.
    batched_mtp_rounds: u64,
    largest_batch: usize,
    solo: Run,
    concurrent: Run,
    /// Concurrent requests whose tokens differ from their case's solo tokens.
    mismatches: Vec<String>,
    scheduler: serde_json::Value,
    /// The session bank after the run, when it was on.
    session_bank: Option<BankStats>,
}

/// The session of `prompt`'s case, when the bank is on.
fn session_of(prompt: &Prompt, banked: bool) -> Option<SessionKey> {
    banked.then(|| SessionKey {
        named: Some((
            format!("concurrency-{}", prompt.name),
            "header.x-mtplx-session-id".to_owned(),
        )),
        identity: Identity::new(),
        bypass: None,
        inexact: None,
    })
}

/// A request to submit `delay` after the run starts.
struct Planned<'a> {
    prompt: &'a Prompt,
    copy: usize,
    delay: Duration,
}

/// Where a submitted request stands.
struct Progress {
    submitted: Instant,
    first_token: Option<Instant>,
    tokens: Vec<i64>,
    finished: Option<(Instant, String)>,
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn ratio(tokens: usize, seconds: f64) -> f64 {
    let tokens = u32::try_from(tokens).map_or(f64::from(u32::MAX), f64::from);
    if seconds > 0.0 { tokens / seconds } else { 0.0 }
}

/// Submit `plan`'s requests at their delays and wait for every one to end.
fn serve(
    handle: &EngineHandle,
    plan: &[Planned<'_>],
    max_tokens: usize,
    stop_ids: Option<&BTreeSet<i64>>,
    banked: bool,
) -> Result<Run> {
    let (events, received) = mpsc::channel::<(usize, Event)>();
    let started = Instant::now();
    let mut progress: Vec<Option<Progress>> = plan.iter().map(|_| None).collect();
    let mut next = 0;
    let mut done = 0;
    while done < plan.len() {
        while next < plan.len() && started.elapsed() >= plan[next].delay {
            let index = next;
            let sender = events.clone();
            progress[index] = Some(Progress {
                submitted: Instant::now(),
                first_token: None,
                tokens: Vec::new(),
                finished: None,
            });
            handle
                .submit(Request {
                    prompt: plan[index].prompt.ids.clone(),
                    max_tokens,
                    stop_ids: stop_ids.cloned(),
                    sampling: SamplingParams::greedy(),
                    priority: Priority::Normal,
                    logprobs_top_k: None,
                    sink: Box::new(move |event| sender.send((index, event)).is_ok()),
                    cancelled: Box::new(|| false),
                    pressure_abort: None,
                    session: session_of(plan[index].prompt, banked),
                    policy: None,
                    score_top_k: None,
                    vision: None,
                    constraint: None,
                    prefill_chunk_tokens: None,
                    prefill_guard: None,
                })
                .context("submitting a request")?;
            next += 1;
        }
        let wait = plan.get(next).map_or(Duration::from_secs(600), |planned| {
            planned.delay.saturating_sub(started.elapsed())
        });
        let (index, event) = match received.recv_timeout(wait) {
            Ok(received) => received,
            Err(RecvTimeoutError::Timeout) if next < plan.len() => continue,
            Err(RecvTimeoutError::Timeout) => bail!("no event for ten minutes"),
            Err(RecvTimeoutError::Disconnected) => bail!("the engine thread went away"),
        };
        let Some(request) = progress[index].as_mut() else {
            bail!("an event for request {index}, which was not submitted");
        };
        let now = Instant::now();
        match event {
            Event::Token(token) => {
                request.first_token.get_or_insert(now);
                request.tokens.push(token);
            }
            Event::Done(generation) => {
                if generation.tokens != request.tokens {
                    bail!("request {index}: the streamed tokens differ from the generation's");
                }
                let finish = serde_json::to_value(generation.finish_reason)?
                    .as_str()
                    .unwrap_or_default()
                    .to_owned();
                request.finished = Some((now, finish));
                done += 1;
            }
            Event::Failed(message) => bail!("{} failed: {message}", plan[index].prompt.name),
        }
    }
    let wall = started.elapsed().as_secs_f64();
    let requests: Vec<Served> = plan
        .iter()
        .zip(progress)
        .filter_map(|(planned, progress)| {
            let progress = progress?;
            let (end, finish) = progress.finished?;
            let decode = progress.first_token.and_then(|first| {
                let seconds = end.duration_since(first).as_secs_f64();
                (progress.tokens.len() > 1 && seconds > 0.0)
                    .then(|| ratio(progress.tokens.len() - 1, seconds))
            });
            Some(Served {
                case: planned.prompt.name.clone(),
                copy: planned.copy,
                prompt_tokens: planned.prompt.ids.len(),
                first_token_ms: progress
                    .first_token
                    .map(|first| millis(first.duration_since(progress.submitted))),
                total_ms: millis(end.duration_since(progress.submitted)),
                decode_tokens_per_second: decode,
                tokens: progress.tokens,
                finish,
            })
        })
        .collect();
    let tokens = requests.iter().map(|served| served.tokens.len()).sum();
    Ok(Run {
        wall_seconds: wall,
        tokens,
        tokens_per_second: ratio(tokens, wall),
        requests,
    })
}

pub(crate) fn wait_until_ready(handle: &EngineHandle) -> Result<()> {
    let started = Instant::now();
    loop {
        match handle.status().state {
            EngineState::Ready => {
                eprintln!("loaded in {:.1}s", started.elapsed().as_secs_f64());
                return Ok(());
            }
            EngineState::Failed(message) => bail!("the model failed to load: {message}"),
            EngineState::Stopped => bail!("the engine stopped"),
            EngineState::Loading | EngineState::Busy => {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

fn print_status(status: &EngineStatus) {
    println!(
        "scheduler: {} admitted, {} prefill chunks, {} decode rounds, {} prefill preemptions, \
         {} batched forwards, {} batched MTP rounds (largest {})",
        status.scheduler.admitted,
        status.scheduler.prefill_chunks,
        status.scheduler.decode_rounds,
        status.scheduler.prefill_preemptions,
        status.batched_forwards,
        status.batched_mtp_rounds,
        status.largest_batch
    );
    if let Some(bank) = &status.session_bank {
        println!(
            "session bank: {} hits, {} misses, {} entries",
            bank.hits, bank.misses, bank.entries
        );
    }
}

fn print_run(label: &str, run: &Run) {
    println!(
        "{label}: {} requests, {} tokens in {:.2}s ({:.1} tok/s)",
        run.requests.len(),
        run.tokens,
        run.wall_seconds,
        run.tokens_per_second
    );
    println!(
        "  {:<28} {:>6} {:>7} {:>9} {:>9} {:>8}  finish",
        "case", "prompt", "tokens", "first ms", "total ms", "tok/s"
    );
    for served in &run.requests {
        println!(
            "  {:<28} {:>6} {:>7} {:>9} {:>9.0} {:>8}  {}",
            format!("{}#{}", served.case, served.copy),
            served.prompt_tokens,
            served.tokens.len(),
            served
                .first_token_ms
                .map_or_else(|| "-".into(), |ms| format!("{ms:.0}")),
            served.total_ms,
            served
                .decode_tokens_per_second
                .map_or_else(|| "-".into(), |rate| format!("{rate:.1}")),
            served.finish
        );
    }
}

/// Serve each prompt with nothing else running, one after another.
fn serve_alone(
    handle: &EngineHandle,
    prompts: &[Prompt],
    max_tokens: usize,
    stop_ids: Option<&BTreeSet<i64>>,
    banked: bool,
) -> Result<Run> {
    let mut wall_seconds = 0.0;
    let mut requests = Vec::new();
    for prompt in prompts {
        let plan = [Planned {
            prompt,
            copy: 0,
            delay: Duration::ZERO,
        }];
        let run = serve(handle, &plan, max_tokens, stop_ids, banked)?;
        wall_seconds += run.wall_seconds;
        requests.extend(run.requests);
    }
    let tokens = requests.iter().map(|served| served.tokens.len()).sum();
    Ok(Run {
        wall_seconds,
        tokens,
        tokens_per_second: ratio(tokens, wall_seconds),
        requests,
    })
}

/// Every concurrent request whose tokens differ from its case's solo tokens,
/// with where they part.
fn mismatches(solo: &Run, concurrent: &Run) -> Vec<String> {
    concurrent
        .requests
        .iter()
        .filter_map(|served| {
            let alone = solo
                .requests
                .iter()
                .find(|alone| alone.case == served.case)?;
            if alone.tokens == served.tokens {
                return None;
            }
            let at = alone
                .tokens
                .iter()
                .zip(&served.tokens)
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| alone.tokens.len().min(served.tokens.len()));
            Some(format!(
                "{}#{}: differs from its solo tokens at {at} ({} vs {} tokens)",
                served.case,
                served.copy,
                served.tokens.len(),
                alone.tokens.len()
            ))
        })
        .collect()
}

/// Serve the prompts alone, then together; fail when any concurrent request
/// got other tokens than its solo run.
///
/// # Errors
///
/// Fails when the pack or file cannot be read, a request fails, or tokens
/// differ.
pub fn run(args: &ConcurrencyArgs) -> Result<()> {
    if args.copies == 0 {
        bail!("--copies must be at least 1");
    }
    let (prompts, stop_ids) = read_prompts(&args.prompts, &args.cases)?;
    if prompts.is_empty() {
        bail!("{} has no prompts", args.prompts.display());
    }
    let stop_ids: Option<BTreeSet<i64>> = stop_ids.map(|ids| ids.into_iter().collect());
    let batching = args.batching.unwrap_or_else(DecodeBatching::from_env);
    let handle = EngineHandle::spawn_banked(
        args.pack.clone(),
        EngineConfig {
            mtp_depth: args.mtp_depth,
            block_width: args.block_width,
            batching,
            ..EngineConfig::default()
        },
        BankOptions {
            enabled: args.session_bank,
            ssd: None,
            inexact: false,
        },
    )
    .with_context(|| format!("starting the engine for {}", args.pack.display()))?;
    wait_until_ready(&handle)?;

    let solo = serve_alone(
        &handle,
        &prompts,
        args.max_tokens,
        stop_ids.as_ref(),
        args.session_bank,
    )?;
    let stagger = Duration::from_millis(args.stagger_ms);
    let plan: Vec<Planned<'_>> = (0..args.copies)
        .flat_map(|copy| prompts.iter().map(move |prompt| (copy, prompt)))
        .zip(0u32..)
        .map(|((copy, prompt), index)| Planned {
            prompt,
            copy,
            delay: stagger * index,
        })
        .collect();
    let concurrent = serve(
        &handle,
        &plan,
        args.max_tokens,
        stop_ids.as_ref(),
        args.session_bank,
    )?;

    let mismatches = mismatches(&solo, &concurrent);
    print_run("solo", &solo);
    print_run("concurrent", &concurrent);
    let status = handle.status();
    print_status(&status);
    let report = Report {
        mtp_depth: args.mtp_depth,
        block_width: args.block_width,
        stagger_ms: args.stagger_ms,
        batching,
        batched_forwards: status.batched_forwards,
        batched_mtp_rounds: status.batched_mtp_rounds,
        largest_batch: status.largest_batch,
        solo,
        concurrent,
        mismatches,
        scheduler: serde_json::to_value(status.scheduler)?,
        session_bank: status.session_bank,
    };
    if let Some(path) = &args.json_out {
        std::fs::write(path, serde_json::to_string_pretty(&report)? + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
    }
    if report.mismatches.is_empty() {
        println!(
            "identical: all {} concurrent requests got their solo tokens",
            report.concurrent.requests.len()
        );
        Ok(())
    } else {
        for mismatch in &report.mismatches {
            println!("MISMATCH {mismatch}");
        }
        bail!(
            "{} requests differ from their solo tokens",
            report.mismatches.len()
        )
    }
}
