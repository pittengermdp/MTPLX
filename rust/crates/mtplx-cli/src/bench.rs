//! `mtplx-rs bench`: the `mtplx bench` actions that need no model in this
//! process, answering as the Python CLI does.

use std::path::PathBuf;
use std::process::ExitCode;

use mtplx_bench::compare::{CompareArgs, compare_envelopes};
use mtplx_bench::run::{Plan, RunOptions};
use mtplx_bench::{aime_report, aime_run, pyjson, serve};

use crate::client::ServerArgs;

#[derive(clap::Args)]
pub struct BenchArgs {
    #[command(subcommand)]
    action: BenchAction,
}

#[derive(clap::Subcommand)]
enum BenchAction {
    /// Compare two run envelopes (or two `bench nightly` reports) row by
    /// row: tok/s and its change, the late/early decode ratio, and the gates.
    /// Exits 5 when a gate fails.
    Compare(CompareCli),
    /// Run a prompt suite against a running server (`--harness http`): one
    /// streamed chat completion per prompt, written as records.jsonl,
    /// decode-trace.jsonl and envelope.json. Exits 4 when a validator fails,
    /// 5 when a request or an asked-for strict gate fails.
    Run(Box<RunCli>),
    /// Smoke-check a running server: `GET /health` and `GET /metrics`.
    /// Exits 5 unless /health answers ok.
    Serve(ServeCli),
    /// Run the AIME 2026 benchmark against a running server from this
    /// process: the 30 questions one at a time with thinking on, each graded
    /// on its visible answer. Rows and the summary go to
    /// `~/.mtplx/benchmarks/aime/<run_id>.jsonl`; Ctrl-C cancels.
    Aime(AimeCli),
}

/// `bench run --harness`: Python's `depth-sweep` and `direct-http` load the
/// model themselves; here the only harness is a running server.
#[derive(Clone, Copy, clap::ValueEnum)]
enum Harness {
    /// The `http` harness.
    Auto,
    /// Streamed requests to `--url`.
    Http,
}

#[derive(clap::Args)]
struct RunCli {
    #[command(flatten)]
    server: ServerArgs,
    /// A key for an authenticated server, sent as a bearer token.
    #[arg(long)]
    api_key: Option<String>,
    /// Read the key from this file instead.
    #[arg(long)]
    api_key_file: Option<PathBuf>,
    /// The benchmark harness.
    #[arg(long, value_enum, default_value = "auto")]
    harness: Harness,
    /// The model to name in requests; the server's first model by default.
    #[arg(long)]
    model: Option<String>,
    /// A packaged prompt suite (`default`, `flappy`, `long_code`, ...) or a `.jsonl` path.
    #[arg(long, default_value = "default")]
    suite: String,
    /// The run id; `cli-bench-{suite}-{YYYYmmdd-HHMMSS}` by default.
    #[arg(long)]
    run_id: Option<String>,
    /// Where runs go (each in a folder named by its id).
    #[arg(long, default_value = "outputs/cli/bench")]
    output_dir: PathBuf,
    /// The records file; records.jsonl in the run's folder by default.
    #[arg(long, alias = "out")]
    output: Option<PathBuf>,
    /// The token budget per prompt (a prompt's own smaller budget wins).
    #[arg(long, default_value_t = 128)]
    max_tokens: u64,
    /// Run only the first N prompts.
    #[arg(long)]
    limit: Option<usize>,
    /// The first prompt's seed; each later prompt adds its index (42 by default).
    #[arg(long)]
    seed: Option<i64>,
    /// Sampling temperature (the server's default for the model when not given).
    #[arg(long)]
    temperature: Option<f64>,
    /// Top-p (the server's default when not given).
    #[arg(long)]
    top_p: Option<f64>,
    /// Top-k (the server's default when not given).
    #[arg(long)]
    top_k: Option<u64>,
    /// The decode-trace bucket width, in seconds.
    #[arg(long, default_value_t = 1.0)]
    trace_interval_s: f64,
    #[command(flatten)]
    gates: GateCli,
    #[command(flatten)]
    fan: FanCli,
    /// Print the plan and run nothing.
    #[arg(long)]
    dry_run: bool,
}

#[derive(clap::Args)]
struct GateCli {
    /// Gate on sustained speed (50 tok/s), decay and telemetry; a client
    /// cannot read telemetry, so this gate fails.
    #[arg(long)]
    strict: bool,
    /// Gate on the cold 55 tok/s floor.
    #[arg(long)]
    strict_cold: bool,
}

#[derive(clap::Args)]
struct FanCli {
    /// Mark the run as fan-controlled.
    #[arg(long, alias = "max")]
    fanmax: bool,
    /// Mark the run as a no-fan candidate (the default; accepted for Python's CLI).
    #[arg(long)]
    no_fanmax: bool,
}

#[derive(clap::Args)]
struct ServeCli {
    #[command(flatten)]
    server: ServerArgs,
    /// The suite the report names (multiturn-flappy by default).
    #[arg(long)]
    suite: Option<String>,
    /// The turns the report names.
    #[arg(long, default_value_t = 5)]
    turns: i64,
}

#[derive(clap::Args)]
struct AimeCli {
    #[command(flatten)]
    server: ServerArgs,
    /// A key for an authenticated server, sent as a bearer token.
    #[arg(long)]
    api_key: Option<String>,
    /// Read the key from this file instead.
    #[arg(long)]
    api_key_file: Option<PathBuf>,
    /// Run the first 5 questions only.
    #[arg(long)]
    quick: bool,
    /// Also print the summary as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct CompareCli {
    /// Baseline envelope or nightly summary.
    #[arg(long)]
    before: Option<String>,
    /// Candidate envelope or nightly summary.
    #[arg(long)]
    after: Option<String>,
    /// Also write the report here.
    #[arg(long, alias = "out")]
    output: Option<String>,
    /// Gate rows labelled flappy, 10k or 6k on sustained speed (45 tok/s) and
    /// decay (last 64 tokens at least 0.85 of the first 64).
    #[arg(long)]
    strict: bool,
    /// Gate rows labelled cold on 59 tok/s and on the regression tolerance.
    #[arg(long)]
    strict_cold: bool,
    /// Gate every row on its exactness smoke.
    #[arg(long)]
    strict_exactness: bool,
    /// The slowdown, in percent, a cold row may show under --strict-cold.
    #[arg(long, default_value_t = 2.0)]
    cold_regression_tolerance_pct: f64,
}

/// Runs a `bench` action and returns its exit status.
pub fn run(args: &BenchArgs) -> ExitCode {
    match &args.action {
        BenchAction::Compare(cli) => compare(cli),
        BenchAction::Run(cli) => bench_run(cli),
        BenchAction::Serve(cli) => bench_serve(cli),
        BenchAction::Aime(cli) => bench_aime(cli),
    }
}

/// A message on stderr and status 1.
fn fail(message: &str) -> ExitCode {
    eprintln!("{message}");
    ExitCode::from(1)
}

/// `--api-key`, else the key in `--api-key-file`.
fn api_key(key: Option<&String>, file: Option<&PathBuf>) -> Result<Option<String>, String> {
    if key.is_some() {
        return Ok(key.cloned());
    }
    let Some(path) = file else {
        return Ok(None);
    };
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(Some(text.trim().to_owned()).filter(|key| !key.is_empty()))
}

fn bench_run(cli: &RunCli) -> ExitCode {
    let _ = (cli.harness, cli.fan.no_fanmax);
    let api_key = match api_key(cli.api_key.as_ref(), cli.api_key_file.as_ref()) {
        Ok(key) => key,
        Err(message) => return fail(&message),
    };
    let options = RunOptions {
        base: cli.server.base(),
        api_key,
        model: cli.model.clone(),
        suite: cli.suite.clone(),
        run_id: cli.run_id.clone(),
        output_dir: Some(cli.output_dir.clone()),
        output: cli.output.clone(),
        max_tokens: cli.max_tokens,
        limit: cli.limit,
        seed: cli.seed,
        temperature: cli.temperature,
        top_p: cli.top_p,
        top_k: cli.top_k,
        trace_interval_s: cli.trace_interval_s,
        strict: cli.gates.strict,
        strict_cold: cli.gates.strict_cold,
        fan_controlled: cli.fan.fanmax,
    };
    let plan = match Plan::at_now(options) {
        Ok(plan) => plan,
        Err(message) => return fail(&message),
    };
    if cli.dry_run {
        println!("{}", pyjson::pretty(&plan.to_value()));
        return ExitCode::SUCCESS;
    }
    match mtplx_bench::run::run(&plan, &mut |line| eprintln!("{line}")) {
        Ok(outcome) => {
            println!("{}", pyjson::pretty(&outcome.summary));
            ExitCode::from(outcome.exit)
        }
        Err(message) => fail(&message),
    }
}

fn bench_serve(cli: &ServeCli) -> ExitCode {
    match serve::serve(&cli.server.base(), cli.suite.as_deref(), cli.turns) {
        Ok(report) => {
            println!("{}", pyjson::pretty(&report.report));
            ExitCode::from(report.exit)
        }
        Err(message) => fail(&message),
    }
}

fn bench_aime(cli: &AimeCli) -> ExitCode {
    let api_key = match api_key(cli.api_key.as_ref(), cli.api_key_file.as_ref()) {
        Ok(key) => key,
        Err(message) => {
            println!("error: {message}");
            return ExitCode::from(2);
        }
    };
    let runtime = match mtplx_bench::http::runtime() {
        Ok(runtime) => runtime,
        Err(message) => return fail(&message),
    };
    let request = aime_report::Request {
        base: cli.server.base(),
        api_key,
        quick: cli.quick,
        json: cli.json,
        persist_dir: aime_run::default_persist_dir(),
    };
    let cancel = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
        println!();
        println!("Cancelling the run...");
    };
    let status = runtime.block_on(aime_report::bench_aime(request, cancel, &mut |text| {
        print!("{text}");
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }));
    ExitCode::from(status)
}

fn compare(cli: &CompareCli) -> ExitCode {
    let args = CompareArgs {
        before: cli.before.clone(),
        after: cli.after.clone(),
        output: cli.output.clone(),
        strict: cli.strict,
        strict_cold: cli.strict_cold,
        strict_exactness: cli.strict_exactness,
        cold_regression_tolerance_pct: cli.cold_regression_tolerance_pct,
    };
    match compare_envelopes(&args) {
        Ok(outcome) => {
            println!("{}", pyjson::pretty(&outcome.report));
            ExitCode::from(outcome.exit)
        }
        Err(message) => {
            // Python's `SystemExit(message)`: the message on stderr, status 1.
            eprintln!("{message}");
            ExitCode::from(1)
        }
    }
}
