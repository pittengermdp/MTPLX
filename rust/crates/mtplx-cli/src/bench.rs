//! `mtplx-rs bench`: the `mtplx bench` actions that need no model in this
//! process, answering as the Python CLI does.

use std::process::ExitCode;

use mtplx_bench::compare::{CompareArgs, compare_envelopes};
use mtplx_bench::pyjson;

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
    }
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
