//! `mtplx-rs`: greedy generation and parity checks against the Python runtime.

mod bank_parity;
mod bench;
mod cli_support;
mod client;
mod concurrency;
mod config;
mod doctor;
mod encode;
mod forge;
mod kl;
mod launch_census;
mod listing;
mod models;
mod ops;
mod parity;
mod production_flags;
mod remove;
mod serve_auth;
mod settings;
mod smode;
mod toml_lines;
mod tools;
mod user_config;
mod watchdog;

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use clap::{Parser, Subcommand};
use mtplx_engine::Engine;
use tokio::signal::unix::SignalKind;

/// Heap profiling (`--features dhat-heap`): every allocation goes through
/// dhat, which writes `dhat-heap.json` to the working directory on exit.
#[cfg(feature = "dhat-heap")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

#[derive(Parser)]
#[command(name = "mtplx-rs", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Decode greedily from token ids or raw text (no chat template).
    Generate {
        /// The model pack directory.
        #[arg(long)]
        pack: PathBuf,
        /// Comma-separated prompt token ids.
        #[arg(long, conflicts_with = "text")]
        ids: Option<String>,
        /// Prompt text, tokenized as is.
        #[arg(long)]
        text: Option<String>,
        /// Most tokens to generate.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Print one JSON document instead of streaming text.
        #[arg(long)]
        json: bool,
        /// Record the top-5 logits of each step (with --json).
        #[arg(long)]
        trace: bool,
    },
    /// Serve the OpenAI-compatible API.
    Serve {
        /// The model pack: a directory, or a catalog name, repository or Hub
        /// URL already pulled under the model root.
        #[arg(long, visible_alias = "model")]
        pack: String,
        /// The model root; defaults to `MTPLX_MODEL_DIR`, else `~/.mtplx/models`.
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Address to listen on.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to listen on.
        #[arg(long, default_value_t = 8091)]
        port: u16,
        /// Model id to report; defaults to the pack directory's name.
        #[arg(long)]
        model_id: Option<String>,
        /// Load the pack's MTP head and draft up to this many tokens a round
        /// (the pack's `mtp_depth_max` is 3) for greedy requests, and for
        /// sampled ones with `--sampled-speculation`; 0 decodes one token at a
        /// time.
        #[arg(long, default_value_t = 0, visible_alias = "depth")]
        mtp_depth: usize,
        /// Load the pack's block drafter and verify this many rows a round
        /// (the last token and `N - 1` drafts) for greedy requests; 0 leaves it off.
        ///
        /// Measured on the Optimized-Speed pack, greedy ms/token: on a ~40-token prompt width 6
        /// (12.445) and width 4 (12.457) tie, but at ~10K tokens width 4 gives 12.686 against
        /// width 6's 15.224 -- so 4 is the better single constant, and 20% better than 6 where
        /// production actually serves. Python's own width is 8, reached adaptively, and it can
        /// afford it because its per-row verify is cheaper than this port's.
        #[arg(long, default_value_t = 0)]
        block_width: usize,
        /// Narrow the drafted width to 4 rows once a prompt reaches 2,048 tokens, instead of
        /// serving one width at every context length. Off by default.
        #[arg(long, requires = "block_width")]
        adaptive_block_width: bool,
        /// Also draft for sampled requests instead of decoding them one token
        /// at a time, chain-rejecting each draft against the target's processed
        /// row. The output is then the target's distribution rather than the
        /// one-token lane's own draw, so it is gated by a KL run and not by the
        /// token table. Needs `--block-width` or `--mtp-depth`, and is refused
        /// without either: nothing else drafts. With the MTP head, a request
        /// that sets no top-k still decodes one token at a time.
        #[arg(long, default_value_t = false)]
        sampled_speculation: bool,
        /// The draft sampler's temperature. A pairwise block drafter's proposal
        /// rows are softmaxed at this and nothing else, so it is the one knob
        /// the draft distribution has; Python reads `--draft-temperature` and
        /// production serves 1.0.
        #[arg(long, default_value_t = 1.0, value_parser = positive)]
        draft_temperature: f64,
        /// Startup warm-up generation length, run before the server reports
        /// ready. Use 0 to disable.
        #[arg(long, default_value_t = warmup_tokens_default())]
        warmup_tokens: usize,
        /// While a long prompt prefills beside decoding requests, run decode
        /// rounds for this multiple of each prefill chunk's time before the
        /// next chunk; 0 is Python V3's one decode round a chunk. Ratios past
        /// 2 act as 2 (the policy's time share).
        #[arg(long, default_value_t = 0.5, value_parser = non_negative)]
        decode_per_prefill: f64,
        /// Serve without the session bank: every request prefills its whole
        /// prompt and nothing is kept for later turns.
        #[arg(long)]
        no_session_bank: bool,
        /// Write the session bank's entries through to an SSD tier (`on`),
        /// also restoring from it after a RAM miss or a restart; `write-only`
        /// writes without restoring.
        #[arg(long, value_enum, default_value_t = SsdMode::Off)]
        ssd_session_cache: SsdMode,
        /// The SSD tier's directory (default `~/.mtplx/rust-session-bank`;
        /// the Python server's `~/.mtplx/session-bank` is refused).
        #[arg(long)]
        session_bank_dir: Option<PathBuf>,
        /// Where the session bank may restore: `exact` only where the tokens
        /// match a cold run's bit for bit; `inexact` also at any stored
        /// checkpoint within the shared prefix, as the Python server does:
        /// faster continued turns, but the text may differ from a cold run's,
        /// so never for parity work. A request's `x-mtplx-session-restore`
        /// header overrides it. Default: `MTPLX_RS_SESSION_BANK_RESTORE`,
        /// else `exact`.
        #[arg(long, value_enum)]
        session_bank_restore: Option<BankRestore>,
        #[command(flatten)]
        auth: serve_auth::ServeAuthArgs,
        /// S-Mode, Python's opt-in lossy compute mode: `--s-mode` is Standard,
        /// `--s-mode=extreme` Extreme (alias `--shit-mode`). The Rust engine
        /// serves lossless only, so an S-Mode is refused; `--s-mode=off` is
        /// lossless. Without the flag, `MTPLX_COMPUTE_MODE` is read the same way.
        #[arg(
            long,
            alias = "shit-mode",
            value_name = "MODE",
            num_args = 0..=1,
            default_missing_value = "smode_std"
        )]
        s_mode: Option<String>,
        /// Read the fans once a second for the snapshot's `thermal` field and
        /// the metrics stream's `thermal` events (the app's live fan panel).
        /// Off by default: each read runs `thermalforge status`.
        #[arg(long)]
        enable_thermal_poll: bool,
        /// Write the direct binary telemetry snapshot to this file. Defaults
        /// to ~/.mtplx/rs-telemetry.bin; MTPLX_RS_TELEMETRY_FILE overrides it.
        #[arg(long, value_name = "PATH", env = "MTPLX_RS_TELEMETRY_FILE")]
        telemetry_file: Option<PathBuf>,
        /// Do not write the local native telemetry snapshot. The binary HTTP
        /// route at /v1/mtplx/telemetry is still served.
        #[arg(long)]
        no_telemetry_file: bool,
        /// Seconds between local native telemetry snapshots.
        #[arg(long = "telemetry-file-interval", default_value_t = 1.0, value_parser = positive)]
        telemetry_file_interval_s: f64,
        #[command(flatten)]
        production: production_flags::ProductionFlags,
    },
    /// Decode the prompts of a Python reference file and write the results
    /// in the same layout.
    Parity(parity::ParityArgs),
    /// Compare a Rust results file with a Python reference file.
    Compare(parity::CompareArgs),
    /// Count the port's graph steps per decode forward, in the same unit Python's
    /// `Trace.exported()["steps"]` reports, to tell a dispatch-structure deficit from a
    /// kernel-throughput one.
    LaunchCensus(launch_census::LaunchCensusArgs),
    /// Measure `causal` SDPA against the mask array on one loaded model:
    /// teacher-forced KL, argmax agreement and first-token time.
    Kl(kl::KlArgs),
    /// Serve a results file's prompts alone, then together, and check each
    /// request gets its solo tokens.
    Concurrency(concurrency::ConcurrencyArgs),
    /// Print a chat request's prompt ids, as the chat route encodes them.
    Encode(encode::EncodeArgs),
    /// Download a model pack from Hugging Face, resuming and verifying.
    Pull(models::PullArgs),
    /// List the cached model packs, as `mtplx list` does.
    List(listing::ListArgs),
    /// Delete one cached model pack from the primary model root.
    Remove(remove::RemoveArgs),
    /// List, hide, unhide, reorder or delete local model packs.
    Models(listing::ModelsArgs),
    /// Read or change a running server's live settings.
    Settings(settings::SettingsArgs),
    /// Show or edit the MTPLX user config (~/.mtplx/config.toml).
    Config(config::ConfigArgs),
    /// Check this Mac, the model store and a running server.
    Doctor(doctor::DoctorArgs),
    /// Forge an Optimized-Quality pack from a BF16 checkpoint, and inspect,
    /// verify (files only) or cancel forged packs.
    Forge(forge::ForgeArgs),
    /// Check that requests restored from the session bank get their cold
    /// tokens, in one decoding mode.
    BankParity(bank_parity::BankParityArgs),
    /// The `mtplx bench` actions: compare run envelopes, run a prompt suite
    /// or the AIME benchmark against a running server, smoke-check a server.
    Bench(bench::BenchArgs),
    #[command(flatten)]
    Ops(ops::OpsCommand),
    /// Fan control, and later forge and benchmarks (`src/tools/`).
    #[command(flatten)]
    Tools(tools::ToolsCommand),
}

/// Whether the session bank uses an SSD tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum SsdMode {
    /// RAM only.
    Off,
    /// Write through, and restore from it.
    On,
    /// Write through, never restore.
    WriteOnly,
}

/// Where the session bank may restore a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum BankRestore {
    /// Only where the restored lane gives a cold run's tokens bit for bit.
    Exact,
    /// Also at any stored checkpoint within the shared prefix, the end of the
    /// last turn included; the tokens may differ from a cold run's.
    Inexact,
}

/// The engine's SSD options for `mode` in `dir` (or the default directory).
fn ssd_options(mode: SsdMode, dir: Option<PathBuf>) -> Result<Option<mtplx_engine::SsdOptions>> {
    if mode == SsdMode::Off {
        return Ok(None);
    }
    let dir = match dir {
        Some(dir) => dir,
        None => {
            mtplx_engine::SsdOptions::default_dir()
                .context("no HOME for the SSD session cache; pass --session-bank-dir")?
                .dir
        }
    };
    Ok(Some(mtplx_engine::SsdOptions {
        dir,
        write_only: mode == SsdMode::WriteOnly,
        min_prefix_tokens: mtplx_engine::SsdOptions::min_prefix_tokens_from_env(),
    }))
}

/// Whether the session bank restores inexactly: `flag`, else the
/// `MTPLX_RS_SESSION_BANK_RESTORE` value `env` (`exact` or `inexact`, any case,
/// spaces trimmed; empty counts as unset), else exact.
fn restore_inexact(flag: Option<BankRestore>, env: Option<&str>) -> Result<bool> {
    if let Some(flag) = flag {
        return Ok(flag == BankRestore::Inexact);
    }
    let Some(value) = env.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(false);
    };
    match <BankRestore as clap::ValueEnum>::from_str(value, true) {
        Ok(restore) => Ok(restore == BankRestore::Inexact),
        Err(_) => bail!("MTPLX_RS_SESSION_BANK_RESTORE={value}: expected exact or inexact"),
    }
}

/// Refuse a drafting flag on a line that loads no drafter to read it.
///
/// Only the block drafter has a width to adapt; sampled speculation takes
/// either drafter. `requires = "block_width"` refuses the bare
/// `--adaptive-block-width`, but not every line: clap drops a requirement on
/// an argument that conflicts with one given, and `--block-width` conflicts
/// with `--mtp-depth`; an explicit `--block-width 0` satisfies it too. Either
/// line would start a server on which the flag does nothing.
fn drafting_flags_need_a_drafter(
    block_width: usize,
    mtp_depth: usize,
    adaptive: bool,
    sampled: bool,
) -> Result<()> {
    if adaptive && block_width == 0 {
        bail!("--adaptive-block-width needs --block-width: there is no drafted width to narrow");
    }
    if sampled && block_width == 0 && mtp_depth == 0 {
        bail!(
            "--sampled-speculation needs --block-width or --mtp-depth: nothing else drafts a \
             sampled request"
        );
    }
    Ok(())
}

/// The checks only `serve` makes, before anything loads; any other command
/// passes.
fn check_serve_flags(command: &Command) -> Result<()> {
    let Command::Serve {
        s_mode,
        mtp_depth,
        block_width,
        adaptive_block_width,
        sampled_speculation,
        ..
    } = command
    else {
        return Ok(());
    };
    smode::check_compute_mode(
        s_mode.as_deref(),
        std::env::var("MTPLX_COMPUTE_MODE").ok().as_deref(),
    )?;
    drafting_flags_need_a_drafter(
        *block_width,
        *mtp_depth,
        *adaptive_block_width,
        *sampled_speculation,
    )
}

fn main() -> Result<ExitCode> {
    // SAFETY: the first statement of `main`, while this is the only thread.
    unsafe { mtplx_engine::memory::apply_command_buffer_rule() };
    // Dropped when `main` returns: for `serve` that is after Ctrl-C (SIGINT);
    // a SIGTERM ends the process before the profile is written.
    #[cfg(feature = "dhat-heap")]
    let _heap_profiler = dhat::Profiler::new_heap();
    init_tracing();
    let cli = Cli::parse();
    check_serve_flags(&cli.command)?;
    let done = match cli.command {
        Command::Generate {
            pack,
            ids,
            text,
            max_tokens,
            json,
            trace,
        } => generate(
            &pack,
            ids.as_deref(),
            text.as_deref(),
            max_tokens,
            json,
            trace,
        ),
        Command::Serve {
            pack,
            model_dir,
            host,
            port,
            model_id,
            mtp_depth,
            block_width,
            adaptive_block_width,
            sampled_speculation,
            draft_temperature,
            warmup_tokens,
            decode_per_prefill,
            no_session_bank,
            ssd_session_cache,
            session_bank_dir,
            session_bank_restore,
            auth,
            s_mode: _,
            enable_thermal_poll,
            telemetry_file,
            no_telemetry_file,
            telemetry_file_interval_s,
            production,
        } => {
            let pack = mtplx_models::resolve::resolve_pack(
                &pack,
                &mtplx_models::local::model_root(model_dir.as_deref()),
            )?;
            let has_block = pack.join("block_drafter/config.json").is_file();
            let (mtp_depth, block_width) =
                production.effective_drafters(mtp_depth, block_width)?;
            let width_policy =
                production.block_width_policy(has_block, block_width, adaptive_block_width);
            let mode = production.draft_mode();
            let sampled_speculation =
                sampled_speculation || production.sampled_speculation_default();
            let mut restore_env = std::env::var("MTPLX_RS_SESSION_BANK_RESTORE").ok();
            if restore_env.is_none() && production.session_bank_restore_default() == Some(true) {
                restore_env = Some("inexact".to_owned());
            }
            let mut scheduler = mtplx_engine::scheduler::SchedulerConfig {
                decode_per_prefill,
                ..mtplx_engine::scheduler::SchedulerConfig::default()
            };
            if let Some(max_lanes) = production.max_lanes() {
                scheduler.max_lanes = max_lanes;
            }
            let telemetry_file = if no_telemetry_file {
                None
            } else {
                telemetry_file
                    .filter(|path| !path.as_os_str().is_empty())
                    .or_else(default_telemetry_path)
            };
            serve(ServeOptions {
                pack: &pack,
                host: &host,
                port,
                model_id,
                bank: mtplx_engine::BankOptions {
                    enabled: !no_session_bank,
                    ssd: ssd_options(ssd_session_cache, session_bank_dir)?,
                    inexact: restore_inexact(session_bank_restore, restore_env.as_deref())?,
                },
                config: mtplx_engine::EngineConfig {
                    mtp_depth,
                    block_width: width_policy.width,
                    mode,
                    adaptive_block_width: width_policy.adaptive_cap,
                    sampled_speculation,
                    draft_temperature,
                    warmup_tokens,
                    batching: mtplx_engine::DecodeBatching::from_env(),
                    scheduler,
                },
                depth_controller: width_policy.depth_controller,
                thermal_poll: enable_thermal_poll,
                telemetry_file,
                telemetry_file_interval: std::time::Duration::from_secs_f64(
                    telemetry_file_interval_s,
                ),
                production: &production,
                auth: &auth,
            })
        }
        Command::Parity(args) => parity::run(&args),
        Command::LaunchCensus(args) => launch_census::run(&args),
        Command::Compare(args) => parity::compare(&args),
        Command::Kl(args) => kl::run(&args),
        Command::Concurrency(args) => concurrency::run(&args),
        Command::Encode(args) => encode::run(&args),
        Command::Pull(args) => return models::pull_run(&args),
        Command::List(args) => return listing::list_run(&args),
        Command::Remove(args) => return remove::remove_run(&args),
        Command::Models(args) => return listing::models_run(&args),
        Command::Settings(args) => return settings::run(&args),
        Command::Config(args) => return config::config_run(&args),
        Command::Doctor(args) => return doctor::run(&args),
        Command::Forge(args) => return Ok(forge::run(args)),
        Command::BankParity(args) => bank_parity::run(&args),
        Command::Bench(args) => return Ok(bench::run(&args)),
        Command::Ops(command) => return ops::run(command),
        Command::Tools(command) => return Ok(tools::run(command)),
    };
    done.map(|()| ExitCode::SUCCESS)
}

/// With `MTPLX_TRACE` set to a filter, such as `debug` or
/// `mtplx_engine=debug,mtplx_server=debug`, print every span that closes, with
/// its busy and idle time, to stderr. Unset or empty, no subscriber is
/// installed and the spans cost next to nothing.
fn init_tracing() {
    let Some(filter) = std::env::var("MTPLX_TRACE")
        .ok()
        .filter(|filter| !filter.trim().is_empty())
    else {
        return;
    };
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
        .with_writer(std::io::stderr)
        .init();
}

/// The `--warmup-tokens` default: `MTPLX_WARMUP_COUNT` when it parses as a
/// token count, else Python's 16.
fn warmup_tokens_default() -> usize {
    std::env::var("MTPLX_WARMUP_COUNT")
        .ok()
        .and_then(|raw| raw.trim().parse().ok())
        .unwrap_or(16)
}

/// Where `serve` writes native telemetry when neither the flag nor
/// `MTPLX_RS_TELEMETRY_FILE` names a path.
fn default_telemetry_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".mtplx")
            .join(mtplx_telemetry::DEFAULT_FILE_NAME)
    })
}

/// A finite number of at least 0 (`--decode-per-prefill`).
fn non_negative(text: &str) -> std::result::Result<f64, String> {
    match text.trim().parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => Ok(value),
        _ => Err(format!("{text:?} is not a number of at least 0")),
    }
}

/// A number strictly above zero, for knobs where a 0 would mean an infinite
/// softmax rather than a distribution.
fn positive(text: &str) -> std::result::Result<f64, String> {
    match text.trim().parse::<f64>() {
        Ok(value) if value.is_finite() && value > 0.0 => Ok(value),
        _ => Err(format!("{text:?} is not a number above 0")),
    }
}

/// What `serve` starts, from the Serve command's flags: the resolved pack,
/// where to listen, the session bank and engine settings, the fan poll and
/// the auth flags.
struct ServeOptions<'a> {
    pack: &'a std::path::Path,
    host: &'a str,
    port: u16,
    model_id: Option<String>,
    bank: mtplx_engine::BankOptions,
    config: mtplx_engine::EngineConfig,
    thermal_poll: bool,
    telemetry_file: Option<PathBuf>,
    telemetry_file_interval: std::time::Duration,
    production: &'a production_flags::ProductionFlags,
    auth: &'a serve_auth::ServeAuthArgs,
    /// Arm the engine's cost/acceptance block-width controller for sampled
    /// requests; the production auto width asks for it.
    depth_controller: bool,
}

fn serve(options: ServeOptions<'_>) -> Result<()> {
    let ServeOptions {
        pack,
        host,
        port,
        model_id,
        bank,
        config,
        thermal_poll,
        telemetry_file,
        telemetry_file_interval,
        production,
        auth,
        depth_controller,
    } = options;
    production.validate().context("production flags")?;
    production
        .apply_environment()
        .context("applying the production environment")?;
    production.apply_depth_controller(depth_controller);
    let startup_settings = production
        .startup_settings(config.draft_temperature)
        .context("the production startup settings")?;
    // A keyless network bind, or a bad key, rate or origin, stops here with
    // exit 2, before anything loads or starts, as Python's `mtplx serve` does.
    let env = |name: &str| std::env::var(name).ok();
    let security = auth
        .security_config(host, &env, &mut |line| eprintln!("{line}"))
        .unwrap_or_else(|refusal| {
            for line in refusal.lines {
                eprintln!("{line}");
            }
            std::process::exit(2)
        });
    let startup = serve_auth::startup_lines(host, port, &security);
    // A max-fan lease (smart fan mode takes one per busy stretch) starts
    // this binary's `thermal-sidecar` to restore the fans if this process dies.
    if let Some(spawner) = tools::sidecar::spawner() {
        mtplx_thermal::lifecycle::set_default_sidecar(spawner);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")?;
    let served = runtime.block_on(async {
        let state = mtplx_server::AppState::start_banked(pack, model_id, config, bank)
            .with_context(|| format!("starting the engine for {}", pack.display()))?;
        if let Some(mode) = production.tool_prompt_mode.as_deref() {
            state.set_tool_prompt_mode(mode);
        }
        state.update_settings(&startup_settings);
        state.set_security(security);
        state.set_agent_thinking_budget(&auth.agent_thinking_budget);
        if thermal_poll {
            state.start_thermal_poll();
        }
        if let Some(path) = telemetry_file {
            tokio::spawn(mtplx_server::telemetry_file::run(
                std::sync::Arc::clone(&state),
                path,
                telemetry_file_interval,
            ));
        }
        let listener = tokio::net::TcpListener::bind((host, port))
            .await
            .with_context(|| format!("listening on {host}:{port}"))?;
        eprintln!(
            "mtplx-rs: serving {} on http://{} (the model loads in the background)",
            pack.display(),
            listener.local_addr()?
        );
        for line in &startup {
            eprintln!("{line}");
        }
        let parent = watchdog::app_parent_pid();
        let shutdown = async move {
            let parent_gone = async {
                match parent {
                    Some(pid) => watchdog::parent_gone(pid).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                () = signal(SignalKind::terminate()) => {}
                () = signal(SignalKind::hangup()) => {}
                () = parent_gone => {}
            }
        };
        mtplx_server::serve(listener, state, shutdown).await?;
        Ok(())
    });
    // Python's atexit and signal handlers: end every max lease this process
    // still holds (each gives the fans back unless a newer lease owns them).
    mtplx_thermal::run_exit_cleanups();
    served
}

/// Resolves when `kind` arrives; never, when it cannot be watched.
async fn signal(kind: tokio::signal::unix::SignalKind) {
    match tokio::signal::unix::signal(kind) {
        Ok(mut stream) => {
            stream.recv().await;
        }
        Err(_) => std::future::pending().await,
    }
}

fn generate(
    pack: &std::path::Path,
    ids: Option<&str>,
    text: Option<&str>,
    max_tokens: usize,
    json: bool,
    trace: bool,
) -> Result<()> {
    let started = Instant::now();
    let engine = Engine::load(pack).with_context(|| format!("loading {}", pack.display()))?;
    eprintln!("loaded in {:.1}s", started.elapsed().as_secs_f64());
    let prompt: Vec<i64> = match (ids, text) {
        (Some(ids), _) => ids
            .split(',')
            .map(|id| {
                id.trim()
                    .parse::<i64>()
                    .with_context(|| format!("token id {id:?}"))
            })
            .collect::<Result<_>>()?,
        (None, Some(text)) => engine
            .tokenizer()
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizing: {e}"))?
            .get_ids()
            .iter()
            .map(|&id| i64::from(id))
            .collect(),
        (None, None) => bail!("give --ids or --text"),
    };
    let stop_ids: BTreeSet<i64> = engine.stop_ids().clone();
    let mut stdout = std::io::stdout().lock();
    let mut streamed = Vec::new();
    let mut printed = String::new();
    let generation =
        engine.generate_greedy(&prompt, max_tokens, &stop_ids, trace, &mut |token| {
            if json || stop_ids.contains(&token) {
                return true;
            }
            streamed.push(token);
            // Print the decoded text's new suffix, so multi-token characters appear whole.
            if let Ok(text) = engine.decode(&streamed)
                && let Some(suffix) = text.strip_prefix(printed.as_str())
                && !suffix.ends_with('\u{fffd}')
            {
                let _ = write!(stdout, "{suffix}");
                let _ = stdout.flush();
                printed = text;
            }
            true
        })?;
    if json {
        let kept: Vec<i64> = strip_terminal_stop(&generation.tokens, &stop_ids);
        let document = serde_json::json!({
            "prompt_ids": prompt,
            "output_ids": generation.tokens,
            "text": engine.decode(&kept)?,
            "finish_reason": generation.finish_reason,
            "prefill_seconds": generation.prefill_seconds,
            "decode_seconds": generation.decode_seconds,
            "trace": generation.trace,
        });
        writeln!(stdout, "{}", serde_json::to_string_pretty(&document)?)?;
    } else {
        writeln!(stdout)?;
        let steps = generation.tokens.len().saturating_sub(1);
        eprintln!(
            "{} tokens ({:?}); first token {:.2}s; {steps} decode steps in {:.2}s",
            generation.tokens.len(),
            generation.finish_reason,
            generation.prefill_seconds,
            generation.decode_seconds,
        );
    }
    Ok(())
}

/// `_strip_terminal_stop`: drop trailing stop ids.
pub(crate) fn strip_terminal_stop(tokens: &[i64], stop_ids: &BTreeSet<i64>) -> Vec<i64> {
    let mut kept = tokens.to_vec();
    while kept.last().is_some_and(|t| stop_ids.contains(t)) {
        kept.pop();
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_restore_flag_beats_the_variable_and_exact_is_the_default() {
        let inexact = |flag, env| restore_inexact(flag, env).expect("a valid setting");
        assert!(!inexact(None, None));
        assert!(inexact(None, Some("inexact")));
        assert!(inexact(None, Some(" INEXACT ")));
        assert!(!inexact(None, Some("exact")));
        assert!(!inexact(None, Some("")));
        assert!(!inexact(Some(BankRestore::Exact), Some("inexact")));
        assert!(inexact(Some(BankRestore::Inexact), None));
        let error = restore_inexact(None, Some("sometimes")).expect_err("an unknown word");
        assert!(
            error
                .to_string()
                .contains("MTPLX_RS_SESSION_BANK_RESTORE=sometimes")
        );
    }

    /// Parse a `serve` line as `main` does, then apply its flag check.
    fn serve_line(flags: &[&str]) -> Result<()> {
        let line = ["mtplx-rs", "serve", "--pack", "p"];
        let cli = Cli::try_parse_from(line.into_iter().chain(flags.iter().copied()))?;
        let Command::Serve {
            mtp_depth,
            block_width,
            adaptive_block_width,
            sampled_speculation,
            ..
        } = cli.command
        else {
            bail!("not a serve line");
        };
        drafting_flags_need_a_drafter(
            block_width,
            mtp_depth,
            adaptive_block_width,
            sampled_speculation,
        )
    }

    #[test]
    fn drafting_flags_are_refused_without_a_drafter() {
        for flag in ["--sampled-speculation", "--adaptive-block-width"] {
            assert!(serve_line(&[flag]).is_err(), "{flag} alone");
            assert!(serve_line(&[flag, "--block-width", "0"]).is_err());
            assert!(serve_line(&[flag, "--mtp-depth", "0"]).is_err());
            assert!(serve_line(&[flag, "--block-width", "4"]).is_ok());
        }
        let flag = "--adaptive-block-width";
        assert!(serve_line(&[flag, "--mtp-depth", "3"]).is_err());
        // Both drafters load together; adaptive width needs the block one.
        assert!(serve_line(&[flag, "--block-width", "8", "--mtp-depth", "3"]).is_ok());
        assert!(serve_line(&["--sampled-speculation", "--mtp-depth", "3"]).is_ok());
        assert!(serve_line(&["--mtp-depth", "3"]).is_ok());
        assert!(serve_line(&["--block-width", "4"]).is_ok());
        assert!(serve_line(&[]).is_ok());
    }

    #[test]
    fn a_serve_line_takes_a_memory_budget_and_allow_swap() {
        let cli = Cli::try_parse_from([
            "mtplx-rs",
            "serve",
            "--pack",
            "p",
            "--memory-budget",
            "48G",
            "--allow-swap",
        ])
        .expect("the serve line parses");
        let Command::Serve { production, .. } = cli.command else {
            panic!("not a serve line");
        };
        assert_eq!(production.memory_budget.as_deref(), Some("48G"));
        assert!(production.allow_swap);
        production.validate().expect("the memory budget validates");
        assert_eq!(
            production
                .resolved_memory_budget()
                .expect("the memory budget resolves"),
            Some(48 * (1_u64 << 30))
        );
        let plain = Cli::try_parse_from(["mtplx-rs", "serve", "--pack", "p"]).expect("parses");
        let Command::Serve { production, .. } = plain.command else {
            panic!("not a serve line");
        };
        assert!(!production.allow_swap);
        assert!(production.memory_budget.is_none());
        let bad = Cli::try_parse_from([
            "mtplx-rs",
            "serve",
            "--pack",
            "p",
            "--memory-budget",
            "lots",
        ])
        .expect("clap reads the value");
        let Command::Serve { production, .. } = bad.command else {
            panic!("not a serve line");
        };
        assert!(production.validate().is_err());
    }

    /// The live production launch line parses, selects MTP depth 2 with
    /// sampled speculation, serial scheduling and the production defaults.
    #[test]
    fn the_live_production_line_parses_and_selects_the_production_modes() {
        let line = [
            "mtplx-rs",
            "serve",
            "--model",
            "/tmp/pack",
            "--backend-id",
            "native_mtp",
            "--host",
            "127.0.0.1",
            "--port",
            "8003",
            "--depth",
            "2",
            "--generation-mode",
            "mtp",
            "--profile",
            "turbo",
            "--reasoning-mode",
            "auto",
            "--preserve-thinking",
            "auto",
            "--verify-strategy",
            "batched",
            "--verify-core",
            "linear-gdn-from-conv-tape",
            "--draft-lm-head-bits",
            "4",
            "--draft-lm-head-group-size",
            "64",
            "--draft-lm-head-mode",
            "affine",
            "--rate-limit",
            "0",
            "--stream-interval",
            "1",
            "--scheduler-mode",
            "serial",
            "--batching-preset",
            "latency",
            "--mtp-batch-numerics",
            "throughput",
            "--warmup-tokens",
            "16",
            "--model-id",
            "qwen4-35b-a3b-optimized-speed",
            "--paged-kv-quantization",
            "off",
            "--fan-mode",
            "smart",
            "--retrieval-max-resident",
            "2",
            "--context-window",
            "262144",
            "--ssd-session-cache",
            "on",
            "--ssd-session-cache-max-size",
            "auto",
            "--ssd-session-cache-min-prefix-tokens",
            "512",
            "--draft-temperature",
            "1.0",
            "--draft-top-p",
            "0.95",
            "--draft-top-k",
            "20",
            "--draft-sampler-source",
            "default",
            "--tool-prompt-mode",
            "hybrid",
            "--chat-template-profile",
            "tokenizer",
            "--temperature",
            "1.0",
            "--top-p",
            "0.95",
            "--top-k",
            "20",
            "--reasoning-parser",
            "qwen4",
            "--reasoning-effort",
            "high",
        ];
        let cli = Cli::try_parse_from(line).expect("the production line parses");
        let Command::Serve {
            pack,
            mtp_depth,
            production,
            ..
        } = cli.command
        else {
            panic!("not a serve line");
        };
        assert_eq!(pack, "/tmp/pack");
        assert_eq!(mtp_depth, 2);
        assert_eq!(
            production
                .effective_drafters(mtp_depth, 0)
                .expect("generation mode"),
            (2, 0)
        );
        assert_eq!(production.draft_mode(), mtplx_engine::DraftMode::Auto);
        assert_eq!(production.auto_block_width(true), Some(8));
        assert_eq!(production.auto_block_width(false), None);
        assert_eq!(production.session_bank_restore_default(), Some(true));
        assert_eq!(
            production
                .effective_drafters(mtp_depth, 8)
                .expect("both drafters"),
            (2, 8)
        );
        let mut block_only = production.clone();
        block_only.generation_mode = Some("block-drafter".into());
        assert_eq!(
            block_only
                .effective_drafters(0, 0)
                .expect("block default width"),
            (0, 8)
        );
        assert_eq!(
            block_only.draft_mode(),
            mtplx_engine::DraftMode::BlockDrafter
        );
        assert!(production.sampled_speculation_default());
        assert_eq!(production.max_lanes(), Some(1));
        production
            .validate()
            .expect("the production flags validate");
        let settings = production
            .startup_settings(1.0)
            .expect("the startup settings validate");
        let keys: BTreeSet<&str> = settings.iter().map(|(key, _)| key.as_str()).collect();
        for key in [
            "reasoning",
            "reasoning_parser",
            "reasoning_effort",
            "temperature",
            "top_p",
            "top_k",
            "draft_temperature",
            "draft_top_p",
            "draft_top_k",
            "stream_interval",
        ] {
            assert!(keys.contains(key), "{key}");
        }
    }
}
