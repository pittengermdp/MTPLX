//! Python 3.1's production launch flags.
//!
//! `mtplx serve` accepts the Python server's `--profile`, generation, sampler,
//! session-cache and reasoning flags so the production service can switch to
//! `mtplx-rs` with the same command line. Flags that select a Python-only
//! implementation are accepted and validated; the Rust engine's equivalent
//! lane is used and a note is printed when the choice is not the one the port
//! implements.

use anyhow::{Result, bail};
use clap::Args;
use mtplx_engine::DraftMode;
use serde_json::{Map, Value, json};

/// The environment variables the draft-head flags publish to the model
/// crate's draft-head selection.
const DRAFT_HEAD_BITS_ENV: &str = "MTPLX_RS_DRAFT_LM_HEAD_BITS";
const DRAFT_HEAD_GROUP_ENV: &str = "MTPLX_RS_DRAFT_LM_HEAD_GROUP_SIZE";
const DRAFT_HEAD_MODE_ENV: &str = "MTPLX_RS_DRAFT_LM_HEAD_MODE";
/// The environment variable the engine reads to arm its cost/acceptance
/// block-width controller.
pub const DEPTH_CONTROLLER_ENV: &str = "MTPLX_RS_DEPTH_CONTROLLER";

/// The block-width policy a production launch resolves to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockWidthPolicy {
    /// The width the block drafter is loaded with.
    pub width: usize,
    /// Whether `--adaptive-block-width`'s long-context cap applies.
    pub adaptive_cap: bool,
    /// Whether the cost/acceptance width controller is armed for sampled
    /// requests (production's candidates 4 and 8 at width 8).
    pub depth_controller: bool,
}

/// The Python production flags the Rust server understands.
#[derive(Args, Debug, Clone, Default)]
pub struct ProductionFlags {
    /// Python's backend id (`native_mtp` for this production pack).
    #[arg(long = "backend-id")]
    pub backend_id: Option<String>,
    /// `ar`, `mtp` or `block-drafter`.
    #[arg(long = "generation-mode")]
    pub generation_mode: Option<String>,
    /// Python's runtime profile: stable, performance-cold, sustained, turbo,
    /// exact or max-diagnostic.
    #[arg(long = "profile")]
    pub profile: Option<String>,
    /// `auto`, `on` or `off`.
    #[arg(long = "reasoning-mode")]
    pub reasoning_mode: Option<String>,
    /// `auto`, `on` or `off`.
    #[arg(long = "preserve-thinking")]
    pub preserve_thinking: Option<String>,
    /// Python's verify strategy (`batched`, ...).
    #[arg(long = "verify-strategy")]
    pub verify_strategy: Option<String>,
    /// Python's verify core (`linear-gdn-from-conv-tape`, ...).
    #[arg(long = "verify-core")]
    pub verify_core: Option<String>,
    /// The draft LM head's bit width.
    #[arg(long = "draft-lm-head-bits")]
    pub draft_lm_head_bits: Option<u32>,
    /// The draft LM head's quantization group size.
    #[arg(long = "draft-lm-head-group-size")]
    pub draft_lm_head_group_size: Option<u32>,
    /// The draft LM head's quantization mode.
    #[arg(long = "draft-lm-head-mode")]
    pub draft_lm_head_mode: Option<String>,
    /// Seconds between streamed updates.
    #[arg(long = "stream-interval")]
    pub stream_interval: Option<i64>,
    /// `serial`, `cooperative`, `ar_batch`, `mtp_batch`,
    /// `mtp_cohort_experimental` or `hyper`.
    #[arg(long = "scheduler-mode")]
    pub scheduler_mode: Option<String>,
    /// Scheduling/batching preset.
    #[arg(long = "batching-preset")]
    pub batching_preset: Option<String>,
    /// MTP batch numerics.
    #[arg(long = "mtp-batch-numerics")]
    pub mtp_batch_numerics: Option<String>,
    /// Paged KV quantization (`off`).
    #[arg(long = "paged-kv-quantization")]
    pub paged_kv_quantization: Option<String>,
    /// How many retrieval models may stay resident.
    #[arg(long = "retrieval-max-resident")]
    pub retrieval_max_resident: Option<usize>,
    /// The context window, in tokens.
    #[arg(long = "context-window")]
    pub context_window: Option<usize>,
    /// Simulated total RAM envelope for memory planning, e.g. 48G. Defaults
    /// to MTPLX_MEMORY_BUDGET when set; unset auto-sizes from machine RAM.
    #[arg(long = "memory-budget")]
    pub memory_budget: Option<String>,
    /// Serve past this machine's memory fit when choosing the default
    /// context window and reading the memory plan: the default window is
    /// the model's own maximum again. MTPLX_ALLOW_SWAP=1 is the env form.
    #[arg(long = "allow-swap")]
    pub allow_swap: bool,
    /// The SSD session cache's maximum size (`auto`).
    #[arg(long = "ssd-session-cache-max-size")]
    pub ssd_session_cache_max_size: Option<String>,
    /// The shortest session prefix the SSD cache stores.
    #[arg(long = "ssd-session-cache-min-prefix-tokens")]
    pub ssd_session_cache_min_prefix_tokens: Option<usize>,
    /// The draft sampler's top-p.
    #[arg(long = "draft-top-p")]
    pub draft_top_p: Option<f64>,
    /// The draft sampler's top-k.
    #[arg(long = "draft-top-k")]
    pub draft_top_k: Option<i64>,
    /// The draft sampler's RNG source.
    #[arg(long = "draft-sampler-source")]
    pub draft_sampler_source: Option<String>,
    /// `hybrid`, `native` or `compact`.
    #[arg(long = "tool-prompt-mode")]
    pub tool_prompt_mode: Option<String>,
    /// `tokenizer`, `local_qwen36`, `froggeric_v19`,
    /// `froggeric_v21_3` or `custom`.
    #[arg(long = "chat-template-profile")]
    pub chat_template_profile: Option<String>,
    /// The server's default temperature.
    #[arg(long = "temperature")]
    pub temperature: Option<f64>,
    /// The server's default top-p.
    #[arg(long = "top-p")]
    pub top_p: Option<f64>,
    /// The server's default top-k.
    #[arg(long = "top-k")]
    pub top_k: Option<i64>,
    /// `qwen4`, ... .
    #[arg(long = "reasoning-parser")]
    pub reasoning_parser: Option<String>,
    /// `low`, `medium`, `high`, `xhigh`, `off`.
    #[arg(long = "reasoning-effort")]
    pub reasoning_effort: Option<String>,
    /// Enable thinking for requests that do not choose.
    #[arg(long = "enable-thinking")]
    pub enable_thinking: bool,
    /// Disable thinking for requests that do not choose.
    #[arg(long = "no-enable-thinking")]
    pub no_enable_thinking: bool,
    /// The largest response a request may ask for.
    #[arg(long = "max-response-tokens")]
    pub max_response_tokens: Option<i64>,
    /// Python's scheduler lane cap.
    #[arg(long = "max-active-requests")]
    pub max_active_requests: Option<usize>,
    /// The prefill chunk size, in tokens.
    #[arg(long = "prefill-chunk-tokens")]
    pub prefill_chunk_tokens: Option<usize>,
    /// `smart`, `max`, `off`, `default`, ... .
    #[arg(long = "fan-mode")]
    pub fan_mode: Option<String>,
}

impl ProductionFlags {
    /// Reject values the Python server would reject, and note Python-only
    /// choices the Rust engine serves with its own equivalent.
    ///
    /// # Errors
    ///
    /// Fails for an invalid flag value.
    pub fn validate(&self) -> Result<()> {
        if self.enable_thinking && self.no_enable_thinking {
            bail!("--enable-thinking and --no-enable-thinking conflict");
        }
        if let Some(mode) = self.paged_kv_quantization.as_deref()
            && !mode.eq_ignore_ascii_case("off")
        {
            bail!(
                "the Rust port does not implement paged KV quantization; pass --paged-kv-quantization off"
            );
        }
        if let Some(mode) = self.tool_prompt_mode.as_deref() {
            let mode = mode.trim().to_ascii_lowercase();
            if !matches!(mode.as_str(), "hybrid" | "native" | "compact") {
                bail!("unknown --tool-prompt-mode {mode}; expected hybrid, native or compact");
            }
        }
        if let Some(mode) = self.chat_template_profile.as_deref() {
            if !matches!(
                mode,
                "tokenizer" | "local_qwen36" | "froggeric_v19" | "froggeric_v21_3" | "custom"
            ) {
                bail!("unknown --chat-template-profile {mode}");
            }
            if mode != "tokenizer" {
                eprintln!(
                    "note: --chat-template-profile {mode} is accepted; the Rust port serves the pack's tokenizer template"
                );
            }
        }
        if let Some(mode) = self.preserve_thinking.as_deref() {
            if !matches!(mode, "auto" | "on" | "off") {
                bail!("unknown --preserve-thinking {mode}; expected auto, on or off");
            }
            if mode != "auto" {
                eprintln!(
                    "note: --preserve-thinking {mode} is accepted; the Rust port currently uses auto"
                );
            }
        }
        if let Some(mode) = self.reasoning_parser.as_deref()
            && mode != "qwen4"
        {
            eprintln!("note: --reasoning-parser {mode} is accepted; the Rust port parses qwen4");
        }
        if let Some(mode) = self.backend_id.as_deref()
            && mode != "native_mtp"
        {
            eprintln!(
                "note: --backend-id {mode} is accepted; the Rust engine reports the native MTP backend"
            );
        }
        if let Some(profile) = self.profile.as_deref() {
            let profile = profile.trim().to_ascii_lowercase();
            if !matches!(
                profile.as_str(),
                "stable" | "performance-cold" | "sustained" | "turbo" | "exact" | "max-diagnostic"
            ) {
                bail!("unknown --profile {profile}");
            }
            if profile != "turbo" {
                eprintln!(
                    "note: --profile {profile} is accepted; the Rust port uses its default kernel set"
                );
            }
        }
        if let Some(bits) = self.draft_lm_head_bits
            && !matches!(bits, 4 | 8)
        {
            bail!("--draft-lm-head-bits must be 4 or 8");
        }
        if let Some(group) = self.draft_lm_head_group_size
            && group != 64
        {
            bail!("--draft-lm-head-group-size must be 64");
        }
        if let Some(mode) = self.draft_lm_head_mode.as_deref()
            && !mode.eq_ignore_ascii_case("affine")
        {
            bail!("--draft-lm-head-mode must be affine");
        }
        self.validate_draft_head_environment(|name| std::env::var(name).ok())?;
        if let Some(source) = self.draft_sampler_source.as_deref()
            && !source.eq_ignore_ascii_case("default")
        {
            eprintln!(
                "note: --draft-sampler-source {source} is accepted; the Rust port uses the request sampler's draw"
            );
        }
        if let Some(mode) = self.scheduler_mode.as_deref() {
            if !matches!(
                mode,
                "serial"
                    | "cooperative"
                    | "ar_batch"
                    | "mtp_batch"
                    | "mtp_cohort_experimental"
                    | "hyper"
            ) {
                bail!("unknown --scheduler-mode {mode}");
            }
            if mode != "serial" {
                eprintln!(
                    "note: --scheduler-mode {mode} is accepted; the Rust port uses its lane scheduler"
                );
            }
        }
        if let Some(preset) = self.batching_preset.as_deref()
            && !matches!(preset, "solo" | "latency" | "agent" | "throughput")
        {
            bail!("unknown --batching-preset {preset}");
        }
        if let Some(mode) = self.mtp_batch_numerics.as_deref()
            && !matches!(mode, "throughput" | "balanced" | "b1-exact")
        {
            bail!("unknown --mtp-batch-numerics {mode}");
        }
        if let Some(size) = self.ssd_session_cache_max_size.as_deref()
            && !size.eq_ignore_ascii_case("auto")
        {
            eprintln!(
                "note: --ssd-session-cache-max-size {size} is accepted; the Rust bank sizes itself from free memory"
            );
        }
        if let Some(tokens) = self.context_window
            && tokens < 4096
        {
            bail!("--context-window must be at least 4096");
        }
        self.resolved_memory_budget()?;
        if let Some(tokens) = self.prefill_chunk_tokens
            && tokens == 0
        {
            bail!("--prefill-chunk-tokens must be positive");
        }
        if let Some(active) = self.max_active_requests
            && active == 0
        {
            bail!("--max-active-requests must be positive");
        }
        Ok(())
    }

    /// Refuse a draft-head or FRSPEC environment the port would otherwise
    /// accept and silently ignore. The values are passed in so tests can
    /// exercise the rules without touching the process environment.
    ///
    /// # Errors
    ///
    /// Fails for an unsupported head layout, vocabulary, row count, pack bit
    /// width or the legacy head swap.
    fn validate_draft_head_environment(
        &self,
        get: impl Fn(&str) -> Option<String>,
    ) -> Result<()> {
        let get = |name: &str| get(name).map(|value| value.trim().to_owned());
        let nonempty = |name: &str| get(name).filter(|value| !value.is_empty());
        if let Some(bits) = nonempty("MTPLX_RS_DRAFT_LM_HEAD_BITS")
            && !matches!(bits.as_str(), "4" | "8")
        {
            bail!("MTPLX_RS_DRAFT_LM_HEAD_BITS={bits:?}: expected 4 or 8");
        }
        if let Some(group) = nonempty("MTPLX_RS_DRAFT_LM_HEAD_GROUP_SIZE")
            && group != "64"
        {
            bail!("MTPLX_RS_DRAFT_LM_HEAD_GROUP_SIZE={group:?}: expected 64");
        }
        if let Some(mode) = nonempty("MTPLX_RS_DRAFT_LM_HEAD_MODE")
            && !mode.eq_ignore_ascii_case("affine")
        {
            bail!("MTPLX_RS_DRAFT_LM_HEAD_MODE={mode:?}: expected affine");
        }
        if let Some(vocab) = nonempty("MTPLX_FRSPEC_VOCAB")
            && vocab != "builtin:qwen38-code-64k"
        {
            bail!(
                "MTPLX_FRSPEC_VOCAB={vocab:?}: the Rust port serves only builtin:qwen38-code-64k"
            );
        }
        if let Some(n) = nonempty("MTPLX_FRSPEC_N")
            && n != "65536"
        {
            bail!("MTPLX_FRSPEC_N={n:?}: the built-in vocabulary only supports 65536 rows");
        }
        if let Some(pack) = nonempty("MTPLX_FRSPEC_PACK_BITS")
            && pack != "4"
        {
            bail!("MTPLX_FRSPEC_PACK_BITS={pack:?}: the Rust port packs the compact draft head at 4 bits");
        }
        if let Some(legacy) = nonempty("MTPLX_FRSPEC_LEGACY")
            && matches!(
                legacy.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "enabled"
            )
        {
            bail!("MTPLX_FRSPEC_LEGACY is not supported by the Rust port");
        }
        Ok(())
    }

    /// The drafter depths/widths the generation mode asks for.
    ///
    /// Python loads both drafters when the pack carries both and selects the
    /// active one at run time, so a generation mode only supplies a missing
    /// default and never removes the other drafter.
    ///
    /// # Errors
    ///
    /// Fails for an unknown mode or a mode that conflicts with a drafter.
    pub fn effective_drafters(
        &self,
        mtp_depth: usize,
        block_width: usize,
    ) -> Result<(usize, usize)> {
        let Some(mode) = self.generation_mode.as_deref() else {
            return Ok((mtp_depth, block_width));
        };
        match mode.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "ar" => Ok((mtp_depth, block_width)),
            "mtp" => Ok((if mtp_depth > 0 { mtp_depth } else { 2 }, block_width)),
            "block-drafter" => Ok((mtp_depth, if block_width > 0 { block_width } else { 8 })),
            other => bail!("unknown --generation-mode {other}; expected ar, mtp or block-drafter"),
        }
    }

    /// The positive memory budget `--memory-budget` or
    /// `MTPLX_MEMORY_BUDGET` selects, parsed like Python's server
    /// `_parse_byte_limit`. Zero and negative values mean no budget; a value
    /// that is not a byte size is refused.
    ///
    /// # Errors
    ///
    /// Fails for a value Python's parser would refuse, or one that does not
    /// fit `u64`.
    pub fn resolved_memory_budget(&self) -> Result<Option<u64>> {
        let (source, raw) = match self.memory_budget.as_deref().filter(|raw| !raw.is_empty()) {
            Some(raw) => ("--memory-budget", raw.to_owned()),
            None => match std::env::var(mtplx_engine::memory_plan::MEMORY_BUDGET_ENV) {
                Ok(raw) => ("MTPLX_MEMORY_BUDGET", raw),
                Err(_) => return Ok(None),
            },
        };
        match mtplx_engine::memory_plan::parse_byte_limit(&raw) {
            Ok(Some(bytes)) if bytes > 0 => {
                let Ok(bytes) = u64::try_from(bytes) else {
                    bail!("{source} {raw:?} does not fit a byte count");
                };
                Ok(Some(bytes))
            }
            Ok(_) => Ok(None),
            Err(error) => bail!("{source} {raw:?}: {error}"),
        }
    }

    /// The scheduler's lane cap the flags ask for, if any.
    #[must_use]
    pub fn max_lanes(&self) -> Option<usize> {
        if let Some(active) = self.max_active_requests {
            return Some(active);
        }
        self.scheduler_mode
            .as_deref()
            .is_some_and(|mode| mode == "serial")
            .then_some(1)
    }

    /// Python's generation modes draft sampled requests too; the Rust CLI's
    /// `--sampled-speculation` is opt-in, so a production `--generation-mode`
    /// turns it on to match.
    #[must_use]
    pub fn sampled_speculation_default(&self) -> bool {
        self.generation_mode.as_deref().is_some_and(|mode| {
            matches!(
                mode.trim().to_ascii_lowercase().replace('_', "-").as_str(),
                "mtp" | "block-drafter"
            )
        })
    }

    /// Python's block-prefix session restore is on by default. A production
    /// profile (the live launch uses `--profile turbo`) takes that default
    /// unless `MTPLX_RS_SESSION_BANK_RESTORE` or `--session-bank-restore`
    /// names another mode.
    #[must_use]
    pub fn session_bank_restore_default(&self) -> Option<bool> {
        self.profile.as_ref().map(|_| true)
    }

    /// The engine mode the launch selects.
    ///
    /// Python's default `--speculation auto` makes an installed block drafter
    /// the active one even with `--generation-mode mtp`, which is how the live
    /// production service reports `block-drafter` while its launch line says
    /// `mtp`. `Auto` keeps that preference, and falls back to whichever
    /// drafter actually loaded.
    #[must_use]
    pub fn draft_mode(&self) -> DraftMode {
        match self.generation_mode.as_deref() {
            Some(mode) if mode.trim().eq_ignore_ascii_case("ar") => DraftMode::Ar,
            Some(mode)
                if mode
                    .trim()
                    .to_ascii_lowercase()
                    .replace('_', "-")
                    .eq("block-drafter") =>
            {
                DraftMode::BlockDrafter
            }
            _ => DraftMode::Auto,
        }
    }

    /// The block-drafter width Python installs by default: the turbo profile
    /// loads the width-8 drafter whenever the pack has one and the launch is
    /// not AR-only. Production keeps that width for greedy lossless requests
    /// and lets its cost/acceptance controller choose between 4 and 8 for
    /// sampled requests; unlike the port's explicit `--adaptive-block-width`
    /// it does not narrow to 4 at a fixed 2,048-token prompt threshold.
    /// [`ProductionFlags::block_width_policy`] resolves the whole policy.
    #[must_use]
    pub fn auto_block_width(&self, has_block: bool) -> Option<usize> {
        let turbo = self
            .profile
            .as_deref()
            .is_some_and(|profile| profile.trim().eq_ignore_ascii_case("turbo"));
        let ar = self
            .generation_mode
            .as_deref()
            .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("ar"));
        (turbo && has_block && !ar).then_some(8)
    }

    /// Resolve the production block-width policy for a launch.
    ///
    /// The auto width (turbo profile, block drafter present, not AR) is the
    /// production width 8 with no context cap and with the cost/acceptance
    /// width controller armed for sampled requests. An explicit
    /// `--block-width` keeps its existing meaning: a fixed width, plus the
    /// long-context cap only if `--adaptive-block-width` was also passed. An
    /// explicit width is a pin, so it leaves the controller off.
    #[must_use]
    pub fn block_width_policy(
        &self,
        has_block: bool,
        block_width: usize,
        adaptive_cap: bool,
    ) -> BlockWidthPolicy {
        if block_width == 0
            && let Some(width) = self.auto_block_width(has_block)
        {
            BlockWidthPolicy {
                width,
                adaptive_cap: false,
                depth_controller: true,
            }
        } else {
            BlockWidthPolicy {
                width: block_width,
                adaptive_cap,
                depth_controller: false,
            }
        }
    }

    /// Publish the armed cost/acceptance width controller to the engine,
    /// unless the operator set the switch themselves. Like
    /// [`ProductionFlags::apply_environment`], called before the async
    /// runtime and engine thread start.
    pub fn apply_depth_controller(&self, armed: bool) {
        if armed && std::env::var_os(DEPTH_CONTROLLER_ENV).is_none() {
            // SAFETY: `serve` calls this on the main thread before the async
            // runtime and engine worker exist; no other thread reads the
            // environment yet.
            unsafe { std::env::set_var(DEPTH_CONTROLLER_ENV, "1") };
        }
    }

    /// Apply the flags that select engine kernels or process settings. The
    /// caller invokes this before the async runtime and engine thread start.
    ///
    /// # Errors
    ///
    /// Fails for a context window, memory budget or prefilling size the
    /// engine cannot use.
    pub fn apply_environment(&self) -> Result<()> {
        let set = |name: &str, value: String| {
            // SAFETY: `serve` calls this on the main thread before the async
            // runtime and engine worker exist; no other thread reads the
            // environment yet.
            unsafe { std::env::set_var(name, value) };
        };
        if let Some(tokens) = self.context_window {
            set("MTPLX_CONTEXT_LIMIT", tokens.to_string());
        }
        // The flag is the public surface; the environment is the plumbing the
        // engine and server read once at startup, as Python writes its
        // parsed budget back into MTPLX_MEMORY_BUDGET.
        if self
            .memory_budget
            .as_deref()
            .is_some_and(|raw| !raw.is_empty())
        {
            let budget = self.resolved_memory_budget()?;
            set(
                mtplx_engine::memory_plan::MEMORY_BUDGET_ENV,
                budget.map_or_else(|| "0".to_owned(), |bytes| bytes.to_string()),
            );
        } else if let Some(budget) = self.resolved_memory_budget()? {
            set(
                mtplx_engine::memory_plan::MEMORY_BUDGET_ENV,
                budget.to_string(),
            );
        }
        if self.allow_swap {
            set(mtplx_engine::memory_plan::ALLOW_SWAP_ENV, "1".to_owned());
        }
        if let Some(mode) = &self.fan_mode {
            set("MTPLX_FAN_MODE", mode.clone());
        }
        if let Some(tokens) = self.prefill_chunk_tokens {
            set("MTPLX_PREFILL_CHUNK_SIZE", tokens.to_string());
        }
        if let Some(tokens) = self.ssd_session_cache_min_prefix_tokens {
            set("MTPLX_RS_SSD_MIN_PREFIX_TOKENS", tokens.to_string());
        }
        if let Some(models) = self.retrieval_max_resident {
            set("MTPLX_RS_RETRIEVAL_MAX_RESIDENT", models.to_string());
        }
        // The draft-head flags are the public surface; the model crate reads
        // the layout once at load. Production's default is 4-bit/g64 affine,
        // so an omitted flag leaves these unset.
        if let Some(bits) = self.draft_lm_head_bits {
            set(DRAFT_HEAD_BITS_ENV, bits.to_string());
        }
        if let Some(group) = self.draft_lm_head_group_size {
            set(DRAFT_HEAD_GROUP_ENV, group.to_string());
        }
        if let Some(mode) = &self.draft_lm_head_mode {
            set(DRAFT_HEAD_MODE_ENV, mode.trim().to_ascii_lowercase());
        }
        if let Some(profile) = &self.profile {
            let profile = profile.trim().to_ascii_lowercase();
            set("MTPLX_RS_PROFILE", profile.clone());
            if profile == "turbo" {
                for (name, value) in [
                    ("MTPLX_RS_FREE_QPRODUCT", "1"),
                    ("MTPLX_RS_QSA_ROWS_ATTEND", "1"),
                    ("MTPLX_RS_QSA_DENSE_VERIFY", "1"),
                    ("MTPLX_RS_PRODUCTION_VERIFY", "1"),
                    ("MTPLX_FUSED_HC_V3", "1"),
                    ("MTPLX_FUSED_GDN_INPROJ", "1"),
                    ("MTPLX_QWEN4_HC_VERIFY_READ", "1"),
                    ("MTPLX_PLE_FAST_DECODE", "1"),
                    ("MTPLX_RS_PLE_PRODUCTION", "1"),
                    // Production's profile environment installs the compact
                    // FRSPEC draft head; the defaults are the same, and an
                    // explicit --draft-lm-head-bits 8 still packs the table
                    // at 4 bits as the live profile does.
                    ("MTPLX_FRSPEC_DRAFT", "1"),
                    ("MTPLX_FRSPEC_PACK_BITS", "4"),
                    ("MTPLX_FRSPEC_VOCAB", "builtin:qwen38-code-64k"),
                ] {
                    if std::env::var_os(name).is_none() {
                        set(name, value.to_owned());
                    }
                }
            }
        }
        Ok(())
    }

    /// The startup live settings these flags select, validated through the
    /// same path as `POST /v1/mtplx/settings`.
    ///
    /// # Errors
    ///
    /// Fails for a value the settings schema refuses.
    pub fn startup_settings(&self, draft_temperature: f64) -> Result<Vec<(String, Value)>> {
        let mut payload = Map::new();
        if let Some(mode) = &self.reasoning_mode {
            payload.insert("reasoning".into(), json!(mode));
        }
        if let Some(parser) = &self.reasoning_parser {
            payload.insert("reasoning_parser".into(), json!(parser));
        }
        if let Some(effort) = &self.reasoning_effort {
            payload.insert("reasoning_effort".into(), json!(effort));
        }
        if self.enable_thinking {
            payload.insert("enable_thinking".into(), json!(true));
        }
        if self.no_enable_thinking {
            payload.insert("enable_thinking".into(), json!(false));
        }
        if let Some(value) = self.temperature {
            payload.insert("temperature".into(), json!(value));
        }
        if let Some(value) = self.top_p {
            payload.insert("top_p".into(), json!(value));
        }
        if let Some(value) = self.top_k {
            payload.insert("top_k".into(), json!(value));
        }
        if let Some(value) = self.draft_top_p {
            payload.insert("draft_top_p".into(), json!(value));
        }
        if let Some(value) = self.draft_top_k {
            payload.insert("draft_top_k".into(), json!(value));
        }
        payload.insert("draft_temperature".into(), json!(draft_temperature));
        if let Some(value) = self.stream_interval {
            payload.insert("stream_interval".into(), json!(value));
        }
        if let Some(value) = self.max_response_tokens {
            payload.insert("max_response_tokens".into(), json!(value));
        }
        mtplx_api::settings::validate_update(&payload).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockWidthPolicy, DEPTH_CONTROLLER_ENV, ProductionFlags};

    #[test]
    fn memory_budget_parses_like_pythons_byte_limit() {
        let budget = |raw: &str| {
            ProductionFlags {
                memory_budget: Some(raw.to_owned()),
                ..ProductionFlags::default()
            }
            .resolved_memory_budget()
        };
        assert_eq!(budget("48G").expect("48G"), Some(48 * (1_u64 << 30)));
        assert_eq!(budget("48GB").expect("48GB"), Some(48 * (1_u64 << 30)));
        assert_eq!(budget("48GiB").expect("48GiB"), Some(48 * (1_u64 << 30)));
        assert_eq!(budget("1.5GiB").expect("1.5GiB"), Some(1_610_612_736));
        assert_eq!(budget("0").expect("zero"), None);
        assert_eq!(budget("-5G").expect("negative"), None);
        assert!(budget("lots").is_err());
        assert!(
            ProductionFlags {
                memory_budget: Some("48G".to_owned()),
                ..ProductionFlags::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            ProductionFlags {
                memory_budget: Some("lots".to_owned()),
                ..ProductionFlags::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn memory_budget_and_allow_swap_reach_the_engine_environment() {
        let budget_env = mtplx_engine::memory_plan::MEMORY_BUDGET_ENV;
        let swap_env = mtplx_engine::memory_plan::ALLOW_SWAP_ENV;
        let previous_budget = std::env::var_os(budget_env);
        let previous_swap = std::env::var_os(swap_env);
        let flags = ProductionFlags {
            memory_budget: Some("48G".to_owned()),
            allow_swap: true,
            ..ProductionFlags::default()
        };
        flags.validate().expect("the flags validate");
        let applied = flags.apply_environment();
        let observed = (std::env::var(budget_env).ok(), std::env::var(swap_env).ok());
        // SAFETY: this test is the only writer of these two variables in the
        // CLI test binary; restoring them leaves the harness environment as
        // it was for any later reader.
        unsafe {
            match &previous_budget {
                Some(value) => std::env::set_var(budget_env, value),
                None => std::env::remove_var(budget_env),
            }
            match &previous_swap {
                Some(value) => std::env::set_var(swap_env, value),
                None => std::env::remove_var(swap_env),
            }
        }
        applied.expect("the flags apply");
        assert_eq!(
            observed.0,
            Some((48 * (1_u64 << 30)).to_string()),
            "the parsed flag is published as canonical bytes"
        );
        assert_eq!(observed.1, Some("1".to_owned()));
    }

    /// The production profile asks for the port's production-faithful verify
    /// scope, the one-row 8-bit hyper-connection read, and a block prefill
    /// that includes the last prompt token, each unless the operator set it.
    #[test]
    fn turbo_profile_arms_the_production_verify_lanes() {
        let keys = [
            "MTPLX_RS_PROFILE",
            "MTPLX_RS_FREE_QPRODUCT",
            "MTPLX_RS_QSA_ROWS_ATTEND",
            "MTPLX_RS_QSA_DENSE_VERIFY",
            "MTPLX_RS_PRODUCTION_VERIFY",
            "MTPLX_FUSED_HC_V3",
            "MTPLX_FUSED_GDN_INPROJ",
            "MTPLX_RS_BLOCK_PREFILL_ALL",
            "MTPLX_QWEN4_HC_VERIFY_READ",
            "MTPLX_PLE_FAST_DECODE",
            "MTPLX_RS_PLE_PRODUCTION",
            "MTPLX_FRSPEC_DRAFT",
            "MTPLX_FRSPEC_PACK_BITS",
            "MTPLX_FRSPEC_VOCAB",
        ];
        let previous: Vec<(&str, Option<std::ffi::OsString>)> = keys
            .iter()
            .map(|key| (*key, std::env::var_os(key)))
            .collect();
        // SAFETY: this test runs in the CLI test binary; it restores every
        // variable it clears before asserting, as the memory-budget test does.
        unsafe {
            for key in keys {
                std::env::remove_var(key);
            }
        }
        let flags = ProductionFlags {
            profile: Some("turbo".to_owned()),
            ..ProductionFlags::default()
        };
        let applied = flags.apply_environment();
        let observed: Vec<(&str, Option<String>)> = keys
            .iter()
            .map(|key| (*key, std::env::var(key).ok()))
            .collect();
        unsafe {
            for (key, value) in &previous {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        applied.expect("the turbo flags apply");
        let value = |name: &str| {
            observed
                .iter()
                .find(|(key, _)| *key == name)
                .and_then(|(_, value)| value.clone())
        };
        for name in [
            "MTPLX_RS_PRODUCTION_VERIFY",
            "MTPLX_FUSED_HC_V3",
            "MTPLX_FUSED_GDN_INPROJ",
        ] {
            assert_eq!(value(name).as_deref(), Some("1"), "{name}");
        }
        assert_eq!(value("MTPLX_FRSPEC_DRAFT").as_deref(), Some("1"));
        assert_eq!(value("MTPLX_FRSPEC_PACK_BITS").as_deref(), Some("4"));
        assert_eq!(
            value("MTPLX_FRSPEC_VOCAB").as_deref(),
            Some("builtin:qwen38-code-64k")
        );
        assert_eq!(
            value("MTPLX_RS_BLOCK_PREFILL_ALL"),
            None,
            "the turbo profile keeps the block prompt split production's prefill matches"
        );
    }

    /// Production's width 8 is the auto width for the turbo profile, with no
    /// fixed 2,048-token context cap, and its sampled cost/acceptance
    /// controller is armed. An explicit `--block-width` stays a pin and
    /// `--adaptive-block-width` keeps its long-context cap.
    #[test]
    fn production_width_policy_keeps_width_8_and_arms_the_controller() {
        let turbo = ProductionFlags {
            profile: Some("turbo".to_owned()),
            ..ProductionFlags::default()
        };
        assert_eq!(turbo.auto_block_width(true), Some(8));
        assert_eq!(
            turbo.block_width_policy(true, 0, false),
            BlockWidthPolicy {
                width: 8,
                adaptive_cap: false,
                depth_controller: true,
            }
        );
        assert_eq!(
            turbo.block_width_policy(true, 8, false),
            BlockWidthPolicy {
                width: 8,
                adaptive_cap: false,
                depth_controller: false,
            },
            "an explicit --block-width 8 is a pin"
        );
        assert_eq!(
            turbo.block_width_policy(true, 6, true),
            BlockWidthPolicy {
                width: 6,
                adaptive_cap: true,
                depth_controller: false,
            }
        );
        assert_eq!(
            turbo.block_width_policy(false, 0, false),
            BlockWidthPolicy {
                width: 0,
                adaptive_cap: false,
                depth_controller: false,
            }
        );
        let stable = ProductionFlags {
            profile: Some("stable".to_owned()),
            ..ProductionFlags::default()
        };
        assert_eq!(stable.block_width_policy(true, 0, false).width, 0);

        let previous = std::env::var_os(DEPTH_CONTROLLER_ENV);
        // SAFETY: this test is the only writer of this switch in the CLI test
        // binary and restores it before returning.
        unsafe { std::env::remove_var(DEPTH_CONTROLLER_ENV) };
        turbo.apply_depth_controller(true);
        let armed = std::env::var(DEPTH_CONTROLLER_ENV).ok();
        unsafe { std::env::set_var(DEPTH_CONTROLLER_ENV, "0") };
        turbo.apply_depth_controller(true);
        let operator = std::env::var(DEPTH_CONTROLLER_ENV).ok();
        unsafe {
            match &previous {
                Some(value) => std::env::set_var(DEPTH_CONTROLLER_ENV, value),
                None => std::env::remove_var(DEPTH_CONTROLLER_ENV),
            }
        }
        assert_eq!(armed.as_deref(), Some("1"));
        assert_eq!(
            operator.as_deref(),
            Some("0"),
            "an operator switch is not overwritten"
        );
    }

    /// The draft-head flags are validated and published to the environment
    /// the model crate reads, so `--draft-lm-head-bits 8` reaches the head
    /// instead of being accepted and ignored.
    #[test]
    fn draft_lm_head_flags_validate_and_publish_their_layout() {
        let keys = [
            "MTPLX_RS_DRAFT_LM_HEAD_BITS",
            "MTPLX_RS_DRAFT_LM_HEAD_GROUP_SIZE",
            "MTPLX_RS_DRAFT_LM_HEAD_MODE",
        ];
        let previous: Vec<(&str, Option<std::ffi::OsString>)> = keys
            .iter()
            .map(|key| (*key, std::env::var_os(key)))
            .collect();
        // SAFETY: this test is the only writer of these three variables in
        // the CLI test binary and restores them before returning.
        unsafe {
            for key in keys {
                std::env::remove_var(key);
            }
        }
        let flags = ProductionFlags {
            draft_lm_head_bits: Some(8),
            draft_lm_head_group_size: Some(64),
            draft_lm_head_mode: Some("affine".to_owned()),
            ..ProductionFlags::default()
        };
        flags.validate().expect("the draft-head flags validate");
        let applied = flags.apply_environment();
        let observed: Vec<Option<String>> = keys.iter().map(|key| std::env::var(key).ok()).collect();
        unsafe {
            for (key, value) in &previous {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        applied.expect("the draft-head flags apply");
        assert_eq!(
            observed,
            vec![
                Some("8".to_owned()),
                Some("64".to_owned()),
                Some("affine".to_owned())
            ]
        );
        for (bits, group, mode) in [
            (Some(6), None, None),
            (None, Some(32), None),
            (None, None, Some("symmetric")),
        ] {
            assert!(
                ProductionFlags {
                    draft_lm_head_bits: bits,
                    draft_lm_head_group_size: group,
                    draft_lm_head_mode: mode.map(str::to_owned),
                    ..ProductionFlags::default()
                }
                .validate()
                .is_err()
            );
        }
    }

    /// An unsupported draft-head/FRSPEC environment is refused at launch
    /// instead of being silently ignored by the engine.
    #[test]
    fn draft_head_environment_is_validated_not_ignored() {
        let flags = ProductionFlags::default();
        let check = |values: &[(&str, &str)]| {
            flags.validate_draft_head_environment(|name| {
                values
                    .iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| (*value).to_owned())
            })
        };
        assert!(check(&[]).is_ok());
        assert!(check(&[("MTPLX_RS_DRAFT_LM_HEAD_BITS", "8")]).is_ok());
        assert!(check(&[("MTPLX_RS_DRAFT_LM_HEAD_BITS", "4")]).is_ok());
        assert!(check(&[("MTPLX_RS_DRAFT_LM_HEAD_GROUP_SIZE", "64")]).is_ok());
        assert!(check(&[("MTPLX_RS_DRAFT_LM_HEAD_MODE", "affine")]).is_ok());
        assert!(check(&[("MTPLX_FRSPEC_VOCAB", "builtin:qwen38-code-64k")]).is_ok());
        assert!(check(&[("MTPLX_FRSPEC_N", "65536")]).is_ok());
        assert!(check(&[("MTPLX_FRSPEC_PACK_BITS", "4")]).is_ok());
        for bad in [
            ("MTPLX_RS_DRAFT_LM_HEAD_BITS", "6"),
            ("MTPLX_RS_DRAFT_LM_HEAD_GROUP_SIZE", "32"),
            ("MTPLX_RS_DRAFT_LM_HEAD_MODE", "symmetric"),
            ("MTPLX_FRSPEC_VOCAB", "custom"),
            ("MTPLX_FRSPEC_N", "32768"),
            ("MTPLX_FRSPEC_PACK_BITS", "3"),
            ("MTPLX_FRSPEC_LEGACY", "1"),
        ] {
            assert!(check(&[bad]).is_err(), "{bad:?}");
        }
    }
}
