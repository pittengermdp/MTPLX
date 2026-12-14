//! The Metal memory caps and the GPU residency keepalive.
//!
//! Python's server sets MLX's memory and wired limits at startup
//! (`_apply_metal_memory_caps` over `mtplx/memory_plan.py`), runs a small
//! warm-up generation before it reports ready, and beats the GPU with a tiny
//! kernel every second while a request finished within the last 600 s, so
//! macOS does not drop the process's Metal residency about 2.5 s after its
//! last command buffer. This module is that policy on the engine thread: the
//! pure arithmetic ([`plan`], [`parse_size`]), the side effects ([`apply`],
//! [`beat`]) and the idle-wait policy ([`Keepalive`]).
//!
//! The arithmetic is integer-only, as Python's `int(total * 0.6)` needs: 75%
//! is `total / 4 * 3` and 60% is `total * 3 / 5`, the form that gives
//! 82,463,372,083 for 128 GiB of RAM.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use mtplx_mlx::mlx_rs::{self, Array, Device, DeviceInfoValue};
use serde::{Deserialize, Serialize};

/// One gibibyte.
const GIB: u64 = 1 << 30;

/// The size suffixes [`parse_size`] reads, in the order it tries them.
const SUFFIXES: [(&str, u64); 12] = [
    ("tib", 1 << 40),
    ("tb", 1 << 40),
    ("t", 1 << 40),
    ("gib", 1 << 30),
    ("gb", 1 << 30),
    ("g", 1 << 30),
    ("mib", 1 << 20),
    ("mb", 1 << 20),
    ("m", 1 << 20),
    ("kib", 1 << 10),
    ("kb", 1 << 10),
    ("k", 1 << 10),
];

/// The 75% rule: `min(total, max(8 GiB, 75% of total), 192 GiB)`.
fn ram_share(total: u64) -> u64 {
    total.min((8 * GIB).max(total / 4 * 3)).min(192 * GIB)
}

/// The OS margin kept outside the engine: `min(16 GiB, max(4 GiB, total / 8))`.
fn os_margin(total: u64) -> u64 {
    (16 * GIB).min((4 * GIB).max(total / 8))
}

/// The engine's default allocator envelope for a machine of `total` bytes:
/// the 75% rule, at most `total - 38 GiB` from 128 GiB up (a desktop's other
/// apps), and on Macs under 128 GiB lifted to a user-raised `system_wired`
/// above the 75% rule but inside the OS margin.
#[must_use]
pub fn usable_engine_bytes(total: u64, system_wired: Option<u64>) -> u64 {
    let share = ram_share(total);
    if total >= 128 * GIB {
        return share.min(total - 38 * GIB);
    }
    match system_wired {
        Some(wired) if wired > share => {
            let cap = total.saturating_sub(os_margin(total)).min(192 * GIB);
            share.max(wired.min(cap))
        }
        _ => share,
    }
}

/// The default wired (resident) limit: 60% of `total`, at least 4 GiB, at
/// most `memory_limit` and 160 GiB. A `memory_limit` past the 75% rule's
/// share lifts the wired cap to at most 160 GiB instead.
#[must_use]
pub fn default_wired(total: u64, memory_limit: u64) -> u64 {
    if memory_limit > ram_share(total) {
        return memory_limit.min(160 * GIB);
    }
    memory_limit
        .min((4 * GIB).max(total * 3 / 5))
        .min(160 * GIB)
}

/// The headroom a tail merge may claim on a machine of `total_ram` bytes
/// holding `active` bytes of MLX arrays: `None` when the RAM is unknown
/// (Python then always merges), else the engine's allocator envelope for the
/// machine, capped by its RAM and stripped of the active bytes (Python's
/// `_auto_prefill_available_headroom_bytes`). One difference: Python also
/// honors a user-raised `iogpu.wired_limit_mb` on Macs under 128 GiB, which
/// this port does not read, so its headroom there can be smaller.
#[must_use]
pub fn merge_headroom(total_ram: u64, active: u64) -> Option<u64> {
    if total_ram == 0 {
        return None;
    }
    Some(
        usable_engine_bytes(total_ram, None)
            .min(total_ram)
            .saturating_sub(active),
    )
}

/// A size in bytes from a string, as Python's `parse_memory_limit_bytes`
/// reads `MTPLX_MEMORY_LIMIT_BYTES`: trim, lowercase and drop `_`; a plain
/// integer is bytes; otherwise the first suffix of `tib tb t gib gb g mib mb
/// m kib kb k` multiplies the number before it, which may be a decimal
/// (`512 mb`, `1.5g`). A value of 0 or anything else that does not parse is
/// `None`.
#[must_use]
pub fn parse_size(raw: &str) -> Option<u64> {
    let text = raw.trim().to_lowercase().replace('_', "");
    if let Ok(bytes) = text.parse::<u64>() {
        return (bytes > 0).then_some(bytes);
    }
    for (suffix, multiplier) in SUFFIXES {
        let Some(number) = text.strip_suffix(suffix) else {
            continue;
        };
        let (digits, scale) = decimal(number.trim())?;
        // Multiply, then divide: the division truncates as Python's `int`
        // does. A value that does not fit the arithmetic is not a size this
        // engine can hold.
        let value = digits
            .checked_mul(u128::from(multiplier))?
            .checked_div(u128::checked_pow(10, scale)?)?;
        let bytes = u64::try_from(value).ok()?;
        return (bytes > 0).then_some(bytes);
    }
    None
}

/// The digits of a plain non-negative decimal number string and how many of
/// them sit after the point: `1.5` is 15 over one, `512` is 512 over none.
/// `None` for anything else, as Python's `float` refuses it.
fn decimal(text: &str) -> Option<(u128, u32)> {
    let Some((whole, fraction)) = text.split_once('.') else {
        return Some((text.parse().ok()?, 0));
    };
    let digits = format!("{whole}{fraction}").parse().ok()?;
    let scale = u32::try_from(fraction.len()).ok()?;
    Some((digits, scale))
}

/// What the engine committed to MLX at startup: Python's `metal_memory_caps`
/// receipt, in the fields the engine thread has.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryCaps {
    /// Whether the caps were applied to MLX.
    pub applied: bool,
    /// The machine's total RAM in bytes, 0 when unknown.
    pub total_ram_bytes: u64,
    /// The allocator limit in bytes.
    pub memory_limit_bytes: u64,
    /// Where the allocator limit came from: `"env"` exactly when
    /// `MTPLX_MEMORY_LIMIT_BYTES` parsed, else `"default"`.
    pub memory_limit_source: String,
    /// The wired (resident) limit in bytes.
    pub wired_limit_bytes: u64,
    /// The wired limit that was asked for, when macOS's recommended working
    /// set was lower and the engine wired that instead.
    pub wired_limit_requested_bytes: Option<u64>,
    /// macOS's recommended working set, when the engine wired it instead of
    /// the asked limit.
    pub system_wired_limit_bytes: Option<u64>,
    /// Why nothing was applied: `ram_unknown`, or the cap call's error.
    pub error: Option<String>,
    /// MLX's command-buffer size rule, as `main` set it before MLX's device
    /// existed ([`apply_command_buffer_rule`]). Not one of Python's receipt
    /// keys; `None` in a status written before the field existed.
    #[serde(default)]
    pub command_buffer: Option<CommandBufferRule>,
}

/// MLX's command-buffer size variable. MLX reads it once, when it creates its
/// Metal device, and from then on closes the open command buffer whenever the
/// buffers it has bound add up to more than that many MiB.
pub const MLX_BUFFER_ENV: &str = "MLX_MAX_MB_PER_BUFFER";

/// Python's operator setting for the same limit (`mtplx/mlx_process_env.py`):
/// a number of MiB, or `mlx`, `0`, `off`, `false`, `no` or `default` for MLX's
/// own limit.
pub const OVERRIDE_BUFFER_ENV: &str = "MTPLX_MLX_COMMAND_BUFFER_MB";

/// The decode buffer rule's switch, Python's rollback name: `mlx` (or `0`,
/// `off`, `false`) keeps MLX's limit, and `lifted` (or `1`, `on`, `true`)
/// lifts it for the whole process.
pub const DECODE_BUFFER_RULE_ENV: &str = "MTPLX_DECODE_BUFFER_RULE";

/// The lifted limit in MLX's unit, Python's `LIFTED_MB`: no set of arrays a
/// decode step binds reaches it.
pub const LIFTED_BUFFER_MB: u64 = 1 << 20;

/// Whether an unset [`DECODE_BUFFER_RULE_ENV`] lifts the limit. The lift is
/// process-wide, so it also reaches prefill. It stays off until prefill's
/// peak memory and time to first token are measured at 8K and 22.5K.
const LIFT_BY_DEFAULT: bool = false;

/// The `MTPLX_MLX_COMMAND_BUFFER_MB` values that leave MLX's limit alone.
const LEAVE_ALONE: [&str; 6] = ["0", "off", "false", "no", "mlx", "default"];

/// What the process told MLX about its command-buffer size limit, in the
/// shape of Python's `mlx_command_buffer_mb` receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandBufferRule {
    /// The limit in MiB, `None` for MLX's own (50 on a Max).
    pub value_mb: Option<u64>,
    /// Where it came from:
    /// - `operator:MLX_MAX_MB_PER_BUFFER` (`:unparsed` when it is not a
    ///   number): the operator set MLX's variable, and it stands;
    /// - `override:MTPLX_MLX_COMMAND_BUFFER_MB`, or `override:mlx_default`;
    /// - `rollback:MTPLX_DECODE_BUFFER_RULE`: the switch asked for MLX's limit;
    /// - `decode_rule:lifted`: the switch lifted it;
    /// - `default:lifted` or `default:mlx_default`: the switch is unset;
    /// - `unset`: nothing applied the rule in this process.
    pub source: String,
}

impl CommandBufferRule {
    fn new(value_mb: Option<u64>, source: &str) -> Self {
        Self {
            value_mb,
            source: source.to_owned(),
        }
    }
}

/// The command-buffer rule for the raw `MLX_MAX_MB_PER_BUFFER`,
/// `MTPLX_MLX_COMMAND_BUFFER_MB` and `MTPLX_DECODE_BUFFER_RULE` values, in
/// that order of precedence, with `lift_by_default` deciding an unset switch.
/// The operator's values come first, as in Python's `buffer_limits.enable`.
#[must_use]
pub fn plan_command_buffer(
    mlx_env: Option<&str>,
    override_env: Option<&str>,
    rule_env: Option<&str>,
    lift_by_default: bool,
) -> CommandBufferRule {
    if let Some(direct) = mlx_env.map(str::trim).filter(|raw| !raw.is_empty()) {
        return match direct.parse::<u64>() {
            Ok(mb) => CommandBufferRule::new(Some(mb), "operator:MLX_MAX_MB_PER_BUFFER"),
            Err(_) => CommandBufferRule::new(None, "operator:MLX_MAX_MB_PER_BUFFER:unparsed"),
        };
    }
    let wanted = override_env
        .map(|raw| raw.trim().to_lowercase())
        .filter(|raw| !raw.is_empty());
    if let Some(raw) = wanted {
        if LEAVE_ALONE.contains(&raw.as_str()) {
            return CommandBufferRule::new(None, "override:mlx_default");
        }
        // A number that does not parse is no choice: the switch decides.
        if let Ok(mb) = raw.parse::<i64>() {
            return match u64::try_from(mb) {
                Ok(mb) if mb > 0 => {
                    CommandBufferRule::new(Some(mb), "override:MTPLX_MLX_COMMAND_BUFFER_MB")
                }
                _ => CommandBufferRule::new(None, "override:mlx_default"),
            };
        }
    }
    match rule_env.map(|raw| raw.trim().to_lowercase()).as_deref() {
        Some("mlx" | "0" | "off" | "false") => {
            CommandBufferRule::new(None, "rollback:MTPLX_DECODE_BUFFER_RULE")
        }
        Some("lifted" | "1" | "on" | "true") => {
            CommandBufferRule::new(Some(LIFTED_BUFFER_MB), "decode_rule:lifted")
        }
        _ if lift_by_default => CommandBufferRule::new(Some(LIFTED_BUFFER_MB), "default:lifted"),
        _ => CommandBufferRule::new(None, "default:mlx_default"),
    }
}

/// The rule [`apply_command_buffer_rule`] put in place.
static COMMAND_BUFFER_RULE: OnceLock<CommandBufferRule> = OnceLock::new();

/// Decide MLX's command-buffer size rule from the environment
/// ([`plan_command_buffer`]) and, when it is this process's choice, put it in
/// `MLX_MAX_MB_PER_BUFFER` for MLX to read when it creates its Metal device.
/// MLX reads the variable only then, so a call after the first MLX call does
/// nothing. A second call keeps the first one's rule.
///
/// # Safety
///
/// It writes the process environment, which is sound only while no other
/// thread exists (another thread could read the environment at the same
/// time). Call it as the first statement of `main`, before any runtime,
/// profiler or logger starts a thread.
pub unsafe fn apply_command_buffer_rule() {
    if COMMAND_BUFFER_RULE.get().is_some() {
        return;
    }
    let read = |key: &str| std::env::var(key).ok();
    let rule = plan_command_buffer(
        read(MLX_BUFFER_ENV).as_deref(),
        read(OVERRIDE_BUFFER_ENV).as_deref(),
        read(DECODE_BUFFER_RULE_ENV).as_deref(),
        LIFT_BY_DEFAULT,
    );
    if let Some(mb) = rule.value_mb
        && !rule.source.starts_with("operator:")
    {
        // SAFETY: the caller guarantees this thread is the only one, so no
        // other thread reads the environment while it changes.
        unsafe { std::env::set_var(MLX_BUFFER_ENV, mb.to_string()) };
    }
    // Only this thread exists, so the cell is still empty.
    let _ = COMMAND_BUFFER_RULE.set(rule);
}

/// The command-buffer rule this process runs under: the one
/// [`apply_command_buffer_rule`] put in place, else the operator's
/// `MLX_MAX_MB_PER_BUFFER`, else `unset` (MLX's own limit).
#[must_use]
pub fn command_buffer_rule() -> CommandBufferRule {
    COMMAND_BUFFER_RULE.get().cloned().unwrap_or_else(|| {
        match plan_command_buffer(
            std::env::var(MLX_BUFFER_ENV).ok().as_deref(),
            None,
            None,
            false,
        ) {
            operator if operator.source.starts_with("operator:") => operator,
            _ => CommandBufferRule::new(None, "unset"),
        }
    })
}

/// The caps for a machine of `total` bytes with the recommended working set
/// `system_wired`: Python's `_apply_metal_memory_caps` arithmetic, pure.
/// `memory_env` and `wired_env` are the raw `MTPLX_MEMORY_LIMIT_BYTES` and
/// `MTPLX_WIRED_LIMIT_BYTES` values.
#[must_use]
pub fn plan(
    total: u64,
    system_wired: Option<u64>,
    memory_env: Option<&str>,
    wired_env: Option<&str>,
) -> MemoryCaps {
    let memory_from_env = memory_env.and_then(parse_size);
    let memory = memory_from_env.unwrap_or_else(|| usable_engine_bytes(total, system_wired));
    let memory_limit_source = if memory_from_env.is_some() {
        "env"
    } else {
        "default"
    };
    let wired_from_env = wired_env.and_then(parse_size);
    let mut wired = wired_from_env.unwrap_or_else(|| default_wired(total, memory));
    wired = wired.min(memory);
    let mut requested = None;
    let mut system = None;
    if let Some(limit) = system_wired
        && wired > limit
    {
        // macOS refuses a wired limit above its recommended working set, and
        // a refused limit wires nothing: wire what it allows instead.
        requested = Some(wired);
        wired = limit;
        system = Some(limit);
    }
    let applied = total > 0 || memory_from_env.is_some() || wired_from_env.is_some();
    MemoryCaps {
        applied,
        total_ram_bytes: total,
        memory_limit_bytes: memory,
        memory_limit_source: memory_limit_source.to_owned(),
        wired_limit_bytes: wired,
        wired_limit_requested_bytes: requested,
        system_wired_limit_bytes: system,
        error: (!applied).then(|| "ram_unknown".to_owned()),
        command_buffer: None,
    }
}

/// The machine's memory: the default device's total RAM and its recommended
/// working set (`max_recommended_working_set_size`), the latter `None` when
/// the device reports none.
fn device_memory() -> (u64, Option<u64>) {
    let info = Device::try_default().and_then(|device| device.info()).ok();
    let size = |key: &str| {
        info.as_ref().and_then(|info| match info.get(key) {
            Some(DeviceInfoValue::Size(bytes)) => u64::try_from(*bytes).ok(),
            _ => None,
        })
    };
    (
        size("memory_size").unwrap_or(0),
        size("max_recommended_working_set_size"),
    )
}

/// Read the machine, plan the caps and set them on MLX, logging the result
/// once. The previous limits MLX reports back are not interesting; an error
/// makes the plan not applied.
pub fn apply() -> MemoryCaps {
    let (total, system_wired) = device_memory();
    let memory_env = std::env::var("MTPLX_MEMORY_LIMIT_BYTES").ok();
    let wired_env = std::env::var("MTPLX_WIRED_LIMIT_BYTES").ok();
    let mut caps = plan(
        total,
        system_wired,
        memory_env.as_deref(),
        wired_env.as_deref(),
    );
    if caps.applied {
        let mut errors = Vec::new();
        match usize::try_from(caps.memory_limit_bytes) {
            Ok(limit) => match mlx_rs::memory::set_memory_limit(limit) {
                Ok(_) => {}
                Err(error) => errors.push(format!("the memory limit: {error}")),
            },
            Err(_) => errors.push("the memory limit does not fit a usize".to_owned()),
        }
        match usize::try_from(caps.wired_limit_bytes) {
            Ok(limit) => match mlx_rs::memory::set_wired_limit(limit) {
                Ok(_) => {}
                Err(error) => errors.push(format!("the wired limit: {error}")),
            },
            Err(_) => errors.push("the wired limit does not fit a usize".to_owned()),
        }
        if !errors.is_empty() {
            caps.applied = false;
            caps.error = Some(errors.join("; "));
        }
    }
    let command_buffer = command_buffer_rule();
    tracing::info!(
        applied = caps.applied,
        total_ram_bytes = caps.total_ram_bytes,
        memory_limit_bytes = caps.memory_limit_bytes,
        memory_limit_source = %caps.memory_limit_source,
        wired_limit_bytes = caps.wired_limit_bytes,
        error = caps.error.as_deref(),
        command_buffer_mb = command_buffer.value_mb,
        command_buffer_source = %command_buffer.source,
        "metal memory caps"
    );
    caps.command_buffer = Some(command_buffer);
    caps
}

/// One tiny GPU computation, evaluated: its only job is to put a command
/// buffer on the queue the residency set is attached to, so the caps' wired
/// limit keeps the whole residency set resident.
pub fn beat() {
    let beat = || -> mlx_rs::error::Result<()> {
        let left = Array::from_slice(&[1.0_f32], &[1]);
        let right = Array::from_slice(&[2.0_f32], &[1]);
        left.add(&right)?.eval()
    };
    if let Err(error) = beat() {
        tracing::debug!(error = %error, "the GPU keepalive beat failed");
    }
}

/// The idle-wait policy: whether, how often and for how long the engine
/// beats the GPU to hold its Metal residency. macOS drops an idle process's
/// residency about 2.5 s after its last command buffer; a tiny kernel every
/// second holds it, but only when a wired limit applied (without one,
/// eviction is per-page and a small kernel holds nothing).
#[derive(Debug, Clone, Copy)]
pub struct Keepalive {
    /// How long between beats.
    interval: Duration,
    /// How long after a finished request the beats go on.
    attentive: Duration,
    /// Whether beats run at all.
    armed: bool,
}

impl Keepalive {
    /// The policy from its parts: armed only when the keepalive is enabled
    /// and the caps applied.
    #[must_use]
    pub fn new(enabled: bool, caps_applied: bool, interval: Duration, attentive: Duration) -> Self {
        Self {
            interval,
            attentive,
            armed: enabled && caps_applied,
        }
    }

    /// The policy from the environment: `MTPLX_GPU_KEEPALIVE` turns it off
    /// when it is `0`, `false`, `off` or `no` (any case), unset or anything
    /// else leaves it on. `MTPLX_GPU_KEEPALIVE_INTERVAL_S` and
    /// `MTPLX_GPU_KEEPALIVE_ATTENTIVE_S` set the beats in float seconds,
    /// defaulting to 1.0 and 600.0; a value that does not parse or is not
    /// positive is ignored.
    #[must_use]
    pub fn from_env(caps_applied: bool) -> Self {
        let enabled = std::env::var("MTPLX_GPU_KEEPALIVE").map_or(true, |raw| {
            !["0", "false", "off", "no"].contains(&raw.trim().to_lowercase().as_str())
        });
        let interval =
            seconds_env("MTPLX_GPU_KEEPALIVE_INTERVAL_S").unwrap_or(Duration::from_secs(1));
        let attentive =
            seconds_env("MTPLX_GPU_KEEPALIVE_ATTENTIVE_S").unwrap_or(Duration::from_secs(600));
        Self::new(enabled, caps_applied, interval, attentive)
    }

    /// How long to wait for the next request before a beat: a beat interval
    /// while a request finished within the attentive window, else `None`
    /// (wait without a timeout).
    #[must_use]
    pub fn wait(&self, last_done: Option<Instant>, now: Instant) -> Option<Duration> {
        let recent =
            last_done.is_some_and(|done| now.saturating_duration_since(done) < self.attentive);
        (self.armed && recent).then_some(self.interval)
    }
}

/// A duration from a float-seconds environment variable: `None` when unset,
/// unparseable, not positive, or past any window a keepalive waits in (1e15
/// seconds is past 31 million years, and [`Duration::from_secs_f64`] panics
/// past what a [`Duration`] holds).
fn seconds_env(name: &str) -> Option<Duration> {
    let value: f64 = std::env::var(name).ok()?.trim().parse().ok()?;
    if !value.is_finite() || value <= 0.0 || value >= 1e15 {
        return None;
    }
    Some(Duration::from_secs_f64(value))
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{
        GIB, Keepalive, LIFTED_BUFFER_MB, default_wired, merge_headroom, parse_size, plan,
        plan_command_buffer, usable_engine_bytes,
    };

    /// The 75% rule, the desktop headroom from 128 GiB up, and a raised
    /// working set inside the OS margin.
    #[test]
    fn usable_engine_bytes_follows_the_share_and_the_desktop_headroom() {
        assert_eq!(usable_engine_bytes(128 * GIB, None), 90 * GIB);
        assert_eq!(usable_engine_bytes(64 * GIB, None), 48 * GIB);
        assert_eq!(usable_engine_bytes(16 * GIB, None), 12 * GIB);
        assert_eq!(usable_engine_bytes(512 * GIB, None), 192 * GIB);
        assert_eq!(usable_engine_bytes(32 * GIB, Some(28 * GIB)), 28 * GIB);
        assert_eq!(usable_engine_bytes(32 * GIB, Some(20 * GIB)), 24 * GIB);
    }

    /// `int(total * 0.6)` on 128 GiB, which `total * 3 / 5` gives exactly.
    #[test]
    fn default_wired_is_sixty_percent_of_the_ram_under_the_limit() {
        assert_eq!(default_wired(128 * GIB, 90 * GIB), 82_463_372_083);
    }

    /// The merge headroom: unknown RAM merges always, else the envelope less
    /// the active bytes, floored at zero.
    #[test]
    fn merge_headroom_is_the_envelope_less_the_active_bytes() {
        assert_eq!(merge_headroom(0, 5), None);
        // The 128 GiB envelope is min(96, 128 - 38) = 90 GiB.
        assert_eq!(merge_headroom(128 * GIB, 20 * GIB), Some(70 * GIB));
        assert_eq!(merge_headroom(64 * GIB, 50 * GIB), Some(0));
    }

    /// The exact numbers Python's server reported on this machine
    /// (`rust/crates/mtplx-server/tests/fixtures/python/health.json`).
    #[test]
    fn the_plan_reports_the_python_servers_numbers_on_a_128_gib_mac() {
        let caps = plan(128 * GIB, Some(100 * GIB), None, None);
        assert!(caps.applied);
        assert_eq!(caps.total_ram_bytes, 128 * GIB);
        assert_eq!(caps.memory_limit_bytes, 96_636_764_160);
        assert_eq!(caps.memory_limit_source, "default");
        assert_eq!(caps.wired_limit_bytes, 82_463_372_083);
        assert_eq!(caps.wired_limit_requested_bytes, None);
        assert_eq!(caps.system_wired_limit_bytes, None);
        assert_eq!(caps.error, None);
    }

    /// A wired limit above macOS's recommendation is refused and wires
    /// nothing; the engine wires what macOS allows and records both.
    #[test]
    fn a_system_wired_limit_below_the_default_wires_it_instead() {
        let caps = plan(128 * GIB, Some(64 * GIB), None, None);
        assert!(caps.applied);
        assert_eq!(caps.wired_limit_bytes, 64 * GIB);
        assert_eq!(caps.wired_limit_requested_bytes, Some(82_463_372_083));
        assert_eq!(caps.system_wired_limit_bytes, Some(64 * GIB));
    }

    /// An environment memory limit is the engine budget, becomes the source,
    /// and clamps the wired limit to itself.
    #[test]
    fn an_env_memory_limit_becomes_the_source_and_clamps_the_wired() {
        let caps = plan(128 * GIB, None, Some("8G"), None);
        assert!(caps.applied);
        assert_eq!(caps.memory_limit_bytes, 8 * GIB);
        assert_eq!(caps.memory_limit_source, "env");
        assert_eq!(caps.wired_limit_bytes, 8 * GIB);
    }

    /// A machine that reports no RAM applies nothing.
    #[test]
    fn an_unknown_machine_applies_nothing() {
        let caps = plan(0, None, None, None);
        assert!(!caps.applied);
        assert_eq!(caps.error.as_deref(), Some("ram_unknown"));
    }

    /// Plain bytes, the suffixes, decimals, a space, underscores, and the
    /// values that are not sizes.
    #[test]
    fn parse_size_reads_plain_bytes_and_suffixes() {
        assert_eq!(parse_size("1024"), Some(1024));
        assert_eq!(parse_size("8G"), Some(8 * GIB));
        assert_eq!(parse_size("1.5gib"), Some(1_610_612_736));
        assert_eq!(parse_size("512 MB"), Some(512 * 1024 * 1024));
        assert_eq!(parse_size("2_048k"), Some(2 * 1024 * 1024));
        assert_eq!(parse_size("0"), None);
        assert_eq!(parse_size("x"), None);
        assert_eq!(parse_size(""), None);
    }

    /// Beats only while armed, and only while a request finished within the
    /// attentive window.
    #[test]
    fn the_keepalive_beats_only_while_armed_and_attentive() {
        let interval = Duration::from_secs(1);
        let attentive = Duration::from_secs(600);
        let now = Instant::now();
        let disarmed = Keepalive::new(false, true, interval, attentive);
        assert_eq!(disarmed.wait(Some(now), now), None);
        let unwired = Keepalive::new(true, false, interval, attentive);
        assert_eq!(unwired.wait(Some(now), now), None);
        let armed = Keepalive::new(true, true, interval, attentive);
        assert_eq!(armed.wait(None, now), None);
        if let Some(finished) = now.checked_sub(Duration::from_secs(5)) {
            assert_eq!(armed.wait(Some(finished), now), Some(interval));
        }
        if let Some(finished) = now.checked_sub(Duration::from_secs(601)) {
            assert_eq!(armed.wait(Some(finished), now), None);
        }
    }

    /// The operator's MLX variable stands over everything; Python's override
    /// comes next; then the switch, and an unset switch follows the default.
    #[test]
    fn command_buffer_rule_takes_the_operator_then_the_override_then_the_switch() {
        let rule = |mlx, over, switch, default| {
            let planned = plan_command_buffer(mlx, over, switch, default);
            (planned.value_mb, planned.source)
        };
        let lifted = Some(LIFTED_BUFFER_MB);
        let operator = "operator:MLX_MAX_MB_PER_BUFFER".to_owned();
        assert_eq!(
            rule(Some(" 64 "), Some("8"), Some("lifted"), true),
            (Some(64), operator.clone())
        );
        assert_eq!(
            rule(Some("big"), None, Some("lifted"), true),
            (None, format!("{operator}:unparsed"))
        );
        assert_eq!(
            rule(Some(""), Some("256"), Some("lifted"), false),
            (Some(256), "override:MTPLX_MLX_COMMAND_BUFFER_MB".to_owned())
        );
        for leave in ["mlx", "0", "OFF", "-5", "default"] {
            assert_eq!(
                rule(None, Some(leave), Some("lifted"), true),
                (None, "override:mlx_default".to_owned()),
                "{leave}"
            );
        }
        assert_eq!(
            rule(None, Some("lots"), Some("on"), false),
            (lifted, "decode_rule:lifted".to_owned())
        );
        for back in ["mlx", "0", "off", " False "] {
            assert_eq!(
                rule(None, None, Some(back), true),
                (None, "rollback:MTPLX_DECODE_BUFFER_RULE".to_owned()),
                "{back}"
            );
        }
        for on in ["lifted", "1", "ON", "true"] {
            assert_eq!(
                rule(None, None, Some(on), false),
                (lifted, "decode_rule:lifted".to_owned()),
                "{on}"
            );
        }
        assert_eq!(
            rule(None, None, None, true),
            (lifted, "default:lifted".to_owned())
        );
        assert_eq!(
            rule(None, None, Some("maybe"), true),
            (lifted, "default:lifted".to_owned())
        );
        assert_eq!(
            rule(None, None, None, false),
            (None, "default:mlx_default".to_owned())
        );
    }
}
