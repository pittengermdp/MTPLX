//! `mtplx-rs doctor`: check this Mac can run the Rust engine, and what a
//! running server says about itself. A smaller cousin of Python's
//! `mtplx doctor`: the chip, macOS, memory, disk, the model store, the
//! server, power and thermal state, the app's last failed start and the
//! thermal tools, each `ok`, `warn` or `fail`; the checks Python also has
//! carry its ids. It exits 1 when a check fails, except with `--json`,
//! whose `ok` field says so.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, SystemTime};

use anyhow::Result;
use serde_json::{Value, json};

use crate::client::{self, ServerArgs};

#[derive(clap::Args)]
pub struct DoctorArgs {
    #[command(flatten)]
    server: ServerArgs,
    /// The model root; defaults to `MTPLX_MODEL_DIR`, else `~/.mtplx/models`.
    #[arg(long, visible_alias = "model-cache")]
    model_dir: Option<PathBuf>,
    /// Print Python's short report: the verdict, then one line per check
    /// and the fix for each that did not pass.
    #[arg(long, conflicts_with = "json")]
    summary: bool,
    /// Print one JSON document.
    #[arg(long)]
    json: bool,
}

/// How a check came out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Status {
    #[default]
    Ok,
    Warn,
    Fail,
}

impl Status {
    pub(crate) const fn word(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }

    /// Python's `PASS`, `WARN` or `FAIL`.
    const fn upper(self) -> &'static str {
        match self {
            Self::Ok => "PASS",
            Self::Warn => "WARN",
            Self::Fail => "FAIL",
        }
    }

    const fn mark(self) -> &'static str {
        match self {
            Self::Ok => "✓",
            Self::Warn => "!",
            Self::Fail => "✗",
        }
    }
}

#[derive(Default)]
pub(crate) struct Check {
    /// Python's check id for the checks Python also has.
    pub(crate) name: &'static str,
    pub(crate) status: Status,
    pub(crate) detail: String,
    /// What to do about a warning or failure.
    pub(crate) fix: Option<&'static str>,
    /// Structured facts for `--json`.
    pub(crate) observed: Option<Value>,
}

const GIB: u64 = 1 << 30;
/// Below this much free disk a pull of a large pack may not fit.
const DISK_WARN_GIB: u64 = 50;

pub(crate) fn output(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

pub(crate) fn home() -> PathBuf {
    std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from)
}

/// `path` with the home directory shown as `~`.
pub(crate) fn tilde(path: &Path) -> String {
    let home = home();
    path.strip_prefix(&home).map_or_else(
        |_| path.display().to_string(),
        |rest| format!("~/{}", rest.display()),
    )
}

/// The memory `vm_stat` reports as free or reclaimable, in bytes.
fn available_memory(vm_stat: &str) -> Option<u64> {
    let page: u64 = vm_stat
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |label: &str| -> u64 {
        vm_stat
            .lines()
            .find(|l| l.starts_with(label))
            .and_then(|l| l.rsplit(':').next())
            .and_then(|n| n.trim().trim_end_matches('.').parse().ok())
            .unwrap_or(0)
    };
    let reclaimable = pages("Pages free")
        + pages("Pages inactive")
        + pages("Pages speculative")
        + pages("Pages purgeable");
    Some(reclaimable * page)
}

/// The free bytes `df -k` reports for `path`.
fn free_disk(df: &str) -> Option<u64> {
    let kib: u64 = df.lines().nth(1)?.split_whitespace().nth(3)?.parse().ok()?;
    Some(kib * 1024)
}

/// Gigabytes with one decimal, or terabytes past 1024.
fn size(bytes: u64) -> String {
    let tenths = bytes * 10 / GIB;
    if tenths >= 10_240 {
        let tib_tenths = tenths / 1024;
        format!("{}.{} TiB", tib_tenths / 10, tib_tenths % 10)
    } else {
        format!("{}.{} GiB", tenths / 10, tenths % 10)
    }
}

fn chip() -> Check {
    let brand = output("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"])
        .unwrap_or_else(|| "unknown chip".into());
    let arm = std::env::consts::ARCH == "aarch64";
    Check {
        name: "chip",
        status: if arm { Status::Ok } else { Status::Fail },
        detail: if arm {
            format!("{brand} ({})", std::env::consts::ARCH)
        } else {
            format!("{brand}: MLX needs Apple silicon")
        },
        ..Check::default()
    }
}

fn macos() -> Check {
    let version = output("/usr/bin/sw_vers", &["-productVersion"]);
    let major: Option<u32> = version
        .as_deref()
        .and_then(|v| v.split('.').next())
        .and_then(|m| m.parse().ok());
    Check {
        name: "macOS",
        status: match major {
            Some(m) if m >= 14 => Status::Ok,
            Some(_) => Status::Warn,
            None => Status::Fail,
        },
        detail: version.map_or_else(
            || "sw_vers did not answer".into(),
            |v| {
                if major.is_some_and(|m| m < 14) {
                    format!("{v}: MLX's Metal kernels want macOS 14 or later")
                } else {
                    v
                }
            },
        ),
        ..Check::default()
    }
}

fn memory() -> Check {
    let total: Option<u64> =
        output("/usr/sbin/sysctl", &["-n", "hw.memsize"]).and_then(|t| t.parse().ok());
    let available = output("/usr/bin/vm_stat", &[]).and_then(|s| available_memory(&s));
    match (total, available) {
        (Some(total), Some(available)) => Check {
            name: "memory",
            status: Status::Ok,
            detail: format!(
                "{} total, {} free or reclaimable",
                size(total),
                size(available)
            ),
            ..Check::default()
        },
        (Some(total), None) => Check {
            name: "memory",
            status: Status::Ok,
            detail: format!("{} total", size(total)),
            ..Check::default()
        },
        _ => Check {
            name: "memory",
            status: Status::Warn,
            detail: "sysctl hw.memsize did not answer".into(),
            ..Check::default()
        },
    }
}

fn disk(root: &Path) -> Check {
    let existing = root
        .ancestors()
        .find(|p| p.exists())
        .unwrap_or_else(|| Path::new("/"));
    let path = existing.to_string_lossy();
    match output("/bin/df", &["-k", &path]).and_then(|d| free_disk(&d)) {
        Some(free) => Check {
            name: "disk",
            status: if free < DISK_WARN_GIB * GIB {
                Status::Warn
            } else {
                Status::Ok
            },
            detail: format!("{} free at {}", size(free), tilde(existing)),
            ..Check::default()
        },
        None => Check {
            name: "disk",
            status: Status::Warn,
            detail: format!("df did not answer for {}", tilde(existing)),
            ..Check::default()
        },
    }
}

/// The model packs in `root`: how many are complete (Python's
/// `model.cache`, which asks only for the default model).
fn model_cache(root: &Path, complete: Option<usize>) -> Check {
    let shown = tilde(root);
    match complete {
        Some(0) | None => Check {
            name: "model.cache",
            status: Status::Warn,
            detail: format!("no complete model pack in {shown}"),
            fix: Some(PULL_FIX),
            ..Check::default()
        },
        Some(n) => Check {
            name: "model.cache",
            detail: format!(
                "{n} complete model pack{} in {shown}",
                if n == 1 { "" } else { "s" }
            ),
            ..Check::default()
        },
    }
}

/// The complete packs under `root`; `None` when it cannot be read.
pub(crate) fn complete_packs(root: &Path) -> Option<usize> {
    let packs = mtplx_models::local::list_packs(root).ok()?;
    Some(packs.iter().filter(|p| p.complete).count())
}

const PULL_FIX: &str = "Download the default model before first run: mtplx-rs pull Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality";

/// Python's `power.low_power_mode` from `pmset -g` output: a warning when
/// its `lowpowermode` line says 1.
fn low_power_mode(pmset: Option<&str>) -> Check {
    let field = |key: &str| {
        pmset?.lines().find_map(|line| {
            let mut parts = line.split_whitespace();
            (parts.next() == Some(key))
                .then(|| parts.next().map(str::to_owned))
                .flatten()
        })
    };
    let low = field("lowpowermode");
    let mode = field("powermode");
    let on = low.as_deref() == Some("1");
    let detail = match (pmset, low.as_deref()) {
        (None, _) => "pmset -g did not answer".to_owned(),
        (Some(_), Some("1")) => "Low Power Mode on".to_owned(),
        (Some(_), Some(_)) => "Low Power Mode off".to_owned(),
        (Some(_), None) => "pmset reports no lowpowermode".to_owned(),
    };
    let detail = match &mode {
        Some(mode) => format!("{detail} (powermode {mode})"),
        None => detail,
    };
    Check {
        name: "power.low_power_mode",
        status: if on { Status::Warn } else { Status::Ok },
        detail,
        fix: on.then_some("Turn off Low Power Mode before benchmarking or serving long responses."),
        observed: Some(json!({"lowpowermode": low, "powermode": mode})),
    }
}

/// Python's `power.thermal_pressure` from `pmset -g therm` output: it
/// passes only when neither a thermal nor a performance warning level has
/// been recorded.
fn thermal_pressure(therm: Option<&str>) -> Check {
    let text = therm.map(str::trim).filter(|t| !t.is_empty());
    let calm = text.is_some_and(|t| {
        t.contains("No thermal warning level has been recorded")
            && t.contains("No performance warning level has been recorded")
    });
    Check {
        name: "power.thermal_pressure",
        status: if calm { Status::Ok } else { Status::Warn },
        detail: if calm {
            "no thermal or performance warning recorded".into()
        } else {
            text.map_or_else(
                || "pmset -g therm did not answer".into(),
                |t| t.lines().map(str::trim).collect::<Vec<_>>().join("; "),
            )
        },
        fix: (!calm)
            .then_some("Let the Mac cool down or improve airflow before sustained benchmarks."),
        observed: Some(json!(text)),
    }
}

/// Where the app writes a failed start's output, Python's
/// `failed_start_report_path`: `MTPLX_START_FAILURE_REPORT`, else
/// `~/.mtplx/logs/last-failed-start.log`.
fn failed_start_path(env: Option<&str>) -> PathBuf {
    match env.map(str::trim).filter(|v| !v.is_empty()) {
        Some(path) => crate::cli_support::api_key::expand_user(Path::new(path)),
        None => home().join(".mtplx/logs/last-failed-start.log"),
    }
}

/// Lines of the report doctor repeats, and the age past which a failed
/// start is history (Python's `FAILED_START_TAIL_LINES` and
/// `FAILED_START_MAX_AGE_DAYS`).
const FAILED_START_TAIL_LINES: usize = 60;
const FAILED_START_MAX_AGE_DAYS: f64 = 14.0;

/// Python's `app.last_failed_start`: the report's text and age in seconds,
/// or `None` when it cannot be read.
fn last_failed_start(path: &Path, report: Option<(&str, f64)>) -> Check {
    let shown = tilde(path);
    let Some((text, age_s)) = report else {
        return Check {
            name: "app.last_failed_start",
            detail: "no recent failed start recorded by the app".into(),
            ..Check::default()
        };
    };
    let age_s = age_s.max(0.0);
    let day = 24.0 * 3600.0;
    if age_s > FAILED_START_MAX_AGE_DAYS * day {
        let days = Duration::try_from_secs_f64(age_s).map_or(0, |d| d.as_secs() / 86_400);
        return Check {
            name: "app.last_failed_start",
            detail: format!("the last failed start was {days} days ago ({shown})"),
            observed: Some(json!({"path": path, "stale_days": days})),
            ..Check::default()
        };
    }
    let lines: Vec<&str> = text.lines().collect();
    let mut observed = serde_json::Map::new();
    observed.insert("path".into(), json!(path));
    let age_hours = (age_s / 3600.0 * 10.0).round() / 10.0;
    observed.insert("age_hours".into(), json!(age_hours));
    for line in lines.iter().take(8) {
        if let Some((key, value)) = line.split_once(": ")
            && matches!(key, "when" | "app" | "macos" | "reason")
        {
            observed.insert(key.into(), json!(value));
        }
    }
    let tail = &lines[lines.len().saturating_sub(FAILED_START_TAIL_LINES)..];
    observed.insert("tail".into(), json!(tail));
    let reason = observed
        .get("reason")
        .and_then(Value::as_str)
        .map(|r| format!(": {r}"))
        .unwrap_or_default();
    Check {
        name: "app.last_failed_start",
        status: Status::Warn,
        detail: format!(
            "the app could not start its server {age_hours:.1} h ago{reason} ({shown})"
        ),
        fix: Some(
            "The MTPLX app could not start its server. The lines under `tail` are what the server printed before it stopped; include them in a bug report.",
        ),
        observed: Some(Value::Object(observed)),
    }
}

/// The app's failed-start report: its text and its age in seconds.
fn read_failed_start(path: &Path) -> Option<(String, f64)> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    let bytes = std::fs::read(path).ok()?;
    let age = SystemTime::now()
        .duration_since(modified)
        .map_or(0.0, |d| d.as_secs_f64());
    Some((String::from_utf8_lossy(&bytes).into_owned(), age))
}

pub(crate) fn server(base: &str, key: Option<&str>) -> Result<(Check, Option<Value>)> {
    let reply = client::get(&format!("{base}/health"), Duration::from_secs(3), key)?;
    if reply.auth_required() {
        return Ok((
            Check {
                name: "server",
                status: Status::Warn,
                detail: format!(
                    "authentication required at {base} (pass --api-key or --api-key-file)"
                ),
                ..Check::default()
            },
            None,
        ));
    }
    if !reply.ok() {
        let why = reply.error.map_or_else(
            || format!("HTTP {}", reply.status.unwrap_or(0)),
            |_| "no answer".into(),
        );
        return Ok((
            Check {
                name: "server",
                status: Status::Warn,
                detail: format!("{why} at {base} (start one with: mtplx-rs serve --pack <pack>)"),
                ..Check::default()
            },
            None,
        ));
    }
    let body = reply.body;
    let state = body
        .pointer("/engine/state")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let model = body.get("model").and_then(Value::as_str).unwrap_or("?");
    let status = match state {
        "ready" | "busy" | "loading" => Status::Ok,
        _ => Status::Fail,
    };
    let mut detail = format!("{state}, serving {model} at {base}");
    if let Some(reason) = body.pointer("/engine/detail").and_then(Value::as_str) {
        detail.push_str(": ");
        detail.push_str(reason);
    }
    Ok((
        Check {
            name: "server",
            status,
            detail,
            ..Check::default()
        },
        Some(body),
    ))
}

/// The `smc` fan tool: `MTPLX_SMC_PATH`, else `smc` on `PATH`.
pub(crate) fn smc_candidates() -> Vec<PathBuf> {
    let mut smc: Vec<PathBuf> = std::env::var_os("MTPLX_SMC_PATH")
        .map(PathBuf::from)
        .into_iter()
        .collect();
    smc.extend(on_path("smc"));
    smc
}

fn tool(name: &'static str, candidates: &[PathBuf], missing: &str) -> Check {
    match candidates.iter().find(|p| p.is_file()) {
        Some(path) => Check {
            name,
            status: Status::Ok,
            detail: tilde(path),
            ..Check::default()
        },
        None => Check {
            name,
            status: Status::Warn,
            detail: missing.into(),
            ..Check::default()
        },
    }
}

/// `name` in each `PATH` directory.
fn on_path(name: &str) -> Vec<PathBuf> {
    std::env::var_os("PATH")
        .map(|paths| {
            std::env::split_paths(&paths)
                .map(|d| d.join(name))
                .collect()
        })
        .unwrap_or_default()
}

fn check_json(check: &Check) -> Value {
    let mut out =
        json!({"name": check.name, "status": check.status.word(), "detail": check.detail});
    if let Some(fix) = check.fix {
        out["fix"] = json!(fix);
    }
    if let Some(observed) = &check.observed {
        out["observed"] = observed.clone();
    }
    out
}

/// Python's overall verdict: `fail` when a check failed, else `warn` when
/// one warned, else `pass`.
fn overall(checks: &[Check]) -> &'static str {
    if checks.iter().any(|c| c.status == Status::Fail) {
        "fail"
    } else if checks.iter().any(|c| c.status == Status::Warn) {
        "warn"
    } else {
        "pass"
    }
}

/// Python's `mtplx doctor --summary` lines.
fn summary_lines(checks: &[Check]) -> Vec<String> {
    let mut lines = vec![format!("MTPLX doctor: {}", overall(checks))];
    for check in checks {
        lines.push(format!(
            "{:4} {}: {}",
            check.status.upper(),
            check.name,
            check.detail
        ));
        if let Some(fix) = check.fix.filter(|_| check.status != Status::Ok) {
            lines.push(format!("     fix: {fix}"));
        }
    }
    lines
}

pub fn run(args: &DoctorArgs) -> Result<ExitCode> {
    let key = match args.server.api_key() {
        Ok(key) => key,
        Err(error) => {
            println!("error: {error}");
            return Ok(ExitCode::from(2));
        }
    };
    let base = args.server.base(key.as_deref())?;
    let model_root = mtplx_models::local::model_root(args.model_dir.as_deref());
    let (server_check, health) = server(&base, key.as_deref())?;
    let smc = smc_candidates();
    let failed_start =
        failed_start_path(std::env::var("MTPLX_START_FAILURE_REPORT").ok().as_deref());
    let report = read_failed_start(&failed_start);
    let checks = [
        chip(),
        macos(),
        memory(),
        disk(&model_root),
        model_cache(&model_root, complete_packs(&model_root)),
        server_check,
        low_power_mode(output("/usr/bin/pmset", &["-g"]).as_deref()),
        thermal_pressure(output("/usr/bin/pmset", &["-g", "therm"]).as_deref()),
        last_failed_start(
            &failed_start,
            report.as_ref().map(|(text, age)| (text.as_str(), *age)),
        ),
        tool(
            "powermetrics",
            &[PathBuf::from("/usr/bin/powermetrics")],
            "not found (no thermal readings)",
        ),
        tool("smc", &smc, "not found (fan control stays off)"),
    ];
    let ok = checks.iter().all(|c| c.status != Status::Fail);
    if args.json {
        let report = json!({
            "ok": ok,
            "version": env!("CARGO_PKG_VERSION"),
            "server": base,
            "checks": checks.iter().map(check_json).collect::<Vec<_>>(),
            "health": health,
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.summary {
        for line in summary_lines(&checks) {
            println!("{line}");
        }
    } else {
        println!("MTPLX doctor  ·  mtplx-rs {}", env!("CARGO_PKG_VERSION"));
        for check in &checks {
            println!(
                "  {} {:<22} {}",
                check.status.mark(),
                check.name,
                check.detail
            );
        }
    }
    // With --json the document's `ok` carries the verdict and the exit is 0,
    // as Python's `mtplx doctor --json` does; text output exits 1 on a failure.
    Ok(if ok || args.json {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::json;

    use super::{
        Check, Status, available_memory, failed_start_path, free_disk, last_failed_start,
        low_power_mode, model_cache, size, summary_lines, thermal_pressure,
    };

    #[test]
    fn vm_stat_parses() {
        let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                    Pages free:                               10.\n\
                    Pages active:                             99.\n\
                    Pages inactive:                           20.\n\
                    Pages speculative:                         5.\n\
                    Pages purgeable:                           1.\n";
        assert_eq!(available_memory(text), Some(36 * 16384));
    }

    #[test]
    fn df_parses() {
        let text = "Filesystem 1024-blocks Used Available Capacity Mounted on\n\
                    /dev/disk3s1s1 7812500000 13000000 2800000000 1% /\n";
        assert_eq!(free_disk(text), Some(2_800_000_000 * 1024));
    }

    /// Python's `_pmset_report` reading: `lowpowermode 1` warns; the
    /// newer `powermode` line is shown but does not count.
    #[test]
    fn low_power_mode_reads_pmset_as_python() {
        let on = low_power_mode(Some(" lowpowermode         1\n powermode            0"));
        assert_eq!(on.status, Status::Warn);
        assert_eq!(on.detail, "Low Power Mode on (powermode 0)");
        assert!(on.fix.is_some());
        let off = low_power_mode(Some(" lowpowermode 0"));
        assert_eq!(
            (off.status, off.detail.as_str()),
            (Status::Ok, "Low Power Mode off")
        );
        let newer = low_power_mode(Some(" powermode            1"));
        assert_eq!(newer.status, Status::Ok);
        assert_eq!(newer.detail, "pmset reports no lowpowermode (powermode 1)");
        assert_eq!(
            newer.observed,
            Some(json!({"lowpowermode": null, "powermode": "1"}))
        );
        assert_eq!(low_power_mode(None).status, Status::Ok);
    }

    #[test]
    fn thermal_pressure_needs_both_notes() {
        let calm = "Note: No thermal warning level has been recorded\nNote: No performance warning level has been recorded\nNote: No CPU power status has been recorded";
        assert_eq!(thermal_pressure(Some(calm)).status, Status::Ok);
        let hot = thermal_pressure(Some(
            "Note: No thermal warning level has been recorded\n CPU_Speed_Limit = 80",
        ));
        assert_eq!(hot.status, Status::Warn);
        assert_eq!(
            hot.detail,
            "Note: No thermal warning level has been recorded; CPU_Speed_Limit = 80"
        );
        assert_eq!(
            hot.fix,
            Some("Let the Mac cool down or improve airflow before sustained benchmarks.")
        );
        assert_eq!(thermal_pressure(None).status, Status::Warn);
    }

    #[test]
    fn the_failed_start_report_is_read_as_python_does() {
        let path = Path::new("/r/last-failed-start.log");
        let none = last_failed_start(path, None);
        assert_eq!(none.status, Status::Ok);
        assert_eq!(none.detail, "no recent failed start recorded by the app");
        let stale = last_failed_start(path, Some(("x", 15.5 * 86_400.0)));
        assert_eq!(stale.status, Status::Ok);
        assert_eq!(stale.observed.unwrap()["stale_days"], 15);
        let mut text = String::from(
            "when: 2026-12-13 09:00\napp: 3.0.1\nmacos: 27.2\nreason: exited before /health\nnot: kept\n",
        );
        text.extend((0..70).map(|i| format!("line {i}\n")));
        let fresh = last_failed_start(path, Some((&text, 5_400.0)));
        assert_eq!(fresh.status, Status::Warn);
        assert_eq!(
            fresh.detail,
            "the app could not start its server 1.5 h ago: exited before /health (/r/last-failed-start.log)"
        );
        let observed = fresh.observed.unwrap();
        assert_eq!(observed["age_hours"], 1.5);
        assert_eq!(observed["when"], "2026-12-13 09:00");
        assert_eq!(observed["macos"], "27.2");
        assert!(observed.get("not").is_none());
        let tail = observed["tail"].as_array().unwrap();
        assert_eq!(tail.len(), 60);
        assert_eq!(tail[59], "line 69");
        assert_eq!(tail[0], "line 10");
    }

    #[test]
    fn the_failed_start_path_follows_the_override() {
        let home = super::home();
        assert_eq!(failed_start_path(Some("~/r.log")), home.join("r.log"));
        assert_eq!(
            failed_start_path(Some("  ")),
            home.join(".mtplx/logs/last-failed-start.log")
        );
        assert_eq!(
            failed_start_path(None),
            home.join(".mtplx/logs/last-failed-start.log")
        );
    }

    #[test]
    fn the_model_cache_counts_complete_packs() {
        let root = Path::new("/m");
        let empty = model_cache(root, Some(0));
        assert_eq!(empty.status, Status::Warn);
        assert!(empty.fix.unwrap().contains("mtplx-rs pull"));
        assert_eq!(model_cache(root, None).status, Status::Warn);
        assert_eq!(
            model_cache(root, Some(1)).detail,
            "1 complete model pack in /m"
        );
        assert_eq!(
            model_cache(root, Some(2)).detail,
            "2 complete model packs in /m"
        );
    }

    /// Python's `--summary` layout: the verdict, `PASS|WARN|FAIL id: ...`,
    /// and the fix under each check that did not pass.
    #[test]
    fn the_summary_is_laid_out_as_python_does() {
        let checks = [
            Check {
                name: "chip",
                detail: "Apple M5 Max (aarch64)".into(),
                ..Check::default()
            },
            Check {
                name: "power.low_power_mode",
                status: Status::Warn,
                detail: "Low Power Mode on".into(),
                fix: Some("Turn it off."),
                ..Check::default()
            },
        ];
        assert_eq!(
            summary_lines(&checks),
            [
                "MTPLX doctor: warn",
                "PASS chip: Apple M5 Max (aarch64)",
                "WARN power.low_power_mode: Low Power Mode on",
                "     fix: Turn it off.",
            ]
        );
        let failed = [Check {
            name: "chip",
            status: Status::Fail,
            ..Check::default()
        }];
        assert_eq!(summary_lines(&failed)[0], "MTPLX doctor: fail");
        assert_eq!(summary_lines(&[])[0], "MTPLX doctor: pass");
    }

    #[test]
    fn sizes() {
        assert_eq!(size(3 << 30), "3.0 GiB");
        assert_eq!(size(2 << 40), "2.0 TiB");
    }
}
