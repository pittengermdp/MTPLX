//! `mtplx-rs doctor`: check this Mac can run the Rust engine, and what a
//! running server says about itself. A smaller cousin of Python's
//! `mtplx doctor`: the chip, macOS, memory, disk, the model store, the
//! server and the thermal tools, each `ok`, `warn` or `fail`. It exits 1
//! when a check fails, except with `--json`, whose `ok` field says so.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Duration;

use anyhow::Result;
use serde_json::{Value, json};

use crate::client::{self, ServerArgs};

#[derive(clap::Args)]
pub struct DoctorArgs {
    #[command(flatten)]
    server: ServerArgs,
    /// Print one JSON document.
    #[arg(long)]
    json: bool,
}

/// How a check came out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Ok,
    Warn,
    Fail,
}

impl Status {
    const fn word(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Fail => "fail",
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

struct Check {
    name: &'static str,
    status: Status,
    detail: String,
}

const GIB: u64 = 1 << 30;
/// Below this much free disk a pull of a large pack may not fit.
const DISK_WARN_GIB: u64 = 50;

fn output(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn home() -> PathBuf {
    std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from)
}

/// `path` with the home directory shown as `~`.
fn tilde(path: &Path) -> String {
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
        },
        (Some(total), None) => Check {
            name: "memory",
            status: Status::Ok,
            detail: format!("{} total", size(total)),
        },
        _ => Check {
            name: "memory",
            status: Status::Warn,
            detail: "sysctl hw.memsize did not answer".into(),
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
        },
        None => Check {
            name: "disk",
            status: Status::Warn,
            detail: format!("df did not answer for {}", tilde(existing)),
        },
    }
}

fn server(base: &str, key: Option<&str>) -> Result<(Check, Option<Value>)> {
    let reply = client::get(&format!("{base}/health"), Duration::from_secs(3), key)?;
    if reply.auth_required() {
        return Ok((
            Check {
                name: "server",
                status: Status::Warn,
                detail: format!(
                    "authentication required at {base} (pass --api-key or --api-key-file)"
                ),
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
        },
        Some(body),
    ))
}

fn tool(name: &'static str, candidates: &[PathBuf], missing: &str) -> Check {
    match candidates.iter().find(|p| p.is_file()) {
        Some(path) => Check {
            name,
            status: Status::Ok,
            detail: tilde(path),
        },
        None => Check {
            name,
            status: Status::Warn,
            detail: missing.into(),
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

pub fn run(args: &DoctorArgs) -> Result<ExitCode> {
    let key = match args.server.api_key() {
        Ok(key) => key,
        Err(error) => {
            println!("error: {error}");
            return Ok(ExitCode::from(2));
        }
    };
    let base = args.server.base(key.as_deref())?;
    let model_root = home().join(".mtplx/models");
    let (server_check, health) = server(&base, key.as_deref())?;
    let mut smc: Vec<PathBuf> = std::env::var_os("MTPLX_SMC_PATH")
        .map(PathBuf::from)
        .into_iter()
        .collect();
    smc.extend(on_path("smc"));
    let checks = [
        chip(),
        macos(),
        memory(),
        disk(&model_root),
        server_check,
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
            "checks": checks.iter().map(|c| json!({"name": c.name, "status": c.status.word(), "detail": c.detail})).collect::<Vec<_>>(),
            "health": health,
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("MTPLX doctor  ·  mtplx-rs {}", env!("CARGO_PKG_VERSION"));
        for check in &checks {
            println!(
                "  {} {:<13} {}",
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
    use super::{available_memory, free_disk, size};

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

    #[test]
    fn sizes() {
        assert_eq!(size(3 << 30), "3.0 GiB");
        assert_eq!(size(2 << 40), "2.0 TiB");
    }
}
