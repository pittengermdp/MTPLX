//! `mtplx-rs status`: Python's `mtplx status` report, for the Rust port:
//! this binary, the platform, the model store, the Hub token the pull
//! would send, the fan tool and the server. It always exits 0, except for
//! a bad API-key flag (2), as Python's does.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::Result;
use serde_json::{Value, json};

use crate::client::ServerArgs;
use crate::doctor;

#[derive(clap::Args)]
pub struct StatusArgs {
    #[command(flatten)]
    server: ServerArgs,
    /// The model root; defaults to `MTPLX_MODEL_DIR`, else `~/.mtplx/models`.
    #[arg(long, visible_alias = "model-cache")]
    model_dir: Option<PathBuf>,
    /// Print one JSON document.
    #[arg(long)]
    json: bool,
}

/// What the report says.
struct Report {
    binary: Option<PathBuf>,
    platform: String,
    project: Option<PathBuf>,
    model_cache: PathBuf,
    /// Complete packs; `None` when the model root cannot be read.
    cached_models: Option<usize>,
    /// `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` is set: what `mtplx-rs pull`
    /// sends (it does not read `hf auth login`'s token).
    token_from_env: bool,
    /// The `smc` fan tool, when found.
    smc: Option<PathBuf>,
    server_url: String,
    server: doctor::Check,
    health: Option<Value>,
}

fn shown(path: Option<&Path>) -> String {
    path.map_or_else(|| "unknown".into(), |p| p.display().to_string())
}

/// Python's status lines, in its order.
fn lines(report: &Report) -> Vec<String> {
    vec![
        "MTPLX status".into(),
        format!("binary: {}", shown(report.binary.as_deref())),
        format!("platform: {}", report.platform),
        format!("project: {}", shown(report.project.as_deref())),
        format!("model cache: {}", report.model_cache.display()),
        format!(
            "cached models: {}",
            report
                .cached_models
                .map_or_else(|| "unknown".into(), |n| n.to_string())
        ),
        if report.token_from_env {
            "hugging face token: from HF_TOKEN (used by mtplx-rs pull)".into()
        } else {
            "hugging face token: none (public models need none; for gated models export HF_TOKEN)"
                .into()
        },
        if report.smc.is_some() {
            "thermal: available (smc)".into()
        } else {
            "thermal: not configured (none)".into()
        },
        format!("server: {}", report.server.detail),
    ]
}

fn document(report: &Report) -> Value {
    json!({
        "binary": report.binary,
        "platform": report.platform,
        "project": report.project,
        "huggingface": {
            "cache_dir": report.model_cache,
            "cached_models": report.cached_models,
            "token_source": report.token_from_env.then_some("environment"),
        },
        "thermal_control": {
            "available": report.smc.is_some(),
            "selected": report.smc.as_ref().map(|path| json!({"kind": "smc", "path": path})),
        },
        "server": {
            "url": report.server_url,
            "status": report.server.status.word(),
            "detail": report.server.detail,
        },
        "health": report.health,
    })
}

/// `sw_vers`' version and the machine, as `macOS-27.2-arm64`.
fn platform() -> String {
    let version = doctor::output("/usr/bin/sw_vers", &["-productVersion"])
        .unwrap_or_else(|| "unknown".into());
    let machine = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        other => other,
    };
    format!("macOS-{version}-{machine}")
}

fn set(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

pub fn run(args: &StatusArgs) -> Result<ExitCode> {
    let key = match args.server.api_key() {
        Ok(key) => key,
        Err(error) => {
            println!("error: {error}");
            return Ok(ExitCode::from(2));
        }
    };
    let server_url = args.server.base(key.as_deref())?;
    let (server, health) = doctor::server(&server_url, key.as_deref())?;
    let model_cache = mtplx_models::local::model_root(args.model_dir.as_deref());
    let report = Report {
        binary: std::env::current_exe().ok(),
        platform: platform(),
        project: std::env::current_dir().ok(),
        cached_models: doctor::complete_packs(&model_cache),
        model_cache,
        token_from_env: set("HF_TOKEN") || set("HUGGING_FACE_HUB_TOKEN"),
        smc: doctor::smc_candidates().into_iter().find(|p| p.is_file()),
        server_url,
        server,
        health,
    };
    if args.json {
        println!("{}", serde_json::to_string_pretty(&document(&report))?);
    } else {
        for line in lines(&report) {
            println!("{line}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::json;

    use super::{Report, document, lines};
    use crate::doctor::{Check, Status};

    fn report(token: bool, smc: bool) -> Report {
        Report {
            binary: Some(PathBuf::from("/bin/mtplx-rs")),
            platform: "macOS-27.2-arm64".into(),
            project: Some(PathBuf::from("/work")),
            model_cache: PathBuf::from("/models"),
            cached_models: Some(2),
            token_from_env: token,
            smc: smc.then(|| PathBuf::from("/usr/local/bin/smc")),
            server_url: "http://127.0.0.1:8091".into(),
            server: Check {
                name: "server",
                status: Status::Warn,
                detail: "no answer at http://127.0.0.1:8091".into(),
                ..Check::default()
            },
            health: None,
        }
    }

    #[test]
    fn the_lines_follow_pythons_order() {
        assert_eq!(
            lines(&report(false, false)),
            [
                "MTPLX status",
                "binary: /bin/mtplx-rs",
                "platform: macOS-27.2-arm64",
                "project: /work",
                "model cache: /models",
                "cached models: 2",
                "hugging face token: none (public models need none; for gated models export HF_TOKEN)",
                "thermal: not configured (none)",
                "server: no answer at http://127.0.0.1:8091",
            ]
        );
        let with = lines(&report(true, true));
        assert_eq!(
            with[6],
            "hugging face token: from HF_TOKEN (used by mtplx-rs pull)"
        );
        assert_eq!(with[7], "thermal: available (smc)");
        let mut unknown = report(false, false);
        unknown.cached_models = None;
        unknown.binary = None;
        let text = lines(&unknown);
        assert_eq!(text[1], "binary: unknown");
        assert_eq!(text[5], "cached models: unknown");
    }

    #[test]
    fn the_document_names_pythons_sections() {
        let doc = document(&report(true, true));
        assert_eq!(doc["huggingface"]["token_source"], "environment");
        assert_eq!(doc["huggingface"]["cached_models"], 2);
        assert_eq!(
            doc["thermal_control"],
            json!({"available": true, "selected": {"kind": "smc", "path": "/usr/local/bin/smc"}})
        );
        assert_eq!(doc["server"]["status"], "warn");
        let bare = document(&report(false, false));
        assert_eq!(bare["huggingface"]["token_source"], json!(null));
        assert_eq!(bare["thermal_control"]["selected"], json!(null));
    }
}
