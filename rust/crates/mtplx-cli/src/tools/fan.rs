//! `mtplx-rs max`: fan profile control, the port of Python's `mtplx max`.
//!
//! `--on` and `--max` pin the fans, `--off` gives them back to Apple's curve
//! (and clears the max marker), and `--status` first restores fans a dead
//! max session left pinned, then reports. Installing `ThermalForge` and the
//! sudoers rule (`--install`, `--grant-sudo`, `--revoke-sudo`) stays with the
//! Python CLI for now.

use std::fmt::Write as _;
use std::process::ExitCode;

use mtplx_thermal::{Config, Profile, Thermal};
use serde_json::{Map, Value};

#[derive(clap::Args)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Python's flags: one of --on, --max, --off and --status, plus --json and --dry-run"
)]
#[command(group = clap::ArgGroup::new("action").required(true).multiple(false))]
pub struct MaxArgs {
    /// Set the Performance fan profile.
    #[arg(long, group = "action")]
    on: bool,
    /// Set the Max fan profile.
    #[arg(long, group = "action")]
    max: bool,
    /// Restore the Silent fan profile (Apple's automatic curve).
    #[arg(long, group = "action")]
    off: bool,
    /// Show thermal-control status.
    #[arg(long, group = "action")]
    status: bool,
    /// Emit machine-readable JSON.
    #[arg(long)]
    json: bool,
    /// Show the command without changing fan state.
    #[arg(long)]
    dry_run: bool,
}

/// What one invocation asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Set(Profile),
    Status,
}

impl MaxArgs {
    fn action(&self) -> Action {
        if self.status {
            Action::Status
        } else if self.off {
            Action::Set(Profile::Silent)
        } else if self.max {
            Action::Set(Profile::Max)
        } else {
            Action::Set(Profile::Performance)
        }
    }
}

/// Python truthiness of a JSON value.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|raw| raw != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// `value` with every object's keys sorted, as `json.dumps(sort_keys=True)`.
fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|key| (key.clone(), sorted(&map[key])))
                    .collect::<Map<String, Value>>(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// Python's `json.dumps(value, indent=2, sort_keys=True)`: non-ASCII as
/// `\uXXXX` escapes.
fn python_json(value: &Value) -> String {
    let text = serde_json::to_string_pretty(&sorted(value)).unwrap_or_default();
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out
}

/// The lines Python prints without `--json`.
fn human_lines(action: Action, payload: &Value) -> Vec<String> {
    let detection = payload.get("detection").filter(|value| truthy(Some(value)));
    let tool = detection
        .and_then(|detection| detection.get("selected"))
        .filter(|selected| truthy(Some(selected)))
        .and_then(|selected| selected.get("kind"))
        .map_or_else(
            || "none".to_owned(),
            |kind| {
                kind.as_str()
                    .map_or_else(|| kind.to_string(), str::to_owned)
            },
        );
    let mut lines = vec![format!("thermal tool: {tool}")];
    let available = truthy(detection.and_then(|detection| detection.get("available")));
    match action {
        Action::Status => lines.push(format!("available: {available}")),
        Action::Set(profile) => {
            lines.push(format!("profile: {}", profile.as_str()));
            lines.push(format!("ok: {}", truthy(payload.get("ok"))));
        }
    }
    if let Some(message) = payload
        .get("message")
        .filter(|message| truthy(Some(message)))
    {
        lines.push(
            message
                .as_str()
                .map_or_else(|| message.to_string(), str::to_owned),
        );
    } else if !available
        && let Some(instructions) = detection
            .and_then(|detection| detection.get("instructions"))
            .filter(|instructions| truthy(Some(instructions)))
    {
        lines.push(
            instructions
                .as_str()
                .map_or_else(|| instructions.to_string(), str::to_owned),
        );
    }
    lines
}

/// Run `mtplx-rs max`: a fan command that fails exits 1, as Python's does.
pub fn run(args: &MaxArgs) -> ExitCode {
    let thermal = Thermal::new(Config::from_env());
    let action = args.action();
    let (payload, ok) = match action {
        Action::Status => {
            let recovery = thermal.check_and_recover_stale_max();
            let mut payload = thermal.thermal_status();
            if let Value::Object(map) = &mut payload {
                map.insert(
                    "max_marker".into(),
                    thermal.read_max_marker().unwrap_or(Value::Null),
                );
                map.insert("recovered_stale_max".into(), recovery);
            }
            (payload, true)
        }
        Action::Set(profile) => {
            let payload = thermal.set_thermal_profile(profile, args.dry_run);
            let ok = truthy(payload.get("ok"));
            if profile == Profile::Silent && ok && !args.dry_run {
                thermal.clear_max_marker();
            }
            (payload, ok || args.dry_run)
        }
    };
    if args.json {
        println!("{}", python_json(&payload));
    } else {
        for line in human_lines(action, &payload) {
            println!("{line}");
        }
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use serde_json::json;

    use super::*;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: MaxArgs,
    }

    #[test]
    fn one_action_is_required() {
        assert!(Cli::try_parse_from(["max"]).is_err());
        assert!(Cli::try_parse_from(["max", "--on", "--off"]).is_err());
        let off = Cli::try_parse_from(["max", "--off", "--dry-run"]).expect("--off");
        assert_eq!(off.args.action(), Action::Set(Profile::Silent));
        assert!(off.args.dry_run);
        let status = Cli::try_parse_from(["max", "--status", "--json"]).expect("--status");
        assert_eq!(status.args.action(), Action::Status);
    }

    #[test]
    fn json_is_sorted_and_ascii_as_python_writes_it() {
        let text = python_json(&json!({"b": [1, {"d": null, "c": "é"}], "a": {}}));
        assert_eq!(
            text,
            "{\n  \"a\": {},\n  \"b\": [\n    1,\n    {\n      \"c\": \"\\u00e9\",\n      \"d\": null\n    }\n  ]\n}"
        );
    }

    #[test]
    fn human_lines_follow_python() {
        let payload = json!({
            "ok": false,
            "detection": {"available": false, "selected": null, "instructions": "Install it."},
        });
        assert_eq!(
            human_lines(Action::Set(Profile::Max), &payload),
            [
                "thermal tool: none",
                "profile: max",
                "ok: false",
                "Install it."
            ]
        );
        let status = json!({
            "ok": true,
            "detection": {"available": true, "selected": {"kind": "thermalforge"}},
        });
        assert_eq!(
            human_lines(Action::Status, &status),
            ["thermal tool: thermalforge", "available: true"]
        );
    }
}
