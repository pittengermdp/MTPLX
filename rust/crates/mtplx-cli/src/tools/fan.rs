//! `mtplx-rs max` (also `mtplx-rs fan`): fan profile control, the port of
//! Python's `mtplx max`.
//!
//! `--on` and `--max` pin the fans, `--off` gives them back to Apple's curve
//! (and clears the max marker), and `--status` first restores fans a dead
//! max session left pinned, then reports. `--install` installs `ThermalForge`
//! (the app-bundled helper, else a private source build in `~/.mtplx`) with
//! the passwordless sudoers rule for exactly that binary; `--grant-sudo` and
//! `--revoke-sudo` install and remove that rule on their own. The installers
//! share this terminal with `git`, `swift`, `brew` and `sudo`, so their
//! progress and any password prompt appear as they run, before the summary.

use std::fmt::Write as _;
use std::process::ExitCode;

use mtplx_thermal::{
    Config, InstallOptions, Profile, Thermal, install_passwordless_sudoers_rule,
    remove_passwordless_sudoers_rule, stdin_is_tty,
};
use serde_json::{Map, Value};

#[derive(clap::Args)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Python's flags: one action, plus --json, --dry-run and --no-daemon"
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
    // Python's help text, without the backticks a doc comment would need.
    #[arg(
        long,
        group = "action",
        help = "Auto-install MTPLX's private ThermalForge source build"
    )]
    install: bool,
    /// Install the passwordless sudoers rule for thermalforge (run once if
    /// --install was done before this feature existed).
    #[arg(long, group = "action")]
    grant_sudo: bool,
    /// Remove the mtplx-thermalforge sudoers rule.
    #[arg(long, group = "action")]
    revoke_sudo: bool,
    /// Emit machine-readable JSON.
    #[arg(long)]
    json: bool,
    /// Show the command without changing fan state.
    #[arg(long)]
    dry_run: bool,
    /// Skip the one-time `sudo thermalforge install` daemon setup.
    #[arg(long)]
    no_daemon: bool,
}

/// What one invocation asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Set(Profile),
    Status,
    Install,
    GrantSudo,
    RevokeSudo,
}

impl Action {
    /// The name Python's text output gives the install-family actions.
    const fn setup_name(self) -> Option<&'static str> {
        match self {
            Self::Install => Some("install"),
            Self::GrantSudo => Some("grant_sudo"),
            Self::RevokeSudo => Some("revoke_sudo"),
            Self::Set(_) | Self::Status => None,
        }
    }
}

impl MaxArgs {
    fn action(&self) -> Action {
        if self.install {
            Action::Install
        } else if self.grant_sudo {
            Action::GrantSudo
        } else if self.revoke_sudo {
            Action::RevokeSudo
        } else if self.status {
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

/// A value as Python's `print` shows it: strings bare, the rest as JSON.
fn shown(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned)
}

/// The lines Python prints without `--json`.
fn human_lines(action: Action, payload: &Value) -> Vec<String> {
    if let Some(name) = action.setup_name() {
        let mut lines = vec![format!("thermal {name} ok: {}", truthy(payload.get("ok")))];
        if let Some(message) = payload
            .get("message")
            .filter(|message| truthy(Some(message)))
        {
            lines.push(shown(message));
        }
        return lines;
    }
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
        Action::Install | Action::GrantSudo | Action::RevokeSudo => {}
    }
    if let Some(message) = payload
        .get("message")
        .filter(|message| truthy(Some(message)))
    {
        lines.push(shown(message));
    } else if !available
        && let Some(instructions) = detection
            .and_then(|detection| detection.get("instructions"))
            .filter(|instructions| truthy(Some(instructions)))
    {
        lines.push(shown(instructions));
    }
    lines
}

/// Run `mtplx-rs max`: a fan command, install or sudoers change that fails
/// exits 1, as Python's does. `--dry-run` only affects the fan profiles.
pub fn run(args: &MaxArgs) -> ExitCode {
    let thermal = Thermal::new(Config::from_env());
    let action = args.action();
    let (payload, ok) = match action {
        Action::Install => {
            let payload = thermal.install_thermal_control(&InstallOptions {
                install_daemon: !args.no_daemon,
                stdin_tty: stdin_is_tty(),
                ..InstallOptions::default()
            });
            let ok = truthy(payload.get("ok"));
            (payload, ok)
        }
        Action::GrantSudo => {
            let payload = install_passwordless_sudoers_rule(thermal.config(), None, stdin_is_tty());
            let ok = truthy(payload.get("ok"));
            (payload, ok)
        }
        Action::RevokeSudo => {
            let payload = remove_passwordless_sudoers_rule(thermal.config(), true);
            let ok = truthy(payload.get("ok"));
            (payload, ok)
        }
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
        assert!(Cli::try_parse_from(["max", "--install", "--grant-sudo"]).is_err());
        assert!(Cli::try_parse_from(["max", "--no-daemon"]).is_err());
        let off = Cli::try_parse_from(["max", "--off", "--dry-run"]).expect("--off");
        assert_eq!(off.args.action(), Action::Set(Profile::Silent));
        assert!(off.args.dry_run);
        let status = Cli::try_parse_from(["max", "--status", "--json"]).expect("--status");
        assert_eq!(status.args.action(), Action::Status);
        let install = Cli::try_parse_from(["max", "--install", "--no-daemon"]).expect("--install");
        assert_eq!(install.args.action(), Action::Install);
        assert!(install.args.no_daemon);
        let grant = Cli::try_parse_from(["max", "--grant-sudo", "--json"]).expect("--grant-sudo");
        assert_eq!(grant.args.action(), Action::GrantSudo);
        let revoke = Cli::try_parse_from(["max", "--revoke-sudo"]).expect("--revoke-sudo");
        assert_eq!(revoke.args.action(), Action::RevokeSudo);
    }

    #[test]
    fn setup_actions_print_ok_then_the_message() {
        let failed = json!({
            "ok": false,
            "step": "locate_thermalforge",
            "message": "ThermalForge is not installed. Run `mtplx max --install` first.",
        });
        assert_eq!(
            human_lines(Action::GrantSudo, &failed),
            [
                "thermal grant_sudo ok: false",
                "ThermalForge is not installed. Run `mtplx max --install` first."
            ]
        );
        let absent =
            json!({"ok": true, "message": "/etc/sudoers.d/mtplx-thermalforge already absent"});
        assert_eq!(
            human_lines(Action::RevokeSudo, &absent),
            [
                "thermal revoke_sudo ok: true",
                "/etc/sudoers.d/mtplx-thermalforge already absent"
            ]
        );
        let quiet = json!({"ok": true, "daemon_ok": null, "message": ""});
        assert_eq!(
            human_lines(Action::Install, &quiet),
            ["thermal install ok: true"]
        );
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
