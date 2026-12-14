//! `mtplx-rs thermal-sidecar`: the detached fan-restore watchdog a max lease
//! starts (Python's `python -m mtplx.thermal_sidecar`). Hidden: only
//! `mtplx_thermal::lifecycle` launches it, through [`spawner`].

use std::path::PathBuf;
use std::process::ExitCode;

use mtplx_thermal::{Config, SidecarArgs, SidecarSpawner, Thermal};

/// The sidecar's command line, as Python's argparse spells it.
#[derive(clap::Args)]
pub struct SidecarCli {
    /// The process whose death triggers the restore.
    #[arg(long, allow_negative_numbers = true)]
    parent_pid: i64,
    /// Path to the thermalforge CLI.
    #[arg(long)]
    binary: String,
    /// Marker file to delete after restore.
    #[arg(long)]
    marker: Option<PathBuf>,
    /// Opaque marker lease; prevents an old sidecar restoring a newer session.
    #[arg(long)]
    owner_token: Option<String>,
    /// Seconds between checks of the parent.
    #[arg(long, default_value_t = 2.0)]
    poll_seconds: f64,
    /// Hard ceiling on the sidecar's lifetime, in seconds.
    #[arg(long, default_value_t = 24.0 * 3600.0)]
    max_lifetime_seconds: f64,
}

/// Detach from the terminal, then watch the parent and restore the fans.
pub fn run(cli: SidecarCli) -> ExitCode {
    mtplx_thermal::sidecar::detach_from_terminal();
    let thermal = Thermal::new(Config::from_env());
    let rc = thermal.run_sidecar(&SidecarArgs {
        parent_pid: cli.parent_pid,
        binary: cli.binary,
        marker: cli.marker,
        owner_token: cli.owner_token,
        poll_seconds: cli.poll_seconds,
        max_lifetime_seconds: cli.max_lifetime_seconds,
    });
    ExitCode::from(u8::try_from(rc).unwrap_or(1))
}

/// Launches this binary's `thermal-sidecar`, or `None` when the binary's
/// own path cannot be found.
#[must_use]
pub fn spawner() -> Option<SidecarSpawner> {
    let exe = std::env::current_exe().ok()?;
    Some(mtplx_thermal::lifecycle::command_spawner(
        exe,
        vec!["thermal-sidecar".to_owned()],
    ))
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::SidecarCli;

    #[derive(Parser)]
    struct Wrap {
        #[command(flatten)]
        cli: SidecarCli,
    }

    #[test]
    fn the_arguments_python_passes_parse() {
        let wrap = Wrap::parse_from([
            "x",
            "--parent-pid",
            "4242",
            "--binary",
            "/usr/local/bin/thermalforge",
            "--marker",
            "/Users/me/.mtplx/max-active.json",
            "--owner-token",
            "abc",
        ]);
        assert_eq!(wrap.cli.parent_pid, 4242);
        assert_eq!(wrap.cli.owner_token.as_deref(), Some("abc"));
        assert!((wrap.cli.poll_seconds - 2.0).abs() < f64::EPSILON);
        assert!((wrap.cli.max_lifetime_seconds - 86_400.0).abs() < f64::EPSILON);
    }
}
