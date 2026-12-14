//! The tool commands Python's CLI has beside serving: fan control now; forge
//! and benchmarks join them here. One `Command::Tools` variant in `main.rs`
//! flattens them into the top-level commands.

mod fan;
pub mod sidecar;

use std::process::ExitCode;

/// The tool commands.
#[derive(clap::Subcommand)]
pub enum ToolsCommand {
    /// Pin the fans at Max, give them back to Apple's curve, or show the fan
    /// tool's status (Python's `mtplx max`).
    #[command(alias = "fan")]
    Max(fan::MaxArgs),
    /// The detached fan-restore watchdog a max lease starts.
    #[command(hide = true)]
    ThermalSidecar(sidecar::SidecarCli),
}

/// Run one tool command.
pub fn run(command: ToolsCommand) -> ExitCode {
    match command {
        ToolsCommand::Max(args) => fan::run(&args),
        ToolsCommand::ThermalSidecar(cli) => sidecar::run(cli),
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct Cli {
        #[command(subcommand)]
        command: ToolsCommand,
    }

    #[test]
    fn max_also_answers_to_fan() {
        for name in ["max", "fan"] {
            let cli = Cli::try_parse_from(["mtplx-rs", name, "--status"]).expect(name);
            assert!(matches!(cli.command, ToolsCommand::Max(_)), "{name}");
        }
    }
}
