//! The tool commands Python's CLI has beside serving: fan control now; forge
//! and benchmarks join them here. One `Command::Tools` variant in `main.rs`
//! flattens them into the top-level commands.

mod fan;

use std::process::ExitCode;

/// The tool commands.
#[derive(clap::Subcommand)]
pub enum ToolsCommand {
    /// Pin the fans at Max, give them back to Apple's curve, or show the fan
    /// tool's status (Python's `mtplx max`).
    Max(fan::MaxArgs),
}

/// Run one tool command.
pub fn run(command: ToolsCommand) -> ExitCode {
    match command {
        ToolsCommand::Max(args) => fan::run(&args),
    }
}
