//! The operational commands ported from Python's CLI. They sit behind one
//! flattened `Command` variant in `main.rs`, so adding one here touches no
//! line another command uses.

use std::process::ExitCode;

use anyhow::Result;

mod process;
mod stop;

#[derive(clap::Subcommand)]
pub enum OpsCommand {
    /// Stop the running MTPLX server.
    Stop(stop::StopArgs),
}

pub fn run(command: OpsCommand) -> Result<ExitCode> {
    match command {
        OpsCommand::Stop(args) => stop::run(&args),
    }
}
