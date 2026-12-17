//! Command line for the MTP merge-loss probe.
//!
//! Prints the report as JSON on stdout; a refusal prints the forge message and
//! exits with the code the forge uses for it.

use std::process::ExitCode;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match mtplx_forge::merge_probe::run(&argv) {
        Ok(report) => {
            let text = serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string());
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("merge-probe: {}", error.message);
            ExitCode::from(u8::try_from(error.code).unwrap_or(1))
        }
    }
}
