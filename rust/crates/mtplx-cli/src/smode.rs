//! `mtplx-rs serve --s-mode`: S-Mode's flag and `MTPLX_COMPUTE_MODE`, read as
//! Python's server reads them. The Rust engine serves lossless only.

use anyhow::{Result, bail};

/// Refuse to serve an S-Mode: the compute mode `--s-mode` (`flag`; the bare
/// flag is `smode_std`) or else `MTPLX_COMPUTE_MODE` (`env`) resolves to, as
/// Python's server resolves it, must be the lossless mode the Rust engine
/// serves.
pub(crate) fn check_compute_mode(flag: Option<&str>, env: Option<&str>) -> Result<()> {
    use mtplx_api::compute_mode::{ComputeMode, SERVED};
    let source = if flag.is_some() {
        "--s-mode"
    } else {
        "MTPLX_COMPUTE_MODE"
    };
    let mode =
        ComputeMode::resolve(flag, env).map_err(|error| anyhow::anyhow!("{source}: {error}"))?;
    if mode != SERVED {
        bail!(
            "{source} asks for {}: S-Mode is not ported to the Rust engine, which serves {} only; \
             run the Python server with --s-mode for S-Mode",
            mode.wire_name(),
            SERVED.wire_name(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;

    use super::*;
    use crate::{Cli, Command};

    #[test]
    fn only_lossless_is_served() {
        assert!(check_compute_mode(None, None).is_ok());
        assert!(check_compute_mode(None, Some(" ")).is_ok());
        assert!(check_compute_mode(Some("off"), Some("extreme")).is_ok());
        let bare =
            check_compute_mode(Some("smode_std"), None).expect_err("the bare flag is Standard");
        assert!(
            bare.to_string().starts_with("--s-mode asks for smode_std"),
            "{bare}"
        );
        let env = check_compute_mode(None, Some("extreme")).expect_err("an S-Mode variable");
        assert!(
            env.to_string()
                .starts_with("MTPLX_COMPUTE_MODE asks for smode_extreme"),
            "{env}"
        );
        let unknown = check_compute_mode(Some("max"), None).expect_err("not a mode");
        assert_eq!(unknown.to_string(), "--s-mode: unknown ComputeMode: 'max'");
    }

    #[test]
    fn the_s_mode_flag_takes_an_optional_value() {
        let parse = |args: &[&str]| match Cli::try_parse_from(args).map(|cli| cli.command) {
            Ok(Command::Serve { s_mode, .. }) => s_mode,
            Ok(_) => panic!("not serve"),
            Err(error) => panic!("{error}"),
        };
        assert_eq!(parse(&["mtplx-rs", "serve", "--pack", "p"]), None);
        let standard = Some("smode_std".to_owned());
        assert_eq!(
            parse(&["mtplx-rs", "serve", "--pack", "p", "--s-mode"]),
            standard
        );
        assert_eq!(
            parse(&["mtplx-rs", "serve", "--s-mode=extreme", "--pack", "p"]),
            Some("extreme".to_owned())
        );
        assert_eq!(
            parse(&["mtplx-rs", "serve", "--shit-mode", "--pack", "p"]),
            standard
        );
    }
}
