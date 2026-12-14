//! `mtplx-rs serve`'s request-policy flags: the API key, rate limit and CORS
//! origins, resolved as Python's `mtplx serve` resolves them
//! (`_resolve_runtime_options_on_args`, its non-localhost refusal and
//! `validate_server_security_args`), the startup lines that report the
//! result, and the operator's thinking budget for agent requests.

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use mtplx_server::SecurityConfig;
use mtplx_server::origin::parse_cors_origins;
use mtplx_server::security::urlencode;

use crate::cli_support::api_key::{expand_user, resolve_api_key};
use crate::cli_support::discover::server_url;

/// The flags, with Python's help text.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct ServeAuthArgs {
    /// Require Bearer/X-API-Key auth (required for non-localhost binds).
    #[arg(long)]
    pub api_key: Option<String>,
    /// Read API key from a local file (auto-generates if missing).
    #[arg(long)]
    pub api_key_file: Option<PathBuf>,
    /// Disable API-key auth (non-localhost also requires --trust-network).
    #[arg(long)]
    pub no_auth: bool,
    /// With --no-auth, allow keyless serving on a non-localhost bind (anyone
    /// who can reach the port can use the model).
    #[arg(long)]
    pub trust_network: bool,
    /// Requests per minute per client/key (0 disables). Default:
    /// `MTPLX_RATE_LIMIT_PER_MINUTE` when it is an integer, else 0.
    #[arg(long, allow_negative_numbers = true)]
    pub rate_limit: Option<i64>,
    /// Let browser pages served from this origin (for example
    /// `http://localhost:5173`, or `tauri://localhost` for a desktop web view)
    /// call the API with credentials. Repeatable; `MTPLX_CORS_ORIGINS` takes a
    /// comma-separated list. Pages MTPLX serves itself are always allowed,
    /// every other origin is refused, and /admin routes stay same-origin
    /// only.
    #[arg(long = "cors-origin", value_name = "ORIGIN")]
    pub cors_origins: Vec<String>,
    /// Reasoning-token budget per agent (tool-loop) turn. OFF by default:
    /// generation is never steered unless an operator opts in. 'auto' maps
    /// reasoning effort low/medium/high to 1536/3072/6144; an integer sets
    /// the budget directly. At the budget the reasoning segment is
    /// force-closed with a short bridge so the turn proceeds to its
    /// answer/tool call; every engagement is surfaced in telemetry
    /// (`thinking_guard`). Applies only to requests that carry tools AND have
    /// thinking enabled; plain chat is never touched. Env opt-in/override:
    /// `MTPLX_THINKING_BUDGET` (an int enables and sets the budget even when
    /// this flag is off; 'off' disables).
    #[arg(long, default_value = "off")]
    pub agent_thinking_budget: String,
}

/// Why `serve` stops before loading anything: the lines to print, then
/// exit 2.
#[derive(Debug, PartialEq, Eq)]
pub struct ServeRefusal {
    pub lines: Vec<String>,
}

impl ServeRefusal {
    fn error(message: impl std::fmt::Display) -> Self {
        Self {
            lines: vec![format!("error: {message}")],
        }
    }
}

impl ServeAuthArgs {
    /// The server's security policy for a bind on `host`, in Python's
    /// order:
    /// 1. an `--api-key-file` that does not exist yet (and no `--api-key`)
    ///    is created with a fresh key, and `out` gets the two lines Python
    ///    prints;
    /// 2. the key and its source: the flag, the file, `MTPLX_API_KEY`, then
    ///    `MTPLX_AUTH`;
    /// 3. `--no-auth` drops the key;
    /// 4. the rate limit, which may not be negative;
    /// 5. the CORS origins, from the flags and `MTPLX_CORS_ORIGINS`;
    /// 6. a keyless bind off localhost is refused, unless `--no-auth` and
    ///    `--trust-network` both opt in.
    ///
    /// `env` reads a variable.
    ///
    /// # Errors
    ///
    /// The refusal, whose lines `serve` prints before exiting 2.
    pub fn security_config(
        &self,
        host: &str,
        env: &dyn Fn(&str) -> Option<String>,
        out: &mut dyn FnMut(String),
    ) -> Result<SecurityConfig, ServeRefusal> {
        let flag = self.api_key.as_deref();
        let file = self
            .api_key_file
            .as_deref()
            .filter(|file| !file.as_os_str().is_empty());
        // Python generates only when `--api-key` is absent or empty, as its
        // truthiness test reads.
        if let Some(file) = file
            && flag.is_none_or(str::is_empty)
        {
            let path = expand_user(file);
            if !path.exists() {
                let key = generate_api_key_file(&path).map_err(|error| {
                    ServeRefusal::error(format!("could not create API key file: {error}"))
                })?;
                out(format!(
                    "Generated a new API key and saved it to {}",
                    path.display()
                ));
                out(format!(
                    "API key (use as Bearer token from other machines): {key}"
                ));
            }
        }
        let key = resolve_api_key(flag, file, env).map_err(ServeRefusal::error)?;
        let (api_key, source) = if self.no_auth {
            (None, "disabled_by_no_auth_flag")
        } else if key.is_some() {
            (key, key_source(flag, file, env))
        } else {
            (None, "none")
        };
        let rate = self.rate_limit.unwrap_or_else(|| {
            env("MTPLX_RATE_LIMIT_PER_MINUTE")
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(0)
        });
        if rate < 0 {
            return Err(ServeRefusal::error("--rate-limit must be >= 0"));
        }
        let cors_origins =
            parse_cors_origins(&self.cors_origins, env("MTPLX_CORS_ORIGINS").as_deref())
                .map_err(ServeRefusal::error)?;
        if !is_localhost_bind(host) && api_key.is_none() && !(self.no_auth && self.trust_network) {
            return Err(ServeRefusal {
                lines: vec![
                    "error: --api-key or --api-key-file is required when --host is not localhost"
                        .to_owned(),
                    format!("host: {host}"),
                    "try: mtplx-rs serve --host 127.0.0.1".to_owned(),
                    "try: mtplx-rs serve --host 0.0.0.0 --api-key-file ~/.mtplx/api-key".to_owned(),
                    "on a network you trust: mtplx-rs serve --host 0.0.0.0 --no-auth \
                     --trust-network (anyone who can reach the port can use the model)"
                        .to_owned(),
                ],
            });
        }
        Ok(SecurityConfig {
            api_key,
            api_key_source: source.to_owned(),
            rate_limit_per_minute: u32::try_from(rate).unwrap_or(u32::MAX),
            cors_origins,
        })
    }
}

/// Where a resolved key came from, in [`resolve_api_key`]'s order, without
/// reading the file again: a given file either yields the key or fails.
fn key_source(
    flag: Option<&str>,
    file: Option<&Path>,
    env: &dyn Fn(&str) -> Option<String>,
) -> &'static str {
    let given = |value: Option<&str>| value.is_some_and(|value| !value.trim().is_empty());
    if given(flag) {
        "flag"
    } else if file.is_some() {
        "file"
    } else if given(env("MTPLX_API_KEY").as_deref()) {
        "env:MTPLX_API_KEY"
    } else {
        "env:MTPLX_AUTH"
    }
}

/// Python's `generate_api_key_file`: `mtplx-` and 48 hex digits from 24
/// random bytes, written with a newline to a new file of mode 0600 (its
/// directories created first). An existing file is never overwritten.
fn generate_api_key_file(path: &Path) -> std::io::Result<String> {
    let mut bytes = [0_u8; 24];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    let key = bytes.iter().fold(String::from("mtplx-"), |mut key, byte| {
        let _ = write!(key, "{byte:02x}");
        key
    });
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(format!("{key}\n").as_bytes())?;
    Ok(key)
}

/// Python's `_is_localhost_bind`: the host, trimmed, lowercased and with
/// its brackets stripped, is empty, `127.0.0.1`, `::1` or `localhost`.
/// `0.0.0.0`, `::` and LAN addresses are not.
#[must_use]
pub fn is_localhost_bind(host: &str) -> bool {
    let host = host.trim().to_lowercase();
    matches!(
        host.trim_matches(|c| c == '[' || c == ']'),
        "" | "127.0.0.1" | "::1" | "localhost"
    )
}

/// The startup lines Python prints after its ready line: the chat page's
/// URL (through the browser sign-in when a key is set, so the browser gets
/// its cookie), the API-key line (`_startup_api_key_line`) and the health
/// check's URL.
#[must_use]
pub fn startup_lines(host: &str, port: u16, config: &SecurityConfig) -> Vec<String> {
    let base = server_url(host, port);
    let chat = match config.api_key.as_deref() {
        Some(key) => format!(
            "{base}/mtplx/browser-auth?{}",
            urlencode(&[("mtplx_api_key", key), ("next", "/")])
        ),
        None => format!("{base}/"),
    };
    let key_line = if config.api_key.is_some() {
        "API key: required".to_owned()
    } else if !is_localhost_bind(host) {
        format!(
            "API key: off (--no-auth --trust-network): anyone who can reach port {port} can use \
             the model"
        )
    } else {
        "API key: leave blank for localhost".to_owned()
    };
    vec![
        format!("Chat UI: {chat}"),
        key_line,
        format!("Health check: {base}/health"),
    ]
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use clap::Parser;

    use super::{ServeAuthArgs, ServeRefusal, is_localhost_bind, startup_lines};
    use mtplx_server::SecurityConfig;

    /// The flags inside a command, as `serve` holds them.
    #[derive(clap::Parser)]
    struct Wrapper {
        #[command(flatten)]
        auth: ServeAuthArgs,
    }

    /// A fresh directory under the system temp dir, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "mtplx-serve-auth-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        move |name| map.get(name).cloned()
    }

    /// The config for `args` on `host`, and the lines it printed.
    fn resolve(
        args: &ServeAuthArgs,
        host: &str,
        pairs: &[(&str, &str)],
    ) -> (Result<SecurityConfig, ServeRefusal>, Vec<String>) {
        let mut lines = Vec::new();
        let result = args.security_config(host, &env(pairs), &mut |line| lines.push(line));
        (result, lines)
    }

    fn source(args: &ServeAuthArgs, pairs: &[(&str, &str)]) -> (Option<String>, String) {
        let config = resolve(args, "127.0.0.1", pairs).0.expect("allowed");
        (config.api_key, config.api_key_source)
    }

    #[test]
    fn each_key_names_its_source() {
        let scratch = Scratch::new();
        let file = scratch.0.join("key");
        std::fs::write(&file, "  from-file \n").unwrap();
        let flag = ServeAuthArgs {
            api_key: Some("from-flag".into()),
            api_key_file: Some(file.clone()),
            ..ServeAuthArgs::default()
        };
        let both_env = [("MTPLX_API_KEY", "from-env"), ("MTPLX_AUTH", "legacy")];
        assert_eq!(
            source(&flag, &both_env),
            (Some("from-flag".into()), "flag".into())
        );
        let from_file = ServeAuthArgs {
            api_key_file: Some(file),
            ..ServeAuthArgs::default()
        };
        assert_eq!(
            source(&from_file, &both_env),
            (Some("from-file".into()), "file".into())
        );
        let none = ServeAuthArgs::default();
        assert_eq!(
            source(&none, &both_env),
            (Some("from-env".into()), "env:MTPLX_API_KEY".into())
        );
        assert_eq!(
            source(&none, &[("MTPLX_API_KEY", "  "), ("MTPLX_AUTH", "legacy")]),
            (Some("legacy".into()), "env:MTPLX_AUTH".into())
        );
        assert_eq!(source(&none, &[]), (None, "none".into()));
        let no_auth = ServeAuthArgs {
            api_key: Some("from-flag".into()),
            no_auth: true,
            ..ServeAuthArgs::default()
        };
        assert_eq!(
            source(&no_auth, &both_env),
            (None, "disabled_by_no_auth_flag".into())
        );
    }

    #[test]
    fn a_missing_key_file_is_created_once() {
        let scratch = Scratch::new();
        let file = scratch.0.join("nested/dir/api-key");
        let args = ServeAuthArgs {
            api_key_file: Some(file.clone()),
            ..ServeAuthArgs::default()
        };
        let (config, lines) = resolve(&args, "0.0.0.0", &[]);
        let config = config.expect("a key allows the network bind");
        let key = config.api_key.expect("a generated key");
        assert_eq!(config.api_key_source, "file");
        assert_eq!(key.len(), 6 + 48);
        assert!(key.starts_with("mtplx-"));
        assert!(
            key[6..]
                .chars()
                .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), format!("{key}\n"));
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(
            lines,
            [
                format!("Generated a new API key and saved it to {}", file.display()),
                format!("API key (use as Bearer token from other machines): {key}"),
            ]
        );

        // The second launch reads the same key and prints nothing.
        let (again, lines) = resolve(&args, "0.0.0.0", &[]);
        assert_eq!(again.expect("allowed").api_key, Some(key));
        assert!(lines.is_empty());

        // A flag wins without generating anything.
        let other = scratch.0.join("other");
        let flagged = ServeAuthArgs {
            api_key: Some("k".into()),
            api_key_file: Some(other.clone()),
            ..ServeAuthArgs::default()
        };
        assert_eq!(source(&flagged, &[]), (Some("k".into()), "flag".into()));
        assert!(!other.exists());
    }

    #[test]
    fn an_empty_key_file_is_refused() {
        let scratch = Scratch::new();
        let file = scratch.0.join("empty");
        std::fs::write(&file, " \n").unwrap();
        let args = ServeAuthArgs {
            api_key_file: Some(file.clone()),
            ..ServeAuthArgs::default()
        };
        let (result, _) = resolve(&args, "127.0.0.1", &[]);
        assert_eq!(
            result.unwrap_err().lines,
            [format!("error: API key file is empty: {}", file.display())]
        );
    }

    #[test]
    fn the_rate_limit_comes_from_the_flag_or_the_environment() {
        let refused = ServeAuthArgs {
            rate_limit: Some(-1),
            ..ServeAuthArgs::default()
        };
        assert_eq!(
            resolve(&refused, "127.0.0.1", &[]).0.unwrap_err().lines,
            ["error: --rate-limit must be >= 0"]
        );
        let none = ServeAuthArgs::default();
        let rate = |pairs: &[(&str, &str)]| {
            resolve(&none, "127.0.0.1", pairs)
                .0
                .expect("allowed")
                .rate_limit_per_minute
        };
        assert_eq!(rate(&[("MTPLX_RATE_LIMIT_PER_MINUTE", " 5 ")]), 5);
        assert_eq!(rate(&[("MTPLX_RATE_LIMIT_PER_MINUTE", "five")]), 0);
        assert_eq!(rate(&[]), 0);
        let flagged = ServeAuthArgs {
            rate_limit: Some(9),
            ..ServeAuthArgs::default()
        };
        let config = resolve(
            &flagged,
            "127.0.0.1",
            &[("MTPLX_RATE_LIMIT_PER_MINUTE", "5")],
        );
        assert_eq!(config.0.expect("allowed").rate_limit_per_minute, 9);

        // Clap takes a negative value rather than reading it as a flag.
        let parsed = Wrapper::try_parse_from(["serve", "--rate-limit", "-1"]).expect("parses");
        assert_eq!(parsed.auth.rate_limit, Some(-1));
        let parsed = Wrapper::try_parse_from([
            "serve",
            "--cors-origin",
            "http://a.test",
            "--cors-origin",
            "http://b.test",
        ])
        .expect("parses");
        assert_eq!(parsed.auth.cors_origins, ["http://a.test", "http://b.test"]);
    }

    #[test]
    fn cors_origins_come_from_the_flags_then_the_environment() {
        let args = ServeAuthArgs {
            cors_origins: vec!["http://localhost:5173".into()],
            ..ServeAuthArgs::default()
        };
        let config = resolve(
            &args,
            "127.0.0.1",
            &[("MTPLX_CORS_ORIGINS", "tauri://localhost")],
        )
        .0
        .expect("allowed");
        assert_eq!(
            config.cors_origins,
            ["http://localhost:5173", "tauri://localhost"]
        );
        let bad = ServeAuthArgs {
            cors_origins: vec!["not an origin".into()],
            ..ServeAuthArgs::default()
        };
        let lines = resolve(&bad, "127.0.0.1", &[]).0.unwrap_err().lines;
        let expected = mtplx_server::origin::parse_cors_origins(&bad.cors_origins, None)
            .expect_err("the parser refuses it");
        assert_eq!(lines, [format!("error: {expected}")]);
    }

    #[test]
    fn a_keyless_network_bind_needs_both_opt_ins() {
        for host in [
            "127.0.0.1",
            "[::1]",
            "::1",
            "localhost",
            "LOCALHOST",
            " localhost ",
            "",
        ] {
            assert!(is_localhost_bind(host), "{host:?}");
            assert!(
                resolve(&ServeAuthArgs::default(), host, &[]).0.is_ok(),
                "{host:?}"
            );
        }
        let keyed = ServeAuthArgs {
            api_key: Some("k".into()),
            ..ServeAuthArgs::default()
        };
        let trusted = ServeAuthArgs {
            no_auth: true,
            trust_network: true,
            ..ServeAuthArgs::default()
        };
        let no_auth_only = ServeAuthArgs {
            no_auth: true,
            ..ServeAuthArgs::default()
        };
        for host in ["0.0.0.0", "::", "192.168.1.5", "[::]"] {
            assert!(!is_localhost_bind(host), "{host:?}");
            let refusal = resolve(&ServeAuthArgs::default(), host, &[]).0.unwrap_err();
            assert_eq!(
                refusal.lines,
                [
                    "error: --api-key or --api-key-file is required when --host is not localhost"
                        .to_owned(),
                    format!("host: {host}"),
                    "try: mtplx-rs serve --host 127.0.0.1".to_owned(),
                    "try: mtplx-rs serve --host 0.0.0.0 --api-key-file ~/.mtplx/api-key".to_owned(),
                    "on a network you trust: mtplx-rs serve --host 0.0.0.0 --no-auth \
                     --trust-network (anyone who can reach the port can use the model)"
                        .to_owned(),
                ]
            );
            assert!(resolve(&keyed, host, &[]).0.is_ok(), "{host:?} keyed");
            assert!(resolve(&trusted, host, &[]).0.is_ok(), "{host:?} trusted");
            // --no-auth drops even an environment key, so it alone is refused.
            assert!(
                resolve(&no_auth_only, host, &[("MTPLX_API_KEY", "k")])
                    .0
                    .is_err(),
                "{host:?} --no-auth alone"
            );
        }
    }

    #[test]
    fn the_startup_lines_name_the_key_state() {
        let keyed = SecurityConfig {
            api_key: Some("k 1/".into()),
            ..SecurityConfig::default()
        };
        assert_eq!(
            startup_lines("127.0.0.1", 8091, &keyed),
            [
                "Chat UI: http://127.0.0.1:8091/mtplx/browser-auth?mtplx_api_key=k+1%2F&next=%2F",
                "API key: required",
                "Health check: http://127.0.0.1:8091/health",
            ]
        );
        assert_eq!(
            startup_lines("0.0.0.0", 8092, &SecurityConfig::default()),
            [
                "Chat UI: http://127.0.0.1:8092/",
                "API key: off (--no-auth --trust-network): anyone who can reach port 8092 can use \
                 the model",
                "Health check: http://127.0.0.1:8092/health",
            ]
        );
        assert_eq!(
            startup_lines("localhost", 8091, &SecurityConfig::default()),
            [
                "Chat UI: http://127.0.0.1:8091/",
                "API key: leave blank for localhost",
                "Health check: http://127.0.0.1:8091/health",
            ]
        );
    }
}
