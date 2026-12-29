//! `mtplx-rs stop`: stop a running local MTPLX server through the pid its
//! `/health` reports, as Python's `mtplx stop` (`cmd_stop_public`,
//! `stop_daemon`) does. The pid is signalled only after `lsof` shows it
//! owns the listening socket, and SIGKILL only after the same process is
//! still there.
//!
//! Python's JIT-router grace and its app launch-id check are not ported:
//! the Rust server has neither.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::Result;
use serde_json::{Map, Value, json};

use super::process::{self, KillError};
use crate::cli_support::discover::{self, Daemon};
use crate::client::{self, ServerArgs};

/// Python's `DEFAULT_STOP_GRACE_S`.
const DEFAULT_GRACE_S: f64 = 10.0;
const POLL: Duration = Duration::from_millis(200);
/// Python's `classify_port_occupant` timeout.
const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);

#[derive(clap::Args)]
pub struct StopArgs {
    #[command(flatten)]
    server: ServerArgs,
    /// Seconds to wait after SIGTERM before SIGKILL (default 10).
    #[arg(long)]
    grace_seconds: Option<f64>,
    /// Print one JSON document.
    #[arg(long)]
    json: bool,
}

/// What `stop` prints and how it exits.
struct Outcome {
    json: Value,
    lines: Vec<String>,
    code: u8,
}

/// A JSON object with its keys sorted, as Python's `_print` writes them.
fn object(pairs: Vec<(&str, Value)>) -> Value {
    let mut pairs = pairs;
    pairs.sort_by(|a, b| a.0.cmp(b.0));
    Value::Object(
        pairs
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect::<Map<_, _>>(),
    )
}

/// Python's `repr` of a host string, as its messages quote it.
fn repr(text: &str) -> String {
    if text.contains('\'') && !text.contains('"') {
        format!("\"{text}\"")
    } else {
        format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

/// Who holds a port (Python's `classify_port_occupant`).
enum Occupant {
    Free,
    AuthRequired {
        confirmed: bool,
        status: Option<u16>,
    },
    Foreign,
    Server(Daemon),
}

fn classify(host: &str, port: u16, key: Option<&str>) -> Result<Occupant> {
    if !discover::port_is_open(host, port) {
        return Ok(Occupant::Free);
    }
    let http = client::http_client(PROBE_TIMEOUT)?;
    let probe = client::runtime()?.block_on(discover::probe_health(
        &http,
        &discover::server_url(host, port),
        port,
        key,
    ));
    Ok(if probe.auth_required {
        Occupant::AuthRequired {
            confirmed: probe.mtplx_confirmed,
            status: probe.auth_status,
        }
    } else {
        probe.daemon.map_or(Occupant::Foreign, Occupant::Server)
    })
}

/// The process facts and actions `stop_daemon` uses, so the flow is
/// tested without real processes.
trait System {
    fn kill(&self, pid: i64, signal: i32) -> Result<(), KillError>;
    fn sleep(&self, duration: Duration);
    /// Seconds on a monotonic clock.
    fn now(&self) -> f64;
    fn listening_pids(&self, port: u16, host: &str) -> Vec<i64>;
    fn identity(&self, pid: i64) -> (Option<String>, Option<String>);
}

struct Real {
    start: Instant,
}

impl System for Real {
    fn kill(&self, pid: i64, signal: i32) -> Result<(), KillError> {
        process::kill(pid, signal)
    }
    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    fn listening_pids(&self, port: u16, host: &str) -> Vec<i64> {
        process::listening_pids(port, Some(host))
    }
    fn identity(&self, pid: i64) -> (Option<String>, Option<String>) {
        process::identity(pid)
    }
}

/// Python's `stop_daemon` once the port is classified: the result object.
fn stop_daemon(
    host: &str,
    port: u16,
    grace: Option<f64>,
    occupant: Occupant,
    sys: &dyn System,
) -> Value {
    let fail = |reason: &str, extra: Vec<(&str, Value)>| {
        let mut pairs = vec![
            ("ok", json!(false)),
            ("reason", json!(reason)),
            ("port", json!(port)),
        ];
        pairs.extend(extra);
        object(pairs)
    };
    if !discover::is_loopback_host(host) {
        return fail("remote_host", vec![("host", json!(host))]);
    }
    let daemon = match occupant {
        Occupant::Free => return fail("no_server", vec![]),
        Occupant::AuthRequired { confirmed, status } => {
            let mut extra = vec![("mtplx_confirmed", json!(confirmed))];
            if let Some(status) = status {
                extra.push(("status", json!(status)));
            }
            return fail("auth_required", extra);
        }
        Occupant::Foreign => return fail("not_mtplx", vec![]),
        Occupant::Server(daemon) => daemon,
    };
    let Some(pid) = daemon.pid else {
        return fail("no_pid", vec![]);
    };
    if pid <= 1 || libc::pid_t::try_from(pid).is_err() {
        return fail("invalid_pid", vec![("pid", json!(pid))]);
    }
    let listening = sys.listening_pids(port, host);
    if listening.is_empty() {
        return fail("pid_unverified", vec![("pid", json!(pid))]);
    }
    if !listening.contains(&pid) {
        return fail("pid_mismatch", vec![("pid", json!(pid))]);
    }
    let grace = grace.map_or(DEFAULT_GRACE_S, |g| g.max(0.0));
    let before = sys.identity(pid);
    let stopped = |signal: &str| {
        object(vec![
            ("ok", json!(true)),
            ("pid", json!(pid)),
            ("port", json!(port)),
            ("signal", json!(signal)),
        ])
    };
    match sys.kill(pid, libc::SIGTERM) {
        Ok(()) => {}
        Err(KillError::Gone) => {
            return object(vec![
                ("ok", json!(true)),
                ("pid", json!(pid)),
                ("port", json!(port)),
                ("signal", json!("none")),
                ("reason", json!("already_exited")),
            ]);
        }
        Err(KillError::Denied) => return fail("permission_denied", vec![("pid", json!(pid))]),
        Err(KillError::Other(errno)) => {
            return fail(
                "signal_failed",
                vec![("pid", json!(pid)), ("errno", json!(errno))],
            );
        }
    }
    // EPERM still means the process is there; only ESRCH means it is gone.
    let alive = || !matches!(sys.kill(pid, 0), Err(KillError::Gone));
    let deadline = sys.now() + grace;
    while sys.now() < deadline {
        if !alive() {
            return stopped("SIGTERM");
        }
        sys.sleep(POLL);
    }
    if !alive() {
        return stopped("SIGTERM");
    }
    // Before SIGKILL: the socket has not moved to another process, and the
    // pid is still the process that was there before (a recycled pid has
    // another start time or command). No snapshot means no proof.
    let listening = sys.listening_pids(port, host);
    let moved = !listening.is_empty() && !listening.contains(&pid);
    if moved || before == (None, None) || sys.identity(pid) != before {
        return fail("pid_changed", vec![("pid", json!(pid))]);
    }
    match sys.kill(pid, libc::SIGKILL) {
        Err(KillError::Gone) => stopped("SIGTERM"),
        Err(KillError::Denied) => fail("permission_denied", vec![("pid", json!(pid))]),
        Err(KillError::Other(errno)) => fail(
            "signal_failed",
            vec![("pid", json!(pid)), ("errno", json!(errno))],
        ),
        Ok(()) => stopped("SIGKILL"),
    }
}

/// `port 8000` or `ports 8000, 8003`.
fn port_label(ports: &[u16]) -> String {
    match ports {
        [one] => format!("port {one}"),
        many => format!(
            "ports {}",
            many.iter()
                .map(u16::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The lines for a server whose gate refused us, Python's wording.
fn auth_lines(
    label: &str,
    hint_port: Option<u16>,
    with_key: bool,
    discovered: bool,
) -> Vec<String> {
    if with_key {
        return vec![
            format!("Authentication failed for the MTPLX server on {label} (HTTP 401/403)."),
            "Check --api-key-file, --api-key, or MTPLX_API_KEY.".into(),
        ];
    }
    let hint = hint_port
        .map(|p| format!(" --port {p}"))
        .unwrap_or_default();
    let joiner = if discovered { ", e.g.:" } else { ":" };
    vec![
        format!("The MTPLX server on {label} requires an API key."),
        format!(
            "Pass --api-key-file <path> or --api-key <key> (or set MTPLX_API_KEY){joiner} mtplx-rs stop{hint} --api-key-file <path>"
        ),
    ]
}

/// What discovery found when no port was given: the port to stop, or the
/// outcome that ends the command (Python's `cmd_stop_public` lines).
fn pick_port(found: &discover::Candidates, probed: &[u16], with_key: bool) -> Result<u16, Outcome> {
    let ports = found.ports();
    if ports.len() > 1 {
        let mut lines = vec!["Multiple MTPLX servers are running:".to_owned()];
        for port in &ports {
            lines.push(match found.daemons.iter().find(|d| d.port == *port) {
                Some(daemon) => format!(
                    "  port {port}  ·  model {}  ·  started by {}",
                    daemon.model.as_deref().unwrap_or("?"),
                    daemon.owner_label()
                ),
                None => format!("  port {port}  ·  authenticated MTPLX server"),
            });
        }
        lines.push("Pick one with: mtplx-rs stop --port <port>".into());
        return Err(Outcome {
            json: object(vec![
                ("ok", json!(false)),
                ("reason", json!("multiple_servers")),
                ("ports", json!(ports)),
            ]),
            lines,
            code: 2,
        });
    }
    if let Some(daemon) = found.daemons.first() {
        return Ok(daemon.port);
    }
    if !found.auth_ports.is_empty() {
        let single = match found.auth_ports.as_slice() {
            [one] => Some(*one),
            _ => None,
        };
        let mut pairs = vec![
            ("ok", json!(false)),
            ("reason", json!("auth_required")),
            ("ports", json!(found.auth_ports)),
            ("mtplx_confirmed", json!(true)),
        ];
        if let Some(port) = single {
            pairs.push(("port", json!(port)));
        }
        return Err(Outcome {
            json: object(pairs),
            lines: auth_lines(&port_label(&found.auth_ports), single, with_key, true),
            code: 1,
        });
    }
    let listed: Vec<String> = probed.iter().map(u16::to_string).collect();
    Err(Outcome {
        json: object(vec![("ok", json!(false)), ("reason", json!("no_server"))]),
        lines: vec![format!(
            "No running MTPLX server found on ports {}.",
            listed.join(", ")
        )],
        code: 1,
    })
}

fn remote_host(host: &str) -> Outcome {
    Outcome {
        json: object(vec![
            ("ok", json!(false)),
            ("reason", json!("remote_host")),
            ("host", json!(host)),
            (
                "error",
                json!(format!(
                    "Refusing to signal a local PID for non-loopback host {}.",
                    repr(host)
                )),
            ),
        ]),
        lines: vec![remote_host_line(host)],
        code: 2,
    }
}

fn remote_host_line(host: &str) -> String {
    format!(
        "Refusing to stop a server on non-loopback host {}; mtplx stop only signals local processes on localhost.",
        repr(host)
    )
}

/// The lines and exit code for a `stop_daemon` result (Python's
/// `reason_lines` table).
fn result_outcome(result: Value, host: &str, port: u16, with_key: bool) -> Outcome {
    let text = |key: &str| {
        result
            .get(key)
            .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
            .unwrap_or_default()
    };
    if result["ok"] == json!(true) {
        let lines = vec![format!(
            "Stopped the MTPLX server on port {port} (pid {}, {}).",
            text("pid"),
            text("signal")
        )];
        return Outcome {
            json: result,
            lines,
            code: 0,
        };
    }
    let pid = text("pid");
    let reason = text("reason");
    let (lines, code): (Vec<String>, u8) = match reason.as_str() {
        "no_server" => (
            vec![format!("No MTPLX server is listening on port {port}.")],
            1,
        ),
        "not_mtplx" => (
            vec![format!(
                "Port {port} is in use, but not by an MTPLX server. Not touching it."
            )],
            1,
        ),
        "no_pid" => (
            vec![format!(
                "The MTPLX server on port {port} does not report a pid; it is likely an older version. Stop it from the terminal that started it (Ctrl-C)."
            )],
            1,
        ),
        "remote_host" => (vec![remote_host_line(host)], 2),
        "invalid_pid" => (
            vec![format!(
                "Refusing to signal pid {pid} reported by port {port}: invalid process id."
            )],
            2,
        ),
        "pid_mismatch" => (
            vec![format!(
                "Refusing to signal pid {pid} reported by port {port}: that process does not own the listening socket on that port."
            )],
            2,
        ),
        "pid_unverified" => (
            vec![format!(
                "Refusing to signal pid {pid} reported by port {port}: local socket ownership could not be verified."
            )],
            2,
        ),
        "pid_changed" => (
            vec![format!(
                "Refusing to send SIGKILL to pid {pid}: process identity changed after SIGTERM."
            )],
            2,
        ),
        "permission_denied" => (
            vec![format!(
                "No permission to stop the MTPLX server on port {port} (pid {pid}). It belongs to another user."
            )],
            1,
        ),
        "auth_required" if result["mtplx_confirmed"] == json!(false) => {
            let status = result
                .get("status")
                .map_or_else(|| "401/403".to_owned(), Value::to_string);
            (
                vec![
                    format!(
                        "Port {port} returned HTTP {status} and could not be confirmed as an MTPLX server. Not touching it."
                    ),
                    format!(
                        "If an authenticated MTPLX server runs there, retry with: mtplx-rs stop --port {port} --api-key-file <path>"
                    ),
                ],
                1,
            )
        }
        "auth_required" => (
            auth_lines(&format!("port {port}"), Some(port), with_key, false),
            1,
        ),
        other => (vec![format!("Could not stop: {other}")], 1),
    };
    Outcome {
        json: result,
        lines,
        code,
    }
}

fn decide(args: &StopArgs) -> Result<Outcome> {
    let host = args.server.host.as_str();
    if !discover::is_loopback_host(host) {
        return Ok(remote_host(host));
    }
    if args.server.url.is_some() {
        return Ok(Outcome {
            json: object(vec![
                ("ok", json!(false)),
                ("reason", json!("url_not_supported")),
                (
                    "error",
                    json!("mtplx-rs stop takes --host and --port, not --url"),
                ),
            ]),
            lines: vec!["error: mtplx-rs stop takes --host and --port, not --url".into()],
            code: 2,
        });
    }
    let key = match args.server.api_key() {
        Ok(key) => key,
        Err(error) => {
            return Ok(Outcome {
                json: object(vec![
                    ("ok", json!(false)),
                    ("reason", json!("invalid_api_key")),
                    ("error", json!(error)),
                ]),
                lines: vec![format!("error: {error}")],
                code: 2,
            });
        }
    };
    let port = if let Some(port) = args.server.port {
        port
    } else {
        let probed = discover::probe_ports();
        let found = discover::candidates(host, key.as_deref(), &probed)?;
        match pick_port(&found, &probed, key.is_some()) {
            Ok(port) => port,
            Err(outcome) => return Ok(outcome),
        }
    };
    let occupant = classify(host, port, key.as_deref())?;
    let real = Real {
        start: Instant::now(),
    };
    let result = stop_daemon(host, port, args.grace_seconds, occupant, &real);
    Ok(result_outcome(result, host, port, key.is_some()))
}

pub fn run(args: &StopArgs) -> Result<ExitCode> {
    let outcome = decide(args)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&outcome.json)?);
    } else {
        for line in &outcome.lines {
            println!("{line}");
        }
    }
    Ok(ExitCode::from(outcome.code))
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::time::Duration;

    use serde_json::{Value, json};

    use super::{
        KillError, Occupant, System, classify, pick_port, repr, result_outcome, stop_daemon,
    };
    use crate::cli_support::discover::{Candidates, Daemon};
    use crate::cli_support::test_server::{HEALTH, closed_port, http, serve};

    /// A scripted system: `kill` answers from a queue (then `Ok`), the
    /// clock moves only when `sleep` is called.
    struct Fake {
        kills: RefCell<Vec<Result<(), KillError>>>,
        sent: RefCell<Vec<i32>>,
        clock: Cell<f64>,
        listening: RefCell<Vec<Vec<i64>>>,
        identities: RefCell<Vec<(Option<String>, Option<String>)>>,
    }

    impl Fake {
        fn new(kills: Vec<Result<(), KillError>>) -> Self {
            Self {
                kills: RefCell::new(kills),
                sent: RefCell::new(Vec::new()),
                clock: Cell::new(0.0),
                listening: RefCell::new(vec![vec![4242], vec![4242]]),
                identities: RefCell::new(vec![
                    (Some("t0".into()), Some("mtplx-rs serve".into())),
                    (Some("t0".into()), Some("mtplx-rs serve".into())),
                ]),
            }
        }
        fn signals(&self) -> Vec<i32> {
            self.sent.borrow().clone()
        }
    }

    impl System for Fake {
        fn kill(&self, _pid: i64, signal: i32) -> Result<(), KillError> {
            self.sent.borrow_mut().push(signal);
            let mut kills = self.kills.borrow_mut();
            if kills.is_empty() {
                Ok(())
            } else {
                kills.remove(0)
            }
        }
        fn sleep(&self, duration: Duration) {
            self.clock.set(self.clock.get() + duration.as_secs_f64());
        }
        fn now(&self) -> f64 {
            self.clock.get()
        }
        fn listening_pids(&self, _port: u16, _host: &str) -> Vec<i64> {
            let mut lists = self.listening.borrow_mut();
            if lists.len() > 1 {
                lists.remove(0)
            } else {
                lists.first().cloned().unwrap_or_default()
            }
        }
        fn identity(&self, _pid: i64) -> (Option<String>, Option<String>) {
            let mut ids = self.identities.borrow_mut();
            if ids.len() > 1 {
                ids.remove(0)
            } else {
                ids.first().cloned().unwrap_or((None, None))
            }
        }
    }

    fn server(pid: Option<i64>) -> Occupant {
        Occupant::Server(Daemon {
            port: 8091,
            model: Some("m".into()),
            launch_id: None,
            pid,
        })
    }

    fn stop(fake: &Fake, grace: Option<f64>) -> Value {
        stop_daemon("127.0.0.1", 8091, grace, server(Some(4242)), fake)
    }

    const TERM: i32 = libc::SIGTERM;
    const KILL: i32 = libc::SIGKILL;

    #[test]
    fn a_process_already_gone_is_a_success() {
        let fake = Fake::new(vec![Err(KillError::Gone)]);
        assert_eq!(
            stop(&fake, None),
            json!({"ok": true, "pid": 4242, "port": 8091, "reason": "already_exited", "signal": "none"})
        );
    }

    #[test]
    fn another_users_process_is_refused() {
        let fake = Fake::new(vec![Err(KillError::Denied)]);
        let result = stop(&fake, None);
        assert_eq!(result["reason"], "permission_denied");
        assert_eq!(
            result_outcome(result, "127.0.0.1", 8091, false).lines,
            [
                "No permission to stop the MTPLX server on port 8091 (pid 4242). It belongs to another user."
            ]
        );
    }

    #[test]
    fn sigterm_within_the_grace_is_enough() {
        // SIGTERM ok, still alive at the first poll, gone at the second.
        let fake = Fake::new(vec![Ok(()), Ok(()), Err(KillError::Gone)]);
        let result = stop(&fake, Some(5.0));
        assert_eq!(
            result,
            json!({"ok": true, "pid": 4242, "port": 8091, "signal": "SIGTERM"})
        );
        assert_eq!(fake.signals(), [TERM, 0, 0]);
        let outcome = result_outcome(result, "127.0.0.1", 8091, false);
        assert_eq!(outcome.code, 0);
        assert_eq!(
            outcome.lines,
            ["Stopped the MTPLX server on port 8091 (pid 4242, SIGTERM)."]
        );
    }

    #[test]
    fn sigkill_follows_the_grace_for_the_same_process() {
        let fake = Fake::new(vec![]);
        let result = stop(&fake, Some(1.0));
        assert_eq!(result["signal"], "SIGKILL");
        let signals = fake.signals();
        assert_eq!(signals.first(), Some(&TERM));
        assert_eq!(signals.last(), Some(&KILL));
        // 1 s of grace at 0.2 s a poll, plus the check after the deadline.
        assert_eq!(signals.iter().filter(|s| **s == 0).count(), 6);
    }

    #[test]
    fn a_negative_grace_goes_straight_to_the_checks() {
        let fake = Fake::new(vec![]);
        assert_eq!(stop(&fake, Some(-3.0))["signal"], "SIGKILL");
        assert_eq!(fake.signals(), [TERM, 0, KILL]);
    }

    #[test]
    fn sigkill_is_refused_when_the_socket_moved() {
        let fake = Fake::new(vec![]);
        *fake.listening.borrow_mut() = vec![vec![4242], vec![5555]];
        let result = stop(&fake, Some(0.0));
        assert_eq!(result["reason"], "pid_changed");
        assert!(!fake.signals().contains(&KILL));
        assert_eq!(
            result_outcome(result, "127.0.0.1", 8091, false).lines,
            ["Refusing to send SIGKILL to pid 4242: process identity changed after SIGTERM."]
        );
    }

    #[test]
    fn sigkill_is_refused_when_the_identity_changed_or_was_never_known() {
        let fake = Fake::new(vec![]);
        *fake.identities.borrow_mut() = vec![
            (Some("t0".into()), Some("a".into())),
            (Some("t1".into()), Some("b".into())),
        ];
        assert_eq!(stop(&fake, Some(0.0))["reason"], "pid_changed");
        let unknown = Fake::new(vec![]);
        *unknown.identities.borrow_mut() = vec![(None, None)];
        assert_eq!(stop(&unknown, Some(0.0))["reason"], "pid_changed");
        assert!(!unknown.signals().contains(&KILL));
    }

    #[test]
    fn a_sigkill_that_finds_it_gone_reports_sigterm() {
        let mut kills = vec![Ok(()); 3];
        kills.push(Err(KillError::Gone));
        let fake = Fake::new(kills);
        // SIGTERM, two polls alive, then the SIGKILL finds it gone.
        let result = stop(&fake, Some(0.2));
        assert_eq!(result["signal"], "SIGTERM");
    }

    #[test]
    fn the_listener_must_be_the_reported_pid() {
        let unverified = Fake::new(vec![]);
        *unverified.listening.borrow_mut() = vec![vec![]];
        let result = stop(&unverified, None);
        assert_eq!(result["reason"], "pid_unverified");
        assert!(unverified.signals().is_empty());
        let mismatch = Fake::new(vec![]);
        *mismatch.listening.borrow_mut() = vec![vec![77]];
        let result = stop(&mismatch, None);
        assert_eq!(result["reason"], "pid_mismatch");
        assert!(mismatch.signals().is_empty());
        assert_eq!(
            result_outcome(result, "127.0.0.1", 8091, false).lines,
            [
                "Refusing to signal pid 4242 reported by port 8091: that process does not own the listening socket on that port."
            ]
        );
    }

    #[test]
    fn missing_and_invalid_pids_are_refused() {
        let fake = Fake::new(vec![]);
        let no_pid = stop_daemon("127.0.0.1", 8091, None, server(None), &fake);
        assert_eq!(
            no_pid,
            json!({"ok": false, "port": 8091, "reason": "no_pid"})
        );
        let one = stop_daemon("127.0.0.1", 8091, None, server(Some(1)), &fake);
        assert_eq!(
            one,
            json!({"ok": false, "pid": 1, "port": 8091, "reason": "invalid_pid"})
        );
        assert!(fake.signals().is_empty());
        assert_eq!(result_outcome(one, "127.0.0.1", 8091, false).code, 2);
    }

    #[test]
    fn a_remote_host_is_never_signalled() {
        let fake = Fake::new(vec![]);
        let result = stop_daemon("10.0.0.5", 8091, None, server(Some(4242)), &fake);
        assert_eq!(result["reason"], "remote_host");
        assert!(fake.signals().is_empty());
        assert_eq!(repr("10.0.0.5"), "'10.0.0.5'");
        assert_eq!(repr("a'b"), "\"a'b\"");
    }

    #[test]
    fn ports_are_classified_as_python_does() {
        let closed = closed_port();
        assert!(matches!(
            classify("127.0.0.1", closed, None).unwrap(),
            Occupant::Free
        ));
        let foreign = serve(|_| http("200 OK", &[], r#"{"ok":true}"#));
        assert!(matches!(
            classify("127.0.0.1", foreign.port, None).unwrap(),
            Occupant::Foreign
        ));
        let healthy = serve(|_| http("200 OK", &[], HEALTH));
        let Occupant::Server(daemon) = classify("127.0.0.1", healthy.port, None).unwrap() else {
            panic!("not a server");
        };
        assert_eq!(daemon.pid, Some(4242));
        let gated = serve(|_| http("401 Unauthorized", &[("X-MTPLX-Server", "1")], ""));
        assert!(matches!(
            classify("127.0.0.1", gated.port, None).unwrap(),
            Occupant::AuthRequired {
                confirmed: true,
                status: Some(401)
            }
        ));
        let basic = serve(|_| {
            http(
                "401 Unauthorized",
                &[("WWW-Authenticate", r#"Basic realm="x""#)],
                "",
            )
        });
        let Occupant::AuthRequired { confirmed, status } =
            classify("127.0.0.1", basic.port, Some("k1")).unwrap()
        else {
            panic!("not auth");
        };
        assert!(!confirmed);
        assert_eq!(status, Some(401));
        assert!(basic.seen().iter().all(|h| !h.contains("authorization")));
    }

    /// A health answer without `startup.pid` is `no_pid`; pid 1 is
    /// `invalid_pid`; neither is signalled.
    #[test]
    fn reported_pids_are_checked_before_any_signal() {
        let fake = Fake::new(vec![]);
        let no_pid = serve(|_| http("200 OK", &[], r#"{"ok":true,"model":"m","startup":{}}"#));
        let occupant = classify("127.0.0.1", no_pid.port, None).unwrap();
        let result = stop_daemon("127.0.0.1", no_pid.port, None, occupant, &fake);
        assert_eq!(result["reason"], "no_pid");
        let init = serve(|_| http("200 OK", &[], &HEALTH.replace("4242", "1")));
        let occupant = classify("127.0.0.1", init.port, None).unwrap();
        let result = stop_daemon("127.0.0.1", init.port, None, occupant, &fake);
        assert_eq!(result["reason"], "invalid_pid");
        assert_eq!(result["pid"], 1);
        assert!(fake.signals().is_empty());
    }

    #[test]
    fn the_reason_table_is_pythons() {
        let lines = |result: Value, with_key: bool| {
            result_outcome(result, "127.0.0.1", 8003, with_key).lines
        };
        let fail = |reason: &str| json!({"ok": false, "reason": reason, "port": 8003, "pid": 42});
        assert_eq!(
            lines(fail("no_server"), false),
            ["No MTPLX server is listening on port 8003."]
        );
        assert_eq!(
            lines(fail("not_mtplx"), false),
            ["Port 8003 is in use, but not by an MTPLX server. Not touching it."]
        );
        assert_eq!(
            lines(fail("no_pid"), false),
            [
                "The MTPLX server on port 8003 does not report a pid; it is likely an older version. Stop it from the terminal that started it (Ctrl-C)."
            ]
        );
        assert_eq!(
            lines(fail("invalid_pid"), false),
            ["Refusing to signal pid 42 reported by port 8003: invalid process id."]
        );
        assert_eq!(
            lines(fail("pid_unverified"), false),
            [
                "Refusing to signal pid 42 reported by port 8003: local socket ownership could not be verified."
            ]
        );
        assert_eq!(
            lines(
                json!({"ok": false, "reason": "auth_required", "port": 8003, "mtplx_confirmed": false, "status": 403}),
                false
            ),
            [
                "Port 8003 returned HTTP 403 and could not be confirmed as an MTPLX server. Not touching it.",
                "If an authenticated MTPLX server runs there, retry with: mtplx-rs stop --port 8003 --api-key-file <path>",
            ]
        );
        let confirmed =
            json!({"ok": false, "reason": "auth_required", "port": 8003, "mtplx_confirmed": true});
        assert_eq!(
            lines(confirmed.clone(), true),
            [
                "Authentication failed for the MTPLX server on port 8003 (HTTP 401/403).",
                "Check --api-key-file, --api-key, or MTPLX_API_KEY.",
            ]
        );
        assert_eq!(
            lines(confirmed, false),
            [
                "The MTPLX server on port 8003 requires an API key.",
                "Pass --api-key-file <path> or --api-key <key> (or set MTPLX_API_KEY): mtplx-rs stop --port 8003 --api-key-file <path>",
            ]
        );
        assert_eq!(lines(fail("weird"), false), ["Could not stop: weird"]);
    }

    fn daemon(port: u16, model: Option<&str>, launch_id: Option<&str>) -> Daemon {
        Daemon {
            port,
            model: model.map(str::to_owned),
            launch_id: launch_id.map(str::to_owned),
            pid: Some(4242),
        }
    }

    #[test]
    fn discovery_messages_are_pythons() {
        let probed = [8091, 8003, 8000, 18083, 18085];
        let many = Candidates {
            daemons: vec![
                daemon(8003, Some("qwen"), Some("L1")),
                daemon(8091, None, None),
            ],
            auth_ports: vec![8000],
        };
        let Err(outcome) = pick_port(&many, &probed, false) else {
            panic!("picked");
        };
        assert_eq!(outcome.code, 2);
        assert_eq!(
            outcome.lines,
            [
                "Multiple MTPLX servers are running:",
                "  port 8000  ·  authenticated MTPLX server",
                "  port 8003  ·  model qwen  ·  started by the MTPLX app",
                "  port 8091  ·  model ?  ·  started by another MTPLX server",
                "Pick one with: mtplx-rs stop --port <port>",
            ]
        );
        assert_eq!(
            outcome.json,
            json!({"ok": false, "ports": [8000, 8003, 8091], "reason": "multiple_servers"})
        );

        let gated = Candidates {
            daemons: vec![],
            auth_ports: vec![8000],
        };
        let Err(outcome) = pick_port(&gated, &probed, false) else {
            panic!("picked");
        };
        assert_eq!(
            outcome.lines,
            [
                "The MTPLX server on port 8000 requires an API key.",
                "Pass --api-key-file <path> or --api-key <key> (or set MTPLX_API_KEY), e.g.: mtplx-rs stop --port 8000 --api-key-file <path>",
            ]
        );
        assert_eq!(
            outcome.json,
            json!({"mtplx_confirmed": true, "ok": false, "port": 8000, "ports": [8000], "reason": "auth_required"})
        );
        let Err(keyed) = pick_port(&gated, &probed, true) else {
            panic!("picked");
        };
        assert_eq!(
            keyed.lines[0],
            "Authentication failed for the MTPLX server on port 8000 (HTTP 401/403)."
        );

        let Err(nothing) = pick_port(&Candidates::default(), &probed, false) else {
            panic!("picked");
        };
        assert_eq!(
            nothing.lines,
            ["No running MTPLX server found on ports 8091, 8003, 8000, 18083, 18085."]
        );
        assert_eq!(nothing.code, 1);

        let one = Candidates {
            daemons: vec![daemon(8091, None, None)],
            auth_ports: vec![],
        };
        assert_eq!(pick_port(&one, &probed, false).ok(), Some(8091));
    }
}
