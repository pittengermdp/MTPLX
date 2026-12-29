//! Finding a running MTPLX server, as Python's `mtplx/daemon_client.py`
//! finds one: probe a list of ports, ask each `/health` without a key, and
//! send a key only to a server that has proved it is MTPLX.

use std::net::{IpAddr, TcpStream, ToSocketAddrs as _};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;
use reqwest::header::{HeaderMap, WWW_AUTHENTICATE};
use serde_json::Value;

use super::api_key::expand_user;
use crate::client;

/// The ports probed after the app's own: `mtplx-rs serve`'s default, the
/// launchd production port, then Python's `DAEMON_PROBE_PORTS`.
pub const PROBE_PORTS: [u16; 5] = [8091, 8003, 8000, 18083, 18085];

/// Python's `_probe_daemon_health` timeout.
const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);
/// Python's `port_is_open` timeout.
const OPEN_TIMEOUT: Duration = Duration::from_millis(200);
/// Python reads at most this much of an error or dashboard body.
const BODY_CAP: usize = 4096;

/// With `model`, any one of these makes a `/health` body MTPLX's.
const IDENTITY_KEYS: [&str; 9] = [
    "model_path",
    "profile",
    "settings",
    "scheduler",
    "backend",
    "runtime_mode",
    "execution_window",
    "mtp_depth",
    "mtplx_version",
];

fn unbracket(host: &str) -> &str {
    let clean = host.trim();
    clean
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(clean)
}

/// Whether `host` names this machine, Python's `is_loopback_host`:
/// `localhost`, the wildcard binds, a loopback address, or an IPv4-mapped
/// loopback address; brackets and surrounding blanks are ignored.
pub fn is_loopback_host(host: &str) -> bool {
    let raw = unbracket(host).to_lowercase();
    if raw.is_empty() {
        return false;
    }
    if matches!(raw.as_str(), "localhost" | "0.0.0.0" | "::") {
        return true;
    }
    match raw.parse::<IpAddr>() {
        Ok(IpAddr::V4(addr)) => addr.is_loopback(),
        Ok(IpAddr::V6(addr)) => {
            addr.is_loopback() || addr.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        Err(_) => false,
    }
}

/// The address to connect to for a bind address, Python's
/// `connect_host_for_bind`: the wildcards, `localhost` and an empty host
/// become 127.0.0.1.
fn connect_host(host: &str) -> String {
    let normalized = unbracket(host).to_lowercase();
    if matches!(normalized.as_str(), "" | "0.0.0.0" | "::" | "localhost") {
        "127.0.0.1".into()
    } else {
        host.trim().to_owned()
    }
}

/// Python's `url_host`: an IPv6 address gets brackets.
fn url_host(host: &str) -> String {
    let clean = host.trim();
    let raw = unbracket(clean);
    if raw.contains(':') && !(clean.starts_with('[') && clean.ends_with(']')) {
        format!("[{raw}]")
    } else {
        clean.to_owned()
    }
}

/// The server's base URL, Python's `local_url_for_bind`.
pub fn server_url(host: &str, port: u16) -> String {
    format!("http://{}:{port}", url_host(&connect_host(host)))
}

/// Whether a `/health` body is MTPLX's, Python's `_is_mtplx_health_payload`:
/// `ok` is `true`, and there is a `startup` object, a `jit` that is `true`
/// or an object, or `model` with one of [`IDENTITY_KEYS`].
pub fn is_mtplx_health(payload: &Value) -> bool {
    let Some(map) = payload.as_object() else {
        return false;
    };
    if map.get("ok") != Some(&Value::Bool(true)) {
        return false;
    }
    if map.get("startup").is_some_and(Value::is_object) {
        return true;
    }
    if matches!(map.get("jit"), Some(Value::Bool(true) | Value::Object(_))) {
        return true;
    }
    map.contains_key("model") && IDENTITY_KEYS.iter().any(|k| map.contains_key(*k))
}

/// Whether a `WWW-Authenticate` value is a Bearer challenge with realm
/// `mtplx`, Python's `_www_authenticate_has_mtplx_realm`. Like Python it
/// only strips the `bearer` prefix, so `Bearerrealm="mtplx"` passes too.
pub fn has_mtplx_realm(www_authenticate: &str) -> bool {
    let lowered = www_authenticate.trim().to_lowercase();
    let Some(params) = lowered.strip_prefix("bearer") else {
        return false;
    };
    let params = params.trim();
    !params.is_empty()
        && params.split(',').any(|part| {
            part.trim().split_once('=').is_some_and(|(key, value)| {
                key.trim() == "realm"
                    && value.trim().trim_matches('"').trim_matches('\'').trim() == "mtplx"
            })
        })
}

/// `str(value) if value else None` for a JSON value: null, false, zero,
/// the empty string and empty containers are falsy.
fn truthy_text(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::Null | Value::Bool(false) => None,
        Value::String(text) => (!text.is_empty()).then(|| text.clone()),
        Value::Number(n) => (n.as_f64() != Some(0.0)).then(|| n.to_string()),
        Value::Array(items) if items.is_empty() => None,
        Value::Object(map) if map.is_empty() => None,
        other => Some(other.to_string()),
    }
}

fn capped(body: &[u8]) -> &[u8] {
    &body[..body.len().min(BODY_CAP)]
}

/// Whether a 401 or 403 came from MTPLX's gate, Python's
/// `_is_mtplx_auth_challenge`: an `X-MTPLX-*` header; else a Bearer
/// challenge with realm `mtplx` (any other scheme says no); else `mtplx`
/// in the error body's message or detail. The generic `OpenAI` wording
/// third-party proxies also send does not count.
pub fn is_mtplx_auth_challenge(status: u16, headers: &HeaderMap, body: &[u8]) -> bool {
    if status != 401 && status != 403 {
        return false;
    }
    if headers
        .keys()
        .any(|name| name.as_str().starts_with("x-mtplx-"))
    {
        return true;
    }
    let www = headers
        .get(WWW_AUTHENTICATE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim();
    if !www.is_empty() {
        if !www.to_lowercase().starts_with("bearer") {
            return false;
        }
        if has_mtplx_realm(www) {
            return true;
        }
    }
    let body = capped(body);
    if body.is_empty() {
        return false;
    }
    let Ok(payload) = serde_json::from_str::<Value>(&String::from_utf8_lossy(body)) else {
        return false;
    };
    match payload.get("error") {
        Some(Value::Object(error)) => ["message", "detail"].iter().any(|field| {
            truthy_text(error.get(*field))
                .is_some_and(|text| text.trim().to_lowercase().contains("mtplx"))
        }),
        Some(Value::String(error)) => error.to_lowercase().contains("mtplx"),
        _ => false,
    }
}

/// Python's `_probe_mtplx_dashboard_identity`: `GET /dashboard` without a
/// key answers 2xx with an `X-MTPLX-*` header or `mtplx` in its first 4 KiB.
pub(crate) async fn dashboard_identity(client: &reqwest::Client, base: &str) -> bool {
    let reply = client::fetch(
        client
            .get(format!("{base}/dashboard"))
            .timeout(Duration::from_secs(1)),
    )
    .await;
    match reply.status {
        Some(status) if (200..300).contains(&status) => {
            reply
                .headers
                .keys()
                .any(|name| name.as_str().starts_with("x-mtplx-"))
                || String::from_utf8_lossy(capped(&reply.body))
                    .to_lowercase()
                    .contains("mtplx")
        }
        _ => false,
    }
}

/// A healthy MTPLX server, from its `/health` (Python's `RunningDaemon`).
#[derive(Clone, Debug)]
pub struct Daemon {
    pub port: u16,
    /// `model` when set, else `jit.loaded_model`.
    pub model: Option<String>,
    /// `startup.launch_id`, else `jit.launch_id`: set when the app started it.
    pub launch_id: Option<String>,
    /// `jit.router_pid` when a JIT router fronts the model, else
    /// `startup.pid`; integers only.
    pub pid: Option<i64>,
}

/// `section[key]`, for a section that may be absent.
fn field<'a>(section: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    section.and_then(|s| s.get(key))
}

impl Daemon {
    fn from_health(port: u16, health: &Value) -> Self {
        let startup = health.get("startup").filter(|s| s.is_object());
        let jit = health.get("jit").filter(|j| j.is_object());
        Self {
            port,
            model: truthy_text(health.get("model"))
                .or_else(|| truthy_text(field(jit, "loaded_model"))),
            launch_id: truthy_text(field(startup, "launch_id"))
                .or_else(|| truthy_text(field(jit, "launch_id"))),
            pid: field(jit, "router_pid")
                .and_then(Value::as_i64)
                .or_else(|| field(startup, "pid").and_then(Value::as_i64)),
        }
    }

    /// Who started it, Python's `owner_label`.
    pub const fn owner_label(&self) -> &'static str {
        if self.launch_id.is_some() {
            "the MTPLX app"
        } else {
            "another MTPLX server"
        }
    }
}

/// What a `/health` probe found (Python's `_HealthProbeResult`).
#[derive(Debug, Default)]
pub struct Probe {
    /// The server, when it answered with MTPLX's `/health`.
    pub daemon: Option<Daemon>,
    pub auth_required: bool,
    pub mtplx_confirmed: bool,
    /// The 401 or 403 when the server refused.
    pub auth_status: Option<u16>,
}

impl Probe {
    fn from_health(port: u16, body: &[u8]) -> Self {
        match serde_json::from_slice::<Value>(body) {
            Ok(payload) if is_mtplx_health(&payload) => Self {
                daemon: Some(Daemon::from_health(port, &payload)),
                mtplx_confirmed: true,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
}

/// Python's `_probe_daemon_health` on `base`: `/health` without a key
/// first. A 401 or 403 is MTPLX's only by [`is_mtplx_auth_challenge`] or
/// [`dashboard_identity`]; only then, and only with a key, is `/health`
/// asked again with `Authorization: Bearer`.
pub(crate) async fn probe_health(
    client: &reqwest::Client,
    base: &str,
    port: u16,
    key: Option<&str>,
) -> Probe {
    let url = format!("{base}/health");
    let first = client::fetch(client.get(&url)).await;
    let status = match first.status {
        Some(status) if (200..300).contains(&status) => {
            return Probe::from_health(port, &first.body);
        }
        Some(status @ (401 | 403)) => status,
        _ => return Probe::default(),
    };
    let confirmed = is_mtplx_auth_challenge(status, &first.headers, &first.body)
        || dashboard_identity(client, base).await;
    let Some(key) = key.filter(|_| confirmed) else {
        return Probe {
            daemon: None,
            auth_required: true,
            mtplx_confirmed: confirmed,
            auth_status: Some(status),
        };
    };
    let second = client::fetch(client.get(&url).bearer_auth(key)).await;
    match second.status {
        Some(status) if (200..300).contains(&status) => Probe::from_health(port, &second.body),
        Some(status) => {
            let refused = matches!(status, 401 | 403);
            Probe {
                daemon: None,
                auth_required: refused,
                mtplx_confirmed: true,
                auth_status: refused.then_some(status),
            }
        }
        None => Probe::default(),
    }
}

/// Whether anything accepts a TCP connection on `host:port` within 0.2 s.
pub fn port_is_open(host: &str, port: u16) -> bool {
    let host = connect_host(host);
    (unbracket(&host), port)
        .to_socket_addrs()
        .is_ok_and(|mut addrs| addrs.any(|a| TcpStream::connect_timeout(&a, OPEN_TIMEOUT).is_ok()))
}

/// The MTPLX app's settings file: `$MTPLX_APP_SETTINGS_PATH`, else
/// `~/Library/Application Support/MTPLX/settings.json`.
pub fn app_settings_path() -> PathBuf {
    std::env::var_os("MTPLX_APP_SETTINGS_PATH")
        .filter(|v| !v.is_empty())
        .map_or_else(
            || {
                expand_user(Path::new(
                    "~/Library/Application Support/MTPLX/settings.json",
                ))
            },
            |v| expand_user(Path::new(&v)),
        )
}

/// The app's persisted port from its settings file: an integer (or a
/// whole float, as Python's `_clean_int` allows; never a bool) from 1 to
/// 65535. Anything unreadable is `None`.
pub fn app_port_from(path: &Path) -> Option<u16> {
    let data: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    match data.as_object()?.get("port")? {
        Value::Number(n) => n.as_u64().map_or_else(
            || {
                n.as_f64()
                    .filter(|f| f.fract() == 0.0 && (1.0..=65535.0).contains(f))
                    .and_then(|f| f.to_string().parse().ok())
            },
            |whole| u16::try_from(whole).ok(),
        ),
        _ => None,
    }
    .filter(|port| *port > 0)
}

/// The ports to probe, Python's `default_probe_ports`: the app's port
/// first unless it is already one of [`PROBE_PORTS`].
pub fn probe_ports_with(app_port: Option<u16>) -> Vec<u16> {
    match app_port {
        Some(port) if !PROBE_PORTS.contains(&port) => {
            std::iter::once(port).chain(PROBE_PORTS).collect()
        }
        _ => PROBE_PORTS.to_vec(),
    }
}

/// [`probe_ports_with`] the app's persisted port.
pub fn probe_ports() -> Vec<u16> {
    probe_ports_with(app_port_from(&app_settings_path()))
}

/// The healthy MTPLX servers and the ports a confirmed MTPLX gate
/// refused, in probe order (Python's `_discover_live_server_candidates`).
#[derive(Debug, Default)]
pub struct Candidates {
    pub daemons: Vec<Daemon>,
    pub auth_ports: Vec<u16>,
}

impl Candidates {
    /// Every candidate port, sorted, once each.
    pub fn ports(&self) -> Vec<u16> {
        let mut ports: Vec<u16> = self
            .daemons
            .iter()
            .map(|d| d.port)
            .chain(self.auth_ports.iter().copied())
            .collect();
        ports.sort_unstable();
        ports.dedup();
        ports
    }

    /// The first healthy server's port, else the first gated port.
    pub fn first_port(&self) -> Option<u16> {
        self.daemons
            .first()
            .map(|d| d.port)
            .or_else(|| self.auth_ports.first().copied())
    }
}

/// Probes `ports` on `host` in order.
pub fn candidates(host: &str, key: Option<&str>, ports: &[u16]) -> Result<Candidates> {
    let http = client::http_client(PROBE_TIMEOUT)?;
    let runtime = client::runtime()?;
    let mut found = Candidates::default();
    for &port in ports {
        if !port_is_open(host, port) {
            continue;
        }
        let probe = runtime.block_on(probe_health(&http, &server_url(host, port), port, key));
        if let Some(daemon) = probe.daemon {
            found.daemons.push(daemon);
        } else if probe.auth_required && probe.mtplx_confirmed {
            found.auth_ports.push(port);
        }
    }
    Ok(found)
}

/// The port of the server a command talks to when no port was given
/// (Python's `_discover_live_server`): the first healthy server's, else the
/// first confirmed gated port, else the first probe port.
pub fn find(host: &str, key: Option<&str>) -> Result<u16> {
    let ports = probe_ports();
    Ok(candidates(host, key, &ports)?
        .first_port()
        .or_else(|| ports.first().copied())
        .unwrap_or(PROBE_PORTS[0]))
}

#[cfg(test)]
mod tests {
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
    use serde_json::json;

    use super::{
        app_port_from, candidates, has_mtplx_realm, is_loopback_host, is_mtplx_auth_challenge,
        is_mtplx_health, probe_ports_with, server_url,
    };
    use crate::cli_support::test_server::{HEALTH, closed_port, http, serve};

    /// Python's `is_loopback_host` on the same hosts (measured).
    #[test]
    fn loopback_hosts_match_python() {
        let cases = [
            ("127.0.0.1", true),
            ("127.8.9.1", true),
            ("localhost", true),
            ("LOCALHOST", true),
            ("0.0.0.0", true),
            ("::", true),
            ("::1", true),
            ("[::1]", true),
            ("[::]", true),
            ("::ffff:127.0.0.1", true),
            ("::ffff:10.0.0.1", false),
            ("10.0.0.1", false),
            ("example.com", false),
            ("", false),
            (" 127.0.0.1 ", true),
            ("[127.0.0.1]", true),
            ("0:0:0:0:0:0:0:1", true),
            ("localhost.", false),
            ("127.1", false),
        ];
        for (host, want) in cases {
            assert_eq!(is_loopback_host(host), want, "{host:?}");
        }
    }

    /// Python's `local_url_for_bind(host, 8091)` (measured).
    #[test]
    fn server_urls_match_python() {
        let cases = [
            ("127.0.0.1", "http://127.0.0.1:8091"),
            ("0.0.0.0", "http://127.0.0.1:8091"),
            ("::", "http://127.0.0.1:8091"),
            ("localhost", "http://127.0.0.1:8091"),
            ("::1", "http://[::1]:8091"),
            ("[::1]", "http://[::1]:8091"),
            ("", "http://127.0.0.1:8091"),
            ("example.com", "http://example.com:8091"),
            ("LOCALHOST", "http://127.0.0.1:8091"),
            (" fe80::1 ", "http://[fe80::1]:8091"),
        ];
        for (host, want) in cases {
            assert_eq!(server_url(host, 8091), want, "{host:?}");
        }
    }

    /// Python's `_www_authenticate_has_mtplx_realm` (measured).
    #[test]
    fn realms_match_python() {
        let cases = [
            (r#"Bearer realm="mtplx""#, true),
            ("bearer realm=mtplx", true),
            (r#"Bearer realm="other""#, false),
            ("Bearer", false),
            ("Bearer ", false),
            (r#"Basic realm="mtplx""#, false),
            (r#"Bearer error="x", realm="mtplx""#, true),
            ("Bearer realm='mtplx'", true),
            (r#"Bearer  REALM = " MTPLX ""#, true),
            (r#"Bearerrealm="mtplx""#, true),
            (r#"Bearer realm="mtplx2""#, false),
        ];
        for (value, want) in cases {
            assert_eq!(has_mtplx_realm(value), want, "{value:?}");
        }
    }

    /// Python's `_is_mtplx_health_payload` (measured).
    #[test]
    fn health_identity_matches_python() {
        let cases = [
            (json!({"ok": true, "startup": {}}), true),
            (json!({"ok": true, "startup": null}), false),
            (json!({"ok": true, "jit": true}), true),
            (json!({"ok": true, "jit": {}}), true),
            (json!({"ok": true, "jit": 1}), false),
            (json!({"ok": true, "model": "m", "profile": null}), true),
            (json!({"ok": true, "model": "m"}), false),
            (json!({"ok": true, "profile": "p"}), false),
            (json!({"ok": 1, "startup": {}}), false),
            (json!({"ok": false, "startup": {}}), false),
            (json!([]), false),
            (
                json!({"ok": true, "model": null, "mtplx_version": "x"}),
                true,
            ),
        ];
        for (payload, want) in cases {
            assert_eq!(is_mtplx_health(&payload), want, "{payload}");
        }
    }

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        pairs
            .iter()
            .map(|(k, v)| {
                (
                    HeaderName::from_bytes(k.as_bytes()).unwrap(),
                    HeaderValue::from_static(v),
                )
            })
            .collect()
    }

    /// Python's `_is_mtplx_auth_challenge` (measured).
    #[test]
    fn auth_challenges_match_python() {
        type Case = (
            u16,
            &'static [(&'static str, &'static str)],
            &'static str,
            bool,
        );
        let cases: [Case; 12] = [
            (401, &[("X-MTPLX-Server", "1")], "", true),
            (403, &[("x-mtplx-whatever", "1")], "", true),
            (
                401,
                &[
                    ("WWW-Authenticate", r#"Basic realm="mtplx""#),
                    ("X-MTPLX-Server", "1"),
                ],
                "",
                true,
            ),
            (
                401,
                &[("WWW-Authenticate", r#"Basic realm="mtplx""#)],
                r#"{"error":{"message":"mtplx"}}"#,
                false,
            ),
            (
                401,
                &[("WWW-Authenticate", r#"Bearer realm="mtplx""#)],
                "",
                true,
            ),
            (
                401,
                &[("WWW-Authenticate", r#"Bearer realm="api""#)],
                r#"{"error":{"message":"MTPLX key"}}"#,
                true,
            ),
            (
                401,
                &[],
                r#"{"error":{"message":"missing or invalid API key","type":"authentication_error"}}"#,
                false,
            ),
            (401, &[], r#"{"error":"mtplx says no"}"#, true),
            (401, &[], r#"{"error":{"detail":"from MTPLX"}}"#, true),
            (500, &[("X-MTPLX-Server", "1")], "", false),
            (401, &[], "not json", false),
            (401, &[], r#"["mtplx"]"#, false),
        ];
        for (status, pairs, body, want) in cases {
            assert_eq!(
                is_mtplx_auth_challenge(status, &headers(pairs), body.as_bytes()),
                want,
                "{status} {pairs:?} {body}"
            );
        }
    }

    #[test]
    fn the_app_port_goes_first_unless_already_listed() {
        assert_eq!(
            probe_ports_with(Some(9000)),
            [9000, 8091, 8003, 8000, 18083, 18085]
        );
        assert_eq!(
            probe_ports_with(Some(8000)),
            [8091, 8003, 8000, 18083, 18085]
        );
        assert_eq!(
            probe_ports_with(None),
            [8091, 8003, 8000, 18083, 18085]
        );

        let dir = std::env::temp_dir().join(format!("mtplx-app-port-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("settings.json");
        let port_of = |text: &str| {
            std::fs::write(&file, text).unwrap();
            app_port_from(&file)
        };
        assert_eq!(port_of(r#"{"port": 9000, "model": "x"}"#), Some(9000));
        assert_eq!(port_of(r#"{"port": 9000.0}"#), Some(9000));
        assert_eq!(port_of(r#"{"port": 9000.5}"#), None);
        assert_eq!(port_of(r#"{"port": true}"#), None);
        assert_eq!(port_of(r#"{"port": "9000"}"#), None);
        assert_eq!(port_of(r#"{"port": 0}"#), None);
        assert_eq!(port_of(r#"{"port": 70000}"#), None);
        assert_eq!(port_of("[9000]"), None);
        assert_eq!(port_of("not json"), None);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(app_port_from(&dir.join("settings.json")), None);
    }

    fn gated(key: &'static str) -> crate::cli_support::test_server::Fake {
        serve(move |head| {
            if head.contains(&format!("authorization: bearer {key}")) {
                http("200 OK", &[("Content-Type", "application/json")], HEALTH)
            } else {
                http(
                    "401 Unauthorized",
                    &[
                        ("WWW-Authenticate", r#"Bearer realm="mtplx""#),
                        ("X-MTPLX-Server", "1"),
                    ],
                    r#"{"error":{"message":"missing or invalid API key","type":"authentication_error"}}"#,
                )
            }
        })
    }

    #[test]
    fn discovery_finds_healthy_and_gated_servers_in_probe_order() {
        let healthy = serve(|_| http("200 OK", &[], HEALTH));
        let gate = gated("k1");
        let closed = closed_port();
        let found = candidates("127.0.0.1", None, &[closed, gate.port, healthy.port]).unwrap();
        assert_eq!(found.daemons.len(), 1);
        let daemon = &found.daemons[0];
        assert_eq!(daemon.port, healthy.port);
        assert_eq!(daemon.pid, Some(4242));
        assert_eq!(daemon.model.as_deref(), Some("qwen4-test"));
        assert_eq!(daemon.owner_label(), "another MTPLX server");
        assert_eq!(found.auth_ports, [gate.port]);
        assert_eq!(found.first_port(), Some(healthy.port));
        let mut both = [gate.port, healthy.port];
        both.sort_unstable();
        assert_eq!(found.ports(), both);
    }

    #[test]
    fn a_gated_server_gets_the_key_only_after_it_proves_itself() {
        let gate = gated("k1");
        let found = candidates("127.0.0.1", Some("k1"), &[gate.port]).unwrap();
        assert_eq!(found.daemons.len(), 1, "the key opened it");
        let seen = gate.seen();
        assert_eq!(seen.len(), 2, "{seen:?}");
        assert!(!seen[0].contains("authorization"), "first probe is keyless");
        assert!(seen[1].contains("authorization: bearer k1"));

        let wrong = candidates("127.0.0.1", Some("nope"), &[gate.port]).unwrap();
        assert!(wrong.daemons.is_empty());
        assert_eq!(wrong.auth_ports, [gate.port]);
    }

    #[test]
    fn a_foreign_gate_never_sees_the_key() {
        let foreign = serve(|_| {
            http(
                "401 Unauthorized",
                &[("WWW-Authenticate", r#"Basic realm="router""#)],
                "",
            )
        });
        let found = candidates("127.0.0.1", Some("k1"), &[foreign.port]).unwrap();
        assert!(found.daemons.is_empty());
        assert!(found.auth_ports.is_empty(), "not confirmed as MTPLX");
        let seen = foreign.seen();
        assert!(!seen.is_empty());
        assert!(
            seen.iter()
                .all(|h| !h.contains("authorization") && !h.contains("x-api-key")),
            "{seen:?}"
        );
    }

    #[test]
    fn a_foreign_server_is_not_a_daemon() {
        let foreign = serve(|_| http("200 OK", &[], r#"{"ok":true,"status":"up"}"#));
        let found = candidates("127.0.0.1", None, &[foreign.port]).unwrap();
        assert!(found.daemons.is_empty() && found.auth_ports.is_empty());
    }
}
