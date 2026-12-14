//! The `ThermalForge` daemon socket client: the port of `mtplx/thermal.py`'s
//! `_is_v2_socket_inode_valid`, `_build_framed_request`,
//! `_daemon_socket_send_legacy`, `_daemon_socket_send_framed`,
//! `_daemon_socket_send`, `_parse_thermalforge_version`,
//! `_prefer_non_sudo_thermalforge_cli` and `_detect_v2_daemon_socket`.
//!
//! `ThermalForge` v0.2+ runs a root daemon that controls the fans without
//! `sudo`. Its socket speaks a framed protocol: a 4-byte big-endian length,
//! then a compact JSON body, each way. v0.1 daemons spoke one newline-ended
//! command and answered one text line. The socket's inode is checked first,
//! so a file a user created can never pose as the root daemon.
//!
//! Any I/O failure (connect, write, read, timeout) gives `None`, as Python's
//! `except OSError: return None` does, and the caller falls back to the CLI.

use std::io::{Read as _, Write as _};
use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde_json::{Map, Value, json};

use crate::{Config, DEFAULT_DAEMON_SOCKET, LEGACY_DAEMON_SOCKET, py_str, py_truthy};

/// The command label a socket result records in place of a program path.
pub const DAEMON_COMMAND_LABEL: &str = "<thermalforge-daemon-socket>";

/// The framed protocol's version, `v` in every request.
pub const PROTOCOL_VERSION: u64 = 1;

/// The longest request body the client sends.
pub const MAX_REQUEST_BYTES: usize = 4096;

/// The longest response body the client reads.
pub const MAX_RESPONSE_BYTES: u32 = 65_536;

/// The verbs that ask for no fan hold.
const NON_HOLD_VERBS: [&str; 5] = ["auto", "status", "state", "heartbeat", "version"];

static VERSION_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"v?(\d+)\.(\d+)(?:\.(\d+))?").ok());

/// Whether `path` is a socket inode that may be the daemon: not a symlink or
/// a regular file, and owned by root when it is one of the two production
/// paths (a test's temporary socket needs no particular owner).
#[must_use]
pub fn socket_inode_valid(path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.file_type().is_socket() {
        return false;
    }
    let production =
        path == Path::new(DEFAULT_DAEMON_SOCKET) || path == Path::new(LEGACY_DAEMON_SOCKET);
    !production || meta.uid() == 0
}

/// Python's `int(float(text))`: the number truncated toward zero, `None`
/// when it does not parse or is not finite.
fn int_of_float(text: &str) -> Option<i64> {
    let value: f64 = text.parse().ok()?;
    if !value.is_finite() {
        return None;
    }
    let truncated = value.trunc();
    // `as` saturates; a fan rpm is far inside i64.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value is already truncated and finite"
    )]
    let rpm = truncated as i64;
    Some(rpm)
}

/// The framed request a command string asks for (`_build_framed_request`):
/// hold verbs (`max`, `set`, `setfan`) are `oneshot`, so the daemon records
/// an unsupervised hold instead of arming its heartbeat watchdog; the other
/// verbs are not. A trailing `oneshot` word is dropped. `None` for a command
/// the protocol has no frame for.
#[must_use]
pub fn build_framed_request(command: &str) -> Option<Value> {
    let parts: Vec<&str> = command.split_whitespace().collect();
    let (first, rest) = parts.split_first()?;
    let verb = first.to_lowercase();
    let mut args = rest.to_vec();
    if args
        .last()
        .is_some_and(|last| last.eq_ignore_ascii_case("oneshot"))
    {
        args.pop();
    }
    match (verb.as_str(), args.as_slice()) {
        ("max", []) => Some(json!({"v": PROTOCOL_VERSION, "verb": "max", "oneshot": true})),
        ("set", [rpm]) => {
            let rpm = int_of_float(rpm)?;
            Some(json!({"v": PROTOCOL_VERSION, "verb": "set", "rpm": rpm, "oneshot": true}))
        }
        ("setfan", [fan, rpm]) => {
            let fan: i64 = fan.parse().ok()?;
            let rpm = int_of_float(rpm)?;
            Some(json!({
                "v": PROTOCOL_VERSION,
                "verb": "setfan",
                "fan": fan,
                "rpm": rpm,
                "oneshot": true,
            }))
        }
        (verb, []) if NON_HOLD_VERBS.contains(&verb) => {
            Some(json!({"v": PROTOCOL_VERSION, "verb": verb, "oneshot": false}))
        }
        _ => None,
    }
}

/// A connected stream with both timeouts set.
fn connect(socket_path: &Path, timeout: Duration) -> Option<UnixStream> {
    let stream = UnixStream::connect(socket_path).ok()?;
    stream.set_read_timeout(Some(timeout)).ok()?;
    stream.set_write_timeout(Some(timeout)).ok()?;
    Some(stream)
}

/// The result fields both protocols share.
fn result(
    ok: bool,
    response: String,
    command: &str,
    protocol: &str,
    socket_path: &Path,
) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("ok".into(), Value::Bool(ok));
    map.insert("response".into(), Value::String(response));
    map.insert("command".into(), json!([DAEMON_COMMAND_LABEL, command]));
    map.insert("protocol".into(), Value::String(protocol.to_owned()));
    map.insert(
        "socket_path".into(),
        Value::String(socket_path.to_string_lossy().into_owned()),
    );
    map
}

/// One command to a v0.1 daemon (`_daemon_socket_send_legacy`): the command
/// and a newline out, one read of up to 8192 bytes back. `ok` when the
/// trimmed answer is not empty and does not start with `error`.
#[must_use]
pub fn send_legacy(
    config: &Config,
    socket_path: &Path,
    command: &str,
    timeout: Duration,
) -> Option<Value> {
    if config.forbid_live || !socket_inode_valid(socket_path) {
        return None;
    }
    let mut stream = connect(socket_path, timeout)?;
    stream.write_all(format!("{command}\n").as_bytes()).ok()?;
    let mut buffer = vec![0u8; 8192];
    let read = stream.read(&mut buffer).ok()?;
    let response = String::from_utf8_lossy(&buffer[..read]).trim().to_owned();
    let ok = !response.is_empty() && !response.to_lowercase().starts_with("error");
    Some(Value::Object(result(
        ok,
        response,
        command,
        "legacy",
        socket_path,
    )))
}

/// The answer text of a framed payload: the status JSON, the version, `ok
/// (<note>)` or `ok` when it is `ok`; else `error: <message or error>`.
fn framed_response_text(payload: &Map<String, Value>, ok: bool) -> String {
    let present = |key: &str| payload.get(key).filter(|value| !value.is_null());
    if ok {
        if let Some(status) = present("statusJSON") {
            return py_str(status);
        }
        if let Some(version) = present("version") {
            return py_str(version);
        }
        if let Some(note) = payload.get("note").filter(|note| py_truthy(note)) {
            return format!("ok ({})", py_str(note));
        }
        return "ok".to_owned();
    }
    let detail = ["message", "error"]
        .iter()
        .find_map(|key| payload.get(*key).filter(|value| py_truthy(value)))
        .map_or_else(|| "daemon error".to_owned(), py_str);
    format!("error: {detail}")
}

/// One framed request to a v0.2+ daemon (`_daemon_socket_send_framed`). A
/// header that is no valid length but starts with printable ASCII is a
/// pre-v0.2 daemon answering in text: the command goes again as a legacy
/// line, unless it is `max` (a v0.1 `max` is a supervised hold that reverts).
#[must_use]
pub fn send_framed(
    config: &Config,
    socket_path: &Path,
    command: &str,
    timeout: Duration,
) -> Option<Value> {
    if config.forbid_live || !socket_inode_valid(socket_path) {
        return None;
    }
    let request = build_framed_request(command)?;
    let body = serde_json::to_vec(&request).ok()?;
    if body.len() > MAX_REQUEST_BYTES {
        return None;
    }
    let length = u32::try_from(body.len()).ok()?;
    let mut frame = length.to_be_bytes().to_vec();
    frame.extend_from_slice(&body);
    let raw_body = {
        let mut stream = connect(socket_path, timeout)?;
        stream.write_all(&frame).ok()?;
        let mut header = [0u8; 4];
        stream.read_exact(&mut header).ok()?;
        let length = u32::from_be_bytes(header);
        if length == 0 || length > MAX_RESPONSE_BYTES {
            drop(stream);
            if (0x20..=0x7E).contains(&header[0]) && request["verb"] != "max" {
                return send_legacy(config, socket_path, command, timeout);
            }
            return None;
        }
        let mut raw = vec![0u8; usize::try_from(length).ok()?];
        stream.read_exact(&mut raw).ok()?;
        raw
    };
    let Ok(Value::Object(payload)) = serde_json::from_str(&String::from_utf8_lossy(&raw_body))
    else {
        return None;
    };
    let ok = payload.get("ok") == Some(&Value::Bool(true));
    let response = framed_response_text(&payload, ok);
    let mut map = result(ok, response, command, "framed_v1", socket_path);
    map.insert("payload".into(), Value::Object(payload));
    Some(Value::Object(map))
}

/// One command to whichever daemon answers (`_daemon_socket_send`): the
/// framed socket first, then the legacy one, which gets no plain `max` (a
/// v0.1 daemon holds it only while heartbeats arrive) unless the command
/// says `oneshot`. `None` when neither answers.
#[must_use]
pub fn send(config: &Config, command: &str, timeout: Duration) -> Option<Value> {
    if config.forbid_live {
        return None;
    }
    if let Some(framed) = send_framed(config, &config.daemon_socket, command, timeout) {
        return Some(framed);
    }
    if config.legacy_daemon_socket != config.daemon_socket {
        let lowered = command.to_lowercase();
        let parts: Vec<&str> = lowered.split_whitespace().collect();
        if let Some((first, rest)) = parts.split_first()
            && (*first != "max" || rest.contains(&"oneshot"))
        {
            return send_legacy(config, &config.legacy_daemon_socket, command, timeout);
        }
    }
    None
}

/// The `(major, minor, patch)` a detected tool reports
/// (`_parse_thermalforge_version`): from its `version` probe's `stdout` when
/// that probe is `ok`, or from a `version` string. The patch defaults to 0.
#[must_use]
pub fn parse_version(tool: &Value) -> Option<(u64, u64, u64)> {
    let tool = tool.as_object()?;
    let text = match tool.get("version") {
        Some(Value::Object(version)) => {
            if !version.get("ok").is_some_and(py_truthy) {
                return None;
            }
            version
                .get("stdout")
                .filter(|stdout| py_truthy(stdout))
                .map(py_str)
                .unwrap_or_default()
        }
        Some(Value::String(text)) => text.clone(),
        _ => String::new(),
    };
    let captures = VERSION_RE.as_ref()?.captures(&text)?;
    let group = |index: usize| -> Option<u64> {
        captures
            .get(index)
            .map_or(Some(0), |found| found.as_str().parse().ok())
    };
    Some((group(1)?, group(2)?, group(3)?))
}

/// Whether plain `thermalforge` reaches a privileged daemon, so `sudo` need
/// not go first (`_prefer_non_sudo_thermalforge_cli`): the v0.2+ socket
/// exists, or the legacy one does and the tool is v0.1.5 or later.
#[must_use]
pub fn prefer_non_sudo_cli(config: &Config, tool: &Value) -> bool {
    if config.daemon_socket.exists() {
        return true;
    }
    config.legacy_daemon_socket.exists() && parse_version(tool).is_some_and(|v| v >= (0, 1, 5))
}

/// A live v0.2+ daemon that answers the framed protocol, as a detection
/// result (`_detect_v2_daemon_socket`): it supports unsupervised `max` holds
/// even with no CLI on `PATH`. A legacy socket never qualifies on its own.
#[must_use]
pub fn detect_v2_daemon_socket(config: &Config, timeout: Duration) -> Option<Value> {
    if std::fs::symlink_metadata(&config.daemon_socket).is_ok()
        && !socket_inode_valid(&config.daemon_socket)
    {
        return None;
    }
    let framed_ok = |probe: &Value| probe["protocol"] == "framed_v1" && py_truthy(&probe["ok"]);
    let (probe, version_text) = match send(config, "version", timeout) {
        Some(probe) if framed_ok(&probe) => {
            let text = Some(&probe["response"])
                .filter(|response| py_truthy(response))
                .map_or_else(|| "0.2+".to_owned(), py_str);
            (probe, text)
        }
        _ => {
            let probe = send(config, "status", timeout).filter(|probe| framed_ok(probe))?;
            let text = probe["payload"]
                .get("version")
                .filter(|version| py_truthy(version))
                .map_or_else(|| "0.2+".to_owned(), py_str);
            (probe, text)
        }
    };
    let socket_path = Some(&probe["socket_path"])
        .filter(|path| py_truthy(path))
        .cloned()
        .unwrap_or_else(|| Value::String(config.daemon_socket.to_string_lossy().into_owned()));
    let command = Some(&probe["command"])
        .filter(|command| py_truthy(command))
        .cloned()
        .unwrap_or_else(|| json!([DAEMON_COMMAND_LABEL, "version"]));
    Some(json!({
        "kind": "thermalforge",
        "path": null,
        "transport": "daemon_socket",
        "socket_path": socket_path,
        "protocol": "framed_v1",
        "supports_max_hold": true,
        "version": {
            "ok": true,
            "command": command,
            "returncode": 0,
            "stdout": version_text,
            "stderr": "",
        },
    }))
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixListener;
    use std::sync::{Arc, Mutex, PoisonError};
    use std::thread::JoinHandle;

    use super::*;

    const TIMEOUT: Duration = Duration::from_secs(2);

    /// What the fake daemon answers one connection with.
    enum Reply {
        /// A length-prefixed compact JSON body.
        Framed(Value),
        /// Bytes as they are.
        Raw(&'static [u8]),
    }

    /// A daemon on a temporary socket that answers `replies` in order, one
    /// connection each, and keeps every request's bytes.
    struct FakeDaemon {
        requests: Arc<Mutex<Vec<Vec<u8>>>>,
        thread: Option<JoinHandle<()>>,
    }

    impl FakeDaemon {
        fn start(path: &Path, replies: Vec<Reply>) -> Self {
            let listener = UnixListener::bind(path).expect("bind the fake daemon");
            let requests = Arc::new(Mutex::new(Vec::new()));
            let seen = Arc::clone(&requests);
            let thread = std::thread::spawn(move || {
                for reply in replies {
                    let Ok((mut stream, _)) = listener.accept() else {
                        return;
                    };
                    stream
                        .set_read_timeout(Some(Duration::from_millis(300)))
                        .expect("a read timeout");
                    let mut request = vec![0u8; 8192];
                    let read = stream.read(&mut request).unwrap_or(0);
                    request.truncate(read);
                    seen.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(request);
                    let bytes = match reply {
                        Reply::Framed(body) => {
                            let body = serde_json::to_vec(&body).expect("a JSON body");
                            let mut bytes = u32::try_from(body.len())
                                .expect("a short body")
                                .to_be_bytes()
                                .to_vec();
                            bytes.extend_from_slice(&body);
                            bytes
                        }
                        Reply::Raw(bytes) => bytes.to_vec(),
                    };
                    let _ = stream.write_all(&bytes);
                }
            });
            Self {
                requests,
                thread: Some(thread),
            }
        }

        /// The requests received, once every reply has gone out.
        fn finish(mut self) -> Vec<Vec<u8>> {
            if let Some(thread) = self.thread.take() {
                thread.join().expect("the fake daemon thread");
            }
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }

        /// The requests received so far.
        fn seen(&self) -> Vec<Vec<u8>> {
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }
    }

    /// A config whose two sockets live in `dir`, with `env` as its
    /// environment.
    fn config_in(dir: &Path, env: &[(&str, &str)]) -> Config {
        let map: std::collections::HashMap<String, String> = env
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect();
        let mut config = Config::from_lookup(|key| map.get(key).cloned());
        config.daemon_socket = dir.join("daemon.sock");
        config.legacy_daemon_socket = dir.join("legacy.sock");
        config
    }

    fn framed_bytes(text: &str) -> Vec<u8> {
        let mut bytes = u32::try_from(text.len())
            .expect("a short body")
            .to_be_bytes()
            .to_vec();
        bytes.extend_from_slice(text.as_bytes());
        bytes
    }

    fn compact(value: Option<Value>) -> Option<String> {
        value.map(|value| value.to_string())
    }

    #[test]
    fn framed_requests_follow_python() {
        let cases: [(&str, Option<&str>); 12] = [
            ("", None),
            ("max", Some(r#"{"v":1,"verb":"max","oneshot":true}"#)),
            (
                "MAX oneshot",
                Some(r#"{"v":1,"verb":"max","oneshot":true}"#),
            ),
            ("max 1", None),
            (
                "set 3000.9",
                Some(r#"{"v":1,"verb":"set","rpm":3000,"oneshot":true}"#),
            ),
            (
                "set -3000.9",
                Some(r#"{"v":1,"verb":"set","rpm":-3000,"oneshot":true}"#),
            ),
            ("set x", None),
            (
                "setfan 1 2500",
                Some(r#"{"v":1,"verb":"setfan","fan":1,"rpm":2500,"oneshot":true}"#),
            ),
            ("setfan a 2500", None),
            ("status", Some(r#"{"v":1,"verb":"status","oneshot":false}"#)),
            ("status x", None),
            ("bogus", None),
        ];
        for (command, expected) in cases {
            assert_eq!(
                compact(build_framed_request(command)).as_deref(),
                expected,
                "{command:?}"
            );
        }
    }

    #[test]
    fn framed_answers_become_python_response_texts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[]);
        let daemon = FakeDaemon::start(
            &config.daemon_socket,
            vec![
                Reply::Framed(json!({"ok": true, "version": "0.2.1"})),
                Reply::Framed(json!({"ok": true, "note": "held"})),
                Reply::Framed(json!({"ok": false, "error": "denied"})),
                Reply::Framed(json!({"ok": true, "statusJSON": "{}"})),
                Reply::Framed(json!({"ok": 1, "message": ""})),
            ],
        );
        let send_one = |command| send_framed(&config, &config.daemon_socket, command, TIMEOUT);
        let version = send_one("version").expect("a framed answer");
        assert_eq!(version["response"], "0.2.1");
        assert_eq!(version["ok"], true);
        assert_eq!(version["protocol"], "framed_v1");
        assert_eq!(version["command"], json!([DAEMON_COMMAND_LABEL, "version"]));
        assert_eq!(version["payload"], json!({"ok": true, "version": "0.2.1"}));
        assert_eq!(
            version["socket_path"],
            config.daemon_socket.to_string_lossy().as_ref()
        );
        assert_eq!(send_one("max").expect("held")["response"], "ok (held)");
        let denied = send_one("auto").expect("denied");
        assert_eq!(
            (denied["ok"].clone(), denied["response"].clone()),
            (json!(false), json!("error: denied"))
        );
        assert_eq!(send_one("status").expect("status")["response"], "{}");
        // Only the JSON `true` is ok.
        let one = send_one("state").expect("a non-boolean ok");
        assert_eq!(
            (one["ok"].clone(), one["response"].clone()),
            (json!(false), json!("error: daemon error"))
        );
        let requests = daemon.finish();
        assert_eq!(
            requests[0],
            framed_bytes(r#"{"v":1,"verb":"version","oneshot":false}"#)
        );
        assert_eq!(
            requests[1],
            framed_bytes(r#"{"v":1,"verb":"max","oneshot":true}"#)
        );
    }

    #[test]
    fn forbid_live_sends_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[("MTPLX_THERMALFORGE_FORBID_LIVE", "1")]);
        let daemon = FakeDaemon::start(&config.daemon_socket, Vec::new());
        assert_eq!(send(&config, "status", TIMEOUT), None);
        assert!(daemon.seen().is_empty());
    }

    #[test]
    fn a_regular_file_is_no_daemon() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[]);
        std::fs::write(&config.daemon_socket, b"").expect("a regular file");
        assert!(!socket_inode_valid(&config.daemon_socket));
        assert_eq!(
            send_framed(&config, &config.daemon_socket, "status", TIMEOUT),
            None
        );
        assert_eq!(detect_v2_daemon_socket(&config, TIMEOUT), None);
    }

    #[test]
    fn the_legacy_socket_gets_no_plain_max() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[]);
        let daemon = FakeDaemon::start(
            &config.legacy_daemon_socket,
            vec![Reply::Raw(b"OK\n"), Reply::Raw(b"OK\n")],
        );
        let status = send(&config, "status", TIMEOUT).expect("a legacy answer");
        assert_eq!(status["protocol"], "legacy");
        assert_eq!(status["ok"], true);
        assert_eq!(status["response"], "OK");
        assert_eq!(send(&config, "max", TIMEOUT), None);
        let oneshot = send(&config, "max oneshot", TIMEOUT).expect("an explicit oneshot");
        assert_eq!(
            oneshot["command"],
            json!([DAEMON_COMMAND_LABEL, "max oneshot"])
        );
        let requests = daemon.finish();
        assert_eq!(
            requests,
            vec![b"status\n".to_vec(), b"max oneshot\n".to_vec()]
        );
    }

    #[test]
    fn a_text_answer_on_the_framed_socket_falls_back_to_legacy() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[]);
        let daemon = FakeDaemon::start(
            &config.daemon_socket,
            vec![Reply::Raw(b"OK fine\n"), Reply::Raw(b"OK\n")],
        );
        let answer =
            send_framed(&config, &config.daemon_socket, "status", TIMEOUT).expect("a fallback");
        assert_eq!(answer["protocol"], "legacy");
        assert_eq!(answer["response"], "OK");
        let requests = daemon.finish();
        assert_eq!(requests[1], b"status\n".to_vec());
    }

    #[test]
    fn versions_parse_as_python() {
        let cases = [
            (
                json!({"version": {"ok": true, "stdout": "0.1.0"}}),
                Some((0, 1, 0)),
            ),
            (json!({"version": "v0.2"}), Some((0, 2, 0))),
            (
                json!({"version": {"ok": true, "stdout": "thermalforge 1.10.3 (abc)"}}),
                Some((1, 10, 3)),
            ),
            (json!({"version": {"ok": false, "stdout": "0.1.0"}}), None),
            (json!({"version": 3}), None),
            (json!("0.1.0"), None),
        ];
        for (tool, expected) in cases {
            assert_eq!(parse_version(&tool), expected, "{tool}");
        }
    }

    #[test]
    fn the_cli_skips_sudo_only_with_a_daemon() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[]);
        let old = json!({"version": "0.1.4"});
        let new = json!({"version": "0.1.5"});
        assert!(!prefer_non_sudo_cli(&config, &new));
        std::fs::write(&config.legacy_daemon_socket, b"").expect("a legacy path");
        assert!(!prefer_non_sudo_cli(&config, &old));
        assert!(prefer_non_sudo_cli(&config, &new));
        std::fs::write(&config.daemon_socket, b"").expect("a daemon path");
        assert!(prefer_non_sudo_cli(&config, &old));
    }

    fn detection(socket: &Path, stdout: &str, verb: &str) -> Value {
        json!({
            "kind": "thermalforge",
            "path": null,
            "transport": "daemon_socket",
            "socket_path": socket.to_string_lossy(),
            "protocol": "framed_v1",
            "supports_max_hold": true,
            "version": {
                "ok": true,
                "command": [DAEMON_COMMAND_LABEL, verb],
                "returncode": 0,
                "stdout": stdout,
                "stderr": "",
            },
        })
    }

    #[test]
    fn a_framed_daemon_is_detected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[]);
        let daemon = FakeDaemon::start(
            &config.daemon_socket,
            vec![Reply::Framed(json!({"ok": true, "version": "0.2.1"}))],
        );
        let found = detect_v2_daemon_socket(&config, TIMEOUT).expect("a daemon");
        assert_eq!(found, detection(&config.daemon_socket, "0.2.1", "version"));
        // Key order is Python's.
        let keys: Vec<&String> = found.as_object().expect("an object").keys().collect();
        assert_eq!(
            keys,
            [
                "kind",
                "path",
                "transport",
                "socket_path",
                "protocol",
                "supports_max_hold",
                "version"
            ]
        );
        daemon.finish();
    }

    #[test]
    fn a_daemon_without_version_is_detected_by_status() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[]);
        let daemon = FakeDaemon::start(
            &config.daemon_socket,
            vec![
                Reply::Framed(json!({"ok": false})),
                Reply::Framed(json!({"ok": true, "version": "0.2.3"})),
            ],
        );
        let found = detect_v2_daemon_socket(&config, TIMEOUT).expect("a daemon");
        assert_eq!(found, detection(&config.daemon_socket, "0.2.3", "status"));
        daemon.finish();
    }

    #[test]
    fn no_daemon_is_detected_without_a_socket() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_in(dir.path(), &[]);
        assert_eq!(detect_v2_daemon_socket(&config, TIMEOUT), None);
    }
}
