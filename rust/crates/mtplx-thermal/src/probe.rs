//! The live-control guard and the subprocess probe runner: Python's
//! `_is_thermalforge_or_sudo_command`, `_forbidden_receipt` and `_run_probe`.
//!
//! [`run_probe`] never reads the process environment: the guard comes from
//! [`Config::forbid_live`] and program lookup from [`Config::which`], so a
//! test's search path decides which program runs. The command recorded in a
//! result stays exactly what the caller passed.

use std::io::{ErrorKind, Read};
use std::os::unix::process::ExitStatusExt as _;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Map, Number, Value};

use crate::Config;

/// The environment guard that refuses live fan control, as Python's
/// `THERMALFORGE_FORBID_LIVE_ENV`.
pub const FORBID_LIVE_ENV: &str = "MTPLX_THERMALFORGE_FORBID_LIVE";

/// The file name of `token` — the text after the last `/` — trimmed and
/// lowercased, as Python's `os.path.basename(str(token)).strip().lower()`.
pub(crate) fn base_name(token: &str) -> String {
    match token.rsplit_once('/') {
        Some((_, rest)) => rest,
        None => token,
    }
    .trim()
    .to_lowercase()
}

/// Python's `_is_thermalforge_or_sudo_command`: whether the command names a
/// live fan-control binary, in its head or in any later item.
#[must_use]
pub fn is_live_binary_command(command: &[String]) -> bool {
    const LIVE_BINARIES: [&str; 4] = ["sudo", "thermalforge", "tgpro", "tgpro-cli"];
    const SCRIPT_BINARIES: [&str; 3] = ["thermalforge", "tgpro", "tgpro-cli"];
    let Some(head) = command.first() else {
        return false;
    };
    if LIVE_BINARIES.contains(&base_name(head).as_str()) {
        return true;
    }
    command[1..]
        .iter()
        .any(|token| SCRIPT_BINARIES.contains(&base_name(token).as_str()))
}

/// Python's `_forbidden_receipt`: the refusal object, then every entry of
/// `fields` in order. `Map::insert` replaces an existing key in place, as
/// Python's `dict.update` does.
#[must_use]
pub fn forbidden_receipt(fields: Map<String, Value>) -> Value {
    let mut receipt = Map::new();
    receipt.insert("ok".to_string(), Value::Bool(false));
    receipt.insert("forbidden".to_string(), Value::Bool(true));
    receipt.insert(
        "reason".to_string(),
        Value::String("thermalforge_forbid_live".to_string()),
    );
    receipt.insert(
        "message".to_string(),
        Value::String(format!(
            "Refused live ThermalForge control: {FORBID_LIVE_ENV} is set."
        )),
    );
    receipt.extend(fields);
    Value::Object(receipt)
}

/// Python's `_run_probe` with the live-control guard first: nothing spawns
/// when the guard refuses, and every result keeps the command as the caller
/// passed it.
#[must_use]
pub fn run_probe(config: &Config, command: &[String], timeout: Duration) -> Value {
    if config.forbid_live && is_live_binary_command(command) {
        return forbidden_receipt(forbidden_fields(
            command,
            &format!("blocked by {FORBID_LIVE_ENV}"),
        ));
    }
    let Some(program_arg) = command.first() else {
        return failed_receipt(
            &[],
            Value::Null,
            "IndexError: list index out of range".to_string(),
        );
    };
    let program = if program_arg.contains('/') {
        Path::new(program_arg).to_path_buf()
    } else {
        match config.which(program_arg) {
            Some(path) => path,
            None => {
                return failed_receipt(
                    command,
                    Value::Null,
                    format!(
                        "FileNotFoundError: [Errno 2] No such file or directory: '{program_arg}'"
                    ),
                );
            }
        }
    };
    spawn_probe(command, &program, timeout)
}

/// Spawn `program` with `command[1..]` as arguments, read both pipes on their
/// own thread and poll [`Child::try_wait`] every 10 ms until the child exits
/// or `timeout` passes.
fn spawn_probe(command: &[String], program: &Path, timeout: Duration) -> Value {
    let mut child = match Command::new(program)
        .args(command[1..].iter())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => return spawn_error_receipt(command, program, &error),
    };
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_handle = thread::spawn(move || read_pipe(stdout));
    let err_handle = thread::spawn(move || read_pipe(stderr));
    let deadline = Instant::now() + timeout;
    let Some(status) = wait_with_timeout(&mut child, deadline) else {
        // Python's `subprocess.run` kills and waits, and never drains the
        // pipes after a timeout: a grandchild may hold them open. The reader
        // threads are left to end with it.
        let _ = child.kill();
        let _ = child.wait();
        drop((out_handle, err_handle));
        return failed_receipt(
            command,
            Value::Null,
            format!(
                "TimeoutExpired: Command '{}' timed out after {:?} seconds",
                python_list_repr(command),
                timeout.as_secs_f64()
            ),
        );
    };
    let out = out_handle.join().unwrap_or_default();
    let err = err_handle.join().unwrap_or_default();
    exit_receipt(command, status, &out, &err)
}

/// Poll [`Child::try_wait`] every 10 ms until the child exits or `deadline`
/// passes; `None` means the timeout came first.
fn wait_with_timeout(child: &mut Child, deadline: Instant) -> Option<ExitStatus> {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    return None;
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return None,
        }
    }
}

/// Read one pipe to the end; a closed pipe just ends the read.
fn read_pipe<R: Read>(reader: Option<R>) -> Vec<u8> {
    let mut buffer = Vec::new();
    if let Some(mut reader) = reader {
        let _ = reader.read_to_end(&mut buffer);
    }
    buffer
}

/// A failed result: `command`, a null `returncode`, empty `stdout`, the
/// `stderr` text and `ok: false`, in Python's key order.
fn failed_receipt(command: &[String], returncode: Value, stderr: String) -> Value {
    Value::Object(Map::from_iter([
        ("command".to_string(), command_value(command)),
        ("returncode".to_string(), returncode),
        ("stdout".to_string(), Value::String(String::new())),
        ("stderr".to_string(), Value::String(stderr)),
        ("ok".to_string(), Value::Bool(false)),
    ]))
}

/// The four fields a forbidden receipt carries beyond its fixed header.
fn forbidden_fields(command: &[String], stderr: &str) -> Map<String, Value> {
    Map::from_iter([
        ("command".to_string(), command_value(command)),
        ("returncode".to_string(), Value::Null),
        ("stdout".to_string(), Value::String(String::new())),
        ("stderr".to_string(), Value::String(stderr.to_string())),
    ])
}

/// The spawn failure Python's `subprocess.run` would have raised.
fn spawn_error_receipt(command: &[String], program: &Path, error: &std::io::Error) -> Value {
    let stderr = match error.kind() {
        ErrorKind::NotFound => format!(
            "FileNotFoundError: [Errno 2] No such file or directory: '{}'",
            program.display()
        ),
        ErrorKind::PermissionDenied => format!(
            "PermissionError: [Errno 13] Permission denied: '{}'",
            program.display()
        ),
        _ => format!("OSError: {error}"),
    };
    failed_receipt(command, Value::Null, stderr)
}

/// A result for a child that exited: its exit code, or minus the signal
/// number when a signal ended it, with trimmed output.
fn exit_receipt(command: &[String], status: ExitStatus, out: &[u8], err: &[u8]) -> Value {
    let returncode = status
        .code()
        .unwrap_or_else(|| status.signal().map_or(0, |signal| -signal));
    Value::Object(Map::from_iter([
        ("command".to_string(), command_value(command)),
        (
            "returncode".to_string(),
            Value::Number(Number::from(returncode)),
        ),
        (
            "stdout".to_string(),
            Value::String(String::from_utf8_lossy(out).trim().to_string()),
        ),
        (
            "stderr".to_string(),
            Value::String(String::from_utf8_lossy(err).trim().to_string()),
        ),
        ("ok".to_string(), Value::Bool(returncode == 0)),
    ]))
}

/// The command as the caller passed it, as a JSON array of strings.
fn command_value(command: &[String]) -> Value {
    Value::Array(
        command
            .iter()
            .map(|item| Value::String(item.clone()))
            .collect(),
    )
}

/// Python's `repr` of a list of strings: items in single quotes, a backslash
/// or a single quote inside an item escaped with a backslash, joined by `, `,
/// in square brackets.
fn python_list_repr(items: &[String]) -> String {
    let quoted: Vec<String> = items
        .iter()
        .map(|item| {
            let mut quoted = String::with_capacity(item.len() + 2);
            quoted.push('\'');
            for ch in item.chars() {
                if ch == '\\' || ch == '\'' {
                    quoted.push('\\');
                }
                quoted.push(ch);
            }
            quoted.push('\'');
            quoted
        })
        .collect();
    format!("[{}]", quoted.join(", "))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::os::unix::fs::PermissionsExt as _;
    use std::time::{Duration, Instant};

    use serde_json::{Map, Value, json};

    use super::{FORBID_LIVE_ENV, forbidden_receipt, is_live_binary_command, run_probe};
    use crate::Config;

    fn config_from(entries: &[(&str, &str)]) -> Config {
        let map: HashMap<String, String> = entries
            .iter()
            .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
            .collect();
        Config::from_lookup(|key| map.get(key).cloned())
    }

    fn write_script(dir: &std::path::Path, name: &str, body: &str) -> String {
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}")).expect("write script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod script");
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn live_binary_command_detection() {
        assert!(!is_live_binary_command(&[]));
        assert!(is_live_binary_command(&[
            "sudo".to_string(),
            "-n".to_string()
        ]));
        assert!(is_live_binary_command(&[
            "/usr/local/bin/thermalforge".to_string()
        ]));
        assert!(is_live_binary_command(&["TGPro-CLI".to_string()]));
        assert!(is_live_binary_command(&[
            "mtplx".to_string(),
            "x/thermalforge".to_string()
        ]));
        assert!(!is_live_binary_command(&[
            "echo".to_string(),
            "hello".to_string()
        ]));
    }

    #[test]
    fn runs_a_script_and_reports_its_exit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = write_script(dir.path(), "tool", "echo out\necho err >&2\nexit 3\n");
        let config = config_from(&[("HOME", dir.path().to_str().expect("utf-8"))]);
        let command = vec![script.clone()];
        let result = run_probe(&config, &command, Duration::from_secs(3));
        assert_eq!(result["returncode"], json!(3));
        assert_eq!(result["stdout"], json!("out"));
        assert_eq!(result["stderr"], json!("err"));
        assert_eq!(result["ok"], json!(false));
        assert_eq!(result["command"], json!([script]));
        let keys: Vec<&str> = result
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            vec!["command", "returncode", "stdout", "stderr", "ok"]
        );
    }

    #[test]
    fn bare_name_resolves_through_search_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_script(dir.path(), "probe-tool", "echo found\n");
        let config = config_from(&[
            ("HOME", dir.path().to_str().expect("utf-8")),
            ("PATH", dir.path().to_str().expect("utf-8")),
        ]);
        let command = vec!["probe-tool".to_string()];
        let result = run_probe(&config, &command, Duration::from_secs(3));
        assert_eq!(result["stdout"], json!("found"));
        assert_eq!(result["ok"], json!(true));
        assert_eq!(
            result["command"],
            json!(["probe-tool"]),
            "the recorded command stays what the caller passed"
        );
    }

    #[test]
    fn timeout_kills_the_child_and_reports() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = write_script(dir.path(), "sleepy", "sleep 5\n");
        let config = config_from(&[("HOME", dir.path().to_str().expect("utf-8"))]);
        let command = vec![script.clone()];
        let start = Instant::now();
        let result = run_probe(&config, &command, Duration::from_millis(200));
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(result["returncode"], Value::Null);
        assert_eq!(result["stdout"], json!(""));
        assert_eq!(
            result["stderr"],
            json!(format!(
                "TimeoutExpired: Command '['{script}']' timed out after 0.2 seconds"
            ))
        );
        assert_eq!(result["ok"], json!(false));
    }

    #[test]
    fn missing_bare_name_reports_file_not_found() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_from(&[
            ("HOME", dir.path().to_str().expect("utf-8")),
            ("PATH", dir.path().to_str().expect("utf-8")),
        ]);
        let result = run_probe(
            &config,
            &["definitely-not-a-tool".to_string()],
            Duration::from_secs(3),
        );
        assert_eq!(
            result["stderr"],
            json!(
                "FileNotFoundError: [Errno 2] No such file or directory: 'definitely-not-a-tool'"
            )
        );
        assert_eq!(result["returncode"], Value::Null);
        assert_eq!(result["stdout"], json!(""));
        assert_eq!(result["ok"], json!(false));
    }

    #[test]
    fn non_executable_program_reports_permission_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("noexec");
        std::fs::write(&script, b"#!/bin/sh\n").expect("write script");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o644))
            .expect("chmod script");
        let config = config_from(&[("HOME", dir.path().to_str().expect("utf-8"))]);
        let result = run_probe(
            &config,
            &[script.to_string_lossy().into_owned()],
            Duration::from_secs(3),
        );
        assert_eq!(
            result["stderr"],
            json!(format!(
                "PermissionError: [Errno 13] Permission denied: '{}'",
                script.display()
            ))
        );
    }

    #[test]
    fn empty_command_reports_index_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = config_from(&[("HOME", dir.path().to_str().expect("utf-8"))]);
        let result = run_probe(&config, &[], Duration::from_secs(3));
        assert_eq!(
            result,
            json!({
                "command": [],
                "returncode": null,
                "stdout": "",
                "stderr": "IndexError: list index out of range",
                "ok": false,
            })
        );
    }

    #[test]
    fn forbid_live_blocks_the_thermalforge_script() {
        let dir = tempfile::tempdir().expect("tempdir");
        let marker = dir.path().join("was-run");
        write_script(
            dir.path(),
            "thermalforge",
            &format!("touch {}\n", marker.display()),
        );
        let config = config_from(&[
            ("HOME", dir.path().to_str().expect("utf-8")),
            ("PATH", dir.path().to_str().expect("utf-8")),
            ("MTPLX_THERMALFORGE_FORBID_LIVE", "1"),
        ]);
        let result = run_probe(
            &config,
            &["thermalforge".to_string()],
            Duration::from_secs(3),
        );
        assert_eq!(result["forbidden"], json!(true));
        assert_eq!(result["ok"], json!(false));
        assert_eq!(result["reason"], json!("thermalforge_forbid_live"));
        assert_eq!(
            result["stderr"],
            json!(format!("blocked by {FORBID_LIVE_ENV}"))
        );
        assert!(!marker.exists(), "the guard must not spawn anything");
    }

    #[test]
    fn forbidden_receipt_merges_fields_in_place() {
        let mut fields = Map::new();
        fields.insert("ok".to_string(), json!(true));
        fields.insert("note".to_string(), json!(1));
        let receipt = forbidden_receipt(fields);
        let keys: Vec<&str> = receipt
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            vec!["ok", "forbidden", "reason", "message", "note"],
            "an existing key keeps its position, as dict.update does"
        );
        assert_eq!(receipt["ok"], json!(true));
    }
}
