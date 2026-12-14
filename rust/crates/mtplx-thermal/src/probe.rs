//! The live-control guard and the subprocess runners: Python's
//! `_is_thermalforge_or_sudo_command`, `_forbidden_receipt`, `_run_probe` and
//! `_run_streaming`.
//!
//! [`run_probe`] and [`run_streaming`] never read the process environment:
//! the guard comes from [`Config::forbid_live`] and program lookup from
//! [`Config::which`], so a test's search path decides which program runs.
//! The command recorded in a result stays exactly what the caller passed.

use std::io::{ErrorKind, Read};
use std::os::unix::process::ExitStatusExt as _;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Map, Number, Value};

use crate::{Config, py_str_repr};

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

/// How a command run through [`run_command`] ended.
pub(crate) enum Ran {
    /// The child exited: its exit code (minus the signal number when a signal
    /// ended it) and, when its output was captured, both streams.
    Exited {
        returncode: i64,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    /// What Python's `subprocess.run` would have raised: the exception's type
    /// name and its `str()`.
    Raised { kind: &'static str, text: String },
}

impl Ran {
    /// Whether this is Python's `TimeoutExpired`.
    pub(crate) fn timed_out(&self) -> bool {
        matches!(self, Self::Raised { kind, .. } if *kind == TIMEOUT_EXPIRED)
    }
}

/// The type name of Python's timeout exception.
const TIMEOUT_EXPIRED: &str = "TimeoutExpired";

/// What a run does with the child's standard streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Streams {
    /// Stdin from `/dev/null`, stdout and stderr read back (`run_probe`).
    Captured,
    /// Stdin shared with this process, stdout and stderr read back (Python's
    /// `subprocess.run(..., stdout=PIPE, stderr=PIPE)`).
    CapturedSharedStdin,
    /// All three shared with this process, so a password prompt or download
    /// progress reaches the terminal (`_run_streaming`).
    Inherited,
}

/// Run `command` the way Python's `subprocess.run` does: a bare program name
/// found through [`Config::which`], `cwd` as the working directory, and the
/// child killed once `timeout` passes. Nothing here checks the live-control
/// guard; callers do.
pub(crate) fn run_command(
    config: &Config,
    command: &[String],
    timeout: Option<Duration>,
    cwd: Option<&Path>,
    streams: Streams,
) -> Ran {
    let Some(program_arg) = command.first() else {
        return Ran::Raised {
            kind: "IndexError",
            text: "list index out of range".to_string(),
        };
    };
    let program = if program_arg.contains('/') {
        Path::new(program_arg).to_path_buf()
    } else {
        match config.which(program_arg) {
            Some(path) => path,
            None => {
                return Ran::Raised {
                    kind: "FileNotFoundError",
                    text: format!("[Errno 2] No such file or directory: '{program_arg}'"),
                };
            }
        }
    };
    if let Some(dir) = cwd
        && !dir.is_dir()
    {
        // Python reports the directory it could not change into.
        return Ran::Raised {
            kind: "FileNotFoundError",
            text: format!(
                "[Errno 2] No such file or directory: {}",
                py_str_repr(&dir.to_string_lossy())
            ),
        };
    }
    spawn_and_wait(command, &program, timeout, cwd, streams)
}

/// Spawn `program` with `command[1..]` as arguments, read captured pipes on
/// their own threads and poll [`Child::try_wait`] every 10 ms until the child
/// exits or `timeout` passes.
fn spawn_and_wait(
    command: &[String],
    program: &Path,
    timeout: Option<Duration>,
    cwd: Option<&Path>,
    streams: Streams,
) -> Ran {
    let mut builder = Command::new(program);
    builder.args(command[1..].iter());
    if let Some(dir) = cwd {
        builder.current_dir(dir);
    }
    match streams {
        Streams::Captured => {
            builder
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
        }
        Streams::CapturedSharedStdin => {
            builder
                .stdin(Stdio::inherit())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
        }
        Streams::Inherited => {
            builder
                .stdin(Stdio::inherit())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit());
        }
    }
    let mut child = match builder.spawn() {
        Ok(child) => child,
        Err(error) => return spawn_error(program, &error),
    };
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_handle = thread::spawn(move || read_pipe(stdout));
    let err_handle = thread::spawn(move || read_pipe(stderr));
    let deadline = timeout.map(|timeout| Instant::now() + timeout);
    let Some(status) = wait_with_timeout(&mut child, deadline) else {
        // Python's `subprocess.run` kills and waits, and never drains the
        // pipes after a timeout: a grandchild may hold them open. The reader
        // threads are left to end with it.
        let _ = child.kill();
        let _ = child.wait();
        drop((out_handle, err_handle));
        return Ran::Raised {
            kind: TIMEOUT_EXPIRED,
            text: format!(
                "Command '{}' timed out after {:?} seconds",
                python_list_repr(command),
                timeout.unwrap_or_default().as_secs_f64()
            ),
        };
    };
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    let returncode = status
        .code()
        .unwrap_or_else(|| status.signal().map_or(0, |signal| -signal));
    Ran::Exited {
        returncode: i64::from(returncode),
        stdout,
        stderr,
    }
}

/// Python's `_run_probe` with the live-control guard first: nothing spawns
/// when the guard refuses, and every result keeps the command as the caller
/// passed it.
#[must_use]
pub fn run_probe(config: &Config, command: &[String], timeout: Duration) -> Value {
    run_probe_in(config, command, timeout, None)
}

/// [`run_probe`] with a working directory (which Python's `_run_probe`
/// cannot take; see [`crate::install`]).
pub(crate) fn run_probe_in(
    config: &Config,
    command: &[String],
    timeout: Duration,
    cwd: Option<&Path>,
) -> Value {
    if config.forbid_live && is_live_binary_command(command) {
        return forbidden_receipt(forbidden_fields(
            command,
            &format!("blocked by {FORBID_LIVE_ENV}"),
        ));
    }
    match run_command(config, command, Some(timeout), cwd, Streams::Captured) {
        Ran::Exited {
            returncode,
            stdout,
            stderr,
        } => exit_receipt(command, returncode, &stdout, &stderr),
        Ran::Raised { kind, text } => {
            failed_receipt(command, Value::Null, format!("{kind}: {text}"))
        }
    }
}

/// Python's `_run_streaming`: run `command` with this process's terminal as
/// its stdin, stdout and stderr, so `git`, `brew` and `sudo` can show
/// progress and ask for a password. The answer is `command`, `returncode`
/// and `ok`, or a null `returncode` and the exception's text as `error`; the
/// live-control guard refuses `sudo` and `thermalforge` first.
#[must_use]
pub fn run_streaming(
    config: &Config,
    command: &[String],
    timeout: Option<Duration>,
    cwd: Option<&Path>,
) -> Value {
    if config.forbid_live && is_live_binary_command(command) {
        return forbidden_receipt(Map::from_iter([
            ("command".to_string(), command_value(command)),
            ("returncode".to_string(), Value::Null),
        ]));
    }
    match run_command(config, command, timeout, cwd, Streams::Inherited) {
        Ran::Exited { returncode, .. } => Value::Object(Map::from_iter([
            ("command".to_string(), command_value(command)),
            (
                "returncode".to_string(),
                Value::Number(Number::from(returncode)),
            ),
            ("ok".to_string(), Value::Bool(returncode == 0)),
        ])),
        Ran::Raised { text, .. } => Value::Object(Map::from_iter([
            ("command".to_string(), command_value(command)),
            ("returncode".to_string(), Value::Null),
            ("ok".to_string(), Value::Bool(false)),
            ("error".to_string(), Value::String(text)),
        ])),
    }
}

/// Poll [`Child::try_wait`] every 10 ms until the child exits or `deadline`
/// passes; `None` means the timeout came first. No deadline waits as long
/// as the child runs.
fn wait_with_timeout(child: &mut Child, deadline: Option<Instant>) -> Option<ExitStatus> {
    let Some(deadline) = deadline else {
        return child.wait().ok();
    };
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

/// The name of the `OSError` subclass Python raises for `error`'s errno.
pub(crate) fn os_error_kind(error: &std::io::Error) -> &'static str {
    match error.raw_os_error() {
        Some(libc::ENOENT) => "FileNotFoundError",
        Some(libc::EACCES | libc::EPERM) => "PermissionError",
        Some(libc::EEXIST) => "FileExistsError",
        Some(libc::EISDIR) => "IsADirectoryError",
        Some(libc::ENOTDIR) => "NotADirectoryError",
        _ => "OSError",
    }
}

/// Python's `str()` of the `OSError` for `error`: `[Errno N] <strerror>`,
/// then `: '<path>'` when the failing call named a path.
pub(crate) fn os_error_text(error: &std::io::Error, path: Option<&Path>) -> String {
    let Some(code) = error.raw_os_error() else {
        return error.to_string();
    };
    let full = error.to_string();
    let strerror = full
        .strip_suffix(&format!(" (os error {code})"))
        .unwrap_or(&full);
    match path {
        Some(path) => format!(
            "[Errno {code}] {strerror}: {}",
            py_str_repr(&path.to_string_lossy())
        ),
        None => format!("[Errno {code}] {strerror}"),
    }
}

/// The spawn failure Python's `subprocess.run` would have raised.
fn spawn_error(program: &Path, error: &std::io::Error) -> Ran {
    match error.kind() {
        ErrorKind::NotFound => Ran::Raised {
            kind: "FileNotFoundError",
            text: format!(
                "[Errno 2] No such file or directory: '{}'",
                program.display()
            ),
        },
        ErrorKind::PermissionDenied => Ran::Raised {
            kind: "PermissionError",
            text: format!("[Errno 13] Permission denied: '{}'", program.display()),
        },
        _ => Ran::Raised {
            kind: "OSError",
            text: error.to_string(),
        },
    }
}

/// A result for a child that exited: its exit code, or minus the signal
/// number when a signal ended it, with trimmed output.
fn exit_receipt(command: &[String], returncode: i64, out: &[u8], err: &[u8]) -> Value {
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

/// Python's `repr` of a list of strings: each item as Python's `repr`
/// writes it, joined by `, `, in square brackets.
pub(crate) fn python_list_repr(items: &[String]) -> String {
    let quoted: Vec<String> = items.iter().map(|item| py_str_repr(item)).collect();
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
    fn streaming_reports_the_exit_and_runs_in_the_working_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let work = dir.path().join("work");
        std::fs::create_dir(&work).expect("work dir");
        let script = write_script(dir.path(), "tool", "pwd -P > where\nexit 4\n");
        let config = config_from(&[("HOME", dir.path().to_str().expect("utf-8"))]);
        let command = vec![script.clone()];
        let result = super::run_streaming(&config, &command, None, Some(&work));
        assert_eq!(
            result,
            json!({"command": [script], "returncode": 4, "ok": false})
        );
        let written = std::fs::read_to_string(work.join("where")).expect("where");
        assert_eq!(
            std::path::Path::new(written.trim()),
            std::fs::canonicalize(&work).expect("canonical")
        );
    }

    #[test]
    fn streaming_failures_carry_the_exception_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = write_script(dir.path(), "sleepy", "sleep 5\n");
        let config = config_from(&[
            ("HOME", dir.path().to_str().expect("utf-8")),
            ("PATH", dir.path().to_str().expect("utf-8")),
        ]);
        let result = super::run_streaming(
            &config,
            &[script.clone(), "it's".to_string()],
            Some(Duration::from_millis(200)),
            None,
        );
        assert_eq!(
            result["error"],
            json!(format!(
                "Command '['{script}', \"it's\"]' timed out after 0.2 seconds"
            ))
        );
        assert_eq!(result["returncode"], Value::Null);
        let missing = super::run_streaming(&config, &["no-such-tool".to_string()], None, None);
        assert_eq!(
            missing,
            json!({
                "command": ["no-such-tool"],
                "returncode": null,
                "ok": false,
                "error": "[Errno 2] No such file or directory: 'no-such-tool'",
            })
        );
        let nowhere = dir.path().join("nowhere");
        let no_dir = super::run_streaming(&config, &[script], None, Some(&nowhere));
        assert_eq!(
            no_dir["error"],
            json!(format!(
                "[Errno 2] No such file or directory: '{}'",
                nowhere.display()
            ))
        );
    }

    #[test]
    fn streaming_guard_refuses_sudo_without_spawning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let marker = dir.path().join("was-run");
        write_script(dir.path(), "sudo", &format!("touch {}\n", marker.display()));
        let config = config_from(&[
            ("HOME", dir.path().to_str().expect("utf-8")),
            ("PATH", dir.path().to_str().expect("utf-8")),
            ("MTPLX_NO_LIVE_THERMALFORGE", "1"),
        ]);
        let command = vec!["sudo".to_string(), "rm".to_string()];
        let result = super::run_streaming(&config, &command, None, None);
        assert_eq!(result["forbidden"], json!(true));
        assert_eq!(result["command"], json!(["sudo", "rm"]));
        assert_eq!(result["returncode"], Value::Null);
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
