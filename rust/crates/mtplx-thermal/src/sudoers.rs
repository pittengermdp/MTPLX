//! The passwordless sudoers rule for `thermalforge`: the port of
//! `mtplx/thermal.py`'s `sudoers_rule_for`, `_current_user`, `_stdin_is_tty`,
//! `_visudo_check_rule`, `_install_sudoers_rule_with_sudo`,
//! `_install_sudoers_rule_with_security`, `install_passwordless_sudoers_rule`
//! and `remove_passwordless_sudoers_rule`.
//!
//! The rule is built and character-checked here, parsed by `visudo` on a
//! temporary file this process owns, and only then handed to one privileged
//! script ([`PRIVILEGED_SUDOERS_SCRIPT`]) that installs it atomically:
//! through `sudo`, or through macOS's `security execute-with-privileges`
//! dialog when `sudo` cannot ask for a password. Nothing unvalidated reaches
//! the sudoers directory.
//!
//! Every program and path comes from the [`Config`]: `sudo`, `visudo` and
//! `security` from its search path (with [`Config::visudo_fallback`] and
//! [`Config::security_fallback`]), the fragment from
//! [`Config::sudoers_file`] and the check file's directory from
//! [`Config::temp_dir`], so tests point every one of them at a stub.

use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher as _, Hasher as _};
use std::io::{ErrorKind, IsTerminal as _, Write as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::detect::find_thermalforge;
use crate::probe::{
    Ran, Streams, forbidden_receipt, os_error_kind, os_error_text, run_command, run_probe,
    run_streaming,
};
use crate::{Config, py_isprintable, py_str, py_str_repr, py_truthy};

/// The one privileged step, shared by the terminal (`sudo`) and GUI
/// (`security execute-with-privileges`) paths, byte for byte Python's
/// `_PRIVILEGED_SUDOERS_SCRIPT`. It receives the finished, already-validated
/// rule line and writes it to a temporary name sudo ignores (sudoers.d skips
/// file names holding a `.`), sets owner and mode, re-checks the fragment
/// with visudo as root, and only then renames it into place. A rejected
/// fragment is removed by the trap and never becomes live.
pub const PRIVILEGED_SUDOERS_SCRIPT: &str = r#"
set -eu
sudoers_file="$1"
rule_line="$2"
binary_path="$3"

case "$sudoers_file" in
  /etc/sudoers.d/*) ;;
  *) echo "refusing to write outside /etc/sudoers.d" >&2; exit 64 ;;
esac

case "$binary_path" in
  /*) ;;
  *) echo "thermalforge path must be absolute" >&2; exit 64 ;;
esac

if [ ! -x "$binary_path" ]; then
  echo "thermalforge binary is not executable: $binary_path" >&2
  exit 65
fi

tmp_file="${sudoers_file}.tmp.$$"
trap 'rm -f "$tmp_file"' EXIT

umask 077
printf '%s\n' "$rule_line" > "$tmp_file"
chown root:wheel "$tmp_file"
chmod 440 "$tmp_file"
/usr/sbin/visudo -c -f "$tmp_file" >/dev/null
mv "$tmp_file" "$sudoers_file"
trap - EXIT
"#;

/// How long an interactive `sudo` may wait for its password.
pub const SUDO_PROMPT_TIMEOUT: Duration = Duration::from_secs(180);

/// How long a non-interactive `sudo -n` may take.
pub const SUDO_NONINTERACTIVE_TIMEOUT: Duration = Duration::from_secs(20);

/// How long the macOS admin dialog may stay open.
const SECURITY_TIMEOUT: Duration = Duration::from_secs(300);

/// How long `visudo -c -f` may take.
const VISUDO_TIMEOUT: Duration = Duration::from_secs(10);

/// How long the final `sudo -n thermalforge status` may take.
const VERIFY_TIMEOUT: Duration = Duration::from_secs(5);

/// The shell the privileged script runs under.
const SHELL: &str = "/bin/sh";

/// Characters a sudoers command path accepts only backslash-escaped; sudo's
/// parser strips the backslash again, so the escaped rule names exactly the
/// path on disk. An unescaped space would end the command and turn the rest
/// of the path into an argument, which visudo accepts.
const PATH_ESCAPE: [char; 5] = [',', ' ', ':', '=', '#'];

/// Characters refused outright: the escape character itself, the wildcards
/// (a rule holding one would cover more than the one binary) and quotes.
const PATH_REJECT: [char; 7] = ['\\', '*', '?', '[', ']', '"', '\''];

/// The step names the results carry.
const STEP_SUDO: &str = "sudo_install";
const STEP_SECURITY: &str = "security_execute_with_privileges";

/// An object built from `pairs`, in order.
fn object(pairs: Vec<(&str, Value)>) -> Value {
    Value::Object(
        pairs
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect::<Map<String, Value>>(),
    )
}

/// A path as the text Python would hold.
fn text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Captured output as Python's `(proc.stdout or "").strip()`.
fn trimmed(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).trim().to_owned()
}

/// `value[key]` as a string, or empty when it is missing or not a string.
fn str_field<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

/// Python's `sudoers_rule_for`: the one-line rule granting `user`
/// passwordless root for exactly `binary_path` (no trailing newline).
///
/// # Errors
///
/// Python's `ValueError` text when the user name is not
/// `[A-Za-z0-9_.][A-Za-z0-9_.-]*`, the path is not absolute, or the path
/// holds a wildcard, a quote, a backslash or a character Python's
/// `str.isprintable` refuses.
pub fn sudoers_rule_for(user: &str, binary_path: &str) -> Result<String, String> {
    let user_ok = !user.is_empty()
        && user.char_indices().all(|(index, c)| {
            c.is_ascii_alphanumeric() || c == '_' || c == '.' || (index > 0 && c == '-')
        });
    if !user_ok {
        return Err(format!(
            "the user name {} cannot be written to a sudoers rule",
            py_str_repr(user)
        ));
    }
    if !binary_path.starts_with('/') {
        return Err("the thermalforge path must be absolute".to_owned());
    }
    // Every whitespace character but the space is unprintable to Python, so
    // its separate `isspace` test refuses nothing more.
    if binary_path
        .chars()
        .any(|c| PATH_REJECT.contains(&c) || !py_isprintable(c))
    {
        return Err(format!(
            "the thermalforge path {} contains a character that cannot be written to a sudoers rule",
            py_str_repr(binary_path)
        ));
    }
    let mut escaped = String::with_capacity(binary_path.len() + 8);
    for c in binary_path.chars() {
        if PATH_ESCAPE.contains(&c) {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    Ok(format!("{user} ALL=(root) NOPASSWD: {escaped}"))
}

/// Python's `_current_user`: [`Config::user`], else the password database's
/// name for this process's user id, else empty.
#[must_use]
pub fn current_user(config: &Config) -> String {
    config.user.clone().unwrap_or_else(password_database_user)
}

/// Python's `pwd.getpwuid(os.getuid()).pw_name`, empty when there is none.
fn password_database_user() -> String {
    let uid = rustix::process::getuid().as_raw();
    let mut buffer = vec![0_u8; 1024];
    loop {
        // SAFETY: `passwd` is plain data that `getpwuid_r` fills in.
        let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
        let mut found: *mut libc::passwd = std::ptr::null_mut();
        // SAFETY: `entry` and `found` are valid for writes, and `buffer` is
        // writable for its whole length, which is what the call is told.
        let rc = unsafe {
            libc::getpwuid_r(
                uid,
                &raw mut entry,
                buffer.as_mut_ptr().cast(),
                buffer.len(),
                &raw mut found,
            )
        };
        if rc == libc::ERANGE && buffer.len() < (1 << 20) {
            buffer.resize(buffer.len() * 2, 0);
            continue;
        }
        if rc != 0 || found.is_null() || entry.pw_name.is_null() {
            return String::new();
        }
        // SAFETY: on success `pw_name` points at a NUL-terminated string
        // inside `buffer`, which outlives this borrow.
        let name = unsafe { std::ffi::CStr::from_ptr(entry.pw_name) };
        return name.to_string_lossy().into_owned();
    }
}

/// Python's `_stdin_is_tty`: whether this process's stdin is a terminal a
/// password can be typed into.
#[must_use]
pub fn stdin_is_tty() -> bool {
    std::io::stdin().is_terminal()
}

/// The rule written to a fresh `mtplx-sudoers-XXXXXXXX.check` file, named
/// and created as Python's `tempfile.mkstemp` does (eight characters of
/// `[a-z0-9_]`, `O_EXCL`, mode 0600). The file goes when this does.
struct CheckFile {
    path: PathBuf,
}

impl CheckFile {
    fn create(dir: &Path, contents: &str) -> std::io::Result<Self> {
        const NAME_CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
        let state = RandomState::new();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let mut last_error = None;
        for attempt in 0_u64..100 {
            let mut hasher = state.build_hasher();
            hasher.write_u128(nanos);
            hasher.write_u64(attempt);
            let mut bits = hasher.finish();
            let name: String = (0..8)
                .map(|_| {
                    let pick = usize::try_from(bits % 37).unwrap_or(0);
                    bits /= 37;
                    char::from(NAME_CHARS[pick])
                })
                .collect();
            let path = dir.join(format!("mtplx-sudoers-{name}.check"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(mut file) => {
                    let check = Self { path };
                    file.write_all(contents.as_bytes())?;
                    return Ok(check);
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    last_error = Some(error);
                }
                Err(error) => return Err(error),
            }
        }
        Err(last_error.unwrap_or_else(|| ErrorKind::AlreadyExists.into()))
    }
}

impl Drop for CheckFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Python's `_visudo_check_rule`: parse `rule_line` with `visudo -c -f` on a
/// temporary file this process owns. `-f` skips the owner and mode checks,
/// so this needs no privilege and runs before any password prompt; it
/// catches syntax errors only.
fn visudo_check_rule(config: &Config, rule_line: &str) -> Value {
    let visudo = text(
        &config
            .which("visudo")
            .unwrap_or_else(|| config.visudo_fallback.clone()),
    );
    let mut result = match CheckFile::create(&config.temp_dir, &format!("{rule_line}\n")) {
        Ok(check) => {
            let command = vec![visudo, "-c".to_owned(), "-f".to_owned(), text(&check.path)];
            run_probe(config, &command, VISUDO_TIMEOUT)
        }
        // Python's `mkstemp` raises here; the check fails instead, so
        // nothing privileged runs.
        Err(error) => object(vec![
            ("command", json!([visudo, "-c", "-f"])),
            ("returncode", Value::Null),
            ("stdout", json!("")),
            (
                "stderr",
                json!(format!(
                    "{}: {}",
                    os_error_kind(&error),
                    os_error_text(&error, Some(&config.temp_dir))
                )),
            ),
            ("ok", json!(false)),
        ]),
    };
    if let Value::Object(map) = &mut result {
        map.insert("step".to_owned(), json!("visudo_check"));
    }
    result
}

/// The privileged script's command after the launcher: the shell, the
/// script, `$0`, then the fragment path, the rule and the binary.
fn privileged_args(config: &Config, rule_line: &str, binary_path: &str) -> [String; 7] {
    [
        SHELL.to_owned(),
        "-c".to_owned(),
        PRIVILEGED_SUDOERS_SCRIPT.to_owned(),
        "sh".to_owned(),
        text(&config.sudoers_file),
        rule_line.to_owned(),
        binary_path.to_owned(),
    ]
}

/// The command a result shows: the launcher, then the shell with the script
/// elided.
fn shown_command(head: &[String]) -> Value {
    let mut shown: Vec<String> = head.to_vec();
    shown.extend([SHELL, "-c", "..."].map(str::to_owned));
    json!(shown)
}

/// Python's `_install_sudoers_rule_with_sudo`: run the privileged script
/// through `sudo`. Without `interactive` it is `sudo -n`, which cannot
/// prompt: it rides cached credentials or fails at once.
fn install_with_sudo(
    config: &Config,
    rule_line: &str,
    binary_path: &str,
    interactive: bool,
) -> Value {
    if config.forbid_live {
        return forbidden_receipt(Map::from_iter([("step".to_owned(), json!(STEP_SUDO))]));
    }
    let mut head = vec!["sudo".to_owned()];
    if !interactive {
        head.push("-n".to_owned());
    }
    let mut command = head.clone();
    command.extend(privileged_args(config, rule_line, binary_path));
    let timeout = if interactive {
        SUDO_PROMPT_TIMEOUT
    } else {
        SUDO_NONINTERACTIVE_TIMEOUT
    };
    let ran = run_command(
        config,
        &command,
        Some(timeout),
        None,
        Streams::CapturedSharedStdin,
    );
    let (ok, returncode, stdout, stderr) = if ran.timed_out() {
        (
            false,
            Value::Null,
            String::new(),
            format!("sudo did not finish within {} seconds", timeout.as_secs()),
        )
    } else {
        match ran {
            Ran::Exited {
                returncode,
                stdout,
                stderr,
            } => (
                returncode == 0,
                json!(returncode),
                trimmed(&stdout),
                trimmed(&stderr),
            ),
            Ran::Raised { kind, text } => {
                (false, Value::Null, String::new(), format!("{kind}: {text}"))
            }
        }
    };
    object(vec![
        ("ok", json!(ok)),
        ("step", json!(STEP_SUDO)),
        ("command", shown_command(&head)),
        ("returncode", returncode),
        ("stdout", json!(stdout)),
        ("stderr", json!(stderr)),
    ])
}

/// Python's `_install_sudoers_rule_with_security`: run the privileged script
/// behind macOS's admin authorization dialog.
fn install_with_security(config: &Config, rule_line: &str, binary_path: &str) -> Value {
    if config.forbid_live {
        return forbidden_receipt(Map::from_iter([("step".to_owned(), json!(STEP_SECURITY))]));
    }
    let security = config.which("security").or_else(|| {
        config
            .security_fallback
            .exists()
            .then(|| config.security_fallback.clone())
    });
    let Some(security) = security else {
        return object(vec![
            ("ok", json!(false)),
            ("step", json!(STEP_SECURITY)),
            (
                "message",
                json!("macOS security tool was not found for GUI admin authorization."),
            ),
        ]);
    };
    let head = vec![text(&security), "execute-with-privileges".to_owned()];
    let mut command = head.clone();
    command.extend(privileged_args(config, rule_line, binary_path));
    let ran = run_command(
        config,
        &command,
        Some(SECURITY_TIMEOUT),
        None,
        Streams::CapturedSharedStdin,
    );
    match ran {
        Ran::Raised { kind, text } => object(vec![
            ("ok", json!(false)),
            ("step", json!(STEP_SECURITY)),
            ("command", shown_command(&head)),
            (
                "message",
                json!(format!("Admin authorization failed: {kind}: {text}")),
            ),
        ]),
        Ran::Exited {
            returncode,
            stdout,
            stderr,
        } => {
            let stderr = trimmed(&stderr);
            let stdout = trimmed(&stdout);
            let detail = if stderr.is_empty() { &stdout } else { &stderr };
            let message = if returncode == 0 {
                "Passwordless sudoers rule installed with macOS admin authorization.".to_owned()
            } else if detail.is_empty() {
                format!("macOS admin authorization failed: exit {returncode}")
            } else {
                format!("macOS admin authorization failed: {detail}")
            };
            object(vec![
                ("ok", json!(returncode == 0)),
                ("step", json!(STEP_SECURITY)),
                ("command", shown_command(&head)),
                ("returncode", json!(returncode)),
                ("stdout", json!(stdout)),
                ("stderr", json!(stderr)),
                ("message", json!(message)),
            ])
        }
    }
}

/// Python's `install_passwordless_sudoers_rule`: let the current user run
/// exactly `binary_path` (by default the `thermalforge` the fan commands
/// run, [`find_thermalforge`]) as root without a password.
///
/// The rule is built and checked first, then installed through `sudo` (`-n`
/// unless `stdin_tty`), falling back to the macOS admin dialog, and finally
/// proven with `sudo -n <binary> status`.
#[must_use]
pub fn install_passwordless_sudoers_rule(
    config: &Config,
    binary_path: Option<&str>,
    stdin_tty: bool,
) -> Value {
    let binary_path = match locate_rule_binary(config, binary_path) {
        Ok(binary_path) => binary_path,
        Err(failure) => return failure,
    };
    let (rule_line, check) = match checked_rule(config, &binary_path) {
        Ok(checked) => checked,
        Err(failure) => return failure,
    };
    let mut steps = vec![check];
    let method = match install_rule(config, &rule_line, &binary_path, stdin_tty, &mut steps) {
        Ok(method) => method,
        Err(failure) => return failure,
    };
    verify_passwordless(config, method, &binary_path, &rule_line, steps)
}

/// `install_passwordless_sudoers_rule`'s `binary_path or _find_thermalforge()`
/// step: the binary the rule names, or the failure result when there is none.
fn locate_rule_binary(config: &Config, binary_path: Option<&str>) -> Result<String, Value> {
    match binary_path {
        Some(path) => Ok(path.to_owned()),
        None => match find_thermalforge(config) {
            Some(path) => Ok(text(&path)),
            None => Err(object(vec![
                ("ok", json!(false)),
                ("step", json!("locate_thermalforge")),
                (
                    "message",
                    json!("ThermalForge is not installed. Run `mtplx max --install` first."),
                ),
            ])),
        },
    }
}

/// `install_passwordless_sudoers_rule`'s `sudoers_rule_for` and
/// `_visudo_check_rule` steps: the rule line and visudo's passing check, or
/// the failure result. Nothing privileged has run yet.
fn checked_rule(config: &Config, binary_path: &str) -> Result<(String, Value), Value> {
    let user = current_user(config);
    let rule_line = match sudoers_rule_for(&user, binary_path) {
        Ok(rule) => rule,
        Err(error) => {
            return Err(object(vec![
                ("ok", json!(false)),
                ("step", json!("build_rule")),
                ("binary_path", json!(binary_path)),
                (
                    "message",
                    json!(format!("Passwordless sudo was not configured: {error}.")),
                ),
            ]));
        }
    };

    // Check the rule before anything privileged runs, on a file we own.
    let check = visudo_check_rule(config, &rule_line);
    if !check.get("ok").is_some_and(py_truthy) {
        let said = str_field(&check, "stderr").trim();
        let message = format!(
            "Passwordless sudo was not configured: visudo rejected the rule, so nothing was installed. {said}"
        );
        return Err(object(vec![
            ("ok", json!(false)),
            ("step", json!("visudo_check")),
            ("binary_path", json!(binary_path)),
            ("rule", json!(rule_line)),
            ("message", json!(message.trim())),
            ("steps", json!([check])),
        ]));
    }
    Ok((rule_line, check))
}

/// `install_passwordless_sudoers_rule`'s install step: through `sudo` (`-n`
/// unless `interactive`), falling back to the macOS admin dialog. The method
/// that worked, or the failure result.
fn install_rule(
    config: &Config,
    rule_line: &str,
    binary_path: &str,
    interactive: bool,
    steps: &mut Vec<Value>,
) -> Result<&'static str, Value> {
    let install = install_with_sudo(config, rule_line, binary_path, interactive);
    let install_ok = install.get("ok").is_some_and(py_truthy);
    let sudo_said = str_field(&install, "stderr").trim().to_owned();
    steps.push(install);
    if install_ok {
        return Ok("sudo");
    }
    // No terminal to type a password into (the GUI app, a piped or
    // background start), or sudo refused: ask through macOS's admin dialog
    // instead of hanging on a prompt.
    let security = install_with_security(config, rule_line, binary_path);
    let security_ok = security.get("ok").is_some_and(py_truthy);
    let security_message = security
        .get("message")
        .filter(|message| py_truthy(message))
        .map(py_str);
    steps.push(security);
    if security_ok {
        return Ok(STEP_SECURITY);
    }
    let mut parts = vec![format!("Could not write {}.", text(&config.sudoers_file))];
    if !sudo_said.is_empty() {
        parts.push(format!("sudo said: {sudo_said}."));
    }
    if let Some(message) = security_message {
        parts.push(message);
    }
    if !interactive {
        parts.push("Run `mtplx max --grant-sudo` in a terminal to enter your password.".to_owned());
    }
    Err(object(vec![
        ("ok", json!(false)),
        ("step", json!(STEP_SUDO)),
        ("binary_path", json!(binary_path)),
        ("message", json!(parts.join(" "))),
        ("steps", Value::Array(std::mem::take(steps))),
    ]))
}

/// `install_passwordless_sudoers_rule`'s final sanity check: `sudo -n
/// <binary> status` must now run without a password.
fn verify_passwordless(
    config: &Config,
    method: &str,
    binary_path: &str,
    rule_line: &str,
    mut steps: Vec<Value>,
) -> Value {
    // Final sanity: passwordless sudo should now work for this exact binary.
    let probe_command = [
        "sudo".to_owned(),
        "-n".to_owned(),
        binary_path.to_owned(),
        "status".to_owned(),
    ];
    let probe = run_probe(config, &probe_command, VERIFY_TIMEOUT);
    let probe_ok = probe.get("ok").cloned().unwrap_or(json!(false));
    let probe_stderr = str_field(&probe, "stderr").trim().to_owned();
    let mut verify = match probe {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    verify.insert("step".to_owned(), json!("verify"));
    steps.push(Value::Object(verify));
    let message = if py_truthy(&probe_ok) {
        "Passwordless sudo for thermalforge is configured.".to_owned()
    } else {
        format!(
            "The sudoers rule was installed, but `sudo -n thermalforge status` still failed: {probe_stderr}"
        )
    };
    object(vec![
        ("ok", probe_ok),
        ("step", json!("verify_passwordless")),
        ("method", json!(method)),
        ("binary_path", json!(binary_path)),
        ("rule", json!(rule_line)),
        ("message", json!(message)),
        ("steps", Value::Array(steps)),
    ])
}

/// Python's `remove_passwordless_sudoers_rule`: `sudo rm -f` the fragment,
/// with the terminal shared when `streaming` so sudo can ask for a password.
#[must_use]
pub fn remove_passwordless_sudoers_rule(config: &Config, streaming: bool) -> Value {
    let file = text(&config.sudoers_file);
    if !config.sudoers_file.exists() {
        return object(vec![
            ("ok", json!(true)),
            ("message", json!(format!("{file} already absent"))),
        ]);
    }
    let command = [
        "sudo".to_owned(),
        "rm".to_owned(),
        "-f".to_owned(),
        file.clone(),
    ];
    let result = if streaming {
        run_streaming(config, &command, Some(SUDO_PROMPT_TIMEOUT), None)
    } else {
        run_probe(config, &command, SUDO_PROMPT_TIMEOUT)
    };
    let ok = result.get("ok").cloned().unwrap_or(json!(false));
    let message = if py_truthy(&ok) {
        format!("removed {file}")
    } else {
        format!("failed to remove {file}")
    };
    object(vec![
        ("ok", ok),
        ("message", json!(message)),
        ("result", result),
    ])
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::os::unix::fs::PermissionsExt as _;
    use std::time::{Duration, Instant};

    use serde_json::json;

    use super::*;

    fn config_from(entries: &[(&str, String)]) -> Config {
        let map: HashMap<String, String> = entries
            .iter()
            .map(|(key, value)| ((*key).to_string(), value.clone()))
            .collect();
        Config::from_lookup(|key| map.get(key).cloned())
    }

    fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}")).expect("write script");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod script");
        path
    }

    #[test]
    fn rules_escape_what_sudo_needs_escaped() {
        assert_eq!(
            sudoers_rule_for("testuser", "/Volumes/My Drive/.mtplx/bin/thermalforge"),
            Ok("testuser ALL=(root) NOPASSWD: /Volumes/My\\ Drive/.mtplx/bin/thermalforge".into())
        );
        assert_eq!(
            sudoers_rule_for("testuser", "/tmp/a=b,c:d#e/thermalforge"),
            Ok("testuser ALL=(root) NOPASSWD: /tmp/a\\=b\\,c\\:d\\#e/thermalforge".into())
        );
        assert_eq!(
            sudoers_rule_for("test.user-2", "/Users/jos\u{e9}/thermalforge"),
            Ok("test.user-2 ALL=(root) NOPASSWD: /Users/jos\u{e9}/thermalforge".into())
        );
    }

    #[test]
    fn rules_refuse_unsafe_users_and_paths() {
        for user in ["", "_unknown user", "-root", "%admin", "#0", "a,b", "bob\n"] {
            let error = sudoers_rule_for(user, "/tmp/thermalforge").expect_err(user);
            assert!(error.starts_with("the user name "), "{error}");
        }
        assert_eq!(
            sudoers_rule_for("it's", "/tmp/x"),
            Err("the user name \"it's\" cannot be written to a sudoers rule".into())
        );
        assert_eq!(
            sudoers_rule_for("u", "relative/thermalforge"),
            Err("the thermalforge path must be absolute".into())
        );
        for path in [
            "/tmp/x\nroot ALL=(ALL) NOPASSWD: ALL",
            "/tmp/thermal\rforge",
            "/tmp/my \"quoted\" dir/thermalforge",
            "/tmp/it's/thermalforge",
            "/tmp/mtplx-bin/*",
            "/tmp/[bin]/thermalforge",
            "/tmp/back\\slash/thermalforge",
            "/tmp/tab\tdir/thermalforge",
            "/tmp/nb\u{a0}sp",
            "/tmp/zero\u{200b}width",
            "/tmp/private\u{e000}use",
        ] {
            let error = sudoers_rule_for("u", path).expect_err(path);
            assert!(
                error.ends_with("contains a character that cannot be written to a sudoers rule"),
                "{error}"
            );
        }
        assert_eq!(
            sudoers_rule_for("u", "/tmp/vt\u{b}"),
            Err(
                "the thermalforge path '/tmp/vt\\x0b' contains a character that cannot be \
                 written to a sudoers rule"
                    .into()
            )
        );
    }

    #[test]
    fn current_user_prefers_the_environment_then_the_password_database() {
        let named = config_from(&[("USER", "named".into())]);
        assert_eq!(current_user(&named), "named");
        let nobody = config_from(&[]);
        let from_database = current_user(&nobody);
        assert!(!from_database.is_empty(), "this process's user has a name");
    }

    #[test]
    fn visudo_falls_back_and_the_check_file_is_removed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tmp = dir.path().join("tmp");
        fs::create_dir(&tmp).expect("tmp dir");
        let seen = dir.path().join("seen");
        let fallback = write_script(
            dir.path(),
            "visudo-fallback",
            &format!("cat \"$3\" > {}\nexit 0\n", seen.display()),
        );
        let mut config = config_from(&[
            ("HOME", dir.path().to_string_lossy().into_owned()),
            (
                "PATH",
                dir.path().join("empty").to_string_lossy().into_owned(),
            ),
            ("TMPDIR", tmp.to_string_lossy().into_owned()),
        ]);
        config.visudo_fallback = fallback.clone();
        let result = visudo_check_rule(&config, "u ALL=(root) NOPASSWD: /x");
        assert_eq!(result["ok"], json!(true));
        assert_eq!(result["step"], json!("visudo_check"));
        assert_eq!(result["command"][0], json!(fallback.to_string_lossy()));
        let checked = result["command"][3].as_str().expect("check path");
        let name = Path::new(checked)
            .file_name()
            .and_then(|name| name.to_str())
            .expect("name");
        assert!(
            name.starts_with("mtplx-sudoers-")
                && Path::new(name).extension() == Some("check".as_ref())
        );
        assert_eq!(name.len(), "mtplx-sudoers-".len() + 8 + ".check".len());
        assert_eq!(
            fs::read_to_string(&seen).expect("seen"),
            "u ALL=(root) NOPASSWD: /x\n"
        );
        assert_eq!(
            fs::read_dir(&tmp).expect("tmp").count(),
            0,
            "check file removed"
        );
    }

    #[test]
    fn security_falls_back_only_when_the_fallback_exists() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = config_from(&[
            ("HOME", dir.path().to_string_lossy().into_owned()),
            (
                "PATH",
                dir.path().join("empty").to_string_lossy().into_owned(),
            ),
        ]);
        config.security_fallback = dir.path().join("missing-security");
        let missing = install_with_security(&config, "u ALL=(root) NOPASSWD: /x", "/x");
        assert_eq!(
            missing,
            json!({
                "ok": false,
                "step": "security_execute_with_privileges",
                "message": "macOS security tool was not found for GUI admin authorization.",
            })
        );
        let fallback = write_script(dir.path(), "security", "echo denied >&2\nexit 1\n");
        config.security_fallback = fallback.clone();
        let refused = install_with_security(&config, "u ALL=(root) NOPASSWD: /x", "/x");
        assert_eq!(
            refused["command"],
            json!([
                fallback.to_string_lossy(),
                "execute-with-privileges",
                "/bin/sh",
                "-c",
                "..."
            ])
        );
        assert_eq!(
            refused["message"],
            json!("macOS admin authorization failed: denied")
        );
    }

    #[test]
    fn a_sudo_that_never_answers_is_a_timeout() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_script(dir.path(), "sudo", "sleep 5\n");
        let config = config_from(&[
            ("HOME", dir.path().to_string_lossy().into_owned()),
            ("PATH", dir.path().to_string_lossy().into_owned()),
        ]);
        let start = Instant::now();
        let command = vec!["sudo".to_owned(), "-n".to_owned()];
        let ran = run_command(
            &config,
            &command,
            Some(Duration::from_millis(200)),
            None,
            Streams::CapturedSharedStdin,
        );
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(ran.timed_out());
    }

    #[test]
    fn the_privileged_script_is_pythons() {
        assert!(PRIVILEGED_SUDOERS_SCRIPT.starts_with("\nset -eu\nsudoers_file=\"$1\"\n"));
        assert!(
            PRIVILEGED_SUDOERS_SCRIPT
                .ends_with("mv \"$tmp_file\" \"$sudoers_file\"\ntrap - EXIT\n")
        );
        assert!(
            PRIVILEGED_SUDOERS_SCRIPT.contains("printf '%s\\n' \"$rule_line\" > \"$tmp_file\"")
        );
    }

    #[test]
    fn revoking_an_absent_rule_runs_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = config_from(&[("HOME", dir.path().to_string_lossy().into_owned())]);
        config.sudoers_file = dir.path().join("sudoers.d/mtplx-thermalforge");
        let expected = json!({
            "ok": true,
            "message": format!("{} already absent", config.sudoers_file.display()),
        });
        assert_eq!(remove_passwordless_sudoers_rule(&config, true), expected);
        assert_eq!(remove_passwordless_sudoers_rule(&config, false), expected);
    }
}
