//! `mtplx max --install`: the port of `mtplx/thermal.py`'s
//! `install_thermal_control`, `_install_from_bundled`, `_install_from_source`,
//! `_install_from_homebrew`, `_copy_thermalforge_to_private_bin`,
//! `_finish_private_thermalforge_install` and `_bundled_thermalforge_path`.
//!
//! The default path copies the helper the macOS app bundles
//! (`MTPLX_BUNDLED_THERMALFORGE`), or else clones and builds `ThermalForge`
//! under `~/.mtplx/build` and copies the binary to `~/.mtplx/bin`, where
//! nothing outside MTPLX can remove it. Both end with the passwordless
//! sudoers rule for exactly that binary ([`crate::sudoers`]) and a live fan
//! test that ramps the fans and always gives them back. Homebrew is only an
//! explicit method.
//!
//! `git`, `swift` and `brew` come from the [`Config`]'s search path and every
//! path from the `Config`, so tests run all of this against stubs.

use std::fs::{self, File, FileTimes, Permissions};
use std::io;
use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::control::Profile;
use crate::probe::{os_error_text, run_probe_in, run_streaming};
use crate::sudoers::install_passwordless_sudoers_rule;
use crate::verified::VerifyOptions;
use crate::{Config, Thermal, py_str, py_str_repr, py_truthy};

/// The repository the source install clones.
pub const THERMALFORGE_GIT_URL: &str = "https://github.com/ProducerGuy/ThermalForge.git";

/// The Homebrew formula the `homebrew` method installs.
pub const THERMALFORGE_TAP: &str = "ProducerGuy/tap/thermalforge";

/// Python's `INSTALL_PREREQ_HINTS["swift"]`.
pub const PREREQ_SWIFT: &str = "Xcode command-line tools are required to build ThermalForge from source. Install them with:\n  xcode-select --install\nThen re-run `mtplx max --install`.";

/// Python's `INSTALL_PREREQ_HINTS["git"]`.
pub const PREREQ_GIT: &str = "git is required to clone ThermalForge. Install it with:\n  xcode-select --install\nThen re-run `mtplx max --install`.";

/// Python's `INSTALL_PREREQ_HINTS["brew"]`.
pub const PREREQ_BREW: &str = "Homebrew not found. Install it with:\n  /bin/bash -c \"$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\"\nThen re-run `mtplx max --install`.";

/// How long each step may run, as Python bounds it.
const GIT_PULL_TIMEOUT: Duration = Duration::from_secs(120);
const GIT_CLONE_TIMEOUT: Duration = Duration::from_secs(300);
const SWIFT_BUILD_TIMEOUT: Duration = Duration::from_secs(900);
const BREW_INSTALL_TIMEOUT: Duration = Duration::from_secs(600);
const DAEMON_INSTALL_TIMEOUT: Duration = Duration::from_secs(120);

/// Where `swift build -c release` leaves the binary, relative to the
/// checkout, in the order Python looks.
const BUILT_BINARY_CANDIDATES: [&str; 3] = [
    ".build/release/thermalforge",
    ".build/arm64-apple-macosx/release/thermalforge",
    ".build/x86_64-apple-macosx/release/thermalforge",
];

/// Which install path `install_thermal_control` takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallMethod {
    /// The app-bundled helper when there is one, else the source build. Never
    /// Homebrew: its formula has failed mid-build and installs into
    /// `/usr/local/bin`, which MTPLX cannot keep stable.
    Auto,
    /// `git clone` and `swift build` into `~/.mtplx`.
    Source,
    /// `brew install` the tap, then `sudo thermalforge install`.
    Homebrew,
}

impl InstallMethod {
    /// The method named exactly `auto`, `source` or `homebrew`.
    ///
    /// # Errors
    ///
    /// Python's `ValueError` text for any other name.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "auto" => Ok(Self::Auto),
            "source" => Ok(Self::Source),
            "homebrew" => Ok(Self::Homebrew),
            other => Err(format!("unknown install method: {other}")),
        }
    }

    /// The method's name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Source => "source",
            Self::Homebrew => "homebrew",
        }
    }
}

/// What `install_thermal_control` is asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstallOptions {
    /// The install path.
    pub method: InstallMethod,
    /// Whether the Homebrew path runs `sudo thermalforge install` (the other
    /// paths never install the daemon).
    pub install_daemon: bool,
    /// Whether `git`, `swift`, `brew` and `sudo` share this process's
    /// terminal (Python's `_run_streaming`) instead of having their output
    /// captured (`_run_probe`).
    pub streaming: bool,
    /// Whether stdin is a terminal, so the sudoers install may let `sudo`
    /// prompt ([`crate::sudoers::stdin_is_tty`]).
    pub stdin_tty: bool,
}

impl Default for InstallOptions {
    fn default() -> Self {
        Self {
            method: InstallMethod::Auto,
            install_daemon: true,
            streaming: true,
            stdin_tty: false,
        }
    }
}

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

/// Python truthiness of `value[key]`.
fn truthy_field(value: &Value, key: &str) -> bool {
    value.get(key).is_some_and(py_truthy)
}

/// Set `key` in a result object: in place when it is there (as Python's
/// item assignment keeps a key's position), else at the end.
fn set_field(value: &mut Value, key: &str, item: Value) {
    if let Value::Object(map) = value {
        map.insert(key.to_owned(), item);
    }
}

/// Whether `path` is a regular file (following symlinks) with an execute bit.
fn is_executable_file(path: &Path) -> bool {
    path.metadata()
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

/// Python's `posixpath.normpath` for an absolute path: empty and `.` parts
/// dropped, `..` taking one part back.
fn normpath(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    format!("/{}", parts.join("/"))
}

/// Python's `_bundled_thermalforge_path`: `MTPLX_BUNDLED_THERMALFORGE` with
/// `~` expanded and made absolute, when it names an executable file.
#[must_use]
pub fn bundled_thermalforge_path(config: &Config) -> Option<String> {
    let raw = config.bundled_thermalforge.as_deref()?;
    let home = text(&config.home);
    let home = home.trim_end_matches('/');
    let expanded = if raw == "~" {
        if home.is_empty() {
            "/".to_owned()
        } else {
            home.to_owned()
        }
    } else if let Some(rest) = raw.strip_prefix("~/") {
        format!("{home}/{rest}")
    } else {
        raw.to_owned()
    };
    let absolute = if expanded.starts_with('/') {
        expanded
    } else {
        let cwd = std::env::current_dir().ok()?;
        format!("{}/{expanded}", text(&cwd))
    };
    let normal = normpath(&absolute);
    is_executable_file(Path::new(&normal)).then_some(normal)
}

/// Python's `shutil.copy2(source, destination)` then
/// `os.chmod(destination, 0o755)`, failing with the `OSError` text Python
/// would print. A destination that is a directory receives the file under
/// the source's name, as `copy2` does, and the same file is refused before
/// anything is truncated.
fn copy_executable(source: &Path, destination: &Path) -> Result<(), String> {
    let target: PathBuf = if destination.is_dir() {
        destination.join(source.file_name().unwrap_or_default())
    } else {
        destination.to_path_buf()
    };
    if let (Ok(from), Ok(to)) = (fs::metadata(source), fs::metadata(&target))
        && from.dev() == to.dev()
        && from.ino() == to.ino()
    {
        return Err(format!(
            "{} and {} are the same file",
            py_str_repr(&text(source)),
            py_str_repr(&text(&target))
        ));
    }
    let mut input = File::open(source).map_err(|error| os_error_text(&error, Some(source)))?;
    let mut output = File::create(&target).map_err(|error| os_error_text(&error, Some(&target)))?;
    io::copy(&mut input, &mut output).map_err(|error| os_error_text(&error, None))?;
    // `copystat`: the source's permission bits and times.
    if let Ok(meta) = input.metadata() {
        let _ = output.set_permissions(Permissions::from_mode(meta.permissions().mode() & 0o7777));
        if let (Ok(accessed), Ok(modified)) = (meta.accessed(), meta.modified()) {
            let _ = output.set_times(
                FileTimes::new()
                    .set_accessed(accessed)
                    .set_modified(modified),
            );
        }
    }
    drop(output);
    fs::set_permissions(destination, Permissions::from_mode(0o755))
        .map_err(|error| os_error_text(&error, Some(destination)))
}

impl Thermal {
    /// Python's `install_thermal_control`: install `ThermalForge` by
    /// `options.method` and report `ok`, the method that worked, every step's
    /// result, one summary `message` and the detection afterwards.
    #[must_use]
    pub fn install_thermal_control(&self, options: &InstallOptions) -> Value {
        match options.method {
            InstallMethod::Homebrew => self.install_from_homebrew(*options),
            InstallMethod::Source | InstallMethod::Auto => self.install_from_source(*options),
        }
    }

    /// One install step: streamed or captured as `options` says, its result
    /// tagged with `step`. A captured step may run in `cwd`, which Python's
    /// `_run_probe` cannot (it raises `TypeError` there).
    fn run_step(
        &self,
        options: InstallOptions,
        command: &[String],
        timeout: Duration,
        cwd: Option<&Path>,
        step: &str,
    ) -> Value {
        let mut result = if options.streaming {
            run_streaming(&self.config, command, Some(timeout), cwd)
        } else {
            run_probe_in(&self.config, command, timeout, cwd)
        };
        set_field(&mut result, "step", json!(step));
        result
    }

    /// Python's `_finish_private_thermalforge_install`: the sudoers rule for
    /// exactly `~/.mtplx/bin/thermalforge`, then a live fan ramp that is
    /// always followed by a restore, whatever it showed.
    fn finish_private_install(
        &self,
        method: &str,
        mut steps: Vec<Value>,
        (install_label, failure_label): (&str, &str),
        options: InstallOptions,
    ) -> Value {
        self.clear_detection_cache();
        let detection = self.detect();

        // A rule scoped exactly to our binary: no other `thermalforge` gains
        // any privilege from it.
        let binary = text(&self.config.thermalforge_path());
        let mut sudoers =
            install_passwordless_sudoers_rule(&self.config, Some(&binary), options.stdin_tty);
        set_field(&mut sudoers, "step", json!("passwordless_sudoers"));
        let sudoers_ok = truthy_field(&sudoers, "ok");
        let sudoers_message = py_str(sudoers.get("message").unwrap_or(&Value::Null));
        steps.push(sudoers);
        if !sudoers_ok {
            return object(vec![
                ("ok", json!(false)),
                ("method", json!(method)),
                (
                    "message",
                    json!(format!(
                        "{install_label} at {binary}, but passwordless sudo could not be \
                         configured. Re-run `mtplx max --grant-sudo` after fixing the cause: \
                         {sudoers_message}"
                    )),
                ),
                ("steps", Value::Array(steps)),
                ("detection", detection),
            ]);
        }

        // Ramp, confirm the fans took it, then always restore, so a bad
        // install never leaves the fans blasting.
        let verify = self.set_thermal_profile_verified(
            Profile::Performance,
            &VerifyOptions::default(),
            None,
        );
        let _ = self.set_thermal_profile(Profile::Silent, false);
        let mut live = Map::new();
        live.insert("step".to_owned(), json!("live_fan_test"));
        if let Value::Object(fields) = &verify {
            for (key, item) in fields {
                if key != "raw" {
                    live.insert(key.clone(), item.clone());
                }
            }
        }
        steps.push(Value::Object(live));

        if !truthy_field(&verify, "ok") {
            let reason = py_str(verify.get("message").unwrap_or(&Value::Null));
            let action = verify.get("actionable").map_or_else(String::new, py_str);
            return object(vec![
                ("ok", json!(false)),
                ("method", json!(method)),
                (
                    "message",
                    json!(format!(
                        "{failure_label}, but the live fan-ramp test did not register at the \
                         daemon. Reason: {reason}. Action: {action}"
                    )),
                ),
                ("steps", Value::Array(steps)),
                ("detection", detection),
            ]);
        }

        object(vec![
            ("ok", json!(true)),
            ("method", json!(method)),
            ("binary", json!(binary)),
            (
                "message",
                json!(format!(
                    "ThermalForge installed at {binary} and verified live (fans ramped and \
                     restored). MAX mode is ready."
                )),
            ),
            ("steps", Value::Array(steps)),
            ("detection", detection),
        ])
    }

    /// Python's `_copy_thermalforge_to_private_bin`: copy `source` to
    /// `~/.mtplx/bin/thermalforge`, mode 0755, recording `step`; the failure
    /// result when it cannot (Python's `os.makedirs` would raise instead).
    fn copy_to_private_bin(
        &self,
        source: &str,
        steps: &mut Vec<Value>,
        step: &str,
    ) -> Option<Value> {
        let destination = self.config.thermalforge_path();
        let copied = fs::create_dir_all(self.config.thermalforge_dir())
            .map_err(|error| os_error_text(&error, Some(&self.config.thermalforge_dir())))
            .and_then(|()| copy_executable(Path::new(source), &destination));
        if let Err(error) = copied {
            return Some(object(vec![
                ("ok", json!(false)),
                ("step", json!(step)),
                (
                    "message",
                    json!(format!(
                        "Could not copy thermalforge to {}: {error}",
                        text(&destination)
                    )),
                ),
                ("steps", Value::Array(steps.clone())),
                ("detection", self.detect()),
            ]));
        }
        steps.push(object(vec![
            ("step", json!(step)),
            ("ok", json!(true)),
            ("src", json!(source)),
            ("dst", json!(text(&destination))),
        ]));
        None
    }

    /// Python's `_install_from_bundled`: copy the app's helper, then finish.
    fn install_from_bundled(&self, bundled: &str, options: InstallOptions) -> Value {
        let mut steps = Vec::new();
        if let Some(mut failure) =
            self.copy_to_private_bin(bundled, &mut steps, "copy_bundled_to_mtplx_bin")
        {
            set_field(&mut failure, "method", json!("bundled"));
            return failure;
        }
        self.finish_private_install(
            "bundled",
            steps,
            (
                "ThermalForge copied from the MTPLX app bundle",
                "ThermalForge is copied from the MTPLX app bundle and sudoers is configured",
            ),
            options,
        )
    }

    /// A prerequisite that is not on the search path.
    fn missing_prereq(&self, tool: &str, hint: &str) -> Value {
        object(vec![
            ("ok", json!(false)),
            ("step", json!(format!("prereq_{tool}"))),
            ("needs_prereq", json!(tool)),
            ("message", json!(hint)),
            ("steps", json!([])),
            ("detection", self.detect()),
        ])
    }

    /// A step failure that ends the install.
    fn step_failure(&self, step: &str, message: &str, steps: Vec<Value>) -> Value {
        object(vec![
            ("ok", json!(false)),
            ("step", json!(step)),
            ("message", json!(message)),
            ("steps", Value::Array(steps)),
            ("detection", self.detect()),
        ])
    }

    /// Python's `_install_from_source`: the bundled helper when there is
    /// one, else `git clone` (or `pull`) and `swift build` under
    /// `~/.mtplx/build`, the binary copied to `~/.mtplx/bin`. Upstream's
    /// installer is never run: it would install into `/usr/local/bin` and
    /// lock a launchd daemon to that path.
    fn install_from_source(&self, options: InstallOptions) -> Value {
        let mut steps: Vec<Value> = Vec::new();

        if let Some(bundled) = bundled_thermalforge_path(&self.config) {
            return self.install_from_bundled(&bundled, options);
        }
        let Some(git) = self.config.which("git") else {
            return self.missing_prereq("git", PREREQ_GIT);
        };
        let Some(swift) = self.config.which("swift") else {
            return self.missing_prereq("swift", PREREQ_SWIFT);
        };

        let build_dir = self.config.thermalforge_build_dir();
        if let Some(parent) = build_dir.parent() {
            // Python's `os.makedirs` raises here; a failure shows in the
            // clone instead.
            let _ = fs::create_dir_all(parent);
        }

        if let Err(failure) = self.checkout_thermalforge(options, &git, &build_dir, &mut steps) {
            return failure;
        }
        let built_binary = match self.build_thermalforge(options, &swift, &build_dir, &mut steps) {
            Ok(built_binary) => built_binary,
            Err(failure) => return failure,
        };

        if let Some(mut failure) =
            self.copy_to_private_bin(&text(&built_binary), &mut steps, "copy_to_mtplx_bin")
        {
            set_field(&mut failure, "method", json!("source"));
            return failure;
        }
        self.finish_private_install(
            "source",
            steps,
            (
                "ThermalForge built and copied",
                "ThermalForge is built and sudoers is configured",
            ),
            options,
        )
    }

    /// `_install_from_source`'s checkout: `git pull --ff-only` an existing
    /// clone (wiped when the pull fails), then `git clone --depth 1` when
    /// there is none. The failure result when the clone fails.
    fn checkout_thermalforge(
        &self,
        options: InstallOptions,
        git: &Path,
        build_dir: &Path,
        steps: &mut Vec<Value>,
    ) -> Result<(), Value> {
        let build_text = text(build_dir);
        if build_dir.join(".git").is_dir() {
            let command = [
                text(git),
                "-C".to_owned(),
                build_text.clone(),
                "pull".to_owned(),
                "--ff-only".to_owned(),
            ];
            let pull = self.run_step(options, &command, GIT_PULL_TIMEOUT, None, "git_pull");
            let pulled = truthy_field(&pull, "ok");
            steps.push(pull);
            if !pulled {
                // The working tree may be dirty: wipe it and clone again.
                let _ = fs::remove_dir_all(build_dir);
            }
        }

        if !build_dir.join(".git").is_dir() {
            let command = [
                text(git),
                "clone".to_owned(),
                "--depth".to_owned(),
                "1".to_owned(),
                THERMALFORGE_GIT_URL.to_owned(),
                build_text,
            ];
            let clone = self.run_step(options, &command, GIT_CLONE_TIMEOUT, None, "git_clone");
            let cloned = truthy_field(&clone, "ok");
            steps.push(clone);
            if !cloned {
                return Err(self.step_failure(
                    "git_clone",
                    &format!(
                        "git clone of {THERMALFORGE_GIT_URL} failed. Check your network \
                         connection and re-run `mtplx max --install`."
                    ),
                    std::mem::take(steps),
                ));
            }
        }
        Ok(())
    }

    /// `_install_from_source`'s build: `swift build -c release` in the
    /// checkout, then the first built binary candidate that exists. The
    /// failure result when the build fails or leaves no binary.
    fn build_thermalforge(
        &self,
        options: InstallOptions,
        swift: &Path,
        build_dir: &Path,
        steps: &mut Vec<Value>,
    ) -> Result<PathBuf, Value> {
        let command = [
            text(swift),
            "build".to_owned(),
            "-c".to_owned(),
            "release".to_owned(),
        ];
        let swift_build = self.run_step(
            options,
            &command,
            SWIFT_BUILD_TIMEOUT,
            Some(build_dir),
            "swift_build",
        );
        let swift_ok = truthy_field(&swift_build, "ok");
        steps.push(swift_build);
        if !swift_ok {
            return Err(self.step_failure(
                "swift_build",
                "swift build failed. The most common cause is incomplete Xcode command-line \
                 tools. Run `xcode-select --install` and re-run `mtplx max --install`.",
                std::mem::take(steps),
            ));
        }

        BUILT_BINARY_CANDIDATES
            .iter()
            .map(|candidate| build_dir.join(candidate))
            .find(|candidate| candidate.is_file())
            .ok_or_else(|| {
                self.step_failure(
                    "post_build_locate",
                    &format!(
                        "swift build reported success but no thermalforge binary was produced. \
                         Re-run `mtplx max --install` after deleting {}.",
                        text(build_dir)
                    ),
                    std::mem::take(steps),
                )
            })
    }

    /// Python's `_install_from_homebrew`: `brew install` the tap, then (unless
    /// `install_daemon` is off) `sudo thermalforge install`. A daemon that
    /// does not install still leaves a working CLI, so that is `ok`.
    fn install_from_homebrew(&self, options: InstallOptions) -> Value {
        let mut steps: Vec<Value> = Vec::new();
        let Some(brew) = self.config.which("brew") else {
            return self.missing_prereq("brew", PREREQ_BREW);
        };

        let command = [
            text(&brew),
            "install".to_owned(),
            THERMALFORGE_TAP.to_owned(),
        ];
        let install = self.run_step(
            options,
            &command,
            BREW_INSTALL_TIMEOUT,
            None,
            "brew_install",
        );
        let installed = truthy_field(&install, "ok");
        steps.push(install);
        if !installed {
            return self.step_failure(
                "brew_install",
                &format!(
                    "`brew install {THERMALFORGE_TAP}` failed. The upstream formula has been \
                     flaky; try the source path: `mtplx max --install` (auto) usually falls \
                     back to source."
                ),
                steps,
            );
        }

        self.clear_detection_cache();
        let detection = self.detect();
        if !truthy_field(&detection, "available") {
            return object(vec![
                ("ok", json!(false)),
                ("step", json!("post_install_detect")),
                (
                    "message",
                    json!(
                        "thermalforge installed via brew but the CLI is not on PATH. Open a \
                         new terminal (or `hash -r`) and re-run."
                    ),
                ),
                ("steps", Value::Array(steps)),
                ("detection", detection),
            ]);
        }

        if !options.install_daemon {
            return object(vec![
                ("ok", json!(true)),
                ("daemon_ok", Value::Null),
                (
                    "message",
                    json!(
                        "ThermalForge CLI installed. To enable fan control without a password \
                         every time, run: sudo thermalforge install"
                    ),
                ),
                ("steps", Value::Array(steps)),
                ("detection", detection),
            ]);
        }

        self.install_homebrew_daemon(options, steps, detection)
    }

    /// `_install_from_homebrew`'s daemon step: `sudo <thermalforge> install`.
    /// A daemon that does not install still leaves a working CLI, so both
    /// results are `ok`; `daemon_ok` tells them apart.
    fn install_homebrew_daemon(
        &self,
        options: InstallOptions,
        mut steps: Vec<Value>,
        detection: Value,
    ) -> Value {
        let daemon_path = detection
            .get("selected")
            .filter(|selected| py_truthy(selected))
            .and_then(|selected| selected.get("path"))
            .filter(|path| py_truthy(path))
            .map_or_else(|| "thermalforge".to_owned(), py_str);
        let command = ["sudo".to_owned(), daemon_path, "install".to_owned()];
        let daemon = self.run_step(
            options,
            &command,
            DAEMON_INSTALL_TIMEOUT,
            None,
            "sudo_thermalforge_install",
        );
        let daemon_ok = truthy_field(&daemon, "ok");
        steps.push(daemon);
        if !daemon_ok {
            return object(vec![
                ("ok", json!(true)),
                ("daemon_ok", json!(false)),
                (
                    "message",
                    json!(
                        "ThermalForge CLI installed, but the daemon setup (`sudo thermalforge \
                         install`) did not complete. MAX mode still works but will ask for \
                         your password each run."
                    ),
                ),
                ("steps", Value::Array(steps)),
                ("detection", detection),
            ]);
        }

        object(vec![
            ("ok", json!(true)),
            ("daemon_ok", json!(true)),
            ("method", json!("homebrew")),
            (
                "message",
                json!("ThermalForge installed and ready. MAX mode will ramp the fans."),
            ),
            ("steps", Value::Array(steps)),
            ("detection", detection),
        ])
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn config_from(entries: &[(&str, String)]) -> Config {
        let map: HashMap<String, String> = entries
            .iter()
            .map(|(key, value)| ((*key).to_string(), value.clone()))
            .collect();
        Config::from_lookup(|key| map.get(key).cloned())
    }

    #[test]
    fn methods_parse_as_python_names_them() {
        assert_eq!(InstallMethod::parse("auto"), Ok(InstallMethod::Auto));
        assert_eq!(InstallMethod::parse("source"), Ok(InstallMethod::Source));
        assert_eq!(
            InstallMethod::parse("homebrew"),
            Ok(InstallMethod::Homebrew)
        );
        assert_eq!(
            InstallMethod::parse("pip"),
            Err("unknown install method: pip".to_owned())
        );
        assert_eq!(InstallMethod::Homebrew.as_str(), "homebrew");
    }

    #[test]
    fn normpath_collapses_like_python() {
        assert_eq!(normpath("/a/./b//c/../d"), "/a/b/d");
        assert_eq!(normpath("/../x"), "/x");
        assert_eq!(normpath("/"), "/");
    }

    #[test]
    fn the_bundled_helper_must_be_an_executable_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_string_lossy().into_owned();
        let helper = dir.path().join("helper");
        fs::write(&helper, b"#!/bin/sh\n").expect("helper");
        let with = |raw: &str| {
            config_from(&[
                ("HOME", home.clone()),
                ("MTPLX_BUNDLED_THERMALFORGE", raw.to_owned()),
            ])
        };
        fs::set_permissions(&helper, Permissions::from_mode(0o644)).expect("chmod");
        assert_eq!(bundled_thermalforge_path(&with("~/helper")), None);
        fs::set_permissions(&helper, Permissions::from_mode(0o755)).expect("chmod");
        let expected = Some(text(&helper));
        assert_eq!(bundled_thermalforge_path(&with("~/helper")), expected);
        assert_eq!(
            bundled_thermalforge_path(&with(&format!("{home}/./x/../helper"))),
            expected
        );
        assert_eq!(bundled_thermalforge_path(&with("~")), None, "a directory");
        assert_eq!(bundled_thermalforge_path(&config_from(&[])), None);
    }

    #[test]
    fn copying_refuses_the_same_file_and_names_the_failing_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("source");
        fs::write(&source, b"binary").expect("source");
        let same = copy_executable(&source, &source).expect_err("same file");
        assert_eq!(
            same,
            format!("'{0}' and '{0}' are the same file", source.display())
        );
        assert_eq!(
            fs::read(&source).expect("source"),
            b"binary",
            "not truncated"
        );

        let destination = dir.path().join("bin/thermalforge");
        let missing = copy_executable(&source, &destination).expect_err("no directory");
        assert_eq!(
            missing,
            format!(
                "[Errno 2] No such file or directory: '{}'",
                destination.display()
            )
        );
        fs::create_dir(dir.path().join("bin")).expect("bin");
        copy_executable(&source, &destination).expect("copy");
        let mode = fs::metadata(&destination)
            .expect("copied")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o755);
        assert_eq!(fs::read(&destination).expect("copied"), b"binary");
    }
}
