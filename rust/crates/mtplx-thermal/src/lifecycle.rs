//! The lease cleanup that gives the fans back when a max hold ends: the port
//! of `mtplx/thermal.py`'s `_spawn_thermal_sidecar`,
//! `install_max_lifecycle_hooks` and `open_thermalforge_app`.
//!
//! [`MaxLifecycle::install`] writes a new max marker (a fresh owner token),
//! starts the detached fan-restore sidecar that watches this process, and
//! returns the cleanup. The cleanup gives the fans back to Apple's curve only
//! while this lease still owns the marker and no reload handoff is pending,
//! and removes the marker only once the restore is verified.
//!
//! Python also registers the cleanup with `atexit` and on SIGINT, SIGTERM and
//! SIGHUP. A library cannot own a process's signals, so here every installed
//! lifecycle joins a process-wide list instead, and the binary calls
//! [`run_exit_cleanups`] on its way out (after a signal or a normal stop).
//! The sidecar covers the deaths no handler sees (SIGKILL, a closed terminal).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::marker::{MarkerLock, has_active_reload_handoff, read_unlocked, unix_now};
use crate::verified::RestoreOptions;
use crate::{Thermal, forbidden_receipt, py_truthy, run_probe};

/// Starts the fan-restore sidecar with the given arguments (everything after
/// the program: `--parent-pid`, `--binary`, `--marker` and maybe
/// `--owner-token`) and reports whether it started.
pub type SidecarSpawner = Arc<dyn Fn(&[String]) -> bool + Send + Sync>;

/// Where `open_thermalforge_app` looks for the menu-bar app.
pub const THERMALFORGE_APP: &str = "/Applications/ThermalForge.app";

/// A [`SidecarSpawner`] that runs `program` with `leading` arguments, then
/// the sidecar's own, with stdin, stdout and stderr on `/dev/null`. A thread
/// waits on each child so an ended sidecar leaves no zombie. The sidecar
/// moves itself into its own session ([`crate::sidecar::detach_from_terminal`]),
/// so the parent's terminal closing does not take it down too.
#[must_use]
pub fn command_spawner(program: PathBuf, leading: Vec<String>) -> SidecarSpawner {
    Arc::new(move |args: &[String]| {
        let spawned = Command::new(&program)
            .args(&leading)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        match spawned {
            Ok(mut child) => {
                let _ = thread::Builder::new()
                    .name("mtplx-sidecar-reaper".to_owned())
                    .spawn(move || {
                        let _ = child.wait();
                    });
                true
            }
            Err(_) => false,
        }
    })
}

/// Python's exception text from one of [`run_probe`]'s failure receipts:
/// the `stderr` after its `ExceptionName: ` prefix.
pub(crate) fn exception_text(stderr: &str) -> &str {
    stderr.split_once(": ").map_or(stderr, |(_, rest)| rest)
}

/// The launcher a [`Thermal`] without its own uses (the binary's
/// `thermal-sidecar` command, once the binary sets it).
static DEFAULT_SIDECAR: OnceLock<SidecarSpawner> = OnceLock::new();

/// Sets the process's sidecar launcher, used by every [`Thermal`] that was
/// not given one with [`Thermal::with_sidecar`]. The first call wins;
/// whether this one did.
pub fn set_default_sidecar(spawner: SidecarSpawner) -> bool {
    DEFAULT_SIDECAR.set(spawner).is_ok()
}

/// Every installed lifecycle not yet cleaned up, newest last.
static EXIT_CLEANUPS: Mutex<Vec<Arc<MaxLifecycle>>> = Mutex::new(Vec::new());

/// Runs the cleanup of every installed lifecycle, newest first (Python's
/// `atexit` order), and returns their results. The binary calls this when it
/// exits, on a signal or a normal stop; an already cleaned lifecycle answers
/// `already_cleaned`.
pub fn run_exit_cleanups() -> Vec<Value> {
    let hooks = std::mem::take(&mut *EXIT_CLEANUPS.lock().unwrap_or_else(PoisonError::into_inner));
    hooks.iter().rev().map(|hook| hook.cleanup()).collect()
}

/// One max lease: its owner token and the cleanup that ends it.
pub struct MaxLifecycle {
    thermal: Arc<Thermal>,
    owner_token: Option<String>,
    sidecar_args: Option<Vec<String>>,
    cleaned: AtomicBool,
}

impl MaxLifecycle {
    /// Python's `install_max_lifecycle_hooks`: write a new max marker owned
    /// by this process, start the sidecar that restores the fans if this
    /// process dies, and register the cleanup to run at exit.
    #[must_use]
    pub fn install(thermal: &Arc<Thermal>) -> Arc<Self> {
        let owner_token = thermal.write_max_marker(None);
        let sidecar_args = thermal.spawn_thermal_sidecar(owner_token.as_deref());
        let hook = Arc::new(Self {
            thermal: Arc::clone(thermal),
            owner_token,
            sidecar_args,
            cleaned: AtomicBool::new(false),
        });
        let mut registry = EXIT_CLEANUPS.lock().unwrap_or_else(PoisonError::into_inner);
        registry.retain(|other| !other.is_cleaned());
        registry.push(Arc::clone(&hook));
        hook
    }

    /// The lease's owner token, or `None` when the marker could not be
    /// written (the cleanup then restores without checking ownership).
    #[must_use]
    pub fn owner_token(&self) -> Option<&str> {
        self.owner_token.as_deref()
    }

    /// The arguments the sidecar was started with, or `None` when none was.
    #[must_use]
    pub fn sidecar_args(&self) -> Option<&[String]> {
        self.sidecar_args.as_deref()
    }

    /// Whether the cleanup has run.
    #[must_use]
    pub fn is_cleaned(&self) -> bool {
        self.cleaned.load(Ordering::SeqCst)
    }

    /// The cleanup (Python's `cleanup` closure). It runs once: later calls
    /// answer `already_cleaned`. It leaves the fans alone when a newer lease
    /// owns the marker (or the marker is gone) and while a reload handoff is
    /// pending; otherwise it restores the fans and removes the marker once
    /// the restore is verified. The marker lock is held throughout.
    pub fn cleanup(&self) -> Value {
        if self.cleaned.swap(true, Ordering::SeqCst) {
            return json!({"ok": true, "already_cleaned": true});
        }
        let path = self.thermal.config().max_marker_path();
        let _lock = MarkerLock::take(&path);
        let marker = read_unlocked(&path).unwrap_or(Value::Null);
        if let Some(token) = self
            .owner_token
            .as_deref()
            .filter(|token| !token.is_empty())
            && (!py_truthy(&marker) || marker.get("owner_token") != Some(&json!(token)))
        {
            return json!({"ok": true, "skipped": true, "reason": "max_owner_changed"});
        }
        if has_active_reload_handoff(&marker, unix_now()) {
            return json!({"ok": true, "skipped": true, "reason": "reload_handoff_active"});
        }
        let restore = self
            .thermal
            .restore_thermal_profile_verified(&RestoreOptions::default(), None);
        if py_truthy(restore.get("ok").unwrap_or(&Value::Null)) && path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        restore
    }
}

impl Thermal {
    /// Python's `_spawn_thermal_sidecar`: start the watchdog that restores
    /// the fans the moment this process is gone, while `owner_token`'s lease
    /// still owns them. Returns the arguments it was started with, or `None`
    /// when live control is forbidden, no `thermalforge` binary is detected,
    /// no launcher is set or the launch failed.
    pub(crate) fn spawn_thermal_sidecar(&self, owner_token: Option<&str>) -> Option<Vec<String>> {
        if self.config.forbid_live {
            return None;
        }
        let detection = self.detect();
        let binary = detection
            .get("selected")
            .filter(|selected| py_truthy(selected))?
            .get("path")
            .and_then(Value::as_str)
            .filter(|path| !path.is_empty())?
            .to_owned();
        let mut args = vec![
            "--parent-pid".to_owned(),
            std::process::id().to_string(),
            "--binary".to_owned(),
            binary,
            "--marker".to_owned(),
            self.config.max_marker_path().to_string_lossy().into_owned(),
        ];
        if let Some(token) = owner_token.filter(|token| !token.is_empty()) {
            args.extend(["--owner-token".to_owned(), token.to_owned()]);
        }
        let spawner = self.sidecar.as_ref().or_else(|| DEFAULT_SIDECAR.get())?;
        spawner(&args).then_some(args)
    }

    /// Python's `open_thermalforge_app`: `open -g` the `ThermalForge`
    /// menu-bar app, which wakes its daemon.
    #[must_use]
    pub fn open_thermalforge_app(&self) -> Value {
        if self.config.forbid_live {
            return forbidden_receipt(Map::new());
        }
        if !Path::new(THERMALFORGE_APP).is_dir() {
            return json!({"ok": false, "message": format!("{THERMALFORGE_APP} not found")});
        }
        let command = [
            "open".to_owned(),
            "-g".to_owned(),
            THERMALFORGE_APP.to_owned(),
        ];
        let receipt = run_probe(&self.config, &command, Duration::from_secs(5));
        if receipt.get("returncode").is_some_and(Value::is_null) {
            let stderr = receipt.get("stderr").and_then(Value::as_str).unwrap_or("");
            return json!({
                "ok": false,
                "message": format!("failed to open: {}", exception_text(stderr)),
            });
        }
        json!({"ok": true, "message": format!("opened {THERMALFORGE_APP}")})
    }
}
