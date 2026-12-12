//! Starting and stopping an `mtplx-rs serve` process from the window. Its
//! output goes to `~/.mtplx/logs/mtplx-app-serve.log`; stopping sends
//! `SIGINT` (the server's graceful shutdown), then kills after a grace period.

use std::fs::File;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How to start the server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    /// The pack path or model name `serve` takes.
    pub model: String,
    /// The port to listen on.
    pub port: u16,
    /// MTP drafts a round; 0 decodes one token at a time.
    pub mtp_depth: usize,
}

/// The server process this window started, if any.
#[derive(Clone, Default)]
pub struct ServerProcess {
    child: Arc<Mutex<Option<Child>>>,
}

/// The `mtplx-rs` binary: `MTPLX_RS_BIN`, else beside this executable, else
/// on `PATH`.
pub fn binary() -> PathBuf {
    if let Some(path) = std::env::var_os("MTPLX_RS_BIN") {
        return PathBuf::from(path);
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("mtplx-rs")))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("mtplx-rs"))
}

/// Where the server's output goes.
pub fn log_path() -> PathBuf {
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    home.join(".mtplx/logs/mtplx-app-serve.log")
}

/// The last `lines` lines of the server's log.
pub fn log_tail(lines: usize) -> String {
    let text = std::fs::read_to_string(log_path()).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

impl ServerProcess {
    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Child>> {
        self.child.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the process this window started is still running.
    pub fn running(&self) -> bool {
        let mut child = self.lock();
        match child.as_mut().map(Child::try_wait) {
            Some(Ok(None)) => true,
            Some(_) => {
                *child = None;
                false
            }
            None => false,
        }
    }

    /// Start `mtplx-rs serve` for `launch`.
    ///
    /// # Errors
    ///
    /// A process is already running, or it cannot be started.
    pub fn start(&self, launch: &Launch) -> Result<(), String> {
        if self.running() {
            return Err("a server this window started is still running".into());
        }
        let log = log_path();
        if let Some(dir) = log.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let out = File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
        let err = out.try_clone().map_err(|e| e.to_string())?;
        let binary = binary();
        let child = Command::new(&binary)
            .arg("serve")
            .arg("--pack")
            .arg(&launch.model)
            .args(["--port", &launch.port.to_string()])
            .args(["--mtp-depth", &launch.mtp_depth.to_string()])
            // The server stops when this app is gone, even after a crash.
            .env("MTPLX_APP_PARENT_PID", std::process::id().to_string())
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .spawn()
            .map_err(|e| format!("{}: {e}", binary.display()))?;
        *self.lock() = Some(child);
        Ok(())
    }

    /// Stop the process: `SIGINT`, then a kill after five seconds.
    pub fn stop(&self) {
        let Some(mut child) = self.lock().take() else {
            return;
        };
        let _ = Command::new("/bin/kill")
            .args(["-INT", &child.id().to_string()])
            .status();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}
