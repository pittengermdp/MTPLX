//! `MTPLX_APP_PARENT_PID`: the app that started `serve`. The server stops
//! when that process is gone, so an app that quits, is force-quit or crashes
//! leaves no server behind (Python's `_app_parent_pid_from_env` and
//! `_pid_is_alive`, `mtplx/commands/public.py`).

use std::process::{Command, Stdio};
use std::time::Duration;

/// The app's pid from the environment: a number above 1 that is not this
/// process.
pub fn app_parent_pid() -> Option<u32> {
    let pid: u32 = std::env::var("MTPLX_APP_PARENT_PID")
        .ok()?
        .trim()
        .parse()
        .ok()?;
    (pid > 1 && pid != std::process::id()).then_some(pid)
}

/// Whether `pid` is a live process and not a zombie, from `ps -o stat=`. A
/// `ps` that cannot run counts as alive, so the server never stops on a
/// failed check.
fn is_alive(pid: u32) -> bool {
    match Command::new("/bin/ps")
        .args(["-p", &pid.to_string(), "-o", "stat="])
        .stderr(Stdio::null())
        .output()
    {
        Ok(output) => {
            output.status.success() && !String::from_utf8_lossy(&output.stdout).contains('Z')
        }
        Err(_) => true,
    }
}

/// Resolves once `pid` is gone, checking every second.
pub async fn parent_gone(pid: u32) {
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let alive = tokio::task::spawn_blocking(move || is_alive(pid))
            .await
            .unwrap_or(true);
        if !alive {
            eprintln!("mtplx-rs: the app that started this server (pid {pid}) is gone; stopping");
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_process_is_alive_and_a_spent_pid_is_not() {
        assert!(is_alive(std::process::id()));
        let mut child = Command::new("/usr/bin/true").spawn().expect("true runs");
        let pid = child.id();
        child.wait().expect("true exits");
        assert!(!is_alive(pid));
    }
}
