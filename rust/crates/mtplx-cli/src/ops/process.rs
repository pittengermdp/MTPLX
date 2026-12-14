//! The local-process facts `stop` checks before it signals anything:
//! which pids listen on a port (`lsof`, Python's `listening_process_ids`),
//! a process's start time and command (`ps`, Python's `_process_identity`),
//! and `kill(2)`.

use std::collections::BTreeSet;
use std::io::Read as _;
use std::net::{IpAddr, ToSocketAddrs as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Why `kill(2)` failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KillError {
    /// `ESRCH`: no such process.
    Gone,
    /// `EPERM`: it belongs to another user.
    Denied,
    /// Any other errno.
    Other(i32),
}

/// Sends `signal` to `pid`. A pid that does not fit `pid_t` is `EINVAL`.
pub fn kill(pid: i64, signal: i32) -> Result<(), KillError> {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return Err(KillError::Other(libc::EINVAL));
    };
    // SAFETY: kill(2) takes two integers and reads or writes no memory of
    // ours; the caller has checked the pid against the listening socket.
    let rc = unsafe { libc::kill(pid, signal) };
    if rc == 0 {
        return Ok(());
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::ESRCH) => Err(KillError::Gone),
        Some(libc::EPERM) => Err(KillError::Denied),
        other => Err(KillError::Other(other.unwrap_or(0))),
    }
}

/// Runs `program args`, giving up (and killing it) after `limit`. `None`
/// when it cannot start or runs too long; else its exit success and stdout.
fn run(program: &Path, args: &[&str], limit: Duration) -> Option<(bool, String)> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    // Read on another thread, so a full pipe never stalls the child.
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stdout.read_to_string(&mut text);
        text
    });
    let deadline = Instant::now() + limit;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let text = reader.join().unwrap_or_default();
    status.map(|s| (s.success(), text))
}

/// `name` in each `PATH` directory, the first that is a file.
fn which(name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
}

fn unbracket(text: &str) -> &str {
    text.strip_prefix('[')
        .and_then(|t| t.strip_suffix(']'))
        .unwrap_or(text)
}

/// `ip`, plus its IPv4 form when it is IPv4-mapped.
fn with_mapped(ip: IpAddr) -> Vec<IpAddr> {
    match ip {
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => vec![ip, IpAddr::V4(v4)],
            None => vec![ip],
        },
        IpAddr::V4(_) => vec![ip],
    }
}

/// The local addresses `host` names, Python's `_resolve_target_local_ips`:
/// the wildcard binds stand for `127.0.0.1`, brackets and a `%zone` go, an
/// address is itself (plus its IPv4 form when mapped), and a name
/// resolves; `localhost` that does not resolve is `127.0.0.1` and `::1`.
pub fn target_ips(host: &str, port: u16) -> BTreeSet<IpAddr> {
    let trimmed = host.trim();
    let raw = if matches!(trimmed, "0.0.0.0" | "::") {
        "127.0.0.1"
    } else {
        trimmed
    };
    let raw = unbracket(raw);
    let raw = raw.split('%').next().unwrap_or_default().trim();
    if raw.is_empty() {
        return BTreeSet::new();
    }
    if let Ok(ip) = raw.parse::<IpAddr>() {
        return with_mapped(ip).into_iter().collect();
    }
    let resolved: BTreeSet<IpAddr> = (raw, port)
        .to_socket_addrs()
        .map(|addrs| addrs.flat_map(|a| with_mapped(a.ip())).collect())
        .unwrap_or_default();
    if resolved.is_empty() && raw.eq_ignore_ascii_case("localhost") {
        return [
            IpAddr::from([127, 0, 0, 1]),
            IpAddr::from([0, 0, 0, 0, 0, 0, 0, 1]),
        ]
        .into_iter()
        .collect();
    }
    resolved
}

/// An `lsof -F n` listening endpoint as (bind host, port), Python's
/// `_parse_lsof_listen_endpoint`: `[host]:port` or `host:port` split at the
/// last colon; a connection (`->`), a port that is not a positive integer
/// or an empty host is `None`.
pub fn parse_endpoint(name: &str) -> Option<(String, u16)> {
    let text = name.trim();
    if text.is_empty() || text.contains("->") {
        return None;
    }
    let (host, port) = match text.strip_prefix('[') {
        Some(rest) => rest.split_once("]:")?,
        None => text.rsplit_once(':')?,
    };
    let port: u16 = port.parse().ok().filter(|p| *p > 0)?;
    (!host.is_empty()).then(|| (host.to_owned(), port))
}

/// Whether a listener of `sock_type` bound to `bind` serves any of
/// `targets`, Python's `_listen_endpoint_matches_target_ips`.
pub fn endpoint_matches(sock_type: Option<&str>, bind: &str, targets: &BTreeSet<IpAddr>) -> bool {
    if targets.is_empty() {
        return false;
    }
    let bind = unbracket(bind.trim());
    let bind = bind.split('%').next().unwrap_or_default().trim();
    if bind.is_empty() {
        return false;
    }
    let has_v4 = targets.iter().any(IpAddr::is_ipv4);
    let has_v6 = targets.iter().any(IpAddr::is_ipv6);
    if bind == "*" {
        return match sock_type.map(|t| t.trim().to_lowercase()).as_deref() {
            Some("ipv4") => has_v4,
            // A dual-stack IPv6 wildcard may also take IPv4 connections.
            Some("ipv6") => has_v6 || has_v4,
            _ => true,
        };
    }
    let Ok(ip) = bind.parse::<IpAddr>() else {
        return false;
    };
    match ip {
        IpAddr::V4(v4) if v4.is_unspecified() => has_v4,
        IpAddr::V6(v6) if v6.is_unspecified() => has_v6 || has_v4,
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => targets.contains(&ip) || targets.contains(&IpAddr::V4(v4)),
            None => targets.contains(&ip),
        },
        IpAddr::V4(_) => targets.contains(&ip),
    }
}

/// The pids listening on `port` (and, with a host, serving its address)
/// from `lsof -nP -iTCP:<port> -sTCP:LISTEN -F ptn` output, Python's
/// `_parse_lsof_listening_pids`: each once, in first-match order.
pub fn parse_lsof(stdout: &str, port: u16, host: Option<&str>) -> Vec<i64> {
    let targets = host.map(|h| target_ips(h, port));
    let mut pids = Vec::new();
    let mut current_pid: Option<i64> = None;
    let mut current_type: Option<String> = None;
    for line in stdout.lines() {
        let mut chars = line.chars();
        let Some(tag) = chars.next() else { continue };
        let value = chars.as_str().trim();
        match tag {
            'p' => {
                current_type = None;
                current_pid = value.parse::<i64>().ok().filter(|p| *p > 1);
            }
            'f' => current_type = None,
            't' => current_type = Some(value.to_owned()),
            'n' => {
                let Some(pid) = current_pid else { continue };
                let Some((bind, bind_port)) = parse_endpoint(value) else {
                    continue;
                };
                if bind_port != port {
                    continue;
                }
                if targets
                    .as_ref()
                    .is_some_and(|t| !endpoint_matches(current_type.as_deref(), &bind, t))
                {
                    continue;
                }
                if !pids.contains(&pid) {
                    pids.push(pid);
                }
            }
            _ => {}
        }
    }
    pids
}

/// The pids listening on `port` for `host`, from `lsof` (10 s at most).
/// No `lsof`, or one that fails, gives none.
pub fn listening_pids(port: u16, host: Option<&str>) -> Vec<i64> {
    let system = Path::new("/usr/sbin/lsof");
    let Some(lsof) = system
        .is_file()
        .then(|| system.to_path_buf())
        .or_else(|| which("lsof"))
    else {
        return Vec::new();
    };
    let iface = format!("-iTCP:{port}");
    run(
        &lsof,
        &["-nP", &iface, "-sTCP:LISTEN", "-F", "ptn"],
        Duration::from_secs(10),
    )
    .map_or_else(Vec::new, |(_, stdout)| parse_lsof(&stdout, port, host))
}

/// A process's start time and command from `ps -o lstart=,command=`
/// output, Python's `_process_identity` parse: the first non-blank line;
/// with six or more fields the first five are the start time and the rest
/// is the command, else the line is the start time alone.
pub fn parse_identity(stdout: &str) -> (Option<String>, Option<String>) {
    let Some(line) = stdout.lines().map(str::trim).find(|l| !l.is_empty()) else {
        return (None, None);
    };
    let mut rest = line;
    let mut fields = Vec::with_capacity(5);
    while fields.len() < 5 {
        rest = rest.trim_start();
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        if end == 0 {
            break;
        }
        fields.push(&rest[..end]);
        rest = &rest[end..];
    }
    let command = rest.trim_start();
    if fields.len() == 5 && !command.is_empty() {
        (Some(fields.join(" ")), Some(command.to_owned()))
    } else {
        (Some(line.to_owned()), None)
    }
}

/// `pid`'s start time and command (5 s at most); `(None, None)` when `ps`
/// fails or prints nothing.
pub fn identity(pid: i64) -> (Option<String>, Option<String>) {
    match run(
        Path::new("/bin/ps"),
        &["-o", "lstart=,command=", "-p", &pid.to_string()],
        Duration::from_secs(5),
    ) {
        Some((true, stdout)) => parse_identity(&stdout),
        _ => (None, None),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::net::IpAddr;

    use super::{endpoint_matches, parse_endpoint, parse_identity, parse_lsof, target_ips};

    fn ips(list: &[&str]) -> BTreeSet<IpAddr> {
        list.iter().map(|s| s.parse().unwrap()).collect()
    }

    /// Python's `_parse_lsof_listen_endpoint` (measured).
    #[test]
    fn endpoints_parse_as_python() {
        let some = |h: &str| Some((h.to_owned(), 8091));
        assert_eq!(parse_endpoint("127.0.0.1:8091"), some("127.0.0.1"));
        assert_eq!(parse_endpoint("*:8091"), some("*"));
        assert_eq!(parse_endpoint("[::1]:8091"), some("::1"));
        assert_eq!(parse_endpoint("[::]:8091"), some("::"));
        assert_eq!(parse_endpoint("[fe80::1%lo0]:8091"), some("fe80::1%lo0"));
        assert_eq!(parse_endpoint("localhost:8091"), some("localhost"));
        for none in [
            "127.0.0.1:8091->127.0.0.1:5000",
            "8091",
            ":8091",
            "[::1]8091",
            "127.0.0.1:0",
            "127.0.0.1:x",
            "",
        ] {
            assert_eq!(parse_endpoint(none), None, "{none:?}");
        }
    }

    /// Python's `_listen_endpoint_matches_target_ips` (measured).
    #[test]
    fn listeners_match_as_python() {
        let cases: [(Option<&str>, &str, &[&str], bool); 15] = [
            (Some("IPv4"), "*", &["127.0.0.1"], true),
            (Some("IPv6"), "*", &["127.0.0.1"], true),
            (Some("IPv6"), "*", &["::1"], true),
            (Some("IPv4"), "*", &["::1"], false),
            (None, "*", &["::1"], true),
            (Some("IPv4"), "0.0.0.0", &["127.0.0.1"], true),
            (Some("IPv4"), "0.0.0.0", &["::1"], false),
            (Some("IPv6"), "::", &["127.0.0.1"], true),
            (Some("IPv4"), "127.0.0.1", &["127.0.0.1"], true),
            (Some("IPv4"), "127.0.0.2", &["127.0.0.1"], false),
            (Some("IPv6"), "[::1]", &["::1"], true),
            (Some("IPv6"), "::ffff:127.0.0.1", &["127.0.0.1"], true),
            (Some("IPv6"), "fe80::1%lo0", &["fe80::1"], true),
            (Some("IPv4"), "localhost", &["127.0.0.1"], false),
            (Some("IPv4"), "127.0.0.1", &[], false),
        ];
        for (kind, bind, targets, want) in cases {
            assert_eq!(
                endpoint_matches(kind, bind, &ips(targets)),
                want,
                "{kind:?} {bind} {targets:?}"
            );
        }
    }

    /// Python's `_resolve_target_local_ips` (measured).
    #[test]
    fn target_addresses_resolve_as_python() {
        assert_eq!(target_ips("127.0.0.1", 8091), ips(&["127.0.0.1"]));
        assert_eq!(target_ips("::1", 8091), ips(&["::1"]));
        assert_eq!(target_ips("0.0.0.0", 8091), ips(&["127.0.0.1"]));
        assert_eq!(target_ips("[::1]", 8091), ips(&["::1"]));
        assert_eq!(
            target_ips("::ffff:127.0.0.1", 8091),
            ips(&["127.0.0.1", "::ffff:127.0.0.1"])
        );
        let localhost = target_ips("localhost", 8091);
        assert!(localhost.contains(&"127.0.0.1".parse::<IpAddr>().unwrap()));
        assert!(target_ips("", 8091).is_empty());
    }

    /// Python's `_parse_lsof_listening_pids` on the same output (measured).
    #[test]
    fn lsof_output_parses_as_python() {
        let out = "p4242\nf7\ntIPv4\nn127.0.0.1:8091\nf8\ntIPv6\nn[::1]:8091\np99\nf3\ntIPv4\nn*:8092\nf4\ntIPv4\nn*:8091\np1\nf5\ntIPv4\nn*:8091\npabc\nn*:8091\np4242\nf9\ntIPv4\nn0.0.0.0:8091\np77\nf1\ntIPv4\nn10.0.0.5:8091\np55\nf1\ntIPv4\nn127.0.0.1:8091->127.0.0.1:60000\n";
        assert_eq!(parse_lsof(out, 8091, None), [4242, 99, 77]);
        assert_eq!(parse_lsof(out, 8091, Some("127.0.0.1")), [4242, 99]);
        assert_eq!(parse_lsof(out, 8091, Some("::1")), [4242]);
        assert_eq!(parse_lsof(out, 8091, Some("10.0.0.5")), [99, 4242, 77]);
        assert!(parse_lsof("", 8091, None).is_empty());
    }

    #[test]
    fn ps_identity_parses_as_python() {
        assert_eq!(
            parse_identity("Sat Dec 13 09:30:00 2026     /usr/bin/mtplx-rs  serve --pack x\n"),
            (
                Some("Sat Dec 13 09:30:00 2026".to_owned()),
                Some("/usr/bin/mtplx-rs  serve --pack x".to_owned())
            )
        );
        assert_eq!(
            parse_identity("\n  Sat Dec 13 09:30:00\n"),
            (Some("Sat Dec 13 09:30:00".to_owned()), None)
        );
        assert_eq!(parse_identity("  \n"), (None, None));
    }

    #[test]
    fn this_process_has_an_identity() {
        let (started, command) = super::identity(i64::from(std::process::id()));
        assert!(
            started.is_some() && command.is_some(),
            "{started:?} {command:?}"
        );
    }
}
