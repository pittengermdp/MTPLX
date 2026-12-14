//! Python's browser origin rules (`_normalize_origin`, `_parse_cors_origins`,
//! `_request_origin_is_own`, `_origin_is_allowlisted` and the same-origin-only
//! roots in `mtplx/server/openai.py`): which `Origin` values name this server,
//! which ones the operator allowlisted with `--cors-origin`, and which paths no
//! other origin may reach.
//!
//! Origins are parsed the way Python's `urllib.parse.urlsplit` splits them, so
//! the same strings are accepted and refused, with the same messages.

use std::fmt::Write as _;

/// The paths a cross-origin page never reaches, even from an allowlisted
/// origin: `/admin` and the browser sign-in routes, and everything under them.
const SAME_ORIGIN_ONLY_ROOTS: [&str; 2] = ["/admin", "/mtplx/browser-auth"];

/// An origin's scheme, host and port, as Python's `_normalize_origin` returns
/// them: the scheme and host lowercased, IPv6 hosts without brackets, and the
/// scheme's default port when the origin names none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Origin {
    /// The scheme, lowercased (`http`, `https`, `tauri`, ...).
    pub scheme: String,
    /// The host, lowercased, without IPv6 brackets.
    pub host: String,
    /// The port: the one written, else 443 for https, 80 for http, 0 for
    /// other schemes.
    pub port: u16,
}

impl Origin {
    /// The origin written as `_parse_cors_origins` stores it: IPv6 hosts in
    /// brackets, and no port when it is the scheme's default.
    #[must_use]
    pub fn canonical(&self) -> String {
        let host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if self.port == default_port(&self.scheme) {
            format!("{}://{host}", self.scheme)
        } else {
            format!("{}://{host}:{}", self.scheme, self.port)
        }
    }
}

/// 80 and 443 for the web schemes, 0 (no port) for app schemes such as
/// `tauri://`.
#[must_use]
pub fn default_port(scheme: &str) -> u16 {
    match scheme {
        "https" => 443,
        "http" => 80,
        _ => 0,
    }
}

/// Python's `str.strip()` set: Unicode whitespace plus the separators
/// U+001C to U+001F, which `str.isspace` also counts.
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `value` as Python's `repr` writes a string: single quotes unless it holds
/// a single quote and no double quote, with backslashes, the quote, `\n`,
/// `\r`, `\t` and other control characters escaped.
fn python_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if u32::from(c) < 0x20 || u32::from(c) == 0x7f => {
                let _ = write!(out, "\\x{:02x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// What `urlsplit` makes of a URL, as far as an origin needs it.
struct Split<'a> {
    scheme: String,
    netloc: &'a str,
    path: &'a str,
    query: &'a str,
    fragment: &'a str,
}

/// Python's `urllib.parse.urlsplit` for text that holds no tab, CR or LF
/// (the callers strip whitespace first, and an origin with one inside is
/// refused anyway).
fn urlsplit(url: &str) -> Result<Split<'_>, String> {
    let mut scheme = String::new();
    let mut rest = url;
    if let Some(colon) = url.find(':') {
        let head = &url[..colon];
        let first_alpha = head.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
        if colon > 0
            && first_alpha
            && head
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        {
            scheme = head.to_ascii_lowercase();
            rest = &url[colon + 1..];
        }
    }
    let mut netloc = "";
    if let Some(after) = rest.strip_prefix("//") {
        let end = after.find(['/', '?', '#']).unwrap_or(after.len());
        netloc = &after[..end];
        rest = &after[end..];
        if netloc.contains('[') != netloc.contains(']') {
            return Err("Invalid IPv6 URL".to_owned());
        }
    }
    let (rest, fragment) = rest.split_once('#').unwrap_or((rest, ""));
    let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
    Ok(Split {
        scheme,
        netloc,
        path,
        query,
        fragment,
    })
}

/// The netloc's user name and password (`None` without an `@`), its host and
/// its port text, as `SplitResult`'s `_userinfo` and `_hostinfo` split them.
fn netloc_parts(netloc: &str) -> (Option<&str>, Option<&str>, &str, Option<&str>) {
    let (user, password, hostinfo) = match netloc.rsplit_once('@') {
        Some((userinfo, hostinfo)) => match userinfo.split_once(':') {
            Some((user, password)) => (Some(user), Some(password), hostinfo),
            None => (Some(userinfo), None, hostinfo),
        },
        None => (None, None, netloc),
    };
    let (host, port) = match hostinfo.split_once('[') {
        Some((_, bracketed)) => {
            let (host, after) = bracketed.split_once(']').unwrap_or((bracketed, ""));
            (host, after.split_once(':').map_or("", |(_, port)| port))
        }
        None => hostinfo.split_once(':').unwrap_or((hostinfo, "")),
    };
    let port = (!port.is_empty()).then_some(port);
    (user, password, host, port)
}

/// An origin string as (scheme, host, port), or Python's error message for a
/// string that is not one: a wildcard, a bare host, a path, a query or
/// credentials are refused, while any RFC 3986 scheme (`tauri://localhost`,
/// `app://obsidian.md`) is accepted.
///
/// # Errors
///
/// The message Python's `_normalize_origin` raises for `value`.
pub fn normalize_origin(value: &str) -> Result<Origin, String> {
    let text = value.trim_matches(is_python_space).trim_end_matches('/');
    let split = urlsplit(text)?;
    let (user, password, host, port) = netloc_parts(split.netloc);
    let scheme_ok = split
        .scheme
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_lowercase());
    if !scheme_ok || host.is_empty() {
        return Err(format!(
            "not an origin (expected scheme://host[:port]): {}",
            python_repr(value)
        ));
    }
    let credentials =
        user.is_some_and(|u| !u.is_empty()) || password.is_some_and(|p| !p.is_empty());
    if !split.path.is_empty()
        || !split.query.is_empty()
        || !split.fragment.is_empty()
        || credentials
    {
        return Err(format!(
            "an origin has no path, query, or credentials: {}",
            python_repr(value)
        ));
    }
    let port = match port {
        None => default_port(&split.scheme),
        Some(text) if text.chars().all(|c| c.is_ascii_digit()) => text
            .parse::<u16>()
            .map_err(|_| "Port out of range 0-65535".to_owned())?,
        Some(text) => {
            return Err(format!(
                "Port could not be cast to integer value as {}",
                python_repr(text)
            ));
        }
    };
    Ok(Origin {
        scheme: split.scheme,
        host: host.to_lowercase(),
        port,
    })
}

/// The `--cors-origin` values, then `MTPLX_CORS_ORIGINS` (comma-separated),
/// each of which may itself hold several comma-separated origins, as
/// canonical origins in order without repeats.
///
/// # Errors
///
/// The first value that is not an origin, with Python's message.
pub fn parse_cors_origins(
    values: &[String],
    env_value: Option<&str>,
) -> Result<Vec<String>, String> {
    let env_items = env_value
        .unwrap_or_default()
        .split(',')
        .filter(|item| !item.trim_matches(is_python_space).is_empty());
    let mut origins: Vec<String> = Vec::new();
    for item in values.iter().map(String::as_str).chain(env_items) {
        for piece in item.split(',') {
            let piece = piece.trim_matches(is_python_space);
            if piece.is_empty() {
                continue;
            }
            let origin = normalize_origin(piece)?.canonical();
            if !origins.contains(&origin) {
                origins.push(origin);
            }
        }
    }
    Ok(origins)
}

/// Whether `origin` is the very origin the client used to reach the server:
/// the request's own scheme and `Host` header. So localhost, 127.0.0.1,
/// `[::1]`, a LAN address and a TLS proxy that keeps `Host` all count, each
/// for itself.
#[must_use]
pub fn request_origin_is_own(origin: &str, scheme: &str, host_header: Option<&str>) -> bool {
    let Some(host) = host_header.filter(|host| !host.is_empty()) else {
        return false;
    };
    let own = format!("{scheme}://{}", host.trim_matches(is_python_space));
    match (normalize_origin(origin), normalize_origin(&own)) {
        (Ok(theirs), Ok(ours)) => theirs == ours,
        _ => false,
    }
}

/// Whether `origin` is one of the `allowlist`'s origins.
#[must_use]
pub fn origin_is_allowlisted(origin: &str, allowlist: &[String]) -> bool {
    let Ok(wanted) = normalize_origin(origin) else {
        return false;
    };
    allowlist
        .iter()
        .filter_map(|allowed| normalize_origin(allowed).ok())
        .any(|allowed| allowed == wanted)
}

/// Whether `path` is one only the server's own pages may reach: `/admin`,
/// `/mtplx/browser-auth` and the paths under them.
#[must_use]
pub fn path_is_same_origin_only(path: &str) -> bool {
    SAME_ORIGIN_ONLY_ROOTS.iter().any(|root| {
        path == *root
            || path
                .strip_prefix(root)
                .is_some_and(|rest| rest.starts_with('/'))
    })
}

#[cfg(test)]
mod tests {
    use super::{
        Origin, normalize_origin, origin_is_allowlisted, parse_cors_origins,
        path_is_same_origin_only, request_origin_is_own,
    };

    fn origin(scheme: &str, host: &str, port: u16) -> Origin {
        Origin {
            scheme: scheme.to_owned(),
            host: host.to_owned(),
            port,
        }
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| (*v).to_owned()).collect()
    }

    #[test]
    fn origins_split_as_python_splits_them() {
        // Measured with mtplx.server.openai._normalize_origin.
        assert_eq!(
            normalize_origin("http://[::1]:8000"),
            Ok(origin("http", "::1", 8000))
        );
        assert_eq!(
            normalize_origin("HTTP://A.Example:80/"),
            Ok(origin("http", "a.example", 80))
        );
        assert_eq!(
            normalize_origin("http://@a.example"),
            Ok(origin("http", "a.example", 80))
        );
        assert_eq!(
            normalize_origin("http://a.example?"),
            Ok(origin("http", "a.example", 80))
        );
        assert_eq!(
            normalize_origin("http://a.example#"),
            Ok(origin("http", "a.example", 80))
        );
        assert_eq!(
            normalize_origin("http://a.example:0"),
            Ok(origin("http", "a.example", 0))
        );
        assert_eq!(
            normalize_origin("tauri://localhost"),
            Ok(origin("tauri", "localhost", 0))
        );
    }

    #[test]
    fn non_origins_get_pythons_messages() {
        let not_origin = |v: &str| format!("not an origin (expected scheme://host[:port]): '{v}'");
        let has_parts = |v: &str| format!("an origin has no path, query, or credentials: '{v}'");
        for bad in [
            "localhost:5173",
            "*",
            "http://",
            "tauri://",
            "mtplx.local",
            "null",
            "",
        ] {
            assert_eq!(normalize_origin(bad), Err(not_origin(bad)), "{bad}");
        }
        for bad in [
            "http://a.example/path",
            "app://x.example/y",
            "http://user:pw@a.example",
        ] {
            assert_eq!(normalize_origin(bad), Err(has_parts(bad)), "{bad}");
        }
        assert_eq!(
            normalize_origin("http://a:99999"),
            Err("Port out of range 0-65535".to_owned())
        );
        assert_eq!(
            normalize_origin("http://a:x"),
            Err("Port could not be cast to integer value as 'x'".to_owned())
        );
        assert_eq!(
            normalize_origin("http://[::1"),
            Err("Invalid IPv6 URL".to_owned())
        );
        assert_eq!(
            normalize_origin("it's"),
            Err("not an origin (expected scheme://host[:port]): \"it's\"".to_owned())
        );
    }

    #[test]
    fn cors_origins_merge_flags_and_the_environment() {
        // tests/test_server_origin_policy.py's two cases.
        let parsed = parse_cors_origins(
            &strings(&[
                "http://Localhost:5173/",
                "https://app.example:443",
                "http://a.example,http://b.example:80",
            ]),
            Some("http://c.example, http://localhost:5173"),
        );
        assert_eq!(
            parsed,
            Ok(strings(&[
                "http://localhost:5173",
                "https://app.example",
                "http://a.example",
                "http://b.example",
                "http://c.example",
            ]))
        );
        let parsed = parse_cors_origins(
            &strings(&[
                "tauri://localhost",
                "TAURI://Localhost/",
                "app://obsidian.md",
                "capacitor://localhost",
            ]),
            Some("tauri://localhost, http://localhost:1420"),
        );
        assert_eq!(
            parsed,
            Ok(strings(&[
                "tauri://localhost",
                "app://obsidian.md",
                "capacitor://localhost",
                "http://localhost:1420",
            ]))
        );
        assert_eq!(
            parse_cors_origins(&strings(&["http://[::1]:8000", "http://[::1]:80"]), None),
            Ok(strings(&["http://[::1]:8000", "http://[::1]"]))
        );
        assert!(parse_cors_origins(&strings(&["*"]), None).is_err());
        assert_eq!(parse_cors_origins(&[], Some(" , ")), Ok(Vec::new()));
    }

    #[test]
    fn own_origin_compares_scheme_host_and_port() {
        // tests/test_server_origin_policy.py's parametrized table.
        let cases: [(&str, &str, Option<&str>, bool); 13] = [
            (
                "http://127.0.0.1:8000",
                "http",
                Some("127.0.0.1:8000"),
                true,
            ),
            (
                "http://localhost:8000",
                "http",
                Some("localhost:8000"),
                true,
            ),
            (
                "http://LOCALHOST:8000",
                "http",
                Some("localhost:8000"),
                true,
            ),
            ("http://[::1]:8000", "http", Some("[::1]:8000"), true),
            (
                "http://192.168.1.20:8000",
                "http",
                Some("192.168.1.20:8000"),
                true,
            ),
            ("http://mtplx.local", "http", Some("mtplx.local:80"), true),
            (
                "https://mtplx.example",
                "https",
                Some("mtplx.example"),
                true,
            ),
            (
                "http://localhost:8000",
                "http",
                Some("127.0.0.1:8000"),
                false,
            ),
            (
                "http://127.0.0.1:9000",
                "http",
                Some("127.0.0.1:8000"),
                false,
            ),
            (
                "https://127.0.0.1:8000",
                "http",
                Some("127.0.0.1:8000"),
                false,
            ),
            ("http://evil.example", "http", Some("127.0.0.1:8000"), false),
            ("null", "http", Some("127.0.0.1:8000"), false),
            ("http://127.0.0.1:8000", "http", None, false),
        ];
        for (theirs, scheme, host, expected) in cases {
            assert_eq!(
                request_origin_is_own(theirs, scheme, host),
                expected,
                "{theirs} {scheme} {host:?}"
            );
        }
    }

    #[test]
    fn allowlisting_compares_normalized_origins() {
        let allow = strings(&["http://localhost:5173", "not an origin"]);
        assert!(origin_is_allowlisted("http://LOCALHOST:5173/", &allow));
        assert!(!origin_is_allowlisted("http://localhost:5174", &allow));
        assert!(!origin_is_allowlisted("null", &allow));
    }

    #[test]
    fn admin_and_sign_in_paths_are_same_origin_only() {
        for path in [
            "/admin",
            "/admin/sessions",
            "/mtplx/browser-auth",
            "/mtplx/browser-auth/ticket",
        ] {
            assert!(path_is_same_origin_only(path), "{path}");
        }
        for path in ["/administrator", "/mtplx/settings", "/v1/models", "/"] {
            assert!(!path_is_same_origin_only(path), "{path}");
        }
    }
}
