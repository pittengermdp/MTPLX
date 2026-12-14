//! The server's API-key and rate-limit building blocks, ported from the
//! Python server's `mtplx/server/openai.py`: the browser sign-in's cookie
//! and ticket handling, the API key a request carries, and a sliding-window
//! rate limiter. Time is always a `now` parameter, so nothing here reads
//! the clock and the tests are deterministic.

use std::collections::HashMap;
use std::fmt::Write;
use std::net::IpAddr;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::http::{HeaderMap, Method};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde_json::Value;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

/// The path the dashboard opens for browser sign-in.
pub const BROWSER_AUTH_PATH: &str = "/mtplx/browser-auth";

/// The path a minted browser-auth ticket is exchanged at.
pub const BROWSER_AUTH_TICKET_PATH: &str = "/mtplx/browser-auth/ticket";

/// The cookie the browser sign-in sets.
pub const BROWSER_AUTH_COOKIE: &str = "mtplx_browser_api_key";

/// The cookie's `Max-Age`: twelve hours, in seconds.
pub const BROWSER_AUTH_COOKIE_MAX_AGE_S: u64 = 43_200;

/// How long a minted browser-auth ticket lives.
pub const BROWSER_AUTH_TICKET_TTL: Duration = Duration::from_secs(60);

/// What a deployment configures for the server's security.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecurityConfig {
    /// The API key requests must carry, `None` when the server asks for none.
    pub api_key: Option<String>,
    /// Where `api_key` came from, for the startup log; "none" when unset.
    pub api_key_source: String,
    /// Requests allowed per key per minute; 0 disables limiting.
    pub rate_limit_per_minute: u32,
    /// The origins the CORS middleware allows.
    pub cors_origins: Vec<String>,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            api_key_source: "none".to_owned(),
            rate_limit_per_minute: 0,
            cors_origins: Vec::new(),
        }
    }
}

/// A request's `Cookie` header as a map, Starlette's `cookie_parser`:
/// chunks split on `;`, each split at its first `=`, both halves trimmed,
/// values unquoted; a later duplicate overwrites an earlier one.
#[must_use]
pub fn parse_cookies(header: &str) -> HashMap<String, String> {
    let mut cookies = HashMap::new();
    for chunk in header.split(';') {
        let (key, value) = match chunk.split_once('=') {
            Some((key, value)) => (key, value),
            None => ("", chunk),
        };
        let key = key.trim();
        let value = cookie_unquote(value.trim());
        if !key.is_empty() || !value.is_empty() {
            cookies.insert(key.to_owned(), value);
        }
    }
    cookies
}

/// A cookie value unquoted, Python's `http.cookies._unquote`: a value that
/// is not both quoted and at least two characters is returned unchanged;
/// inside the quotes, `\` followed by exactly three octal digits, the first
/// `0`-`3` and the others `0`-`7`, becomes the char with that code point
/// (at most U+00FF), `\` followed by any other char except a newline
/// becomes that char, and any other backslash stands for itself.
#[must_use]
pub fn cookie_unquote(value: &str) -> String {
    let Some(inner) = value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
    else {
        return value.to_owned();
    };
    let chars: Vec<char> = inner.chars().collect();
    let mut unquoted = String::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] != '\\' {
            unquoted.push(chars[index]);
            index += 1;
            continue;
        }
        let after = |offset: usize| chars.get(index + offset).copied();
        let octal = |offset: usize| after(offset).and_then(|ch| ch.to_digit(8));
        match (octal(1), octal(2), octal(3)) {
            (Some(a), Some(b), Some(c)) if a <= 3 => {
                // a * 64 + b * 8 + c reaches 0o377 = 255, always a valid char.
                let code = a * 64 + b * 8 + c;
                unquoted.push(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER));
                index += 4;
            }
            // Python's regex tries the one-char branch when the octal
            // branch fails, and its `.` does not match a newline: `\` plus
            // a newline leaves the backslash, which is then copied with the
            // newline on the next pass.
            _ => match after(1) {
                Some(next) if next != '\n' => {
                    unquoted.push(next);
                    index += 2;
                }
                _ => {
                    unquoted.push('\\');
                    index += 1;
                }
            },
        }
    }
    unquoted
}

/// A cookie value quoted, Python's `http.cookies._quote`: a value of one or
/// more legal chars (ASCII letters, digits and ``!#$%&'*+-.^_`|~:``) is
/// returned unchanged; the empty value has no legal char to match, so it is
/// quoted too. Otherwise the value goes between quotes with `"` and `\`
/// escaped, `,` and `;` as their octal escapes, and chars with code points
/// 0-31 or 127-255 as three-octal-digit escapes. Every other char, above
/// U+00FF included, passes through unchanged.
#[must_use]
pub fn cookie_quote(value: &str) -> String {
    let legal = |ch: char| {
        ch.is_ascii_alphanumeric()
            || matches!(
                ch,
                '!' | '#'
                    | '$'
                    | '%'
                    | '&'
                    | '\''
                    | '*'
                    | '+'
                    | '-'
                    | '.'
                    | '^'
                    | '_'
                    | '`'
                    | '|'
                    | '~'
                    | ':'
            )
    };
    if !value.is_empty() && value.chars().all(legal) {
        return value.to_owned();
    }
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('"');
    for ch in value.chars() {
        match ch {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            ',' => quoted.push_str("\\054"),
            ';' => quoted.push_str("\\073"),
            _ => {
                let code = u32::from(ch);
                if code < 32 || (127..=255).contains(&code) {
                    let _ = write!(quoted, "\\{code:03o}");
                } else {
                    quoted.push(ch);
                }
            }
        }
    }
    quoted.push('"');
    quoted
}

/// The API key a request carries, the Python server's `_request_api_key`:
/// the first source that answers wins, with no fallthrough past a source
/// that is present but wrong. (a) an `authorization` header of the bearer
/// scheme with a non-empty token, the token untrimmed; (b) else a non-empty
/// `x-api-key` header; (c) else the browser-auth cookie of the first
/// `cookie` header, if non-empty; (d) else `None`. A header value that is
/// not visible ASCII counts as absent.
#[must_use]
pub fn request_api_key(headers: &HeaderMap) -> Option<String> {
    headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split_once(' '))
        .filter(|(scheme, token)| scheme.eq_ignore_ascii_case("bearer") && !token.is_empty())
        .map(|(_scheme, token)| token.to_owned())
        .or_else(|| {
            headers
                .get("x-api-key")
                .and_then(|value| value.to_str().ok())
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        })
        .or_else(|| {
            headers
                .get("cookie")
                .and_then(|value| value.to_str().ok())
                .and_then(|header| {
                    let cookies = parse_cookies(header);
                    cookies
                        .get(BROWSER_AUTH_COOKIE)
                        .filter(|value| !value.is_empty())
                        .cloned()
                })
        })
}

/// Whether `candidate` is the configured key. Python's
/// `secrets.compare_digest` raises on non-ASCII text and the port answers
/// 401 there, so a non-ASCII candidate or configured key never matches;
/// otherwise the bytes compare in constant time with `subtle`, and different
/// lengths give `false`.
#[must_use]
pub fn keys_match(candidate: &str, configured: &str) -> bool {
    if !candidate.is_ascii() || !configured.is_ascii() {
        return false;
    }
    candidate.as_bytes().ct_eq(configured.as_bytes()).into()
}

/// Whether the request may through: `true` when no key is configured, else
/// when the request carries one that [`keys_match`]es it.
#[must_use]
pub fn is_authorized(headers: &HeaderMap, configured: Option<&str>) -> bool {
    match configured {
        None => true,
        Some(configured) => {
            request_api_key(headers).is_some_and(|candidate| keys_match(&candidate, configured))
        }
    }
}

/// Whether the request asks for one of the dashboard's own files: a GET or
/// HEAD whose path is exactly `/dashboard` or lies under `/dashboard/`.
#[must_use]
pub fn is_dashboard_bundle(method: &Method, path: &str) -> bool {
    (*method == Method::GET || *method == Method::HEAD)
        && (path == "/dashboard" || path.starts_with("/dashboard/"))
}

/// The rate-limit bucket a request falls in: `"key:"` plus the first 16
/// lowercase hex chars of the SHA-256 of its API key when it carries one,
/// else `"client:"` plus the peer address, else `"client:unknown"`.
#[must_use]
pub fn rate_limit_key(headers: &HeaderMap, peer: Option<IpAddr>) -> String {
    if let Some(key) = request_api_key(headers) {
        let digest = Sha256::digest(key.as_bytes());
        let mut bucket = String::from("key:");
        for byte in digest.iter().take(8) {
            let _ = write!(bucket, "{byte:02x}");
        }
        return bucket;
    }
    match peer {
        Some(peer) => format!("client:{peer}"),
        None => "client:unknown".to_owned(),
    }
}

/// A sliding-window rate limiter: per key, a log of the last 60 seconds of
/// request times, kept behind a mutex. Time is always a parameter, so the
/// limiter never reads the clock.
pub struct RateLimiter {
    per_minute: u32,
    events: Mutex<HashMap<String, Vec<Instant>>>,
}

impl RateLimiter {
    /// A limiter allowing `per_minute` requests per key per minute; 0
    /// disables limiting.
    #[must_use]
    pub fn new(per_minute: u32) -> Self {
        Self {
            per_minute,
            events: Mutex::new(HashMap::new()),
        }
    }

    /// Whether limiting is on.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.per_minute > 0
    }

    /// Record a request for `key` at `now`, sliding the key's 60-second log
    /// first: events at least 60 seconds old leave it, and a key that still
    /// holds `per_minute` events is denied without being recorded.
    ///
    /// # Errors
    ///
    /// `Err(retry_after)` in whole seconds — never 0 — when the key has made
    /// `per_minute` requests in the last 60 seconds; the request is not
    /// recorded.
    pub fn check(&self, key: &str, now: Instant) -> Result<(), u64> {
        if !self.enabled() {
            return Ok(());
        }
        let mut events = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        let log = events.entry(key.to_owned()).or_default();
        let window = Duration::from_secs(60);
        log.retain(|event| now.saturating_duration_since(*event) < window);
        if log.len() >= usize::try_from(self.per_minute).unwrap_or(usize::MAX)
            && let Some(&first) = log.first()
        {
            // The oldest kept event's remaining window, never zero: a denied
            // request may retry within the second.
            let remaining = window.saturating_sub(now.saturating_duration_since(first));
            return Err(u64::max(1, remaining.as_secs()));
        }
        log.push(now);
        Ok(())
    }
}

/// The browser sign-in's one-use tickets: a minted ticket lives for
/// [`BROWSER_AUTH_TICKET_TTL`] and redeems once. Time is always a parameter.
pub struct BrowserAuthTickets {
    ttl: Duration,
    expiry: Mutex<HashMap<String, Instant>>,
}

impl BrowserAuthTickets {
    /// An empty ticket store with the standard [`BROWSER_AUTH_TICKET_TTL`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            ttl: BROWSER_AUTH_TICKET_TTL,
            expiry: Mutex::new(HashMap::new()),
        }
    }

    /// Mint a ticket: 32 random bytes, URL-safe base64 without padding (43
    /// chars), expiring `now + ttl`; expired tickets are swept first.
    ///
    /// # Errors
    ///
    /// Fails when the system's random source fails.
    pub fn mint(&self, now: Instant) -> Result<String, getrandom::Error> {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes)?;
        let ticket = URL_SAFE_NO_PAD.encode(bytes);
        let deadline = now + self.ttl;
        let mut expiry = self.expiry.lock().unwrap_or_else(PoisonError::into_inner);
        sweep(&mut expiry, now);
        expiry.insert(ticket.clone(), deadline);
        Ok(ticket)
    }

    /// Redeem `ticket` at `now`: whether it was there. Expired tickets are
    /// swept first, and a ticket that redeems is gone, so each redeems once.
    #[must_use]
    pub fn consume(&self, ticket: &str, now: Instant) -> bool {
        if ticket.is_empty() {
            return false;
        }
        let mut expiry = self.expiry.lock().unwrap_or_else(PoisonError::into_inner);
        sweep(&mut expiry, now);
        expiry.remove(ticket).is_some()
    }
}

impl Default for BrowserAuthTickets {
    fn default() -> Self {
        Self::new()
    }
}

/// Drop every ticket whose deadline has reached `now`.
fn sweep(expiry: &mut HashMap<String, Instant>, now: Instant) {
    expiry.retain(|_, deadline| *deadline > now);
}

/// Whether `ch` is whitespace Python's `str.strip()` removes: Unicode
/// whitespace plus the file, group, record and unit separators.
fn strips_as_whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\x1c'..='\x1f').contains(&ch)
}

/// The browser sign-in's `next` path, Python's
/// `_safe_browser_auth_next_path`: the value trimmed of whitespace, `/` when
/// it is then empty, and `/` unless it starts with a single `/` and holds no
/// carriage return or line feed. Backslashes are allowed: `/\evil.com`
/// passes unchanged.
#[must_use]
pub fn safe_next_path(value: Option<&str>) -> String {
    let trimmed = value.map_or("", |value| value.trim_matches(strips_as_whitespace));
    let path = if trimmed.is_empty() { "/" } else { trimmed };
    let safe = path.starts_with('/')
        && !path.starts_with("//")
        && !path.contains('\r')
        && !path.contains('\n');
    if safe {
        path.to_owned()
    } else {
        "/".to_owned()
    }
}

/// The `next` path a JSON request body names: a JSON string goes through
/// [`safe_next_path`]; every other value, the field absent included, gives
/// `/`.
#[must_use]
pub fn safe_next_path_json(value: Option<&Value>) -> String {
    match value.and_then(Value::as_str) {
        Some(text) => safe_next_path(Some(text)),
        None => "/".to_owned(),
    }
}

/// The `Set-Cookie` header value the browser sign-in sets: the browser-auth
/// cookie holding the quoted key, `HttpOnly`, the twelve-hour `Max-Age`,
/// `Path=/` and `SameSite=lax`, plus `; Secure` when the site is served over
/// HTTPS.
#[must_use]
pub fn browser_auth_cookie(api_key: &str, secure: bool) -> String {
    let mut cookie = format!(
        "{BROWSER_AUTH_COOKIE}={}; HttpOnly; Max-Age={BROWSER_AUTH_COOKIE_MAX_AGE_S}; Path=/; SameSite=lax",
        cookie_quote(api_key)
    );
    if secure {
        cookie.push_str("; Secure");
    }
    cookie
}

/// `text` as Python's `urllib.parse.quote_plus` quotes it: ASCII letters,
/// digits and `_.-~` kept, space as `+`, every other UTF-8 byte as `%XX` in
/// uppercase hex.
#[must_use]
pub fn quote_plus(text: &str) -> String {
    let mut quoted = String::with_capacity(text.len());
    for byte in text.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                quoted.push(char::from(*byte));
            }
            b' ' => quoted.push('+'),
            _ => {
                let _ = write!(quoted, "%{byte:02X}");
            }
        }
    }
    quoted
}

/// `pairs` as a query string: `quote_plus(k)=quote_plus(v)` joined with `&`,
/// in the given order.
#[must_use]
pub fn urlencode(pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .map(|(name, value)| format!("{}={}", quote_plus(name), quote_plus(value)))
        .collect::<Vec<_>>()
        .join("&")
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use axum::http::{HeaderMap, HeaderValue, Method};
    use serde_json::json;

    use super::*;

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in pairs {
            headers.insert(*name, HeaderValue::from_static(value));
        }
        headers
    }

    #[test]
    fn the_default_configures_no_security() {
        let config = SecurityConfig::default();
        assert_eq!(config.api_key, None);
        assert_eq!(config.api_key_source, "none");
        assert_eq!(config.rate_limit_per_minute, 0);
        assert!(config.cors_origins.is_empty());
    }

    #[test]
    fn cookie_quote_matches_python() {
        // Measured with Python's http.cookies._quote.
        assert_eq!(cookie_quote("mtplx-0a9f"), "mtplx-0a9f");
        assert_eq!(cookie_quote("a b"), "\"a b\"");
        assert_eq!(cookie_quote("a,b;c\"d\\e"), "\"a\\054b\\073c\\\"d\\\\e\"");
        assert_eq!(cookie_quote("é"), "\"\\351\"");
        assert_eq!(cookie_quote("€"), "\"€\"");
        // An empty value fails Python's fullmatch of one-or-more legal
        // chars, so it comes back quoted.
        assert_eq!(cookie_quote(""), "\"\"");
        assert_eq!(cookie_quote("\u{7f}"), "\"\\177\"");
        assert_eq!(cookie_quote("ÿ"), "\"\\377\"");
        // Only code points 0-31 and 127-255 are escaped; anything above
        // U+FFFF passes through whole, not truncated to its low 16 bits.
        assert_eq!(cookie_quote("\u{100e9}"), "\"\u{100e9}\"");
        assert_eq!(cookie_quote("Ā"), "\"Ā\"");
    }

    #[test]
    fn cookie_unquote_matches_python() {
        // Measured with Python's http.cookies._unquote.
        assert_eq!(cookie_unquote("plain"), "plain");
        assert_eq!(cookie_unquote("\"mtplx\\0541\""), "mtplx,1");
        assert_eq!(cookie_unquote("\"a\\nb\""), "anb");
        assert_eq!(cookie_unquote("\""), "\"");
        assert_eq!(cookie_unquote("\"\""), "");
        // The octal branch wants exactly three digits, the first 0-3; a
        // partial run falls to the one-char branch.
        assert_eq!(cookie_unquote("\"\\12x\""), "12x");
        assert_eq!(cookie_unquote("\"\\777\""), "777");
        assert_eq!(cookie_unquote("\"\\400\""), "400");
        assert_eq!(cookie_unquote("\"\\377\""), "ÿ");
        assert_eq!(cookie_unquote("\"\\0541\""), ",1");
        // Python's `.` does not match a newline: the backslash and the
        // newline both stay.
        assert_eq!(cookie_unquote("\"a\\\nb\""), "a\\\nb");
        // A trailing backslash with nothing usable after it stands alone.
        assert_eq!(cookie_unquote("\"x\\\""), "x\\");
    }

    #[test]
    fn parse_cookies_is_starlettes_cookie_parser() {
        // Measured with Starlette's cookie_parser.
        let parsed = parse_cookies(r#"a=1; mtplx_browser_api_key="mtplx\0541"; noeq; b = 2 ; b=3"#);
        let mut expected = HashMap::new();
        expected.insert("a".to_owned(), "1".to_owned());
        expected.insert("mtplx_browser_api_key".to_owned(), "mtplx,1".to_owned());
        expected.insert(String::new(), "noeq".to_owned());
        expected.insert("b".to_owned(), "3".to_owned());
        assert_eq!(parsed, expected);
    }

    #[test]
    fn request_api_key_reads_the_first_source_that_answers() {
        // Measured on the Python server's _request_api_key.
        assert_eq!(
            request_api_key(&headers(&[("authorization", "Bearer k")])),
            Some("k".to_owned())
        );
        assert_eq!(
            request_api_key(&headers(&[("authorization", "bearer k")])),
            Some("k".to_owned())
        );
        // The token is taken untrimmed: the second space is part of it.
        assert_eq!(
            request_api_key(&headers(&[("authorization", "Bearer  k")])),
            Some(" k".to_owned())
        );
        // A bearer header with no token is no bearer header.
        assert_eq!(
            request_api_key(&headers(&[("authorization", "Bearer"), ("x-api-key", "x")])),
            Some("x".to_owned())
        );
        // Another scheme falls through to the cookie.
        assert_eq!(
            request_api_key(&headers(&[
                ("authorization", "Basic abc"),
                ("cookie", "mtplx_browser_api_key=c")
            ])),
            Some("c".to_owned())
        );
        // But a bearer header that is present and wrong does not fall
        // through: the cookie never answers.
        assert_eq!(
            request_api_key(&headers(&[
                ("authorization", "Bearer wrong"),
                ("cookie", "mtplx_browser_api_key=c")
            ])),
            Some("wrong".to_owned())
        );
        // An empty x-api-key is no x-api-key.
        assert_eq!(
            request_api_key(&headers(&[
                ("x-api-key", ""),
                ("cookie", "mtplx_browser_api_key=c")
            ])),
            Some("c".to_owned())
        );
        assert_eq!(request_api_key(&HeaderMap::new()), None);
    }

    #[test]
    fn keys_match_is_ascii_and_constant_time() {
        // Measured against Python's secrets.compare_digest.
        assert!(keys_match("k", "k"));
        assert!(!keys_match("k", "K"));
        assert!(!keys_match("kk", "k"));
        assert!(!keys_match("é", "é"));
    }

    #[test]
    fn authorization_needs_a_matching_key_only_when_one_is_configured() {
        assert!(is_authorized(&HeaderMap::new(), None));
        assert!(is_authorized(
            &headers(&[("authorization", "Bearer s")]),
            Some("s")
        ));
        assert!(!is_authorized(&headers(&[("x-api-key", "t")]), Some("s")));
    }

    #[test]
    fn dashboard_bundles_are_get_and_head_under_the_prefix() {
        assert!(is_dashboard_bundle(&Method::GET, "/dashboard"));
        assert!(is_dashboard_bundle(&Method::HEAD, "/dashboard/assets/x.js"));
        assert!(!is_dashboard_bundle(&Method::GET, "/dashboardx"));
        assert!(!is_dashboard_bundle(&Method::POST, "/dashboard/"));
    }

    #[test]
    fn rate_limit_keys_name_the_key_or_the_peer() {
        // The hash is Python's hashlib.sha256(b"secret").hexdigest()[:16].
        assert_eq!(
            rate_limit_key(&headers(&[("authorization", "Bearer secret")]), None),
            "key:2bb80d537b1da3e3"
        );
        assert_eq!(
            rate_limit_key(&HeaderMap::new(), Some("127.0.0.1".parse().unwrap())),
            "client:127.0.0.1"
        );
        assert_eq!(
            rate_limit_key(&HeaderMap::new(), Some("::1".parse().unwrap())),
            "client:::1"
        );
        assert_eq!(rate_limit_key(&HeaderMap::new(), None), "client:unknown");
    }

    #[test]
    fn the_rate_limiter_slides_a_sixty_second_window() {
        let limiter = RateLimiter::new(2);
        assert!(limiter.enabled());
        let t0 = Instant::now();
        assert_eq!(limiter.check("key", t0), Ok(()));
        assert_eq!(limiter.check("key", t0 + Duration::from_secs(1)), Ok(()));
        assert_eq!(limiter.check("key", t0 + Duration::from_secs(2)), Err(58));
        assert_eq!(
            limiter.check("key", t0 + Duration::from_millis(59_900)),
            Err(1)
        );
        // t0 has left the window, so the key has one event and may through.
        assert_eq!(
            limiter.check("key", t0 + Duration::from_millis(60_500)),
            Ok(())
        );
    }

    #[test]
    fn a_zero_limit_disables_the_limiter() {
        let limiter = RateLimiter::new(0);
        assert!(!limiter.enabled());
        let now = Instant::now();
        for _ in 0..100 {
            assert_eq!(limiter.check("key", now), Ok(()));
        }
    }

    #[test]
    fn tickets_are_single_use_and_live_a_minute() {
        let tickets = BrowserAuthTickets::new();
        let t0 = Instant::now();
        let ticket = tickets.mint(t0).unwrap();
        assert_eq!(ticket.chars().count(), 43);
        assert!(
            ticket
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_')
        );
        assert!(tickets.consume(&ticket, t0));
        assert!(!tickets.consume(&ticket, t0));
        assert!(!tickets.consume("", t0));

        // A ticket consumed exactly at its deadline is expired.
        let other = BrowserAuthTickets::new();
        let ticket = other.mint(t0).unwrap();
        assert!(!other.consume(&ticket, t0 + BROWSER_AUTH_TICKET_TTL));
    }

    #[test]
    fn next_paths_stay_on_this_origin() {
        // Measured against the Python server's _safe_browser_auth_next_path.
        assert_eq!(safe_next_path(None), "/");
        assert_eq!(safe_next_path(Some("")), "/");
        assert_eq!(safe_next_path(Some("  ")), "/");
        assert_eq!(safe_next_path(Some("/ok?x=1")), "/ok?x=1");
        assert_eq!(safe_next_path(Some("//x")), "/");
        assert_eq!(safe_next_path(Some("x")), "/");
        assert_eq!(safe_next_path(Some("/a\nb")), "/");
        assert_eq!(safe_next_path(Some("/a\rb")), "/");
        assert_eq!(safe_next_path(Some(" /a ")), "/a");
        assert_eq!(safe_next_path(Some("/\\evil.com")), "/\\evil.com");
    }

    #[test]
    fn next_path_json_takes_only_strings() {
        assert_eq!(safe_next_path_json(Some(&json!(5))), "/");
        assert_eq!(safe_next_path_json(Some(&json!(true))), "/");
        assert_eq!(safe_next_path_json(Some(&json!(null))), "/");
        assert_eq!(safe_next_path_json(Some(&json!("/a"))), "/a");
        assert_eq!(safe_next_path_json(None), "/");
    }

    #[test]
    fn the_browser_cookie_quotes_the_key_and_adds_secure() {
        assert_eq!(
            browser_auth_cookie("k1", false),
            "mtplx_browser_api_key=k1; HttpOnly; Max-Age=43200; Path=/; SameSite=lax"
        );
        assert_eq!(
            browser_auth_cookie("a b", true),
            "mtplx_browser_api_key=\"a b\"; HttpOnly; Max-Age=43200; Path=/; SameSite=lax; Secure"
        );
    }

    #[test]
    fn query_values_quote_as_python_quotes_them() {
        // Measured with urllib.parse.quote_plus and urlencode.
        assert_eq!(quote_plus("*~_.-é/ a"), "%2A~_.-%C3%A9%2F+a");
        assert_eq!(
            urlencode(&[("ticket", "t"), ("next", "/a b?c=1&d")]),
            "ticket=t&next=%2Fa+b%3Fc%3D1%26d"
        );
    }
}
