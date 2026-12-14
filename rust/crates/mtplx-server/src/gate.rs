//! The request gate: Python's two middlewares and the browser sign-in
//! routes (`mtplx/server/openai.py`).
//!
//! `origin_policy` is the outermost layer (Python registers
//! `_OriginPolicyMiddleware` last, so it runs first): a foreign `Origin`
//! is refused before it can spend a key check or a rate-limit slot, and a
//! preflight from an allowed origin is answered before the key gate would
//! 401 it. `auth_rate_limit` behind it is Python's
//! `_AuthRateLimitMiddleware`: the dashboard bundle passes without a key
//! and without a charge, every path but the browser sign-in itself must
//! carry the configured key, and what remains pays the sliding-window rate
//! limit. The three `/mtplx/browser-auth` routes are the browser sign-in
//! the ticket URL opens.
//!
//! Neither middleware reads a request body: SSE streams pass through
//! untouched, and the origin policy mutates only response headers.

use std::fmt::Write as _;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::Request;
use axum::extract::State;
use axum::extract::connect_info::ConnectInfo;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use serde_json::{Value, json};

use crate::AppState;
use crate::http::{self, X_MTPLX_SERVER};
use crate::origin;
use crate::security::{self, BrowserAuthTickets, RateLimiter, SecurityConfig};

/// The CORS header names the policy reads from a preflight and writes to
/// its answer; the `http` crate names none of them.
const ACCESS_CONTROL_REQUEST_METHOD: HeaderName =
    HeaderName::from_static("access-control-request-method");
const ACCESS_CONTROL_REQUEST_HEADERS: HeaderName =
    HeaderName::from_static("access-control-request-headers");
const ACCESS_CONTROL_REQUEST_PRIVATE_NETWORK: HeaderName =
    HeaderName::from_static("access-control-request-private-network");
const ACCESS_CONTROL_ALLOW_ORIGIN: HeaderName =
    HeaderName::from_static("access-control-allow-origin");
const ACCESS_CONTROL_ALLOW_CREDENTIALS: HeaderName =
    HeaderName::from_static("access-control-allow-credentials");
const ACCESS_CONTROL_ALLOW_METHODS: HeaderName =
    HeaderName::from_static("access-control-allow-methods");
const ACCESS_CONTROL_MAX_AGE: HeaderName = HeaderName::from_static("access-control-max-age");
const ACCESS_CONTROL_ALLOW_HEADERS: HeaderName =
    HeaderName::from_static("access-control-allow-headers");
const ACCESS_CONTROL_ALLOW_PRIVATE_NETWORK: HeaderName =
    HeaderName::from_static("access-control-allow-private-network");

/// The gate's state, shared by every request: the security policy in
/// force, the rate limiter and the browser sign-in tickets. A deployment
/// builds it once from its flags; [`AppState::set_security`] swaps the
/// whole state, limiter and tickets included, when the policy changes.
pub(crate) struct Gate {
    config: SecurityConfig,
    limiter: RateLimiter,
    tickets: BrowserAuthTickets,
}

impl Gate {
    /// A gate for `config`: the limiter allows
    /// `config.rate_limit_per_minute` requests per key per minute (0
    /// disables limiting), and the ticket store starts empty.
    pub(crate) fn new(config: SecurityConfig) -> Self {
        let limiter = RateLimiter::new(config.rate_limit_per_minute);
        let tickets = BrowserAuthTickets::new();
        Self {
            config,
            limiter,
            tickets,
        }
    }

    /// The policy this gate enforces, for the answers that report it
    /// (`/health`, the settings, `/v1` and the chat page). Never the key
    /// itself: callers read `api_key.is_some()` and `api_key_source`.
    pub(crate) fn config(&self) -> &SecurityConfig {
        &self.config
    }
}

/// The 401 both gates answer a request without the configured key with:
/// the exact body Python's `_browser_auth_rejection` and the auth
/// middleware write, the bearer challenge and the server header. `kind`
/// is the error's `type`: `authentication_error` from the gates, `auth`
/// from the sign-in form, as Python writes each.
fn unauthorized(kind: &str) -> Response {
    let mut response = (
        StatusCode::UNAUTHORIZED,
        Json(json!({"error": {
            "message": "missing or invalid API key",
            "type": kind,
        }})),
    )
        .into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::WWW_AUTHENTICATE,
        HeaderValue::from_static("Bearer realm=\"mtplx\""),
    );
    headers.insert(X_MTPLX_SERVER, HeaderValue::from_static("1"));
    response
}

/// The 403 the origin policy answers a refused `Origin` with: the exact
/// body, the server header, and no `Access-Control-Allow-*` header.
fn origin_refused() -> Response {
    let mut response = (
        StatusCode::FORBIDDEN,
        Json(json!({"error": {
            "message": "cross-origin request refused",
            "type": "origin_error",
        }})),
    )
        .into_response();
    response
        .headers_mut()
        .insert(X_MTPLX_SERVER, HeaderValue::from_static("1"));
    response
}

/// The 429 the rate limiter answers with: the exact body and the
/// `Retry-After` and nothing else.
fn rate_limited(retry_after: u64) -> Response {
    let mut response = (
        StatusCode::TOO_MANY_REQUESTS,
        Json(json!({"error": {
            "message": "rate limit exceeded",
            "type": "rate_limit_error",
        }})),
    )
        .into_response();
    let value = HeaderValue::from_str(&retry_after.to_string())
        .unwrap_or_else(|_| HeaderValue::from_static("1"));
    response.headers_mut().insert(header::RETRY_AFTER, value);
    response
}

/// The API-key and rate-limit gate, Python's
/// `_AuthRateLimitMiddleware.__call__`.
pub(crate) async fn auth_rate_limit(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let gate = state.gate();
    let path = request.uri().path();
    if security::is_dashboard_bundle(request.method(), path) {
        return next.run(request).await;
    }
    let headers = request.headers();
    if path != security::BROWSER_AUTH_PATH
        && !security::is_authorized(headers, gate.config.api_key.as_deref())
    {
        return unauthorized("authentication_error");
    }
    if gate.limiter.enabled() {
        let peer = request
            .extensions()
            .get::<ConnectInfo<SocketAddr>>()
            .map(|info| info.0.ip());
        let key = security::rate_limit_key(headers, peer);
        if let Err(retry_after) = gate.limiter.check(&key, Instant::now()) {
            return rate_limited(retry_after);
        }
    }
    next.run(request).await
}

/// The origin policy, Python's `_OriginPolicyMiddleware`: no `Origin`
/// header passes untouched; the request's own origin passes with nothing
/// added; an allowlisted origin passes and its answer gains the CORS
/// headers; every other `Origin` — `null`, an empty value, a foreign
/// site — is refused 403, and an allowlisted origin never reaches the
/// same-origin-only paths. A preflight from an allowed origin is answered
/// here, before the key gate would 401 it.
pub(crate) async fn origin_policy(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let Some(origin) = request
        .headers()
        .get(header::ORIGIN)
        .map(|value| value.to_str().map(str::to_owned).unwrap_or_default())
    else {
        return next.run(request).await;
    };
    let gate = state.gate();
    let host = request
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok());
    // The server has no TLS: the scheme is always http, so the own-origin
    // check and the sign-in cookie never say https.
    let same = origin::request_origin_is_own(&origin, "http", host);
    let allowlisted = !same && origin::origin_is_allowlisted(&origin, &gate.config.cors_origins);
    let path = request.uri().path();
    let allowed = same || (allowlisted && !origin::path_is_same_origin_only(path));
    if !allowed {
        return origin_refused();
    }
    if *request.method() == Method::OPTIONS
        && request
            .headers()
            .contains_key(ACCESS_CONTROL_REQUEST_METHOD)
    {
        return preflight(&request, &origin);
    }
    if same {
        // Browsers do not apply CORS to same-origin requests; nothing to add.
        return next.run(request).await;
    }
    let mut response = next.run(request).await;
    // The allowlisted origin's answer: the CORS headers and the `Vary`
    // merge, and nothing else — the body passes through unbuffered, so SSE
    // streams stay live. This also dresses the inner 401 and 429 answers.
    let headers = response.headers_mut();
    if let Ok(value) = HeaderValue::from_str(&origin) {
        headers.append(ACCESS_CONTROL_ALLOW_ORIGIN, value);
        headers.append(
            ACCESS_CONTROL_ALLOW_CREDENTIALS,
            HeaderValue::from_static("true"),
        );
    }
    add_vary_origin(headers);
    response
}

/// The preflight answer Python's middleware writes: 200, an empty body,
/// and the CORS headers echoing the request's own. The request does not
/// reach the inner layer.
fn preflight(request: &Request, origin: &str) -> Response {
    let headers = request.headers();
    let requested_method = headers
        .get(ACCESS_CONTROL_REQUEST_METHOD)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, origin)
        .header(ACCESS_CONTROL_ALLOW_CREDENTIALS, "true")
        .header(ACCESS_CONTROL_ALLOW_METHODS, requested_method)
        .header(ACCESS_CONTROL_MAX_AGE, "600")
        .header(header::VARY, "Origin");
    if let Some(requested) = headers
        .get(ACCESS_CONTROL_REQUEST_HEADERS)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
    {
        builder = builder.header(ACCESS_CONTROL_ALLOW_HEADERS, requested);
    }
    let private_network = headers
        .get(ACCESS_CONTROL_REQUEST_PRIVATE_NETWORK)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("true"));
    if private_network {
        builder = builder.header(ACCESS_CONTROL_ALLOW_PRIVATE_NETWORK, "true");
    }
    builder
        .body(Body::empty())
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// `Vary` merged the way Starlette's `add_vary_header("Origin")` does:
/// `Origin` joins the value when it is not already listed
/// (case-insensitive token match), and a value that lists it changes
/// nothing.
fn add_vary_origin(headers: &mut HeaderMap) {
    let lists_origin = |value: &HeaderValue| {
        value.to_str().is_ok_and(|text| {
            text.split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("origin"))
        })
    };
    if headers.get_all(header::VARY).into_iter().any(lists_origin) {
        return;
    }
    let merged = match headers
        .get(header::VARY)
        .and_then(|value| value.to_str().ok())
    {
        Some(text) => HeaderValue::from_str(&format!("{text}, Origin"))
            .unwrap_or_else(|_| HeaderValue::from_static("Origin")),
        None => HeaderValue::from_static("Origin"),
    };
    headers.insert(header::VARY, merged);
}

/// The bytes a `Location` value keeps verbatim: RFC 3986's unreserved
/// characters, the sub-delims, and `:`, `/`, `?`, `#`, `@`, `[` and `]`.
/// Every other byte — the space in a `next` path, a non-ASCII character's
/// UTF-8 bytes, a control character — is percent-encoded in uppercase
/// hex.
fn encode_location(path: &str) -> String {
    let safe = |byte: u8| {
        byte.is_ascii_alphanumeric()
            || matches!(
                byte,
                b'-' | b'.'
                    | b'_'
                    | b'~'
                    | b':'
                    | b'/'
                    | b'%'
                    | b'#'
                    | b'?'
                    | b'='
                    | b'@'
                    | b'['
                    | b']'
                    | b'!'
                    | b'$'
                    | b'&'
                    | b'\''
                    | b'('
                    | b')'
                    | b'*'
                    | b'+'
                    | b','
                    | b';'
            )
    };
    let mut encoded = String::with_capacity(path.len());
    for byte in path.as_bytes() {
        if safe(*byte) {
            // Every safe byte is ASCII, so it is a char of its own.
            encoded.push(char::from(*byte));
        } else {
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

/// `GET /mtplx/browser-auth`, the two bootstrap forms Python serves:
/// `?mtplx_api_key=<key>`, the URL the CLI prints at startup, and
/// `?ticket=<t>`, the single-use ticket a client that already holds the
/// key mints. A `ticket` parameter — present even when empty — redeems a
/// ticket and nothing else signs in; otherwise the query key must match.
/// Axum routes HEAD to the GET endpoint when a path has no HEAD route,
/// so the handler checks the method and answers the 405 fallback's answer
/// to anything but GET.
pub(crate) async fn browser_auth_get(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> Response {
    if *request.method() != Method::GET {
        return http::method_not_allowed().await;
    }
    let gate = state.gate();
    let configured = gate.config.api_key.as_deref();
    let params: Vec<(String, String)> =
        form_urlencoded::parse(request.uri().query().unwrap_or_default().as_bytes())
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect();
    let param = |name: &str| {
        params
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    };
    if let Some(configured) = configured {
        if let Some(ticket) = param("ticket") {
            if !gate.tickets.consume(ticket, Instant::now()) {
                return unauthorized("authentication_error");
            }
        } else {
            let candidate = param("mtplx_api_key").filter(|value| !value.is_empty());
            let matches = candidate.is_some_and(|value| security::keys_match(value, configured));
            if !matches {
                return unauthorized("authentication_error");
            }
        }
    }
    let next = security::safe_next_path(param("next"));
    let mut builder = Response::builder()
        .status(StatusCode::SEE_OTHER)
        .header(header::LOCATION, encode_location(&next));
    if let Some(configured) = configured
        && let Ok(cookie) = HeaderValue::from_str(&security::browser_auth_cookie(configured, false))
    {
        builder = builder.header(header::SET_COOKIE, cookie);
    }
    builder
        .body(Body::empty())
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// The JSON body the sign-in routes read: an empty body counts as `{}`, a
/// body that does not parse is [`http::json_body`]'s 422, and a body that
/// is not an object is the 422 `FastAPI`'s `dict` annotation answers.
///
/// # Errors
///
/// The 422 the body earns.
fn sign_in_payload(body: &[u8]) -> Result<Value, ApiError> {
    if body.is_empty() {
        return Ok(json!({}));
    }
    let value = http::json_body(body)?;
    if value.as_object().is_none() {
        return Err(ApiError::validation(
            "Input should be a valid dictionary",
            Some("body".to_owned()),
        ));
    }
    Ok(value)
}

/// `POST /mtplx/browser-auth`, the sign-in page's own form: the key
/// travels once, in a same-origin POST body, and comes back as the
/// `HttpOnly` cookie.
pub(crate) async fn browser_auth_post(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let gate = state.gate();
    let payload = match sign_in_payload(&body) {
        Ok(payload) => payload,
        Err(error) => return http::error_response(&error),
    };
    let configured = gate.config.api_key.as_deref();
    let next = security::safe_next_path_json(payload.get("next"));
    if let Some(configured) = configured {
        let candidate = payload.get("api_key").and_then(Value::as_str);
        let matches = candidate
            .is_some_and(|value| !value.is_empty() && security::keys_match(value, configured));
        if !matches {
            return unauthorized("auth");
        }
    }
    let mut response = (StatusCode::OK, Json(json!({"ok": true, "next": next}))).into_response();
    if let Some(configured) = configured
        && let Ok(cookie) = HeaderValue::from_str(&security::browser_auth_cookie(configured, false))
    {
        response.headers_mut().insert(header::SET_COOKIE, cookie);
    }
    response
}

/// `POST /mtplx/browser-auth/ticket`: reached only with a valid key (the
/// gate answers 401 without one), and mints the single-use ticket URL a
/// client opens in the browser.
pub(crate) async fn browser_auth_ticket(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let gate = state.gate();
    let payload = match sign_in_payload(&body) {
        Ok(payload) => payload,
        Err(error) => return http::error_response(&error),
    };
    let next = security::safe_next_path_json(payload.get("next"));
    let host = headers
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("127.0.0.1");
    let server = format!("http://{host}");
    if gate.config.api_key.is_none() {
        return (
            StatusCode::OK,
            Json(json!({"url": format!("{server}{next}"), "expires_in": null})),
        )
            .into_response();
    }
    match gate.tickets.mint(Instant::now()) {
        Ok(ticket) => {
            let query = security::urlencode(&[("ticket", &ticket), ("next", &next)]);
            let url = format!("{server}{}?{query}", security::BROWSER_AUTH_PATH);
            (
                StatusCode::OK,
                Json(json!({
                    "url": url,
                    "expires_in": security::BROWSER_AUTH_TICKET_TTL.as_secs(),
                })),
            )
                .into_response()
        }
        Err(_) => {
            http::error_response(&ApiError::server("could not mint a browser sign-in ticket"))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use serde_json::{Value, json};

    use crate::security::{self, SecurityConfig};
    use crate::{AppState, Backend, FakeBackend};

    /// A server over a fake backend with `config` as the gate's policy,
    /// served the way `serve()` serves it, and a client that keeps
    /// redirects for inspection. Without the pack, every gate test
    /// skips, as the route tests do.
    async fn gated(config: SecurityConfig) -> Option<(String, reqwest::Client)> {
        let pack: PathBuf = std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            PathBuf::from,
        );
        if mtplx_pack::tokenizer_json_path(&pack).is_err() {
            eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
            return None;
        }
        let tokenizer = Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the tokenizer loads"));
        let backend: Arc<dyn Backend> = Arc::new(FakeBackend::new(tokenizer, &pack));
        let state = AppState::with_backend(&pack, None, backend).expect("the state builds");
        state.set_security(config);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port");
        let base = format!("http://{}", listener.local_addr().expect("an address"));
        tokio::spawn(crate::serve(listener, state, std::future::pending()));
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("a client");
        Some((base, client))
    }

    /// A policy whose only configured key is `api_key`.
    fn keyed(api_key: &str) -> SecurityConfig {
        SecurityConfig {
            api_key: Some(api_key.to_owned()),
            api_key_source: "test".to_owned(),
            ..SecurityConfig::default()
        }
    }

    /// No key configured: the gate is transparent, and the routes answer
    /// as they do without it.
    #[tokio::test]
    async fn without_a_key_the_gate_is_transparent() {
        let Some((base, client)) = gated(SecurityConfig::default()).await else {
            return;
        };
        let health = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("sends");
        assert_eq!(health.status(), 200);
        let nope = client
            .get(format!("{base}/v1/nope"))
            .send()
            .await
            .expect("sends");
        assert_eq!(nope.status(), 404);
    }

    /// The configured key gates every path but the dashboard bundle: the
    /// three credentials answer, a wrong bearer does not fall through to
    /// a right cookie, an unknown path answers the gate's 401 and not the
    /// fallback's 404, the chat page is gated like every other path, and
    /// the bundle's own files pass while its methods do not.
    #[tokio::test]
    async fn the_key_gates_every_path_but_the_dashboard_bundle() {
        let Some((base, client)) = gated(keyed("k1")).await else {
            return;
        };
        let health = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("sends");
        assert_eq!(health.status(), 401);
        let headers = health.headers().clone();
        let body: Value = health.json().await.expect("json");
        assert_eq!(
            body,
            json!({"error": {
                "message": "missing or invalid API key",
                "type": "authentication_error",
            }})
        );
        assert_eq!(
            headers.get("www-authenticate").expect("the challenge"),
            "Bearer realm=\"mtplx\""
        );
        assert_eq!(
            headers.get("x-mtplx-server").expect("the server header"),
            "1"
        );
        for (name, value) in [
            ("authorization", "Bearer k1"),
            ("x-api-key", "k1"),
            ("cookie", "mtplx_browser_api_key=k1"),
        ] {
            let ok = client
                .get(format!("{base}/health"))
                .header(name, value)
                .send()
                .await
                .expect("sends");
            assert_eq!(ok.status(), 200, "{name}");
        }
        // A bearer that is present and wrong does not fall through to the
        // right cookie.
        let wrong = client
            .get(format!("{base}/health"))
            .header("Authorization", "Bearer wrong")
            .header("Cookie", "mtplx_browser_api_key=k1")
            .send()
            .await
            .expect("sends");
        assert_eq!(wrong.status(), 401);
        // The gate wraps the 404 fallback: an unknown path answers 401.
        let nope = client
            .get(format!("{base}/v1/nope"))
            .send()
            .await
            .expect("sends");
        assert_eq!(nope.status(), 401);
        // The chat page is gated like every other path.
        let page = client.get(format!("{base}/")).send().await.expect("sends");
        assert_eq!(page.status(), 401);
        let page = client
            .get(format!("{base}/"))
            .header("Authorization", "Bearer k1")
            .send()
            .await
            .expect("sends");
        assert_eq!(page.status(), 200);
        assert!(
            page.headers()
                .get("content-type")
                .expect("the type")
                .to_str()
                .expect("ascii")
                .starts_with("text/html")
        );
        // The dashboard bundle passes the gate: its own files answer the
        // fallback's 404, and its methods keep the key check.
        let bundle = client
            .get(format!("{base}/dashboard/x"))
            .send()
            .await
            .expect("sends");
        assert_eq!(bundle.status(), 404);
        let posted = client
            .post(format!("{base}/dashboard/x"))
            .send()
            .await
            .expect("sends");
        assert_eq!(posted.status(), 401);
    }

    /// Two requests per minute: the third answers 429 with `Retry-After`
    /// and no server header, and the body is the exact rate-limit one.
    #[tokio::test]
    async fn the_rate_limit_answers_429_once_the_window_is_full() {
        let config = SecurityConfig {
            rate_limit_per_minute: 2,
            ..SecurityConfig::default()
        };
        let Some((base, client)) = gated(config).await else {
            return;
        };
        for expected in [200, 200, 429] {
            let health = client
                .get(format!("{base}/health"))
                .send()
                .await
                .expect("sends");
            assert_eq!(health.status(), expected);
            if expected == 429 {
                let headers = health.headers().clone();
                let body: Value = health.json().await.expect("json");
                assert_eq!(
                    body,
                    json!({"error": {
                        "message": "rate limit exceeded",
                        "type": "rate_limit_error",
                    }})
                );
                let retry_after = headers
                    .get("retry-after")
                    .expect("Retry-After")
                    .to_str()
                    .expect("digits")
                    .parse::<u64>()
                    .expect("a number of seconds");
                assert!((59..=60).contains(&retry_after), "{retry_after}");
                assert!(
                    headers.get("x-mtplx-server").is_none(),
                    "the 429 carries no server header"
                );
            }
        }
    }

    /// The origin policy: a foreign `Origin` is refused 403, the
    /// request's own origin passes with nothing added, an allowlisted
    /// origin reads the API with the CORS headers and `Vary`, never the
    /// same-origin-only paths, and a preflight is answered before the
    /// key gate would 401 it.
    #[tokio::test]
    async fn origins_decide_who_may_read_the_answers() {
        let config = SecurityConfig {
            cors_origins: vec!["http://localhost:5173".to_owned()],
            ..SecurityConfig::default()
        };
        let Some((base, client)) = gated(config).await else {
            return;
        };
        foreign_origin_is_refused(&base, &client).await;
        own_origin_passes_with_nothing_added(&base, &client).await;
        allowlisted_origin_reads_the_api(&base, &client).await;
        allowlisted_origin_never_reaches_admin(&base, &client).await;
        preflight_answers_before_the_key_gate().await;
    }

    /// A foreign `Origin` is refused 403 with the exact body, the server
    /// header, and no `Access-Control-Allow-*` header.
    async fn foreign_origin_is_refused(base: &str, client: &reqwest::Client) {
        let evil = client
            .get(format!("{base}/health"))
            .header("Origin", "http://evil.example")
            .send()
            .await
            .expect("sends");
        assert_eq!(evil.status(), 403);
        let headers = evil.headers().clone();
        let body: Value = evil.json().await.expect("json");
        assert_eq!(
            body,
            json!({"error": {
                "message": "cross-origin request refused",
                "type": "origin_error",
            }})
        );
        assert_eq!(
            headers.get("x-mtplx-server").expect("the server header"),
            "1"
        );
        assert!(headers.get("access-control-allow-origin").is_none());
    }

    /// The request's own origin passes, and nothing is added.
    async fn own_origin_passes_with_nothing_added(base: &str, client: &reqwest::Client) {
        let own = client
            .get(format!("{base}/health"))
            .header("Origin", base)
            .send()
            .await
            .expect("sends");
        assert_eq!(own.status(), 200);
        assert!(own.headers().get("access-control-allow-origin").is_none());
    }

    /// The allowlisted origin reads the API, with the CORS headers.
    async fn allowlisted_origin_reads_the_api(base: &str, client: &reqwest::Client) {
        let allowed = client
            .get(format!("{base}/health"))
            .header("Origin", "http://localhost:5173")
            .send()
            .await
            .expect("sends");
        assert_eq!(allowed.status(), 200);
        assert_eq!(
            allowed
                .headers()
                .get("access-control-allow-origin")
                .expect("acao"),
            "http://localhost:5173"
        );
        assert_eq!(
            allowed
                .headers()
                .get("access-control-allow-credentials")
                .expect("acac"),
            "true"
        );
        assert_eq!(allowed.headers().get("vary").expect("vary"), "Origin");
    }

    /// An allowlisted origin never reaches the same-origin-only paths.
    async fn allowlisted_origin_never_reaches_admin(base: &str, client: &reqwest::Client) {
        let admin = client
            .get(format!("{base}/admin/sessions"))
            .header("Origin", "http://localhost:5173")
            .send()
            .await
            .expect("sends");
        assert_eq!(admin.status(), 403);
    }

    /// The preflight is answered before the key gate would 401 it, even
    /// with a key configured.
    async fn preflight_answers_before_the_key_gate() {
        let config = SecurityConfig {
            cors_origins: vec!["http://localhost:5173".to_owned()],
            ..keyed("k1")
        };
        let Some((base, client)) = gated(config).await else {
            return;
        };
        let preflight = client
            .request(
                reqwest::Method::OPTIONS,
                format!("{base}/v1/chat/completions"),
            )
            .header("Origin", "http://localhost:5173")
            .header("Access-Control-Request-Method", "POST")
            .header("Access-Control-Request-Headers", "content-type")
            .header("Access-Control-Request-Private-Network", "true")
            .send()
            .await
            .expect("sends");
        assert_eq!(preflight.status(), 200);
        let headers = preflight.headers();
        assert_eq!(
            headers.get("access-control-allow-origin").expect("acao"),
            "http://localhost:5173"
        );
        assert_eq!(
            headers
                .get("access-control-allow-credentials")
                .expect("acac"),
            "true"
        );
        assert_eq!(
            headers.get("access-control-allow-methods").expect("acam"),
            "POST"
        );
        assert_eq!(headers.get("access-control-max-age").expect("age"), "600");
        assert_eq!(headers.get("vary").expect("vary"), "Origin");
        assert_eq!(
            headers.get("access-control-allow-headers").expect("acah"),
            "content-type"
        );
        assert_eq!(
            headers
                .get("access-control-allow-private-network")
                .expect("apn"),
            "true"
        );
        assert_eq!(preflight.text().await.expect("the body"), "");
    }

    /// The browser sign-in: the query-key bootstrap redirects and sets
    /// the cookie, a bad key or an empty ticket is refused, a `//evil`
    /// `next` collapses to `/`, the POST form answers `"type":"auth"`
    /// when wrong and `{"ok":true,...}` when right, and a minted ticket
    /// signs in once.
    #[tokio::test]
    async fn browser_sign_in_mints_tickets_and_cookies() {
        let Some((base, client)) = gated(keyed("k1")).await else {
            return;
        };
        query_bootstrap_redirects_and_sets_the_cookie(&base, &client).await;
        wrong_key_and_empty_ticket_are_refused(&base, &client).await;
        protocol_relative_next_collapses_to_root(&base, &client).await;
        post_form_checks_its_key(&base, &client).await;
        minted_ticket_signs_in_once(&base, &client).await;
    }

    /// The query-key bootstrap redirects to `next` and sets the cookie.
    async fn query_bootstrap_redirects_and_sets_the_cookie(base: &str, client: &reqwest::Client) {
        let signed = client
            .get(format!(
                "{base}/mtplx/browser-auth?mtplx_api_key=k1&next=%2Fdashboard%2F"
            ))
            .send()
            .await
            .expect("sends");
        assert_eq!(signed.status(), 303);
        assert_eq!(
            signed.headers().get("location").expect("location"),
            "/dashboard/"
        );
        assert_eq!(
            signed.headers().get("set-cookie").expect("cookie"),
            security::browser_auth_cookie("k1", false).as_str()
        );
    }

    /// A bad key and an empty ticket are both refused 401.
    async fn wrong_key_and_empty_ticket_are_refused(base: &str, client: &reqwest::Client) {
        let bad = client
            .get(format!("{base}/mtplx/browser-auth?mtplx_api_key=bad"))
            .send()
            .await
            .expect("sends");
        assert_eq!(bad.status(), 401);
        let empty_ticket = client
            .get(format!("{base}/mtplx/browser-auth?ticket="))
            .send()
            .await
            .expect("sends");
        assert_eq!(empty_ticket.status(), 401);
    }

    /// A `//evil` `next` is protocol-relative, and collapses to `/`.
    async fn protocol_relative_next_collapses_to_root(base: &str, client: &reqwest::Client) {
        let evil = client
            .get(format!(
                "{base}/mtplx/browser-auth?mtplx_api_key=k1&next=//evil"
            ))
            .send()
            .await
            .expect("sends");
        assert_eq!(evil.status(), 303);
        assert_eq!(evil.headers().get("location").expect("location"), "/");
    }

    /// The POST form: a wrong key answers `"type":"auth"` with the two
    /// headers, a right one answers `{"ok":true,...}` with the cookie.
    async fn post_form_checks_its_key(base: &str, client: &reqwest::Client) {
        let wrong = client
            .post(format!("{base}/mtplx/browser-auth"))
            .body(r#"{"api_key":"bad"}"#)
            .send()
            .await
            .expect("sends");
        assert_eq!(wrong.status(), 401);
        let headers = wrong.headers().clone();
        let body: Value = wrong.json().await.expect("json");
        assert_eq!(
            body,
            json!({"error": {
                "message": "missing or invalid API key",
                "type": "auth",
            }})
        );
        assert_eq!(
            headers.get("www-authenticate").expect("the challenge"),
            "Bearer realm=\"mtplx\""
        );
        assert_eq!(
            headers.get("x-mtplx-server").expect("the server header"),
            "1"
        );
        let right = client
            .post(format!("{base}/mtplx/browser-auth"))
            .body(r#"{"api_key":"k1","next":"/x"}"#)
            .send()
            .await
            .expect("sends");
        assert_eq!(right.status(), 200);
        let cookie = right
            .headers()
            .get("set-cookie")
            .expect("cookie")
            .to_str()
            .expect("ascii")
            .to_owned();
        let body: Value = right.json().await.expect("json");
        assert_eq!(body, json!({"ok": true, "next": "/x"}));
        assert_eq!(cookie, security::browser_auth_cookie("k1", false));
    }

    /// The ticket endpoint: the minted URL carries the single-use ticket
    /// and the quoted `next`, and signs in once.
    async fn minted_ticket_signs_in_once(base: &str, client: &reqwest::Client) {
        let minted = client
            .post(format!("{base}/mtplx/browser-auth/ticket"))
            .header("Authorization", "Bearer k1")
            .body(r#"{"next":"/a b"}"#)
            .send()
            .await
            .expect("sends");
        assert_eq!(minted.status(), 200);
        let body: Value = minted.json().await.expect("json");
        assert_eq!(body["expires_in"], json!(60));
        let url = body["url"].as_str().expect("the url");
        assert!(
            url.starts_with(&format!("{base}/mtplx/browser-auth?ticket=")),
            "{url}"
        );
        assert!(url.ends_with("&next=%2Fa+b"), "{url}");
        let ticket = url
            .split("ticket=")
            .nth(1)
            .and_then(|rest| rest.split('&').next())
            .expect("the ticket");
        let redeemed = client
            .get(format!("{base}/mtplx/browser-auth?ticket={ticket}"))
            .send()
            .await
            .expect("sends");
        assert_eq!(redeemed.status(), 303);
        let again = client
            .get(format!("{base}/mtplx/browser-auth?ticket={ticket}"))
            .send()
            .await
            .expect("sends");
        assert_eq!(again.status(), 401);
    }

    /// The sign-in route is GET-only: HEAD answers the 405 fallback's
    /// answer, which the gate wraps.
    #[tokio::test]
    async fn head_on_browser_auth_is_method_not_allowed() {
        let Some((base, client)) = gated(keyed("k1")).await else {
            return;
        };
        let head = client
            .head(format!("{base}/mtplx/browser-auth"))
            .send()
            .await
            .expect("sends");
        assert_eq!(head.status(), 405);
    }
}
