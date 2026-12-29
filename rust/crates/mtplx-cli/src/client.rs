//! A small blocking JSON client for a running `mtplx-rs serve`, for the
//! commands that talk to one (`settings`, `doctor`).
//!
//! A request that carries an API key first asks the origin's `/health`
//! without it, and sends the key only to a server that proves it is MTPLX,
//! as Python's `open_daemon_request` does. Redirects are followed only
//! within the same origin, so a key never reaches another host or port.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context as _, Result};
use reqwest::header::HeaderMap;
use serde_json::Value;

use crate::cli_support::{api_key, discover};

/// Where the server is: `--url`, else `--host` and `--port`, else the
/// server discovery finds; and the API key to send it.
#[derive(clap::Args, Clone, Debug)]
pub struct ServerArgs {
    /// The server's base URL; overrides --host and --port.
    #[arg(long)]
    pub url: Option<String>,
    /// The server's address.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// The server's port. Omitted, the running server is found: the MTPLX
    /// app's port, then 8091, 8003, 8000, 18083 and 18085.
    #[arg(long)]
    pub port: Option<u16>,
    /// The API key of a server started with one. Default: `MTPLX_API_KEY`,
    /// else `MTPLX_AUTH`.
    #[arg(long)]
    pub api_key: Option<String>,
    /// A file holding the API key.
    #[arg(long)]
    pub api_key_file: Option<PathBuf>,
}

impl ServerArgs {
    /// The API key: `--api-key`, `--api-key-file`, `MTPLX_API_KEY`, then
    /// `MTPLX_AUTH`. An empty or unreadable file is an error.
    pub fn api_key(&self) -> Result<Option<String>, String> {
        api_key::resolve_from_env(self.api_key.as_deref(), self.api_key_file.as_deref())
    }

    /// The base URL the flags name, without a trailing slash: `--url`, else
    /// `--host` and `--port`. `None` when the server is to be found.
    pub fn given_base(&self) -> Option<String> {
        if let Some(url) = &self.url {
            return Some(url.trim_end_matches('/').to_owned());
        }
        self.port.map(|port| discover::server_url(&self.host, port))
    }

    /// The base URL: the one the flags name, else the server discovery
    /// finds on `--host`.
    pub fn base(&self, key: Option<&str>) -> Result<String> {
        if let Some(base) = self.given_base() {
            return Ok(base);
        }
        let port = discover::find(&self.host, key)?;
        Ok(discover::server_url(&self.host, port))
    }
}

/// An HTTP answer: its status (`None` when the server did not answer) and
/// its JSON body (`Null` when it had none).
#[derive(Debug)]
pub struct Reply {
    pub status: Option<u16>,
    pub body: Value,
    /// Why there was no answer.
    pub error: Option<String>,
}

impl Reply {
    /// Whether the server answered with a 2xx status.
    pub fn ok(&self) -> bool {
        self.status.is_some_and(|s| (200..300).contains(&s))
    }

    /// Whether the server refused the request's credentials (401 or 403).
    pub fn auth_required(&self) -> bool {
        matches!(self.status, Some(401 | 403))
    }

    fn failed(error: String) -> Self {
        Self {
            status: None,
            body: Value::Null,
            error: Some(error),
        }
    }
}

/// An answer's raw parts.
#[derive(Debug, Default)]
pub struct Fetched {
    pub status: Option<u16>,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
    pub error: Option<String>,
}

impl From<Fetched> for Reply {
    fn from(fetched: Fetched) -> Self {
        Self {
            status: fetched.status,
            body: serde_json::from_slice(&fetched.body).unwrap_or(Value::Null),
            error: fetched.error,
        }
    }
}

/// The error and each of its causes, joined with `: `.
fn describe(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut cause = error.source();
    while let Some(next) = cause {
        text.push_str(": ");
        text.push_str(&next.to_string());
        cause = next.source();
    }
    text
}

/// Sends `request` and reads the whole answer.
pub async fn fetch(request: reqwest::RequestBuilder) -> Fetched {
    match request.send().await {
        Ok(response) => {
            let status = response.status().as_u16();
            let headers = response.headers().clone();
            match response.bytes().await {
                Ok(body) => Fetched {
                    status: Some(status),
                    headers,
                    body: body.to_vec(),
                    error: None,
                },
                Err(error) => Fetched {
                    error: Some(describe(&error)),
                    ..Fetched::default()
                },
            }
        }
        Err(error) => Fetched {
            error: Some(describe(&error)),
            ..Fetched::default()
        },
    }
}

pub fn runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")
}

/// Follows a redirect only to the same scheme, host and port, as Python's
/// `_SameOriginRedirectHandler`.
fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let same = attempt
            .previous()
            .last()
            .is_some_and(|from| from.origin() == attempt.url().origin());
        if attempt.previous().len() > 10 {
            attempt.error("too many redirects")
        } else if same {
            attempt.follow()
        } else {
            let to = attempt.url().to_string();
            attempt.error(format!("refused cross-origin redirect to {to}"))
        }
    })
}

pub fn http_client(timeout: Duration) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(timeout)
        .redirect(same_origin_redirects())
        .build()
        .context("building the HTTP client")
}

/// Whether `url`'s origin is an MTPLX server, asked without credentials
/// (Python's `_verify_mtplx_origin`): its `/health` is MTPLX's, or its 401
/// or 403 comes from MTPLX's gate.
async fn verify_origin(client: &reqwest::Client, origin: &str) -> bool {
    let health = fetch(client.get(format!("{origin}/health"))).await;
    match health.status {
        Some(status) if (200..300).contains(&status) => {
            serde_json::from_slice::<Value>(&health.body)
                .is_ok_and(|v| discover::is_mtplx_health(&v))
        }
        Some(status @ (401 | 403)) => {
            discover::is_mtplx_auth_challenge(status, &health.headers, &health.body)
                || discover::dashboard_identity(client, origin).await
        }
        _ => false,
    }
}

fn request(
    method: reqwest::Method,
    url: &str,
    body: Option<&Value>,
    timeout: Duration,
    key: Option<&str>,
) -> Result<Reply> {
    let client = http_client(timeout)?;
    let verifier = http_client(timeout.min(Duration::from_secs(2)))?;
    Ok(runtime()?.block_on(async {
        let mut request = client.request(method, url);
        if let Some(key) = key {
            let origin = match reqwest::Url::parse(url) {
                Ok(parsed) if matches!(parsed.scheme(), "http" | "https") => {
                    parsed.origin().ascii_serialization()
                }
                _ => return Reply::failed(format!("unsupported server URL: {url}")),
            };
            if !verify_origin(&verifier, &origin).await {
                return Reply::failed(format!(
                    "refused to send API key to unverified non-MTPLX server at {origin}"
                ));
            }
            request = request.bearer_auth(key).header("X-API-Key", key);
        }
        if let Some(body) = body {
            request = request.json(body);
        }
        Reply::from(fetch(request).await)
    }))
}

/// `GET url`, with the key when there is one.
pub fn get(url: &str, timeout: Duration, key: Option<&str>) -> Result<Reply> {
    request(reqwest::Method::GET, url, None, timeout, key)
}

/// `POST url` with a JSON body, with the key when there is one.
pub fn post(url: &str, body: &Value, timeout: Duration, key: Option<&str>) -> Result<Reply> {
    request(reqwest::Method::POST, url, Some(body), timeout, key)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::{ServerArgs, get, post};
    use crate::cli_support::test_server::{HEALTH, http, serve};

    #[test]
    fn the_base_url() {
        let args = ServerArgs {
            url: None,
            host: "127.0.0.1".into(),
            port: Some(8091),
            api_key: None,
            api_key_file: None,
        };
        assert_eq!(args.given_base().as_deref(), Some("http://127.0.0.1:8091"));
        let ipv6 = ServerArgs {
            host: "::1".into(),
            ..args.clone()
        };
        assert_eq!(ipv6.given_base().as_deref(), Some("http://[::1]:8091"));
        let url = ServerArgs {
            url: Some("http://box:9000/".into()),
            ..args.clone()
        };
        assert_eq!(url.given_base().as_deref(), Some("http://box:9000"));
        let found = ServerArgs { port: None, ..args };
        assert_eq!(found.given_base(), None);
    }

    #[test]
    fn a_key_goes_only_to_a_proven_server() {
        let foreign = serve(|_| http("200 OK", &[], r#"{"ok":true}"#));
        let reply = get(
            &format!("{}/v1/mtplx/settings", foreign.base()),
            Duration::from_secs(5),
            Some("k1"),
        )
        .unwrap();
        assert_eq!(reply.status, None);
        let error = reply.error.unwrap_or_default();
        assert!(
            error.starts_with(
                "refused to send API key to unverified non-MTPLX server at http://127.0.0.1:"
            ),
            "{error}"
        );
        let seen = foreign.seen();
        assert_eq!(seen.len(), 1, "{seen:?}");
        assert!(seen[0].starts_with("get /health "));
        assert!(!seen[0].contains("authorization") && !seen[0].contains("x-api-key"));
    }

    #[test]
    fn a_key_goes_as_bearer_and_x_api_key() {
        let server = serve(|head| {
            if head.starts_with("get /health ") {
                http(
                    "401 Unauthorized",
                    &[("X-MTPLX-Server", "1")],
                    r#"{"error":{"message":"missing or invalid API key"}}"#,
                )
            } else if head.contains("authorization: bearer k1") && head.contains("x-api-key: k1") {
                http("200 OK", &[], r#"{"ok":true,"applied":{"top_k":4}}"#)
            } else {
                http("401 Unauthorized", &[("X-MTPLX-Server", "1")], "")
            }
        });
        let url = format!("{}/v1/mtplx/settings", server.base());
        let reply = post(
            &url,
            &json!({"top_k": 4}),
            Duration::from_secs(5),
            Some("k1"),
        )
        .unwrap();
        assert!(reply.ok(), "{reply:?}");
        assert_eq!(reply.body["applied"]["top_k"], 4);
        let refused = get(&url, Duration::from_secs(5), None).unwrap();
        assert!(refused.auth_required());
    }

    #[test]
    fn redirects_stay_on_the_same_origin() {
        let elsewhere = serve(|_| http("200 OK", &[], HEALTH));
        let target = format!("{}/health", elsewhere.base());
        let server = serve(move |head| {
            if head.starts_with("get /away ") {
                http("302 Found", &[("Location", target.as_str())], "")
            } else if head.starts_with("get /here ") {
                http("302 Found", &[("Location", "/health")], "")
            } else {
                http("200 OK", &[], HEALTH)
            }
        });
        let away = get(
            &format!("{}/away", server.base()),
            Duration::from_secs(5),
            None,
        )
        .unwrap();
        assert_eq!(away.status, None);
        assert!(
            away.error
                .as_deref()
                .is_some_and(|e| e.contains("refused cross-origin redirect")),
            "{away:?}"
        );
        assert!(
            elsewhere.seen().is_empty(),
            "the other origin was never asked"
        );
        let here = get(
            &format!("{}/here", server.base()),
            Duration::from_secs(5),
            None,
        )
        .unwrap();
        assert!(here.ok(), "{here:?}");
        assert_eq!(here.body["model"], "qwen4-test");
    }
}
