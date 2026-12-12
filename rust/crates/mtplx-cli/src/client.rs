//! A small blocking JSON client for a running `mtplx-rs serve`, for the
//! commands that talk to one (`settings`, `doctor`).

use std::time::Duration;

use anyhow::{Context as _, Result};
use serde_json::Value;

/// Where the server is: `--url`, else `http://{host}:{port}`.
#[derive(clap::Args, Clone, Debug)]
pub struct ServerArgs {
    /// The server's base URL; overrides --host and --port.
    #[arg(long)]
    pub url: Option<String>,
    /// The server's address.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// The server's port (`mtplx-rs serve` listens on 8091 by default).
    #[arg(long, default_value_t = 8091)]
    pub port: u16,
}

impl ServerArgs {
    /// The base URL, without a trailing slash.
    pub fn base(&self) -> String {
        self.url.as_deref().map_or_else(
            || format!("http://{}:{}", self.host, self.port),
            |url| url.trim_end_matches('/').to_owned(),
        )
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
}

fn runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")
}

async fn send(request: reqwest::RequestBuilder) -> Reply {
    match request.send().await {
        Ok(response) => {
            let status = response.status().as_u16();
            let body = response.json::<Value>().await.unwrap_or(Value::Null);
            Reply {
                status: Some(status),
                body,
                error: None,
            }
        }
        Err(error) => Reply {
            status: None,
            body: Value::Null,
            error: Some(error.to_string()),
        },
    }
}

fn client(timeout: Duration) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(timeout)
        .build()
        .context("building the HTTP client")
}

/// `GET url`.
pub fn get(url: &str, timeout: Duration) -> Result<Reply> {
    let client = client(timeout)?;
    Ok(runtime()?.block_on(send(client.get(url))))
}

/// `POST url` with a JSON body.
pub fn post(url: &str, body: &Value, timeout: Duration) -> Result<Reply> {
    let client = client(timeout)?;
    Ok(runtime()?.block_on(send(client.post(url).json(body))))
}

#[cfg(test)]
mod tests {
    use super::ServerArgs;

    #[test]
    fn the_base_url() {
        let args = ServerArgs {
            url: None,
            host: "127.0.0.1".into(),
            port: 8091,
        };
        assert_eq!(args.base(), "http://127.0.0.1:8091");
        let args = ServerArgs {
            url: Some("http://box:9000/".into()),
            ..args
        };
        assert_eq!(args.base(), "http://box:9000");
    }
}
