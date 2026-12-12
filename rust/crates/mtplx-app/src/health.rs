//! Reading `/health` once a second on a background thread.
//!
//! The request is a plain HTTP/1.0 `GET` on a local socket: the server sends
//! a JSON body with a length and closes, so no HTTP client library is needed.

use std::io::{Read as _, Write as _};
use std::net::{TcpStream, ToSocketAddrs as _};
use std::time::Duration;

use serde_json::Value;
use tokio::sync::mpsc;

/// The latest reading.
#[derive(Clone, Debug, PartialEq)]
pub enum Poll {
    /// No answer yet.
    Waiting,
    /// The server did not answer; why.
    Unreachable(String),
    /// The `/health` document.
    Health(Value),
}

/// `host:port` of an `http://host:port[/…]` URL.
fn authority(url: &str) -> Result<&str, String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("{url}: only http:// URLs are supported"))?;
    Ok(rest.split('/').next().unwrap_or(rest))
}

fn fetch(url: &str) -> Result<Value, String> {
    let host = authority(url)?;
    let address = host
        .to_socket_addrs()
        .map_err(|e| format!("{host}: {e}"))?
        .next()
        .ok_or_else(|| format!("{host}: no address"))?;
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(1))
        .map_err(|e| format!("{host}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .map_err(|e| e.to_string())?;
    write!(
        stream,
        "GET /health HTTP/1.0\r\nHost: {host}\r\nAccept: application/json\r\n\r\n"
    )
    .map_err(|e| e.to_string())?;
    let mut response = Vec::new();
    stream
        .read_to_end(&mut response)
        .map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&response);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| "a response without a body".to_owned())?;
    let status = head.lines().next().unwrap_or_default();
    if status.split_whitespace().nth(1) != Some("200") {
        return Err(format!("/health answered {status}"));
    }
    serde_json::from_str(body).map_err(|e| format!("/health: {e}"))
}

/// Start polling `url`; readings arrive on the returned channel until it is dropped.
pub fn poller(url: String) -> mpsc::UnboundedReceiver<Poll> {
    let (sender, receiver) = mpsc::unbounded_channel();
    std::thread::spawn(move || {
        loop {
            let reading = match fetch(&url) {
                Ok(health) => Poll::Health(health),
                Err(reason) => Poll::Unreachable(reason),
            };
            if sender.send(reading).is_err() {
                break;
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    });
    receiver
}

#[cfg(test)]
mod tests {
    use super::authority;

    #[test]
    fn authority_of_urls() {
        assert_eq!(authority("http://127.0.0.1:8091"), Ok("127.0.0.1:8091"));
        assert_eq!(
            authority("http://localhost:8091/health"),
            Ok("localhost:8091")
        );
        assert!(authority("https://x").is_err());
    }
}
