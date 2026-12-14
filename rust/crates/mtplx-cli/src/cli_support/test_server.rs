//! A tiny HTTP/1.1 listener for the tests: each connection gets one canned
//! answer, and every request head is kept so a test can check what was sent.

use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

pub struct Fake {
    pub port: u16,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Fake {
    /// `http://127.0.0.1:<port>`.
    pub fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Every request head so far, lowercased, oldest first.
    pub fn seen(&self) -> Vec<String> {
        self.seen.lock().unwrap().clone()
    }
}

/// Ports [`closed_port`] handed out. [`serve`] never listens on one, so a
/// test running in parallel cannot open a port another test counts on
/// being closed (the kernel may hand a just-released port out again).
static CLOSED: Mutex<Vec<u16>> = Mutex::new(Vec::new());

/// A listener on a free port that no test was promised as closed.
fn bind_open() -> TcpListener {
    // Held until a port is found, so each new bind gets another one.
    let mut refused = Vec::new();
    loop {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        if !CLOSED.lock().unwrap().contains(&port) {
            return listener;
        }
        refused.push(listener);
    }
}

/// Serves `answer(request head)` to every connection, on a free port.
pub fn serve(answer: impl Fn(&str) -> String + Send + 'static) -> Fake {
    let listener = bind_open();
    let port = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut bytes = Vec::new();
            let mut buf = [0u8; 2048];
            let end = loop {
                if let Some(at) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                    break Some(at + 4);
                }
                match stream.read(&mut buf) {
                    Ok(0) | Err(_) => break None,
                    Ok(n) => bytes.extend_from_slice(&buf[..n]),
                }
            };
            let Some(end) = end else { continue };
            let head = String::from_utf8_lossy(&bytes[..end]).to_lowercase();
            // Read the body too, so closing never resets the connection
            // under a client that is still writing.
            let length = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            while bytes.len() < end + length {
                match stream.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => bytes.extend_from_slice(&buf[..n]),
                }
            }
            let reply = answer(&head);
            log.lock().unwrap().push(head);
            let _ = stream.write_all(reply.as_bytes());
        }
    });
    Fake { port, seen }
}

/// An HTTP/1.1 response that closes its connection.
pub fn http(status: &str, headers: &[(&str, &str)], body: &str) -> String {
    let mut out = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in headers {
        let _ = write!(out, "{name}: {value}\r\n");
    }
    out.push_str("\r\n");
    out.push_str(body);
    out
}

/// A port nothing listens on (bound, then released).
pub fn closed_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    // Recorded before the listener closes, so `serve` already skips it.
    CLOSED.lock().unwrap().push(port);
    port
}

/// A `/health` body Python's identity check accepts.
pub const HEALTH: &str = r#"{"ok":true,"model":"qwen4-test","startup":{"pid":4242,"launch_id":null,"api_key_required":false}}"#;
