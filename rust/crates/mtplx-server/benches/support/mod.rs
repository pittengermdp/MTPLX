//! A model-free server for the route benches: the real router and stream
//! writers over a [`FakeBackend`] that answers every prompt with one token,
//! repeated, as fast as the route takes it. A raw TCP client with a
//! preallocated buffer reads each answer, so the client adds no allocations
//! per token and next to no time.

use std::io::{Read as _, Write as _};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use mtplx_engine::FinishReason;
use mtplx_server::{AppState, FakeBackend, Script};
use serde_json::{Value, json};

/// The streaming routes, and each one's request for `n` tokens.
pub const ROUTES: [(&str, &str); 4] = [
    ("chat", "/v1/chat/completions"),
    ("completions", "/v1/completions"),
    ("responses", "/v1/responses"),
    ("messages", "/v1/messages"),
];

/// The body `route` streams `n` tokens for, with thinking off so every
/// token is answer text (the Responses stream, like Python's, shows no
/// reasoning text).
pub fn body(route: &str, n: usize) -> Value {
    let messages = json!([{"role": "user", "content": "Say hello."}]);
    match route {
        "chat" => {
            json!({"messages": messages, "stream": true, "max_tokens": n, "enable_thinking": false})
        }
        "completions" => json!({"prompt": "Say hello.", "stream": true, "max_tokens": n}),
        "responses" => {
            json!({"input": "Say hello.", "stream": true, "max_output_tokens": n, "reasoning": {"effort": "off"}})
        }
        _ => {
            json!({"messages": messages, "stream": true, "max_tokens": n, "thinking": {"type": "disabled"}})
        }
    }
}

/// The Qwen4 pack whose tokenizer and template the routes use:
/// `MTPLX_PARITY_PACK`, else the Quality pack under `~/.mtplx/models`.
fn pack() -> Option<PathBuf> {
    let path = std::env::var_os("MTPLX_PARITY_PACK")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| {
                Path::new(&home)
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            })
        })?;
    mtplx_pack::tokenizer_json_path(&path)
        .is_ok()
        .then_some(path)
}

/// A running fake server.
pub struct Server {
    /// Where it listens.
    pub addr: SocketAddr,
    /// The text of the one token it generates, as it appears in a frame.
    pub marker: Vec<u8>,
    _runtime: tokio::runtime::Runtime,
}

/// Start a fake server on a free port, or `None` without a Qwen4 pack.
///
/// # Panics
///
/// When the pack's tokenizer or the server state fails to load.
pub fn start() -> Option<Server> {
    let pack = pack()?;
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let ids = tokenizer
        .encode(" hello", false)
        .expect("the tokenizer encodes")
        .get_ids()
        .to_vec();
    let token = i64::from(ids[0]);
    let marker = tokenizer
        .decode(&[ids[0]], false)
        .expect("the tokenizer decodes")
        .trim()
        .as_bytes()
        .to_vec();
    let backend = Arc::new(FakeBackend::new(Arc::clone(&tokenizer), &pack));
    backend.fallback(Script::new(vec![token; 4096], FinishReason::Stop));
    let state = AppState::with_backend(&pack, Some("bench".into()), backend)
        .expect("the server state builds");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("a runtime");
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .expect("a port");
    let addr = listener.local_addr().expect("an address");
    runtime.spawn(mtplx_server::serve(listener, state, std::future::pending()));
    Some(Server {
        addr,
        marker,
        _runtime: runtime,
    })
}

/// One answer read to its end.
pub struct Answer {
    /// From sending the request to the first frame carrying the token.
    pub first_token: Duration,
    /// From sending the request to the end of the body.
    pub total: Duration,
    /// The bytes read, headers included.
    pub bytes: usize,
}

impl Server {
    /// `POST path` with `body`, read to the end into `buffer` (cleared
    /// first; give it room for the whole answer so it never grows).
    ///
    /// # Panics
    ///
    /// When the connection fails or the answer never carries the token.
    pub fn post(&self, path: &str, body: &Value, buffer: &mut Vec<u8>) -> Answer {
        let payload = body.to_string();
        let request = format!(
            "POST {path} HTTP/1.1\r\nhost: bench\r\ncontent-type: application/json\r\n\
             content-length: {}\r\nconnection: close\r\n\r\n{payload}",
            payload.len()
        );
        buffer.clear();
        let mut chunk = [0_u8; 16 * 1024];
        let started = Instant::now();
        let mut stream = TcpStream::connect(self.addr).expect("the server accepts");
        stream.set_nodelay(true).expect("nodelay");
        stream
            .write_all(request.as_bytes())
            .expect("the request goes out");
        let mut first_token = None;
        loop {
            let read = stream.read(&mut chunk).expect("the answer reads");
            if read == 0 {
                break;
            }
            let from = buffer.len().saturating_sub(self.marker.len());
            buffer.extend_from_slice(&chunk[..read]);
            if first_token.is_none()
                && buffer[from..]
                    .windows(self.marker.len())
                    .any(|w| w == self.marker.as_slice())
            {
                first_token = Some(started.elapsed());
            }
        }
        let total = started.elapsed();
        Answer {
            first_token: first_token.unwrap_or_else(|| {
                panic!(
                    "{path} never sent the token: {}",
                    String::from_utf8_lossy(buffer)
                )
            }),
            total,
            bytes: buffer.len(),
        }
    }
}
