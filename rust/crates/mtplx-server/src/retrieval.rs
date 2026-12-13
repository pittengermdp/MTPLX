//! `POST /v1/embeddings` and `POST /v1/rerank`. The Rust port serves no
//! embedding or reranking model yet, so both answer as Python does when
//! none is configured: a 404 that says how to start one.

use axum::body::Bytes;
use axum::response::Response;
use mtplx_api::ApiError;

use crate::http::{error_response, json_body};

/// The 404 of a retrieval route, after the body has been read as JSON.
fn unconfigured(body: &[u8], message: &str) -> Response {
    match json_body(body) {
        Ok(_) => error_response(&ApiError::http(404, message)),
        Err(error) => error_response(&error),
    }
}

/// `POST /v1/embeddings`.
pub async fn embeddings(body: Bytes) -> Response {
    unconfigured(
        &body,
        "no embedding model is configured; start MTPLX with --embedding-model",
    )
}

/// `POST /v1/rerank`.
pub async fn rerank(body: Bytes) -> Response {
    unconfigured(
        &body,
        "no reranking model is configured; start MTPLX with --reranker-model",
    )
}
