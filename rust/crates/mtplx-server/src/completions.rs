//! `POST /v1/completions`, as Python's completions route answers it: a raw
//! prompt (text encoded with the tokenizer's special tokens, a list of
//! strings joined by newlines, or token ids), its text generated as it is,
//! no reasoning split. A stream sends text chunks and a final chunk with the
//! totals, then `[DONE]`.

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use mtplx_api::chat::ChatMeta;
use mtplx_api::encode::{completion, completion_chunk, completion_final_chunk};
use mtplx_api::request::{CompletionKind, CompletionParams, Prompt};
use mtplx_api::sse::SseFrame;
use mtplx_api::{ApiError, ids};
use tokenizers::Tokenizer;

use crate::generate::{self, Job, Relay, Step, totals};
use crate::http::{self, error_response, event_stream, json_body};
use crate::info::Ticket;
use crate::{AppState, DeltaDecoder, request_priority};

struct Prepared {
    job: Job,
    stream: bool,
    stop: Vec<String>,
    /// The request asked for the first token's logprobs.
    logprobs: bool,
}

fn prepare(state: &AppState, headers: &HeaderMap, bytes: &[u8]) -> Result<Prepared, ApiError> {
    let params = CompletionParams::parse(&json_body(bytes)?)?;
    let prompt: Vec<i64> = match &params.prompt {
        Prompt::Ids(ids) => ids.clone(),
        Prompt::Text(text) if text.is_empty() => Vec::new(),
        Prompt::Text(text) => state
            .encoder
            .tokenizer()
            .encode(text.as_str(), true)
            .map_err(|error| ApiError::bad_request(error.to_string()))?
            .get_ids()
            .iter()
            .map(|&id| i64::from(id))
            .collect(),
    };
    let logprobs_top_k = match params.check(prompt.len())? {
        CompletionKind::Generate => None,
        CompletionKind::FirstTokenLogprobs(top_k) => Some(top_k),
        // Scoring every prompt row needs each row's logits, a design of its
        // own (plan section 5f); until then the request is refused.
        CompletionKind::PromptScoring(_) => {
            return Err(ApiError::bad_request(
                "prompt scoring (echo with logprobs) is not served by the MTPLX Rust port yet",
            ));
        }
    };
    let max_tokens = generate::token_budget(state, prompt.len(), params.max_tokens)?;
    let sampling = generate::sampling(
        state,
        params.temperature,
        params.top_p,
        params.top_k,
        params.seed,
    )?;
    Ok(Prepared {
        job: Job {
            session: None,
            prompt,
            max_tokens,
            sampling,
            priority: request_priority(headers, params.metadata.as_ref()),
            logprobs_top_k,
            vision: None,
        },
        stream: params.stream,
        stop: params.stop,
        logprobs: logprobs_top_k.is_some(),
    })
}

/// The route.
pub async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let prepared = match prepare(&state, &headers, &body) {
        Ok(prepared) => prepared,
        Err(error) => return error_response(&error),
    };
    let meta = ChatMeta {
        id: ids::uuid_hex("cmpl-"),
        created: ids::unix_now(),
        model: state.model_id.clone(),
    };
    let prompt_tokens = prepared.job.prompt.len();
    let ticket = Ticket::open(&state, &meta.id, "completions", prompt_tokens, "");
    let run = match generate::submit_with(&state, prepared.job, ticket.cancel_flag()) {
        Ok(run) => run,
        Err(error) => return error_response(&error),
    };
    // Python's completions text keeps the special tokens the chat routes
    // read as structure.
    let decoder = DeltaDecoder::new(
        Arc::clone(state.encoder.tokenizer()),
        false,
        state.stop_ids.clone(),
        prepared.stop,
    )
    .with_special_tokens();
    let relay = Relay::new(run, decoder);
    if prepared.stream {
        stream(meta, prompt_tokens, relay, ticket)
    } else {
        let tokenizer = prepared
            .logprobs
            .then(|| Arc::clone(state.encoder.tokenizer()));
        collect(meta, prompt_tokens, relay, ticket, tokenizer).await
    }
}

fn stream(meta: ChatMeta, prompt_tokens: usize, mut relay: Relay, ticket: Ticket) -> Response {
    let (frames, response) = event_stream();
    tokio::spawn(async move {
        let ended = loop {
            let step = tokio::select! {
                () = frames.closed() => return,
                step = relay.next() => step,
            };
            let (deltas, ended) = match step {
                Step::Deltas(deltas) => (deltas, None),
                Step::Finished(deltas, ended) => (deltas, Some(*ended)),
                Step::ToolBlock(_) => (Vec::new(), None),
                Step::Failed(message) => {
                    let error = ApiError::server(message).with_kind("server_error");
                    http::send(&frames, &SseFrame::json(&error.body())).await;
                    http::send(&frames, &SseFrame::done()).await;
                    return;
                }
            };
            for delta in deltas.iter().filter(|d| !d.text.is_empty()) {
                let chunk = completion_chunk(&meta, &delta.text);
                if !http::send(&frames, &SseFrame::json(&chunk)).await {
                    return;
                }
            }
            ticket.progress(relay.completion_tokens());
            if let Some(ended) = ended {
                break ended;
            }
        };
        ticket.finish(&ended, relay.completion_tokens(), ended.reason);
        let totals = totals(prompt_tokens, &ended, relay.completion_tokens(), None);
        let last = completion_final_chunk(&meta, ended.reason, totals);
        if http::send(&frames, &SseFrame::json(&last)).await {
            http::send(&frames, &SseFrame::done()).await;
        }
    });
    response
}

/// The non-stream answer; `logprobs` holds the tokenizer that names the
/// first token's alternatives, for a request that asked for them.
async fn collect(
    meta: ChatMeta,
    prompt_tokens: usize,
    mut relay: Relay,
    ticket: Ticket,
    logprobs: Option<Arc<Tokenizer>>,
) -> Response {
    let mut text = String::new();
    let ended = loop {
        let (deltas, ended) = match relay.next().await {
            Step::Deltas(deltas) => (deltas, None),
            Step::Finished(deltas, ended) => (deltas, Some(*ended)),
            Step::ToolBlock(_) => (Vec::new(), None),
            Step::Failed(message) => {
                return error_response(&ApiError::server(message).with_kind("server_error"));
            }
        };
        for delta in deltas {
            text.push_str(&delta.text);
        }
        if let Some(ended) = ended {
            break ended;
        }
    };
    let logprobs = match logprobs {
        Some(tokenizer) => match crate::logprobs::first_token(ended.first_logprobs.as_ref()) {
            Ok(first) => Some(crate::logprobs::completion(&tokenizer, &first)),
            Err(error) => return error_response(&error),
        },
        None => None,
    };
    ticket.finish(&ended, relay.completion_tokens(), ended.reason);
    let totals = totals(prompt_tokens, &ended, relay.completion_tokens(), None);
    Json(completion(&meta, &text, ended.reason, logprobs, totals)).into_response()
}
