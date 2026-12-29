//! `POST /v1/completions`, as Python's completions route answers it: a raw
//! prompt (text encoded with the tokenizer's special tokens, a list of
//! strings joined by newlines, or token ids), its text generated as it is,
//! no reasoning split. A stream sends text chunks and a final chunk with the
//! totals, then `[DONE]`. `echo` with `logprobs` and no tokens to generate
//! scores the prompt instead, answered as one JSON body whatever `stream`
//! says (`_prompt_scoring_response`).

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use mtplx_api::chat::ChatMeta;
use mtplx_api::encode::{
    ScoringTotals, Totals, completion, completion_chunk, completion_error_chunk,
    completion_final_chunk, prompt_scoring_body,
};
use mtplx_api::request::{
    CompletionKind, CompletionParams, Prompt, check_prompt_scoring, logprobs_top_k_limit,
    prompt_score_max_tokens,
};
use mtplx_api::sse::SseFrame;
use mtplx_api::{ApiError, ids};
use mtplx_engine::{Event, FinishReason};
use serde_json::{Map, Value};
use tokenizers::Tokenizer;

use crate::client_controls;
use crate::generate::{self, Ended, Job, Relay, Step};
use crate::http::{self, error_response, event_stream, json_body};
use crate::info::{Ticket, wide};
use crate::{AppState, DeltaDecoder, request_priority};

struct Prepared {
    job: Job,
    stream: bool,
    stop: Vec<String>,
    /// The request asked for the first token's logprobs.
    logprobs: bool,
    /// The request's control-ownership telemetry.
    stats: Map<String, Value>,
}

/// A scoring request: its job and the alternatives it asked for.
struct Scoring {
    job: Job,
    top_k: usize,
}

/// What the route runs for a request.
enum Plan {
    Generate(Prepared),
    Score(Scoring),
}

/// The closing totals, with the request's own `mtplx_stats` keys.
fn totals(
    prompt_tokens: usize,
    ended: &Ended,
    completion_tokens: usize,
    stats: &Map<String, Value>,
) -> Totals {
    let mut totals = generate::totals(prompt_tokens, ended, completion_tokens, None);
    generate::merge_stats(&mut totals.stats, stats);
    totals
}

fn prepare(state: &AppState, headers: &HeaderMap, bytes: &[u8]) -> Result<Plan, ApiError> {
    let body = json_body(bytes)?;
    let params = CompletionParams::parse(&body)?;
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
    let kind = params.check(prompt.len())?;
    let logprobs_top_k = match kind {
        CompletionKind::FirstTokenLogprobs(top_k) => Some(top_k),
        CompletionKind::Generate | CompletionKind::PromptScoring(_) => None,
    };
    // Scoring generates nothing, so only the context applies to it.
    let budget = if matches!(kind, CompletionKind::PromptScoring(_)) {
        generate::context_fits(state, prompt.len())?;
        None
    } else {
        Some(generate::token_budget(
            state,
            prompt.len(),
            params.max_tokens,
        )?)
    };
    let max_tokens = budget.as_ref().map_or(0, |budget| budget.max_tokens);
    // The sampler fields follow the client-controls gate; completions have
    // no thinking fields.
    let controls = state.request_controls(headers, params.metadata.as_ref());
    let (temperature, top_p, top_k) = if controls.sampler {
        (params.temperature, params.top_p, params.top_k)
    } else {
        (None, None, None)
    };
    let sampling = generate::sampling(state, temperature, top_p, top_k, params.seed)?;
    let priority = request_priority(headers, params.metadata.as_ref());
    if let CompletionKind::PromptScoring(top_k) = kind {
        check_prompt_scoring(
            top_k,
            prompt.len(),
            logprobs_top_k_limit(),
            prompt_score_max_tokens(),
        )?;
        return Ok(Plan::Score(Scoring {
            job: Job {
                session: None,
                prompt,
                max_tokens,
                sampling,
                priority,
                logprobs_top_k: None,
                score_top_k: Some(top_k),
                policy: None,
                vision: None,
                prefill_guard: None,
                prefill_chunk_tokens: None,
            },
            top_k,
        }));
    }
    let report = client_controls::SamplerReport {
        requested: (params.temperature, params.top_p, params.top_k),
        effective: (
            wide(sampling.temperature),
            wide(sampling.top_p),
            sampling.top_k,
        ),
    };
    let mut telemetry = client_controls::ownership_stats(&body, &controls, &report);
    if let Some(budget) = budget {
        telemetry.extend(budget.stats);
    }
    Ok(Plan::Generate(Prepared {
        job: Job {
            session: None,
            prompt,
            max_tokens,
            sampling,
            priority,
            logprobs_top_k,
            score_top_k: None,
            policy: None,
            vision: None,
            prefill_guard: None,
            prefill_chunk_tokens: None,
        },
        stream: params.stream,
        stop: params.stop,
        logprobs: logprobs_top_k.is_some(),
        stats: telemetry,
    }))
}

/// The route.
pub async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let plan = match prepare(&state, &headers, &body) {
        Ok(plan) => plan,
        Err(error) => return error_response(&error),
    };
    let meta = ChatMeta {
        id: ids::uuid_hex("cmpl-"),
        created: ids::unix_now(),
        model: state.model_id.clone(),
    };
    let mut prepared = match plan {
        Plan::Generate(prepared) => prepared,
        Plan::Score(scoring) => return score(&state, &meta, scoring).await,
    };
    let status = state.backend().status();
    let admission_request = crate::admission::AdmissionRequest {
        prompt: &prepared.job.prompt,
        max_new_tokens: prepared.job.max_tokens,
        mtp_depth: crate::admission::effective_mtp_depth(&status),
        session_id: None,
        commit_prompt_prefix: false,
        prompt_scoring: false,
        vision: false,
        requested_chunk_tokens: None,
        wide_prefill_rungs: crate::admission::wide_prefill_rungs(
            &status,
            prepared.job.prompt.len(),
        ),
        stream: prepared.stream,
        in_flight_includes_self: false,
    };
    let attempts = if prepared.stream {
        crate::admission::ADMISSION_WAIT_ATTEMPTS
    } else {
        0
    };
    let admitted = match crate::admission::admit_request_wait(&state, &admission_request, attempts) {
        crate::admission::AdmissionOutcome::Admitted(admitted) => admitted,
        crate::admission::AdmissionOutcome::Refused { error, .. } => return error_response(&error),
        crate::admission::AdmissionOutcome::Wait { receipt, .. } => {
            return error_response(&crate::admission::wait_expired_error(&receipt));
        }
    };
    if let Some(cap) = admitted.answer_token_cap {
        prepared.job.max_tokens = prepared.job.max_tokens.min(cap);
        prepared
            .stats
            .insert("effective_max_tokens".into(), serde_json::json!(prepared.job.max_tokens));
    }
    prepared.job.prefill_chunk_tokens = admitted.prefill_chunk_tokens;
    prepared.job.prefill_guard = Some(crate::admission::prefill_guard_for(&state, &admitted));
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
        stream(&state, meta, prompt_tokens, relay, ticket, prepared.stats)
    } else {
        let tokenizer = prepared
            .logprobs
            .then(|| Arc::clone(state.encoder.tokenizer()));
        collect(
            &state,
            meta,
            prompt_tokens,
            relay,
            ticket,
            tokenizer,
            prepared.stats,
        )
        .await
    }
}

/// Score the prompt and answer one JSON body. Python writes no metrics row
/// for a scored prompt, so neither does this route; the request is listed in
/// flight while it runs, and `/v1/mtplx/cancel/{id}` stops it between
/// chunks.
async fn score(state: &Arc<AppState>, meta: &ChatMeta, scoring: Scoring) -> Response {
    let Scoring { mut job, top_k } = scoring;
    let prompt = job.prompt.clone();
    let status = state.backend().status();
    let admission_request = crate::admission::AdmissionRequest::scoring(&prompt);
    let admitted =
        match crate::admission::admit_request_wait(state, &admission_request, 0) {
            crate::admission::AdmissionOutcome::Admitted(admitted) => admitted,
            crate::admission::AdmissionOutcome::Refused { error, .. } => return error_response(&error),
            crate::admission::AdmissionOutcome::Wait { receipt, .. } => {
                return error_response(&crate::admission::wait_expired_error(&receipt));
            }
        };
    let _ = &status;
    job.prefill_chunk_tokens = admitted.prefill_chunk_tokens;
    job.prefill_guard = Some(crate::admission::prefill_guard_for(state, &admitted));
    let ticket = Ticket::open(state, &meta.id, "completions", prompt.len(), "");
    let mut run = match generate::submit_with(state, job, ticket.cancel_flag()) {
        Ok(run) => run,
        Err(error) => return error_response(&error),
    };
    let generation = loop {
        match run.next().await {
            Some(Event::Done(generation)) => break generation,
            Some(Event::Token(_)) => {}
            Some(Event::Failed(message)) => {
                return error_response(&crate::failure::engine_failure(state, message));
            }
            None => {
                return error_response(
                    &ApiError::server("the engine dropped the prompt-scoring request")
                        .with_kind("server_error"),
                );
            }
        }
    };
    let Some(scores) = generation.prompt_scores else {
        let message = if matches!(generation.finish_reason, FinishReason::Cancelled) {
            "prompt scoring was cancelled before its last position"
        } else {
            "the engine returned no prompt scores"
        };
        return error_response(&ApiError::server(message).with_kind("server_error"));
    };
    let answer =
        crate::logprobs::prompt_scoring(state.encoder.tokenizer(), &prompt, &scores, top_k);
    let totals = ScoringTotals {
        prompt_tokens: prompt.len(),
        scored_positions: scores.rows.len(),
        top_k,
        chunk_rows: scores.chunk_rows,
        seconds: scores.seconds,
    };
    drop(ticket);
    Json(prompt_scoring_body(
        meta,
        &answer.text,
        answer.logprobs,
        &totals,
    ))
    .into_response()
}

fn stream(
    state: &Arc<AppState>,
    meta: ChatMeta,
    prompt_tokens: usize,
    mut relay: Relay,
    ticket: Ticket,
    stats: Map<String, Value>,
) -> Response {
    let (frames, response) = event_stream();
    let state = Arc::clone(state);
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
                    let error = crate::failure::engine_failure(&state, message);
                    http::send(
                        &frames,
                        &SseFrame::json(&completion_error_chunk(&meta, &error.error_object())),
                    )
                    .await;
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
        let totals = totals(prompt_tokens, &ended, relay.completion_tokens(), &stats);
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
    state: &Arc<AppState>,
    meta: ChatMeta,
    prompt_tokens: usize,
    mut relay: Relay,
    ticket: Ticket,
    logprobs: Option<Arc<Tokenizer>>,
    stats: Map<String, Value>,
) -> Response {
    let mut text = String::new();
    let ended = loop {
        let (deltas, ended) = match relay.next().await {
            Step::Deltas(deltas) => (deltas, None),
            Step::Finished(deltas, ended) => (deltas, Some(*ended)),
            Step::ToolBlock(_) => (Vec::new(), None),
            Step::Failed(message) => {
                return error_response(&crate::failure::engine_failure(state, message));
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
    let totals = totals(prompt_tokens, &ended, relay.completion_tokens(), &stats);
    Json(completion(&meta, &text, ended.reason, logprobs, totals)).into_response()
}
