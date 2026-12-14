//! `mtplx-rs bench run --harness http`: a prompt suite against a running
//! server, recorded in the shapes of the Python benchmark (`_cmd_bench_run`,
//! `mtplx/commands/public.py`).
//!
//! Python's harnesses load the model themselves (`depth-sweep`) or start a
//! server of their own (`direct-http`). This one only talks HTTP: each prompt
//! case is a streamed `/v1/chat/completions` request, its timings come from
//! the server's last chunk, and the run is written as Python writes one:
//! `records.jsonl` (one `BenchmarkRecord` per case), `decode-trace.jsonl`
//! (`decode_trace_bucket` events) and `envelope.json`, whose console
//! summary is what the command prints.
//!
//! The decode trace is measured on the client. A stream chunk can carry
//! more than one token (speculative decoding accepts several at once), so
//! the server's token count is spread over the chunks: each bucket gets the
//! share of `usage.completion_tokens` that its chunks are of all chunks.

use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use chrono::{DateTime, Local};
use serde_json::{Map, Value, json};

use crate::compare::{EXIT_STRICT_GATE, write_json};
use crate::envelope::{self, GateFlags};
use crate::http::{self, Flow, Streamed};
use crate::pyjson;
use crate::suite::{self, BenchmarkConfig, BenchmarkRecord, PromptCase, SuiteSource};
use crate::validators;

/// `EXIT_QUALITY`: a validator failed.
pub const EXIT_QUALITY: u8 = 4;
/// The seed of an HTTP run when none is given (Python's `_benchmark_seed`
/// for every harness but the cold depth sweep).
pub const DEFAULT_SEED: i64 = 42;
/// Where runs go when `--output-dir` is not given.
pub const DEFAULT_OUTPUT_DIR: &str = "outputs/cli/bench";
/// The longest silence allowed between two reads of a stream.
pub const READ_TIMEOUT: Duration = Duration::from_secs(600);

/// What `bench run --harness http` was asked to do.
#[derive(Clone, Debug)]
pub struct RunOptions {
    /// The server's base URL, without a trailing slash.
    pub base: String,
    /// A bearer key for an authenticated server.
    pub api_key: Option<String>,
    /// The model to name in requests; the server's first model when `None`.
    pub model: Option<String>,
    /// A packaged suite's name or a `.jsonl` path.
    pub suite: String,
    /// `--run-id`; `cli-bench-{suite}-{%Y%m%d-%H%M%S}` when `None`.
    pub run_id: Option<String>,
    /// `--output-dir`; [`DEFAULT_OUTPUT_DIR`] when `None`.
    pub output_dir: Option<PathBuf>,
    /// `--output`: the records file; `{output_dir}/{run_id}/records.jsonl` when `None`.
    pub output: Option<PathBuf>,
    /// The token budget; a case's own smaller budget wins.
    pub max_tokens: u64,
    /// Run only the first `limit` cases.
    pub limit: Option<usize>,
    /// The first case's seed (each later case adds its index).
    pub seed: Option<i64>,
    /// Sampler settings; the server's defaults for the model when `None`.
    pub temperature: Option<f64>,
    /// See [`RunOptions::temperature`].
    pub top_p: Option<f64>,
    /// See [`RunOptions::temperature`].
    pub top_k: Option<u64>,
    /// The decode-trace bucket width, in seconds.
    pub trace_interval_s: f64,
    /// `--strict`: the sustained product gates.
    pub strict: bool,
    /// `--strict-cold`: the cold 55 tok/s floor.
    pub strict_cold: bool,
    /// `--fanmax`: the run was fan-controlled.
    pub fan_controlled: bool,
}

/// A run, resolved: its id, its cases and where it writes.
#[derive(Clone, Debug)]
pub struct Plan {
    /// What was asked.
    pub options: RunOptions,
    /// The run id.
    pub run_id: String,
    /// Where the prompts come from.
    pub source: SuiteSource,
    /// The cases to run, in suite order.
    pub cases: Vec<PromptCase>,
    /// `{output_dir}/{run_id}`.
    pub output_dir: PathBuf,
    /// The records file.
    pub records: PathBuf,
    /// `envelope.json`.
    pub envelope: PathBuf,
    /// `decode-trace.jsonl`.
    pub decode_trace: PathBuf,
    /// The first case's seed.
    pub seed: i64,
}

/// The suite's name in a run id: the name given, or a file's stem.
fn suite_label(options: &RunOptions, source: &SuiteSource) -> String {
    match source {
        SuiteSource::Packaged(_) => options.suite.clone(),
        SuiteSource::File(path) => path.file_stem().map_or_else(
            || "suite".to_owned(),
            |stem| stem.to_string_lossy().into_owned(),
        ),
    }
}

impl Plan {
    /// Resolve `options` at time `now`: load the suite, name the run and
    /// its files.
    ///
    /// # Errors
    /// When the suite is unknown or cannot be read.
    pub fn new(options: RunOptions, now: &DateTime<Local>) -> Result<Self, String> {
        let source = suite::prompt_suite_path(Some(&options.suite))?;
        let mut cases = source.load()?;
        if let Some(limit) = options.limit {
            cases.truncate(limit);
        }
        let run_id = options.run_id.clone().unwrap_or_else(|| {
            let label = suite_label(&options, &source);
            format!("cli-bench-{label}-{}", now.format("%Y%m%d-%H%M%S"))
        });
        let root = options
            .output_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_OUTPUT_DIR));
        let output_dir = root.join(&run_id);
        let records = options
            .output
            .clone()
            .unwrap_or_else(|| output_dir.join("records.jsonl"));
        Ok(Self {
            seed: options.seed.unwrap_or(DEFAULT_SEED),
            envelope: output_dir.join("envelope.json"),
            decode_trace: output_dir.join("decode-trace.jsonl"),
            options,
            run_id,
            source,
            cases,
            output_dir,
            records,
        })
    }

    /// [`Plan::new`] at the local time now.
    ///
    /// # Errors
    /// As [`Plan::new`].
    pub fn at_now(options: RunOptions) -> Result<Self, String> {
        Self::new(options, &Local::now())
    }

    /// The sampler settings sent (`null`: the server's default).
    fn sampler(&self) -> Value {
        json!({
            "temperature": self.options.temperature,
            "top_p": self.options.top_p,
            "top_k": self.options.top_k,
        })
    }

    /// The plan `--dry-run` prints.
    #[must_use]
    pub fn to_value(&self) -> Value {
        let ids: Vec<&str> = self.cases.iter().map(|case| case.id.as_str()).collect();
        json!({
            "dry_run": true,
            "action": "bench run",
            "harness": "http",
            "url": self.options.base,
            "model": self.options.model,
            "suite": self.options.suite,
            "prompt_suite": self.source.display(),
            "prompts": ids,
            "run_id": self.run_id,
            "max_tokens": self.options.max_tokens,
            "seed": self.seed,
            "sampler": self.sampler(),
            "trace_interval_s": self.options.trace_interval_s,
            "strict": self.options.strict,
            "strict_cold": self.options.strict_cold,
            "fan_controlled": self.options.fan_controlled,
            "output": self.records.display().to_string(),
            "envelope": self.envelope.display().to_string(),
            "decode_trace": self.decode_trace.display().to_string(),
        })
    }

    /// The case's token budget: the smaller of the run's and its own.
    fn budget(&self, case: &PromptCase) -> u64 {
        self.options.max_tokens.min(case.max_tokens)
    }

    /// The case's seed: the run's plus the case's index.
    fn case_seed(&self, index: usize) -> i64 {
        self.seed
            .saturating_add(i64::try_from(index).unwrap_or(i64::MAX))
    }

    /// The `/v1/chat/completions` body for case `index`: its messages (or
    /// the prompt as one user message), the budget, the seed, the sampler
    /// settings given, and metadata that names the run and keeps the
    /// server's prompt cache out of it.
    #[must_use]
    pub fn request_body(&self, case: &PromptCase, index: usize, model: &str) -> Value {
        let messages = case
            .messages
            .clone()
            .unwrap_or_else(|| json!([{"role": "user", "content": case.prompt}]));
        let mut body = Map::new();
        body.insert("model".into(), json!(model));
        body.insert("messages".into(), messages);
        body.insert("max_tokens".into(), json!(self.budget(case)));
        body.insert("stream".into(), json!(true));
        body.insert("seed".into(), json!(self.case_seed(index)));
        if let Some(temperature) = self.options.temperature {
            body.insert("temperature".into(), json!(temperature));
        }
        if let Some(top_p) = self.options.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if let Some(top_k) = self.options.top_k {
            body.insert("top_k".into(), json!(top_k));
        }
        body.insert(
            "metadata".into(),
            json!({
                "client": "bench",
                "run_id": self.run_id,
                "prompt_id": case.id,
                "cache_mode": "bypass",
            }),
        );
        Value::Object(body)
    }
}

/// The decode-trace buckets of one streamed answer. `times` are the
/// seconds at which text chunks arrived; `tokens` is the answer's token
/// count. Buckets are `interval` wide from the first chunk; each holds the
/// chunks that arrived in it, the tokens they stand for (rounded so the
/// buckets sum to `tokens`) and the seconds since the previous bucket
/// ended, which keeps a stall between two buckets in the rate.
#[must_use]
pub fn trace_buckets(
    label: &str,
    prompt_id: &str,
    times: &[f64],
    tokens: u64,
    interval: f64,
) -> Vec<Value> {
    let (Some(&first), Some(&last)) = (times.first(), times.last()) else {
        return Vec::new();
    };
    let mut counts: Vec<(u64, u64)> = Vec::new();
    for &at in times {
        let offset = (at - first).max(0.0);
        let index = if interval > 0.0 {
            bucket_index(offset / interval)
        } else {
            0
        };
        match counts.last_mut() {
            Some((bucket, count)) if *bucket == index => *count += 1,
            _ => counts.push((index, 1)),
        }
    }
    let chunks = u128::from(u64::try_from(times.len()).unwrap_or(u64::MAX));
    let mut rows = Vec::new();
    let (mut seen, mut previous_total, mut previous_end) = (0_u128, 0_u64, first);
    for (bucket, count) in counts {
        seen += u128::from(count);
        let share = (seen * u128::from(tokens) * 2 + chunks) / (chunks * 2);
        let total = u64::try_from(share).unwrap_or(u64::MAX);
        let end = if interval > 0.0 {
            (first + bucket_end(bucket) * interval).min(last)
        } else {
            last
        };
        rows.push(json!({
            "event": "decode_trace_bucket",
            "label": label,
            "prompt_id": prompt_id,
            "bucket": bucket,
            "elapsed_s": (end - previous_end).max(0.0),
            "generated_tokens_delta": total - previous_total,
            "generated_tokens_total": total,
            "chunks_delta": count,
        }));
        previous_total = total;
        previous_end = end;
    }
    rows
}

/// `floor(position)` as a bucket index.
fn bucket_index(position: f64) -> u64 {
    format!("{:.0}", position.floor())
        .parse()
        .unwrap_or(u64::MAX)
}

/// The end of bucket `bucket`, in intervals.
fn bucket_end(bucket: u64) -> f64 {
    let high = u32::try_from(bucket >> 32).unwrap_or(u32::MAX);
    let low = u32::try_from(bucket & 0xFFFF_FFFF).unwrap_or(u32::MAX);
    f64::from(high) * 4_294_967_296.0 + f64::from(low) + 1.0
}

/// One case's answer, as the envelope reads it and the records file keeps it.
struct CaseResult {
    row: Value,
    record: BenchmarkRecord,
    trace: Vec<Value>,
}

/// The decode seconds: the server's `timings.predicted_ms`, else the time
/// from the first text chunk to the last.
fn decode_seconds(streamed: &Streamed) -> f64 {
    let server = streamed
        .timings
        .get("predicted_ms")
        .and_then(Value::as_f64)
        .filter(|ms| *ms > 0.0)
        .map(|ms| ms / 1000.0);
    server.unwrap_or_else(
        || match (streamed.text_times.first(), streamed.text_times.last()) {
            (Some(first), Some(last)) => last - first,
            _ => 0.0,
        },
    )
}

/// A count as a float.
fn count_f64(count: u64) -> f64 {
    let high = u32::try_from(count >> 32).unwrap_or(u32::MAX);
    let low = u32::try_from(count & 0xFFFF_FFFF).unwrap_or(u32::MAX);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

impl Plan {
    /// Turn case `index`'s stream into its row, record and trace buckets.
    fn case_result(
        &self,
        index: usize,
        case: &PromptCase,
        model: &str,
        streamed: Streamed,
    ) -> CaseResult {
        let chunks = u64::try_from(streamed.text_times.len()).unwrap_or(u64::MAX);
        let generated = streamed.completion_tokens().unwrap_or(chunks);
        let decode_s = decode_seconds(&streamed);
        let tok_s = (decode_s > 0.0).then(|| count_f64(generated) / decode_s);
        let budget = self.budget(case);
        let validations: Vec<Value> = if streamed.error.is_some() {
            Vec::new()
        } else {
            validators::validate_benchmark_output(&streamed.content, &case.category, &case.id)
                .iter()
                .map(validators::ValidationResult::to_value)
                .collect()
        };
        let accepted = streamed
            .timings
            .get("draft_n_accepted")
            .and_then(Value::as_u64);
        let row = json!({
            "prompt_id": case.id,
            "category": case.category,
            "token_budget": budget,
            "finish_reason": streamed.finish_reason,
            "hit_token_budget": streamed.finish_reason.as_deref() == Some("length") || generated >= budget,
            "generated_tokens": generated,
            "elapsed_s": decode_s,
            "tok_s": tok_s,
            "request_elapsed_s": streamed.elapsed_s,
            "ttft_s": streamed.text_times.first(),
            "accepted_tokens": accepted,
            "drafted_tokens": streamed.timings.get("draft_n").and_then(Value::as_u64),
            "validations": validations,
            "error": streamed.error,
        });
        let config = BenchmarkConfig {
            max_tokens: self.options.max_tokens,
            ..BenchmarkConfig::new("http", model)
        };
        let mut record = BenchmarkRecord::empty(case, &config);
        let mut sampler = self.sampler();
        sampler["seed"] = json!(self.case_seed(index));
        record.sampler = sampler;
        record.generated_tokens = generated;
        record.elapsed_s = decode_s;
        record.tok_s = tok_s;
        record.accepted_tokens = accepted;
        record.error.clone_from(&streamed.error);
        let trace = trace_buckets(
            &self.run_id,
            &case.id,
            &streamed.text_times,
            generated,
            self.options.trace_interval_s,
        );
        record.output = streamed.content;
        CaseResult { row, record, trace }
    }

    /// The envelope of a finished run: `build_benchmark_envelope`'s shape,
    /// with `harness: "http"`, the server as the model, and no telemetry or
    /// exactness smoke (neither can be measured from a client).
    fn envelope(&self, model: &str, rows: &[Value], trace: &Value, created_at: &str) -> Value {
        let rates: Vec<f64> = rows
            .iter()
            .filter_map(|row| row["tok_s"].as_f64())
            .collect();
        let mean = (!rates.is_empty()).then(|| {
            rates.iter().sum::<f64>() / count_f64(u64::try_from(rates.len()).unwrap_or(1))
        });
        let summary = json!({"mean_tok_s": mean});
        let runtime = envelope::runtime_metrics(&summary, rows);
        let telemetry = json!({"telemetry_unavailable": true});
        let mut failures = envelope::quality_failures(rows);
        for row in rows.iter().filter(|row| !row["error"].is_null()) {
            failures.push(json!({
                "prompt_id": row["prompt_id"],
                "validation": "bench_runtime_error",
                "detail": row["error"],
            }));
        }
        let flags = GateFlags {
            strict_cold: self.options.strict_cold,
            strict_product: self.options.strict,
            fan_controlled: self.options.fan_controlled,
        };
        let gates = envelope::strict_gates(&runtime, &self.options.suite, flags, &telemetry, trace);
        let strict_passed = (!gates.is_empty()).then(|| gates.values().all(|v| v == &json!(true)));
        let validations: Vec<Value> = rows
            .iter()
            .flat_map(|row| {
                let id = row["prompt_id"].clone();
                row["validations"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .map(move |mut v| {
                        v["prompt_id"] = id.clone();
                        v
                    })
            })
            .collect();
        json!({
            "run_id": self.run_id,
            "created_at": created_at,
            "suite": self.options.suite,
            "model": {"id": model, "source": "server", "url": self.options.base},
            "fan_controlled": self.options.fan_controlled,
            "harness": "http",
            "runtime_profile": null,
            "runtime_env": {},
            "fast_path_env": null,
            "runtime": runtime,
            "decode_trace": trace,
            "thermal": telemetry,
            "dispatch": {"dispatch_trace_attached": false, "command_buffers_per_token": null},
            "quality": {
                "passed": failures.is_empty(),
                "failures": failures,
                "validations": validations,
                "acceptance_smells": [],
            },
            "correctness": {
                "exactness_smoke": null,
                "full_exactness": null,
                "distribution_exactness": null,
            },
            "strict_gates": gates,
            "strict_passed": strict_passed,
            "artifacts": {
                "records": self.records.display().to_string(),
                "envelope": self.envelope.display().to_string(),
                "decode_trace": self.decode_trace.display().to_string(),
            },
        })
    }

    /// The exit status: 5 when a request failed, 4 when a validator failed,
    /// 5 when a strict gate asked for failed, else 0.
    fn exit_status(&self, rows: &[Value], envelope: &Value) -> u8 {
        if rows.iter().any(|row| !row["error"].is_null()) {
            return EXIT_STRICT_GATE;
        }
        if envelope["quality"]["passed"] != json!(true) {
            return EXIT_QUALITY;
        }
        if (self.options.strict || self.options.strict_cold)
            && envelope["strict_passed"] == json!(false)
        {
            return EXIT_STRICT_GATE;
        }
        0
    }
}

/// A finished run.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// What `envelope.json` holds.
    pub envelope: Value,
    /// What the command prints (`_bench_run_console_summary`).
    pub summary: Value,
    /// The exit status.
    pub exit: u8,
}

/// One progress line per case, for stderr.
fn progress_line(index: usize, total: usize, row: &Value) -> String {
    let id = row["prompt_id"].as_str().unwrap_or("");
    if let Some(error) = row["error"].as_str() {
        return format!("[{}/{total}] {id}: error: {error}", index + 1);
    }
    let tok_s = row["tok_s"]
        .as_f64()
        .map_or_else(|| "-".to_owned(), |rate| format!("{rate:.1}"));
    format!(
        "[{}/{total}] {id}: {} tokens, {tok_s} tok/s",
        index + 1,
        row["generated_tokens"]
    )
}

/// Run the plan against its server and write its files. `progress` gets a
/// line per case.
///
/// # Errors
/// When the server's model cannot be read, or a file cannot be written.
pub fn run(plan: &Plan, progress: &mut dyn FnMut(&str)) -> Result<Outcome, String> {
    let runtime = http::runtime()?;
    let probe = http::client(Duration::from_secs(15))?;
    let client = http::stream_client(READ_TIMEOUT)?;
    let base = plan.options.base.as_str();
    let key = plan.options.api_key.as_deref();
    let model = match &plan.options.model {
        Some(model) => model.clone(),
        None => runtime.block_on(http::first_model(&probe, base, key))?,
    };
    let url = format!("{base}/v1/chat/completions");
    let mut rows = Vec::new();
    let mut records = Vec::new();
    let mut trace = Vec::new();
    for (index, case) in plan.cases.iter().enumerate() {
        let body = plan.request_body(case, index, &model);
        let mut request = client.post(&url);
        if let Some(key) = key {
            request = request.bearer_auth(key);
        }
        let streamed = runtime.block_on(http::stream_chat(request, &body, |_| Flow::Continue));
        let result = plan.case_result(index, case, &model, streamed);
        progress(&progress_line(index, plan.cases.len(), &result.row));
        rows.push(result.row);
        records.push(result.record);
        trace.extend(result.trace);
    }
    fs::create_dir_all(&plan.output_dir)
        .map_err(|error| format!("{}: {error}", plan.output_dir.display()))?;
    suite::write_jsonl(&plan.records, &records)?;
    let text: String = trace.iter().fold(String::new(), |text, row| {
        text + &pyjson::line_sorted(row) + "\n"
    });
    fs::write(&plan.decode_trace, text)
        .map_err(|error| format!("{}: {error}", plan.decode_trace.display()))?;
    let summary = envelope::summarize_decode_trace(Some(&plan.decode_trace))?;
    let created_at = Local::now().format("%Y-%m-%dT%H:%M:%S%z").to_string();
    let envelope = plan.envelope(&model, &rows, &summary, &created_at);
    write_json(&plan.envelope, &envelope)?;
    let exit = plan.exit_status(&rows, &envelope);
    Ok(Outcome {
        summary: envelope::console_summary(&envelope),
        envelope,
        exit,
    })
}
