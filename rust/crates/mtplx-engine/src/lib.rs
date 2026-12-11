//! Generation over the MTPLX Rust model.
//!
//! [`Engine`] is `generate_ar` of `mtplx/generation.py` for temperature 0:
//! the prompt but its last token is prefilled cache-only in chunks of
//! [`PREFILL_CHUNK_ROWS`] rows, the last prompt token is run for its logits,
//! and then one token at a time is decoded until a stop id or the token budget.
//!
//! MLX arrays are not `Send`, so a model lives on the thread that loaded it.
//! [`EngineHandle`] owns that thread (as the Python `ModelWorkScheduler` owns
//! its worker) and takes requests over a channel.

mod block;
mod handle;
mod mtp;
mod sampling;

pub use handle::{EngineConfig, EngineHandle, EngineState, EngineStatus, Event, Request};
pub use mtp::SpecStats;
pub use sampling::{Sampler, SamplingParams};

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_qwen4::{Cache, Model};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

/// Rows per cache-only prefill forward: `_DEFAULT_PREFILL_CHUNK_ROWS`.
pub const PREFILL_CHUNK_ROWS: usize = 2048;

/// Errors of the engine.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The model failed.
    #[error(transparent)]
    Model(#[from] mtplx_qwen4::Error),
    /// An MLX operation failed.
    #[error(transparent)]
    Mlx(#[from] mtplx_mlx::mlx_rs::error::Exception),
    /// The tokenizer could not be loaded or failed.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// The request cannot be served.
    #[error("{0}")]
    Request(String),
    /// The engine thread is gone.
    #[error("the engine thread stopped")]
    Stopped,
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// A stop token was produced.
    Stop,
    /// The token budget ran out.
    Length,
    /// The caller stopped it.
    Cancelled,
}

/// A finished generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Generation {
    /// The generated ids, the stop token included when there was one.
    pub tokens: Vec<i64>,
    /// Why it ended.
    pub finish_reason: FinishReason,
    /// Seconds from the request to the first token.
    pub prefill_seconds: f64,
    /// Seconds spent decoding after the first token.
    pub decode_seconds: f64,
    /// For each generated token, the five best ids and their logits, when asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trace: Vec<TopLogits>,
    /// What the speculation did, for a speculative generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculation: Option<SpecStats>,
}

/// The five highest logits of one step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLogits {
    /// Token ids, best first.
    pub top_ids: Vec<i64>,
    /// Their logits as float32.
    pub top_logits: Vec<f32>,
}

/// The limits of one generation.
#[derive(Debug, Clone, Copy)]
pub struct GenerateOptions<'a> {
    /// Most tokens to generate.
    pub max_tokens: usize,
    /// Token ids that end the generation (the stop id is kept).
    pub stop_ids: &'a BTreeSet<i64>,
    /// Record the top-5 logits of each emitted token's row (the speculative
    /// paths record the verify row that produced it).
    pub trace: bool,
}

/// A loaded model and tokenizer.
pub struct Engine {
    model: Model,
    tokenizer: Arc<Tokenizer>,
    stop_ids: BTreeSet<i64>,
    pack: PathBuf,
}

impl Engine {
    /// Load the pack at `pack`: the model, the tokenizer and the default stop ids.
    ///
    /// # Errors
    ///
    /// Fails when the model or the tokenizer cannot be loaded.
    pub fn load(pack: &Path) -> Result<Self> {
        Self::load_with(pack, Arc::new(load_tokenizer(pack)?))
    }

    /// Load the model of the pack at `pack` with an already loaded tokenizer.
    ///
    /// # Errors
    ///
    /// Fails when the model cannot be loaded.
    pub fn load_with(pack: &Path, tokenizer: Arc<Tokenizer>) -> Result<Self> {
        let (model, _report) = Model::load(pack)?;
        let stop_ids = default_stop_ids(pack, &tokenizer)?;
        Ok(Self {
            model,
            tokenizer,
            stop_ids,
            pack: pack.to_path_buf(),
        })
    }

    /// The pack directory.
    #[must_use]
    pub fn pack(&self) -> &Path {
        &self.pack
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// The ids a generation stops on by default.
    #[must_use]
    pub fn stop_ids(&self) -> &BTreeSet<i64> {
        &self.stop_ids
    }

    /// Decode `ids` to text, special tokens kept.
    ///
    /// # Errors
    ///
    /// Fails when an id is out of the vocabulary.
    pub fn decode(&self, ids: &[i64]) -> Result<String> {
        let ids: Vec<u32> = ids
            .iter()
            .map(|&id| u32::try_from(id).map_err(|_| Error::Request(format!("token id {id}"))))
            .collect::<Result<_>>()?;
        self.tokenizer
            .decode(&ids, false)
            .map_err(|e| Error::Tokenizer(e.to_string()))
    }

    /// Greedy generation from `prompt`, calling `on_token` with each new id;
    /// `on_token` returning `false` stops it.
    ///
    /// # Errors
    ///
    /// Fails for an empty prompt, a context past what the model serves, or
    /// when MLX fails.
    pub fn generate_greedy(
        &self,
        prompt: &[i64],
        max_tokens: usize,
        stop_ids: &BTreeSet<i64>,
        trace: bool,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<Generation> {
        self.generate_greedy_observed(
            prompt,
            max_tokens,
            stop_ids,
            trace,
            on_token,
            &mut |_, _| {},
        )
    }

    /// [`Engine::generate_greedy`], handing `observe` what
    /// [`Model::forward_observed`] hands out, forward after forward.
    ///
    /// # Errors
    ///
    /// As [`Engine::generate_greedy`].
    pub fn generate_greedy_observed(
        &self,
        prompt: &[i64],
        max_tokens: usize,
        stop_ids: &BTreeSet<i64>,
        trace: bool,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Generation> {
        let mut sampler = Sampler::new(SamplingParams::greedy());
        let options = GenerateOptions {
            max_tokens,
            stop_ids,
            trace,
        };
        self.generate(prompt, &options, &mut sampler, on_token, observe)
    }

    /// The most tokens a context may hold: the dense attention limit.
    #[must_use]
    pub fn context_limit(&self) -> usize {
        usize::try_from(mtplx_qwen4::attention::DENSE_CONTEXT_LIMIT).unwrap_or(0)
    }

    /// Generate from `prompt` with `sampler`, calling `on_token` with each new
    /// id; `on_token` returning `false` stops it. At most `max_tokens` come,
    /// and never more than the context has room for.
    ///
    /// # Errors
    ///
    /// Fails for an empty prompt, a prompt longer than the context, or when
    /// MLX fails.
    pub fn generate(
        &self,
        prompt: &[i64],
        options: &GenerateOptions<'_>,
        sampler: &mut Sampler,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Generation> {
        let GenerateOptions {
            max_tokens,
            stop_ids,
            trace,
        } = *options;
        let started = Instant::now();
        let Some((&last, head)) = prompt.split_last() else {
            return Err(Error::Request("the prompt is empty".into()));
        };
        let limit = self.context_limit();
        if prompt.len() > limit {
            return Err(Error::Request(format!(
                "the prompt has {} tokens; this build serves contexts up to {limit}",
                prompt.len()
            )));
        }
        // The last token is never fed back, so the context holds one more.
        let budget = max_tokens.min(limit + 1 - prompt.len());
        let mut cache = self.model.new_cache();
        self.prefill(head, &mut cache, observe)?;
        let mut logits = self.step(last, &mut cache, observe)?;
        let mut tokens = Vec::new();
        let mut tops = Vec::new();
        let mut first_token_at = None;
        let finish_reason = loop {
            if trace {
                tops.push(top_logits(&logits)?);
            }
            let token = sampler.sample(&logits)?;
            tokens.push(token);
            if first_token_at.is_none() {
                first_token_at = Some(Instant::now());
            }
            let stop = stop_ids.contains(&token);
            let full = tokens.len() >= budget;
            // Start the next forward before streaming this token, so the
            // callback runs while the GPU works. A cancel costs that one step.
            if !stop && !full {
                logits = self.step(token, &mut cache, observe)?;
            }
            if !on_token(token) {
                break FinishReason::Cancelled;
            }
            if stop {
                break FinishReason::Stop;
            }
            if full {
                break FinishReason::Length;
            }
        };
        let first = first_token_at.unwrap_or_else(Instant::now);
        Ok(Generation {
            tokens,
            finish_reason,
            prefill_seconds: first.duration_since(started).as_secs_f64(),
            decode_seconds: first.elapsed().as_secs_f64(),
            trace: tops,
            speculation: None,
        })
    }

    /// The cache-only prefill of `ids` in [`PREFILL_CHUNK_ROWS`] chunks.
    fn prefill(
        &self,
        ids: &[i64],
        cache: &mut Cache,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<()> {
        for chunk in ids.chunks(PREFILL_CHUNK_ROWS) {
            self.model
                .forward_observed(&[chunk.to_vec()], cache, None, observe)?;
            cache.eval()?;
        }
        Ok(())
    }

    /// Build one token's forward and start it on the GPU with the cache, as
    /// Python's decode loop does (`mx.async_eval`); return its logits
    /// `[1, 1, vocab]`, which the sampler waits for when it reads them.
    fn step(
        &self,
        token: i64,
        cache: &mut Cache,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Array> {
        let logits = self
            .model
            .forward_observed(&[vec![token]], cache, Some(1), observe)?
            .ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        cache.async_eval_with([&logits])?;
        Ok(logits)
    }
}

/// The top-5 trace entries of rows `0..=last` of a verify's `[1, rows, vocab]`
/// logits, in row order.
pub(crate) fn row_top_logits(logits: &Array, last: usize) -> Result<Vec<TopLogits>> {
    (0..=last)
        .map(|row| {
            let row = i32::try_from(row).map_err(|_| Error::Request("row index".into()))?;
            top_logits(&logits.index((.., row..row + 1)))
        })
        .collect()
}

/// The five best ids and logits of the last row, as the reference trace has them.
pub(crate) fn top_logits(logits: &Array) -> Result<TopLogits> {
    use mtplx_mlx::mlx_rs::Dtype;
    use mtplx_mlx::mlx_rs::ops::argsort_axis;
    let vocab = logits.shape()[logits.ndim() - 1];
    let row = logits.reshape(&[-1, vocab])?;
    let rows = row.shape()[0];
    let last = row
        .take_axis(Array::from_int(rows - 1), 0)?
        .as_dtype(Dtype::Float32)?;
    let order = argsort_axis(&last.negative()?, -1)?;
    let mut top_ids = Vec::with_capacity(5);
    let mut top = Vec::with_capacity(5);
    order.eval()?;
    last.eval()?;
    let order_values: &[u32] = order.as_slice();
    let logit_values: &[f32] = last.as_slice();
    for &id in order_values.iter().take(5) {
        top_ids.push(i64::from(id));
        let index = usize::try_from(id).map_err(|_| Error::Request("token id".into()))?;
        top.push(logit_values[index]);
    }
    Ok(TopLogits {
        top_ids,
        top_logits: top,
    })
}

/// The pack's tokenizer: `tokenizer.json`, or `tokenizer-compat/tokenizer.json`
/// for a native Qwen4 checkpoint, as `mtplx.runtime` looks for it.
///
/// # Errors
///
/// Fails when neither file exists or the file does not parse.
pub fn load_tokenizer(pack: &Path) -> Result<Tokenizer> {
    let candidates = [
        pack.join("tokenizer.json"),
        pack.join("tokenizer-compat").join("tokenizer.json"),
    ];
    let path = candidates
        .iter()
        .find(|p| p.is_file())
        .ok_or_else(|| Error::Tokenizer(format!("no tokenizer.json under {}", pack.display())))?;
    Tokenizer::from_file(path).map_err(|e| Error::Tokenizer(format!("{}: {e}", path.display())))
}

/// `_default_stop_tokens`: the tokenizer's EOS and pad ids and the
/// generation config's EOS list.
///
/// # Errors
///
/// Fails when `generation_config.json` exists but does not parse.
pub fn default_stop_ids(pack: &Path, tokenizer: &Tokenizer) -> Result<BTreeSet<i64>> {
    let mut ids = BTreeSet::new();
    let generation = pack.join("generation_config.json");
    if let Ok(text) = std::fs::read_to_string(&generation) {
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| Error::Tokenizer(format!("{}: {e}", generation.display())))?;
        for key in ["eos_token_id", "pad_token_id"] {
            match value.get(key) {
                Some(serde_json::Value::Array(items)) => {
                    ids.extend(items.iter().filter_map(serde_json::Value::as_i64));
                }
                Some(item) => ids.extend(item.as_i64()),
                None => {}
            }
        }
    }
    for token in ["<|endoftext|>", "<|im_end|>"] {
        if let Some(id) = tokenizer.token_to_id(token) {
            ids.insert(i64::from(id));
        }
    }
    Ok(ids)
}
