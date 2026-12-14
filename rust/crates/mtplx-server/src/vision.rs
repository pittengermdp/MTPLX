//! Image requests on the chat routes, before the engine: each image part's
//! bytes (`_image_bytes_from_url`), decoded and preprocessed
//! (`processing.decode_image`, `preprocess_images`), and each image's one
//! pad expanded to its tower rows (`_expand_image_pads`). The engine runs
//! the tower, with its row cache, on the patches.
//!
//! Python looks an image's digest up in its row cache before it decodes the
//! image; the server here decodes and preprocesses every image it is sent,
//! and the engine's cache skips only the tower.

use std::path::Path;
use std::time::Duration;

use base64::Engine as _;
use mtplx_api::ApiError;
use mtplx_vision::keys::image_digest;
use mtplx_vision::preprocess::image_pad_token_count;
use mtplx_vision::{
    ImageInput, PreprocessConfig, VisionInput, VisionSpec, decode_image, preprocess_image,
};

/// `_VISION_IMAGE_FETCH_TIMEOUT_S`: urllib's socket timeout, for the connect
/// and each read.
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// `_VISION_IMAGE_MAX_BYTES`.
const MAX_IMAGE_BYTES: usize = mtplx_vision::decode::MAX_IMAGE_BYTES;

/// A request error from the vision crate.
fn bad(error: &mtplx_vision::Error) -> ApiError {
    ApiError::bad_request(error.to_string())
}

/// The pack's image contract, for a pack with a vision tower.
pub(crate) struct Vision {
    spec: VisionSpec,
    config: PreprocessConfig,
    /// Whether the pack rotates image rows at three-axis positions, which
    /// salts the bank's keyed view.
    axes: bool,
}

impl Vision {
    /// The pack's tower contract and preprocessor config; `None` for a
    /// text-only pack, or one whose vision files cannot be read (logged).
    pub(crate) fn for_pack(pack: &Path) -> Option<Self> {
        let spec = match VisionSpec::for_pack(pack) {
            Ok(spec) => spec?,
            Err(error) => {
                tracing::warn!(%error, "image input is off: the pack's vision config");
                return None;
            }
        };
        let config = match PreprocessConfig::for_pack(pack) {
            Ok(config) => config,
            Err(error) => {
                tracing::warn!(%error, "image input is off: the pack's preprocessor config");
                return None;
            }
        };
        match mtplx_engine::pack_rotates_image_rows(pack) {
            Ok(axes) => Some(Self { spec, config, axes }),
            Err(error) => {
                tracing::warn!(%error, "image input is off: the pack's text config");
                None
            }
        }
    }

    /// `prompt` (its pads expanded) in the session bank's keyed view, as the
    /// engine keys it: what the server picks and records sessions by.
    /// `None` when the pads do not number the images' rows (the request then
    /// leaves the bank out, as Python's does).
    pub(crate) fn bank_view(&self, prompt: &[i64], input: &VisionInput) -> Option<Vec<i64>> {
        mtplx_engine::bank_view(prompt, &self.spec, input, self.axes).ok()
    }

    /// `prompt` (one pad per image) with each image's pad expanded to its
    /// rows, and the images for the engine, in pad order.
    ///
    /// # Errors
    ///
    /// A 400 for an image that cannot be fetched, decoded or resized, or
    /// pads that do not number the images.
    pub(crate) fn prepare(
        &self,
        prompt: &[i64],
        urls: &[String],
    ) -> Result<(Vec<i64>, VisionInput), ApiError> {
        off_the_runtime(|| {
            let mut images = Vec::with_capacity(urls.len());
            let mut counts = Vec::with_capacity(urls.len());
            for url in urls {
                let raw = image_bytes(url)?;
                let digest = image_digest(&raw);
                let image = decode_image(&raw).map_err(|e| bad(&e))?;
                let (patches, grid) =
                    preprocess_image(&image, &self.config).map_err(|e| bad(&e))?;
                counts.push(image_pad_token_count(grid, self.spec.spatial_merge_size));
                images.push(ImageInput {
                    digest,
                    grid,
                    patches,
                });
            }
            let expanded = expand_image_pads(prompt, self.spec.image_token_id, &counts)?;
            Ok((expanded, VisionInput { images }))
        })
    }
}

/// Fetch every image of a request that only counts its tokens, as Python's
/// `count_tokens` does (a URL it cannot read is a 400); the count keeps one
/// pad per image.
///
/// # Errors
///
/// A 400 for an image that cannot be fetched.
pub(crate) fn check_images(urls: &[String]) -> Result<(), ApiError> {
    off_the_runtime(|| urls.iter().try_for_each(|url| image_bytes(url).map(drop)))
}

/// Run `work`, which blocks, without stalling a multi-thread runtime's
/// worker (`block_in_place`); inline elsewhere.
fn off_the_runtime<T>(work: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

/// `_expand_image_pads`: each image pad repeated as many times as its
/// image has rows.
///
/// # Errors
///
/// A 400 when the pads and the images do not pair up.
pub(crate) fn expand_image_pads(
    prompt: &[i64],
    pad: i64,
    counts: &[u64],
) -> Result<Vec<i64>, ApiError> {
    let rows = usize::try_from(counts.iter().sum::<u64>()).unwrap_or(usize::MAX);
    let mut expanded = Vec::with_capacity(prompt.len().saturating_add(rows));
    let mut image = 0;
    for &token in prompt {
        if token == pad {
            let Some(&count) = counts.get(image) else {
                return Err(ApiError::bad_request(
                    "prompt contains more image placeholders than images",
                ));
            };
            let count = usize::try_from(count).unwrap_or(usize::MAX);
            expanded.extend(std::iter::repeat_n(token, count));
            image += 1;
        } else {
            expanded.push(token);
        }
    }
    if image != counts.len() {
        return Err(ApiError::bad_request(format!(
            "chat template dropped image placeholders: expected {}, found {image}",
            counts.len()
        )));
    }
    Ok(expanded)
}

/// `_image_bytes_from_url`: a base64 `data:` URL's bytes, or an http(s)
/// URL's body.
fn image_bytes(url: &str) -> Result<Vec<u8>, ApiError> {
    let raw = if url.starts_with("data:") {
        let (header, payload) = url.split_once(',').unwrap_or((url, ""));
        if payload.is_empty() || !header.contains(";base64") {
            return Err(ApiError::bad_request(
                "image data URL must be base64 encoded",
            ));
        }
        // `b64decode(validate=False)` drops what is not base64 first.
        let kept: Vec<u8> = payload
            .bytes()
            .filter(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
            .collect();
        base64::engine::general_purpose::STANDARD
            .decode(kept)
            .map_err(|error| ApiError::bad_request(format!("image data URL: {error}")))?
    } else if url.starts_with("http://") || url.starts_with("https://") {
        fetch(url).map_err(|error| ApiError::bad_request(format!("cannot fetch image: {error}")))?
    } else {
        return Err(ApiError::bad_request(
            "image_url must be a data: URL or an http(s) URL",
        ));
    };
    if raw.len() > MAX_IMAGE_BYTES {
        return Err(ApiError::bad_request("image exceeds the 50MB limit"));
    }
    Ok(raw)
}

/// GET `url` on a thread of its own (the caller blocks), reading at most
/// one byte past the limit.
fn fetch(url: &str) -> Result<Vec<u8>, String> {
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| e.to_string())?;
                runtime.block_on(async {
                    let client = reqwest::Client::builder()
                        .connect_timeout(FETCH_TIMEOUT)
                        .read_timeout(FETCH_TIMEOUT)
                        .build()
                        .map_err(|e| e.to_string())?;
                    let mut response = client
                        .get(url)
                        .send()
                        .await
                        .and_then(reqwest::Response::error_for_status)
                        .map_err(|e| e.to_string())?;
                    let mut body = Vec::new();
                    while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
                        body.extend_from_slice(&chunk);
                        if body.len() > MAX_IMAGE_BYTES {
                            break;
                        }
                    }
                    Ok(body)
                })
            })
            .join()
            .unwrap_or_else(|_| Err("the fetch thread panicked".to_owned()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_expand_per_image_and_must_pair_up() {
        let expanded = expand_image_pads(&[1, 5, 2, 5, 3], 5, &[2, 3]).expect("pairs");
        assert_eq!(expanded, [1, 5, 5, 2, 5, 5, 5, 3]);
        assert!(expand_image_pads(&[1, 5, 2], 5, &[]).is_err());
        assert!(expand_image_pads(&[1, 2], 5, &[3]).is_err());
        assert_eq!(expand_image_pads(&[1, 2], 5, &[]).expect("text"), [1, 2]);
    }

    /// `_expand_image_pads` on the cases `make_fixtures.py` recorded.
    #[test]
    fn expansion_equals_python() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../mtplx-vision/tests/fixtures/keys/cases.json");
        let text = std::fs::read_to_string(&path).expect("the keys fixture");
        let keys: serde_json::Value = serde_json::from_str(&text).expect("JSON");
        let ints = |v: &serde_json::Value| -> Vec<i64> {
            v.as_array()
                .into_iter()
                .flatten()
                .filter_map(serde_json::Value::as_i64)
                .collect()
        };
        let cases = keys["expand"].as_array().cloned().unwrap_or_default();
        assert_eq!(cases.len(), 5);
        for case in cases {
            let counts: Vec<u64> = ints(&case["pad_counts"])
                .into_iter()
                .filter_map(|n| u64::try_from(n).ok())
                .collect();
            let got = expand_image_pads(
                &ints(&case["prompt_ids"]),
                case["image_pad_id"].as_i64().unwrap_or_default(),
                &counts,
            )
            .ok();
            let want = Some(ints(&case["expanded"])).filter(|_| !case["expanded"].is_null());
            assert_eq!(got, want, "{case}");
        }
    }

    #[test]
    fn data_urls_decode_leniently_and_others_are_refused() {
        assert_eq!(
            image_bytes("data:image/png;base64,aGVs\nbG8=").expect("decodes"),
            b"hello"
        );
        assert!(image_bytes("data:image/png,hello").is_err());
        assert!(image_bytes("data:image/png;base64,").is_err());
        assert!(image_bytes("file:///etc/hosts").is_err());
    }
}
