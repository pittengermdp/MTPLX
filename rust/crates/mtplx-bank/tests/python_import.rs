//! Synthetic Python-format SSD fixtures for the reader, validator and
//! importer. The fixture mirrors the live format-3 layout: a SQLite
//! `manifest.sqlite`, `entries/<xx>/<entry_id>/payload.json` with a tree of
//! `tensor` / `tensor_blocks` leaves, and content-addressed blobs (optionally
//! zlib-compressed), with Rust-visible tensor bytes recorded as the expected
//! conversion result.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use mtplx_bank::python::layout::convert_entry;
use mtplx_bank::python::{
    PYTHON_FORMAT_VERSION, PythonEntryOutcome, PythonImportOptions, PythonRow, PythonStore,
    import_store, python_block_hashes, python_entry_id, python_token_hash, sha256_hex,
};
use mtplx_bank::spans::{PrefillWidth, RanPlan};
use mtplx_bank::{Dtype, Grid, SsdLookup, Store, StoreConfig, TensorBytes, TokenAxis};
use rusqlite::Connection;
use serde_json::{Map as JsonMap, Value, json};
use tempfile::TempDir;

const MODEL: &str = "/tmp/mtplx-synthetic-pack";
const GIB: u64 = 1 << 30;

// ---------------------------------------------------------------------------
// Fixture shape and options
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum HeadCase {
    None,
    /// A full committed-history head: `prefix_len - 1` rows.
    Full,
    /// Windowed to `rows` rows (Python's MTP attention window).
    Windowed {
        rows: usize,
    },
    TwoLayers,
}

#[derive(Clone)]
enum RingCase {
    None,
    /// A full ring covering `0..end` (a full ring without start=0 is not
    /// possible; `end` may exceed `prompt_len` and be trimmed).
    Full {
        end: usize,
    },
    /// A Python `ContextRing` tail window: `start..end`.
    Windowed {
        start: usize,
        end: usize,
    },
}

#[derive(Clone)]
struct FixtureOptions {
    prompt_len: usize,
    /// Extra interior recurrent boundaries (the prompt end is always one).
    extra_boundaries: Vec<usize>,
    head: HeadCase,
    ring: RingCase,
    format_version: u32,
    compress: bool,
    bad_token_hash: bool,
    bad_payload_nbytes: bool,
}

impl Default for FixtureOptions {
    fn default() -> Self {
        Self {
            prompt_len: 9,
            extra_boundaries: vec![4],
            head: HeadCase::Full,
            ring: RingCase::Full { end: 9 },
            format_version: PYTHON_FORMAT_VERSION,
            compress: false,
            bad_token_hash: false,
            bad_payload_nbytes: false,
        }
    }
}

#[derive(Clone)]
struct ExpectedTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    token_axis: Option<TokenAxis>,
    bytes: Vec<u8>,
}

struct Fixture {
    _temp: TempDir,
    dir: PathBuf,
    row: PythonRow,
    entry_id: String,
    expected: BTreeMap<String, ExpectedTensor>,
}

// ---------------------------------------------------------------------------
// Byte and JSON-tree helpers
// ---------------------------------------------------------------------------

fn dtype_width(dtype: &str) -> usize {
    match dtype {
        "bool" | "uint8" | "int8" => 1,
        "uint16" | "int16" | "float16" | "bfloat16" => 2,
        "uint32" | "int32" | "float32" => 4,
        "uint64" | "int64" | "float64" => 8,
        other => panic!("unknown test dtype {other}"),
    }
}

fn dtype_of(dtype: &str) -> Dtype {
    match dtype {
        "bfloat16" => Dtype::Bfloat16,
        "float32" => Dtype::Float32,
        "int64" => Dtype::Int64,
        other => panic!("unmapped test dtype {other}"),
    }
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    // Short runs so zlib compression of the fixture's blobs really shrinks.
    (0..len)
        .map(|index| seed.wrapping_add((index / 8) as u8))
        .collect()
}

/// Split row-major `bytes` into Python's axis blocks, each block holding its
/// rows for every outer position.
fn split_blocks(
    shape: &[usize],
    dtype: &str,
    axis: usize,
    block_size: usize,
    bytes: &[u8],
) -> Vec<(usize, usize, Vec<u8>)> {
    let rows = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product::<usize>() * dtype_width(dtype);
    let mut out = Vec::new();
    let mut start = 0;
    while start < rows {
        let end = (start + block_size).min(rows);
        let mut chunk = Vec::new();
        for position in 0..outer {
            let base = position * rows * inner;
            chunk.extend_from_slice(&bytes[base + start * inner..base + end * inner]);
        }
        out.push((start, end, chunk));
        start = end;
    }
    out
}

/// Keep the first `rows` along axis 2 of a row-major buffer.
fn trim_axis2(shape: &[usize], dtype: &str, bytes: &[u8], rows: usize) -> Vec<u8> {
    let width = dtype_width(dtype);
    let outer: usize = shape[..2].iter().product();
    let inner: usize = shape[3..].iter().product::<usize>() * width;
    let old_rows = shape[2];
    let mut out = Vec::new();
    for position in 0..outer {
        let base = position * old_rows * inner;
        out.extend_from_slice(&bytes[base..base + rows * inner]);
    }
    out
}

fn enc_tuple(items: Vec<Value>) -> Value {
    json!({"kind": "tuple", "items": items})
}

fn enc_list(items: Vec<Value>) -> Value {
    json!({"kind": "list", "items": items})
}

fn enc_str(value: &str) -> Value {
    json!({"kind": "str", "value": value})
}

fn enc_int(value: i64) -> Value {
    json!({"kind": "int", "value": value})
}

fn enc_bool(value: bool) -> Value {
    json!({"kind": "bool", "value": value})
}

fn enc_none() -> Value {
    json!({"kind": "none"})
}

fn enc_dict(fields: Vec<(&str, Value)>) -> Value {
    let items: Vec<Value> = fields
        .into_iter()
        .map(|(key, value)| json!([enc_str(key), value]))
        .collect();
    json!({"kind": "dict", "items": items})
}

// ---------------------------------------------------------------------------
// Fixture builder
// ---------------------------------------------------------------------------

struct Writer {
    blobs: BTreeMap<String, Value>,
    blob_files: BTreeMap<String, Vec<u8>>,
    next: usize,
    compress: bool,
    logical: u64,
    physical_by_sha: BTreeMap<String, u64>,
    expected: BTreeMap<String, ExpectedTensor>,
}

impl Writer {
    fn new(compress: bool) -> Self {
        Self {
            blobs: BTreeMap::new(),
            blob_files: BTreeMap::new(),
            next: 0,
            compress,
            logical: 0,
            physical_by_sha: BTreeMap::new(),
            expected: BTreeMap::new(),
        }
    }

    fn blob(&mut self, raw: &[u8]) -> String {
        let (stored, encoding) = if self.compress && raw.len() >= 16 {
            let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
            encoder.write_all(raw).expect("zlib encode");
            let compressed = encoder.finish().expect("zlib finish");
            if compressed.len() < raw.len() {
                (compressed, true)
            } else {
                (raw.to_vec(), false)
            }
        } else {
            (raw.to_vec(), false)
        };
        let sha = sha256_hex(&stored);
        let name = format!("tensor_{:08}", self.next);
        self.next += 1;
        let mut descriptor = JsonMap::new();
        descriptor.insert("sha256".into(), json!(sha));
        descriptor.insert("nbytes".into(), json!(raw.len()));
        if encoding {
            descriptor.insert("encoding".into(), json!("zlib"));
            descriptor.insert("stored_nbytes".into(), json!(stored.len()));
        }
        self.blobs.insert(name.clone(), Value::Object(descriptor));
        self.blob_files
            .insert(format!("blobs/{}/{}.bin", &sha[..2], sha), stored.clone());
        self.logical += raw.len() as u64;
        self.physical_by_sha
            .entry(sha)
            .or_insert(stored.len() as u64);
        name
    }

    fn leaf_tensor(&mut self, dtype: &str, shape: &[usize], bytes: &[u8]) -> Value {
        let expected = shape.iter().product::<usize>() * dtype_width(dtype);
        assert_eq!(bytes.len(), expected, "fixture tensor bytes");
        let name = self.blob(bytes);
        json!({
            "kind": "tensor",
            "name": name,
            "dtype": dtype,
            "shape": shape,
            "nbytes": bytes.len(),
        })
    }

    fn leaf_blocks(
        &mut self,
        dtype: &str,
        shape: &[usize],
        axis: usize,
        block_size: usize,
        bytes: &[u8],
    ) -> Value {
        let expected = shape.iter().product::<usize>() * dtype_width(dtype);
        assert_eq!(bytes.len(), expected, "fixture block bytes");
        let chunks = split_blocks(shape, dtype, axis, block_size, bytes);
        let mut blocks = Vec::new();
        let mut total = 0usize;
        for (start, end, chunk) in chunks {
            let mut block_shape = shape.to_vec();
            block_shape[axis] = end - start;
            total += chunk.len();
            let name = self.blob(&chunk);
            blocks.push(json!({
                "name": name,
                "start": start,
                "end": end,
                "shape": block_shape,
                "nbytes": chunk.len(),
            }));
        }
        json!({
            "kind": "tensor_blocks",
            "dtype": dtype,
            "shape": shape,
            "axis": axis,
            "block_size": block_size,
            "blocks": blocks,
            "nbytes": total,
        })
    }

    fn record(
        &mut self,
        rust_name: &str,
        dtype: &str,
        shape: &[usize],
        token_axis: Option<TokenAxis>,
        bytes: &[u8],
    ) {
        self.expected.insert(
            rust_name.to_owned(),
            ExpectedTensor {
                dtype: dtype_of(dtype),
                shape: shape.to_vec(),
                token_axis,
                bytes: bytes.to_vec(),
            },
        );
    }

    fn blocks_tensor(
        &mut self,
        rust_name: &str,
        dtype: &str,
        shape: &[usize],
        axis: usize,
        block_size: usize,
        token_axis: Option<TokenAxis>,
        bytes: &[u8],
    ) -> Value {
        let leaf = self.leaf_blocks(dtype, shape, axis, block_size, bytes);
        self.record(rust_name, dtype, shape, token_axis, bytes);
        leaf
    }

    fn plain_tensor(
        &mut self,
        rust_name: Option<&str>,
        dtype: &str,
        shape: &[usize],
        token_axis: Option<TokenAxis>,
        bytes: &[u8],
    ) -> Value {
        let leaf = self.leaf_tensor(dtype, shape, bytes);
        if let Some(name) = rust_name {
            self.record(name, dtype, shape, token_axis, bytes);
        }
        leaf
    }
}

fn build_fixture(options: FixtureOptions) -> Fixture {
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path().to_path_buf();
    let prompt_len = options.prompt_len;
    let tokens: Vec<i64> = (1..=prompt_len as i64).collect();

    // A placeholder row so the derived id/hashes can be computed before the
    // payload is written; sizes are filled in after the leaves are built.
    let mut row = PythonRow {
        entry_id: "0".repeat(32),
        token_hash: String::new(),
        prefix_len: prompt_len,
        tokens: tokens.clone(),
        model_path: MODEL.to_owned(),
        mtp_enabled: !matches!(options.head, HeadCase::None),
        hidden_variant: Some("post_norm".to_owned()),
        template_hash: Some("tplhash".to_owned()),
        mtp_history_policy: Some("committed".to_owned()),
        draft_head_identity: Some("drafthead".to_owned()),
        policy_fingerprint: Some("template=tplhash;hidden_variant=post_norm".to_owned()),
        session_id: Some("anon-fixture".to_owned()),
        snapshot_epoch: prompt_len as i64,
        mtp_snapshot_epoch: (!matches!(options.head, HeadCase::None)).then_some(prompt_len as i64),
        capabilities: vec!["ar_insert".to_owned(), "mtp_full".to_owned()],
        block_size: 256,
        block_hashes: Vec::new(),
        entry_dir: String::new(),
        nbytes: 0,
        logical_nbytes: 0,
        physical_nbytes: 0,
        deduped_nbytes: 0,
        created_at_s: 1_700_000_000.0,
        last_access_s: 1_700_000_100.0,
        hits: 0,
        format_version: options.format_version,
        trunk_fingerprint: Some("template=tplhash;hidden_variant=post_norm".to_owned()),
    };
    row.token_hash = python_token_hash(&row.tokens);
    if options.bad_token_hash {
        row.token_hash = "0".repeat(64);
    }
    row.block_hashes = python_block_hashes(&row);
    row.entry_id = python_entry_id(&row);
    row.entry_dir = format!("entries/{}/{}", &row.entry_id[..2], row.entry_id);

    let mut writer = Writer::new(options.compress);
    let main_l0_conv = pattern(32, 1);
    let main_l0_state = pattern(32, 2);
    let main_l1_conv = pattern(32, 3);
    let main_l1_state = pattern(32, 4);
    let main_l1_ple_conv = pattern(32, 5);
    let main_l1_ple_history = pattern(16, 6);
    let main_keys = pattern(72, 7);
    let main_values = pattern(72, 8);
    let main_qsa_raw = pattern(36, 9);
    let main_qsa_pooled = pattern(8, 10);
    let main_hidden = pattern(16, 11);

    let main_l0_conv_leaf = writer.blocks_tensor(
        &format!("C{prompt_len}.L0.gdn_conv"),
        "bfloat16",
        &[1, 2, 8],
        2,
        4,
        None,
        &main_l0_conv,
    );
    let main_l0_state_leaf = writer.plain_tensor(
        Some(&format!("C{prompt_len}.L0.gdn_state")),
        "float32",
        &[1, 2, 2, 2],
        None,
        &main_l0_state,
    );
    let main_l1_conv_leaf = writer.blocks_tensor(
        &format!("C{prompt_len}.L1.gdn_conv"),
        "bfloat16",
        &[1, 2, 8],
        2,
        4,
        None,
        &main_l1_conv,
    );
    let main_l1_state_leaf = writer.plain_tensor(
        Some(&format!("C{prompt_len}.L1.gdn_state")),
        "float32",
        &[1, 2, 2, 2],
        None,
        &main_l1_state,
    );
    let main_l1_ple_conv_leaf = writer.blocks_tensor(
        &format!("C{prompt_len}.L1.ple_conv"),
        "bfloat16",
        &[1, 2, 8],
        2,
        4,
        None,
        &main_l1_ple_conv,
    );
    let main_l1_ple_history_leaf = writer.plain_tensor(
        Some(&format!("C{prompt_len}.L1.ple_history")),
        "int64",
        &[1, 2],
        None,
        &main_l1_ple_history,
    );
    let main_keys_leaf = writer.blocks_tensor(
        "P.L2.keys",
        "bfloat16",
        &[1, 1, prompt_len, 4],
        2,
        4,
        Some(TokenAxis {
            axis: 2,
            block_rows: 256,
        }),
        &main_keys,
    );
    let main_values_leaf = writer.blocks_tensor(
        "P.L2.values",
        "bfloat16",
        &[1, 1, prompt_len, 4],
        2,
        4,
        Some(TokenAxis {
            axis: 2,
            block_rows: 256,
        }),
        &main_values,
    );
    let main_qsa_raw_leaf = writer.plain_tensor(
        Some("P.L2.qsa_raw"),
        "bfloat16",
        &[1, prompt_len, 2],
        Some(TokenAxis {
            axis: 1,
            block_rows: 256,
        }),
        &main_qsa_raw,
    );
    let main_qsa_pooled_leaf = writer.plain_tensor(
        Some("P.L2.qsa_pooled"),
        "bfloat16",
        &[1, prompt_len / 4, 2],
        Some(TokenAxis {
            axis: 1,
            block_rows: 256,
        }),
        &main_qsa_pooled,
    );
    let main_hidden_leaf = writer.blocks_tensor(
        &format!("C{prompt_len}.hidden"),
        "bfloat16",
        &[1, 1, 8],
        2,
        4,
        None,
        &main_hidden,
    );

    let l0_state = enc_list(vec![main_l0_conv_leaf, main_l0_state_leaf]);
    let l1_state = enc_list(vec![
        main_l1_conv_leaf,
        main_l1_state_leaf,
        main_l1_ple_conv_leaf,
        main_l1_ple_history_leaf,
    ]);
    let l2_state = enc_tuple(vec![
        main_keys_leaf,
        main_values_leaf,
        main_qsa_raw_leaf,
        main_qsa_pooled_leaf,
    ]);
    let main_state = enc_tuple(vec![l0_state, l1_state, l2_state]);
    let metas = enc_tuple(vec![enc_str(""), enc_str(""), enc_none()]);

    // GDN boundary records: the prompt end plus each interior boundary.
    let mut boundary_records = Vec::new();
    for (index, position) in options
        .extra_boundaries
        .iter()
        .copied()
        .chain(std::iter::once(prompt_len))
        .enumerate()
    {
        let hidden_last = if position == prompt_len {
            enc_none()
        } else {
            let bytes = pattern(16, 40u8.wrapping_add(index as u8));
            writer.blocks_tensor(
                &format!("C{position}.hidden"),
                "bfloat16",
                &[1, 1, 8],
                2,
                4,
                None,
                &bytes,
            )
        };
        let states = if position == prompt_len {
            enc_tuple(vec![enc_none(), enc_none(), enc_none()])
        } else {
            let mut layer_states = Vec::new();
            let seeds = (60u8.wrapping_add(index as u8 * 10),);
            let seed = seeds.0;
            // Layer 0 [conv, state], layer 1 [conv, state, ple_conv, ple_history].
            let l0_conv = pattern(32, seed);
            let l0_state_bytes = pattern(32, seed.wrapping_add(1));
            let l1_conv = pattern(32, seed.wrapping_add(2));
            let l1_state_bytes = pattern(32, seed.wrapping_add(3));
            let l1_ple_conv = pattern(32, seed.wrapping_add(4));
            let l1_ple_history = pattern(16, seed.wrapping_add(5));
            layer_states.push(enc_list(vec![
                writer.blocks_tensor(
                    &format!("C{position}.L0.gdn_conv"),
                    "bfloat16",
                    &[1, 2, 8],
                    2,
                    4,
                    None,
                    &l0_conv,
                ),
                writer.plain_tensor(
                    Some(&format!("C{position}.L0.gdn_state")),
                    "float32",
                    &[1, 2, 2, 2],
                    None,
                    &l0_state_bytes,
                ),
            ]));
            layer_states.push(enc_list(vec![
                writer.blocks_tensor(
                    &format!("C{position}.L1.gdn_conv"),
                    "bfloat16",
                    &[1, 2, 8],
                    2,
                    4,
                    None,
                    &l1_conv,
                ),
                writer.plain_tensor(
                    Some(&format!("C{position}.L1.gdn_state")),
                    "float32",
                    &[1, 2, 2, 2],
                    None,
                    &l1_state_bytes,
                ),
                writer.blocks_tensor(
                    &format!("C{position}.L1.ple_conv"),
                    "bfloat16",
                    &[1, 2, 8],
                    2,
                    4,
                    None,
                    &l1_ple_conv,
                ),
                writer.plain_tensor(
                    Some(&format!("C{position}.L1.ple_history")),
                    "int64",
                    &[1, 2],
                    None,
                    &l1_ple_history,
                ),
            ]));
            layer_states.push(enc_none());
            enc_tuple(layer_states)
        };
        boundary_records.push(json!({
            "tokens": position,
            "states": states,
            "meta_states": metas.clone(),
            "hidden_last": hidden_last,
        }));
    }

    // Head snapshot.
    let head_snapshot = match options.head {
        HeadCase::None => Value::Null,
        HeadCase::Full | HeadCase::Windowed { .. } | HeadCase::TwoLayers => {
            let rows = match options.head {
                HeadCase::Full => prompt_len - 1,
                HeadCase::Windowed { rows } => rows,
                HeadCase::TwoLayers => prompt_len - 1,
                HeadCase::None => unreachable!(),
            };
            let mut states = Vec::new();
            let layers = if matches!(options.head, HeadCase::TwoLayers) {
                2
            } else {
                1
            };
            for layer in 0..layers {
                let pointer = (80u8).wrapping_add(layer as u8 * 8);
                let keys = pattern(rows * 8, pointer);
                let values = pattern(rows * 8, pointer.wrapping_add(1));
                let raw = pattern(rows * 4, pointer.wrapping_add(2));
                let pooled = pattern((rows / 4) * 4, pointer.wrapping_add(3));
                let keys_leaf = writer.blocks_tensor(
                    &format!("H.L{layer}.keys"),
                    "bfloat16",
                    &[1, 1, rows, 4],
                    2,
                    4,
                    Some(TokenAxis {
                        axis: 2,
                        block_rows: 256,
                    }),
                    &keys,
                );
                let values_leaf = writer.blocks_tensor(
                    &format!("H.L{layer}.values"),
                    "bfloat16",
                    &[1, 1, rows, 4],
                    2,
                    4,
                    Some(TokenAxis {
                        axis: 2,
                        block_rows: 256,
                    }),
                    &values,
                );
                let raw_leaf = writer.plain_tensor(
                    Some(&format!("H.L{layer}.qsa_raw")),
                    "bfloat16",
                    &[1, rows, 2],
                    Some(TokenAxis {
                        axis: 1,
                        block_rows: 256,
                    }),
                    &raw,
                );
                let pooled_leaf = writer.plain_tensor(
                    Some(&format!("H.L{layer}.qsa_pooled")),
                    "bfloat16",
                    &[1, rows / 4, 2],
                    Some(TokenAxis {
                        axis: 1,
                        block_rows: 256,
                    }),
                    &pooled,
                );
                states.push(enc_tuple(vec![
                    keys_leaf,
                    values_leaf,
                    raw_leaf,
                    pooled_leaf,
                ]));
            }
            json!({
                "states": enc_tuple(states.clone()),
                "meta_states": enc_tuple(vec![enc_none(); states.len()]),
            })
        }
    };
    // Windowed/two-layer head fixtures must not record expected H tensors:
    // remove them if the builder recorded them (windowed head is skipped or
    // imported without the head; two-layer is incompatible).
    let drop_head = !matches!(options.head, HeadCase::Full);
    if drop_head {
        writer.expected.retain(|name, _| !name.starts_with("H."));
    }

    // Draft ring auxiliary state.
    let mut boundary_aux: JsonMap<String, Value> = JsonMap::new();
    match options.ring.clone() {
        RingCase::None => {}
        RingCase::Full { end } | RingCase::Windowed { start: _, end } => {
            let (start, layers, rows) = match options.ring {
                RingCase::Full { .. } => (0usize, 2usize, end),
                RingCase::Windowed { start, end } => (start, 2usize, end - start),
                RingCase::None => unreachable!(),
            };
            let mut key_leaves = Vec::new();
            let mut value_leaves = Vec::new();
            for layer in 0..layers {
                let seed = 120u8.wrapping_add(layer as u8 * 4);
                let keys = pattern(rows * 4, seed);
                let values = pattern(rows * 4, seed.wrapping_add(1));
                let keys_leaf = writer.leaf_blocks("bfloat16", &[1, 1, rows, 2], 2, 4, &keys);
                let values_leaf = writer.leaf_blocks("bfloat16", &[1, 1, rows, 2], 2, 4, &values);
                if matches!(options.ring, RingCase::Full { .. }) {
                    let keep_rows = rows.min(prompt_len);
                    let keep_shape = vec![1, 1, keep_rows, 2];
                    let trimmed_keys = trim_axis2(&[1, 1, rows, 2], "bfloat16", &keys, keep_rows);
                    let trimmed_values =
                        trim_axis2(&[1, 1, rows, 2], "bfloat16", &values, keep_rows);
                    writer.record(
                        &format!("D.R{layer}.keys"),
                        "bfloat16",
                        &keep_shape,
                        Some(TokenAxis {
                            axis: 2,
                            block_rows: 256,
                        }),
                        &trimmed_keys,
                    );
                    writer.record(
                        &format!("D.R{layer}.values"),
                        "bfloat16",
                        &keep_shape,
                        Some(TokenAxis {
                            axis: 2,
                            block_rows: 256,
                        }),
                        &trimmed_values,
                    );
                }
                key_leaves.push(keys_leaf);
                value_leaves.push(values_leaf);
            }
            let ring = enc_dict(vec![
                ("version", enc_int(1)),
                ("start", enc_int(start as i64)),
                ("end", enc_int(end as i64)),
                ("num_layers", enc_int(layers as i64)),
                ("num_kv_heads", enc_int(1)),
                ("head_dim", enc_int(4)),
                ("window", enc_int(2048)),
                ("bounded", enc_bool(true)),
                ("keys", enc_list(key_leaves)),
                ("values", enc_list(value_leaves)),
                ("producer_identity", enc_str("fixture")),
            ]);
            boundary_aux.insert(
                prompt_len.to_string(),
                enc_dict(vec![("block_draft_ring", ring)]),
            );
        }
    }

    // A logits leaf is part of every real payload but is not banked by Rust.
    let logits = writer.plain_tensor(None, "bfloat16", &[1, 4], None, &pattern(8, 200));

    let has_recurrent = true;
    let spec = json!({
        "codec_version": 4,
        "cache_snapshot": {
            "states": main_state,
            "meta_states": metas,
        },
        "logits": logits,
        "hidden": main_hidden_leaf,
        "mtp_history_snapshot": head_snapshot,
        "gdn_boundaries": boundary_records,
        "has_recurrent": has_recurrent,
        "pinned_boundary_positions": [prompt_len],
        "boundary_aux_state": Value::Object(boundary_aux),
    });

    let logical = writer.logical;
    let physical: u64 = writer.physical_by_sha.values().sum();
    let deduped = logical.saturating_sub(physical);
    row.nbytes = logical;
    row.logical_nbytes = logical;
    row.physical_nbytes = physical;
    row.deduped_nbytes = deduped;

    let mut metadata = json!({
        "block_hashes": row.block_hashes,
        "block_size": row.block_size,
        "capabilities": row.capabilities,
        "created_at_s": row.created_at_s,
        "deduped_nbytes": row.deduped_nbytes,
        "draft_head_identity": row.draft_head_identity,
        "entry_id": row.entry_id,
        "format_version": row.format_version,
        "gdn_boundary_count": boundary_records.len(),
        "has_recurrent": has_recurrent,
        "hidden_variant": row.hidden_variant,
        "logical_nbytes": row.logical_nbytes,
        "model_path": row.model_path,
        "mtp_enabled": row.mtp_enabled,
        "mtp_history_policy": row.mtp_history_policy,
        "mtp_snapshot_epoch": row.mtp_snapshot_epoch,
        "nbytes": row.nbytes,
        "physical_nbytes": row.physical_nbytes,
        "policy_fingerprint": row.policy_fingerprint,
        "prefix_len": row.prefix_len,
        "session_id": row.session_id,
        "snapshot_epoch": row.snapshot_epoch,
        "template_hash": row.template_hash,
        "token_hash": row.token_hash,
        "token_ids": row.tokens,
        "trunk_fingerprint": row.trunk_fingerprint,
    });
    if options.bad_payload_nbytes {
        metadata["nbytes"] = json!(row.nbytes + 1);
    }
    let tensor_names: Vec<String> = writer.blobs.keys().cloned().collect();
    let payload = json!({
        "format_version": row.format_version,
        "metadata": metadata,
        "payload_spec": spec,
        "tensor_names": tensor_names,
        "tensor_blobs": writer.blobs,
    });

    let entry_dir = root.join(&row.entry_dir);
    std::fs::create_dir_all(&entry_dir).expect("entry dir");
    std::fs::write(
        entry_dir.join("payload.json"),
        serde_json::to_vec(&payload).expect("payload json"),
    )
    .expect("payload write");
    for (relative, bytes) in &writer.blob_files {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("blob dir");
        }
        std::fs::write(&path, bytes).expect("blob write");
    }

    // The manifest table, matching Python's `_ensure_store`.
    let conn = Connection::open(root.join("manifest.sqlite")).expect("manifest sqlite");
    conn.execute_batch(
        "CREATE TABLE entries (
            entry_id TEXT PRIMARY KEY,
            token_hash TEXT NOT NULL,
            prefix_len INTEGER NOT NULL,
            token_ids_json TEXT NOT NULL,
            model_path TEXT NOT NULL,
            mtp_enabled INTEGER NOT NULL,
            hidden_variant TEXT,
            template_hash TEXT,
            mtp_history_policy TEXT,
            draft_head_identity TEXT,
            policy_fingerprint TEXT,
            session_id TEXT,
            snapshot_epoch INTEGER NOT NULL,
            mtp_snapshot_epoch INTEGER,
            capabilities_json TEXT NOT NULL,
            block_size INTEGER NOT NULL,
            block_hashes_json TEXT NOT NULL,
            entry_dir TEXT NOT NULL,
            nbytes INTEGER NOT NULL,
            logical_nbytes INTEGER NOT NULL DEFAULT 0,
            physical_nbytes INTEGER NOT NULL DEFAULT 0,
            deduped_nbytes INTEGER NOT NULL DEFAULT 0,
            created_at_s REAL NOT NULL,
            last_access_s REAL NOT NULL,
            hits INTEGER NOT NULL DEFAULT 0,
            format_version INTEGER NOT NULL,
            trunk_fingerprint TEXT
        );",
    )
    .expect("create table");
    conn.execute(
        "INSERT INTO entries (
            entry_id, token_hash, prefix_len, token_ids_json, model_path, mtp_enabled,
            hidden_variant, template_hash, mtp_history_policy, draft_head_identity,
            policy_fingerprint, session_id, snapshot_epoch, mtp_snapshot_epoch,
            capabilities_json, block_size, block_hashes_json, entry_dir, nbytes,
            logical_nbytes, physical_nbytes, deduped_nbytes, created_at_s,
            last_access_s, hits, format_version, trunk_fingerprint
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
            ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27
        )",
        rusqlite::params![
            row.entry_id,
            row.token_hash,
            row.prefix_len as i64,
            serde_json::to_string(&row.tokens).expect("tokens json"),
            row.model_path,
            i64::from(row.mtp_enabled),
            row.hidden_variant,
            row.template_hash,
            row.mtp_history_policy,
            row.draft_head_identity,
            row.policy_fingerprint,
            row.session_id,
            row.snapshot_epoch,
            row.mtp_snapshot_epoch,
            serde_json::to_string(&row.capabilities).expect("capabilities json"),
            row.block_size as i64,
            serde_json::to_string(&row.block_hashes).expect("block hashes json"),
            row.entry_dir,
            row.nbytes as i64,
            row.logical_nbytes as i64,
            row.physical_nbytes as i64,
            row.deduped_nbytes as i64,
            row.created_at_s,
            row.last_access_s,
            row.hits as i64,
            row.format_version as i64,
            row.trunk_fingerprint,
        ],
    )
    .expect("insert row");
    drop(conn);

    let entry_id = row.entry_id.clone();
    Fixture {
        _temp: temp,
        dir: root,
        row,
        entry_id,
        expected: writer.expected,
    }
}

fn import_options() -> PythonImportOptions {
    let mut options = PythonImportOptions::for_model(MODEL);
    options.min_prefix_tokens = 0;
    options
}

fn store_config(dir: &Path) -> StoreConfig {
    StoreConfig {
        dir: dir.to_path_buf(),
        max_bytes: Some(1 << 40),
        floor_bytes: 1024,
        ram_bytes: 8 * GIB,
    }
}

fn open_store(dir: &Path) -> Store {
    let (store, _) =
        Store::open_with(store_config(dir), 1_000, |_| Ok(1u64 << 40)).expect("open Rust store");
    store
}

fn assert_tensors(loaded: &[TensorBytes], expected: &BTreeMap<String, ExpectedTensor>) {
    assert_eq!(
        loaded.len(),
        expected.len(),
        "tensor count; got {:?}",
        loaded.iter().map(|tensor| &tensor.name).collect::<Vec<_>>()
    );
    for tensor in loaded {
        let want = expected
            .get(&tensor.name)
            .unwrap_or_else(|| panic!("unexpected tensor {}", tensor.name));
        assert_eq!(tensor.dtype, want.dtype, "{} dtype", tensor.name);
        assert_eq!(tensor.shape, want.shape, "{} shape", tensor.name);
        assert_eq!(tensor.token_axis, want.token_axis, "{} axis", tensor.name);
        assert_eq!(tensor.bytes, want.bytes, "{} bytes", tensor.name);
    }
}

fn imported_id(report: &mtplx_bank::PythonImportReport) -> String {
    match &report.entries[0].outcome {
        PythonEntryOutcome::Imported { rust_id, .. } => rust_id.clone(),
        other => panic!("expected imported, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn imports_a_synthetic_entry_and_round_trips_every_tensor() {
    let fixture = build_fixture(FixtureOptions::default());
    let source = PythonStore::open(&fixture.dir).expect("open Python store");
    let options = import_options();

    // The scan validates metadata and layout without touching a target store.
    let scan = source.validate_all(&options).expect("scan");
    assert_eq!(scan.scanned, 1);
    assert_eq!(scan.compatible, 1, "scan outcomes: {:?}", scan.entries);
    assert_eq!(scan.skipped, 0);
    assert_eq!(scan.invalid, 0);

    // A direct conversion shows what the importer will write without a store.
    let entry = source.load_entry(&fixture.entry_id).expect("load entry");
    let converted = convert_entry(&source, &entry, &options).expect("convert");
    assert_eq!(converted.meta.tokens, fixture.row.tokens);
    assert_eq!(converted.meta.prompt_len, fixture.row.prefix_len);
    assert_eq!(converted.meta.checkpoints, vec![4, 9]);
    assert_eq!(converted.checkpoints, vec![4, 9]);
    assert_eq!(converted.meta.identity, options.target_identity());
    assert_eq!(converted.meta.session_id.as_deref(), Some("anon-fixture"));
    assert!(converted.has_head);
    assert!(converted.has_ring);
    assert_eq!(converted.hidden_checkpoints, vec![4, 9]);
    assert_tensors(&converted.tensors, &fixture.expected);

    let target = tempfile::tempdir().expect("target dir");
    let mut store = open_store(target.path());
    let report = import_store(&source, &mut store, &options).expect("import");
    assert_eq!(report.scanned, 1);
    assert_eq!(report.compatible, 1);
    assert_eq!(report.imported, 1, "outcomes: {:?}", report.entries);
    assert_eq!(report.already_stored, 0);
    assert_eq!(report.skipped, 0);
    assert_eq!(report.invalid, 0);
    assert!(report.new_bytes > 0);
    assert!(report.summary().contains("imported 1"));
    let rust_id = imported_id(&report);

    let loaded = store.load(&rust_id, 1_001).expect("load from Rust store");
    assert_eq!(loaded.id, rust_id);
    assert_eq!(loaded.meta, converted.meta);
    assert_tensors(&loaded.tensors, &fixture.expected);
    assert_eq!(store.stats().entries, 1);

    // Missing pieces are visible by name: the ring and head cover the prompt,
    // and both checkpoints carry one hidden row.
    let names: Vec<&str> = loaded.tensors.iter().map(|t| t.name.as_str()).collect();
    for expected in [
        "C4.L0.gdn_conv",
        "C4.L1.ple_history",
        "C4.hidden",
        "C9.L1.ple_conv",
        "C9.hidden",
        "P.L2.keys",
        "P.L2.qsa_raw",
        "P.L2.qsa_pooled",
        "H.L0.keys",
        "H.L0.qsa_pooled",
        "D.R0.keys",
        "D.R1.values",
    ] {
        assert!(names.contains(&expected), "missing {expected} in {names:?}");
    }
    let ring = loaded
        .tensors
        .iter()
        .find(|t| t.name == "D.R0.keys")
        .expect("ring keys");
    assert_eq!(ring.shape, vec![1, 1, 9, 2]);
    let head = loaded
        .tensors
        .iter()
        .find(|t| t.name == "H.L0.keys")
        .expect("head keys");
    assert_eq!(head.shape, vec![1, 1, 8, 4]);

    // The imported entry resumes at the prompt end on a matching grid, and at
    // the interior boundary only with inexact restore.
    let identity = options.target_identity();
    let mut prompt = fixture.row.tokens.clone();
    prompt.push(99);
    let grid = Grid {
        width: PrefillWidth {
            chunk: 2048,
            pinned: true,
            coalesce: true,
        },
        inexact: false,
    };
    assert_eq!(
        store.lookup(&prompt, &identity, grid, 0),
        SsdLookup::Hit {
            id: rust_id.clone(),
            position: 9,
            matched: 9,
            exact: true,
        }
    );
    let unrelated = vec![100, 101, 102];
    assert_eq!(
        store.lookup(&unrelated, &identity, grid, 0),
        SsdLookup::Miss("ssd_prefix_miss")
    );
    // A short divergent prompt counts as continued within the 8-token
    // continuation gap; no checkpoint at 4 is exact on the 2,048-row grid.
    let divergent = vec![1, 2, 3, 4, 99, 98];
    assert_eq!(
        store.lookup(&divergent, &identity, grid, 0),
        SsdLookup::Miss("ssd_prefix_no_recurrent_boundary")
    );
    let inexact = Grid {
        width: grid.width,
        inexact: true,
    };
    assert_eq!(
        store.lookup(&divergent, &identity, inexact, 0),
        SsdLookup::Hit {
            id: rust_id.clone(),
            position: 4,
            matched: 4,
            exact: false,
        }
    );

    // Re-importing is idempotent and reports the existing entry.
    let again = import_store(&source, &mut store, &options).expect("second import");
    assert_eq!(again.imported, 0);
    assert_eq!(again.already_stored, 1);
    assert_eq!(again.invalid, 0);
    assert!(matches!(
        &again.entries[0].outcome,
        PythonEntryOutcome::AlreadyStored { rust_id: id } if id == &rust_id
    ));

    // The source store is untouched: reopening it still validates.
    let source_again = PythonStore::open(&fixture.dir).expect("reopen source");
    assert_eq!(
        source_again
            .validate_all(&options)
            .expect("revalidate")
            .compatible,
        1
    );
}

#[test]
fn recorded_prefill_plan_makes_checkpoints_exact_on_its_grid() {
    let fixture = build_fixture(FixtureOptions::default());
    let source = PythonStore::open(&fixture.dir).expect("open");
    let mut options = import_options();
    options.prefill_plan = RanPlan {
        chunk: 4,
        merged: false,
    };
    let target = tempfile::tempdir().expect("target");
    let mut store = open_store(target.path());
    let report = import_store(&source, &mut store, &options).expect("import");
    let rust_id = imported_id(&report);
    let loaded = store.load(&rust_id, 1_001).expect("load");
    assert_eq!(
        loaded.meta.plans,
        vec![(4, options.prefill_plan), (9, options.prefill_plan)]
    );

    let identity = options.target_identity();
    let grid = Grid {
        width: PrefillWidth {
            chunk: 4,
            pinned: true,
            coalesce: true,
        },
        inexact: false,
    };
    // Prompt 10 tokens: body 9 = 4+4+1, so position 9 ends a cold span and
    // the imported 4-row plan agrees about every span end through it.
    let mut prompt = fixture.row.tokens.clone();
    prompt.push(99);
    assert_eq!(
        store.lookup(&prompt, &identity, grid, 0),
        SsdLookup::Hit {
            id: rust_id.clone(),
            position: 9,
            matched: 9,
            exact: true,
        }
    );

    // A prompt that diverges after four tokens, 6 tokens long: its body is 5
    // and a 4-row cold prefill ends a forward at 4, where this entry's
    // checkpoint is exact under the recorded plan.
    let divergent = vec![1, 2, 3, 4, 99, 98];
    assert_eq!(
        store.lookup(&divergent, &identity, grid, 0),
        SsdLookup::Hit {
            id: rust_id,
            position: 4,
            matched: 4,
            exact: true,
        }
    );
}

#[test]
fn zlib_blobs_round_trip_and_corruption_is_rejected() {
    let mut options_fixture = FixtureOptions::default();
    options_fixture.compress = true;
    let fixture = build_fixture(options_fixture);
    let source = PythonStore::open(&fixture.dir).expect("open");
    let options = import_options();
    let entry = source.load_entry(&fixture.entry_id).expect("load");
    assert!(
        entry
            .payload
            .blobs
            .values()
            .any(|blob| blob.encoding.as_deref() == Some("zlib"))
    );

    let converted = convert_entry(&source, &entry, &options).expect("convert zlib");
    assert_tensors(&converted.tensors, &fixture.expected);
    source.verify_blob_digests(&entry).expect("digests verify");

    // Flip a byte in the first blob (the main checkpoint's first conv block)
    // without changing its length: metadata still loads, the digest fails.
    let mut blobs = Vec::new();
    collect_files(&fixture.dir.join("blobs"), &mut blobs);
    blobs.sort();
    let victim = blobs.first().expect("a blob").clone();
    let mut bytes = std::fs::read(&victim).expect("read blob");
    bytes[0] ^= 0xff;
    std::fs::write(&victim, bytes).expect("write corrupt blob");

    let source = PythonStore::open(&fixture.dir).expect("reopen");
    let entry = source.load_entry(&fixture.entry_id).expect("load metadata");
    let error = source
        .verify_blob_digests(&entry)
        .expect_err("digest check");
    assert!(
        error.to_string().contains("SHA-256"),
        "unexpected error: {error}"
    );
    let target = tempfile::tempdir().expect("target");
    let mut store = open_store(target.path());
    let report = import_store(&source, &mut store, &options).expect("import");
    assert_eq!(report.imported, 0);
    assert_eq!(report.invalid, 1, "outcomes: {:?}", report.entries);
    assert!(matches!(
        &report.entries[0].outcome,
        PythonEntryOutcome::Invalid { reason } if reason.contains("SHA-256")
    ));
    assert_eq!(store.stats().entries, 0);

    // A dry run that asks to hash every blob sees it too; metadata-only does not.
    let mut deep = options.clone();
    deep.verify_blob_digests = true;
    let scan = source.validate_all(&deep).expect("scan");
    assert_eq!(scan.invalid, 1);
    let scan = source.validate_all(&options).expect("scan metadata");
    assert_eq!(scan.compatible, 1);
}

fn collect_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out);
        } else {
            out.push(path);
        }
    }
}

#[test]
fn a_windowed_head_is_skipped_by_default_and_headless_when_allowed() {
    let mut fixture_options = FixtureOptions::default();
    fixture_options.head = HeadCase::Windowed { rows: 4 };
    let fixture = build_fixture(fixture_options);
    let source = PythonStore::open(&fixture.dir).expect("open");
    let options = import_options();
    let scan = source.validate_all(&options).expect("scan");
    assert_eq!(scan.compatible, 0);
    assert_eq!(scan.skipped, 1);
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason.contains("head_windowed")
    ));

    let target = tempfile::tempdir().expect("target");
    let mut store = open_store(target.path());
    let report = import_store(&source, &mut store, &options).expect("import");
    assert_eq!(report.imported, 0);
    assert_eq!(report.skipped, 1);
    assert!(matches!(
        &report.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason.contains("head_windowed")
    ));
    assert_eq!(store.stats().entries, 0);

    // Allowing it imports the trunk, trunk positional and ring, no head.
    let mut relaxed = options.clone();
    relaxed.allow_windowed_head = true;
    let entry = source.load_entry(&fixture.entry_id).expect("load");
    let converted = convert_entry(&source, &entry, &relaxed).expect("convert without head");
    assert!(!converted.has_head);
    assert!(converted.has_ring);
    assert!(
        converted
            .notes
            .iter()
            .any(|note| note.starts_with("head_windowed_skipped")),
        "notes: {:?}",
        converted.notes
    );
    assert!(converted.tensors.iter().all(|t| !t.name.starts_with("H.")));
    let mut expected = fixture.expected.clone();
    expected.retain(|name, _| !name.starts_with("H."));
    assert_tensors(&converted.tensors, &expected);

    let report = import_store(&source, &mut store, &relaxed).expect("relaxed import");
    assert_eq!(report.imported, 1, "outcomes: {:?}", report.entries);
    let rust_id = imported_id(&report);
    let loaded = store.load(&rust_id, 1_001).expect("load");
    assert!(loaded.tensors.iter().all(|t| !t.name.starts_with("H.")));
    assert_tensors(&loaded.tensors, &expected);
}

#[test]
fn a_windowed_ring_is_left_out_and_require_ring_refuses_it() {
    let mut fixture_options = FixtureOptions::default();
    fixture_options.ring = RingCase::Windowed { start: 2, end: 9 };
    let fixture = build_fixture(fixture_options);
    let source = PythonStore::open(&fixture.dir).expect("open");

    let options = import_options();
    let entry = source.load_entry(&fixture.entry_id).expect("load");
    let converted = convert_entry(&source, &entry, &options).expect("convert");
    assert!(!converted.has_ring);
    assert!(converted.tensors.iter().all(|t| !t.name.starts_with("D.")));
    let mut expected = fixture.expected.clone();
    expected.retain(|name, _| !name.starts_with("D."));
    assert_tensors(&converted.tensors, &expected);

    let mut strict = options.clone();
    strict.require_ring = true;
    let scan = source.validate_all(&strict).expect("scan");
    assert_eq!(scan.skipped, 1);
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason.contains("ring_windowed")
    ));

    // The relaxed scan validates but records why the ring was dropped.
    let scan = source.validate_all(&options).expect("scan relaxed");
    assert_eq!(scan.compatible, 1);
    assert!(
        scan.entries[0]
            .notes
            .iter()
            .any(|note| note.starts_with("ring_windowed_skipped")),
        "notes: {:?}",
        scan.entries[0].notes
    );

    let target = tempfile::tempdir().expect("target");
    let mut store = open_store(target.path());
    let report = import_store(&source, &mut store, &options).expect("import");
    assert_eq!(report.imported, 1);
    let rust_id = imported_id(&report);
    let loaded = store.load(&rust_id, 1_001).expect("load");
    assert!(loaded.tensors.iter().all(|t| !t.name.starts_with("D.")));
}

#[test]
fn a_ring_longer_than_the_prompt_is_trimmed_to_the_prompt() {
    let mut fixture_options = FixtureOptions::default();
    fixture_options.ring = RingCase::Full { end: 12 };
    let fixture = build_fixture(fixture_options);
    let source = PythonStore::open(&fixture.dir).expect("open");
    let options = import_options();
    let entry = source.load_entry(&fixture.entry_id).expect("load");
    let converted = convert_entry(&source, &entry, &options).expect("convert");
    assert!(converted.has_ring);
    assert_tensors(&converted.tensors, &fixture.expected);
    for tensor in &converted.tensors {
        if tensor.name.starts_with("D.") {
            assert_eq!(
                tensor.shape,
                vec![1, 1, 9, 2],
                "{} should be trimmed to the prompt",
                tensor.name
            );
        }
    }
}

#[test]
fn ring_layers_option_is_checked() {
    let fixture = build_fixture(FixtureOptions::default());
    let source = PythonStore::open(&fixture.dir).expect("open");
    let options = import_options();
    let entry = source.load_entry(&fixture.entry_id).expect("load");
    let mut matched = options.clone();
    matched.ring_layers = Some(2);
    let converted = convert_entry(&source, &entry, &matched).expect("convert with 2 ring layers");
    assert!(converted.has_ring);

    let mut wrong = options.clone();
    wrong.ring_layers = Some(3);
    wrong.require_ring = true;
    let error = convert_entry(&source, &entry, &wrong).expect_err("ring layer mismatch");
    assert!(
        matches!(error, mtplx_bank::PythonError::Incompatible(ref reason) if reason.contains("ring")),
        "unexpected error: {error}"
    );
}

#[test]
fn format_version_two_is_reported_as_incompatible_not_imported() {
    let mut fixture_options = FixtureOptions::default();
    fixture_options.format_version = 2;
    let fixture = build_fixture(fixture_options);
    let source = PythonStore::open(&fixture.dir).expect("open");
    let options = import_options();
    let scan = source.validate_all(&options).expect("scan");
    assert_eq!(scan.compatible, 0);
    assert_eq!(scan.skipped, 1);
    assert_eq!(scan.invalid, 0);
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason.contains("format_version 2")
    ));

    let target = tempfile::tempdir().expect("target");
    let mut store = open_store(target.path());
    let report = import_store(&source, &mut store, &options).expect("import");
    assert_eq!(report.imported, 0);
    assert_eq!(report.skipped, 1);
    assert_eq!(store.stats().entries, 0);
}

#[test]
fn bad_manifest_hash_and_bad_payload_metadata_are_invalid() {
    // Bad token hash: manifest integrity fails before any payload work.
    let mut fixture_options = FixtureOptions::default();
    fixture_options.bad_token_hash = true;
    let fixture = build_fixture(fixture_options);
    let source = PythonStore::open(&fixture.dir).expect("open");
    let options = import_options();
    let scan = source.validate_all(&options).expect("scan");
    assert_eq!(scan.invalid, 1, "outcomes: {:?}", scan.entries);
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Invalid { reason } if reason.contains("token_hash")
    ));
    let target = tempfile::tempdir().expect("target");
    let mut store = open_store(target.path());
    let report = import_store(&source, &mut store, &options).expect("import");
    assert_eq!(report.invalid, 1);
    assert_eq!(report.imported, 0);
    assert_eq!(store.stats().entries, 0);

    // A payload whose metadata disagrees with its row.
    let mut fixture_options = FixtureOptions::default();
    fixture_options.bad_payload_nbytes = true;
    let fixture = build_fixture(fixture_options);
    let source = PythonStore::open(&fixture.dir).expect("open");
    let error = source
        .load_entry(&fixture.entry_id)
        .expect_err("metadata mismatch");
    assert!(
        error.to_string().contains("metadata.nbytes"),
        "unexpected error: {error}"
    );
    let scan = source.validate_all(&options).expect("scan");
    assert_eq!(scan.invalid, 1);
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Invalid { reason } if reason.contains("metadata.nbytes")
    ));
}

#[test]
fn acceptance_and_prefix_bounds_filter_rows_before_payload_reads() {
    let fixture = build_fixture(FixtureOptions::default());
    let source = PythonStore::open(&fixture.dir).expect("open");

    let mut options = import_options();
    options.acceptance.policy_fingerprint = Some("other-policy".into());
    let scan = source.validate_all(&options).expect("scan");
    assert_eq!(scan.skipped, 1);
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason == "policy_fingerprint_mismatch"
    ));

    let mut options = import_options();
    options.acceptance.capabilities_required = vec!["mtp_full".into(), "vision".into()];
    let scan = source.validate_all(&options).expect("scan");
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason == "missing_capability_vision"
    ));

    let mut options = import_options();
    options.min_prefix_tokens = 10;
    let scan = source.validate_all(&options).expect("scan");
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason == "prompt_too_short:9<10"
    ));

    let mut options = import_options();
    options.max_prefix_tokens = Some(8);
    let scan = source.validate_all(&options).expect("scan");
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason == "prompt_too_long:9>8"
    ));

    // A different model path in `for_model` is rejected, and a matching one
    // passes.
    let mut options = import_options();
    options.acceptance.model_path = Some("/other/model".into());
    let scan = source.validate_all(&options).expect("scan");
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason == "model_path_mismatch"
    ));
}

#[test]
fn python_hashes_match_python_reference_vectors() {
    // Computed from Python's `token_hash`, `entry_id_for` and
    // `chain_block_hashes` for this row (model "m", template "t", policy "p",
    // session "s", snapshot epoch 3, block size 2).
    let row = PythonRow {
        entry_id: String::new(),
        token_hash: String::new(),
        prefix_len: 3,
        tokens: vec![1, 2, 3],
        model_path: "m".to_owned(),
        mtp_enabled: false,
        hidden_variant: None,
        template_hash: Some("t".to_owned()),
        mtp_history_policy: None,
        draft_head_identity: None,
        policy_fingerprint: Some("p".to_owned()),
        session_id: Some("s".to_owned()),
        snapshot_epoch: 3,
        mtp_snapshot_epoch: None,
        capabilities: Vec::new(),
        block_size: 2,
        block_hashes: Vec::new(),
        entry_dir: "entries/xx/placeholder".to_owned(),
        nbytes: 0,
        logical_nbytes: 0,
        physical_nbytes: 0,
        deduped_nbytes: 0,
        created_at_s: 0.0,
        last_access_s: 0.0,
        hits: 0,
        format_version: PYTHON_FORMAT_VERSION,
        trunk_fingerprint: None,
    };
    assert_eq!(
        python_token_hash(&row.tokens),
        "e2e2033ae7e19d680599d4eb0a1359a2b48ec5baac75066c317fbf85159c54ef"
    );
    assert_eq!(python_entry_id(&row), "c1001fc30ec68fd569906288e897b3f2");
    assert_eq!(
        python_block_hashes(&row),
        vec![
            "d7f05f6d1a80984abbe72638cabe2911bcdf0a3cc8aaf8284ee37be87886417f",
            "e44275d607866ef83d3170fc4f2628192ad1b15154cebb69891add92303986e8",
        ]
    );
}

#[test]
fn malformed_manifest_and_missing_entry_are_reported() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = PythonStore::open(dir.path()).expect_err("no manifest");
    assert!(missing.to_string().contains("manifest.sqlite"));

    // A manifest without the format-3 columns is refused as a format error.
    let root = dir.path();
    let conn = Connection::open(root.join("manifest.sqlite")).expect("sqlite");
    conn.execute_batch("CREATE TABLE entries (entry_id TEXT PRIMARY KEY);")
        .expect("table");
    drop(conn);
    let error = PythonStore::open(root).expect_err("missing columns");
    assert!(
        error.to_string().contains("misses columns"),
        "error: {error}"
    );
}

#[test]
fn no_head_and_no_ring_still_imports_the_trunk() {
    let mut fixture_options = FixtureOptions::default();
    fixture_options.head = HeadCase::None;
    fixture_options.ring = RingCase::None;
    let fixture = build_fixture(fixture_options);
    let source = PythonStore::open(&fixture.dir).expect("open");
    let options = import_options();
    let entry = source.load_entry(&fixture.entry_id).expect("load");
    let converted = convert_entry(&source, &entry, &options).expect("convert trunk");
    assert!(!converted.has_head);
    assert!(!converted.has_ring);
    assert!(
        converted
            .tensors
            .iter()
            .all(|t| !t.name.starts_with("H.") && !t.name.starts_with("D."))
    );
    // Heads and rings are optional; trunk checkpoints and positional arrays
    // are present.
    assert!(converted.meta.checkpoints.contains(&4));
    assert!(converted.meta.checkpoints.contains(&9));
    assert!(converted.tensors.iter().any(|t| t.name == "P.L2.keys"));
    assert_tensors(&converted.tensors, &fixture.expected);

    let target = tempfile::tempdir().expect("target");
    let mut store = open_store(target.path());
    let report = import_store(&source, &mut store, &options).expect("import");
    assert_eq!(report.imported, 1);
}

#[test]
fn two_layer_head_is_incompatible() {
    let mut fixture_options = FixtureOptions::default();
    fixture_options.head = HeadCase::TwoLayers;
    let fixture = build_fixture(fixture_options);
    let source = PythonStore::open(&fixture.dir).expect("open");
    let options = import_options();
    let scan = source.validate_all(&options).expect("scan");
    assert_eq!(scan.skipped, 1);
    assert!(matches!(
        &scan.entries[0].outcome,
        PythonEntryOutcome::Skipped { reason } if reason.contains("expects 1")
    ));
}
