//! `forge build`, `probe`, `inspect` and `cancel` against what the Python
//! forge printed and wrote for the same synthetic checkpoints
//! (`rust/tools/forge/record.py`). Every file lands under Cargo's scratch
//! directory; the model root and cancel directory are always explicit, so
//! nothing reaches `~/.mtplx`.

use std::fs;
use std::path::{Path, PathBuf};

use std::collections::BTreeMap;

use mtplx_forge::audit::audit_pack;
use mtplx_forge::body;
use mtplx_forge::commands::{self, BuildArgs};
use mtplx_forge::pyjson::Dumps;
use mtplx_forge::recipes::{named_recipe, recipe_params, resolve_body_mode};
use mtplx_forge::source::Source;
use mtplx_forge::synth::write_source;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const BRANDED: &str = "Tiny-MTPLX-Optimized-Quality";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fixture(name: &str) -> Value {
    serde_json::from_str(&fs::read_to_string(fixtures().join(name)).expect("fixture"))
        .expect("fixture parses")
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("mtplx-forge-contract")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch");
    fs::canonicalize(&dir).expect("canonical scratch")
}

fn sha256(path: &Path) -> String {
    mtplx_forge::audit::hex(&Sha256::digest(fs::read(path).expect("read")))
}

/// `record.py`'s normalizer: paths to labels (longest first), times to `<TIME>`.
fn normalize(text: &str, pairs: &[(&Path, &str)]) -> String {
    let mut pairs: Vec<(String, &str)> = pairs
        .iter()
        .map(|(path, label)| (path.to_string_lossy().into_owned(), *label))
        .collect();
    pairs.sort_by_key(|(path, _)| std::cmp::Reverse(path.len()));
    let mut text = text.to_string();
    for (path, label) in pairs {
        text = text.replace(&path, label);
    }
    for key in ["forged_at", "cancel_requested_at"] {
        let needle = format!("\"{key}\": \"");
        let mut out = String::new();
        let mut rest = text.as_str();
        while let Some(at) = rest.find(&needle) {
            out.push_str(&rest[..at + needle.len()]);
            rest = &rest[at + needle.len()..];
            let end = rest.find('"').expect("closing quote");
            out.push_str("<TIME>");
            rest = &rest[end..];
        }
        out.push_str(rest);
        text = out;
    }
    text
}

struct Layout {
    work: PathBuf,
    src: PathBuf,
    root: PathBuf,
    runs: PathBuf,
    cancel: PathBuf,
    python: PathBuf,
    answers: Value,
}

impl Layout {
    fn new(layout: &str) -> Self {
        Self::named(layout, layout)
    }

    /// The `layout` source, built under a scratch directory called `name`.
    fn named(layout: &str, name: &str) -> Self {
        let work = scratch(name);
        let manifest = fixture(&format!("tiny/{layout}/manifest.json"));
        let src = work.join("tiny-src");
        write_source(&manifest, &src).expect("source");
        let python = fixtures().join(format!("tiny/{layout}/python"));
        let answers = serde_json::from_str(
            &fs::read_to_string(python.join("answers.json")).expect("answers"),
        )
        .expect("answers parse");
        Self {
            root: work.join("root"),
            runs: work.join("runs"),
            cancel: work.join("cancel"),
            src,
            work,
            python,
            answers,
        }
    }

    fn dest(&self) -> PathBuf {
        self.root.join(BRANDED)
    }

    fn norm(&self, text: &str) -> String {
        normalize(
            text,
            &[
                (&self.dest(), "<DEST>"),
                (&self.src, "<SOURCE>"),
                (&self.runs.join("run1"), "<RUN>"),
                (&self.cancel, "<CANCEL>"),
            ],
        )
    }

    fn build_args(&self, run_id: Option<&str>, branded: &str) -> BuildArgs {
        BuildArgs {
            repo: self.src.to_string_lossy().into_owned(),
            recipe: Some("qwen4-optimized-quality".into()),
            verification: Some("streaming".into()),
            model_root: Some(self.root.to_string_lossy().into_owned()),
            out: run_id.map(|_| self.runs.to_string_lossy().into_owned()),
            run_id: run_id.map(str::to_string),
            branded_name: run_id.map(|_| branded.to_string()),
            dry_run: run_id.is_none(),
            cancel_dir: Some(self.cancel.clone()),
            ..BuildArgs::default()
        }
    }
}

fn check_pack(layout: &Layout) {
    let dest = layout.dest();
    let binaries: Value = serde_json::from_str(
        &fs::read_to_string(layout.python.join("binaries.json")).expect("binaries"),
    )
    .expect("binaries parse");
    for (name, info) in binaries.as_object().expect("binaries") {
        let path = dest.join(name);
        assert!(path.is_file(), "missing {name}");
        assert_eq!(
            fs::metadata(&path).expect("stat").len(),
            info["bytes"].as_u64().expect("bytes"),
            "{name} size"
        );
        assert_eq!(
            sha256(&path),
            info["sha256"].as_str().expect("sha"),
            "{name} bytes"
        );
    }
    for entry in fs::read_dir(layout.python.join("dest")).expect("dest") {
        let entry = entry.expect("entry");
        let name = entry.file_name().to_string_lossy().into_owned();
        let ours = fs::read_to_string(dest.join(&name)).expect("our json");
        let theirs = fs::read_to_string(entry.path()).expect("their json");
        assert_eq!(layout.norm(&ours), theirs, "dest/{name}");
    }
    let mut ours: Vec<String> = Vec::new();
    for entry in walk(&dest) {
        ours.push(
            entry
                .strip_prefix(&dest)
                .expect("prefix")
                .to_string_lossy()
                .into_owned(),
        );
    }
    ours.sort();
    let mut theirs: Vec<String> = binaries
        .as_object()
        .expect("binaries")
        .keys()
        .cloned()
        .collect();
    for entry in fs::read_dir(layout.python.join("dest")).expect("dest") {
        theirs.push(
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned(),
        );
    }
    theirs.sort();
    assert_eq!(ours, theirs, "the pack holds exactly Python's files");
    let run = layout.runs.join("run1");
    for entry in fs::read_dir(layout.python.join("run")).expect("run") {
        let entry = entry.expect("entry");
        let name = entry.file_name().to_string_lossy().into_owned();
        let ours = fs::read_to_string(run.join(&name)).expect("our run json");
        let theirs = fs::read_to_string(entry.path()).expect("their run json");
        assert_eq!(layout.norm(&ours), theirs, "run/{name}");
    }
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).expect("dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            out.push(path);
        }
    }
    out
}

fn run_layout(name: &str) {
    let layout = Layout::new(name);
    let answers = &layout.answers;

    let probe = commands::probe(&layout.src.to_string_lossy(), true);
    assert_eq!(probe.code, 0);
    assert_eq!(layout.norm(&probe.stdout), answers["probe_json"]["stdout"]);
    let probe = commands::probe(&layout.src.to_string_lossy(), false);
    assert_eq!(layout.norm(&probe.stdout), answers["probe_text"]["stdout"]);

    let mut dry = layout.build_args(None, BRANDED);
    dry.json = true;
    let out = commands::build(&dry).expect("dry run");
    assert_eq!(layout.norm(&out.stdout), answers["dry_run_json"]["stdout"]);
    dry.json = false;
    let out = commands::build(&dry).expect("dry run");
    assert_eq!(layout.norm(&out.stdout), answers["dry_run_text"]["stdout"]);
    assert!(!layout.root.exists(), "a dry run writes nothing");

    let mut args = layout.build_args(Some("run1"), BRANDED);
    args.json = true;
    let out = commands::build(&args).expect("build");
    assert_eq!(out.code, 0);
    let stdout = fs::read_to_string(layout.python.join("stdout.json")).expect("stdout");
    assert_eq!(layout.norm(&out.stdout), stdout, "build stdout");
    check_pack(&layout);

    let inspect = commands::inspect(&layout.dest().to_string_lossy(), true).expect("inspect");
    assert_eq!(
        layout.norm(&inspect.stdout),
        answers["inspect_json"]["stdout"]
    );
    let inspect = commands::inspect(&layout.dest().to_string_lossy(), false).expect("inspect");
    assert_eq!(
        layout.norm(&inspect.stdout),
        answers["inspect_text"]["stdout"]
    );

    let verify = commands::verify(&layout.dest().to_string_lossy(), false).expect("verify");
    let report: Value = serde_json::from_str(&verify.stdout).expect("verify json");
    assert_eq!(report["checksums"], "verified");

    let cancel = commands::cancel("run2", Some(&layout.cancel)).expect("cancel");
    assert_eq!(layout.norm(&cancel.stdout), answers["cancel"]["stdout"]);
    let error = commands::build(&layout.build_args(Some("run2"), &format!("{BRANDED}-2")))
        .expect_err("cancelled");
    assert_eq!(error.code, 130);
    assert_eq!(error.message, answers["cancelled_build"]["stderr_last"]);
    assert!(!layout.root.join(format!("{BRANDED}-2")).exists());
    let _ = fs::remove_dir_all(&layout.work);
}

#[test]
fn hub_layout_builds_what_python_builds() {
    run_layout("hub");
}

#[test]
fn bmm_layout_builds_what_python_builds() {
    run_layout("bmm");
}

#[test]
fn small_shards_split_where_python_splits() {
    let layout = Layout::named("hub", "shards");
    let source = Source::open(&layout.src).expect("source");
    let dest = layout.work.join("shards");
    let overrides = body::parse_overrides(
        &body::QSA_PROJ_SUFFIXES
            .iter()
            .map(|s| serde_json::json!({"suffix": s, "bits": 8, "group_size": 64}))
            .collect::<Vec<_>>(),
    )
    .expect("overrides");
    let mut progress = |_: &str, _: f64, _: &str, _: bool| Ok(());
    body::convert(
        &source,
        &dest,
        (8, 64),
        &overrides,
        256 * 1024,
        &mut progress,
    )
    .expect("convert");
    let python = fixtures().join("tiny/hub/python/shards");
    let binaries = fixture("tiny/hub/python/shards/binaries.json");
    for (name, info) in binaries.as_object().expect("binaries") {
        assert_eq!(
            sha256(&dest.join(name)),
            info["sha256"].as_str().expect("sha"),
            "{name}"
        );
    }
    assert_eq!(
        fs::read_to_string(dest.join("model.safetensors.index.json")).expect("index"),
        fs::read_to_string(python.join("model.safetensors.index.json")).expect("python index")
    );
    let _ = fs::remove_dir_all(&layout.work);
}

/// The sources `record.py`'s `record_refusals` builds, by answer name.
fn refusal_variants(manifest: &Value) -> Vec<(&'static str, Value)> {
    let mut no_mtp = manifest.clone();
    no_mtp["tensors"] = Value::Array(
        manifest["tensors"]
            .as_array()
            .expect("tensors")
            .iter()
            .filter(|t| !t["key"].as_str().expect("key").starts_with("mtp."))
            .cloned()
            .collect(),
    );
    let mut quantized = manifest.clone();
    quantized["config"]["quantization"] = serde_json::json!({"group_size": 64, "bits": 8});
    let mut f32_norm = manifest.clone();
    for item in f32_norm["tensors"].as_array_mut().expect("tensors") {
        if item["key"] == "model.language_model.layers.0.linear_attn.norm.weight" {
            let count: u64 = item["shape"]
                .as_array()
                .expect("shape")
                .iter()
                .map(|d| d.as_u64().expect("dim"))
                .product();
            item["dtype"] = json!("F32");
            item["values"] = json!(vec![1; usize::try_from(count).expect("count")]);
        }
    }
    let mut unknown = manifest.clone();
    let first_file = manifest["tensors"][0]["file"].clone();
    unknown["tensors"].as_array_mut().expect("tensors").push(
        json!({"key": "model.language_model.layers.0.mystery_proj.weight",
            "file": first_file, "dtype": "BF16", "shape": [8, 64]}),
    );
    vec![
        ("refuse_no_mtp", no_mtp),
        ("refuse_quantized", quantized),
        ("refuse_f32", f32_norm),
        ("refuse_unknown_tensor", unknown),
    ]
}

#[test]
fn refusals_match_python() {
    let layout = Layout::named("hub", "refusals");
    let manifest = fixture("tiny/hub/manifest.json");
    let answers = fixture("tiny/hub/python/answers.json");
    for (name, variant) in refusal_variants(&manifest) {
        let src = layout.work.join(name).join("tiny-src");
        write_source(&variant, &src).expect("variant");
        let args = BuildArgs {
            repo: src.to_string_lossy().into_owned(),
            recipe: Some("qwen4-optimized-quality".into()),
            verification: Some("streaming".into()),
            model_root: Some(
                layout
                    .work
                    .join(name)
                    .join("root")
                    .to_string_lossy()
                    .into_owned(),
            ),
            out: Some(
                layout
                    .work
                    .join(name)
                    .join("runs")
                    .to_string_lossy()
                    .into_owned(),
            ),
            run_id: Some("run1".into()),
            branded_name: Some(BRANDED.into()),
            cancel_dir: Some(layout.cancel.clone()),
            ..BuildArgs::default()
        };
        let error = commands::build(&args).expect_err(name);
        let pairs = [
            (src.as_path(), "<SOURCE>"),
            (&layout.work.join(name), "<WORK>"),
        ];
        assert_eq!(
            error.code,
            i32::try_from(answers[name]["exit"].as_i64().expect("exit")).expect("exit code"),
            "{name}"
        );
        let message = normalize(&error.message, &pairs);
        // Python's recorder keeps the last line of stderr.
        assert_eq!(
            message.lines().last(),
            answers[name]["stderr_last"].as_str(),
            "{name}"
        );
        if name == "refuse_unknown_tensor" {
            // MLX's strict load, whole: every extra key, sorted, one per line.
            assert_eq!(
                message,
                "forge failed: Received 1 parameters not in model: \n\
                 language_model.model.layers.0.mystery_proj.weight."
            );
        }
        let pack = layout.work.join(name).join("root").join(BRANDED);
        assert!(
            !pack.join("mtplx_runtime.json").exists(),
            "{name} stamped a pack"
        );
    }
    for name in ["refuse_overridden_recipe", "refuse_ngram_layout"] {
        let mut args = layout.build_args(None, BRANDED);
        args.recipe = Some(
            answers[name]["recipe"]
                .as_str()
                .expect("recipe")
                .to_string(),
        );
        let error = commands::build(&args).expect_err(name);
        assert_eq!(error.code, 2, "{name}");
        assert_eq!(error.message, answers[name]["stderr_last"], "{name}");
    }
    let _ = fs::remove_dir_all(&layout.work);
}

#[test]
fn port_gaps_refuse_before_any_write() {
    let layout = Layout::named("hub", "gaps");
    let mut full_load = layout.build_args(Some("run1"), BRANDED);
    full_load.verification = Some("full-load".into());
    let speed = BuildArgs {
        recipe: Some("qwen4-optimized-speed".into()),
        verification: Some("full-load".into()),
        ..layout.build_args(Some("run1"), BRANDED)
    };
    let existing = BuildArgs {
        verify_existing: Some(layout.src.to_string_lossy().into_owned()),
        ..layout.build_args(Some("run1"), BRANDED)
    };
    for (args, gap) in [
        (full_load, "rust_port_gap:full_load_verify"),
        (speed, "rust_port_gap:recipe"),
        (existing, "rust_port_gap:full_load_verify"),
    ] {
        let error = commands::build(&args).expect_err(gap);
        assert_eq!(error.code, 2, "{}", error.message);
        assert!(error.message.contains(gap), "{}", error.message);
        assert!(
            !layout.runs.exists(),
            "{gap}: a refused build opened its run"
        );
        assert!(!layout.root.exists(), "{gap}: a refused build wrote a pack");
    }
    let mut plan = layout.build_args(None, BRANDED);
    plan.verification = Some("full-load".into());
    plan.json = true;
    let out = commands::build(&plan).expect("a full-load dry run still plans");
    let payload: Value = serde_json::from_str(&out.stdout).expect("plan json");
    assert_eq!(payload["verification"], "full-load");
    let _ = fs::remove_dir_all(&layout.work);
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("mkdir");
    for entry in fs::read_dir(from).expect("read dir") {
        let path = entry.expect("entry").path();
        let target = to.join(path.file_name().expect("name"));
        if path.is_dir() {
            copy_dir(&path, &target);
        } else {
            fs::copy(&path, &target).expect("copy");
        }
    }
}

/// `record.py`'s `dump_json`: `json.dumps(payload, indent=1)` and a newline.
fn dump_json(path: &Path, payload: &Value) {
    fs::write(path, format!("{}\n", Dumps::indent(1).dumps(payload))).expect("write json");
}

/// The folders `record.py`'s `record_probes` probes, built the same way.
fn probe_cases(layout: &Layout, work: &Path) -> Vec<(&'static str, PathBuf)> {
    let config: Value =
        serde_json::from_str(&fs::read_to_string(layout.src.join("config.json")).expect("config"))
            .expect("config parses");
    let source_with = |name: &str, patch: Value| {
        let folder = work.join(name);
        copy_dir(&layout.src, &folder);
        let mut patched = config.clone();
        for (key, value) in patch.as_object().expect("patch") {
            if value.is_null() {
                patched.as_object_mut().expect("config").shift_remove(key);
            } else {
                patched[key.as_str()] = value.clone();
            }
        }
        dump_json(&folder.join("config.json"), &patched);
        folder
    };
    let pack_copy = |name: &str| {
        let folder = work.join(name);
        copy_dir(&layout.dest(), &folder);
        for extra in ["mtplx_runtime.json", "streaming_audit.json"] {
            fs::remove_file(folder.join(extra)).expect("remove");
        }
        // As `record.py` does: pin the source path the config records.
        let path = folder.join("config.json");
        let mut pack_config: Value =
            serde_json::from_str(&fs::read_to_string(&path).expect("pack config"))
                .expect("pack config parses");
        pack_config["mtplx_quality"]["credits"]["base_model"] = json!("<SOURCE>");
        dump_json(&path, &pack_config);
        folder
    };
    let mut cases = vec![("missing", work.join("missing"))];
    fs::create_dir_all(work.join("empty")).expect("mkdir");
    cases.push(("empty", work.join("empty")));
    fs::create_dir_all(work.join("config_only")).expect("mkdir");
    dump_json(&work.join("config_only/config.json"), &config);
    cases.push(("config_only", work.join("config_only")));
    fs::create_dir_all(work.join("gguf")).expect("mkdir");
    fs::write(work.join("gguf/model-Q4_K_M.gguf"), b"").expect("gguf");
    cases.push(("gguf", work.join("gguf")));
    cases.push((
        "llama",
        source_with(
            "llama",
            json!({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "text_config": null}),
        ),
    ));
    cases.push((
        "autoawq",
        source_with(
            "autoawq",
            json!({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm"}}),
        ),
    ));
    cases.push((
        "ct_awq",
        source_with(
            "ct_awq",
            json!({"quantization_config": {"quant_method": "compressed-tensors",
                "config_groups": {"group_0": {"weights": {"type": "int", "num_bits": 4}}}}}),
        ),
    ));
    cases.push((
        "ct_nvfp4",
        source_with(
            "ct_nvfp4",
            json!({"quantization_config": {"quant_method": "compressed-tensors",
                "config_groups": {"group_0": {"weights": {"type": "float", "num_bits": 4}}}}}),
        ),
    ));
    cases.push(("mlx_pack", pack_copy("mlx_pack")));
    let no_mtp = pack_copy("mlx_pack_no_mtp");
    fs::remove_file(no_mtp.join("mtp.safetensors")).expect("remove");
    let mut pack_config: Value =
        serde_json::from_str(&fs::read_to_string(no_mtp.join("config.json")).expect("pack config"))
            .expect("pack config parses");
    pack_config["mlx_lm_extra_tensors"]
        .as_object_mut()
        .expect("extra tensors")
        .shift_remove("mtp_file");
    dump_json(&no_mtp.join("config.json"), &pack_config);
    cases.push(("mlx_pack_no_mtp", no_mtp));
    cases
}

#[test]
fn probe_cases_match_python() {
    let layout = Layout::named("hub", "probes");
    commands::build(&layout.build_args(Some("run1"), BRANDED)).expect("build the pack");
    let recorded = fixture("tiny/hub/python/probes.json");
    let work = layout.work.join("probes");
    fs::create_dir_all(&work).expect("mkdir");
    // Folders the Rust port refuses by name instead of answering as Python.
    let gaps = [
        ("llama", "rust_port_gap:architecture"),
        ("mlx_pack", "rust_port_gap:mtp_sidecar"),
    ];
    for (name, folder) in probe_cases(&layout, &work) {
        let path = folder.to_string_lossy().into_owned();
        let json_out = commands::probe(&path, true);
        let text_out = commands::probe(&path, false);
        if let Some((_, gap)) = gaps.iter().find(|(case, _)| *case == name) {
            let payload: Value = serde_json::from_str(&json_out.stdout).expect("probe json");
            assert_eq!(payload["diagnostic"], *gap, "{name}");
            assert_eq!(payload["forgeable"], false, "{name}");
            continue;
        }
        let want = &recorded[name];
        let pairs = [(folder.as_path(), "<PROBE>")];
        assert_eq!(
            normalize(&json_out.stdout, &pairs),
            want["json"]["stdout"],
            "{name} json"
        );
        assert_eq!(
            i64::from(json_out.code),
            want["json"]["exit"],
            "{name} json exit"
        );
        assert_eq!(
            normalize(&text_out.stdout, &pairs),
            want["text"]["stdout"],
            "{name} text"
        );
        assert_eq!(
            i64::from(text_out.code),
            want["text"]["exit"],
            "{name} text exit"
        );
    }
    let names: Vec<&String> = recorded.as_object().expect("cases").keys().collect();
    assert_eq!(names.len(), 10, "every recorded case is probed");
    let _ = fs::remove_dir_all(&layout.work);
}

#[test]
fn verify_and_audit_name_each_kind_of_damage() {
    let layout = Layout::named("hub", "damage");
    commands::build(&layout.build_args(Some("run1"), BRANDED)).expect("build the pack");
    let dest = layout.dest();
    let damaged = |name: &str, keep_runtime: bool| {
        let folder = layout.work.join(name);
        copy_dir(&dest, &folder);
        if !keep_runtime {
            fs::remove_file(folder.join("mtplx_runtime.json")).expect("remove runtime");
        }
        folder
    };
    let verify_error = |folder: &Path| {
        commands::verify(&folder.to_string_lossy(), false)
            .expect_err("damage is found")
            .message
    };

    let flipped = damaged("flipped", true);
    let shard = flipped.join("model.safetensors");
    let mut bytes = fs::read(&shard).expect("read shard");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xff;
    fs::write(&shard, &bytes).expect("write shard");
    assert_eq!(
        verify_error(&flipped),
        "forge failed: Checksum mismatch before full-load verification: model.safetensors"
    );

    let ghost = damaged("ghost", false);
    let index_path = ghost.join("model.safetensors.index.json");
    let mut index: Value =
        serde_json::from_str(&fs::read_to_string(&index_path).expect("index")).expect("parses");
    index["weight_map"]["ghost.weight"] = json!("model.safetensors");
    dump_json(&index_path, &index);
    assert_eq!(
        verify_error(&ghost),
        "forge failed: Index does not resolve tensor: ghost.weight"
    );

    let truncated = damaged("truncated", false);
    let shard = truncated.join("ngram-table.safetensors");
    let length = fs::metadata(&shard).expect("stat").len();
    fs::OpenOptions::new()
        .write(true)
        .open(&shard)
        .expect("open shard")
        .set_len(length - 4)
        .expect("truncate");
    assert_eq!(
        verify_error(&truncated),
        "forge failed: Truncated or trailing payload: ngram-table.safetensors"
    );

    let unstamped = damaged("unstamped", false);
    let report: Value = serde_json::from_str(
        &commands::verify(&unstamped.to_string_lossy(), false)
            .expect("an intact pack without a runtime file")
            .stdout,
    )
    .expect("verify json");
    assert_eq!(report["checksums"], "not recorded");
    assert_eq!(
        report["inventory"]["files"].as_object().map(Map::len),
        Some(3)
    );
    let inspect = commands::inspect(&unstamped.to_string_lossy(), true).expect_err("no runtime");
    assert!(
        inspect.message.contains("rust_port_gap:inspect_model"),
        "{}",
        inspect.message
    );
    let stamp = commands::verify(&dest.to_string_lossy(), true).expect_err("stamp");
    assert!(
        stamp.message.contains("rust_port_gap:loaded_model_verify"),
        "{}",
        stamp.message
    );

    let recipe = named_recipe("qwen4-optimized-quality").expect("recipe");
    let params = recipe_params(&recipe).expect("params");
    let mut expected = BTreeMap::new();
    for name in [
        "model.safetensors",
        "mtp.safetensors",
        "ngram-table.safetensors",
    ] {
        expected.insert(name.to_string(), sha256(&dest.join(name)));
    }
    audit_pack(&layout.src, &dest, &recipe, &params, Some(&expected)).expect("a clean audit");
    expected.insert("mtp.safetensors".into(), "0".repeat(64));
    let error = audit_pack(&layout.src, &dest, &recipe, &params, Some(&expected))
        .expect_err("a wrong checksum");
    assert_eq!(
        error.message,
        "forge failed: Checksum mismatch: mtp.safetensors"
    );
    let _ = fs::remove_dir_all(&layout.work);
}

#[test]
fn body_modes_match_python() {
    let cases = fixture("body_modes.json");
    for case in cases.as_array().expect("cases") {
        let resolved = resolve_body_mode(
            &case["recipe"],
            case["body_bits"].as_i64(),
            case["body_group"].as_i64(),
        );
        match resolved {
            Ok(mode) => assert_eq!(case["mode"], mode, "{case}"),
            Err(error) => assert_eq!(case["error"], error.message, "{case}"),
        }
    }
    assert_eq!(cases.as_array().map(Vec::len), Some(15));
}

#[test]
fn recipes_table_matches_python() {
    let out = commands::recipes(true);
    let ours: Value = serde_json::from_str(&out.stdout).expect("json");
    let theirs = fixture("recipes.json");
    assert_eq!(ours, theirs);
}
