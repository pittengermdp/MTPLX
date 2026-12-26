//! `mtplx-rs list` and `mtplx-rs models list|hide|unhide|reorder` against
//! Python's answers, recorded by `rust/tools/contract/record_cli_models.py`.
//!
//! Each case builds the same setup the recorder built (tiny fake packs, a
//! Hugging Face hub cache under `HOME`, the app's `settings.json`) in a fresh
//! temporary directory, runs the built `mtplx-rs` there with the recorder's
//! environment, writes that directory as `$TMP` and compares the exit code,
//! stdout, stderr and the `settings.json` the case left behind.

use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cli/models");

/// The variables the recorder removes, so no real token, config or cache
/// location reaches the run.
const REMOVED_ENV: [&str; 11] = [
    "MTPLX_CONFIG",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "MTPLX_API_KEY",
    "MTPLX_AUTH",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "XDG_CACHE_HOME",
    "MTPLX_DISABLE_HF_HOME_REUSE",
    "MTPLX_MODEL_DIRS",
];

/// The recorder's `COMPLETE`: a pack `validate_mtplx_model_files` accepts.
const COMPLETE: [(&str, &str); 6] = [
    ("config.json", "{\"model_type\": \"qwen3_5\"}\n"),
    ("tokenizer.json", "{\"version\": \"1.0\"}\n"),
    (
        "model.safetensors.index.json",
        "{\"weight_map\": {\"lm_head.weight\": \"model.safetensors\"}}\n",
    ),
    ("model.safetensors", "weights\n"),
    ("mtplx_runtime.json", "{\"arch_id\": \"qwen3_5\"}\n"),
    ("mtp.safetensors", "mtp\n"),
];
/// The recorder's `SNAPSHOT`: a hub snapshot outside the catalog.
const SNAPSHOT: [(&str, &str); 3] = [
    ("config.json", "{\"model_type\": \"qwen3_5\"}\n"),
    (
        "model.safetensors.index.json",
        "{\"weight_map\": {\"lm_head.weight\": \"model.safetensors\"}}\n",
    ),
    ("model.safetensors", "weights\n"),
];
const SHA_ROOT_HUB: &str = "1111111111111111111111111111111111111111";
const SHA_HUB: &str = "2222222222222222222222222222222222222222";
const SHA_HALF_HUB: &str = "3333333333333333333333333333333333333333";
const SETTINGS: &str = concat!(
    r#"{"fan_mode": "max", "hidden_models": ["Owner/Partial", "  gone/model ", 7, "Owner/Partial", ""], "#,
    r#""someFutureKey": {"a": 1, "list": [1, 2.5, "x", null, true]}, "#,
    r#""model_order": ["Forge-Build", "owner--hubmodel", "nope"], "#,
    r#""onboarding_completed_at": 787654321.5, "label": "Café ☕", "port": 8091}"#,
    "\n"
);
const BAD_SETTINGS: &str = "[1, 2]\n";
const BODY_6BIT: &str = "{\"model_type\": \"qwen3_5\", \"quantization\": {\"bits\": 6}}\n";
const BODY_5BIT: &str =
    "{\"model_type\": \"qwen3_5\", \"text_config\": {\"quantization\": {\"bits\": 5}}}\n";
const INKLING_STAMP: &str = concat!(
    r#"{"source": "thinkingmachines/Inkling-2-Mini", "recipe": "speed", "#,
    r#""display_name": "Inkling 2 Mini Optimized Speed"}"#,
    "\n"
);

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().expect("a parent")).expect("create the parent");
    std::fs::write(path, text).expect("write the file");
}

fn write_pack(folder: &Path, files: &[(&str, &str)]) {
    std::fs::create_dir_all(folder).expect("create the pack folder");
    for (name, text) in files {
        write(&folder.join(name), text);
    }
}

/// `files` with `replace`'s entries put in their place (or added).
fn with<'a>(
    files: &[(&'a str, &'a str)],
    replace: &[(&'a str, &'a str)],
) -> Vec<(&'a str, &'a str)> {
    let mut out: Vec<(&str, &str)> = files
        .iter()
        .map(|&(name, text)| {
            replace
                .iter()
                .find(|(other, _)| *other == name)
                .map_or((name, text), |&(_, new)| (name, new))
        })
        .collect();
    for &(name, text) in replace {
        if !files.iter().any(|(other, _)| *other == name) {
            out.push((name, text));
        }
    }
    out
}

fn write_hub_repo(hub: &Path, name: &str, sha: &str, files: &[(&str, &str)]) -> PathBuf {
    let repo = hub.join(name);
    write(&repo.join("refs").join("main"), sha);
    let snapshot = repo.join("snapshots").join(sha);
    write_pack(&snapshot, files);
    snapshot
}

fn setup_packs(tmp: &Path) {
    let models = tmp.join("models");
    write_pack(&models.join("Owner--Complete"), &COMPLETE);
    write_pack(&models.join("Owner--Partial"), &COMPLETE[..1]);
    write_pack(
        &models.join("Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed"),
        &COMPLETE,
    );
    write_pack(
        &models.join("Forge-Build"),
        &with(
            &COMPLETE,
            &[
                (
                    "mtplx_runtime.json",
                    concat!(
                        r#"{"arch_id": "qwen3_5", "recommended_profile": " Turbo", "#,
                        r#""mtp_file": "draft/mtp.safetensors"}"#,
                        "\n"
                    ),
                ),
                ("draft/mtp.safetensors", "draft\n"),
            ],
        ),
    );
    write_pack(
        &models.join("Owner--Ngram"),
        &with(
            &COMPLETE,
            &[
                (
                    "config.json",
                    concat!(
                        r#"{"model_type": "qwen3_5", "#,
                        r#""mlx_lm_extra_tensors": {"ngram_file": "ngram-table.safetensors"}}"#,
                        "\n"
                    ),
                ),
                ("ngram-table-shard-00001-of-00003.safetensors", "n1\n"),
                ("ngram-table-shard-00003-of-00003.safetensors", "n3\n"),
                ("ngram-table-layer-5-shard-001-of-002.safetensors", "l1\n"),
            ],
        ),
    );
    std::fs::create_dir_all(models.join("EmptyDir")).expect("create EmptyDir");
    write_pack(&models.join(".hidden-pack"), &COMPLETE[..1]);
    write(&models.join("notes.txt"), "not a pack\n");
    write_hub_repo(
        &models,
        "models--Owner--RootHub",
        SHA_ROOT_HUB,
        &with(&SNAPSHOT, &[("tokenizer.json", "{}\n")]),
    );
    let hub = tmp.join(".cache").join("huggingface").join("hub");
    write(
        &hub.join("models--Owner--HubModel")
            .join("blobs")
            .join("aaaa"),
        "{\"version\": \"1.0\"}\n",
    );
    let snapshot = write_hub_repo(&hub, "models--Owner--HubModel", SHA_HUB, &SNAPSHOT);
    std::os::unix::fs::symlink("../../blobs/aaaa", snapshot.join("tokenizer.json"))
        .expect("link the tokenizer blob");
    write_hub_repo(&hub, "models--Owner--HalfHub", SHA_HALF_HUB, &COMPLETE[..1]);
    write_pack(&tmp.join("extra").join("Other--Complete"), &COMPLETE);
}

fn setup_catalog(tmp: &Path) {
    let models = tmp.join("models");
    for model in &mtplx_models::catalog().models {
        let name = model.hf_model_id.trim_matches('/').replace('/', "--");
        write_pack(&models.join(name), &COMPLETE);
    }
    write(
        &models
            .join("Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed")
            .join("mtplx-pack.json"),
        INKLING_STAMP,
    );
    write(
        &models
            .join("Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2")
            .join("config.json"),
        BODY_6BIT,
    );
    write_pack(
        &models.join("Qwen3.5-4B-MTPLX-Optimized-Speed-V2"),
        &with(&COMPLETE, &[("config.json", BODY_5BIT)]),
    );
    write_pack(
        &models.join("Youssofal--Qwen3.6-27B-MTPLX-Optimized"),
        &COMPLETE,
    );
    write_pack(
        &models.join("Bonsai-3.8-27B-MTPLX-Optimized-Speed"),
        &COMPLETE,
    );
    write_pack(
        &models.join("mtplx-qwen36-27b-optimized-quality"),
        &COMPLETE,
    );
    write_pack(
        &models.join("Qwen-Qwen3.5-9B-MTPLX-Speed-6bit-Custom"),
        &COMPLETE,
    );
    write_pack(
        &models.join("Custom-Id"),
        &with(
            &COMPLETE,
            &[(
                "mtplx_runtime.json",
                concat!(
                    r#"{"arch_id": "qwen3_5", "public_model_id": "Mtplx_Qwen36 27B Optimized"}"#,
                    "\n"
                ),
            )],
        ),
    );
}

/// The recorder's setup functions, by name.
fn setup(name: &str, tmp: &Path) {
    match name {
        "none" => {}
        "empty" => std::fs::create_dir_all(tmp.join("models")).expect("create the root"),
        "packs" => setup_packs(tmp),
        "settings" => {
            setup_packs(tmp);
            write(&tmp.join("settings.json"), SETTINGS);
        }
        "bad_settings" => {
            setup_packs(tmp);
            write(&tmp.join("settings.json"), BAD_SETTINGS);
        }
        "catalog" => setup_catalog(tmp),
        other => panic!("no setup named {other}"),
    }
}

/// What one run left: exit code, stdout, stderr and `settings.json`'s text
/// when the run created or changed it, with the temporary directory as
/// `$TMP`.
#[derive(Debug, PartialEq)]
struct Outcome {
    exit_code: i32,
    stdout: String,
    stderr: String,
    settings_after: Option<String>,
}

/// Runs `mtplx-rs argv` in a fresh directory set up as `setup` names, as the
/// recorder ran Python.
fn run(setup_name: &str, argv: &[String]) -> Outcome {
    let dir = tempfile::tempdir().expect("a temporary directory");
    // The canonical path: macOS's temporary directory sits behind /var, a
    // symlink, and the listing prints resolved roots.
    let tmp = dir
        .path()
        .canonicalize()
        .expect("canonicalize the directory");
    setup(setup_name, &tmp);
    let settings = tmp.join("settings.json");
    let before = std::fs::read(&settings).ok();
    let tmp_text = tmp.to_str().expect("a UTF-8 temporary path");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mtplx-rs"));
    for key in REMOVED_ENV {
        command.env_remove(key);
    }
    let output = command
        .args(argv.iter().map(|arg| arg.replace("$TMP", tmp_text)))
        .current_dir(&tmp)
        .env("HOME", &tmp)
        .env("MTPLX_APP_SETTINGS_PATH", &settings)
        .env("MTPLX_MODEL_DIR", tmp.join("models"))
        .output()
        .expect("run mtplx-rs");
    let after = std::fs::read(&settings).ok();
    let scrub = |bytes: &[u8]| {
        String::from_utf8(bytes.to_vec())
            .expect("UTF-8 output")
            .replace(tmp_text, "$TMP")
    };
    Outcome {
        exit_code: output.status.code().expect("an exit code"),
        stdout: scrub(&output.stdout),
        stderr: scrub(&output.stderr),
        settings_after: after
            .filter(|after| Some(after) != before.as_ref())
            .map(|after| scrub(&after)),
    }
}

fn read_json(path: &Path) -> Value {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|item| item.as_str().expect("a string").to_owned())
        .collect()
}

#[test]
fn every_recorded_case_matches_python() {
    let fixtures = Path::new(FIXTURES);
    let index = read_json(&fixtures.join("index.json"));
    assert_eq!(index["python_package"], "mtplx (this checkout)");
    let cases = index["cases"].as_array().expect("the cases");
    assert!(cases.len() >= 40, "the index lists every recorded case");
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().expect("a name");
        let recorded = read_json(&fixtures.join(case["file"].as_str().expect("a file")));
        let argv = strings(&case["argv"]);
        assert_eq!(
            strings(&recorded["argv"]),
            argv,
            "{name}: the index and the case agree"
        );
        let expected = Outcome {
            exit_code: i32::try_from(recorded["exit_code"].as_i64().expect("an exit code"))
                .expect("a small exit code"),
            stdout: recorded["stdout"].as_str().expect("stdout").to_owned(),
            stderr: recorded["stderr"].as_str().expect("stderr").to_owned(),
            settings_after: recorded["settings_after"].as_str().map(str::to_owned),
        };
        let actual = run(case["setup"].as_str().expect("a setup"), &argv);
        if actual != expected {
            failures.push(format!(
                "case {name} ({argv:?})\n--- python\n{expected:#?}\n--- rust\n{actual:#?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n\n")
    );
}

/// Python writes `settings.json` through `tempfile.mkstemp`, so a file the
/// CLI creates is private to the user (0600), and a file that was there keeps
/// its mode.
#[test]
fn settings_writes_keep_python_file_modes() {
    let argv = ["models", "reorder", "--reset"].map(str::to_owned);
    let dir = tempfile::tempdir().expect("a temporary directory");
    let tmp = dir
        .path()
        .canonicalize()
        .expect("canonicalize the directory");
    let settings = tmp.join("settings.json");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mtplx-rs"));
    for key in REMOVED_ENV {
        command.env_remove(key);
    }
    command
        .args(&argv)
        .current_dir(&tmp)
        .env("HOME", &tmp)
        .env("MTPLX_APP_SETTINGS_PATH", &settings)
        .env("MTPLX_MODEL_DIR", tmp.join("models"));
    let mode = |path: &Path| {
        std::fs::metadata(path)
            .expect("the settings file")
            .permissions()
            .mode()
            & 0o777
    };
    assert!(command.status().expect("run mtplx-rs").success());
    assert_eq!(
        mode(&settings),
        0o600,
        "a new settings.json is the user's alone"
    );
    std::fs::set_permissions(&settings, std::fs::Permissions::from_mode(0o644)).expect("chmod 644");
    assert!(command.status().expect("run mtplx-rs").success());
    assert_eq!(
        mode(&settings),
        0o644,
        "an existing settings.json keeps its mode"
    );
    let leftovers: Vec<_> = std::fs::read_dir(&tmp)
        .expect("list the directory")
        .flatten()
        .map(|entry| entry.file_name())
        .filter(|name| name.to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "no temporary file is left: {leftovers:?}"
    );
}
