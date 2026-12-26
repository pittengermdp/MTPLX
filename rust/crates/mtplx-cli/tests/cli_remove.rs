//! `mtplx-rs remove` and `mtplx-rs models delete|rm` against Python's
//! answers, recorded by `rust/tools/contract/record_cli_remove.py`.
//!
//! Each case builds the same setup the recorder built (tiny fake packs, a
//! folder `outside` that must never be touched, symlinks, the app's
//! `settings.json`) in a fresh temporary directory, runs the built `mtplx-rs`
//! there with the recorder's environment, writes that directory as `$TMP` and
//! compares the exit code, stdout, stderr, the `settings.json` the case left
//! behind and every path under the directory afterwards. Every case also
//! asserts that the sentinel file outside the model root survived.
//!
//! Where Rust differs from Python on purpose, a test below says so and checks
//! the Rust behaviour instead.

use std::io::Write as _;
use std::os::fd::{FromRawFd as _, OwnedFd};
use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::Value;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cli/remove");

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
/// The recorder's `SNAPSHOT`.
const SNAPSHOT: [(&str, &str); 4] = [
    ("config.json", "{\"model_type\": \"qwen3_5\"}\n"),
    (
        "model.safetensors.index.json",
        "{\"weight_map\": {\"lm_head.weight\": \"model.safetensors\"}}\n",
    ),
    ("model.safetensors", "weights\n"),
    ("tokenizer.json", "{}\n"),
];
const SHA_ROOT_HUB: &str = "1111111111111111111111111111111111111111";
const SENTINEL: &str = "must survive\n";
const SETTINGS: &str = concat!(
    r#"{"fan_mode": "max", "#,
    r#""hidden_models": ["Owner/Complete", "  owner--complete ", "mtplx-qwen36-27b-optimized-speed", "#,
    r#""Owner/Other", "keep/me", 7], "#,
    r#""someFutureKey": {"a": 1, "list": [1, 2.5, "x", null, true]}, "#,
    r#""model_order": ["Forge-Build", "owner--complete", "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed", "#,
    r#""keep/me"], "#,
    r#""onboarding_completed_at": 787654321.5, "label": "Café ☕", "port": 8091}"#,
    "\n"
);
const SETTINGS_UNRELATED: &str =
    "{\"hidden_models\": [\"keep/me\"], \"model_order\": [\"other/one\"], \"port\": 8091}\n";
const BAD_SETTINGS: &str = "[1, 2]\n";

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

fn link(target: &str, at: &Path) {
    std::os::unix::fs::symlink(target, at).expect("create the symlink");
}

/// The recorder's `setup_rm`.
fn setup_rm(tmp: &Path, settings: Option<&str>) {
    let models = tmp.join("models");
    write_pack(&models.join("Owner--Complete"), &COMPLETE);
    write_pack(&models.join("Owner--Other"), &COMPLETE);
    link(
        "../../outside/linked-pack",
        &models.join("Owner--Other").join("dir-link"),
    );
    link(
        "../../outside/sentinel.txt",
        &models.join("Owner--Other").join("file-link"),
    );
    write_pack(&models.join("Forge-Build"), &COMPLETE);
    write_pack(
        &models.join("Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed"),
        &COMPLETE,
    );
    write_pack(&models.join(".hidden-pack"), &COMPLETE[..1]);
    write(&models.join("notes.txt"), "not a pack\n");
    let repo = models.join("models--Owner--RootHub");
    write(&repo.join("refs").join("main"), SHA_ROOT_HUB);
    write_pack(&repo.join("snapshots").join(SHA_ROOT_HUB), &SNAPSHOT);
    link("../outside/linked-pack", &models.join("Linked"));
    link("../outside/not-there", &models.join("Dangling"));
    let outside = tmp.join("outside");
    write(&outside.join("sentinel.txt"), SENTINEL);
    write_pack(&outside.join("linked-pack"), &COMPLETE);
    write_pack(&tmp.join("extra").join("Owner--Complete"), &COMPLETE);
    write_pack(&tmp.join("extra").join("Other--Complete"), &COMPLETE);
    write_pack(&tmp.join("extra").join("Only--Extra"), &COMPLETE);
    if let Some(text) = settings {
        write(&tmp.join("settings.json"), text);
    }
}

/// A 5-bit build in a folder that has the name of the 6-bit catalog pack.
fn setup_misnamed(tmp: &Path, folder: &str) {
    setup_rm(tmp, Some(SETTINGS));
    let folder = tmp.join("models").join(folder);
    write_pack(&folder, &COMPLETE);
    write(
        &folder.join("config.json"),
        "{\"model_type\": \"qwen3_5\", \"quantization\": {\"bits\": 5}}\n",
    );
}

/// The recorder's setup functions, by name.
fn setup(name: &str, tmp: &Path) {
    match name {
        "rm" => setup_rm(tmp, Some(SETTINGS)),
        "nosettings" => setup_rm(tmp, None),
        "unrelated_settings" => setup_rm(tmp, Some(SETTINGS_UNRELATED)),
        "bad_settings" => setup_rm(tmp, Some(BAD_SETTINGS)),
        "misnamed" => setup_misnamed(tmp, "Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed-V2"),
        "misnamed_bare" => setup_misnamed(tmp, "Qwen3.5-4B-MTPLX-Optimized-Speed-V2"),
        other => panic!("no setup named {other}"),
    }
}

/// The recorder's `listing`: every path under `root`, relative and sorted, a
/// symlink as `path -> target` and never followed.
fn listing(root: &Path) -> Vec<String> {
    fn walk(root: &Path, directory: &Path, found: &mut Vec<String>) {
        let mut children: Vec<_> = std::fs::read_dir(directory)
            .expect("list the directory")
            .map(|entry| entry.expect("a directory entry").path())
            .collect();
        children.sort();
        for child in children {
            let relative = child
                .strip_prefix(root)
                .expect("under the root")
                .to_str()
                .expect("a UTF-8 path")
                .to_owned();
            let kind = std::fs::symlink_metadata(&child)
                .expect("stat the entry")
                .file_type();
            if kind.is_symlink() {
                let target = std::fs::read_link(&child).expect("read the link");
                found.push(format!("{relative} -> {}", target.display()));
            } else if kind.is_dir() {
                found.push(format!("{relative}/"));
                walk(root, &child, found);
            } else {
                found.push(relative);
            }
        }
    }
    let mut found = Vec::new();
    walk(root, root, &mut found);
    found.sort();
    found
}

/// What one run left.
#[derive(Debug, PartialEq)]
struct Outcome {
    exit_code: i32,
    stdout: String,
    stderr: String,
    settings_after: Option<String>,
    paths_after: Vec<String>,
}

/// A pseudo-terminal pair: the master end, and the slave end a child can read
/// as its terminal.
fn pty_pair() -> (std::fs::File, OwnedFd) {
    let (mut master, mut slave) = (-1, -1);
    // SAFETY: `openpty` stores two new descriptors in the integers it is given
    // (the other arguments may be null), and each is owned from here on.
    unsafe {
        assert_eq!(
            libc::openpty(
                &raw mut master,
                &raw mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            0,
            "openpty"
        );
        (
            std::fs::File::from(OwnedFd::from_raw_fd(master)),
            OwnedFd::from_raw_fd(slave),
        )
    }
}

/// Runs `mtplx-rs argv` in a fresh directory set up as `setup_name` names, as
/// the recorder ran Python: standard input is `/dev/null`, or, given `stdin`,
/// a pseudo-terminal that has been typed that text.
fn run(setup_name: &str, argv: &[String], stdin: Option<&str>) -> Outcome {
    let dir = tempfile::tempdir().expect("a temporary directory");
    // The canonical path: macOS's temporary directory sits behind /var, a
    // symlink, and the command prints resolved roots.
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
    command
        .args(argv.iter().map(|arg| arg.replace("$TMP", tmp_text)))
        .current_dir(&tmp)
        .env("HOME", &tmp)
        .env("MTPLX_APP_SETTINGS_PATH", &settings)
        .env("MTPLX_MODEL_DIR", tmp.join("models"));
    // The master end stays open until the child is done.
    let terminal = stdin.map(|text| {
        let (mut master, slave) = pty_pair();
        master
            .write_all(text.as_bytes())
            .expect("type into the terminal");
        command.stdin(Stdio::from(slave));
        master
    });
    if terminal.is_none() {
        command.stdin(Stdio::null());
    }
    let output = command.output().expect("run mtplx-rs");
    drop(terminal);
    let after = std::fs::read(&settings).ok();
    let scrub = |bytes: &[u8]| {
        String::from_utf8(bytes.to_vec())
            .expect("UTF-8 output")
            .replace(tmp_text, "$TMP")
    };
    let paths_after = listing(&tmp);
    assert_sentinel_survived(&tmp, &paths_after);
    Outcome {
        exit_code: output.status.code().expect("an exit code"),
        stdout: scrub(&output.stdout),
        stderr: scrub(&output.stderr),
        settings_after: after
            .filter(|after| Some(after) != before.as_ref())
            .map(|after| scrub(&after)),
        paths_after,
    }
}

/// Nothing outside the model roots may be touched, whatever the case.
fn assert_sentinel_survived(tmp: &Path, paths_after: &[String]) {
    assert_eq!(
        std::fs::read_to_string(tmp.join("outside").join("sentinel.txt")).ok(),
        Some(SENTINEL.to_owned()),
        "the sentinel file outside the model root survives"
    );
    assert!(
        paths_after
            .iter()
            .any(|path| path == "outside/linked-pack/config.json"),
        "the folder a link leads to survives"
    );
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
    assert!(cases.len() >= 80, "the index lists every recorded case");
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
        assert_eq!(
            recorded["stdin"], case["stdin"],
            "{name}: the index and the case agree on the typed text"
        );
        let expected = Outcome {
            exit_code: i32::try_from(recorded["exit_code"].as_i64().expect("an exit code"))
                .expect("a small exit code"),
            stdout: recorded["stdout"].as_str().expect("stdout").to_owned(),
            stderr: recorded["stderr"].as_str().expect("stderr").to_owned(),
            settings_after: recorded["settings_after"].as_str().map(str::to_owned),
            paths_after: strings(&recorded["paths_after"]),
        };
        let actual = run(
            case["setup"].as_str().expect("a setup"),
            &argv,
            case["stdin"].as_str(),
        );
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

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|arg| (*arg).to_owned()).collect()
}

/// A pack that is a link goes, and only the link: the folder it points at and
/// the sentinel file beside it stay, and so do the links inside a removed
/// pack (`run` asserts the sentinel and the linked folder every time).
#[test]
fn removing_a_link_never_follows_it() {
    let linked = run("rm", &args(&["remove", "Linked", "--yes", "--json"]), None);
    assert_eq!(linked.exit_code, 0, "{linked:?}");
    assert!(
        !linked
            .paths_after
            .iter()
            .any(|p| p.starts_with("models/Linked"))
    );
    assert!(
        linked
            .paths_after
            .iter()
            .any(|p| p == "outside/linked-pack/model.safetensors"),
        "the files behind the link are still there"
    );
    let pack = run(
        "rm",
        &args(&["remove", "Owner/Other", "--yes", "--json"]),
        None,
    );
    assert_eq!(pack.exit_code, 0, "{pack:?}");
    assert!(
        !pack
            .paths_after
            .iter()
            .any(|p| p.starts_with("models/Owner--Other")),
        "the pack with the outward links is gone"
    );
    assert!(
        pack.paths_after
            .iter()
            .any(|p| p == "outside/linked-pack/model.safetensors"),
        "its link did not take the folder behind it"
    );
}

/// Python reads a missing line at the prompt (end of input on a terminal) as
/// an `EOFError` traceback; `mtplx-rs` takes it as "no": nothing is removed
/// and the exit code is the same 1.
#[test]
fn end_of_input_at_the_prompt_removes_nothing() {
    // The terminal has been typed Ctrl-D (end of input) and no line.
    let outcome = run("rm", &args(&["remove", "Owner/Complete"]), Some("\u{4}"));
    assert_eq!(outcome.exit_code, 1, "{outcome:?}");
    assert!(
        outcome
            .stdout
            .ends_with("Delete this cached model? [y/N] aborted: nothing was removed\n"),
        "{outcome:?}"
    );
    assert!(
        outcome
            .paths_after
            .iter()
            .any(|p| p == "models/Owner--Complete/config.json"),
        "the pack is still there"
    );
}

/// The removal never leaves a temporary settings file behind.
#[test]
fn settings_cleanup_leaves_no_temporary_file() {
    let outcome = run(
        "rm",
        &args(&["remove", "Owner/Complete", "-y", "--json"]),
        None,
    );
    assert_eq!(outcome.exit_code, 0, "{outcome:?}");
    let leftovers: Vec<_> = outcome
        .paths_after
        .iter()
        .filter(|path| {
            Path::new(path)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("tmp"))
        })
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}
