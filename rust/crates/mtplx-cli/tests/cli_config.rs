//! `mtplx-rs config`: replay the cases `rust/tools/contract/record_cli_config.py`
//! recorded from Python's `mtplx config` and compare stdout, stderr, the exit
//! code and the config file's bytes afterwards.
//!
//! Every case runs the built binary with `HOME` set to a fresh temp dir (the
//! real `~/.mtplx` is never read or written) and the config file inside it.

use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::Value;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cli/config");

struct Outcome {
    exit_code: i32,
    stdout: String,
    stderr: String,
    config_after: Option<String>,
}

fn run(dir: &Path, argv: &[String], extra_env: &[(&str, &str)]) -> Outcome {
    let tmp = dir.to_str().expect("utf-8 temp dir");
    let argv: Vec<String> = argv.iter().map(|arg| arg.replace("$TMP", tmp)).collect();
    let mut command = Command::new(env!("CARGO_BIN_EXE_mtplx-rs"));
    command
        .args(&argv)
        .env("HOME", tmp)
        .env("MTPLX_APP_SETTINGS_PATH", dir.join("settings.json"))
        .env("MTPLX_MODEL_DIR", dir.join("models"))
        .env_remove("MTPLX_CONFIG")
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env_remove("MTPLX_API_KEY")
        .env_remove("MTPLX_AUTH")
        .stdin(Stdio::null());
    for (name, value) in extra_env {
        command.env(name, value);
    }
    let output = command.output().expect("run mtplx-rs");
    let config = dir.join("config.toml");
    Outcome {
        exit_code: output.status.code().expect("exit code"),
        stdout: String::from_utf8(output.stdout)
            .expect("utf-8 stdout")
            .replace(tmp, "$TMP"),
        stderr: String::from_utf8(output.stderr)
            .expect("utf-8 stderr")
            .replace(tmp, "$TMP"),
        config_after: config
            .is_file()
            .then(|| fs::read_to_string(&config).expect("read config")),
    }
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|item| item.as_str().expect("string").to_owned())
        .collect()
}

/// Where Rust deliberately differs: the TOML parser's own words for what is
/// wrong with a malformed file. Python prints `tomllib`'s message
/// (`Invalid value (at line 1, column 9)`); Rust prints `toml_edit`'s, in the same
/// `<message> (at line L, column C)` shape. For these cases the stderr is
/// checked around that detail, and everything else is compared exactly.
fn detail_frame(name: &str) -> Option<(&'static str, &'static str)> {
    const SHOW: (&str, &str) = (
        "mtplx: ignoring $TMP/config.toml: ",
        "; fix or delete the file; `mtplx config show` prints the active config\n",
    );
    const EDIT: (&str, &str) = (
        "cannot safely edit malformed TOML in $TMP/config.toml: ",
        "; fix the file manually or run `mtplx config reset --yes`\n",
    );
    match name {
        "show_malformed" => Some(SHOW),
        "set_malformed"
        | "set_malformed_dry_run"
        | "unset_malformed"
        | "set_duplicate_key_refused" => Some(EDIT),
        _ => None,
    }
}

fn check_stderr(name: &str, got: &str, want: &str) {
    let Some((prefix, suffix)) = detail_frame(name) else {
        assert_eq!(got, want, "{name}: stderr");
        return;
    };
    assert!(
        want.starts_with(prefix) && want.ends_with(suffix),
        "{name}: fixture frame"
    );
    assert!(
        got.starts_with(prefix),
        "{name}: stderr starts with the frame: {got:?}"
    );
    assert!(
        got.ends_with(suffix),
        "{name}: stderr ends with the frame: {got:?}"
    );
    let detail = &got[prefix.len()..got.len() - suffix.len()];
    assert!(
        !detail.is_empty() && !detail.contains('\n'),
        "{name}: one-line detail: {detail:?}"
    );
    assert!(
        detail.contains("(at line "),
        "{name}: the detail names a position: {detail:?}"
    );
}

#[test]
fn every_recorded_case_matches_python() {
    let index: Value =
        serde_json::from_str(&fs::read_to_string(format!("{FIXTURES}/index.json")).expect("index"))
            .expect("index json");
    assert_eq!(index["python_package"], "mtplx (this checkout)");
    let cases = index["cases"].as_array().expect("cases");
    assert!(cases.len() >= 60, "{} cases", cases.len());
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let want: Value = serde_json::from_str(
            &fs::read_to_string(format!("{FIXTURES}/{name}.json")).expect("case fixture"),
        )
        .expect("case json");
        let dir = tempfile::tempdir().expect("temp dir");
        if let Some(before) = case["config_before"].as_str() {
            fs::write(
                dir.path().join(case["file"].as_str().expect("file")),
                before,
            )
            .expect("seed");
        }
        let argv = strings(&case["argv"]);
        assert_eq!(strings(&want["argv"]), argv, "{name}: argv");
        let got = run(dir.path(), &argv, &[]);
        assert_eq!(
            i64::from(got.exit_code),
            want["exit_code"].as_i64().expect("exit"),
            "{name}: exit code"
        );
        assert_eq!(
            got.stdout,
            want["stdout"].as_str().expect("stdout"),
            "{name}: stdout"
        );
        check_stderr(name, &got.stderr, want["stderr"].as_str().expect("stderr"));
        assert_eq!(
            got.config_after.as_deref(),
            want["config_after"].as_str(),
            "{name}: config file"
        );
        let leftovers: Vec<_> = fs::read_dir(dir.path())
            .expect("dir")
            .map(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .filter(|file| file != "config.toml")
            .collect();
        assert!(leftovers.is_empty(), "{name}: left {leftovers:?}");
    }
}

fn argv(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|part| (*part).to_owned()).collect()
}

#[test]
fn without_config_the_file_is_home_mtplx_config_toml_and_new_files_are_private() {
    let dir = tempfile::tempdir().expect("temp dir");
    let got = run(dir.path(), &argv(&["config", "set", "top_k", "7"]), &[]);
    assert_eq!(got.exit_code, 0, "{}", got.stderr);
    assert_eq!(got.stdout, "Set top_k = 7 in $TMP/.mtplx/config.toml\n");
    let file = dir.path().join(".mtplx/config.toml");
    assert_eq!(
        fs::read_to_string(&file).expect("written"),
        "# MTPLX user configuration\ntop_k = 7\n"
    );
    assert_eq!(
        fs::metadata(&file).expect("meta").permissions().mode() & 0o777,
        0o600
    );
    // MTPLX_CONFIG redirects it, and --config beats MTPLX_CONFIG.
    let other = dir.path().join("other.toml");
    let env_path = other.to_str().expect("utf-8");
    let got = run(
        dir.path(),
        &argv(&["config", "set", "top_k", "9"]),
        &[("MTPLX_CONFIG", env_path)],
    );
    assert_eq!(got.exit_code, 0, "{}", got.stderr);
    assert!(other.exists());
    let got = run(
        dir.path(),
        &argv(&[
            "config",
            "set",
            "top_k",
            "11",
            "--config",
            "$TMP/config.toml",
        ]),
        &[("MTPLX_CONFIG", env_path)],
    );
    assert_eq!(got.exit_code, 0, "{}", got.stderr);
    assert_eq!(
        fs::read_to_string(dir.path().join("config.toml")).expect("written"),
        "# MTPLX user configuration\ntop_k = 11\n"
    );
    assert_eq!(
        fs::read_to_string(&other).expect("written"),
        "# MTPLX user configuration\ntop_k = 9\n"
    );
}

#[test]
fn an_existing_files_mode_survives_an_edit() {
    let dir = tempfile::tempdir().expect("temp dir");
    let file = dir.path().join("config.toml");
    fs::write(&file, "model = \"a\"\n").expect("seed");
    fs::set_permissions(&file, fs::Permissions::from_mode(0o640)).expect("chmod");
    let got = run(
        dir.path(),
        &argv(&[
            "config",
            "set",
            "model",
            "b",
            "--config",
            "$TMP/config.toml",
        ]),
        &[],
    );
    assert_eq!(got.exit_code, 0, "{}", got.stderr);
    assert_eq!(fs::read_to_string(&file).expect("read"), "model = \"b\"\n");
    assert_eq!(
        fs::metadata(&file).expect("meta").permissions().mode() & 0o777,
        0o640
    );
}

#[test]
fn a_subcommand_is_required_and_a_value_may_be_negative() {
    let dir = tempfile::tempdir().expect("temp dir");
    let got = run(dir.path(), &argv(&["config"]), &[]);
    assert_eq!(got.exit_code, 2, "argparse and clap both exit 2");
    assert!(got.stdout.is_empty());
    // `-5` is a value, not an option (argparse reads it as a number too).
    let got = run(
        dir.path(),
        &argv(&[
            "config",
            "set",
            "temperature",
            "-5",
            "--config",
            "$TMP/config.toml",
        ]),
        &[],
    );
    assert_eq!(got.exit_code, 0, "{}", got.stderr);
    assert_eq!(got.stdout, "Set temperature = -5.0 in $TMP/config.toml\n");
}

#[test]
fn a_config_path_is_printed_as_pathlib_prints_it() {
    let dir = tempfile::tempdir().expect("temp dir");
    let got = run(
        dir.path(),
        &argv(&["config", "show", "--config", "$TMP//sub/./config.toml"]),
        &[],
    );
    assert_eq!(got.exit_code, 0, "{}", got.stderr);
    assert!(
        got.stdout
            .starts_with("path: $TMP/sub/config.toml\nexists: False\n"),
        "{}",
        got.stdout
    );
}

#[test]
fn a_directory_in_the_way_is_an_error_not_a_trace() {
    let dir = tempfile::tempdir().expect("temp dir");
    fs::create_dir(dir.path().join("config.toml")).expect("dir");
    let got = run(
        dir.path(),
        &argv(&["config", "reset", "--yes", "--config", "$TMP/config.toml"]),
        &[],
    );
    assert_eq!(got.exit_code, 1);
    assert!(got.stderr.contains("deleting"), "{}", got.stderr);
}
