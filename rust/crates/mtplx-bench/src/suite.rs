//! Prompt suites and benchmark records: `PROMPT_SUITES` and
//! `prompt_suite_path` of `mtplx/kpi/runtime_kpis.py`, and `PromptCase`,
//! `load_prompt_suite`, `BenchmarkRecord` and `write_jsonl` of
//! `mtplx/benchmarks/schema.py`. The packaged suites are built into the
//! binary from the Python package's own files, so a name resolves the same
//! from any directory.

use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};

use mtplx_api::request::py_repr;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use crate::{jsoncheck, pyjson, pytext};

/// `PROMPT_SUITES`: each suite name and its file, in Python's order.
pub const PROMPT_SUITES: [(&str, &str); 11] = [
    ("default", "default.jsonl"),
    ("long_code", "long_code.jsonl"),
    ("long-code", "long_code.jsonl"),
    ("cold-long-code-192", "long_code.jsonl"),
    ("long_code_uncapped", "long_code_uncapped.jsonl"),
    ("long-code-uncapped", "long_code_uncapped.jsonl"),
    ("python_modules_long", "python_modules_long.jsonl"),
    ("python-modules-long", "python_modules_long.jsonl"),
    ("flappy", "flappy.jsonl"),
    ("calibration_coding", "calibration_coding.jsonl"),
    ("calibration-coding", "calibration_coding.jsonl"),
];

/// The packaged suite files, as `mtplx/benchmarks/prompts/` ships them.
const PACKAGED: [(&str, &str); 6] = [
    (
        "default.jsonl",
        include_str!("../../../../mtplx/benchmarks/prompts/default.jsonl"),
    ),
    (
        "long_code.jsonl",
        include_str!("../../../../mtplx/benchmarks/prompts/long_code.jsonl"),
    ),
    (
        "long_code_uncapped.jsonl",
        include_str!("../../../../mtplx/benchmarks/prompts/long_code_uncapped.jsonl"),
    ),
    (
        "python_modules_long.jsonl",
        include_str!("../../../../mtplx/benchmarks/prompts/python_modules_long.jsonl"),
    ),
    (
        "flappy.jsonl",
        include_str!("../../../../mtplx/benchmarks/prompts/flappy.jsonl"),
    ),
    (
        "calibration_coding.jsonl",
        include_str!("../../../../mtplx/benchmarks/prompts/calibration_coding.jsonl"),
    ),
];

/// `PromptCase`'s fields; the first three are required.
const FIELDS: [&str; 6] = [
    "id",
    "category",
    "prompt",
    "max_tokens",
    "notes",
    "messages",
];

/// `DEFAULT_TEMPERATURE`, `DEFAULT_TOP_P` and `DEFAULT_TOP_K` of `mtplx.constants`.
pub const DEFAULT_TEMPERATURE: f64 = 0.6;
/// See [`DEFAULT_TEMPERATURE`].
pub const DEFAULT_TOP_P: f64 = 0.95;
/// See [`DEFAULT_TEMPERATURE`].
pub const DEFAULT_TOP_K: u64 = 20;

/// Where a suite's prompts come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SuiteSource {
    /// A suite built into the binary, by its file name.
    Packaged(&'static str),
    /// A `.jsonl` file given by path.
    File(PathBuf),
}

impl SuiteSource {
    /// The packaged file's name, or the path as given.
    #[must_use]
    pub fn display(&self) -> String {
        match self {
            Self::Packaged(file) => (*file).to_owned(),
            Self::File(path) => path.display().to_string(),
        }
    }

    /// `load_prompt_suite(path)`.
    ///
    /// # Errors
    /// When the file cannot be read, or a line is not a prompt case.
    pub fn load(&self) -> Result<Vec<PromptCase>, String> {
        match self {
            Self::Packaged(file) => {
                let text = PACKAGED
                    .iter()
                    .find(|(name, _)| name == file)
                    .map(|(_, text)| *text)
                    .ok_or_else(|| format!("no packaged prompt suite {file}"))?;
                parse_prompt_suite(text).map_err(|error| format!("{file}: {error}"))
            }
            Self::File(path) => {
                let text = fs::read_to_string(path)
                    .map_err(|error| format!("{}: {error}", path.display()))?;
                parse_prompt_suite(&text).map_err(|error| format!("{}: {error}", path.display()))
            }
        }
    }
}

/// `prompt_suite_path(suite)`: a packaged suite by name (`default` when
/// none is given), else an existing file as given.
///
/// # Errors
/// Python's message for a name that is neither.
pub fn prompt_suite_path(suite: Option<&str>) -> Result<SuiteSource, String> {
    let key = suite.filter(|name| !name.is_empty()).unwrap_or("default");
    if let Some((_, file)) = PROMPT_SUITES.iter().find(|(name, _)| *name == key) {
        return Ok(SuiteSource::Packaged(file));
    }
    let path = Path::new(key);
    if path.exists() {
        return Ok(SuiteSource::File(path.to_path_buf()));
    }
    let mut names: Vec<&str> = PROMPT_SUITES.iter().map(|(name, _)| *name).collect();
    names.sort_unstable();
    Err(format!(
        "unknown prompt suite {}: expected one of {}, or the path of a .jsonl file",
        py_repr(key),
        names.join(", ")
    ))
}

/// `PromptCase`: one prompt of a suite.
#[derive(Clone, Debug, PartialEq)]
pub struct PromptCase {
    pub id: String,
    pub category: String,
    pub prompt: String,
    /// 128 when the line leaves it out.
    pub max_tokens: u64,
    pub notes: String,
    /// Chat messages, when the case has them.
    pub messages: Option<Value>,
}

impl PromptCase {
    /// `prompt_sha256`: the hex SHA-256 of the prompt's UTF-8 bytes.
    #[must_use]
    pub fn prompt_sha256(&self) -> String {
        Sha256::digest(self.prompt.as_bytes()).iter().fold(
            String::with_capacity(64),
            |mut hex, byte| {
                // Writing into a `String` cannot fail.
                let _ = write!(hex, "{byte:02x}");
                hex
            },
        )
    }

    /// `PromptCase(**data)`: Python's checks of the keys (an unexpected key
    /// first, then the missing ones), and for the values the types the bench
    /// code relies on, which Python leaves unchecked.
    fn from_value(data: Value) -> Result<Self, String> {
        let Value::Object(map) = data else {
            return Err(format!(
                "TypeError: mtplx.benchmarks.schema.PromptCase() argument after ** must be a mapping, not {}",
                python_type(&data)
            ));
        };
        if let Some(key) = map.keys().find(|key| !FIELDS.contains(&key.as_str())) {
            return Err(format!(
                "TypeError: PromptCase.__init__() got an unexpected keyword argument {}",
                py_repr(key)
            ));
        }
        let missing: Vec<String> = FIELDS[..3]
            .iter()
            .filter(|field| !map.contains_key(**field))
            .map(|field| py_repr(field))
            .collect();
        if !missing.is_empty() {
            // Python's own wording: `'a'`, `'a' and 'b'`, `'a', 'b', and 'c'`.
            let (noun, names) = match missing.as_slice() {
                [one] => ("argument", one.clone()),
                [first, second] => ("arguments", format!("{first} and {second}")),
                _ => (
                    "arguments",
                    format!(
                        "{}, and {}",
                        missing[..missing.len() - 1].join(", "),
                        missing[missing.len() - 1]
                    ),
                ),
            };
            return Err(format!(
                "TypeError: PromptCase.__init__() missing {} required positional {noun}: {names}",
                missing.len()
            ));
        }
        Ok(Self {
            id: string_field(&map, "id")?,
            category: string_field(&map, "category")?,
            prompt: string_field(&map, "prompt")?,
            max_tokens: match map.get("max_tokens") {
                None => 128,
                Some(value) => value
                    .as_u64()
                    .ok_or_else(|| field_type_error("max_tokens", "a non-negative integer"))?,
            },
            notes: match map.get("notes") {
                None => String::new(),
                Some(_) => string_field(&map, "notes")?,
            },
            messages: match map.get("messages") {
                None | Some(Value::Null) => None,
                Some(value @ Value::Array(_)) => Some(value.clone()),
                Some(_) => return Err(field_type_error("messages", "a list or null")),
            },
        })
    }
}

fn string_field(map: &Map<String, Value>, key: &str) -> Result<String, String> {
    map.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| field_type_error(key, "a string"))
}

fn field_type_error(key: &str, expected: &str) -> String {
    format!("TypeError: PromptCase field {key} must be {expected}")
}

/// The name of a JSON value's Python type.
fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// A line of a suite that is not a prompt case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuiteError {
    /// The line's number, from 1.
    pub line: usize,
    /// What Python would raise: `JSONDecodeError: ...` or `TypeError: ...`.
    pub message: String,
}

impl fmt::Display for SuiteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

/// `load_prompt_suite` on a suite's text: every line stripped, blank lines
/// skipped, each other line one JSON object of a `PromptCase`.
///
/// # Errors
/// The first line that is not a prompt case.
pub fn parse_prompt_suite(text: &str) -> Result<Vec<PromptCase>, SuiteError> {
    // Python's text mode reads `\r\n` and `\r` as line ends too.
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut cases = Vec::new();
    for (index, raw) in text.split('\n').enumerate() {
        let line = pytext::strip(raw);
        if line.is_empty() {
            continue;
        }
        let fail = |message: String| SuiteError {
            line: index + 1,
            message,
        };
        let data: Value = match serde_json::from_str(line) {
            Ok(data) => data,
            Err(error) => {
                return Err(fail(match jsoncheck::check(line) {
                    Err(message) => format!("JSONDecodeError: {message}"),
                    // `NaN` and `Infinity` pass Python's parser, not serde's.
                    Ok(()) => format!("ValueError: {error}"),
                }));
            }
        };
        cases.push(PromptCase::from_value(data).map_err(fail)?);
    }
    Ok(cases)
}

/// `BenchmarkConfig`, the parts a record copies.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkConfig {
    pub backend: String,
    pub model_path: String,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u64,
    pub max_tokens: u64,
    pub speculative_depth: u64,
    pub adaptive: bool,
}

impl BenchmarkConfig {
    /// A config with Python's defaults for everything but the backend and model.
    #[must_use]
    pub fn new(backend: &str, model_path: &str) -> Self {
        Self {
            backend: backend.to_owned(),
            model_path: model_path.to_owned(),
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            max_tokens: 128,
            speculative_depth: 0,
            adaptive: false,
        }
    }
}

/// `BenchmarkRecord`: one prompt's run.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkRecord {
    pub prompt_id: String,
    pub category: String,
    pub prompt_sha256: String,
    pub backend: String,
    pub model_path: String,
    pub sampler: Value,
    pub max_tokens: u64,
    pub generated_tokens: u64,
    pub elapsed_s: f64,
    pub tok_s: Option<f64>,
    pub accepted_tokens: Option<u64>,
    pub acceptance_by_depth: Vec<f64>,
    pub verify_time_ms: Option<f64>,
    pub draft_time_ms: Option<f64>,
    pub peak_memory_bytes: Option<u64>,
    pub output: String,
    pub error: Option<String>,
}

impl BenchmarkRecord {
    /// `empty_record(case, config)`: nothing generated yet, the budget the
    /// smaller of the case's and the config's.
    #[must_use]
    pub fn empty(case: &PromptCase, config: &BenchmarkConfig) -> Self {
        Self {
            prompt_id: case.id.clone(),
            category: case.category.clone(),
            prompt_sha256: case.prompt_sha256(),
            backend: config.backend.clone(),
            model_path: config.model_path.clone(),
            sampler: json!({
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
                "speculative_depth": config.speculative_depth,
                "adaptive": config.adaptive,
            }),
            max_tokens: case.max_tokens.min(config.max_tokens),
            generated_tokens: 0,
            elapsed_s: 0.0,
            tok_s: None,
            accepted_tokens: None,
            acceptance_by_depth: Vec::new(),
            verify_time_ms: None,
            draft_time_ms: None,
            peak_memory_bytes: None,
            output: String::new(),
            error: None,
        }
    }

    /// `asdict(record)`, keys in field order.
    #[must_use]
    pub fn to_value(&self) -> Value {
        json!({
            "prompt_id": self.prompt_id,
            "category": self.category,
            "prompt_sha256": self.prompt_sha256,
            "backend": self.backend,
            "model_path": self.model_path,
            "sampler": self.sampler,
            "max_tokens": self.max_tokens,
            "generated_tokens": self.generated_tokens,
            "elapsed_s": self.elapsed_s,
            "tok_s": self.tok_s,
            "accepted_tokens": self.accepted_tokens,
            "acceptance_by_depth": self.acceptance_by_depth,
            "verify_time_ms": self.verify_time_ms,
            "draft_time_ms": self.draft_time_ms,
            "peak_memory_bytes": self.peak_memory_bytes,
            "output": self.output,
            "error": self.error,
        })
    }

    /// The record's line in `write_jsonl`: `json.dumps(asdict, sort_keys=True)`.
    #[must_use]
    pub fn jsonl_line(&self) -> String {
        pyjson::line_sorted(&self.to_value())
    }
}

/// `write_jsonl(path, records)`: the parent folders, then one sorted line
/// per record.
///
/// # Errors
/// When the folder or the file cannot be written.
pub fn write_jsonl(path: &Path, records: &[BenchmarkRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    let mut text = String::new();
    for record in records {
        text.push_str(&record.jsonl_line());
        text.push('\n');
    }
    fs::write(path, text).map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::{Value, json};

    use super::{
        BenchmarkConfig, BenchmarkRecord, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P,
        PROMPT_SUITES, SuiteSource, parse_prompt_suite, prompt_suite_path,
    };

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/python/suites.json"))
            .expect("suites fixture is JSON")
    }

    #[test]
    fn suite_names_and_packaged_cases_match_python() {
        let fixture = fixture();
        let names = fixture["suites"].as_object().expect("suites");
        assert_eq!(names.len(), PROMPT_SUITES.len());
        for (name, file) in PROMPT_SUITES {
            assert_eq!(names[name], file, "suite {name}");
            let source = prompt_suite_path(Some(name)).expect("a packaged suite");
            assert_eq!(source, SuiteSource::Packaged(file));
            let cases = source.load().expect("the packaged suite loads");
            let recorded = fixture["files"][file].as_array().expect("recorded cases");
            assert_eq!(cases.len(), recorded.len(), "{file}");
            for (case, expected) in cases.iter().zip(recorded) {
                let got = json!({
                    "id": case.id,
                    "category": case.category,
                    "prompt": case.prompt,
                    "max_tokens": case.max_tokens,
                    "notes": case.notes,
                    "messages": case.messages,
                    "prompt_sha256": case.prompt_sha256(),
                });
                assert_eq!(&got, expected, "{file}");
            }
        }
        assert_eq!(
            prompt_suite_path(None).expect("the default"),
            SuiteSource::Packaged("default.jsonl")
        );
    }

    #[test]
    fn unknown_suite_and_given_file_match_python() {
        let fixture = fixture();
        assert_eq!(
            prompt_suite_path(Some("no-such-suite")).unwrap_err(),
            fixture["unknown_suite_error"].as_str().unwrap()
        );
        assert_eq!(fixture["existing_file_resolves_as_given"], true);
        let path =
            std::env::temp_dir().join(format!("mtplx-bench-suite-{}.jsonl", std::process::id()));
        fs::write(
            &path,
            "{\"id\": \"a\", \"category\": \"c\", \"prompt\": \"p\"}\n",
        )
        .unwrap();
        let given = path.to_str().unwrap();
        let source = prompt_suite_path(Some(given)).expect("an existing file");
        assert_eq!(source.display(), given);
        assert_eq!(source.load().expect("it loads").len(), 1);
        let _ = fs::remove_file(&path);
    }

    /// The lines `record_suites` in `rust/tools/contract/bench/record.py` wrote.
    #[test]
    fn suite_file_errors_match_python() {
        let fixture = fixture();
        let lines = [
            (
                "unknown_key",
                r#"{"id": "a", "category": "c", "prompt": "p", "foo": 1}"#,
            ),
            ("missing_one", r#"{"id": "a", "category": "c"}"#),
            ("missing_two", r#"{"id": "a"}"#),
            ("missing_three", "{}"),
            ("not_json", r#"{"id": "#),
            (
                "blank_lines",
                "\n\n{\"id\": \"a\", \"category\": \"c\", \"prompt\": \"p\"}\n   \n",
            ),
            (
                "full",
                r#"{"id": "a", "category": "c", "prompt": "p", "max_tokens": 9, "notes": "n", "messages": [{"role": "user", "content": "hi"}]}"#,
            ),
        ];
        for (name, text) in lines {
            let expected = &fixture["bad_files"][name];
            match parse_prompt_suite(&format!("{text}\n")) {
                Ok(cases) => {
                    let got: Vec<Value> = cases
                        .iter()
                        .map(|case| {
                            json!({
                                "id": case.id,
                                "category": case.category,
                                "prompt": case.prompt,
                                "max_tokens": case.max_tokens,
                                "notes": case.notes,
                                "messages": case.messages,
                            })
                        })
                        .collect();
                    assert_eq!(Value::Array(got), expected["ok"], "{name}");
                }
                Err(error) => assert_eq!(error.message, expected["error"], "{name}"),
            }
        }
        assert_eq!(
            parse_prompt_suite("[1]").unwrap_err().message,
            "TypeError: mtplx.benchmarks.schema.PromptCase() argument after ** must be a mapping, not list"
        );
        assert_eq!(parse_prompt_suite("\n{").unwrap_err().line, 2);
    }

    #[test]
    fn records_match_python() {
        let fixture = fixture();
        assert_eq!(
            fixture["sampler_defaults"],
            json!({"temperature": DEFAULT_TEMPERATURE, "top_p": DEFAULT_TOP_P, "top_k": DEFAULT_TOP_K})
        );
        let case = prompt_suite_path(Some("default"))
            .and_then(|source| source.load())
            .expect("default suite")
            .remove(0);
        let config = BenchmarkConfig::new("mtplx-rs-http", "Qwen4-35B-A3B");
        let empty = BenchmarkRecord::empty(&case, &config);
        let mut filled = empty.clone();
        filled.generated_tokens = 128;
        filled.elapsed_s = 2.25;
        filled.tok_s = Some(56.888_888_888_888_886);
        filled.accepted_tokens = Some(90);
        filled.output = "def f():\n    return 'é'\n".to_owned();
        let lines = [empty.jsonl_line(), filled.jsonl_line()];
        assert_eq!(json!(lines), fixture["records"]);
    }
}
