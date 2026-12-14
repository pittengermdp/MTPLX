//! Line-level TOML editing that keeps everything it does not own: a port of
//! `mtplx/toml_lines.py`, branch by branch, so a config file edited by
//! `mtplx-rs` is byte-identical to one edited by `mtplx`.
//!
//! A TOML writer would reformat the whole file and drop comments. These
//! helpers split a file into statements (a table header, a key whose value
//! may span lines, or a comment or blank line) so a caller replaces only its
//! own statements. Python indexes strings by code point, so the scanners here
//! walk `char`s, not bytes.
//!
//! This file also holds the few Python formatting helpers the config command
//! needs (`str.strip`, `repr` of a string or float), since the TOML writer is
//! the lowest layer that uses them.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write as _};
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// A value the editor can write: what Python's `render_value` renders
/// (strings, booleans, ints, floats and arrays of strings).
#[derive(Clone, Debug, PartialEq)]
pub enum TomlValue {
    Str(String),
    Bool(bool),
    Int(i64),
    Float(f64),
    StrList(Vec<String>),
}

/// Python's `Statement`: the table a statement sits in (`""` for the top
/// level), its key (`None` for headers, comments and blank lines), and its
/// lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub table: String,
    pub key: Option<String>,
    pub lines: Vec<String>,
}

/// Python's `str.isspace` for one character (Unicode white space plus the
/// four ASCII separators `\x1c` to `\x1f`).
fn py_isspace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

/// Python's `str.strip()`.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(py_isspace)
}

/// Python's `str.lstrip()`.
pub fn py_lstrip(text: &str) -> &str {
    text.trim_start_matches(py_isspace)
}

/// Python's `repr(float)`: the shortest digits that round-trip, as `1e-05`,
/// `1e+16`, `0.5` or `5.0`.
pub fn py_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.to_owned();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    // `{:e}` prints the shortest round-trip digits as `d.ddde<exp>`.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if !(-4..16).contains(&exponent) {
        let (first, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exp_sign = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{first}{fraction}e{exp_sign}{:02}", exponent.abs());
    }
    if exponent >= 0 {
        let point = usize::try_from(exponent).unwrap_or(0) + 1;
        let whole: String = if digits.len() >= point {
            digits[..point].to_owned()
        } else {
            format!("{digits}{}", "0".repeat(point - digits.len()))
        };
        let fraction = if digits.len() > point {
            &digits[point..]
        } else {
            "0"
        };
        return format!("{sign}{whole}.{fraction}");
    }
    let zeros = "0".repeat(usize::try_from(-exponent - 1).unwrap_or(0));
    format!("{sign}0.{zeros}{digits}")
}

/// Python's `repr(str)`: single quotes unless the text holds a `'` and no
/// `"`, with Python's escapes.
pub fn py_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if ch == quote => {
                out.push('\\');
                out.push(ch);
            }
            _ if ch == ' ' || (!ch.is_control() && !ch.is_whitespace()) => out.push(ch),
            _ => {
                let code = u32::from(ch);
                let _ = if code <= 0xff {
                    write!(out, "\\x{code:02x}")
                } else if code <= 0xffff {
                    write!(out, "\\u{code:04x}")
                } else {
                    write!(out, "\\U{code:08x}")
                };
            }
        }
    }
    out.push(quote);
    out
}

/// Python's `int(text, 16)` on a short slice: optional sign and `0x`, hex
/// digits with single underscores between them.
fn py_int_hex(text: &str) -> Option<i64> {
    let trimmed = py_strip(text);
    let (negative, unsigned) = match trimmed.as_bytes().first()? {
        b'-' => (true, &trimmed[1..]),
        b'+' => (false, &trimmed[1..]),
        _ => (false, trimmed),
    };
    let (prefixed, body) = match unsigned
        .strip_prefix("0x")
        .or_else(|| unsigned.strip_prefix("0X"))
    {
        Some(rest) => (true, rest),
        None => (false, unsigned),
    };
    let body = if prefixed {
        body.strip_prefix('_').unwrap_or(body)
    } else {
        body
    };
    if body.is_empty()
        || body.starts_with('_')
        || body.ends_with('_')
        || body.contains("__")
        || !body.chars().all(|ch| ch.is_ascii_hexdigit() || ch == '_')
    {
        return None;
    }
    let digits: String = body.chars().filter(|ch| *ch != '_').collect();
    let value = i64::from_str_radix(&digits, 16).ok()?;
    Some(if negative { -value } else { value })
}

/// Python's `chr(int(text, 16))`, or `None` where either step raises. A lone
/// surrogate (Python allows one in a string, Rust does not) becomes U+FFFD.
fn hex_char(text: &[char]) -> Option<char> {
    let slice: String = text.iter().collect();
    let code = u32::try_from(py_int_hex(&slice)?).ok()?;
    if code > 0x0010_ffff {
        return None;
    }
    Some(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER))
}

fn simple_escape(esc: char) -> Option<char> {
    match esc {
        '"' => Some('"'),
        '\\' => Some('\\'),
        'b' => Some('\u{8}'),
        'f' => Some('\u{c}'),
        'n' => Some('\n'),
        'r' => Some('\r'),
        't' => Some('\t'),
        _ => None,
    }
}

/// The rest of `chars` from `from`, left-stripped, if it starts with `=`:
/// the value text after it.
fn after_equals(chars: &[char], from: usize) -> Option<String> {
    let rest: String = chars.get(from..)?.iter().collect();
    py_lstrip(&rest).strip_prefix('=').map(str::to_owned)
}

/// A key in double quotes: Python's `"` branch of `_parse_key_value_line`.
fn parse_basic_quoted_key(chars: &[char]) -> Option<(String, String)> {
    let mut i = 1;
    let mut key = String::new();
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\\' && i + 1 < chars.len() {
            let esc = chars[i + 1];
            if let Some(mapped) = simple_escape(esc) {
                key.push(mapped);
                i += 2;
                continue;
            }
            if esc == 'u' && i + 6 <= chars.len() {
                key.push(hex_char(&chars[i + 2..i + 6])?);
                i += 6;
                continue;
            }
            if esc == 'U' && i + 10 <= chars.len() {
                key.push(hex_char(&chars[i + 2..i + 10])?);
                i += 10;
                continue;
            }
            return None;
        }
        if ch == '"' {
            return Some((key, after_equals(chars, i + 1)?));
        }
        key.push(ch);
        i += 1;
    }
    None
}

/// A key in single quotes: Python's `'` branch.
fn parse_literal_quoted_key(chars: &[char]) -> Option<(String, String)> {
    let end = chars.iter().skip(1).position(|ch| *ch == '\'')? + 1;
    let value = after_equals(chars, end + 1)?;
    Some((chars[1..end].iter().collect(), value))
}

/// Python's `_parse_key_value_line`: `key = value` on one line, bare or
/// quoted key, with the text after the `=`.
fn parse_key_value_line(stripped: &str) -> Option<(String, String)> {
    let chars: Vec<char> = stripped.chars().collect();
    match chars.first()? {
        '#' => None,
        '"' => parse_basic_quoted_key(&chars),
        '\'' => parse_literal_quoted_key(&chars),
        _ => {
            let (raw_key, raw_value) = stripped.split_once('=')?;
            let key = py_strip(raw_key);
            if key.is_empty() {
                return None;
            }
            Some((key.to_owned(), raw_value.to_owned()))
        }
    }
}

/// A multi-line string delimiter carried from one line to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quote {
    /// `"""`
    Basic,
    /// `'''`
    Literal,
}

fn starts_with_at(text: &[char], at: usize, pattern: &str) -> bool {
    pattern
        .chars()
        .enumerate()
        .all(|(offset, expected)| text.get(at + offset) == Some(&expected))
}

/// Python's `text.find(quote * 3, start)`.
fn find_triple(text: &[char], start: usize, delimiter: char) -> Option<usize> {
    (start..text.len()).find(|&at| {
        text[at] == delimiter
            && text.get(at + 1) == Some(&delimiter)
            && text.get(at + 2) == Some(&delimiter)
    })
}

/// Inside a `"""` string from `i`: the index after its closing delimiter, or
/// `None` while it is still open at the end of the text.
fn skip_multiline_basic(text: &[char], mut i: usize) -> Option<usize> {
    while i < text.len() {
        if text[i] == '\\' {
            i += if i + 1 < text.len() { 2 } else { 1 };
            continue;
        }
        if starts_with_at(text, i, "\"\"\"") {
            let mut j = i;
            while j < text.len() && text[j] == '"' {
                j += 1;
            }
            // Up to two content quotes may sit just before the closing three.
            return Some(i + (j - i).min(5));
        }
        i += 1;
    }
    None
}

/// Inside a `'''` string from `i`, as [`skip_multiline_basic`].
fn skip_multiline_literal(text: &[char], i: usize) -> Option<usize> {
    let end = find_triple(text, i, '\'')?;
    let mut j = end;
    while j < text.len() && text[j] == '\'' {
        j += 1;
    }
    Some(end + (j - end).min(5))
}

/// Python's `value_open_depth`: the bracket depth after `text`, outside
/// strings and comments, and the multi-line string delimiter still open.
fn value_open_depth(
    text: &[char],
    mut depth: i32,
    mut quote: Option<Quote>,
) -> (i32, Option<Quote>) {
    let mut i = 0;
    while i < text.len() {
        if let Some(open) = quote {
            let closed = match open {
                Quote::Basic => skip_multiline_basic(text, i),
                Quote::Literal => skip_multiline_literal(text, i),
            };
            match closed {
                Some(next) => {
                    i = next;
                    quote = None;
                    continue;
                }
                None => return (depth, quote),
            }
        }
        let ch = text[i];
        if starts_with_at(text, i, "\"\"\"") {
            quote = Some(Quote::Basic);
            i += 3;
            continue;
        }
        if starts_with_at(text, i, "'''") {
            quote = Some(Quote::Literal);
            i += 3;
            continue;
        }
        if ch == '"' {
            i += 1;
            while i < text.len() && text[i] != '"' {
                i += if text[i] == '\\' { 2 } else { 1 };
            }
            i += 1;
            continue;
        }
        if ch == '\'' {
            let end = (i + 1..text.len()).find(|&at| text[at] == '\'');
            i = end.map_or(text.len(), |at| at + 1);
            continue;
        }
        if ch == '#' {
            break;
        }
        if ch == '[' || ch == '{' {
            depth += 1;
        } else if ch == ']' || ch == '}' {
            depth -= 1;
        }
        i += 1;
    }
    (depth, quote)
}

/// Python's `header[start:-end]` on a string.
fn slice_chars(text: &str, start: usize, end: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < start + end {
        return String::new();
    }
    chars[start..chars.len() - end].iter().collect()
}

/// Python's `statements`: the text split into table headers, keys (a value
/// may span lines) and comment or blank lines.
pub fn statements(text: &str) -> Vec<Statement> {
    let mut out = Vec::new();
    let mut lines: Vec<&str> = text.split('\n').collect();
    if lines.last() == Some(&"") {
        lines.pop();
    }
    let mut table = String::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let stripped = py_strip(line);
        if stripped.starts_with('[') {
            let header = py_strip(stripped.split('#').next().unwrap_or(""));
            let inner = if header.starts_with("[[") {
                slice_chars(header, 2, 2)
            } else {
                slice_chars(header, 1, 1)
            };
            py_strip(&inner).clone_into(&mut table);
            out.push(Statement {
                table: table.clone(),
                key: None,
                lines: vec![line.to_owned()],
            });
            i += 1;
            continue;
        }
        let Some((key, raw_value)) = parse_key_value_line(stripped) else {
            out.push(Statement {
                table: table.clone(),
                key: None,
                lines: vec![line.to_owned()],
            });
            i += 1;
            continue;
        };
        let start = i;
        let mut block = vec![line.to_owned()];
        let raw: Vec<char> = raw_value.chars().collect();
        let (mut depth, mut quote) = value_open_depth(&raw, 0, None);
        while (depth > 0 || quote.is_some()) && i + 1 < lines.len() {
            i += 1;
            block.push(lines[i].to_owned());
            let next: Vec<char> = lines[i].chars().collect();
            (depth, quote) = value_open_depth(&next, depth, quote);
        }
        if depth > 0 || quote.is_some() {
            // An unterminated multi-line array or string at the end of the
            // file never absorbs the comments, keys or tables after it.
            i = start;
            block = vec![line.to_owned()];
        }
        out.push(Statement {
            table: table.clone(),
            key: Some(key),
            lines: block,
        });
        i += 1;
    }
    out
}

/// Python's `_render_toml_string`: a TOML basic string with `\uXXXX` for the
/// characters up to U+FFFF and `\UXXXXXXXX` above.
fn render_toml_string(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => {
                let code = u32::from(ch);
                if code < 0x20 || code == 0x7f || (0x7f..=0xffff).contains(&code) {
                    let _ = write!(out, "\\u{code:04x}");
                } else if code <= 0x7e {
                    out.push(ch);
                } else {
                    let _ = write!(out, "\\U{code:08x}");
                }
            }
        }
    }
    out.push('"');
    out
}

/// Python's `render_value`. A float that is not finite is unreachable from
/// the config command (it rejects them first); it renders as `json.dumps`
/// would, which no TOML parser accepts, so the caller's validation refuses it.
pub fn render_value(value: &TomlValue) -> String {
    match value {
        TomlValue::Bool(flag) => if *flag { "true" } else { "false" }.to_owned(),
        TomlValue::StrList(items) => {
            let rendered: Vec<String> = items.iter().map(|item| render_toml_string(item)).collect();
            format!("[{}]", rendered.join(", "))
        }
        TomlValue::Str(text) => render_toml_string(text),
        TomlValue::Int(number) => number.to_string(),
        TomlValue::Float(number) => {
            if number.is_nan() {
                "NaN".to_owned()
            } else if number.is_infinite() {
                if *number < 0.0 {
                    "-Infinity"
                } else {
                    "Infinity"
                }
                .to_owned()
            } else {
                py_float_repr(*number)
            }
        }
    }
}

/// Python's `set_top_level_values`: set top-level keys (a value of `None`
/// removes the key) and keep the rest. A key that exists is replaced where
/// it stands; duplicate top-level occurrences of an updated or removed key
/// are dropped; a new key goes after the last top-level line, before the
/// first table.
pub fn set_top_level_values(text: &str, updates: &[(String, Option<TomlValue>)]) -> String {
    // `dict(updates)`: a repeated key keeps its first position, last value.
    let mut pending: Vec<(String, Option<TomlValue>)> = Vec::new();
    for (key, value) in updates {
        match pending.iter_mut().find(|(name, _)| name == key) {
            Some(slot) => slot.1.clone_from(value),
            None => pending.push((key.clone(), value.clone())),
        }
    }
    let mut handled: BTreeSet<String> = BTreeSet::new();
    let mut out: Vec<String> = Vec::new();
    let mut first_table: Option<usize> = None;
    for statement in statements(text) {
        if statement.table.is_empty()
            && let Some(key) = &statement.key
        {
            if let Some(position) = pending.iter().position(|(name, _)| name == key) {
                let (_, value) = pending.remove(position);
                handled.insert(key.clone());
                if let Some(value) = value {
                    out.push(format!("{key} = {}", render_value(&value)));
                }
                continue;
            }
            if handled.contains(key) {
                continue;
            }
        }
        if first_table.is_none()
            && statement.key.is_none()
            && py_strip(&statement.lines[0]).starts_with('[')
        {
            first_table = Some(out.len());
        }
        out.extend(statement.lines);
    }
    let added: Vec<String> = pending
        .iter()
        .filter_map(|(key, value)| {
            value
                .as_ref()
                .map(|value| format!("{key} = {}", render_value(value)))
        })
        .collect();
    if !added.is_empty() {
        match first_table {
            None => out.extend(added),
            Some(mut insert_at) => {
                while insert_at > 0 && py_strip(&out[insert_at - 1]).is_empty() {
                    insert_at -= 1;
                }
                out.splice(insert_at..insert_at, added);
            }
        }
    }
    let mut joined = out.join("\n");
    if !out.is_empty() {
        joined.push('\n');
    }
    joined
}

/// A fresh, exclusively created file beside `target`, named as Python's
/// `NamedTemporaryFile(prefix=".<name>.", suffix=".tmp")` does, mode 0600.
fn create_sibling_temp(parent: &Path, name: &str) -> io::Result<(PathBuf, File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    let mut last_error = io::Error::other("no temporary file name was free");
    for _ in 0..100 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let mut seed = u64::try_from(nanos & u128::from(u64::MAX)).unwrap_or(0)
            ^ (u64::from(std::process::id()) << 32)
            ^ COUNTER
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut suffix = String::new();
        for _ in 0..8 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let index = usize::try_from(seed >> 33).unwrap_or(0) % ALPHABET.len();
            suffix.push(char::from(ALPHABET[index]));
        }
        let path = parent.join(format!(".{name}.{suffix}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => last_error = error,
            Err(error) => return Err(error),
        }
    }
    Err(last_error)
}

/// Python's `atomic_write_text`: write `text` to `path` through a
/// same-directory temporary file, then rename it over `path`. The file keeps
/// an existing file's permission bits; a new one is 0600.
///
/// # Errors
///
/// Any I/O error creating the directory, writing, syncing or renaming; the
/// temporary file is removed on failure.
pub fn atomic_write_text(path: &Path, text: &str) -> io::Result<()> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let existing_mode = fs::metadata(path)
        .ok()
        .map(|metadata| metadata.permissions().mode() & 0o777);
    let name = path
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let (temp_path, mut file) = create_sibling_temp(parent, &name)?;
    let written = (|| {
        file.write_all(text.as_bytes())?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        if let Some(mode) = existing_mode {
            // A failed chmod is ignored, as in Python.
            let _ = fs::set_permissions(&temp_path, fs::Permissions::from_mode(mode));
        }
        fs::rename(&temp_path, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(text: &str) -> String {
        text.to_owned()
    }

    fn set(text: &str, key: &str, value: Option<TomlValue>) -> String {
        set_top_level_values(text, &[(s(key), value)])
    }

    fn st(table: &str, key: Option<&str>, lines: &[&str]) -> Statement {
        Statement {
            table: s(table),
            key: key.map(str::to_owned),
            lines: lines.iter().map(|line| s(line)).collect(),
        }
    }

    #[test]
    fn float_repr_matches_python() {
        let cases: [(f64, &str); 14] = [
            (0.7, "0.7"),
            (5.0, "5.0"),
            (100.0, "100.0"),
            (1e-5, "1e-05"),
            (1e16, "1e+16"),
            (1.5e300, "1.5e+300"),
            (123_456_789_012_345.0, "123456789012345.0"),
            (1_234_567_890_123_456.0, "1234567890123456.0"),
            (0.0001, "0.0001"),
            (0.000_012_34, "1.234e-05"),
            (-2.5, "-2.5"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1e22, "1e+22"),
        ];
        for (value, expected) in cases {
            assert_eq!(py_float_repr(value), expected, "{value:e}");
        }
        assert_eq!(py_float_repr(f64::NAN), "nan");
        assert_eq!(py_float_repr(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn repr_str_picks_python_quotes_and_escapes() {
        assert_eq!(py_repr_str("64k"), "'64k'");
        assert_eq!(py_repr_str("it's"), "\"it's\"");
        assert_eq!(py_repr_str("it's \"x\""), "'it\\'s \"x\"'");
        assert_eq!(py_repr_str("a\\b\n\t"), "'a\\\\b\\n\\t'");
        assert_eq!(py_repr_str("\u{1}\u{a0}\u{e8}"), "'\\x01\\xa0\u{e8}'");
    }

    #[test]
    fn statements_split_headers_keys_comments_and_blanks() {
        let text = "# top\nmodel = \"a\"\n\n[t]\nk = 1 # c\n[[arr]]\nx = 2\n";
        assert_eq!(
            statements(text),
            vec![
                st("", None, &["# top"]),
                st("", Some("model"), &["model = \"a\""]),
                st("", None, &[""]),
                st("t", None, &["[t]"]),
                st("t", Some("k"), &["k = 1 # c"]),
                st("arr", None, &["[[arr]]"]),
                st("arr", Some("x"), &["x = 2"]),
            ]
        );
    }

    #[test]
    fn statements_without_a_trailing_newline_and_empty_text() {
        assert_eq!(statements("a = 1"), vec![st("", Some("a"), &["a = 1"])]);
        assert!(statements("").is_empty());
        assert_eq!(statements("\n"), vec![st("", None, &[""])]);
    }

    #[test]
    fn statements_header_edge_cases() {
        // A header's trailing comment is cut, an inner space trimmed, a bare `[` is empty.
        assert_eq!(statements("[ a.b ] # note")[0].table, "a.b");
        assert_eq!(statements("[[ x ]]")[0].table, "x");
        assert_eq!(statements("[")[0].table, "");
        assert_eq!(statements("[[")[0].table, "");
        assert_eq!(statements("[[a]")[0].table, "");
    }

    #[test]
    fn statements_join_multiline_arrays_and_strings() {
        let text =
            "a = [\n  \"x\", # c ]\n  \"y\",\n]\nb = \"\"\"\nl1\nl2\"\"\"\nc = '''\nz'''\nd = 1\n";
        let found = statements(text);
        let keys: Vec<_> = found.iter().map(|item| item.key.clone()).collect();
        assert_eq!(
            keys,
            vec![Some(s("a")), Some(s("b")), Some(s("c")), Some(s("d"))]
        );
        assert_eq!(found[0].lines.len(), 4);
        assert_eq!(found[1].lines.len(), 3);
        assert_eq!(found[2].lines.len(), 2);
    }

    #[test]
    fn statements_never_absorb_after_an_unterminated_value() {
        let text = "a = [\n# c\nb = 1\n[t]\n";
        let found = statements(text);
        assert_eq!(found[0], st("", Some("a"), &["a = ["]));
        assert_eq!(found[1], st("", None, &["# c"]));
        assert_eq!(found[2], st("", Some("b"), &["b = 1"]));
        assert_eq!(found[3], st("t", None, &["[t]"]));
        let text = "a = \"\"\"\nstill open\n";
        assert_eq!(statements(text)[0], st("", Some("a"), &["a = \"\"\""]));
    }

    #[test]
    fn statements_parse_quoted_keys() {
        let key = |text: &str| statements(text)[0].key.clone();
        assert_eq!(key("\"a b\" = 1"), Some(s("a b")));
        assert_eq!(key("\"a\\\"b\\n\" = 1"), Some(s("a\"b\n")));
        assert_eq!(key("\"\\u00e8\" = 1"), Some(s("\u{e8}")));
        assert_eq!(key("\"\\U0001f600\" = 1"), Some(s("\u{1f600}")));
        assert_eq!(key("'lit key' = 1"), Some(s("lit key")));
        assert_eq!(key("  spaced   =   2"), Some(s("spaced")));
        assert_eq!(key("\"a\"=1"), Some(s("a")));
        // Not keys: no `=`, an unterminated quote, a bad escape, a bad hex.
        assert_eq!(key("\"a\" 1"), None);
        assert_eq!(key("\"unterminated = 1"), None);
        assert_eq!(key("\"\\q\" = 1"), None);
        assert_eq!(key("\"\\u12\" = 1"), None);
        assert_eq!(key("\"\\uzzzz\" = 1"), None);
        assert_eq!(key("\"\\Uffffffff\" = 1"), None);
        assert_eq!(key("'open = 1"), None);
        assert_eq!(key("'a' 1"), None);
        assert_eq!(key("no equals here"), None);
        assert_eq!(key("= 1"), None);
        assert_eq!(key("# a = 1"), None);
        // Python's `int(.., 16)` takes a sign, `0x` and underscores.
        assert_eq!(key("\"\\u0x41\" = 1"), Some(s("A")));
        assert_eq!(key("\"\\u+041\" = 1"), Some(s("A")));
        assert_eq!(key("\"\\u-041\" = 1"), None);
        assert_eq!(key("\"\\u4_1_\" = 1"), None);
        // A trailing backslash is an ordinary character, then the string never closes.
        assert_eq!(key("\"a\\"), None);
    }

    #[test]
    fn value_open_depth_covers_strings_comments_and_delimiters() {
        let depth = |text: &str, start: i32, quote: Option<Quote>| {
            let chars: Vec<char> = text.chars().collect();
            value_open_depth(&chars, start, quote)
        };
        assert_eq!(depth("[1, [2], {a = 3}]", 0, None), (0, None));
        assert_eq!(depth("[ \"]\", ']' ]", 0, None), (0, None));
        assert_eq!(depth("[ # ] not counted", 0, None), (1, None));
        assert_eq!(depth("\"esc \\\" ] \" [", 0, None), (1, None));
        assert_eq!(depth("\"\"\"open [", 0, None), (0, Some(Quote::Basic)));
        assert_eq!(depth("'''open [", 0, None), (0, Some(Quote::Literal)));
        // Continuing a multiline string: closes with an escaped quote first.
        assert_eq!(
            depth("x \\\"\"\" y\"\"\" ]", 1, Some(Quote::Basic)),
            (0, None)
        );
        // Up to two content quotes before the closing three.
        assert_eq!(depth("a\"\"\"\" ]", 1, Some(Quote::Basic)), (0, None));
        assert_eq!(depth("a''''' ]", 1, Some(Quote::Literal)), (0, None));
        assert_eq!(
            depth("still open", 1, Some(Quote::Literal)),
            (1, Some(Quote::Literal))
        );
        assert_eq!(
            depth("ends with \\", 0, Some(Quote::Basic)),
            (0, Some(Quote::Basic))
        );
        assert_eq!(depth("'unterminated [", 0, None), (0, None));
        assert_eq!(depth("\"unterminated [", 0, None), (0, None));
    }

    #[test]
    fn render_strings_numbers_lists() {
        let text = |value: &str| render_value(&TomlValue::Str(s(value)));
        assert_eq!(text("plain"), "\"plain\"");
        assert_eq!(
            text("q\"b\\n\n\r\t\u{8}\u{c}"),
            "\"q\\\"b\\\\n\\n\\r\\t\\b\\f\""
        );
        assert_eq!(text("\u{1}\u{7f}"), "\"\\u0001\\u007f\"");
        assert_eq!(text("\u{e8}\u{ffff}"), "\"\\u00e8\\uffff\"");
        assert_eq!(text("\u{1f600}"), "\"\\U0001f600\"");
        assert_eq!(render_value(&TomlValue::Bool(true)), "true");
        assert_eq!(render_value(&TomlValue::Bool(false)), "false");
        assert_eq!(render_value(&TomlValue::Int(-7)), "-7");
        assert_eq!(render_value(&TomlValue::Float(0.25)), "0.25");
        assert_eq!(render_value(&TomlValue::Float(1e16)), "1e+16");
        assert_eq!(render_value(&TomlValue::Float(f64::NAN)), "NaN");
        assert_eq!(render_value(&TomlValue::Float(f64::INFINITY)), "Infinity");
        assert_eq!(
            render_value(&TomlValue::Float(f64::NEG_INFINITY)),
            "-Infinity"
        );
        assert_eq!(render_value(&TomlValue::StrList(vec![])), "[]");
        assert_eq!(
            render_value(&TomlValue::StrList(vec![s("a"), s("b\"")])),
            "[\"a\", \"b\\\"\"]"
        );
    }

    #[test]
    fn set_replaces_in_place_and_keeps_comments() {
        let text = "# c\nmodel = \"old\"  # trailing\nother = 1\n";
        assert_eq!(
            set(text, "model", Some(TomlValue::Str(s("new")))),
            "# c\nmodel = \"new\"\nother = 1\n"
        );
    }

    #[test]
    fn set_removes_a_key_with_none_and_its_continuation_lines() {
        let text = "a = [\n 1,\n]\nb = 2\n";
        assert_eq!(set(text, "a", None), "b = 2\n");
        // Removing the only key leaves empty text, with no newline.
        assert_eq!(set("a = 1\n", "a", None), "");
        // Removing a key that is absent changes nothing.
        assert_eq!(set("a = 1\n", "zz", None), "a = 1\n");
    }

    #[test]
    fn set_drops_duplicate_top_level_occurrences() {
        let text = "a = 1\nb = 2\na = 3\n[t]\na = 9\n";
        assert_eq!(
            set(text, "a", Some(TomlValue::Int(5))),
            "a = 5\nb = 2\n[t]\na = 9\n"
        );
        assert_eq!(set(text, "a", None), "b = 2\n[t]\na = 9\n");
    }

    #[test]
    fn set_leaves_table_keys_with_the_same_name_alone() {
        let text = "[t]\nmodel = \"in table\"\n";
        assert_eq!(
            set(text, "model", Some(TomlValue::Str(s("top")))),
            "model = \"top\"\n[t]\nmodel = \"in table\"\n"
        );
    }

    #[test]
    fn set_adds_a_new_key_after_the_last_top_level_line() {
        assert_eq!(set("", "a", Some(TomlValue::Int(1))), "a = 1\n");
        assert_eq!(
            set("# header\nb = 2\n", "a", Some(TomlValue::Int(1))),
            "# header\nb = 2\na = 1\n"
        );
    }

    #[test]
    fn set_adds_before_the_first_table_skipping_blank_lines() {
        let text = "a = 1\n\n\n[t]\nb = 2\n[u]\n";
        assert_eq!(
            set(text, "n", Some(TomlValue::Bool(true))),
            "a = 1\nn = true\n\n\n[t]\nb = 2\n[u]\n"
        );
        // A comment line above the table is not blank: the key goes below it.
        let text = "a = 1\n# about t\n[t]\n";
        assert_eq!(
            set(text, "n", Some(TomlValue::Int(2))),
            "a = 1\n# about t\nn = 2\n[t]\n"
        );
        // A table first: the key goes at the very top.
        assert_eq!(
            set("[t]\nb = 1\n", "n", Some(TomlValue::Int(2))),
            "n = 2\n[t]\nb = 1\n"
        );
    }

    #[test]
    fn set_ignores_a_none_for_a_key_that_is_not_there() {
        assert_eq!(set("[t]\nb = 1\n", "n", None), "[t]\nb = 1\n");
    }

    #[test]
    fn set_a_repeated_update_keeps_the_first_position_and_last_value() {
        let updates = [
            (s("a"), Some(TomlValue::Int(1))),
            (s("b"), Some(TomlValue::Int(2))),
            (s("a"), Some(TomlValue::Int(3))),
        ];
        assert_eq!(set_top_level_values("", &updates), "a = 3\nb = 2\n");
    }

    #[test]
    fn set_handles_several_updates_new_and_existing() {
        let updates = [
            (s("old"), Some(TomlValue::Int(9))),
            (s("new1"), Some(TomlValue::Str(s("x")))),
            (s("gone"), None),
            (s("new2"), Some(TomlValue::StrList(vec![s("y")]))),
        ];
        assert_eq!(
            set_top_level_values("old = 1\ngone = 2\n[t]\n", &updates),
            "old = 9\nnew1 = \"x\"\nnew2 = [\"y\"]\n[t]\n"
        );
    }

    #[test]
    fn set_keeps_crlf_text_lines_unchanged_apart_from_new_ones() {
        // Python reads files with universal newlines, so the caller converts; the
        // editor itself splits on `\n` only and keeps a `\r` it is handed.
        assert_eq!(
            set("a = 1\r\n", "b", Some(TomlValue::Int(2))),
            "a = 1\r\nb = 2\n"
        );
    }

    #[test]
    fn set_adds_a_header_comment_text_unchanged() {
        assert_eq!(
            set(
                "# MTPLX user configuration\n",
                "model",
                Some(TomlValue::Str(s("m")))
            ),
            "# MTPLX user configuration\nmodel = \"m\"\n"
        );
    }

    #[test]
    fn atomic_write_creates_directories_and_a_private_new_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let target = dir.path().join("nested/deeper/config.toml");
        atomic_write_text(&target, "a = 1\n").expect("write");
        assert_eq!(fs::read_to_string(&target).expect("read"), "a = 1\n");
        let mode = fs::metadata(&target).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let leftovers: Vec<_> = fs::read_dir(target.parent().expect("parent"))
            .expect("dir")
            .map(|entry| entry.expect("entry").file_name())
            .collect();
        assert_eq!(leftovers.len(), 1, "no temp file may remain: {leftovers:?}");
    }

    #[test]
    fn atomic_write_keeps_an_existing_files_mode_and_replaces_it() {
        let dir = tempfile::tempdir().expect("temp dir");
        let target = dir.path().join("config.toml");
        fs::write(&target, "old").expect("seed");
        fs::set_permissions(&target, fs::Permissions::from_mode(0o644)).expect("chmod");
        atomic_write_text(&target, "new").expect("write");
        assert_eq!(fs::read_to_string(&target).expect("read"), "new");
        let mode = fs::metadata(&target).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o644);
    }

    #[test]
    fn atomic_write_to_a_directory_fails_and_leaves_no_temp_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let target = dir.path().join("config.toml");
        fs::create_dir(&target).expect("dir in the way");
        fs::create_dir(target.join("child")).expect("non-empty");
        assert!(atomic_write_text(&target, "x").is_err());
        let names: Vec<_> = fs::read_dir(dir.path())
            .expect("dir")
            .map(|entry| entry.expect("entry").file_name())
            .collect();
        assert_eq!(names.len(), 1, "{names:?}");
    }
}
