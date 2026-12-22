//! The pack's Jinja chat template, rendered byte-for-byte as transformers does.
//!
//! Python reaches a template through `tokenizer.apply_chat_template`, which
//! compiles it in transformers' own environment
//! (`transformers/utils/chat_template_utils.py::_compile_jinja_template`):
//! `ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
//! extensions=[AssistantTracker, jinja2.ext.loopcontrols])`, a `tojson` filter
//! overridden to `json.dumps(x, ensure_ascii=False, sort_keys=False)`, and
//! `raise_exception` / `strftime_now` globals. MTPLX calls it from
//! `mtplx/chat_encoding.py:330` and `mtplx/server/openai.py:17643`.
//!
//! Three of those choices are not Jinja's defaults and each changes prompt
//! bytes, so this module rebuilds them rather than trusting the engine's:
//! `trim_blocks`/`lstrip_blocks`, `tojson`, and `trim`. Where a construct cannot
//! be reproduced exactly the template is refused, never approximated.

use std::path::Path;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Serde, Value as MJValue};
use minijinja::{Environment, Error as JinjaError, ErrorKind};
use serde_json::{Map, Value};

use crate::markers::ControlMarkers;
use crate::pyjson::PythonFormatter;
use crate::{Error, Result};

/// The template file a pack ships beside its weights.
const TEMPLATE_FILE: &str = "chat_template.jinja";

/// Constructs transformers supports that this engine cannot reproduce byte for
/// byte. Each is refused at load with the reason, so a pack never silently gets
/// a prompt that differs from the one Python would have built.
const UNSUPPORTED: [(&str, &str); 5] = [
    (
        "{% generation",
        "the {% generation %} tag (assistant-token masking)",
    ),
    ("{% include", "the {% include %} tag"),
    ("{% extends", "the {% extends %} tag"),
    ("{% import", "the {% import %} tag"),
    ("{% from", "the {% from %} tag"),
];

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    /// Compile `source`, refusing anything this engine cannot match.
    ///
    /// # Errors
    ///
    /// Fails when the template uses a construct listed in `UNSUPPORTED`, calls
    /// `tojson` with keyword arguments, uses the `strftime_now` global, or does
    /// not parse.
    pub fn from_source(source: String) -> Result<Self> {
        if let Some((needle, what)) = UNSUPPORTED
            .iter()
            .find(|(needle, _)| source.contains(needle))
        {
            return Err(Error::Template(format!(
                "uses {what}, which this engine cannot reproduce byte for byte: {needle}"
            )));
        }
        // transformers' tojson takes ensure_ascii/indent/separators/sort_keys.
        // The no-argument form is the one every shipped template uses; anything
        // else would silently ignore the caller's options.
        if source.contains("strftime_now(") {
            return Err(Error::Template(
                "uses the strftime_now global, whose output depends on the clock".to_owned(),
            ));
        }
        let calls_tojson_with_args = source
            .match_indices("tojson")
            .any(|(at, _)| source[at + "tojson".len()..].trim_start().starts_with('('));
        if calls_tojson_with_args {
            return Err(Error::Template(
                "calls tojson with arguments, which this engine does not implement".to_owned(),
            ));
        }
        let mut env = Environment::new();
        // transformers sets both, and every shipped template relies on it: a
        // block tag's trailing newline must not reach the prompt.
        let mut syntax = SyntaxConfig::builder();
        syntax.trim_blocks(true).lstrip_blocks(true);
        env.set_syntax(
            syntax
                .build()
                .map_err(|e| Error::Template(format!("bad syntax config: {e}")))?,
        );
        // Python string methods (`content.startswith`, line 93 of the Qwen3.8
        // template) are not Jinja semantics; contrib supplies CPython's.
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_filter("trim", trim);
        env.add_function("raise_exception", raise_exception);
        env.add_template_owned(TEMPLATE_FILE.to_owned(), source)
            .map_err(|e| Error::Template(render_error(&e)))?;
        Ok(Self { env })
    }

    /// The template at `pack`/`chat_template.jinja`, when the pack ships one.
    ///
    /// This is `_state_has_own_jinja_chat_template`: only a non-empty template at
    /// the pack **root** selects the Jinja path. A Qwen4 pack keeps its template
    /// under `tokenizer-compat/`, which deliberately does not count, so those
    /// packs stay on the clean-room encoder.
    ///
    /// # Errors
    ///
    /// Fails when the file exists but cannot be read or compiled.
    pub fn for_pack(pack: &Path) -> Result<Option<Self>> {
        let path = pack.join(TEMPLATE_FILE);
        let Ok(meta) = path.metadata() else {
            return Ok(None);
        };
        if !meta.is_file() || meta.len() == 0 {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_source(text).map(Some)
    }

    /// Render `context`, which holds `messages`, `tools` and the request's
    /// template keywords exactly as transformers passes them.
    ///
    /// # Errors
    ///
    /// Fails when the template raises, which is also how a template rejects an
    /// unsupported conversation (no messages, no user query, a misplaced system
    /// message).
    pub fn render(&self, context: &Map<String, Value>) -> Result<String> {
        let template = self
            .env
            .get_template(TEMPLATE_FILE)
            .map_err(|e| Error::Template(render_error(&e)))?;
        template
            .render(Serde(context))
            .map_err(|e| Error::Template(render_error(&e)))
    }

    /// `render`, after refusing any request whose text spells a reserved control
    /// marker.
    ///
    /// A Jinja template flattens the conversation into one string and tokenizes that
    /// once, so unlike [`ChatEncoder`](crate::ChatEncoder)'s clean-room path it
    /// cannot stop caller text from becoming a real chat marker after the fact.
    /// Refusing beforehand is what makes the path safe to serve: a request that
    /// carries no marker renders byte-identical to Python, and one that does fails
    /// with the marker and its location instead of reaching the model as a forged
    /// turn. See `docs/chat-template-encoder-selection.md`.
    ///
    /// # Errors
    ///
    /// [`Error::Request`] when the context carries a marker, otherwise as
    /// [`ChatTemplate::render`].
    pub fn render_guarded(
        &self,
        context: &Map<String, Value>,
        markers: &ControlMarkers,
    ) -> Result<String> {
        markers.ensure_absent(context)?;
        self.render(context)
    }
}

/// `json.dumps(x, ensure_ascii=False, sort_keys=False)`, transformers' override.
///
/// Jinja's own `tojson` sorts keys and escapes `<`, `>`, `&` and `'`, which is
/// why the tool schemas in a prompt would not match Python's without this.
fn tojson(value: &MJValue) -> std::result::Result<String, JinjaError> {
    let mut out = Vec::new();
    {
        let mut serializer = serde_json::Serializer::with_formatter(&mut out, PythonFormatter);
        serde::Serialize::serialize(value, &mut serializer)
            .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?;
    }
    String::from_utf8(out).map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))
}

/// Jinja's `trim`, which is Python's `str.strip()`.
///
/// `CPython` counts the information separators U+1C..U+1F as whitespace, which
/// `char::is_whitespace` does not, so a prompt built from padded content would
/// differ by those bytes.
fn trim(value: &str) -> String {
    strip(value)
}

/// Python's `str.strip()` for the whitespace set `CPython` uses.
pub(crate) fn strip(text: &str) -> String {
    let python_space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    text.trim_start_matches(python_space)
        .trim_end_matches(python_space)
        .to_owned()
}

/// The `raise_exception` global: transformers turns it into a `TemplateError`
/// whose message is the argument alone.
fn raise_exception(message: String) -> std::result::Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, message))
}

/// The caller-visible text of a render failure.
///
/// `detail()` is the message a template passed to `raise_exception`; without it
/// only the engine's own wording, which differs from Python's, is available.
fn render_error(error: &JinjaError) -> String {
    error
        .detail()
        .map_or_else(|| error.to_string(), str::to_owned)
}
