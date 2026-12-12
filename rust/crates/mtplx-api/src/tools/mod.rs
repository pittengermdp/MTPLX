//! The tool-call parser: Python's bridge parser (`omlx_bridge/tool_calling.py`).
//!
//! [`parse_tool_calls`] reads the `<tool_call>` blocks of a Qwen generation
//! (JSON, bare `name(args)`, `<function=..>`, `<invoke ..>` and Poolside
//! payloads) into `OpenAI` tool calls; [`extract_with_thinking`] falls back to
//! the reasoning text when the content holds no call. Exact mode only:
//! arguments keep the model's order and values.

pub mod decode;
mod qwen;

pub use decode::{decode_escaped_tool_text, decode_parameter_value};

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use crate::chat::ToolCall;
use crate::request::truthy;

static THINK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<think>.*?</think>").expect("a fixed pattern compiles"));

/// A request's tools, as the parser consults them.
#[derive(Debug, Clone, Default)]
pub struct ToolSpecs {
    tools: Vec<Value>,
    names: Vec<String>,
}

impl ToolSpecs {
    /// The specs of a request's `tools` array (`{"type": "function",
    /// "function": {...}}` items, or bare `{"name": ..}` ones).
    #[must_use]
    pub fn new(tools: &[Value]) -> Self {
        let names = tools
            .iter()
            .filter_map(|tool| {
                let function = tool.get("function").filter(|f| f.is_object());
                let name = match function {
                    Some(function) => function.get("name"),
                    None => tool.get("name"),
                };
                name.filter(|n| truthy(n))
                    .map(|n| n.as_str().map_or_else(|| n.to_string(), str::to_owned))
            })
            .collect();
        Self {
            tools: tools.to_vec(),
            names,
        }
    }

    /// No tools were declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// A declared tool is named `name` (`_allowed_tool_names`).
    #[must_use]
    pub fn knows(&self, name: &str) -> bool {
        self.names.iter().any(|known| known == name)
    }

    /// `_tool_parameter_schema`: the schema of `parameter` in the first tool
    /// named `tool`.
    #[must_use]
    pub fn parameter_schema(&self, tool: &str, parameter: &str) -> Option<&Map<String, Value>> {
        let function = self.tools.iter().find_map(|t| {
            let function = t.get("function")?.as_object()?;
            let name = function.get("name").filter(|n| truthy(n));
            let name = name.map_or_else(String::new, |n| {
                n.as_str().map_or_else(|| n.to_string(), str::to_owned)
            });
            (name == tool).then_some(function)
        })?;
        function
            .get("parameters")?
            .get("properties")?
            .get(parameter)?
            .as_object()
    }
}

/// How a parse came out: Python's `status` with its `malformed_reason`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtractStatus {
    /// The text holds no tool-call markup (`no_tool`).
    NoTool,
    /// Calls were parsed (`parsed`).
    Parsed,
    /// Markup was there but no call parsed; the text stays content
    /// (`malformed_as_content`).
    Malformed(String),
}

/// A parse's result (`ToolCallExtraction`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extraction {
    /// The text left for `content` (`cleaned_text`).
    pub content: String,
    /// The calls, in order.
    pub calls: Vec<ToolCall>,
    /// How it came out.
    pub status: ExtractStatus,
    /// Which parser read the calls (`parser_source`): `none` or `qwen_xml`.
    pub source: &'static str,
}

/// `_filter_known_tools` with the unknown-name pass-through of
/// `parse_tool_calls`: calls of declared tools, or every call when none is
/// declared or none of them names one.
fn filter_known(calls: Vec<ToolCall>, tools: &ToolSpecs) -> Vec<ToolCall> {
    if tools.is_empty() {
        return calls;
    }
    let known: Vec<ToolCall> = calls
        .iter()
        .filter(|c| tools.knows(&c.name))
        .cloned()
        .collect();
    if known.is_empty() { calls } else { known }
}

/// `parse_tool_calls`: the `<tool_call>` blocks of `text`, its `<think>`
/// blocks removed first.
#[must_use]
pub fn parse_tool_calls(text: &str, tools: &ToolSpecs) -> Extraction {
    let cleaned = THINK.replace_all(text, "").into_owned();
    if !cleaned.contains("<tool_call") {
        return Extraction {
            content: cleaned,
            calls: Vec::new(),
            status: ExtractStatus::NoTool,
            source: "none",
        };
    }
    let (content, calls, reason) = qwen::parse_blocks(&cleaned, tools);
    let calls = filter_known(calls, tools);
    if calls.is_empty() {
        let reason = reason.unwrap_or_else(|| "unclosed or invalid tool_call markup".to_owned());
        return Extraction {
            content: cleaned,
            calls,
            status: ExtractStatus::Malformed(reason),
            source: "qwen_xml",
        };
    }
    Extraction {
        content,
        calls,
        status: ExtractStatus::Parsed,
        source: "qwen_xml",
    }
}

/// `extract_tool_calls_with_thinking`: the calls of `content`, else those
/// of `thinking` when the content is blank. The content is always the
/// content parse's.
#[must_use]
pub fn extract_with_thinking(thinking: &str, content: &str, tools: &ToolSpecs) -> Extraction {
    let mut result = parse_tool_calls(content, tools);
    if result.calls.is_empty() && !thinking.is_empty() {
        let thought = parse_tool_calls(thinking, tools);
        if !thought.calls.is_empty() && content.trim().is_empty() {
            result.calls = thought.calls;
            result.status = thought.status;
            result.source = thought.source;
        } else if matches!(thought.status, ExtractStatus::Malformed(_))
            && result.status == ExtractStatus::NoTool
        {
            result.status = thought.status;
            result.source = thought.source;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use serde_json::{Value, json};

    use super::{ExtractStatus, ToolSpecs, extract_with_thinking, parse_tool_calls};

    fn specs(tools: &Value) -> ToolSpecs {
        ToolSpecs::new(tools.as_array().map_or(&[][..], Vec::as_slice))
    }

    fn named(name: &str) -> ToolSpecs {
        specs(&json!([{"type": "function", "function": {"name": name}}]))
    }

    fn args(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    fn edit_file_tools() -> ToolSpecs {
        specs(&json!([{"type": "function", "function": {
            "name": "edit_file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "edits": {"type": "array", "items": {"type": "object", "properties": {
                    "search": {"type": "string"}, "replace": {"type": "string"}},
                    "required": ["search", "replace"]}}},
                "required": ["path", "edits"]}}}]))
    }

    fn whitespace_tools() -> ToolSpecs {
        specs(&json!([
            {"type": "function", "function": {"name": "write", "parameters": {"type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"]}}},
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object",
                "properties": {"path": {"type": "string"}, "offset": {"type": "integer"},
                "limit": {"type": "integer"}, "raw": {"type": "boolean"}}, "required": ["path"]}}},
        ]))
    }

    /// What the model writes, in the template's own layout.
    fn call(name: &str, params: &[(&str, &str)]) -> String {
        let mut body = String::new();
        for (k, v) in params {
            let _ = write!(body, "<parameter={k}>\n{v}\n</parameter>\n");
        }
        format!("<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
    }

    #[test]
    fn json_payloads_parse_and_ids_are_eight_hex() {
        // test_omlx_tool_parser_tries_qwen_xml_and_normalizes_arguments
        let got = parse_tool_calls(
            r#"<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>"#,
            &named("add"),
        );
        assert_eq!(
            (got.status, got.source),
            (ExtractStatus::Parsed, "qwen_xml")
        );
        assert_eq!(args(&got.calls[0].arguments), json!({"a": 1, "b": 2}));
        let id = &got.calls[0].id;
        assert!(id.starts_with("call_") && id.len() == 13, "{id}");
    }

    #[test]
    fn drifted_json_shapes_parse() {
        // test_omlx_tool_parser_accepts_opencode_drifted_json_shapes
        for sample in [
            r#"<tool_call>{"tool":"read","args":{"filePath":"src/game/Game.ts"}}</tool_call>"#,
            r#"<tool_call>{"function":{"name":"read","arguments":{"filePath":"src/game/Game.ts"}}}</tool_call>"#,
            r#"<tool_call>[{"name":"read","parameters":{"filePath":"src/game/Game.ts"}}]</tool_call>"#,
            r#"<tool_call>read({"filePath":"src/game/Game.ts"})</tool_call>"#,
        ] {
            let got = parse_tool_calls(sample, &named("read"));
            assert_eq!(got.status, ExtractStatus::Parsed, "{sample}");
            assert_eq!(got.calls[0].name, "read");
            assert_eq!(
                args(&got.calls[0].arguments),
                json!({"filePath": "src/game/Game.ts"})
            );
        }
    }

    #[test]
    fn function_shapes_parse_in_the_models_order() {
        // test_omlx_tool_parser_accepts_name_attribute_function_shape
        let got = parse_tool_calls(
            r#"<tool_call><function name="read"><parameter name="filePath">src/game/Game.ts</parameter></function></tool_call>"#,
            &named("read"),
        );
        assert_eq!(
            args(&got.calls[0].arguments),
            json!({"filePath": "src/game/Game.ts"})
        );
        // test_omlx_tool_parser_read_argument_order, exact="1"
        let got = parse_tool_calls(
            "<tool_call>\n<function=read>\n<parameter=limit>\n100\n</parameter>\n\
             <parameter=filePath>\nsrc/game/Game.ts\n</parameter>\n</function>\n</tool_call>",
            &named("read"),
        );
        assert!(
            got.calls[0]
                .arguments
                .starts_with(r#"{"limit":100,"filePath":"src/game/Game.ts""#)
        );
    }

    #[test]
    fn malformed_markup_stays_content() {
        // test_omlx_tool_parser_malformed_markup_remains_content
        let text = "<tool_call>not json</tool_call>";
        let got = parse_tool_calls(text, &named("add"));
        assert_eq!(
            got.status,
            ExtractStatus::Malformed("unrecognized <tool_call> payload".into())
        );
        assert!(got.calls.is_empty());
        assert_eq!(got.content, text);
    }

    #[test]
    fn function_bodies_are_never_fabricated() {
        // test_omlx_tool_parser_json_body_in_function_envelope
        let nested = json!({"path": "config.py", "edits": [{"search": "a = 1", "replace": "a = {\"b\": 2}"}]});
        let got = parse_tool_calls(
            &format!("<tool_call>\n<function=edit_file>\n{nested}\n</function>\n</tool_call>"),
            &edit_file_tools(),
        );
        assert_eq!(args(&got.calls[0].arguments), nested);
        // test_omlx_tool_parser_never_fabricates_empty_arguments
        let got = parse_tool_calls(
            "<tool_call>\n<function=edit_file>\nnot a payload at all\n</function>\n</tool_call>",
            &edit_file_tools(),
        );
        assert!(got.calls.is_empty());
        assert!(
            matches!(&got.status, ExtractStatus::Malformed(why) if why.contains("unwrapped parameter text"))
        );
        // test_omlx_tool_parser_delivers_partial_arguments_faithfully
        let got = parse_tool_calls(
            "<tool_call>\n<function=edit_file>\n<parameter=path>\nconfig.py\n</parameter>\n</function>\n</tool_call>",
            &edit_file_tools(),
        );
        assert_eq!(args(&got.calls[0].arguments), json!({"path": "config.py"}));
        // test_omlx_tool_parser_empty_body_no_arg_tool_still_parses
        let got = parse_tool_calls(
            "<tool_call>\n<function=list_files>\n</function>\n</tool_call>",
            &named("list_files"),
        );
        assert_eq!(got.calls[0].arguments, "{}");
    }

    #[test]
    fn poolside_pairs() {
        // test_omlx_tool_parser_accepts_poolside_arg_pairs
        let got = parse_tool_calls(
            "I'll list the files.<tool_call>list_files<arg_key>path</arg_key><arg_value>src</arg_value></tool_call>",
            &named("list_files"),
        );
        assert_eq!(args(&got.calls[0].arguments), json!({"path": "src"}));
        assert_eq!(got.content, "I'll list the files.");
        // test_omlx_tool_parser_poolside_residue_stays_content
        let got = parse_tool_calls(
            "<tool_call>foo<arg_key>k</arg_key><arg_value>v</arg_value>garbage</tool_call>",
            &named("foo"),
        );
        assert!(got.calls.is_empty());
        assert!(matches!(got.status, ExtractStatus::Malformed(_)));
        // test_omlx_tool_parser_passes_unknown_tool_name_through
        let got = parse_tool_calls(
            "<tool_call>task_progress<arg_key>steps</arg_key><arg_value>plan</arg_value></tool_call>",
            &named("list_files"),
        );
        assert_eq!(got.calls[0].name, "task_progress");
    }

    #[test]
    fn written_files_keep_their_exact_text() {
        // test_tool_argument_whitespace.py: test_bridge_keeps_a_written_file_exactly
        for content in [
            "class X:\n    pass\n",
            "x = 1\n\n",
            "  x = 1  ",
            "\n\nstarts with a blank line\n",
            "<p>a &lt;b&gt; &amp; c</p>\n",
            "{\n  \"name\": \"x\"\n}\n",
            "42\n",
            "true",
            "no newline at all",
            "\n",
            " ",
        ] {
            let got = extract_with_thinking(
                "",
                &call("write", &[("path", "a.py"), ("content", content)]),
                &whitespace_tools(),
            );
            assert_eq!(
                args(&got.calls[0].arguments),
                json!({"path": "a.py", "content": content}),
                "{content:?}"
            );
        }
        // test_bridge_still_reads_typed_values_as_json
        let got = extract_with_thinking(
            "",
            &call(
                "read",
                &[
                    ("path", "a.py"),
                    ("offset", "147"),
                    ("limit", " 50 "),
                    ("raw", "true"),
                ],
            ),
            &whitespace_tools(),
        );
        assert_eq!(
            args(&got.calls[0].arguments),
            json!({"path": "a.py", "offset": 147, "limit": 50, "raw": true})
        );
        // test_bridge_without_a_schema_keeps_text_and_reads_json
        let got = extract_with_thinking(
            "",
            &call("anything", &[("text", "keep me\n"), ("n", "3")]),
            &ToolSpecs::default(),
        );
        assert_eq!(
            args(&got.calls[0].arguments),
            json!({"text": "keep me\n", "n": 3})
        );
        // test_bridge_keeps_the_models_argument_order
        let got = extract_with_thinking(
            "",
            &call(
                "read",
                &[("limit", "50"), ("offset", "147"), ("path", "a.py")],
            ),
            &whitespace_tools(),
        );
        assert_eq!(
            got.calls[0].arguments,
            r#"{"limit":50,"offset":147,"path":"a.py"}"#
        );
    }

    #[test]
    fn content_around_calls_and_thinking() {
        let block = |v: &str| {
            format!(
                "<tool_call>\n<function=read>\n<parameter=path>\n{v}\n</parameter>\n</function>\n</tool_call>"
            )
        };
        // Measured on Python's parse_tool_calls.
        let got = parse_tool_calls(
            &format!("one\n{}\ntwo\n{}\nthree", block("a"), block("b")),
            &ToolSpecs::default(),
        );
        assert_eq!(got.content, "one\n\ntwo\n\nthree");
        let paths: Vec<Value> = got.calls.iter().map(|c| args(&c.arguments)).collect();
        assert_eq!(paths, [json!({"path": "a"}), json!({"path": "b"})]);
        let got = parse_tool_calls(
            "<think>plan</think>I'll check the weather.",
            &ToolSpecs::default(),
        );
        assert_eq!(
            (got.content.as_str(), got.status),
            ("I'll check the weather.", ExtractStatus::NoTool)
        );
        let got = extract_with_thinking(&block("a"), "", &ToolSpecs::default());
        assert_eq!(
            (got.status, got.source),
            (ExtractStatus::Parsed, "qwen_xml")
        );
        assert_eq!(args(&got.calls[0].arguments), json!({"path": "a"}));
    }
}
