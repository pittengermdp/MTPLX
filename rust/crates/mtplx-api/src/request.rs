//! What the chat route does to a request before it encodes the prompt.

use serde_json::{Map, Value};

use crate::ApiError;

/// A copy of `value` with every object's keys in sorted order, at any depth;
/// arrays keep their order. Python's `json.loads(json.dumps(v, sort_keys=True))`:
/// both sort by code point, which is the byte order of UTF-8 keys.
#[must_use]
pub fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut keys: Vec<&String> = object.keys().collect();
            keys.sort();
            let sorted: Map<String, Value> = keys
                .into_iter()
                .map(|key| (key.clone(), sort_keys(&object[key])))
                .collect();
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

/// `_tool_spec_name`: `function.name` when `function` is an object, else
/// `name`; its text, stripped, when not empty.
fn tool_spec_name(tool: &Map<String, Value>) -> Option<String> {
    let name = match tool.get("function") {
        Some(Value::Object(function)) => function.get("name"),
        _ => tool.get("name"),
    };
    let text = match name? {
        Value::Null => return None,
        Value::String(text) => text.trim().to_owned(),
        other => other.to_string().trim().to_owned(),
    };
    (!text.is_empty()).then_some(text)
}

/// `_normalize_tool_specs` (`openai.py:12844`): each tool must be an object
/// with a function name, and comes back with its keys sorted at every depth,
/// so the rendered tool section does not depend on a client's key order. The
/// chat route encodes the prompt from these, not from the request's tools.
///
/// # Errors
///
/// A 400 naming the first tool that is not an object or has no name.
pub fn normalize_tool_specs(tools: &[Value]) -> Result<Vec<Value>, ApiError> {
    tools
        .iter()
        .enumerate()
        .map(|(index, tool)| {
            let Value::Object(object) = tool else {
                return Err(ApiError::bad_request(format!(
                    "tools[{index}] must be an object"
                )));
            };
            if tool_spec_name(object).is_none() {
                return Err(ApiError::bad_request(format!(
                    "tools[{index}] must include a function name"
                )));
            }
            Ok(sort_keys(tool))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{normalize_tool_specs, sort_keys};

    #[test]
    fn keys_sort_at_every_depth_and_arrays_keep_their_order() {
        let tool = json!({
            "type": "function",
            "function": {
                "parameters": {"type": "object", "required": ["b", "a"],
                               "properties": {"z": {"type": "string"}, "a": {"enum": ["y", "x"]}}},
                "name": "f",
            },
        });
        let sorted = sort_keys(&tool);
        assert_eq!(
            serde_json::to_string(&sorted).unwrap(),
            r#"{"function":{"name":"f","parameters":{"properties":{"a":{"enum":["y","x"]},"z":{"type":"string"}},"required":["b","a"],"type":"object"}},"type":"function"}"#
        );
    }

    #[test]
    fn tools_need_an_object_and_a_name() {
        let error = normalize_tool_specs(&[json!({"type": "function"}), json!(1)]).unwrap_err();
        assert_eq!(error.message, "tools[0] must include a function name");
        let error = normalize_tool_specs(&[json!({"name": " f "}), json!("x")]).unwrap_err();
        assert_eq!(error.message, "tools[1] must be an object");
        let blank = normalize_tool_specs(&[json!({"function": {"name": "  "}})]).unwrap_err();
        assert_eq!(blank.message, "tools[0] must include a function name");
        assert_eq!(
            normalize_tool_specs(&[json!({"name": "g", "type": "custom"})]).unwrap(),
            vec![json!({"name": "g", "type": "custom"})]
        );
    }
}
