//! Python's error body: `_openai_error_content` (`openai.py:11240`).
//!
//! Every route answers errors in the `OpenAI` shape, `/v1/messages` included:
//! `{"error": {"message", "type", "code", "param"[, "detail"]}}`. The type
//! follows the status (`_openai_error_type`); the code is the exception's
//! (`"HTTPException"` for a plain `HTTPException`, `"request_validation_error"`
//! for a body that does not validate), unless a structured detail names one.

use serde_json::{Map, Value, json};

/// The code Python's `HTTPException` handler reports: the class name.
pub const HTTP_EXCEPTION: &str = "HTTPException";

/// An error response.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    /// The HTTP status.
    pub status: u16,
    /// `error.message`.
    pub message: String,
    /// `error.type`; `None` for the type the status implies.
    pub kind: Option<String>,
    /// `error.code`.
    pub code: Option<String>,
    /// `error.param`.
    pub param: Option<String>,
    /// `error.detail`: a structured detail (`restart_required`, ...). Boxed:
    /// errors travel in `Result`s, and few carry one.
    pub detail: Option<Box<Map<String, Value>>>,
}

impl ApiError {
    /// An error with `status` and `message`, coded as Python's
    /// `HTTPException` handler codes it.
    #[must_use]
    pub fn http(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            kind: None,
            code: Some(HTTP_EXCEPTION.to_owned()),
            param: None,
            detail: None,
        }
    }

    /// A 400 coded as an `HTTPException`.
    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::http(400, message)
    }

    /// A 422 for a body that does not validate, with the dotted location of
    /// the first problem (`body.messages`), as the validation handler reports it.
    #[must_use]
    pub fn validation(message: impl Into<String>, param: Option<String>) -> Self {
        Self {
            status: 422,
            message: message.into(),
            kind: None,
            code: Some("request_validation_error".to_owned()),
            param,
            detail: None,
        }
    }

    /// A 500 for a failure inside the server.
    #[must_use]
    pub fn server(message: impl Into<String>) -> Self {
        Self::http(500, message)
    }

    /// The same error with `code`.
    #[must_use]
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    /// The same error with `type`.
    #[must_use]
    pub fn with_kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = Some(kind.into());
        self
    }

    /// The same error with a structured `detail`.
    #[must_use]
    pub fn with_detail(mut self, detail: Map<String, Value>) -> Self {
        self.detail = Some(Box::new(detail));
        self
    }

    /// `error.type`.
    #[must_use]
    pub fn kind(&self) -> &str {
        self.kind
            .as_deref()
            .unwrap_or_else(|| error_type(self.status))
    }

    /// The inner `error` object.
    #[must_use]
    pub fn error_object(&self) -> Value {
        let mut error = json!({
            "message": self.message,
            "type": self.kind(),
            "code": self.code.clone().unwrap_or_else(|| self.status.to_string()),
            "param": self.param,
        });
        if let Some(detail) = &self.detail {
            error["detail"] = Value::Object((**detail).clone());
        }
        error
    }

    /// The response body, `{"error": {...}}`.
    #[must_use]
    pub fn body(&self) -> Value {
        json!({ "error": self.error_object() })
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.status, self.message)
    }
}

impl std::error::Error for ApiError {}

/// `_openai_error_type`: the error type a status implies.
#[must_use]
pub const fn error_type(status: u16) -> &'static str {
    match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        409 => "conflict_error",
        400..=499 => "invalid_request_error",
        _ => "server_error",
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{ApiError, error_type};

    #[test]
    fn types_follow_the_status() {
        assert_eq!(error_type(401), "authentication_error");
        assert_eq!(error_type(403), "permission_error");
        assert_eq!(error_type(404), "not_found_error");
        assert_eq!(error_type(409), "conflict_error");
        assert_eq!(error_type(422), "invalid_request_error");
        assert_eq!(error_type(499), "invalid_request_error");
        assert_eq!(error_type(500), "server_error");
        assert_eq!(error_type(507), "server_error");
    }

    #[test]
    fn bodies_carry_python_keys() {
        assert_eq!(
            ApiError::bad_request("messages must not be empty").body(),
            json!({"error": {
                "message": "messages must not be empty",
                "type": "invalid_request_error",
                "code": "HTTPException",
                "param": null,
            }})
        );
        assert_eq!(
            ApiError::validation("Field required", Some("body.messages".into())).body(),
            json!({"error": {
                "message": "Field required",
                "type": "invalid_request_error",
                "code": "request_validation_error",
                "param": "body.messages",
            }})
        );
        let mut detail = serde_json::Map::new();
        detail.insert("error".into(), json!("restart_required"));
        let error = ApiError::bad_request("restart").with_detail(detail);
        assert_eq!(error.body()["error"]["detail"]["error"], "restart_required");
    }

    #[test]
    fn errors_stay_small_enough_for_results() {
        // clippy's `result_large_err` limit, which every `Result<_, ApiError>` meets.
        assert!(std::mem::size_of::<ApiError>() <= 128);
    }
}
