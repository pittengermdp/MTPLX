//! FastAPI's generated documentation routes.
//!
//! The vendored files are the live Python server's `/openapi.json`, `/docs`
//! and `/redoc` responses. The spec names routes the Rust port has not
//! implemented yet (the AIME benchmarks); the files are kept identical so a
//! client sees the same API description it sees after switching servers.

use axum::http::header;
use axum::response::{IntoResponse, Response};

const OPENAPI: &str = include_str!("../assets/docs/openapi.json");
const DOCS: &str = include_str!("../assets/docs/docs.html");
const REDOC: &str = include_str!("../assets/docs/redoc.html");
const OAUTH2_REDIRECT: &str = include_str!("../assets/docs/oauth2-redirect.html");

/// `GET /openapi.json`: the live service's OpenAPI document.
pub(crate) async fn openapi() -> Response {
    ([(header::CONTENT_TYPE, "application/json")], OPENAPI).into_response()
}

/// `GET /docs`: FastAPI's Swagger UI page.
pub(crate) async fn docs() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], DOCS).into_response()
}

/// `GET /docs/oauth2-redirect`: the Swagger UI OAuth2 redirect page.
pub(crate) async fn oauth2_redirect() -> Response {
    (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        OAUTH2_REDIRECT,
    )
        .into_response()
}

/// `GET /redoc`: FastAPI's ReDoc page.
pub(crate) async fn redoc() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], REDOC).into_response()
}

#[cfg(test)]
mod tests {
    use super::OPENAPI;

    #[test]
    fn the_vendored_openapi_document_parses_with_the_live_title() {
        let document: serde_json::Value =
            serde_json::from_str(OPENAPI).expect("the live OpenAPI document parses");
        assert_eq!(document["info"]["title"], "MTPLX OpenAI-compatible server");
        assert!(document["paths"].get("/v1/mtplx/settings").is_some());
        assert!(
            document["paths"]
                .get("/v1/mtplx/benchmarks/aime/start")
                .is_some()
        );
    }
}
