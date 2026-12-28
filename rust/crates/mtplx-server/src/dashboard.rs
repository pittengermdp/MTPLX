//! The live dashboard SPA, Python's `/dashboard` mount.
//!
//! The built bundle is vendored under `assets/dashboard` from the Python
//! package's `mtplx/dashboard/_static`. The graph is static: `/dashboard`
//! redirects to `/dashboard/`, which serves the index, and the two hashed
//! assets answer under `/dashboard/assets`.

use axum::extract::Path;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Redirect, Response};

const INDEX: &str = include_str!("../assets/dashboard/index.html");
const SCRIPT: &str = include_str!("../assets/dashboard/assets/index-Dwg2yK2E.js");
const STYLE: &str = include_str!("../assets/dashboard/assets/index-BtBFF4M2.css");

/// One bundle file: its body and content type.
fn asset(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        "assets/index-Dwg2yK2E.js" => Some((SCRIPT, "text/javascript; charset=utf-8")),
        "assets/index-BtBFF4M2.css" => Some((STYLE, "text/css; charset=utf-8")),
        _ => None,
    }
}

/// `GET /dashboard`: the directory mount's redirect to `/dashboard/`.
pub(crate) async fn root() -> Redirect {
    Redirect::temporary("/dashboard/")
}

/// `GET /dashboard/`: the SPA's index.
pub(crate) async fn page() -> Response {
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], INDEX).into_response()
}

/// `GET /dashboard/{*path}`: the bundle's hashed assets, or the index for
/// `/dashboard/index.html`.
pub(crate) async fn file(Path(path): Path<String>) -> Response {
    let path = path.trim_start_matches('/');
    if path.is_empty() || path == "index.html" {
        return page().await;
    }
    let Some((body, content_type)) = asset(path) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        body,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::asset;

    #[test]
    fn the_hashed_bundle_answers_with_its_media_types() {
        assert_eq!(
            asset("assets/index-Dwg2yK2E.js").map(|(_, kind)| kind),
            Some("text/javascript; charset=utf-8")
        );
        assert_eq!(
            asset("assets/index-BtBFF4M2.css").map(|(_, kind)| kind),
            Some("text/css; charset=utf-8")
        );
        assert!(asset("assets/missing.js").is_none());
        assert!(asset("../index.html").is_none());
    }
}
