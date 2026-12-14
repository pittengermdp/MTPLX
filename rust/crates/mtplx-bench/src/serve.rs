//! `mtplx bench serve` (`_cmd_bench_serve`): a smoke check of a running
//! server's surface, `GET /health` and `GET /metrics`, reported as Python
//! reports it.

use std::time::Duration;

use mtplx_api::request::truthy;
use serde_json::{Value, json};

use crate::compare::EXIT_STRICT_GATE;
use crate::http;

/// The report's `note`.
pub const NOTE: &str = "This smoke validates the server surface; full multi-turn generation remains the serving QA expansion point.";

/// The suite a report names when none is given.
pub const DEFAULT_SUITE: &str = "multiturn-flappy";

/// The report and the exit status: 0 when `/health` answered `ok`, else 5.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// What `bench serve` prints.
    pub report: Value,
    /// Its exit status.
    pub exit: u8,
}

/// `_cmd_bench_serve` against `url` (trailing slashes dropped).
///
/// # Errors
/// When the HTTP client or its runtime cannot start.
pub fn serve(url: &str, suite: Option<&str>, turns: i64) -> Result<Report, String> {
    let base = url.trim_end_matches('/');
    let client = http::client(Duration::from_secs(15))?;
    let (health, metrics) = http::runtime()?.block_on(async {
        let health = http::get_json(&client, &format!("{base}/health")).await;
        let metrics = http::get_json(&client, &format!("{base}/metrics")).await;
        (health, metrics)
    });
    let ok = health.get("ok").is_some_and(truthy);
    let report = json!({
        "suite": suite.filter(|name| !name.is_empty()).unwrap_or(DEFAULT_SUITE),
        "turns": turns,
        "health": health,
        "metrics": metrics,
        "required_cache_hit_ratio_turn_2_plus": 0.85,
        "note": NOTE,
    });
    Ok(Report {
        report,
        exit: if ok { 0 } else { EXIT_STRICT_GATE },
    })
}
