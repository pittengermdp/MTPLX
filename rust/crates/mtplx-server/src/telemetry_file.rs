//! The local half of native telemetry: an atomic snapshot file a dashboard on
//! the same machine can read without making an HTTP request.
//!
//! The remote half is `GET /v1/mtplx/telemetry`, which serves the same
//! versioned frame from the same [`snapshot`](crate::info) builder.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::AppState;

/// Replace `path` with a fresh native snapshot every `every`, logging only
/// when the export's health changes.
///
/// This task runs until its Tokio runtime shuts down. Export failures never
/// stop the server or its HTTP routes.
pub async fn run(state: Arc<AppState>, path: PathBuf, every: Duration) {
    let every = if every >= Duration::from_millis(50) {
        every
    } else {
        Duration::from_millis(50)
    };
    let mut tick = tokio::time::interval(every);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut last_error: Option<String> = None;
    loop {
        tick.tick().await;
        let snapshot = crate::info::native_snapshot(&state);
        let target = path.clone();
        let result =
            tokio::task::spawn_blocking(move || mtplx_telemetry::write_file(&target, &snapshot))
                .await;
        let outcome = match result {
            Ok(result) => result.map_err(|error| error.to_string()),
            Err(error) => Err(format!("telemetry export task failed: {error}")),
        };
        match outcome {
            Ok(()) => {
                if let Some(previous) = last_error.take() {
                    tracing::info!(
                        path = %path.display(),
                        previous,
                        "native telemetry file export recovered"
                    );
                }
            }
            Err(error) => {
                if last_error.as_deref() != Some(error.as_str()) {
                    tracing::warn!(
                        path = %path.display(),
                        error = %error,
                        "native telemetry file export failed"
                    );
                }
                last_error = Some(error);
            }
        }
    }
}
