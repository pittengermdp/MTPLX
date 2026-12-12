//! Number and state formatting the views share.

use serde_json::Value;

/// `value[key]` as a number.
pub fn number(value: &Value, key: &str) -> Option<f64> {
    value.get(key).and_then(Value::as_f64)
}

/// `value` with `digits` decimals and `unit`, or a dash.
pub fn fixed(value: Option<f64>, digits: usize, unit: &str) -> String {
    value.map_or_else(|| "–".to_owned(), |v| format!("{v:.digits$}{unit}"))
}

/// Bytes as GiB.
pub fn gib(bytes: Option<f64>) -> String {
    fixed(bytes.map(|b| b / 1_073_741_824.0), 2, " GiB")
}

/// Seconds as `1h 02m 03s`.
pub fn duration(seconds: f64) -> String {
    let whole = format!("{seconds:.0}").parse::<u64>().unwrap_or(0);
    format!(
        "{}h {:02}m {:02}s",
        whole / 3600,
        whole / 60 % 60,
        whole % 60
    )
}

/// The engine state a `/health` body reports: `ready`, `busy`, `loading`,
/// `failed`, `stopped` or `waiting`.
pub fn engine_state(health: &Value) -> &'static str {
    match health.pointer("/engine/state").and_then(Value::as_str) {
        Some("ready") => "ready",
        Some("busy") => "busy",
        Some("loading") => "loading",
        Some("failed") => "failed",
        Some("stopped") => "stopped",
        _ => "waiting",
    }
}

/// An SVG polyline's points for `values`, scaled into `width` × `height`.
pub fn sparkline(values: &[f64], width: f64, height: f64) -> String {
    if values.len() < 2 {
        return String::new();
    }
    let max = values.iter().copied().fold(f64::MIN, f64::max).max(1e-9);
    let steps = f64::from(u32::try_from(values.len() - 1).unwrap_or(u32::MAX));
    values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let x = f64::from(u32::try_from(i).unwrap_or(u32::MAX)) / steps * width;
            let y = height - v / max * (height - 2.0) - 1.0;
            format!("{x:.1},{y:.1}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{duration, engine_state, fixed, sparkline};

    #[test]
    fn formats() {
        assert_eq!(fixed(Some(1.234), 1, " s"), "1.2 s");
        assert_eq!(fixed(None, 1, " s"), "–");
        assert_eq!(duration(3723.4), "1h 02m 03s");
        assert_eq!(engine_state(&json!({"engine": {"state": "busy"}})), "busy");
        assert_eq!(sparkline(&[0.0, 2.0], 10.0, 10.0), "0.0,9.0 10.0,1.0");
        assert_eq!(sparkline(&[1.0], 10.0, 10.0), "");
    }
}
