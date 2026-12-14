//! Tool lookup, the version probe and detection: Python's `_version`,
//! `_find_thermalforge`, `_resolve_live_detection` and the cached
//! `detect_thermal_control`.
//!
//! Programs run only through [`run_probe`] and the daemon only through
//! [`socket`], so a [`Config`]'s search path and socket paths decide
//! everything these functions see.

use std::path::{Path, PathBuf};
use std::sync::PoisonError;
use std::time::Duration;

use serde_json::{Value, json};

use crate::{Config, Thermal, py_truthy, run_probe, socket};

/// Python's `INSTALL_INSTRUCTIONS["thermalforge"]`.
pub const INSTALL_THERMALFORGE: &str =
    "Install ThermalForge and ensure the thermalforge CLI is on PATH.";

/// Python's `INSTALL_INSTRUCTIONS["tgpro"]`.
pub const INSTALL_TGPRO: &str = "Install TG Pro and ensure tgpro or tgpro-cli is on PATH.";

/// Python's `INSTALL_INSTRUCTIONS["none"]`.
pub const INSTALL_NONE: &str = "Run `mtplx max --install` to install ThermalForge automatically, or install TG Pro manually if you prefer. MTPLX will continue without fan control when --max is requested and no supported tool is present.";

/// The `clock_anchor_policy` line every detection result carries.
pub const CLOCK_ANCHOR_POLICY: &str = "explicit experimental only; never used for product claims";

/// The timeout a version probe gets, as Python's `_run_probe` default.
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// The timeout `_detect_v2_daemon_socket` probes with.
const DAEMON_TIMEOUT: Duration = Duration::from_secs(1);

/// Python's `_find_thermalforge`: `~/.mtplx/bin/thermalforge` when it is a
/// regular file with an execute bit, else `shutil.which("thermalforge")`.
#[must_use]
pub fn find_thermalforge(config: &Config) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt as _;
    let preferred = config.thermalforge_path();
    let owned = preferred
        .metadata()
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0);
    if owned {
        Some(preferred)
    } else {
        config.which("thermalforge")
    }
}

/// Python's `_version`: `[path, "--version"]`, then `[path, "version"]`, each
/// with a 3 s timeout; the first whose `ok` is true, else the `[path, "--help"]`
/// result.
#[must_use]
pub fn version_probe(config: &Config, path: &str) -> Value {
    let attempts: [[&str; 1]; 2] = [["--version"], ["version"]];
    for args in attempts {
        let command: Vec<String> = std::iter::once(path.to_owned())
            .chain(args.into_iter().map(String::from))
            .collect();
        let result = run_probe(config, &command, PROBE_TIMEOUT);
        if py_truthy(&result["ok"]) {
            return result;
        }
    }
    run_probe(
        config,
        &[path.to_owned(), "--help".to_owned()],
        PROBE_TIMEOUT,
    )
}

/// The tool dict Python's detection builds for a CLI on disk: `kind`, `path`,
/// `supports_max_hold` and the [`version_probe`] result.
fn tool_entry(config: &Config, kind: &str, path: &Path) -> Value {
    let path_text = path.to_string_lossy().into_owned();
    json!({
        "kind": kind,
        "path": path_text,
        "supports_max_hold": true,
        "version": version_probe(config, &path_text),
    })
}

impl Thermal {
    /// Python's `detect_thermal_control`, behind its `lru_cache`: the cached
    /// detection when there is one, else the computed detection, stored and
    /// returned. Only [`Thermal::clear_detection_cache`] empties it.
    #[must_use]
    pub fn detect(&self) -> Value {
        let cached = self
            .detection
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(cached) = cached {
            return cached;
        }
        let detection = self.uncached_detection();
        *self
            .detection
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(detection.clone());
        detection
    }

    /// Python's `_resolve_live_detection`: when the detection selected no
    /// tool, still probe for a live v0.2 daemon socket before bailing out. A
    /// selected tool, or no daemon, returns the detection unchanged; a daemon
    /// becomes the selection in a copy, existing keys keeping their positions.
    #[must_use]
    pub fn resolve_live_detection(&self, detection: Value) -> Value {
        if detection.get("selected").is_some_and(py_truthy) {
            return detection;
        }
        let Some(daemon) = socket::detect_v2_daemon_socket(&self.config, DAEMON_TIMEOUT) else {
            return detection;
        };
        // Python updates the detection dict; a detection that is no object
        // never reaches here, because `detect` always builds one.
        let mut map = match detection {
            Value::Object(map) => map,
            other => return other,
        };
        map.insert("available".to_owned(), Value::Bool(true));
        map.insert("selected".to_owned(), daemon.clone());
        map.insert("tools".to_owned(), Value::Array(vec![daemon]));
        map.insert(
            "instructions".to_owned(),
            Value::String(INSTALL_THERMALFORGE.to_owned()),
        );
        Value::Object(map)
    }

    /// The detection with no cache: [`find_thermalforge`] first, else the v0.2
    /// daemon socket, then `tgpro` or `tgpro-cli`; the first tool is the
    /// selection.
    fn uncached_detection(&self) -> Value {
        let mut tools: Vec<Value> = Vec::new();
        match find_thermalforge(&self.config) {
            Some(path) => tools.push(tool_entry(&self.config, "thermalforge", &path)),
            None => {
                if let Some(daemon) = socket::detect_v2_daemon_socket(&self.config, DAEMON_TIMEOUT)
                {
                    tools.push(daemon);
                }
            }
        }
        let tgpro = self
            .config
            .which("tgpro")
            .or_else(|| self.config.which("tgpro-cli"));
        if let Some(path) = tgpro {
            tools.push(tool_entry(&self.config, "tgpro", &path));
        }
        let selected = tools.first();
        let instructions = match selected
            .and_then(|tool| tool.get("kind"))
            .and_then(Value::as_str)
        {
            Some("thermalforge") => INSTALL_THERMALFORGE,
            Some("tgpro") => INSTALL_TGPRO,
            _ => INSTALL_NONE,
        };
        json!({
            "available": selected.is_some(),
            "selected": selected.cloned().unwrap_or(Value::Null),
            "tools": tools,
            "instructions": instructions,
            "clock_anchor_enabled": self.config.clock_anchor_enabled,
            "clock_anchor_policy": CLOCK_ANCHOR_POLICY,
        })
    }
}
