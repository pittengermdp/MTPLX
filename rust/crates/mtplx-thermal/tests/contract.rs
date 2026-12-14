//! Replays the Python fixtures that `rust/tools/contract/thermal/record.py`
//! recorded, against this crate, with the same stub `thermalforge` and `sudo`
//! and the same fake daemon socket. The install-* scenarios add the stub
//! `visudo`, `security`, `git`, `swift` and `brew`, on a search path made
//! only of sandbox directories, and mask the visudo check file's random name.
//!
//! Each scenario gets a fresh sandbox: a temporary directory holding the home
//! (so `~/.mtplx/bin/thermalforge` is the stub), a `bin/` with the stub `sudo`
//! that comes first on the search path, the stub's state files, and the audit
//! log, fan lock and socket paths. The `Config` is built from a lookup over
//! those values, never from the process environment, and the test refuses to
//! go on when any fan-control path resolves outside the sandbox.
//!
//! For every call it compares the result, the audit-log lines and the daemon
//! frames exactly, and the stub's call log with runs of identical lines
//! collapsed (a poll loop may poll a different number of times). Paths under
//! the sandbox read `$T`, this process's pid `$SELF_PID` and audit timestamps
//! `$TS`, as in the fixtures. A scenario stops at its first call whose Rust
//! port the harness does not call yet (`PORTED`), because later calls depend
//! on the state it would have left.

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use mtplx_thermal::marker::{
    arm_max_reload_handoff, clear_max_reload_handoff, clear_overdrive_fan_owner,
    has_active_overdrive_fan_owner_at, max_marker_owned_by, reload_handoff_remaining_at,
    set_overdrive_fan_owner,
};
use mtplx_thermal::{
    Config, FanMode, FanModeChange, FanModes, InstallMethod, InstallOptions, MaxLifecycle,
    MaxSession, MaxSessionOptions, Profile, RestoreOptions, RpmOptions, SidecarArgs,
    SmartFanController, SmartFanOptions, SmartLease, Thermal, VerifyOptions,
    install_passwordless_sudoers_rule, remove_passwordless_sudoers_rule, smart_boost_active,
    sudoers_rule_for,
};
use regex::Regex;
use serde_json::{Map, Value, json};

/// The fixture functions this harness calls. Every other function stops its
/// scenario (and the rest of that scenario is counted as skipped).
const PORTED: &[&str] = &[
    "detect_thermal_control",
    "thermal_status",
    "fan_summary",
    "soc_temperature_c",
    "set_thermal_profile",
    "has_external_fan_lock",
    "set_thermal_profile_verified",
    "restore_thermal_profile_verified",
    "set_fan_rpm",
    "check_and_recover_stale_max",
    "marker_exists",
    "write_max_marker",
    "read_max_marker",
    "marker_raw",
    "clear_max_marker",
    "set_overdrive_fan_owner",
    "clear_overdrive_fan_owner",
    "has_active_overdrive_fan_owner",
    "reload_handoff_remaining_s",
    "has_active_reload_handoff",
    "arm_max_reload_handoff",
    "clear_max_reload_handoff",
    "max_marker_owned_by",
    "install_max_lifecycle_hooks",
    "lifecycle_cleanup",
    "max_session_start",
    "max_session_reassert_once",
    "max_session_suspend",
    "max_session_stop",
    "sidecar_main",
    "smart_new",
    "smart_run",
    "smart_log",
    "smart_sidecars",
    "route_new",
    "route_run",
    "install_prepare",
    "install_tree",
    "sudoers_rules",
    "install_passwordless_sudoers_rule",
    "remove_passwordless_sudoers_rule",
    "install_thermal_control",
];

/// The recorder's dead pid: above macOS's `pid_max`, never a live process.
const DEAD_PID: i64 = 99_999;

/// True once every fixture function is ported: then no call may be skipped.
const EXPECT_COMPLETE: bool = true;

/// A fixture argument in seconds, or Python's default.
fn seconds(args: &Value, key: &str, default: f64) -> Duration {
    Duration::from_secs_f64(args[key].as_f64().unwrap_or(default))
}

/// The fixtures' view of a marker: the random token and start time masked.
fn mask_marker(mut marker: Value) -> Value {
    let truthy = |value: &Value| match value {
        Value::Null | Value::Bool(false) => false,
        Value::String(text) => !text.is_empty(),
        Value::Number(number) => number.as_f64() != Some(0.0),
        _ => true,
    };
    marker["owner_token"] = if truthy(&marker["owner_token"]) {
        json!("$TOKEN")
    } else {
        Value::Null
    };
    marker["started_at"] = if truthy(&marker["started_at"]) {
        json!("$STARTED")
    } else {
        Value::Null
    };
    marker
}

/// A scenario's lifecycle objects: the installed lease, the max session, the
/// smart fan controller, the log lines of the session and the controller,
/// and the sidecar launches the spawner recorded.
#[derive(Default)]
struct Lifecycle {
    cleanup: Option<Arc<MaxLifecycle>>,
    session: Option<MaxSession>,
    smart: Option<SmartFanController>,
    modes: Option<Arc<FanModes>>,
    leases: HashMap<String, SmartLease>,
    log: Arc<Mutex<Vec<String>>>,
    spawned: Arc<Mutex<Vec<Vec<String>>>>,
}

impl Lifecycle {
    /// The recorder's `stop_smart`: end the controller's worker so it cannot
    /// act in the next scenario.
    fn stop_smart(&mut self) {
        if let Some(smart) = self.smart.take() {
            smart.shutdown();
        }
        if let Some(modes) = self.modes.take() {
            modes.smart().shutdown();
        }
        self.leases.clear();
    }

    /// The scenario's smart controller: its own, or the one its fan modes
    /// took over.
    fn smart(&self) -> &SmartFanController {
        match &self.modes {
            Some(modes) => modes.smart(),
            None => self.smart.as_ref().expect("a smart controller was made"),
        }
    }

    /// The log's lines so far, emptied, with latencies masked as the
    /// recorder's `LATENCY` masks them.
    fn take_log(&self) -> Value {
        static LATENCY: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let latency =
            LATENCY.get_or_init(|| regex::Regex::new(r"\d+\.\d+s\b").expect("latency pattern"));
        let lines: Vec<String> = self
            .log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
            .map(|line| latency.replace_all(&line, "$$Ns").into_owned())
            .collect();
        json!(lines)
    }

    /// The recorded sidecar argvs, with this process's pid and the owner
    /// token masked as the fixtures mask them.
    fn take_spawned(&self) -> Value {
        let mut spawned = self.spawned.lock().unwrap_or_else(PoisonError::into_inner);
        let me = std::process::id().to_string();
        let argvs: Vec<Value> = spawned
            .drain(..)
            .map(|mut args| {
                for index in 1..args.len() {
                    if args[index - 1] == "--owner-token" {
                        "$TOKEN".clone_into(&mut args[index]);
                    } else if args[index - 1] == "--parent-pid" && args[index] == me {
                        "$SELF_PID".clone_into(&mut args[index]);
                    }
                }
                json!(args)
            })
            .collect();
        Value::Array(argvs)
    }

    fn session(&self) -> &MaxSession {
        self.session.as_ref().expect("a max session was started")
    }

    fn session_options(&self, args: &Value) -> MaxSessionOptions {
        let log = Arc::clone(&self.log);
        MaxSessionOptions {
            log: Some(Arc::new(move |line: &str| {
                log.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(line.to_owned());
            })),
            retry_open_app: false,
            require_actual_ramp: args["require_actual_ramp"].as_bool().unwrap_or(true),
            actual_ramp_timeout: seconds(args, "actual_ramp_timeout_s", 25.0),
            reassert_interval: Duration::ZERO,
            reassert_suspended: args["reassert_suspended"].as_bool().unwrap_or(false),
            clock: Arc::new(|| 42.0),
            ..MaxSessionOptions::default()
        }
    }

    /// The recorder's `session_view`: the call's answer, then the session's
    /// state, record, log lines and sidecar launches.
    fn session_view(&self, head: Value) -> Value {
        let session = self.session();
        let Value::Object(mut out) = head else {
            unreachable!("the head is an object")
        };
        out.insert("active".into(), json!(session.active()));
        out.insert(
            "owner_token".into(),
            if session.owner_token().is_some_and(|token| !token.is_empty()) {
                json!("$TOKEN")
            } else {
                Value::Null
            },
        );
        out.insert("reassert_count".into(), json!(session.reassert_count()));
        out.insert("thermal".into(), session.thermal_record());
        let lines: Vec<String> = self
            .log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
            .collect();
        out.insert("log".into(), json!(lines));
        out.insert("sidecar".into(), self.take_spawned());
        Value::Object(out)
    }
}

/// The recorder's `mask_smart`: the timings that differ from run to run.
fn mask_smart(mut status: Value) -> Value {
    for key in [
        "ramp_latency_s",
        "actual_ramp_latency_s",
        "last_transition_at",
    ] {
        if !status[key].is_null() {
            status[key] = json!("$SET");
        }
    }
    status
}

/// One step of a `smart_run`, as the recorder's `smart_step`.
fn smart_step(smart: &SmartFanController, step: &Value) -> Value {
    let timeout = || seconds(step, "timeout_s", 10.0);
    match step["op"].as_str().expect("op") {
        "begin" => mask_smart(smart.begin_request(step["request_id"].as_str().expect("id"))),
        "end" => {
            let wait = step["wait_for_restore"]
                .as_bool()
                .expect("wait_for_restore");
            let result = smart.end_request(step["request_id"].as_str().expect("id"), wait);
            if wait {
                mask_smart(result)
            } else {
                Value::Null
            }
        }
        "wait_for_ramp" => json!(smart.wait_for_ramp(timeout())),
        "wait_for_step" => json!(smart.wait_for_step(timeout())),
        "wait_until" => {
            let deadline = std::time::Instant::now() + timeout();
            let field = step["field"].as_str().expect("field");
            while std::time::Instant::now() < deadline {
                if smart.status()[field] == step["value"] {
                    return json!(true);
                }
                thread::sleep(Duration::from_millis(20));
            }
            json!(false)
        }
        "status" => mask_smart(smart.status()),
        "detach" => json!(smart.detach()),
        "restore_now" => {
            let wait = step["wait"].as_bool().expect("wait");
            let result = smart.restore_now(wait);
            if wait {
                mask_smart(result)
            } else {
                Value::Null
            }
        }
        other => panic!("unknown smart step {other}"),
    }
}

/// The smart-fan fixture functions, as the recorder's `smart_call`.
fn dispatch_smart(
    thermal: &Arc<Thermal>,
    state: &mut Lifecycle,
    name: &str,
    args: &Value,
) -> Option<Value> {
    let result = match name {
        "smart_new" => {
            let busy = match args["activity_probe"].as_str() {
                Some("idle") => Some(false),
                Some("busy") => Some(true),
                _ => None,
            };
            let log = Arc::clone(&state.log);
            let options = SmartFanOptions {
                log: Some(Arc::new(move |line: &str| {
                    log.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(line.to_owned());
                })),
                restore_delay_s: args["restore_delay_s"].as_f64().unwrap_or(2.0),
                activity_probe: busy.map(|busy| {
                    let probe: mtplx_thermal::ActivityProbe = Arc::new(move || busy);
                    probe
                }),
                sensorless_delay_s: None,
                desktop: Some(false),
            };
            state.stop_smart();
            let smart = SmartFanController::new(Arc::clone(thermal), options);
            let status = mask_smart(smart.status());
            state.smart = Some(smart);
            status
        }
        "smart_run" => {
            let smart = state.smart();
            let steps = args["steps"].as_array().expect("steps");
            Value::Array(steps.iter().map(|step| smart_step(smart, step)).collect())
        }
        "smart_log" => state.take_log(),
        "smart_sidecars" => state.take_spawned(),
        _ => return None,
    };
    Some(result)
}

/// The route's answer with the smart statuses' timings masked, as the
/// recorder's `mask_route`.
fn mask_route(mut answer: Value) -> Value {
    if answer["smart"].is_object() {
        answer["smart"] = mask_smart(answer["smart"].take());
    }
    if answer["result"].is_object() {
        answer["result"] = mask_route(answer["result"].take());
    }
    answer
}

/// One step of a `route_run`, as the recorder's `route_step`.
fn route_step(state: &mut Lifecycle, step: &Value) -> Value {
    let modes = Arc::clone(state.modes.as_ref().expect("route_new ran"));
    let id = || step["request_id"].as_str().expect("request_id").to_owned();
    match step["op"].as_str().expect("op") {
        "fan_mode" => {
            let body = &step["body"];
            let mode = FanMode::normalize(body["mode"].as_str().expect("mode")).expect("a mode");
            mask_route(modes.change(&FanModeChange {
                mode,
                require_actual_ramp: body["require_actual_ramp"].as_bool().unwrap_or(false),
                timeout_s: body["timeout_s"].as_f64(),
            }))
        }
        "lease_begin" => match modes.begin_lease(&id()) {
            Some(lease) => {
                let id = lease.id().to_owned();
                state.leases.insert(id.clone(), lease);
                json!(id)
            }
            None => Value::Null,
        },
        "lease_end" => {
            state.leases.remove(&id());
            Value::Null
        }
        "mode" => json!(modes.mode().as_str()),
        "fenced" => json!(modes.smart_fenced()),
        "boost" => {
            let mode = modes.mode();
            json!(mode.pins() || smart_boost_active(mode, &modes.smart_status()))
        }
        _ => smart_step(modes.smart(), step),
    }
}

/// The route fixture functions, as the recorder's `route_call`.
fn dispatch_route(
    thermal: &Arc<Thermal>,
    state: &mut Lifecycle,
    name: &str,
    args: &Value,
) -> Option<Value> {
    let result = match name {
        "route_new" => {
            let mode =
                FanMode::normalize(args["mode"].as_str().unwrap_or("default")).expect("a fan mode");
            let smart = state.smart.take().expect("smart_new ran");
            state.modes = Some(Arc::new(FanModes::new(Arc::clone(thermal), smart, mode)));
            json!(mode.as_str())
        }
        "route_run" => {
            let steps = args["steps"].as_array().expect("steps");
            Value::Array(steps.iter().map(|step| route_step(state, step)).collect())
        }
        _ => return None,
    };
    Some(result)
}

/// The install-* scenarios' functions: the sandbox `record.py`'s
/// `install_prepare` builds, the sudoers rule, its install and removal, and
/// `install_thermal_control`.
fn dispatch_install(
    thermal: &Arc<Thermal>,
    sandbox: &Sandbox,
    name: &str,
    args: &Value,
) -> Option<Value> {
    let flag = |key: &str| args[key].as_bool().unwrap_or_else(|| panic!("{key} flag"));
    let result = match name {
        "install_prepare" => {
            sandbox.install_prepare(thermal.config(), args);
            json!({"isolated": true})
        }
        "install_tree" => sandbox.install_tree(),
        "sudoers_rules" => Value::Array(
            args["cases"]
                .as_array()
                .expect("cases")
                .iter()
                .map(|case| {
                    let user = case[0].as_str().expect("user");
                    let path = case[1].as_str().expect("path");
                    match sudoers_rule_for(user, path) {
                        Ok(rule) => json!({"rule": rule}),
                        Err(error) => json!({"error": error}),
                    }
                })
                .collect(),
        ),
        "install_passwordless_sudoers_rule" => {
            let binary = args
                .get("binary_path")
                .map(|path| sandbox.expand(path.as_str().expect("binary_path")));
            install_passwordless_sudoers_rule(thermal.config(), binary.as_deref(), flag("tty"))
        }
        "remove_passwordless_sudoers_rule" => {
            remove_passwordless_sudoers_rule(thermal.config(), flag("streaming"))
        }
        "install_thermal_control" => {
            match InstallMethod::parse(args["method"].as_str().expect("method")) {
                Ok(method) => thermal.install_thermal_control(&InstallOptions {
                    method,
                    install_daemon: flag("install_daemon"),
                    streaming: flag("streaming"),
                    stdin_tty: flag("tty"),
                }),
                Err(error) => json!({"error": error}),
            }
        }
        _ => return None,
    };
    Some(result)
}

/// A fixture pid argument: `$SELF_PID` is this process.
fn pid_arg(value: &Value) -> u32 {
    if value.as_str() == Some("$SELF_PID") {
        std::process::id()
    } else {
        u32::try_from(value.as_u64().expect("a pid")).expect("a pid fits u32")
    }
}

/// A fixture `now`, or the wall clock when the call gave none.
fn now_arg(args: &Value) -> f64 {
    args["now"].as_f64().unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("after the epoch")
            .as_secs_f64()
    })
}

/// The recorder's `marker_raw`: the marker file as JSON, its owner token,
/// start time and any random handoff token masked.
fn marker_raw(path: &Path) -> Value {
    let Ok(text) = fs::read_to_string(path) else {
        return Value::Null;
    };
    let mut raw: Value = serde_json::from_str(&text).expect("the marker is JSON");
    for (key, mask) in [("owner_token", "$TOKEN"), ("started_at", "$STARTED")] {
        let truthy = raw.get(key).is_some_and(|value| match value {
            Value::Null | Value::Bool(false) => false,
            Value::String(text) => !text.is_empty(),
            Value::Number(number) => number.as_f64() != Some(0.0),
            _ => true,
        });
        if truthy {
            raw[key] = json!(mask);
        }
    }
    if let Some(handoff) = raw.get_mut("reload_handoff").and_then(Value::as_object_mut)
        && handoff
            .get("token")
            .and_then(Value::as_str)
            .is_some_and(|token| token.chars().count() == 32)
    {
        handoff.insert("token".into(), json!("$RANDOM"));
    }
    raw
}

/// Calls one marker fixture function (the marker file, the overdrive fan
/// owner and the reload handoff: the first half of `record.py`'s
/// `lifecycle_call`), or `None` for any other.
fn dispatch_marker(
    thermal: &Arc<Thermal>,
    sandbox: &Sandbox,
    name: &str,
    args: &Value,
) -> Option<Value> {
    let marker = thermal.config().max_marker_path();
    let token = |key: &str| args[key].as_str();
    let result = match name {
        "marker_raw" => marker_raw(&marker),
        "clear_max_marker" => {
            thermal.clear_max_marker();
            Value::Null
        }
        "set_overdrive_fan_owner" => json!(set_overdrive_fan_owner(
            &marker,
            pid_arg(&args["owner_pid"]),
            token("owner_token"),
            args["ttl_seconds"].as_f64().unwrap_or(150.0),
            now_arg(args),
        )),
        "clear_overdrive_fan_owner" => json!(clear_overdrive_fan_owner(
            &marker,
            pid_arg(&args["owner_pid"]),
            token("owner_token"),
        )),
        "has_active_overdrive_fan_owner" => {
            json!(has_active_overdrive_fan_owner_at(&marker, now_arg(args)))
        }
        "reload_handoff_remaining_s" => json!(reload_handoff_remaining_at(&marker, now_arg(args))),
        "has_active_reload_handoff" => {
            json!(reload_handoff_remaining_at(&marker, now_arg(args)) > 0.0)
        }
        "clear_max_reload_handoff" => {
            json!(clear_max_reload_handoff(&marker, token("handoff_token")))
        }
        "arm_max_reload_handoff" => match arm_max_reload_handoff(
            &marker,
            args["next_mode"].as_str().unwrap_or("max"),
            args["grace_seconds"].as_f64().unwrap_or(15.0),
            token("handoff_token"),
            now_arg(args),
        ) {
            Ok(mut armed) => {
                if token("handoff_token").is_none_or(str::is_empty) {
                    armed["token"] = json!("$RANDOM");
                }
                if args.get("now").is_none() {
                    armed["armed_at"] = json!("$NOW");
                    armed["expires_at"] = json!("$NOW");
                }
                armed
            }
            Err(error) => json!({"error": error}),
        },
        "max_marker_owned_by" => {
            let missing = sandbox.root.join("missing.json");
            let path = match args["marker"].as_str().expect("marker") {
                "default" => Some(marker.as_path()),
                "missing" => Some(missing.as_path()),
                _ => None,
            };
            json!(max_marker_owned_by(path, token("owner_token")))
        }
        _ => return None,
    };
    Some(result)
}

/// Calls one lifecycle fixture function (the exit hooks, `MaxSession` and the
/// sidecar: the second half of `record.py`'s `lifecycle_call`), or `None` for
/// any other.
fn dispatch_lifecycle(
    thermal: &Arc<Thermal>,
    sandbox: &Sandbox,
    state: &mut Lifecycle,
    name: &str,
    args: &Value,
) -> Option<Value> {
    let result = match name {
        "install_max_lifecycle_hooks" => {
            let hook = MaxLifecycle::install(thermal);
            let owner = hook
                .owner_token()
                .filter(|token| !token.is_empty())
                .map_or(Value::Null, |_| json!("$TOKEN"));
            state.cleanup = Some(hook);
            json!({"owner_token": owner, "sidecar": state.take_spawned()})
        }
        "lifecycle_cleanup" => state.cleanup.as_ref().expect("hooks installed").cleanup(),
        "max_session_start" => {
            let session = MaxSession::new(Arc::clone(thermal), state.session_options(args));
            let started = session.start();
            state.session = Some(session);
            state.session_view(json!({"started": started}))
        }
        "max_session_reassert_once" => {
            let result = state.session().reassert_once();
            state.session_view(json!({"result": result}))
        }
        "max_session_suspend" => {
            state
                .session()
                .suspend_reassert(args["suspended"].as_bool().expect("suspended"));
            Value::Null
        }
        "max_session_stop" => {
            if state.session.is_none() {
                let options = state.session_options(&json!({}));
                state.session = Some(MaxSession::new(Arc::clone(thermal), options));
            }
            let result = state.session().stop();
            state.session_view(json!({"result": result}))
        }
        "sidecar_main" => sidecar_main(thermal, sandbox, args),
        _ => return None,
    };
    Some(result)
}

/// The recorder's `sidecar_main` call: the sidecar run in this process
/// against the sandbox's stub, its log lines with the stamp and pid masked.
fn sidecar_main(thermal: &Thermal, sandbox: &Sandbox, args: &Value) -> Value {
    let parent = if args.get("parent_pid").is_some() {
        i64::from(pid_arg(&args["parent_pid"]))
    } else {
        DEAD_PID
    };
    let mut sidecar = SidecarArgs::new(parent, Sandbox::text(&sandbox.cli));
    if args.get("marker").is_none() {
        sidecar.marker = Some(thermal.config().max_marker_path());
    }
    sidecar.owner_token = args["owner_token"].as_str().map(str::to_owned);
    sidecar.poll_seconds = 0.1;
    if let Some(lifetime) = args["max_lifetime_seconds"].as_f64() {
        sidecar.max_lifetime_seconds = lifetime;
    }
    let rc = thermal.run_sidecar(&sidecar);
    let log: Vec<Value> = Sandbox::drain(&thermal.sidecar_log_path())
        .iter()
        .map(|line| {
            let message = line.splitn(3, ' ').nth(2).unwrap_or_default();
            json!(format!("$STAMP pid=$PID {message}"))
        })
        .collect();
    json!({"rc": rc, "log": log})
}

/// Calls one fixture function on the Rust port, or `None` when it is not
/// ported yet.
fn dispatch(
    thermal: &Arc<Thermal>,
    sandbox: &Sandbox,
    state: &mut Lifecycle,
    name: &str,
    args: &Value,
) -> Option<Value> {
    if let Some(result) = dispatch_marker(thermal, sandbox, name, args) {
        return Some(result);
    }
    if let Some(result) = dispatch_lifecycle(thermal, sandbox, state, name, args) {
        return Some(result);
    }
    if let Some(result) = dispatch_smart(thermal, state, name, args) {
        return Some(result);
    }
    if let Some(result) = dispatch_route(thermal, state, name, args) {
        return Some(result);
    }
    if let Some(result) = dispatch_install(thermal, sandbox, name, args) {
        return Some(result);
    }
    let result = match name {
        "detect_thermal_control" => thermal.detect(),
        "thermal_status" => thermal.thermal_status(),
        "fan_summary" => thermal.fan_summary(),
        "soc_temperature_c" => thermal.soc_temperature_c(),
        "set_thermal_profile" => thermal.set_thermal_profile(
            Profile::parse(args["profile"].as_str().unwrap_or_default()).expect("known profile"),
            args["dry_run"].as_bool().unwrap_or(false),
        ),
        "has_external_fan_lock" => json!(thermal.has_external_fan_lock()),
        "set_thermal_profile_verified" => thermal.set_thermal_profile_verified(
            Profile::parse(args["profile"].as_str().unwrap_or_default()).expect("known profile"),
            &VerifyOptions {
                settle: seconds(args, "settle_seconds", 1.0),
                require_actual_ramp: args["require_actual_ramp"].as_bool().unwrap_or(false),
                actual_ramp_timeout: seconds(args, "actual_ramp_timeout_s", 20.0),
                actual_ramp_poll: seconds(args, "actual_ramp_poll_interval_s", 1.0),
                ..VerifyOptions::default()
            },
            None,
        ),
        "restore_thermal_profile_verified" => thermal.restore_thermal_profile_verified(
            &RestoreOptions {
                settle_timeout: seconds(args, "settle_timeout_s", 12.0),
                poll: seconds(args, "poll_interval_s", 1.0),
            },
            None,
        ),
        "set_fan_rpm" => thermal.set_fan_rpm(
            args["rpm"].as_i64().expect("rpm"),
            &RpmOptions {
                dry_run: args["dry_run"].as_bool().unwrap_or(false),
                verify_timeout: seconds(args, "verify_timeout_s", 1.5),
                verify_poll: seconds(args, "verify_poll_interval_s", 0.15),
            },
        ),
        "check_and_recover_stale_max" => thermal.check_and_recover_stale_max(),
        "marker_exists" => json!(thermal.config().max_marker_path().exists()),
        "write_max_marker" => json!({"token_written": thermal.write_max_marker(None).is_some()}),
        "read_max_marker" => thermal.read_max_marker().map_or(Value::Null, mask_marker),
        _ => return None,
    };
    Some(result)
}

fn tools_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/contract/thermal")
}

fn read_json(path: &Path) -> Value {
    let text = fs::read_to_string(path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
}

// -- Python's json.dumps ------------------------------------------------------

/// `json.dumps(value)` as Python writes it by default: `", "` between items
/// and `": "` after keys. The stub's files are written this way because their
/// text comes back in the results (`stdout`, `statusJSON`).
fn py_dumps(value: &Value) -> String {
    let text = match value {
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_dumps).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, item)| format!("{}: {}", Value::String(key.clone()), py_dumps(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        scalar => scalar.to_string(),
    };
    assert!(
        text.is_ascii(),
        "fixture data must be ASCII: Python escapes the rest"
    );
    text
}

// -- the sandbox --------------------------------------------------------------

struct Sandbox {
    _dir: tempfile::TempDir,
    root: PathBuf,
    home: PathBuf,
    bin: PathBuf,
    state: PathBuf,
    cli: PathBuf,
    log: PathBuf,
    lock: PathBuf,
    socket: PathBuf,
    /// The visudo check file's random name, which the fixtures mask.
    check_name: Regex,
}

impl Sandbox {
    fn new() -> Self {
        let dir = tempfile::Builder::new()
            .prefix("mtplx-thermal-contract-")
            .tempdir()
            .expect("temporary directory");
        // The fixtures were recorded with the resolved path (/private/var on macOS).
        let root = fs::canonicalize(dir.path()).expect("canonical temporary directory");
        let sandbox = Self {
            home: root.join("home"),
            bin: root.join("bin"),
            state: root.join("state"),
            cli: root.join("home/.mtplx/bin/thermalforge"),
            log: root.join("thermal-control.log"),
            lock: root.join("locks/thermalforge-max.lock"),
            socket: root.join("tf.sock"),
            check_name: Regex::new(r"mtplx-sudoers-[a-z0-9_]{8}\.check").expect("check name"),
            root,
            _dir: dir,
        };
        for path in [&sandbox.home, &sandbox.bin, &sandbox.state] {
            fs::create_dir_all(path).expect("sandbox directory");
        }
        fs::create_dir_all(sandbox.lock.parent().expect("lock parent")).expect("lock directory");
        fs::copy(tools_dir().join("stub/sudo"), sandbox.bin.join("sudo")).expect("stub sudo");
        fs::write(
            sandbox.bin.join("stub-state-dir"),
            sandbox.state.to_string_lossy().as_bytes(),
        )
        .expect("stub state pointer");
        sandbox
    }

    fn text(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    /// The `Config` Python saw: `HOME`, `PATH` and the log and lock overrides
    /// point into the sandbox, plus the scenario's own variables.
    fn config(&self, env: &Map<String, Value>, daemon: bool) -> Config {
        let mut vars: HashMap<String, String> = HashMap::from([
            ("HOME".to_owned(), Self::text(&self.home)),
            (
                "PATH".to_owned(),
                format!("{}:/usr/bin:/bin", Self::text(&self.bin)),
            ),
            (
                "MTPLX_THERMAL_CONTROL_LOG".to_owned(),
                Self::text(&self.log),
            ),
            ("MTPLX_FAN_LOCK_PATH".to_owned(), Self::text(&self.lock)),
            ("MTPLX_DESKTOP_MAC".to_owned(), "0".to_owned()),
        ]);
        for (key, value) in env {
            vars.insert(
                key.clone(),
                self.expand(value.as_str().expect("env values are strings")),
            );
        }
        let mut config = Config::from_lookup(|key| vars.get(key).cloned());
        config.daemon_socket = if daemon {
            self.socket.clone()
        } else {
            self.root.join("no-daemon.sock")
        };
        config.legacy_daemon_socket = self.root.join("no-legacy.sock");
        // As the recorder patches them: the sudoers fragment names a sandbox
        // path, and the system tools Python names literally are looked for
        // inside the sandbox.
        config.sudoers_file = self.root.join("sudoers.d/mtplx-thermalforge");
        config.visudo_fallback = self.root.join("sys/visudo");
        config.security_fallback = self.root.join("sys/security");
        self.check_isolated(&config);
        config
    }

    /// A fixture value with `$T` as the sandbox.
    fn expand(&self, value: &str) -> String {
        value.replace("$T", &Self::text(&self.root))
    }

    // -- the install-* sandbox (record.py's `install_prepare`) -------------

    const INSTALL_TOOLS: [&str; 5] = ["visudo", "security", "git", "swift", "brew"];
    const SYSBIN: [(&str, &str); 6] = [
        ("cat", "/bin/cat"),
        ("cp", "/bin/cp"),
        ("mkdir", "/bin/mkdir"),
        ("dirname", "/usr/bin/dirname"),
        ("sed", "/usr/bin/sed"),
        ("tr", "/usr/bin/tr"),
    ];
    const INSTALL_DIRS: [&str; 5] = ["tmp", "sysbin", "tools", "payload", "sys"];

    /// The stubs the installers run, a search path made only of sandbox
    /// directories, the stand-in the bundle, build and brew provide, then the
    /// isolation check.
    fn install_prepare(&self, config: &Config, args: &Value) {
        self.install_teardown();
        let flag = |key: &str| args.get(key).and_then(Value::as_bool).unwrap_or(false);
        for name in Self::INSTALL_DIRS {
            fs::create_dir(self.root.join(name)).expect("install sandbox directory");
        }
        for (name, target) in Self::SYSBIN {
            std::os::unix::fs::symlink(target, self.root.join("sysbin").join(name))
                .expect("sysbin link");
        }
        let tools: Vec<&str> = args.get("tools").and_then(Value::as_array).map_or_else(
            || Self::INSTALL_TOOLS.to_vec(),
            |names| {
                names
                    .iter()
                    .map(|name| name.as_str().expect("tool"))
                    .collect()
            },
        );
        for name in tools {
            fs::copy(
                tools_dir().join("stub").join(name),
                self.root.join("tools").join(name),
            )
            .expect("install stub");
        }
        let state = Self::text(&self.state);
        fs::write(self.root.join("tools/stub-state-dir"), &state).expect("stub pointer");
        fs::copy(
            tools_dir().join("stub/thermalforge"),
            self.root.join("payload/thermalforge"),
        )
        .expect("payload");
        let bin_dir = self.cli.parent().expect("cli parent");
        fs::create_dir_all(bin_dir).expect("private bin");
        fs::write(bin_dir.join("stub-state-dir"), &state).expect("private bin pointer");
        if flag("sudoers_present") {
            let sudoers = &config.sudoers_file;
            fs::create_dir_all(sudoers.parent().expect("sudoers parent")).expect("sudoers.d");
            fs::write(sudoers, "tester ALL=(root) NOPASSWD: /x\n").expect("sudoers fragment");
        }
        if flag("build_checkout") {
            fs::create_dir_all(config.thermalforge_build_dir().join(".git")).expect("checkout");
        }
        if flag("readonly_bin") {
            fs::set_permissions(bin_dir, fs::Permissions::from_mode(0o555)).expect("chmod bin");
        }
        self.check_install_isolated(config);
    }

    /// Undoes `install_prepare`; nothing when it did not run.
    fn install_teardown(&self) {
        if !self.root.join("tools").exists() {
            return;
        }
        let bin_dir = self.cli.parent().expect("cli parent");
        if bin_dir.is_dir() {
            fs::set_permissions(bin_dir, fs::Permissions::from_mode(0o755)).expect("chmod bin");
        }
        for name in Self::INSTALL_DIRS
            .iter()
            .chain(&["sudoers.d", "brew"])
            .map(|name| self.root.join(name))
            .chain([self.home.join(".mtplx/build")])
        {
            if name.exists() {
                fs::remove_dir_all(&name).expect("remove install sandbox");
            }
        }
    }

    /// Refuses to go on unless every tool the installers may run and every
    /// path they may write resolves inside the sandbox.
    fn check_install_isolated(&self, config: &Config) {
        let inside = |path: &Path| path.starts_with(&self.root);
        let mut problems = Vec::new();
        for entry in &config.search_path {
            if !inside(entry) {
                problems.push(format!("search path entry {}", entry.display()));
            }
        }
        for tool in ["sudo", "thermalforge", "tgpro", "tgpro-cli"]
            .into_iter()
            .chain(Self::INSTALL_TOOLS)
        {
            if let Some(found) = config.which(tool).filter(|path| !inside(path)) {
                problems.push(format!("{tool} resolves to {}", found.display()));
            }
        }
        let (log, _) = config.control_log_path();
        let mut written = vec![
            ("sudoers_file", config.sudoers_file.clone()),
            ("visudo_fallback", config.visudo_fallback.clone()),
            ("security_fallback", config.security_fallback.clone()),
            ("temp_dir", config.temp_dir.clone()),
            ("thermalforge_build_dir", config.thermalforge_build_dir()),
            ("thermalforge_dir", config.thermalforge_dir()),
            ("thermalforge_path", config.thermalforge_path()),
            ("max_marker_path", config.max_marker_path()),
            ("control_log_path", log),
        ];
        if let Some(bundled) = &config.bundled_thermalforge {
            let home = Self::text(&config.home);
            let expanded = bundled
                .strip_prefix('~')
                .map_or_else(|| bundled.clone(), |rest| format!("{home}{rest}"));
            written.push(("bundled_thermalforge", PathBuf::from(expanded)));
        }
        for (name, path) in written {
            if !inside(&path) {
                problems.push(format!("{name}={}", path.display()));
            }
        }
        assert!(
            problems.is_empty(),
            "refusing to run the installers, not isolated: {}",
            problems.join("; ")
        );
    }

    /// What the installers left: every directory (with a trailing `/`) and
    /// file under `~/.mtplx/bin`, `~/.mtplx/build`, the sudoers directory and
    /// the brew prefix, as `$T` paths, sorted.
    fn install_tree(&self) -> Value {
        fn walk(dir: &Path, out: &mut Vec<String>) {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for entry in entries {
                let entry = entry.expect("directory entry");
                let path = entry.path();
                let text = Sandbox::text(&path);
                if entry.file_type().expect("file type").is_dir() {
                    out.push(format!("{text}/"));
                    walk(&path, out);
                } else {
                    out.push(text);
                }
            }
        }
        let mut out = Vec::new();
        for base in [
            self.home.join(".mtplx/bin"),
            self.home.join(".mtplx/build"),
            self.root.join("sudoers.d"),
            self.root.join("brew"),
        ] {
            walk(&base, &mut out);
        }
        out.sort();
        self.normalize(json!(out))
    }

    /// Refuses to go on unless every fan-control path is inside the sandbox.
    fn check_isolated(&self, config: &Config) {
        let inside = |path: &Path| path.starts_with(&self.root);
        let (log, _) = config.control_log_path();
        let mut problems = Vec::new();
        for (name, path) in [
            ("thermalforge_path", config.thermalforge_path()),
            ("max_marker_path", config.max_marker_path()),
            ("control_log_path", log),
            ("fan_lock_path", config.fan_lock_path()),
            ("daemon_socket", config.daemon_socket.clone()),
            ("legacy_daemon_socket", config.legacy_daemon_socket.clone()),
            ("sudoers_file", config.sudoers_file.clone()),
            ("visudo_fallback", config.visudo_fallback.clone()),
            ("security_fallback", config.security_fallback.clone()),
        ] {
            if !inside(&path) {
                problems.push(format!("{name}={}", path.display()));
            }
        }
        if config.which("sudo") != Some(self.bin.join("sudo")) {
            problems.push(format!("sudo resolves to {:?}", config.which("sudo")));
        }
        if let Some(found) = config.which("thermalforge").filter(|path| !inside(path)) {
            problems.push(format!(
                "thermalforge outside the sandbox: {}",
                found.display()
            ));
        }
        assert!(
            problems.is_empty(),
            "refusing to run, not isolated: {}",
            problems.join("; ")
        );
    }

    /// Python's `Recorder.reset`: fresh state files, the stub CLI present or
    /// absent, no audit log and no max marker.
    fn reset(&self, setup: &Value) {
        fs::remove_dir_all(&self.state).expect("clear stub state");
        fs::create_dir_all(&self.state).expect("stub state");
        for (name, content) in setup["files"].as_object().expect("files") {
            let text = content
                .as_str()
                .map_or_else(|| py_dumps(content), str::to_owned);
            fs::write(self.state.join(name), text).expect("stub state file");
        }
        let sudo = setup["sudo"].as_str().expect("sudo mode");
        fs::write(self.state.join("sudo.mode"), sudo).expect("sudo mode file");
        let cli_dir = self.cli.parent().expect("cli parent");
        if setup["cli"].as_bool().expect("cli flag") {
            fs::create_dir_all(cli_dir).expect("cli directory");
            fs::copy(tools_dir().join("stub/thermalforge"), &self.cli).expect("stub thermalforge");
            fs::write(cli_dir.join("stub-state-dir"), Self::text(&self.state))
                .expect("stub pointer");
        } else if cli_dir.exists() {
            fs::remove_dir_all(cli_dir).expect("remove cli directory");
        }
        let marker = self.home.join(".mtplx/max-active.json");
        let sidecar_log = self.home.join(".mtplx/logs/thermal-sidecar.log");
        for path in [&self.log, &marker, &sidecar_log] {
            if path.exists() {
                fs::remove_file(path).expect("remove leftover");
            }
        }
    }

    fn write_marker(&self, marker: &Map<String, Value>) {
        let mut out = Map::new();
        for (key, value) in marker {
            let value = match value.as_str() {
                Some("$SELF_PID") => json!(std::process::id()),
                Some("$CLI") => json!(Self::text(&self.cli)),
                _ => value.clone(),
            };
            out.insert(key.clone(), value);
        }
        let path = self.home.join(".mtplx/max-active.json");
        fs::create_dir_all(path.parent().expect("marker parent")).expect("marker directory");
        fs::write(path, py_dumps(&Value::Object(out))).expect("marker file");
    }

    /// Reads a file's lines and empties it.
    fn drain(path: &Path) -> Vec<String> {
        let Ok(text) = fs::read_to_string(path) else {
            return Vec::new();
        };
        fs::write(path, "").expect("truncate");
        text.lines().map(str::to_owned).collect()
    }

    fn audit_lines(&self) -> Vec<Value> {
        Self::drain(&self.log)
            .iter()
            .map(|line| {
                let mut record: Value = serde_json::from_str(line).expect("audit line is JSON");
                record["ts_utc"] = json!("$TS");
                self.normalize(record)
            })
            .collect()
    }

    fn stub_calls(&self) -> Vec<Value> {
        Self::drain(&self.state.join("calls.log"))
            .into_iter()
            .map(|line| self.normalize(Value::String(line)))
            .collect()
    }

    /// The fixtures' normalization: the sandbox path reads `$T`, and this
    /// process's pid reads `$SELF_PID` where Python wrote one (the `pid` and
    /// `stale_pid` keys; matching it anywhere else could hit an rpm value).
    fn normalize(&self, value: Value) -> Value {
        match value {
            Value::String(text) => {
                let masked = self
                    .check_name
                    .replace_all(&text, "mtplx-sudoers-$$RANDOM.check");
                Value::String(masked.replace(&Self::text(&self.root), "$T"))
            }
            Value::Array(items) => {
                Value::Array(items.into_iter().map(|item| self.normalize(item)).collect())
            }
            Value::Object(map) => Value::Object(
                map.into_iter()
                    .map(|(key, item)| {
                        let pid = u64::from(std::process::id());
                        let item = if matches!(
                            key.as_str(),
                            "pid" | "stale_pid" | "armed_by_pid" | "overdrive_owner_pid"
                        ) && item.as_u64() == Some(pid)
                        {
                            json!("$SELF_PID")
                        } else {
                            self.normalize(item)
                        };
                        (key, item)
                    })
                    .collect(),
            ),
            other => other,
        }
    }
}

// -- the fake daemon ----------------------------------------------------------

/// A `ThermalForge` v0.2 framed-protocol daemon (4-byte big-endian length, then
/// JSON), as in `record.py`'s `FakeDaemon`.
struct FakeDaemon {
    stop: Arc<AtomicBool>,
    frames: Arc<Mutex<Vec<String>>>,
    thread: Option<JoinHandle<()>>,
    path: PathBuf,
}

impl FakeDaemon {
    fn start(path: &Path, state: &Path, spec: &Value) -> Self {
        if path.exists() {
            fs::remove_file(path).expect("remove stale socket");
        }
        let listener = UnixListener::bind(path).expect("bind the fake daemon socket");
        listener
            .set_nonblocking(true)
            .expect("non-blocking listener");
        let stop = Arc::new(AtomicBool::new(false));
        let frames = Arc::new(Mutex::new(Vec::new()));
        let replies = spec["replies"].as_object().expect("daemon replies").clone();
        let after = spec["after"].as_object().expect("daemon after").clone();
        let state = state.to_path_buf();
        let thread = {
            let stop = Arc::clone(&stop);
            let frames = Arc::clone(&frames);
            thread::spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => serve(stream, &state, &replies, &after, &frames),
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(err) => panic!("fake daemon accept: {err}"),
                    }
                }
            })
        };
        Self {
            stop,
            frames,
            thread: Some(thread),
            path: path.to_path_buf(),
        }
    }

    fn take_frames(&self) -> Vec<Value> {
        let mut frames = self.frames.lock().unwrap_or_else(PoisonError::into_inner);
        frames.drain(..).map(Value::String).collect()
    }
}

impl Drop for FakeDaemon {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            thread.join().expect("fake daemon thread");
        }
        let _ = fs::remove_file(&self.path);
    }
}

fn serve(
    mut stream: UnixStream,
    state: &Path,
    replies: &Map<String, Value>,
    after: &Map<String, Value>,
    frames: &Mutex<Vec<String>>,
) {
    stream.set_nonblocking(false).expect("blocking stream");
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("read timeout");
    let mut header = [0_u8; 4];
    if stream.read_exact(&mut header).is_err() {
        return;
    }
    let mut body = vec![0_u8; u32::from_be_bytes(header) as usize];
    if stream.read_exact(&mut body).is_err() {
        return;
    }
    let text = String::from_utf8(body).expect("frame is UTF-8");
    frames
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(text.clone());
    let request: Value = serde_json::from_str(&text).expect("frame is JSON");
    let verb = request["verb"].as_str().unwrap_or_default();
    let mut reply = replies
        .get(verb)
        .cloned()
        .unwrap_or_else(|| json!({"ok": false, "error": "unknown verb"}));
    let ok = reply["ok"].as_bool().unwrap_or(false);
    let status = state.join("status.json");
    if verb == "status" && ok {
        reply["statusJSON"] = fs::read_to_string(&status).map_or(Value::Null, Value::String);
    }
    if ok && let Some(next) = after.get(verb) {
        fs::write(&status, py_dumps(next)).expect("daemon status update");
    }
    let out = serde_json::to_vec(&reply).expect("reply JSON");
    let len = u32::try_from(out.len()).expect("reply fits a frame");
    let _ = stream.write_all(&len.to_be_bytes());
    let _ = stream.write_all(&out);
}

// -- comparison ---------------------------------------------------------------

/// Runs of identical lines collapse to one: poll loops may poll a different
/// number of times in Rust and in Python.
fn collapse(lines: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for line in lines {
        if out.last() != Some(line) {
            out.push(line.clone());
        }
    }
    out
}

/// The JSON pointer of the first place `actual` and `expected` differ.
fn first_diff(actual: &Value, expected: &Value, at: &str) -> Option<String> {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            let a_keys: Vec<&String> = a.keys().collect();
            let e_keys: Vec<&String> = e.keys().collect();
            if a_keys != e_keys {
                return Some(format!("{at}: keys {a_keys:?} != expected {e_keys:?}"));
            }
            a.iter()
                .find_map(|(key, item)| first_diff(item, &e[key], &format!("{at}/{key}")))
        }
        (Value::Array(a), Value::Array(e)) if a.len() == e.len() => a
            .iter()
            .zip(e)
            .enumerate()
            .find_map(|(index, (item, want))| first_diff(item, want, &format!("{at}/{index}"))),
        _ if actual == expected => None,
        _ => {
            let shorten = |value: &Value| value.to_string().chars().take(300).collect::<String>();
            Some(format!(
                "{at}: {} != expected {}",
                shorten(actual),
                shorten(expected)
            ))
        }
    }
}

#[derive(Default)]
struct Tally {
    compared: usize,
    skipped: usize,
    called: BTreeSet<String>,
    mismatches: Vec<String>,
}

fn run_scenario(sandbox: &Sandbox, fixture: &Value, tally: &mut Tally) {
    let name = fixture["name"].as_str().expect("scenario name");
    let setup = &fixture["setup"];
    sandbox.reset(setup);
    let daemon_spec = &setup["daemon"];
    let config = sandbox.config(
        setup["env"].as_object().expect("env"),
        !daemon_spec.is_null(),
    );
    let mut state = Lifecycle::default();
    let spawned = Arc::clone(&state.spawned);
    let thermal = Arc::new(Thermal::new(config).with_sidecar(Arc::new(
        move |args: &[String]| {
            spawned
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(args.to_vec());
            true
        },
    )));
    let lock = setup["hold_lock"].as_bool().expect("hold_lock").then(|| {
        let file = File::create(&sandbox.lock).expect("fan lock file");
        file.try_lock().expect("hold the external fan lock");
        file
    });
    if let Some(marker) = setup["marker"].as_object() {
        sandbox.write_marker(marker);
    }
    let daemon = (!daemon_spec.is_null())
        .then(|| FakeDaemon::start(&sandbox.socket, &sandbox.state, daemon_spec));
    Sandbox::drain(&sandbox.state.join("calls.log"));
    let calls = fixture["calls"].as_array().expect("calls");
    for (index, call) in calls.iter().enumerate() {
        let function = call["fn"].as_str().expect("fn");
        let Some(result) = dispatch(&thermal, sandbox, &mut state, function, &call["args"]) else {
            assert!(
                !PORTED.contains(&function),
                "{function} is in PORTED but dispatch skipped it"
            );
            tally.skipped += calls.len() - index;
            break;
        };
        tally.compared += 1;
        tally.called.insert(function.to_owned());
        let frames = daemon
            .as_ref()
            .map(FakeDaemon::take_frames)
            .unwrap_or_default();
        let actual = json!({
            "result": sandbox.normalize(result),
            "audit_log": sandbox.audit_lines(),
            "frames": frames,
            "stub_calls": collapse(&sandbox.stub_calls()),
        });
        let expected = json!({
            "result": call["result"],
            "audit_log": call["audit_log"],
            "frames": call["frames"],
            "stub_calls": collapse(call["stub_calls"].as_array().expect("stub_calls")),
        });
        if let Some(diff) = first_diff(&actual, &expected, "") {
            let dump =
                Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("thermal-{name}-{index}.json"));
            let pair = json!({"actual": actual, "expected": expected});
            let _ = fs::write(
                &dump,
                serde_json::to_string_pretty(&pair).unwrap_or_default(),
            );
            tally.mismatches.push(format!(
                "{name} call {index} ({function}) {diff} [{}]",
                dump.display()
            ));
        }
    }
    state.stop_smart();
    drop(state);
    drop(daemon);
    sandbox.install_teardown();
    if let Some(file) = lock {
        file.unlock().expect("release the fan lock");
        drop(file);
        fs::remove_file(&sandbox.lock).expect("remove the fan lock");
    }
}

#[test]
fn thermal_matches_python_fixtures() {
    let fixtures = tools_dir().join("fixtures");
    let index = read_json(&fixtures.join("index.json"));
    let names: Vec<&str> = index["scenarios"]
        .as_array()
        .expect("scenarios")
        .iter()
        .map(|name| name.as_str().expect("scenario name"))
        .collect();
    let mut on_disk: Vec<String> = fs::read_dir(&fixtures)
        .expect("fixtures directory")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .filter(|file| file != "index.json" && file != "pure.json")
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = names.iter().map(|name| format!("{name}.json")).collect();
    listed.sort();
    assert_eq!(on_disk, listed, "index.json and the fixture files disagree");

    let sandbox = Sandbox::new();
    let mut tally = Tally::default();
    for name in &names {
        run_scenario(
            &sandbox,
            &read_json(&fixtures.join(format!("{name}.json"))),
            &mut tally,
        );
    }
    eprintln!(
        "thermal contract: {} calls compared, {} skipped (not ported yet), {} mismatched",
        tally.compared,
        tally.skipped,
        tally.mismatches.len()
    );
    for function in PORTED {
        assert!(
            tally.called.contains(*function),
            "no fixture call reached {function}"
        );
    }
    assert!(
        tally.mismatches.is_empty(),
        "mismatches:\n{}",
        tally.mismatches.join("\n")
    );
    if EXPECT_COMPLETE {
        assert_eq!(tally.skipped, 0, "every fixture function is ported");
    }
}

#[test]
fn smart_policy_matches_python() {
    let pure = read_json(&tools_dir().join("fixtures/pure.json"));
    let sandbox = Sandbox::new();
    let status_json = &pure["smart_target_rpm"]["status_json"];
    sandbox.reset(&json!({
        "files": {"status.json": status_json},
        "sudo": "deny",
        "cli": true,
    }));
    let thermal = Arc::new(Thermal::new(sandbox.config(&Map::new(), false)));
    let controller = |desktop: bool| {
        SmartFanController::new(
            Arc::clone(&thermal),
            SmartFanOptions {
                desktop: Some(desktop),
                ..SmartFanOptions::default()
            },
        )
    };
    for case in pure["smart_levels"].as_array().expect("smart_levels") {
        let smart = controller(case["desktop"].as_bool().expect("desktop"));
        let current = u8::try_from(case["current_level"].as_u64().expect("level")).expect("u8");
        let levels: Vec<u8> = (600_u32..=1000)
            .step_by(5)
            .map(|temp10| smart.desired_level_for_temp(f64::from(temp10) / 10.0, current))
            .collect();
        assert_eq!(json!(levels), case["levels"], "{case}");
    }
    for case in pure["smart_target_rpm"]["cases"].as_array().expect("cases") {
        let smart = controller(case["desktop"].as_bool().expect("desktop"));
        let level = u8::try_from(case["level"].as_u64().expect("level")).expect("u8");
        assert_eq!(
            json!(smart.target_rpm_for_level(level)),
            case["rpm"],
            "{case}"
        );
    }
    assert_eq!(
        sandbox.normalize(controller(false).status()),
        pure["smart_initial_status"]
    );
}
