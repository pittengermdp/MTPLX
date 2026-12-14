//! The fan mode switch's Overdrive branches, ported from Python's route
//! tests (`test_p1_2_overdrive_resolves_from_fan_mode_and_transitions_live_governor`,
//! `test_r2_p1_2_fan_mode_overdrive_transitions_balanced_governor_to_max`,
//! `test_fan_mode_max_routes_through_overdrive_pin_max_fans_during_balanced`).
//!
//! The governors are real ones over fake hardware: an injected fan writer,
//! telemetry, power readers and a `pmset` runner answered in-process. The
//! switch's own verified max and auto go to the contract suite's stub
//! `ThermalForge` CLI, which never touches a fan. `HOME`, `PATH`, the audit log
//! and the fan lock all point into a temporary directory.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use mtplx_thermal::modes::GovernorFactory;
use mtplx_thermal::power_mode::PmsetRunner;
use mtplx_thermal::{
    Config, FanMode, FanModeChange, FanModes, FanTarget, GovernorOptions, GpuPStateTable,
    OVERDRIVE_UNAVAILABLE, OverdriveGovernor, OverdriveMode, PowerModeController, PowerModeOptions,
    SmartFanController, SmartFanOptions, Thermal, ThermalTelemetry,
};
use serde_json::{Value, json};

const AUTO: &str = r#"{"fans": [{"actual_rpm": 2315, "index": 0, "max_rpm": 5349, "min_rpm": 1350, "mode": "auto", "target_rpm": 2317}, {"actual_rpm": 2290, "index": 1, "max_rpm": 5349, "min_rpm": 1350, "mode": "auto", "target_rpm": 2317}], "temperatures": {"TCMb": 71, "TCMz": 74.5, "Tp01": 80, "TG0p": 66}}"#;
const MAX_RAMPED: &str = r#"{"fans": [{"actual_rpm": 5200, "index": 0, "max_rpm": 5349, "min_rpm": 1350, "mode": "manual", "target_rpm": 5349}, {"actual_rpm": 5150, "index": 1, "max_rpm": 5349, "min_rpm": 1350, "mode": "manual", "target_rpm": 5349}], "temperatures": {"TCMb": 71, "TCMz": 74.5, "Tp01": 80, "TG0p": 66}}"#;
const REFUSED: &str = "Overdrive governor owns fan control while active; \
                       SmartFanController fan writes are fenced.";

fn lock<T>(shared: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

fn tools_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/contract/thermal")
}

/// A temporary home with the stub CLI installed, the fake hardware every
/// governor shares, and what each governor wrote.
struct Sandbox {
    _dir: tempfile::TempDir,
    state: PathBuf,
    thermal: Arc<Thermal>,
    config: Arc<Config>,
    /// Fan commands, from every governor, in order.
    fans: Arc<Mutex<Vec<String>>>,
    /// Log lines, from every governor, in order.
    logs: Arc<Mutex<Vec<String>>>,
    /// Whether the factory's governors run on a supported Mac.
    supported: Arc<AtomicBool>,
    /// The governors the factory built, in order.
    built: Arc<Mutex<Vec<Arc<OverdriveGovernor>>>>,
}

impl Sandbox {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = fs::canonicalize(dir.path()).expect("canonical tempdir");
        let home = root.join("home");
        let bin = root.join("bin");
        let state = root.join("state");
        let cli = home.join(".mtplx/bin/thermalforge");
        for path in [
            &home,
            &bin,
            &state,
            &cli.parent().expect("cli dir").to_path_buf(),
        ] {
            fs::create_dir_all(path).expect("sandbox directory");
        }
        fs::copy(tools_dir().join("stub/thermalforge"), &cli).expect("stub thermalforge");
        fs::write(
            cli.parent().expect("cli dir").join("stub-state-dir"),
            state.display().to_string(),
        )
        .expect("stub pointer");
        fs::copy(tools_dir().join("stub/sudo"), bin.join("sudo")).expect("stub sudo");
        fs::write(bin.join("stub-state-dir"), state.display().to_string()).expect("stub pointer");
        fs::write(state.join("sudo.mode"), "ok").expect("sudo mode");
        fs::write(state.join("status.json"), AUTO).expect("status");
        fs::write(state.join("after-max.json"), MAX_RAMPED).expect("after max");
        fs::write(state.join("after-auto.json"), AUTO).expect("after auto");
        let vars: HashMap<&str, String> = HashMap::from([
            ("HOME", home.display().to_string()),
            ("PATH", format!("{}:/usr/bin:/bin", bin.display())),
            (
                "MTPLX_THERMAL_CONTROL_LOG",
                root.join("thermal-control.log").display().to_string(),
            ),
            (
                "MTPLX_FAN_LOCK_PATH",
                root.join("locks/thermalforge-max.lock")
                    .display()
                    .to_string(),
            ),
            ("MTPLX_DESKTOP_MAC", "0".to_owned()),
        ]);
        let mut config = Config::from_lookup(|key| vars.get(key).cloned());
        config.daemon_socket = root.join("no-daemon.sock");
        config.legacy_daemon_socket = root.join("no-legacy.sock");
        assert!(
            config.thermalforge_path().starts_with(&root),
            "stub CLI outside the sandbox"
        );
        assert!(
            config.max_marker_path().starts_with(&root),
            "marker outside the sandbox"
        );
        let config = Arc::new(config);
        Self {
            _dir: dir,
            state,
            thermal: Arc::new(Thermal::new((*config).clone())),
            config,
            fans: Arc::default(),
            logs: Arc::default(),
            supported: Arc::new(AtomicBool::new(true)),
            built: Arc::default(),
        }
    }

    /// The stub CLI's calls so far (`max`, `auto`, `status`, ...).
    fn cli_verbs(&self) -> Vec<String> {
        fs::read_to_string(self.state.join("calls.log"))
            .unwrap_or_default()
            .lines()
            .filter_map(|line| line.split_whitespace().next().map(str::to_owned))
            .filter(|verb| verb == "max" || verb == "auto")
            .collect()
    }

    fn last_fan(&self) -> Option<String> {
        lock(&self.fans).last().cloned()
    }

    fn logged(&self, needle: &str) -> bool {
        lock(&self.logs).iter().any(|line| line.contains(needle))
    }

    /// A governor in `mode` over the fake hardware: a `MacBook Pro` with a fan
    /// controller and High Power Mode, or a `MacBook Air` when `supported` is
    /// off.
    fn governor(&self, mode: OverdriveMode, pin_max_fans: bool) -> Arc<OverdriveGovernor> {
        let fans = Arc::clone(&self.fans);
        let logs = Arc::clone(&self.logs);
        let log: Arc<dyn Fn(&str) + Send + Sync> =
            Arc::new(move |line: &str| lock(&logs).push(line.to_owned()));
        let pmset = Arc::new(Mutex::new((0_i64, 1_i64)));
        let runner_state = Arc::clone(&pmset);
        let power = Arc::new(PowerModeController::new(
            Arc::clone(&self.config),
            PowerModeOptions {
                log: Some(Arc::clone(&log)),
                backup_path: Some(
                    self.config
                        .home
                        .join(".mtplx")
                        .join("overdrive-power-backup.json"),
                ),
                recover_on_init: true,
                manage_battery: true,
                iokit_powermodes: Some({
                    let pmset = Arc::clone(&pmset);
                    Arc::new(move || {
                        let (ac, battery) = *lock(&pmset);
                        (Some(ac), Some(battery))
                    })
                }),
                power_source: Some(Arc::new(|| Some("ac".to_owned()))),
                runner: Some(fake_pmset(runner_state)),
                ..PowerModeOptions::default()
            },
        ));
        let supported = self.supported.load(Ordering::SeqCst);
        let options = GovernorOptions {
            pstates: Some(GpuPStateTable::empty()),
            chassis_class: Some(
                if supported {
                    "macbook_pro"
                } else {
                    "macbook_air"
                }
                .to_owned(),
            ),
            fan_controller_available: Some(true),
            telemetry_reader: Some(Arc::new(|| ThermalTelemetry {
                die_temp_c: Some(70.0),
                fan_rpm: Some(5200),
                fan_count: Some(2),
                fan_min_rpm: Some(1350),
                fan_max_rpm: Some(5349),
                fan_mode: Some("manual".to_owned()),
                temp_sensor: Some("Tp01".to_owned()),
                source: "fake".to_owned(),
                ..ThermalTelemetry::unavailable()
            })),
            fan_setter: Some(Arc::new(move |target: FanTarget| {
                lock(&fans).push(match target {
                    FanTarget::Max => "max".to_owned(),
                    FanTarget::Auto => "auto".to_owned(),
                    FanTarget::Rpm(rpm) => rpm.to_string(),
                });
                true
            })),
            freq_reader: Some(Arc::new(|| Some(1200))),
            cltm_reader: Some(Arc::new(|| (Some(0.0), None))),
            power_mode: Some(power),
            clock: Some(Arc::new(|| 1000.0)),
            wall_clock: Some(Arc::new(|| 1_800_000_000.0)),
            poll_interval_s: 3600.0,
            thermal_pressure_reader: Some(Arc::new(|| "nominal".to_owned())),
            gpu_power_reader: Some(Arc::new(|| Some(21.456))),
            package_power_reader: Some(Arc::new(|| Some(35.0))),
            manage_battery_powermode: true,
            env: Some(Arc::new(|_: &str| None)),
            log: Some(log),
            platform: Some("darwin".to_owned()),
            pin_max_fans,
            ..GovernorOptions::default()
        };
        Arc::new(OverdriveGovernor::new(
            mode,
            Arc::clone(&self.thermal),
            options,
        ))
    }

    /// The factory the switch builds replacements with; each one is kept.
    fn factory(self: &Arc<Self>) -> GovernorFactory {
        let sandbox = Arc::clone(self);
        Arc::new(move |mode, pin| {
            let governor = sandbox.governor(mode, pin);
            lock(&sandbox.built).push(Arc::clone(&governor));
            governor
        })
    }

    fn modes(self: &Arc<Self>, mode: FanMode, governor: &Arc<OverdriveGovernor>) -> FanModes {
        let smart = SmartFanController::new(
            Arc::clone(&self.thermal),
            SmartFanOptions {
                desktop: Some(false),
                ..SmartFanOptions::default()
            },
        );
        FanModes::with_overdrive(
            Arc::clone(&self.thermal),
            smart,
            mode,
            Arc::clone(governor),
            self.factory(),
        )
    }
}

/// `pmset` answered from `(ac, battery)` power modes: High Power Mode is
/// supported and every `sudo -n pmset` write lands.
fn fake_pmset(modes: Arc<Mutex<(i64, i64)>>) -> PmsetRunner {
    Arc::new(move |argv: &[String], _timeout: Duration| {
        let args: Vec<&str> = argv.iter().map(String::as_str).collect();
        let mut modes = lock(&modes);
        let stdout = match args.as_slice() {
            ["sudo", "-n", "/usr/bin/pmset", flag, "powermode", target] => {
                let target = target.parse().unwrap_or_default();
                if *flag == "-b" {
                    modes.1 = target;
                } else {
                    modes.0 = target;
                }
                String::new()
            }
            ["/usr/bin/pmset", "-g", "cap"] => {
                "Capabilities for AC Power:\n displaysleep\n highpowermode\n".to_owned()
            }
            ["/usr/bin/pmset", "-g", "custom"] => format!(
                "Battery Power:\n powermode            {}\nAC Power:\n powermode            {}\n",
                modes.1, modes.0
            ),
            _ => panic!("unexpected command {argv:?}"),
        };
        json!({"returncode": 0, "stdout": stdout, "stderr": ""})
    })
}

fn switch(mode: FanMode) -> FanModeChange {
    FanModeChange {
        mode,
        require_actual_ramp: false,
        timeout_s: None,
    }
}

fn current(modes: &FanModes) -> Arc<OverdriveGovernor> {
    modes.overdrive().expect("a governor")
}

#[test]
fn overdrive_without_a_governor_is_unavailable_and_restores() {
    let sandbox = Arc::new(Sandbox::new());
    let smart = SmartFanController::new(
        Arc::clone(&sandbox.thermal),
        SmartFanOptions {
            desktop: Some(false),
            ..SmartFanOptions::default()
        },
    );
    let modes = FanModes::new(Arc::clone(&sandbox.thermal), smart, FanMode::Default);
    let answer = modes.change(&switch(FanMode::Overdrive));
    assert_eq!(answer["verified"], false);
    assert_eq!(answer["current_mode"], Value::Null);
    assert_eq!(
        answer["result"],
        json!({
            "ok": false,
            "profile": "default",
            "overdrive_mode": "off",
            "overdrive_started": false,
            "message": OVERDRIVE_UNAVAILABLE,
        })
    );
    assert_eq!(modes.mode(), FanMode::Default);
    assert_eq!(
        sandbox.cli_verbs(),
        ["max", "auto"],
        "pinned, then restored"
    );
    modes.smart().shutdown();
}

#[test]
fn overdrive_fails_closed_when_the_new_governor_stays_off() {
    let sandbox = Arc::new(Sandbox::new());
    let off = sandbox.governor(OverdriveMode::Off, false);
    let modes = sandbox.modes(FanMode::Default, &off);
    assert!(!modes.smart_fenced());
    sandbox.supported.store(false, Ordering::SeqCst);
    let answer = modes.change(&switch(FanMode::Overdrive));
    let failed = lock(&sandbox.built).last().cloned().expect("a replacement");
    let reason = failed.reason().expect("why it is unsupported");
    assert_eq!(answer["verified"], false);
    assert_eq!(answer["current_mode"], Value::Null);
    assert_eq!(
        answer["result"],
        json!({
            "ok": false,
            "profile": "default",
            "overdrive_mode": "off",
            "overdrive_started": false,
            "message": format!("Overdrive governor failed to activate: {reason}"),
        })
    );
    assert_eq!(modes.mode(), FanMode::Default);
    assert_eq!(modes.overdrive_mode(), OverdriveMode::Off);
    assert!(
        Arc::ptr_eq(&current(&modes), &off),
        "the old governor stays"
    );
    assert_eq!(
        sandbox.cli_verbs(),
        ["max", "auto"],
        "pinned, then restored"
    );
    assert!(!modes.smart_fenced());
    modes.smart().shutdown();
}

#[test]
fn overdrive_starts_a_max_governor_that_then_owns_the_fans() {
    let sandbox = Arc::new(Sandbox::new());
    let off = sandbox.governor(OverdriveMode::Off, false);
    let modes = sandbox.modes(FanMode::Default, &off);
    let answer = modes.change(&switch(FanMode::Overdrive));
    assert_eq!(answer["verified"], true, "{answer}");
    assert_eq!(answer["current_mode"], "overdrive");
    assert_eq!(answer["result"]["overdrive_mode"], "max");
    assert_eq!(answer["result"]["overdrive_started"], true);
    let max = current(&modes);
    assert!(!Arc::ptr_eq(&max, &off), "replaced");
    assert_eq!(max.mode(), OverdriveMode::Max);
    assert!(max.pin_max_fans());
    assert_eq!(modes.mode(), FanMode::Overdrive);
    assert_eq!(modes.overdrive_mode(), OverdriveMode::Max);
    assert!(
        modes.smart_fenced(),
        "smart leases fenced while it owns the fans"
    );
    assert_eq!(sandbox.last_fan().as_deref(), Some("max"));

    // Asking again answers flat, from the governor.
    let again = modes.change(&switch(FanMode::Overdrive));
    assert_eq!(again["verified"], true);
    assert_eq!(again["profile"], "overdrive");
    assert_eq!(again["overdrive_mode"], "max");
    assert_eq!(
        again["message"],
        "Overdrive fan mode already active via Overdrive governor."
    );
    assert!(again.get("result").is_none());

    // Every other mode is refused while a max governor holds the fans.
    for mode in [FanMode::Smart, FanMode::Max, FanMode::Default] {
        let refused = modes.change(&switch(mode));
        assert_eq!(refused["verified"], false, "{mode:?}");
        assert_eq!(refused["current_mode"], "overdrive", "{mode:?}");
        assert_eq!(refused["message"], REFUSED, "{mode:?}");
    }
    let modes = Arc::new(modes);
    assert!(modes.begin_lease("r1").is_none(), "fenced");
    assert_eq!(modes.mode(), FanMode::Overdrive);

    modes.stop_overdrive("server_shutdown");
    assert_eq!(
        sandbox.last_fan().as_deref(),
        Some("auto"),
        "released on shutdown"
    );
    modes.smart().shutdown();
}

#[test]
fn a_balanced_governor_pins_and_releases_max_fans() {
    let sandbox = Arc::new(Sandbox::new());
    let balanced = sandbox.governor(OverdriveMode::Balanced, false);
    assert!(balanced.start());
    let modes = sandbox.modes(FanMode::Smart, &balanced);
    assert!(modes.smart_fenced(), "fenced from the start");
    assert_ne!(sandbox.last_fan().as_deref(), Some("max"));

    let pinned = modes.change(&switch(FanMode::Max));
    assert_eq!(
        pinned["message"], "Max fans pinned via Overdrive governor.",
        "{pinned}"
    );
    assert_eq!(pinned["verified"], true);
    assert_eq!(pinned["ok"], true);
    assert_eq!(pinned["profile"], "performance");
    assert_eq!(pinned["current_mode"], "max");
    assert!(balanced.pin_max_fans());
    assert_eq!(sandbox.last_fan().as_deref(), Some("max"));
    assert_eq!(modes.mode(), FanMode::Max);
    assert!(
        sandbox.cli_verbs().is_empty(),
        "routed through the governor"
    );

    let released = modes.change(&switch(FanMode::Default));
    assert_eq!(
        released["message"],
        "Released max fan pin back to Balanced Overdrive fan curve."
    );
    assert_eq!(released["verified"], true);
    assert_eq!(released["profile"], "default");
    assert_eq!(released["current_mode"], "default");
    assert!(!balanced.pin_max_fans());
    assert_ne!(sandbox.last_fan().as_deref(), Some("max"));
    assert_eq!(modes.mode(), FanMode::Default);

    // Unpinned, smart is refused like any other mode.
    let refused = modes.change(&switch(FanMode::Smart));
    assert_eq!(refused["message"], REFUSED);
    assert_eq!(refused["current_mode"], "default");
    assert!(modes.smart_fenced());
    modes.stop_overdrive("server_shutdown");
    modes.smart().shutdown();
}

#[test]
fn a_failed_max_replacement_leaves_the_balanced_governor_running() {
    let sandbox = Arc::new(Sandbox::new());
    let balanced = sandbox.governor(OverdriveMode::Balanced, false);
    assert!(balanced.start());
    let modes = sandbox.modes(FanMode::Default, &balanced);
    assert_eq!(modes.overdrive_mode(), OverdriveMode::Balanced);

    sandbox.supported.store(false, Ordering::SeqCst);
    let writes = lock(&sandbox.fans).len();
    let failed = modes.change(&switch(FanMode::Overdrive));
    assert_eq!(failed["verified"], false, "{failed}");
    let after = lock(&sandbox.fans)[writes..].to_vec();
    assert!(
        after.last().is_some_and(|rpm| rpm.parse::<i64>().is_ok()),
        "the balanced curve rewritten over the switch's max: {after:?}"
    );
    assert_eq!(failed["result"]["overdrive_mode"], "balanced");
    assert_eq!(failed["result"]["profile"], "default");
    assert!(Arc::ptr_eq(&current(&modes), &balanced));
    assert_eq!(modes.overdrive_mode(), OverdriveMode::Balanced);
    assert!(balanced.owns_fans());
    assert!(!balanced.pin_max_fans(), "the pin it had is put back");
    assert!(!sandbox.logged("replacement handoff"), "not stopped");
    assert_eq!(
        sandbox.cli_verbs(),
        ["max"],
        "no restore while it owns the fans"
    );

    let pinned = modes.change(&switch(FanMode::Max));
    assert_eq!(pinned["verified"], true);
    assert_eq!(pinned["current_mode"], "max");
    assert!(balanced.pin_max_fans());
    assert_eq!(current(&modes).mode(), OverdriveMode::Balanced);

    sandbox.supported.store(true, Ordering::SeqCst);
    let ok = modes.change(&switch(FanMode::Overdrive));
    assert_eq!(ok["verified"], true, "{ok}");
    assert_eq!(ok["current_mode"], "overdrive");
    let max = current(&modes);
    assert!(!Arc::ptr_eq(&max, &balanced));
    assert_eq!(max.mode(), OverdriveMode::Max);
    assert_eq!(modes.overdrive_mode(), OverdriveMode::Max);
    assert_eq!(modes.mode(), FanMode::Overdrive);
    assert!(
        sandbox
            .logged("preserving max fans and power mode across replacement handoff (mode_change)"),
        "the balanced governor handed over"
    );
    modes.stop_overdrive("server_shutdown");
    modes.smart().shutdown();
}

#[test]
fn max_without_an_owning_governor_turns_overdrive_off() {
    let sandbox = Arc::new(Sandbox::new());
    sandbox.supported.store(false, Ordering::SeqCst);
    let idle = sandbox.governor(OverdriveMode::Max, true);
    assert!(!idle.start(), "telemetry-only on an unsupported Mac");
    let modes = sandbox.modes(FanMode::Default, &idle);
    assert_eq!(modes.overdrive_mode(), OverdriveMode::Max);
    assert!(!modes.smart_fenced());
    let answer = modes.change(&switch(FanMode::Max));
    assert_eq!(answer["verified"], true, "{answer}");
    assert_eq!(answer["current_mode"], "max");
    assert_eq!(modes.mode(), FanMode::Max);
    assert_eq!(modes.overdrive_mode(), OverdriveMode::Off);
    assert_eq!(sandbox.cli_verbs(), ["max"]);
    modes.smart().shutdown();
}
