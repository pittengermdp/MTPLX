//! The GPU's P-state ladder, the port of Python's `GPUPState` and
//! `GPUPStateTable` (`mtplx/overdrive.py`): the operating points the
//! `IORegistry`'s `pmgr` node advertises and the Overdrive tiers derived from
//! them.

use std::sync::OnceLock;

use regex::Regex;

use crate::audit::round_i64;

/// One active GPU DVFS operating point, 1-indexed to match `IOReport`'s
/// `P1`..`PN`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPState {
    /// The state's index, from 1.
    pub index: u32,
    /// Its frequency.
    pub freq_mhz: u32,
    /// Its voltage.
    pub voltage_mv: u32,
}

/// The hardware-discovered P-state ladder and the Overdrive tiers derived
/// from it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuPStateTable {
    /// The ladder, slowest first.
    pub pstates: Vec<GpuPState>,
    /// The floor tier's frequency.
    pub floor_freq_mhz: Option<u32>,
    /// The mid tier's frequency.
    pub mid_freq_mhz: Option<u32>,
    /// The max tier's frequency.
    pub max_freq_mhz: Option<u32>,
    /// The `pmgr` property the ladder was read from.
    pub source_property: Option<String>,
    /// The lowest frequency, when it differs from the first state's.
    pub min_freq_mhz: Option<u32>,
    /// The frequency below which the firmware's clamp (CLTM) counts.
    pub cltm_floor_freq_mhz: Option<u32>,
}

/// `IOReport` `GPUPH` state names that mean the GPU is idle.
const IDLE_STATE_NAMES: [&str; 4] = ["OFF", "IDLE", "DOWN", "P0"];

impl GpuPStateTable {
    /// Python's `_EMPTY_PSTATE_TABLE`: no ladder, no tiers.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Whether any P-state was found.
    #[must_use]
    pub fn available(&self) -> bool {
        !self.pstates.is_empty()
    }

    /// The lowest frequency: `min_freq_mhz`, else the first state's.
    #[must_use]
    pub fn resolved_min_freq_mhz(&self) -> Option<u32> {
        self.min_freq_mhz
            .or_else(|| self.pstates.first().map(|state| state.freq_mhz))
    }

    /// The CLTM floor: `cltm_floor_freq_mhz`, else the floor tier.
    #[must_use]
    pub fn resolved_cltm_floor_freq_mhz(&self) -> Option<u32> {
        self.cltm_floor_freq_mhz.or(self.floor_freq_mhz)
    }

    /// The ladder as `(freq_mhz, voltage_mv)` pairs.
    #[must_use]
    pub fn as_pairs(&self) -> Vec<(u32, u32)> {
        self.pstates
            .iter()
            .map(|state| (state.freq_mhz, state.voltage_mv))
            .collect()
    }

    /// Map an `IOReport` `GPUPH` state name (`OFF`, `P1`..`PN`, or a label
    /// carrying `<n> MHz`) to its frequency; 0 for the idle states.
    ///
    /// # Panics
    ///
    /// Never: the two patterns are constant and valid.
    #[must_use]
    pub fn freq_for_state_name(&self, state_name: &str) -> Option<u32> {
        static PSTATE_INDEX: OnceLock<Regex> = OnceLock::new();
        static MHZ_LABEL: OnceLock<Regex> = OnceLock::new();
        let clean = state_name.trim();
        if clean.is_empty() {
            return None;
        }
        if IDLE_STATE_NAMES.contains(&clean.to_uppercase().as_str()) {
            return Some(0);
        }
        let index =
            PSTATE_INDEX.get_or_init(|| Regex::new(r"(?i)^[PVF](\d+)$").expect("a valid pattern"));
        if let Some(found) = index.captures(clean) {
            let index: usize = found[1].parse().ok()?;
            return (1..=self.pstates.len())
                .contains(&index)
                .then(|| self.pstates[index - 1].freq_mhz);
        }
        let label = MHZ_LABEL
            .get_or_init(|| Regex::new(r"(?i)(\d+(?:\.\d+)?)\s*mhz").expect("a valid pattern"));
        let found = label.captures(clean)?;
        let mhz: f64 = found[1].parse().ok()?;
        u32::try_from(round_i64(mhz)).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ladder() -> GpuPStateTable {
        GpuPStateTable {
            pstates: vec![
                GpuPState {
                    index: 1,
                    freq_mhz: 338,
                    voltage_mv: 600,
                },
                GpuPState {
                    index: 2,
                    freq_mhz: 618,
                    voltage_mv: 650,
                },
                GpuPState {
                    index: 3,
                    freq_mhz: 1398,
                    voltage_mv: 900,
                },
            ],
            floor_freq_mhz: Some(618),
            mid_freq_mhz: Some(1000),
            max_freq_mhz: Some(1398),
            ..GpuPStateTable::default()
        }
    }

    #[test]
    fn state_names_map_as_python() {
        let table = ladder();
        for (name, freq) in [
            ("", None),
            (" off ", Some(0)),
            ("P0", Some(0)),
            ("p2", Some(618)),
            ("V3", Some(1398)),
            ("P4", None),
            ("P0x", None),
            ("1338.5 MHz", Some(1338)),
            ("1339.5mhz", Some(1340)),
            ("busy", None),
        ] {
            assert_eq!(table.freq_for_state_name(name), freq, "{name:?}");
        }
    }

    #[test]
    fn resolved_tiers_fall_back_as_python() {
        let mut table = ladder();
        assert_eq!(table.resolved_min_freq_mhz(), Some(338));
        assert_eq!(table.resolved_cltm_floor_freq_mhz(), Some(618));
        table.min_freq_mhz = Some(300);
        table.cltm_floor_freq_mhz = Some(500);
        assert_eq!(table.resolved_min_freq_mhz(), Some(300));
        assert_eq!(table.resolved_cltm_floor_freq_mhz(), Some(500));
        assert_eq!(GpuPStateTable::empty().resolved_min_freq_mhz(), None);
        assert!(!GpuPStateTable::empty().available());
        assert_eq!(ladder().as_pairs()[1], (618, 650));
    }
}
