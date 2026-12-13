//! The one tensor-unit (NAX) detector, as Python's `nax_detect` has it.
//!
//! Two questions, two functions:
//!
//! * [`tensor_unit_hardware`] is the hardware answer (the GPU generation and
//!   the macOS floor of MLX 0.32.2's `is_nax_available`), read once. Code
//!   that mirrors what MLX itself does on this Mac, such as which kernels
//!   produced the bits an identity test measured, reads this one: MLX does
//!   not know about the rehearsal switch.
//! * [`tensor_units`] is the route gate every lane reads: the hardware answer
//!   unless `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1` asks this Mac to take the path
//!   an M1 to M4 takes. The switch is read on every call.

use std::sync::OnceLock;

use mlx_rs::{Device, DeviceInfoValue};

/// The environment switch that makes [`tensor_units`] answer no on any Mac.
pub const FORCE_FALLBACK: &str = "MTPLX_FORCE_GPU_FAMILY_FALLBACK";

/// The route gate: whether this Mac's GPU has tensor units
/// ([`tensor_unit_hardware`]) and [`FORCE_FALLBACK`] does not ask for the path
/// a GPU without them takes. The switch is read on every call.
#[must_use]
pub fn tensor_units() -> bool {
    !forced_fallback(std::env::var(FORCE_FALLBACK).ok().as_deref()) && tensor_unit_hardware()
}

/// Whether [`FORCE_FALLBACK`]'s value turns the fallback on: `1`, `true`,
/// `on` or `yes`, in any case.
fn forced_fallback(value: Option<&str>) -> bool {
    value
        .is_some_and(|raw| ["1", "true", "on", "yes"].contains(&raw.trim().to_lowercase().as_str()))
}

/// Whether this Mac's GPU has the tensor units MLX's NAX kernels use, decided
/// as MLX 0.32.2's `is_nax_available` decides it: the hardware alone, read
/// once, since MLX picks its kernels by it.
#[must_use]
pub fn tensor_unit_hardware() -> bool {
    static TENSOR_UNITS: OnceLock<bool> = OnceLock::new();
    *TENSOR_UNITS.get_or_init(|| {
        let architecture = Device::gpu().info().ok().and_then(|info| match info.get("architecture") {
            Some(DeviceInfoValue::String(name)) => Some(name.clone()),
            _ => None,
        });
        let macos = std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
            .ok()
            .and_then(|plist| plist_string(&plist, "ProductVersion"));
        matches!((macos, architecture), (Some(macos), Some(architecture)) if tensor_units_for(&macos, &architecture))
    })
}

/// The string after `<key>{key}</key>` in a property list.
fn plist_string(plist: &str, key: &str) -> Option<String> {
    let rest = &plist[plist.find(&format!("<key>{key}</key>"))?..];
    let start = rest.find("<string>")? + "<string>".len();
    let end = start + rest[start..].find("</string>")?;
    Some(rest[start..end].trim().to_owned())
}

/// `is_nax_available`'s parser: macOS 26.2 or newer, and an architecture
/// (`applegpu_g17s`) whose last two digits, the generation, are 17 or more,
/// or 18 for the phone class `p`. Unknown formats are no.
#[must_use]
pub fn tensor_units_for(macos: &str, architecture: &str) -> bool {
    let mut version = macos.trim().split('.');
    let major = version.next().and_then(|major| major.parse::<u32>().ok());
    let minor = version.next().and_then(|minor| {
        let digits: String = minor.chars().take_while(char::is_ascii_digit).collect();
        digits.parse::<u32>().ok()
    });
    let (Some(major), Some(minor)) = (major, minor) else {
        return false;
    };
    if (major, minor) < (26, 2) {
        return false;
    }
    let architecture = architecture.trim().to_ascii_lowercase();
    let [.., tens, ones, class] = architecture.as_bytes() else {
        return false;
    };
    if !tens.is_ascii_digit() || !ones.is_ascii_digit() || !b"pgsd".contains(class) {
        return false;
    }
    let generation = u32::from(tens - b'0') * 10 + u32::from(ones - b'0');
    generation >= if *class == b'p' { 18 } else { 17 }
}

#[cfg(test)]
mod tests {
    use super::{forced_fallback, plist_string, tensor_units_for};

    #[test]
    fn tensor_units_follow_mlx_rules() {
        for (macos, architecture, expected) in [
            ("27.2", "applegpu_g17s", true),
            ("26.2", "applegpu_g17s", true),
            ("26.2.1", "applegpu_g17d", true),
            ("26.3 (beta)", "applegpu_g17g", true),
            ("26.1", "applegpu_g17s", false),
            ("27.2", "applegpu_g14s", false),
            ("27.2", "applegpu_g16g", false),
            ("27.2", "applegpu_g17p", false),
            ("27.2", "applegpu_g18p", true),
            ("27", "applegpu_g17s", false),
            ("27.2", "applegpu_g17x", false),
            ("27.2", "", false),
            ("", "applegpu_g17s", false),
            ("15.6", "applegpu_g17s", false),
            ("26.3", "applegpu_g18d", true),
            ("26.2", "g7", false),
        ] {
            assert_eq!(
                tensor_units_for(macos, architecture),
                expected,
                "{macos} {architecture}"
            );
        }
        let plist = "<dict>\n\t<key>ProductName</key>\n\t<string>macOS</string>\n\t<key>ProductVersion</key>\n\t<string>27.2</string>\n</dict>";
        assert_eq!(
            plist_string(plist, "ProductVersion").as_deref(),
            Some("27.2")
        );
        assert_eq!(plist_string(plist, "BuildVersion"), None);
    }

    #[test]
    fn the_fallback_switch_reads_like_python() {
        for on in ["1", "true", "ON", " yes "] {
            assert!(forced_fallback(Some(on)), "{on}");
        }
        for off in [None, Some(""), Some("0"), Some("off"), Some("2")] {
            assert!(!forced_fallback(off), "{off:?}");
        }
    }
}
