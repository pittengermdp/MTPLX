//! MLX 0.32.2's Metal kernel headers for `fast::MetalKernel` sources.
//!
//! `fast::MetalKernel` compiles its source at run time with no include path, so
//! a kernel written over MLX's Steel templates cannot `#include` them as the
//! Python runtime's ahead-of-time metallibs do. The headers it needs are
//! vendored byte for byte from the MLX 0.32.2 wheel the runtime venv carries
//! (`metal/mlx/...`, MIT, see `metal/MLX_LICENSE`) and embedded here, and
//! [`inline_headers`] expands a kernel's `#include "mlx/..."` lines into one
//! header string, each file once.
//!
//! MLX itself puts `utils.h` and what it includes (`bf16.h`, `bf16_math.h`,
//! `complex.h`, `defines.h`, `logging.h`) before every custom kernel's source,
//! so those includes are dropped rather than inlined twice.

use crate::{Error, Result};

/// The headers MLX prepends to every `fast::MetalKernel` source.
const PREPENDED_BY_MLX: &[&str] = &[
    "mlx/backend/metal/kernels/utils.h",
    "mlx/backend/metal/kernels/bf16.h",
    "mlx/backend/metal/kernels/bf16_math.h",
    "mlx/backend/metal/kernels/complex.h",
    "mlx/backend/metal/kernels/defines.h",
    "mlx/backend/metal/kernels/logging.h",
];

macro_rules! vendored {
    ($($path:literal),* $(,)?) => {
        &[$(($path, include_str!(concat!("../metal/", $path)))),*]
    };
}

/// The vendored MLX 0.32.2 headers, by include path.
const VENDORED: &[(&str, &str)] = vendored![
    "mlx/backend/metal/kernels/steel/defines.h",
    "mlx/backend/metal/kernels/steel/utils.h",
    "mlx/backend/metal/kernels/steel/utils/type_traits.h",
    "mlx/backend/metal/kernels/steel/utils/integral_constant.h",
    "mlx/backend/metal/kernels/steel/attn/attn.h",
    "mlx/backend/metal/kernels/steel/attn/loader.h",
    "mlx/backend/metal/kernels/steel/attn/mma.h",
    "mlx/backend/metal/kernels/steel/attn/params.h",
    "mlx/backend/metal/kernels/steel/attn/transforms.h",
    "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h",
    "mlx/backend/metal/kernels/steel/gemm/params.h",
    "mlx/backend/metal/kernels/steel/gemm/nax.h",
    "mlx/backend/metal/kernels/steel/gemm/transforms.h",
    "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h",
    "mlx/backend/metal/kernels/quantized_utils.h",
    "mlx/backend/metal/kernels/quantized_nax.h",
    // Read for their `Sigmoid` and `Multiply` functors only
    // (`lut4::kernels::tile_header`), never inlined whole.
    "mlx/backend/metal/kernels/unary_ops.h",
    "mlx/backend/metal/kernels/binary_ops.h",
];

/// One vendored header's text, by its include path.
#[must_use]
pub fn vendored_header(path: &str) -> Option<&'static str> {
    VENDORED
        .iter()
        .find(|(name, _)| *name == path)
        .map(|(_, text)| *text)
}

/// `source` with its `#include "mlx/..."` lines expanded.
///
/// Each line is replaced by that vendored header, itself expanded the same
/// way, each header once (`#pragma once` lines are dropped). Includes of the
/// headers MLX prepends to every custom kernel are dropped; system includes
/// (`<metal_stdlib>`) stay.
///
/// # Errors
///
/// Fails when `source` or a header includes a quoted path that is neither
/// vendored nor prepended by MLX.
pub fn inline_headers(source: &str) -> Result<String> {
    inline_headers_with(source, &[])
}

/// [`inline_headers`], with `extra` naming more headers by include path (a
/// kernel's own header beside its source, say), expanded the same way.
///
/// # Errors
///
/// Fails when a quoted include is neither in `extra`, vendored, nor prepended
/// by MLX.
pub fn inline_headers_with(source: &str, extra: &[(&str, &str)]) -> Result<String> {
    let mut seen = Vec::new();
    let mut out = String::with_capacity(source.len() + 64 * 1024);
    expand(source, extra, &mut seen, &mut out)?;
    Ok(out)
}

fn expand<'a>(
    source: &str,
    extra: &[(&'a str, &'a str)],
    seen: &mut Vec<&'a str>,
    out: &mut String,
) -> Result<()> {
    for line in source.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("#pragma once") {
            continue;
        }
        if let Some(path) = quoted_include(trimmed) {
            if PREPENDED_BY_MLX.contains(&path) {
                continue;
            }
            let (name, text) = extra
                .iter()
                .chain(VENDORED.iter())
                .find(|(name, _)| *name == path)
                .copied()
                .ok_or_else(|| Error::Format(format!("no vendored MLX header {path}")))?;
            if !seen.contains(&name) {
                seen.push(name);
                expand(text, extra, seen, out)?;
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    Ok(())
}

/// The path of a `#include "path"` line, if it is one.
fn quoted_include(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("#include")?.trim_start();
    let rest = rest.strip_prefix('"')?;
    rest.split('"').next()
}

#[cfg(test)]
mod tests {
    use super::{inline_headers, inline_headers_with, vendored_header};

    #[test]
    fn each_header_is_inlined_once_and_prepended_ones_are_dropped() -> crate::Result<()> {
        let source = "#include \"mlx/backend/metal/kernels/utils.h\"\n\
                      #include \"mlx/backend/metal/kernels/steel/attn/attn.h\"\n\
                      #include \"mlx/backend/metal/kernels/steel/attn/attn.h\"\n\
                      kernel_body();\n";
        let text = inline_headers(source)?;
        assert!(!text.contains("#include \""), "a quoted include survived");
        assert!(!text.contains("#pragma once"));
        assert!(text.contains("#include <metal_stdlib>"));
        assert!(text.ends_with("kernel_body();\n"));
        // `BlockMMA` is defined once in attn/mma.h; two inclusions of attn.h
        // must not define it twice.
        assert_eq!(text.matches("struct BlockMMA {").count(), 1);
        assert_eq!(text.matches("struct AttnParams {").count(), 1);
        Ok(())
    }

    #[test]
    fn an_extra_header_is_expanded_with_the_vendored_ones() -> crate::Result<()> {
        let own = "#include \"mlx/backend/metal/kernels/steel/attn/params.h\"\nown();\n";
        let text = inline_headers_with(
            "#include \"mlx/backend/metal/kernels/steel/attn/attn.h\"\n#include \"own.h\"\n",
            &[("own.h", own)],
        )?;
        assert_eq!(text.matches("struct AttnParams {").count(), 1);
        assert!(text.ends_with("own();\n"));
        Ok(())
    }

    #[test]
    fn an_unknown_header_is_an_error() {
        assert!(inline_headers("#include \"mlx/backend/metal/kernels/nope.h\"\n").is_err());
        assert!(vendored_header("mlx/backend/metal/kernels/steel/attn/mma.h").is_some());
    }

    /// The vendored copies are the runtime venv's MLX 0.32.2 headers, byte for
    /// byte, when that venv is on this machine.
    #[test]
    fn vendored_headers_equal_the_runtime_wheel() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let include = std::path::Path::new(&home).join(
            "Library/Application Support/MTPLX/runtime-venv/lib/python3.14/site-packages/mlx/include",
        );
        if !include.is_dir() {
            eprintln!(
                "skipped: no runtime venv MLX headers at {}",
                include.display()
            );
            return;
        }
        for (path, text) in super::VENDORED {
            let wheel = std::fs::read_to_string(include.join(path)).unwrap_or_default();
            assert_eq!(&wheel, text, "{path} differs from the runtime wheel");
        }
    }
}
