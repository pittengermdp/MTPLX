//! Compiles the recorder of the native engine (`native/engine`, the sources the Python runtime's `mtplx._engine` is
//! made of) with this crate's bridge, against the headers of the MLX the workspace links.

use std::env;
use std::path::PathBuf;

/// The native engine's recorder and its sealed-program executor.
const ENGINE_SOURCES: [&str; 8] = [
    "history_rows.cpp",
    "kernels.mm",
    "recorder.mm",
    "executor.mm",
    "limits.mm",
    "ple_ssd.mm",
    "v3_metal_registry.mm",
    "v3_round_builder.mm",
];

fn main() {
    let manifest =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let engine = manifest.join("../../../native/engine");
    let bridge = manifest.join("native");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={}", bridge.display());
    println!(
        "cargo::rerun-if-changed={}",
        engine.join("engine.h").display()
    );

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .flag("-fobjc-arc")
        .flag("-fvisibility=hidden")
        .opt_level(3)
        .include(&engine)
        .include(&bridge);
    // The bridge reads MLX's array layout directly, so it must see the headers libmlx was built from. As system
    // headers, their warnings stay out of this build.
    let include =
        env::var_os("DEP_MLX_INCLUDE").expect("mlx-sys publishes its include directories");
    for dir in env::split_paths(&include) {
        build.flag("-isystem").flag(dir);
    }
    if let Ok(defines) = env::var("DEP_MLX_DEFINES") {
        for name in defines.split([',', ' ']).filter(|name| !name.is_empty()) {
            build.define(name, None);
        }
    }
    for source in ENGINE_SOURCES {
        let path = engine.join(source);
        println!("cargo::rerun-if-changed={}", path.display());
        build.file(path);
    }
    build.file(bridge.join("bridge.mm"));
    build.file(bridge.join("engine_executor.mm"));
    build.compile("mtplx_replay_native");

    for framework in ["Metal", "Foundation", "IOKit", "CoreFoundation"] {
        println!("cargo::rustc-link-lib=framework={framework}");
    }
    println!("cargo::rustc-link-lib=c++");
    if let Some(dir) = env::var_os("DEP_MLX_LIB_DIR") {
        let dir = dir.to_str().expect("DEP_MLX_LIB_DIR is not UTF-8");
        println!("cargo::rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
