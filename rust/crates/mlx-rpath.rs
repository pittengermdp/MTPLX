fn main() {
    println!("cargo::rerun-if-changed=../mlx-rpath.rs");
    if let Some(dir) = std::env::var_os("DEP_MLX_LIB_DIR") {
        let dir = dir.to_str().expect("DEP_MLX_LIB_DIR is not UTF-8");
        println!("cargo::rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
