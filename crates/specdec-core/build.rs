fn main() {
    println!("cargo:rerun-if-env-changed=SPECDEC_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CPP_FFI");

    if std::env::var_os("CARGO_FEATURE_CPP_FFI").is_some() {
        if let Ok(lib_dir) = std::env::var("SPECDEC_LIB_DIR") {
            println!("cargo:rustc-link-search=native={lib_dir}");
            println!("cargo:rustc-link-lib=static=specdec_engine");
            println!("cargo:rustc-link-lib=stdc++");
        }
    }
}
