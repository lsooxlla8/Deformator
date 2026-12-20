fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=mps/deformer_mps.m");
        cc::Build::new()
            .file("mps/deformer_mps.m")
            .flag("-fobjc-arc")
            .flag("-O3")
            .flag("-Wno-deprecated-declarations")
            .compile("deformer_mps");

        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShadersGraph");
    }
}
