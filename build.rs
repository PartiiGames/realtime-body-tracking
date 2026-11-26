// Apple targets: feature `camera` compiles the AVFoundation capture shim (src/apple/capture.m), feature `coreml` the
// Core ML shim (src/apple/coreml.m).
fn main() {
    println!("cargo:rerun-if-changed=src/apple/capture.m");
    println!("cargo:rerun-if-changed=src/apple/coreml.m");
    let apple = std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple");
    if !apple {
        return;
    }
    if std::env::var_os("CARGO_FEATURE_CAMERA").is_some() {
        #[cfg(feature = "camera")]
        cc::Build::new().file("src/apple/capture.m").flag("-fobjc-arc").flag("-Wall").compile("pose_capture");
        for f in ["AVFoundation", "CoreMedia", "CoreVideo", "Foundation"] {
            println!("cargo:rustc-link-lib=framework={f}");
        }
    }
    if std::env::var_os("CARGO_FEATURE_COREML").is_some() {
        #[cfg(feature = "coreml")]
        cc::Build::new().file("src/apple/coreml.m").flag("-fobjc-arc").flag("-Wall").compile("pose_coreml");
        for f in ["CoreML", "CoreVideo", "Accelerate", "Foundation"] {
            println!("cargo:rustc-link-lib=framework={f}");
        }
    }
}
