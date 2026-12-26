use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=metal/metal_bridge.mm");
    println!("cargo:rerun-if-changed=metal/kernels.metal");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("metal_bridge.o");
    let lib_path = out_dir.join("libsemvm_metal.a");

    let status = Command::new("clang++")
        .args([
            "-std=c++17",
            "-O3",
            "-x",
            "objective-c++",
            "-fobjc-arc",
            "-c",
            "metal/metal_bridge.mm",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang++");
    assert!(status.success(), "clang++ failed compiling metal_bridge.mm");

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed archiving libsemvm_metal.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=semvm_metal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=sqlite3");
}
