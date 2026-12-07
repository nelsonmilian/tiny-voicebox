fn main() {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("clang")
            .arg("--print-resource-dir")
            .output()
        {
            if out.status.success() {
                let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let darwin_lib = std::path::Path::new(&dir).join("lib").join("darwin");
                if darwin_lib.join("libclang_rt.osx.a").is_file() {
                    println!("cargo:rustc-link-search=native={}", darwin_lib.display());
                    println!("cargo:rustc-link-lib=static=clang_rt.osx");
                }
            }
        }
    }
}
