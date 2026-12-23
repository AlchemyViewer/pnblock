//! `cargo xtask wasm`: builds the JavaScript package of `wasm/`.
//!
//! The crate is built in the `wasm` profile (release with fat LTO) for
//! wasm32-unknown-unknown with simd128. WebAssembly has no way to choose at
//! run time, so the build turns it on, and every current browser and Node
//! runs it. The build leaves out the searches of `Effort::Reference`, which
//! the package has no name for (`pnblock_without_reference`, in
//! `src/encode/effort.rs`). wasm-bindgen then writes the JavaScript and TypeScript around
//! the module for `--target web`, which browsers, workers, bundlers and Node
//! all load, leaving out the name and producers sections.
//!
//! It is built twice: whole, as the package's `pnblock.js`, and without its
//! `encode` feature, as `decode.js`, which leaves the encoders out of what a
//! page fetches. The package's `package.json`, README and licences go
//! beside them.
//!
//! `cargo xtask wasm --unstable-rdo` builds the whole module with RDO (the
//! crate's `unstable-rdo` feature).
//!
//! `cargo xtask wasm --test` then runs the package's Node tests,
//! `wasm/tests/*.test.mjs`, on it, telling them whether it has RDO
//! (`PNBLOCK_WASM_RDO`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "wasm32-unknown-unknown";

pub(crate) fn run(args: &[&str], root: &Path) -> Result<(), String> {
    let mut out = None;
    let mut test = false;
    let mut rdo = false;
    let mut args = args.iter();
    while let Some(&arg) = args.next() {
        match arg {
            "--out" => {
                let dir = args.next().ok_or("--out needs a directory")?;
                out = Some(absolute(Path::new(dir))?);
            }
            "--test" => test = true,
            "--unstable-rdo" => rdo = true,
            _ => return Err(format!("wasm: unknown argument {arg}")),
        }
    }
    let target = target_dir(root)?;
    let out = out.unwrap_or_else(|| target.join("wasm").join("pkg"));
    let crate_dir = root.join("wasm");

    let version = locked_version(root, "wasm-bindgen")?;
    check_wasm_bindgen(&version)?;
    fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    // Each build writes the same file, which wasm-bindgen reads before the
    // next.
    let wasm = target.join(TARGET).join("wasm").join("pnblock_wasm.wasm");
    for (name, whole) in [("pnblock", true), ("decode", false)] {
        build(root, &target, whole, rdo)?;
        bindgen(&wasm, &out, name)?;
    }

    let package = package_json(&locked_version(root, "pnblock-wasm")?);
    let path = out.join("package.json");
    fs::write(&path, package).map_err(|e| format!("{}: {e}", path.display()))?;
    copy(&crate_dir, &out, "README.md")?;
    copy(root, &out, "LICENSE-MIT")?;
    copy(root, &out, "LICENSE-APACHE")?;
    let kib = |name: &str| fs::metadata(out.join(name)).map_or(0, |m| m.len()) / 1024;
    println!(
        "wrote {} ({} KiB of wasm, {} KiB decoding alone)",
        out.display(),
        kib("pnblock_bg.wasm"),
        kib("decode_bg.wasm")
    );

    if test {
        node_tests(&crate_dir, &out, rdo)
    } else {
        Ok(())
    }
}

/// `path`, from the directory the task was run in.
fn absolute(path: &Path) -> Result<PathBuf, String> {
    std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Where the modules are built: `CARGO_TARGET_DIR`, or the workspace's
/// `target`. The build is told it, so that the two agree whatever a
/// configuration file says.
fn target_dir(root: &Path) -> Result<PathBuf, String> {
    env::var_os("CARGO_TARGET_DIR").map_or_else(
        || Ok(root.join("target")),
        |target| absolute(Path::new(&target)),
    )
}

/// Builds the crate for the web, with simd128 on and without the reference
/// effort's searches: `whole`, with RDO where `rdo`, or without its encoder.
fn build(root: &Path, target: &Path, whole: bool, rdo: bool) -> Result<(), String> {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(cargo);
    command
        .current_dir(root)
        .args(["build", "--profile", "wasm", "--locked"])
        .args(["--package", "pnblock-wasm", "--target", TARGET])
        .arg("--target-dir")
        .arg(target);
    if !whole {
        command.arg("--no-default-features");
    } else if rdo {
        command.args(["--features", "unstable-rdo"]);
    }
    let flags = [
        "-C",
        "target-feature=+simd128",
        "--cfg",
        "pnblock_without_reference",
    ];
    if !crate::add_rustflags(&mut command, &flags)? {
        command.env(
            "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS",
            flags.join(" "),
        );
    }
    let status = command.status().map_err(|e| format!("cargo: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "cargo build: {status}; the target is added by `rustup target add {TARGET}`"
        ))
    }
}

/// Checks that the wasm-bindgen on the path is the version the crate links,
/// as the two must be.
fn check_wasm_bindgen(version: &str) -> Result<(), String> {
    let install = format!("cargo install wasm-bindgen-cli --version {version} --locked");
    let out = Command::new("wasm-bindgen")
        .arg("--version")
        .output()
        .map_err(|e| format!("wasm-bindgen: {e}; install it with `{install}`"))?;
    let found = String::from_utf8_lossy(&out.stdout);
    let found = found.trim();
    if found == format!("wasm-bindgen {version}") {
        Ok(())
    } else {
        Err(format!(
            "found {found}, but Cargo.lock holds wasm-bindgen {version}; install it with `{install}`"
        ))
    }
}

/// The version of `package` that Cargo.lock holds.
fn locked_version(root: &Path, package: &str) -> Result<String, String> {
    let path = root.join("Cargo.lock");
    let lock = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    version_in(&lock, package).ok_or_else(|| format!("{} holds no {package}", path.display()))
}

/// The version of `package` in `lock`, a Cargo.lock's text.
fn version_in(lock: &str, package: &str) -> Option<String> {
    let name = format!("name = \"{package}\"");
    let mut lines = lock.lines();
    lines.find(|line| *line == name)?;
    let version = lines.next()?.strip_prefix("version = \"")?;
    version.strip_suffix('"').map(str::to_owned)
}

/// Writes `name.js`, `name.d.ts` and `name_bg.wasm` into `out` from the
/// module `wasm`, without its name and producers sections.
fn bindgen(wasm: &Path, out: &Path, name: &str) -> Result<(), String> {
    let status = Command::new("wasm-bindgen")
        .args([
            "--target",
            "web",
            "--remove-name-section",
            "--remove-producers-section",
        ])
        .args(["--out-name", name, "--out-dir"])
        .arg(out)
        .arg(wasm)
        .status()
        .map_err(|e| format!("wasm-bindgen: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("wasm-bindgen: {status}"))
    }
}

fn package_json(version: &str) -> String {
    format!(
        r#"{{
  "name": "pnblock",
  "version": "{version}",
  "description": "Decoders for BC1 to BC7 textures, and encoders for BC1 to BC5 and BC7, in WebAssembly",
  "license": "MIT OR Apache-2.0",
  "repository": {{
    "type": "git",
    "url": "git+https://github.com/AlchemyViewer/pnblock.git",
    "directory": "wasm"
  }},
  "keywords": ["bcn", "bc7", "bc6h", "bc5", "bc4", "bc3", "bc2", "bc1", "dxt", "dds", "texture", "webgpu", "wasm"],
  "type": "module",
  "main": "./pnblock.js",
  "types": "./pnblock.d.ts",
  "exports": {{
    ".": {{
      "types": "./pnblock.d.ts",
      "default": "./pnblock.js"
    }},
    "./decode": {{
      "types": "./decode.d.ts",
      "default": "./decode.js"
    }},
    "./pnblock_bg.wasm": "./pnblock_bg.wasm",
    "./decode_bg.wasm": "./decode_bg.wasm",
    "./package.json": "./package.json"
  }},
  "files": [
    "pnblock.js",
    "pnblock.d.ts",
    "pnblock_bg.wasm",
    "pnblock_bg.wasm.d.ts",
    "decode.js",
    "decode.d.ts",
    "decode_bg.wasm",
    "decode_bg.wasm.d.ts",
    "README.md",
    "LICENSE-MIT",
    "LICENSE-APACHE"
  ],
  "sideEffects": false
}}
"#
    )
}

/// Runs the Node tests on the package at `pkg`, which has RDO where `rdo`.
fn node_tests(crate_dir: &Path, pkg: &Path, rdo: bool) -> Result<(), String> {
    let tests = crate_dir.join("tests");
    let mut files: Vec<PathBuf> = fs::read_dir(&tests)
        .map_err(|e| format!("{}: {e}", tests.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".test.mjs"))
        .collect();
    files.sort();
    let status = Command::new("node")
        .arg("--test")
        .args(&files)
        .env("PNBLOCK_WASM_PKG", pkg)
        .env("PNBLOCK_WASM_RDO", if rdo { "1" } else { "0" })
        .status()
        .map_err(|e| format!("node: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("node --test: {status}"))
    }
}

/// Copies the file `name` from one directory to another.
fn copy(from: &Path, to: &Path, name: &str) -> Result<(), String> {
    fs::copy(from.join(name), to.join(name))
        .map(drop)
        .map_err(|e| format!("{} to {}: {e}", from.join(name).display(), to.display()))
}

#[cfg(test)]
mod tests {
    use super::version_in;

    #[test]
    fn a_package_is_found_by_its_whole_name() {
        let lock = "[[package]]\nname = \"wasm-bindgen-macro\"\nversion = \"1.0.0\"\n\n\
                    [[package]]\nname = \"wasm-bindgen\"\nversion = \"0.2.130\"\n";
        assert_eq!(version_in(lock, "wasm-bindgen").as_deref(), Some("0.2.130"));
        assert_eq!(version_in(lock, "wasm"), None);
    }
}
