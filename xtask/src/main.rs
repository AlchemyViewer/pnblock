//! Development tasks for the pnblock workspace, run as `cargo xtask <task>`.

#![expect(
    clippy::multiple_crate_versions,
    reason = "cbindgen's dependencies, here alone, disagree about syn"
)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

mod ctest;
mod wasm;

const USAGE: &str = "\
usage: cargo xtask <task>

tasks:
  header            write capi/include/pnblock.h from the C API
  header --check    fail if the committed header differs from the C API
  c-test            build the C API's static library, with RDO, and run the C
                    program that calls every function in its header, as C
                    and as C++; `--decoders` builds the library without its
                    encoder, `--parallel` with its threads for pools, `--ci`
                    in the profile of the C API's tests, whose build it
                    shares, and `--asan`, on nightly, with AddressSanitizer
  wasm              build the JavaScript package, in target/wasm/pkg or the
                    directory `--out` names; with `--unstable-rdo`, its
                    encoder has RDO; with `--test`, run its Node tests
  help              show this message
";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args.as_slice() {
        ["header"] => header(false),
        ["header", "--check"] => header(true),
        ["c-test", options @ ..] => ctest::run(options, &workspace_root()),
        ["wasm", rest @ ..] => wasm::run(rest, &workspace_root()),
        [] | ["help" | "--help" | "-h"] => {
            print!("{USAGE}");
            Ok(())
        }
        _ => Err(format!("unknown task: {}\n\n{USAGE}", args.join(" "))),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Adds `extra` to the flags rustc gets in `command`, a cargo's, and gives
/// whether the environment sets any to add them to.
///
/// Cargo reads `CARGO_ENCODED_RUSTFLAGS` before `RUSTFLAGS`, and that before
/// a config file's, and takes the first that is set alone.
fn add_rustflags(command: &mut Command, extra: &[&str]) -> Result<bool, String> {
    if let Some(flags) = env::var_os("CARGO_ENCODED_RUSTFLAGS") {
        let Ok(mut flags) = flags.into_string() else {
            return Err("CARGO_ENCODED_RUSTFLAGS is not UTF-8".into());
        };
        for flag in extra {
            if !flags.is_empty() {
                flags.push('\x1f');
            }
            flags.push_str(flag);
        }
        command.env("CARGO_ENCODED_RUSTFLAGS", flags);
    } else if let Ok(flags) = env::var("RUSTFLAGS") {
        command.env("RUSTFLAGS", format!("{flags} {}", extra.join(" ")));
    } else {
        return Ok(false);
    }
    Ok(true)
}

fn workspace_root() -> PathBuf {
    let xtask = Path::new(env!("CARGO_MANIFEST_DIR"));
    xtask.parent().unwrap_or(xtask).to_path_buf()
}

/// Generates the C header with cbindgen, then writes it or checks the
/// committed copy against it.
fn header(check: bool) -> Result<(), String> {
    let crate_dir = workspace_root().join("capi");
    let config = cbindgen::Config::from_file(crate_dir.join("cbindgen.toml"))?;
    let bindings = cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .generate()
        .map_err(|e| format!("cbindgen: {e}"))?;
    let mut generated = Vec::new();
    bindings.write(&mut generated);

    let path = crate_dir.join("include").join("pnblock.h");
    if check {
        let committed = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if committed != generated {
            return Err(format!(
                "{} is stale: run `cargo xtask header`",
                path.display()
            ));
        }
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    fs::write(&path, &generated).map_err(|e| format!("{}: {e}", path.display()))
}
