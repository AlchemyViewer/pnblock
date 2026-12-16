//! Records the commit the tool is built from, as `git describe --always
//! --dirty` gives it then, for the report's first line: a measurement made
//! with changes not yet committed says so.

use std::path::{Path, PathBuf};
use std::process::Command;

/// What git prints for `args`, run in `dir`, where it runs and prints
/// something.
fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let text = text.trim();
    (out.status.success() && !text.is_empty()).then(|| text.to_owned())
}

fn main() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    // Run again when what the tool is built from changes, or what git
    // reads the commit and the tree's state from: the tool's sources and
    // pnblock's, their manifests, the HEAD, the branch it names and the
    // index, which a commit, a checkout and a change staged each move. A
    // path that does not exist would run this on every build.
    let mut watched: Vec<PathBuf> = ["src", "Cargo.toml", "Cargo.lock", "../src", "../Cargo.toml"]
        .iter()
        .map(|p| dir.join(p))
        .collect();
    let mut names = vec![
        "HEAD".to_owned(),
        "index".to_owned(),
        "packed-refs".to_owned(),
    ];
    names.extend(git(&dir, &["symbolic-ref", "-q", "HEAD"]));
    for name in names {
        if let Some(path) = git(&dir, &["rev-parse", "--git-path", &name]) {
            watched.push(dir.join(path));
        }
    }
    for path in watched.iter().filter(|p| p.exists()) {
        println!("cargo::rerun-if-changed={}", path.display());
    }
    let commit = git(&dir, &["describe", "--always", "--dirty"]);
    println!(
        "cargo::rustc-env=GPU_CHECK_COMMIT={}",
        commit.as_deref().unwrap_or("an unknown commit")
    );
}
