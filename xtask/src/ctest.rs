//! `cargo xtask c-test`: builds the C API's static library in release, with
//! RDO (its `unstable-rdo` feature), compiles two programs against it with
//! the platform's compiler, as C and again as C++, warnings as errors, and
//! runs each:
//!
//! - `capi/ctest/pnblock_test.c`, which tests the API. The task checks that
//!   it calls every function the header declares.
//! - `capi/ctest/guide.c`, which holds the C examples of the C API's guide
//!   and README. The task checks that it has every one, and that the guide
//!   names every function.
//!
//! `cargo xtask c-test --decoders` builds the library without its `encode`
//! feature, and the test program alone, with `PNBLOCK_TEST_DECODERS`
//! defined, so that it leaves out what such a library lacks.
//!
//! `cargo xtask c-test --parallel` builds it with its `parallel` feature,
//! which gives a `pnblock_pool` threads, and defines
//! `PNBLOCK_TEST_PARALLEL`. Without it, the test program checks that a pool
//! has none.
//!
//! `cargo xtask c-test --ci` builds the library in the `ci` profile, not
//! release, on the build of pnblock that the C API's own tests make in that
//! profile with the same features. After those tests it takes seconds,
//! where a release build takes minutes.
//!
//! `cargo +nightly xtask c-test --asan` builds the library, with the
//! standard library, and the programs with AddressSanitizer, so that a bad
//! read or write on either side of the boundary, and on Linux a leak, fails
//! the run. That library is of the `ci` profile, not release.

use std::collections::BTreeSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What the test program is compiled as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Language {
    C,
    Cpp,
}

/// Runs `c-test`, with the options that follow it.
pub(crate) fn run(options: &[&str], root: &Path) -> Result<(), String> {
    let (mut decoders, mut parallel, mut ci, mut asan) = (false, false, false, false);
    for option in options {
        match *option {
            "--decoders" => decoders = true,
            "--parallel" => parallel = true,
            "--ci" => ci = true,
            "--asan" => asan = true,
            unknown => return Err(format!("c-test has no option {unknown}")),
        }
    }
    if decoders && parallel {
        return Err("c-test's --parallel needs the encoder, which --decoders leaves out".into());
    }

    let crate_dir = root.join("capi");
    let header = crate_dir.join("include").join("pnblock.h");
    let test = crate_dir.join("ctest").join("pnblock_test.c");
    every_function_called(&header, &test)?;
    let examples = crate_dir.join("ctest").join("guide.c");
    let guide = crate_dir.join("docs").join("c-api.md");
    every_function_named(&header, &guide)?;
    for page in [&guide, &crate_dir.join("README.md")] {
        every_example_compiled(page, &examples)?;
    }

    let host = host_triple()?;
    let msvc = host.ends_with("-msvc");
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(&cargo);
    command
        .current_dir(root)
        .args(["rustc", "--package", "pnblock-capi", "--lib"])
        .args(["--crate-type", "staticlib"]);
    // Cargo keeps what it builds for a named target apart from what it
    // builds for none, as the tests' build is, whose library `--ci` shares.
    // A sanitized library is linked to nothing else's.
    let shared = ci && !asan;
    if shared {
        command.env_remove("CARGO_BUILD_TARGET");
    } else {
        // Named, so that the library is this host's and lies in the host's
        // own folder whatever target the environment or a config file sets.
        command.args(["--target", &host]);
    }
    if decoders {
        command.arg("--no-default-features");
    } else if parallel {
        command.args(["--features", "unstable-rdo,parallel"]);
    } else {
        command.args(["--features", "unstable-rdo"]);
    }
    // A sanitized release build takes many times as long, to check the same
    // unsafe code.
    let profile = if ci || asan { "ci" } else { "release" };
    command.args(["--profile", profile]);
    if asan {
        // rustc links no crate built with a sanitizer to one built without,
        // so the standard library is built with it too. Line tables let a
        // report name the library's lines.
        let flags = ["-Zsanitizer=address", "-Cdebuginfo=line-tables-only"];
        command.arg("-Zbuild-std");
        if !crate::add_rustflags(&mut command, &flags)? {
            command.env("RUSTFLAGS", flags.join(" "));
        }
    }
    let native = build_listing_libs(&mut command)?;

    let target = target_dir(root);
    let folder = if shared {
        target.join(profile)
    } else {
        target.join(&host).join(profile)
    };
    let library = folder.join(if msvc {
        "pnblock_capi.lib"
    } else {
        "libpnblock_capi.a"
    });
    if !library.is_file() {
        return Err(format!("{} was not built", library.display()));
    }
    let build = Build {
        host: &host,
        include: &crate_dir.join("include"),
        library: &library,
        native: &native,
        defines: match (decoders, parallel) {
            (true, _) => &["PNBLOCK_TEST_DECODERS"],
            (_, true) => &["PNBLOCK_TEST_PARALLEL"],
            _ => &[],
        },
        asan,
    };
    let runtime_path = if asan && msvc {
        Some(asan_runtime_path(&host)?)
    } else {
        None
    };
    let mut out = String::from("ctest");
    for (on, name) in [
        (shared, "-ci"),
        (asan, "-asan"),
        (decoders, "-decoders"),
        (parallel, "-parallel"),
    ] {
        if on {
            out.push_str(name);
        }
    }
    let out = target.join(out);
    // The guide's examples encode too.
    let programs: &[&Path] = if decoders {
        &[&test]
    } else {
        &[&test, &examples]
    };
    for source in programs {
        for language in [Language::C, Language::Cpp] {
            let exe = build.compile(source, language, &out)?;
            let mut run = Command::new(&exe);
            if let Some(path) = &runtime_path {
                run.env("PATH", path);
            }
            let status = run
                .status()
                .map_err(|e| format!("{}: {e}", exe.display()))?;
            if !status.success() {
                return Err(format!("{}: {status}", exe.display()));
            }
        }
    }
    Ok(())
}

/// What every compile of a program shares.
struct Build<'a> {
    host: &'a str,
    include: &'a Path,
    library: &'a Path,
    /// The system libraries the static library needs.
    native: &'a [String],
    /// The macros that tell a program what the library has.
    defines: &'a [&'a str],
    /// Whether the library and the programs have AddressSanitizer.
    asan: bool,
}

impl Build<'_> {
    /// Compiles the program `source` as `language` into that language's
    /// directory under `out`, and gives the executable's path.
    fn compile(&self, source: &Path, language: Language, out: &Path) -> Result<PathBuf, String> {
        let dir = out.join(match language {
            Language::C => "c",
            Language::Cpp => "cpp",
        });
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let msvc = self.host.ends_with("-msvc");
        let name = source.file_stem().ok_or("a program with no name")?;
        let exe = dir.join(name).with_extension(if msvc { "exe" } else { "" });
        let mut build = cc::Build::new();
        for define in self.defines {
            build.define(define, None);
        }
        let compiler = build
            .cargo_metadata(false)
            .cargo_warnings(false)
            .cpp(language == Language::Cpp)
            .target(self.host)
            .host(self.host)
            .opt_level(0)
            // AddressSanitizer's reports name lines from the debug
            // information.
            .debug(self.asan)
            .out_dir(&dir)
            .include(self.include)
            .warnings(true)
            .extra_warnings(true)
            .warnings_into_errors(true)
            .try_get_compiler()
            .map_err(|e| format!("no {language:?} compiler: {e}"))?;
        let mut cmd = compiler.to_command();
        if compiler.is_like_msvc() {
            if language == Language::Cpp {
                cmd.arg("/TP");
            }
            if self.asan {
                cmd.arg("/fsanitize=address");
            }
            cmd.arg(source)
                .arg(format!("/Fe{}", exe.display()))
                .arg(format!("/Fo{}\\", dir.display()))
                .arg("/link")
                .arg(self.library)
                .args(self.native);
        } else {
            if self.asan {
                cmd.args(["-fsanitize=address", "-fno-omit-frame-pointer"]);
            }
            match language {
                Language::C => cmd.arg("-std=c99").arg(source),
                // The source keeps its `.c` name, so the language is named
                // for it alone, not for the libraries after it.
                Language::Cpp => cmd
                    .args(["-std=c++11", "-x", "c++"])
                    .arg(source)
                    .args(["-x", "none"]),
            };
            cmd.arg("-o").arg(&exe).arg(self.library).args(self.native);
        }
        let status = cmd
            .status()
            .map_err(|e| format!("{language:?} compiler: {e}"))?;
        if !status.success() {
            return Err(format!(
                "compiling {} as {language:?}: {status}",
                source.display()
            ));
        }
        Ok(exe)
    }
}

/// The text of the file at `path`.
fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The functions `declarations` declares: a header's [`code_only`].
fn declared(declarations: &str) -> Result<BTreeSet<&str>, String> {
    /// The functions of the first ABI: fewer found is a header misread.
    const LEAST: usize = 19;
    let found: BTreeSet<&str> = called(declarations)
        .into_iter()
        .filter(|name| name.starts_with("pnblock_"))
        .collect();
    if found.len() < LEAST {
        return Err(format!(
            "only {} functions found in the header",
            found.len()
        ));
    }
    Ok(found)
}

/// Fails unless every function `header` declares is called in `source`.
fn every_function_called(header: &Path, source: &Path) -> Result<(), String> {
    let declarations = code_only(&read(header)?);
    let code = code_only(&read(source)?);
    let calls = called(&code);
    let missing: Vec<&str> = declared(&declarations)?
        .difference(&calls)
        .copied()
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the C test program does not call {}",
            missing.join(", ")
        ))
    }
}

/// Fails unless every function `header` declares is named in `page`.
fn every_function_named(header: &Path, page: &Path) -> Result<(), String> {
    let declarations = code_only(&read(header)?);
    let text = read(page)?;
    let names: BTreeSet<&str> = text
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .collect();
    let missing: Vec<&str> = declared(&declarations)?
        .difference(&names)
        .copied()
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} does not name {}",
            page.display(),
            missing.join(", ")
        ))
    }
}

/// Fails unless every C example of `page` is in `source`, the program that
/// compiles and runs them.
fn every_example_compiled(page: &Path, source: &Path) -> Result<(), String> {
    let (text, program) = (read(page)?, read(source)?);
    let examples = c_examples(&text);
    if examples.is_empty() {
        return Err(format!("no C examples found in {}", page.display()));
    }
    let program: Vec<&str> = lines_of_code(program.lines());
    for (line, example) in examples {
        if !program.windows(example.len()).any(|at| at == example) {
            return Err(format!(
                "{}:{line}: this example is not in {} word for word",
                page.display(),
                source.display()
            ));
        }
    }
    Ok(())
}

/// The blocks of Markdown `page` fenced as C, whatever follows the language's
/// name, each with the line it opens on and its [`lines_of_code`].
fn c_examples(page: &str) -> Vec<(usize, Vec<&str>)> {
    let mut examples = Vec::new();
    let mut lines = page.lines().enumerate();
    while let Some((at, line)) = lines.next() {
        let Some(info) = line.trim_start().strip_prefix("```") else {
            continue;
        };
        let language = info.split_whitespace().next().unwrap_or_default();
        // Read to its end whatever its language, whose closing fence would
        // otherwise open the next.
        let block = lines
            .by_ref()
            .map(|(_, line)| line)
            .take_while(|line| !line.trim_start().starts_with("```"));
        let code = lines_of_code(block);
        if language.eq_ignore_ascii_case("c") && !code.is_empty() {
            examples.push((at + 1, code));
        }
    }
    examples
}

/// `lines` without their indentation, which differs where a page shows the
/// inside of a function, and without the blank ones.
fn lines_of_code<'a>(lines: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    lines
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect()
}

/// C source with its comments, string literals and character literals
/// each replaced by a space, so that only code is left.
fn code_only(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut last = ' ';
                for c in chars.by_ref() {
                    if last == '*' && c == '/' {
                        break;
                    }
                    last = c;
                }
                out.push(' ');
            }
            '/' if chars.peek() == Some(&'/') => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            '"' | '\'' => {
                while let Some(c2) = chars.next() {
                    match c2 {
                        '\\' => {
                            chars.next();
                        }
                        _ if c2 == c => break,
                        _ => {}
                    }
                }
                out.push(' ');
            }
            _ => out.push(c),
        }
    }
    out
}

/// The identifiers in `code` that a `(` follows, across any whitespace:
/// calls, and in a header, declarations.
fn called(code: &str) -> BTreeSet<&str> {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let bytes = code.as_bytes();
    let mut names = BTreeSet::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = char::from(bytes[i]);
        if !(c.is_ascii_alphabetic() || c == '_') {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && ident(char::from(bytes[i])) {
            i += 1;
        }
        let name = &code[start..i];
        let rest = code[i..].trim_start();
        if rest.starts_with('(') {
            names.insert(name);
        }
    }
    names
}

/// `PATH` with the directory of MSVC's `cl.exe` first, which holds
/// AddressSanitizer's runtime DLL.
fn asan_runtime_path(host: &str) -> Result<OsString, String> {
    let cl = cc::windows_registry::find_tool(host, "cl.exe")
        .ok_or_else(|| "no cl.exe, whose directory holds ASan's runtime".to_owned())?;
    let current = env::var_os("PATH").unwrap_or_default();
    let dirs = cl.path().parent().map(Path::to_path_buf).into_iter();
    env::join_paths(dirs.chain(env::split_paths(&current))).map_err(|e| format!("PATH: {e}"))
}

fn host_triple() -> Result<String, String> {
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let out = Command::new(rustc)
        .arg("-vV")
        .output()
        .map_err(|e| format!("rustc: {e}"))?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("host: ").map(str::to_owned))
        .ok_or_else(|| "rustc -vV names no host".to_owned())
}

/// The workspace's target directory as Cargo resolves it: from
/// `CARGO_TARGET_DIR`, `CARGO_BUILD_TARGET_DIR` or a config file's
/// `build.target-dir`, else `target` in the workspace. It is read from
/// `cargo metadata`, and from `CARGO_TARGET_DIR` alone where that cannot
/// run.
fn target_dir(root: &Path) -> PathBuf {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    Command::new(cargo)
        .current_dir(root)
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| json_string(&String::from_utf8_lossy(&out.stdout), "target_directory"))
        .map_or_else(
            || env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), PathBuf::from),
            PathBuf::from,
        )
}

/// The first string value of `key` in `json`, unescaped: enough for the
/// paths `cargo metadata` writes.
fn json_string(json: &str, key: &str) -> Option<String> {
    let field = format!("\"{key}\":\"");
    let start = json.find(&field)? + field.len();
    let mut out = String::new();
    let mut chars = json[start..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'u' => {
                    let hex: String = chars.by_ref().take(4).collect();
                    out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                }
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                escaped => out.push(escaped),
            },
            c => out.push(c),
        }
    }
    None
}

/// Runs `build`, a `cargo rustc` of the C API's library, and gives the
/// system libraries its static library needs, as rustc lists them for it.
/// Everything else cargo prints is passed on.
///
/// The build prints no colour, whatever `CARGO_TERM_COLOR` says, as in CI:
/// rustc's note would end in a reset sequence that stays on the last
/// library, `-lc\x1b[0m`, which no linker finds.
fn build_listing_libs(build: &mut Command) -> Result<Vec<String>, String> {
    let mut child = build
        .args(["--color=never", "--", "--print=native-static-libs"])
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cargo: {e}"))?;
    let mut native = None;
    if let Some(stderr) = child.stderr.take() {
        for line in BufReader::new(stderr).lines() {
            let line = line.map_err(|e| format!("cargo: {e}"))?;
            if let Some((_, libs)) = line.split_once("native-static-libs: ") {
                native = Some(libs.split_whitespace().map(str::to_owned).collect());
            } else if !line.contains("native artifacts when linking against this static library") {
                // All but the note that introduces the list.
                eprintln!("{line}");
            }
        }
    }
    let status = child.wait().map_err(|e| format!("cargo: {e}"))?;
    if !status.success() {
        return Err(format!("cargo rustc: {status}"));
    }
    native.ok_or_else(|| "rustc listed no native libraries for the static library".to_owned())
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::*;

    /// A function named only in a comment, or in another name, is not
    /// called.
    #[test]
    fn a_function_named_but_not_called_is_missing() {
        let dir = env::temp_dir().join(format!("pnblock-xtask-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let header = dir.join("pnblock.h");
        let source = dir.join("test.c");
        let names: Vec<String> = (0..32).map(|i| format!("pnblock_f{i}")).collect();
        let mut declarations = String::new();
        for n in &names {
            writeln!(declarations, "void {n}(void);").unwrap();
        }
        fs::write(&header, declarations).unwrap();
        let mut calls = String::new();
        for n in &names[..30] {
            writeln!(calls, "{n}();").unwrap();
        }
        calls.push_str("/* pnblock_f30() */\nmy_pnblock_f31();\n");
        fs::write(&source, calls).unwrap();
        let result = every_function_called(&header, &source);
        fs::remove_dir_all(&dir).unwrap();
        let message = result.unwrap_err();
        assert!(message.ends_with("pnblock_f30, pnblock_f31"), "{message}");
    }

    /// Of a page's blocks, those fenced as C are its examples, whatever the
    /// ones around them hold.
    #[test]
    fn a_pages_c_examples_are_found() {
        let page = concat!(
            "Text.\n\n```sh\ncc app.c\n```\n\n",
            "```c\nif (a) {\n\n    b();\n}\n```\n\n",
            "- An item:\n\n  ```c\n  c();\n  ```\n\n",
            "```cpp\nd();\n```\n\n",
            "```c title=\"e.c\"\ne();\n```\n\n",
            "``` C\nf();\n```\n",
        );
        let examples = c_examples(page);
        assert_eq!(
            examples,
            [
                (7, vec!["if (a) {", "b();", "}"]),
                (16, vec!["c();"]),
                (24, vec!["e();"]),
                (28, vec!["f();"]),
            ]
        );
    }

    /// An example counts as compiled only where the program has all its
    /// lines, in order and together.
    #[test]
    fn an_example_the_program_lacks_is_found() {
        let dir = env::temp_dir().join(format!("pnblock-xtask-guide-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (page, source) = (dir.join("page.md"), dir.join("guide.c"));
        fs::write(
            &source,
            "int main(void) {\n    a();\n\n    b();\n    c();\n}\n",
        )
        .unwrap();
        let check = |text: &str| {
            fs::write(&page, text).unwrap();
            every_example_compiled(&page, &source)
        };
        let held = check("```c\na();\nb();\n```\n");
        let apart = check("```c\na();\nb();\n```\n\n```c\na();\nc();\n```\n");
        let none = check("```sh\na\n```\n");
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(held, Ok(()));
        assert!(apart.unwrap_err().contains("page.md:6: "));
        assert!(none.unwrap_err().starts_with("no C examples"));
    }

    /// Only calls in code count: not a name in a comment or a string, nor
    /// one that merely ends in a function's name.
    #[test]
    fn only_calls_in_code_count() {
        let source = concat!(
            "pnblock_a(x); /* pnblock_b(1) */ // pnblock_c(2)\n",
            "puts(\"pnblock_d(3)\"); c = '('; my_pnblock_e(4);\n",
            "pnblock_f (5); pnblock_g; /* a * / b */ pnblock_h\n(6);\n",
            "s = \"\\\" pnblock_i(\";\n",
        );
        let code = code_only(source);
        let calls: Vec<&str> = called(&code)
            .into_iter()
            .filter(|n| n.starts_with("pnblock_"))
            .collect();
        assert_eq!(calls, ["pnblock_a", "pnblock_f", "pnblock_h"]);
    }

    /// A header's declarations are found; the names in its comments are not.
    #[test]
    fn declarations_are_found() {
        let header = concat!(
            "/** Frees with pnblock_bc7_scratch_free(). */\n",
            "typedef struct pnblock_bc7_scratch pnblock_bc7_scratch;\n",
            "pnblock_status pnblock_decode(uint32_t format,\n",
            "                              const uint8_t *blocks);\n",
            "struct pnblock_bc7_scratch *pnblock_bc7_scratch_new(void);\n",
        );
        let code = code_only(header);
        let declared: Vec<&str> = called(&code)
            .into_iter()
            .filter(|n| n.starts_with("pnblock_"))
            .collect();
        assert_eq!(declared, ["pnblock_bc7_scratch_new", "pnblock_decode"]);
    }

    /// The paths `cargo metadata` writes, their backslashes escaped.
    #[test]
    fn json_strings_are_unescaped() {
        let json = r#"{"a":"x","target_directory":"R:\\pnblock\\target\u0021","b":1}"#;
        let found = json_string(json, "target_directory");
        assert_eq!(found.as_deref(), Some("R:\\pnblock\\target!"));
        assert_eq!(json_string(json, "missing"), None);
    }
}
