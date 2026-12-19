//! The C API's DLL cannot link with `/include:main`, which cargo fuzz hands
//! every link on MSVC, so there the fuzz binary alone takes it from here,
//! and the target builds with `--no-include-main-msvc`.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/include:main");
    }
}
