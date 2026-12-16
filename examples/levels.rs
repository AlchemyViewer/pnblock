//! Prints the instruction set levels pnblock finds on this machine, the
//! best first, a line each: the levels the tests hold to the reference
//! decoder's and the scalar encoder's bytes.
//!
//! ```text
//! cargo run -p pnblock --example levels
//! ```
//!
//! A release is tested on a machine where `Avx512` is among them
//! (CONTRIBUTING.md), since CI's runners may not have it.

fn main() {
    for level in pnblock::Level::available() {
        println!("{level:?}");
    }
}
