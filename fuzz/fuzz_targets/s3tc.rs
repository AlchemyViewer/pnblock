//! Encoding any pixels as BC1, BC2 or BC3, with any settings, either refuses
//! pixels it doesn't read or that are too short and writes nothing, or
//! writes blocks that keep every promise an encode makes of them, the same
//! at every instruction set the machine has and over threads, and reports
//! exactly how far they decode from the pixels.
//!
//! The checks, and the layout of the input's bytes that choose the encode,
//! are `tests/s3tc/input.rs`'s, which the encoder's tests run on inputs they
//! make up too.

#![no_main]

mod held;
#[path = "../../tests/s3tc/input.rs"]
mod input;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    held::hold(data);
    input::check(data);
});
