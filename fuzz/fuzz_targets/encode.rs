//! Encoding any pixels as BC7, with any settings, either refuses sizes
//! that do not agree as documented and writes nothing, or writes blocks
//! that keep every promise an encode makes of them, the same at every
//! instruction set the machine has, with a scratch, in bands and over
//! threads; told each block's choice, it obeys them.
//!
//! The checks, and the layout of the input's bytes that choose the encode,
//! are `tests/encode/input.rs`'s, which the encoder's tests run on inputs
//! they make up too.

#![no_main]

mod held;
#[path = "../../tests/encode/input.rs"]
mod input;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    held::hold(data);
    input::check(data);
});
