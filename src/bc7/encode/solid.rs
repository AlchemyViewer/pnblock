//! A block of one colour, coded exactly by rule.
//!
//! Mode 5 stores seven bits of each colour channel of an endpoint and all
//! eight of its alpha, with two-bit indices. A stored `s` widens to
//! `2 * s + (s >> 6)`, which reaches only half of the 256 values, but
//! index 1 interpolates `(43 * e0 + 21 * e1 + 32) >> 6` between two of
//! them and reaches the rest. For a channel of value `v`:
//!
//! - the first endpoint stores `v >> 1`, the value halved;
//! - the second stores `v` moved one step toward mid-range (up below 128,
//!   down from 128) and then halved;
//! - every colour index is 1.
//!
//! The two endpoints are then the same stored value or neighbours, and
//! the interpolation between them lands on `v` for every `v` from 0 to
//! 255: the tests try all of them. Alpha is its own eight-bit endpoint.
//! There is no table and no search, and one colour always makes the same
//! sixteen bytes, which runs of flat blocks need in order to compress.
//!
//! That mode 5 reaches every 8-bit colour this way is Giesen's
//! observation ("BC7 optimal solid-color blocks", 2024); the statement
//! of the rule here is the crate's plan's, and the proof is the test.

use crate::bc7::block::{Block, Mode};
use crate::bc7::choice::Choice;

/// The choice the rule codes by: mode 5 with no rotation.
pub(crate) const CHOICE: Choice = match Choice::new(mode(), 0, 0, false) {
    Some(choice) => choice,
    None => unreachable!(),
};

const fn mode() -> Mode {
    match Mode::new(5) {
        Some(mode) => mode,
        None => unreachable!(),
    }
}

/// The block that decodes to `color`, as red, green, blue and alpha, at
/// every pixel.
pub(crate) fn block(color: [u8; 4]) -> Block {
    let mut block = Block::new(mode());
    let [first, second] = &mut block.endpoints[0];
    for channel in 0..3 {
        let value = color[channel];
        let toward = if value < 128 { value + 1 } else { value - 1 };
        first[channel] = value >> 1;
        second[channel] = toward >> 1;
    }
    first[3] = color[3];
    second[3] = color[3];
    block.indices = [1; 16];
    block
}

/// The sixteen bytes of [`block`] of `color`, packed where the block is
/// made.
#[inline(always)]
pub(crate) fn bytes(color: [u8; 4]) -> [u8; 16] {
    let bytes = block(color).bytes_in::<5>();
    debug_assert_eq!(bytes, block(color).bytes());
    bytes
}

#[cfg(test)]
mod tests;
