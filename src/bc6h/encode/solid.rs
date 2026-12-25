//! Blocks of one colour, which are always exact.
//!
//! Mode 15 stores its first endpoint in sixteen bits, all that a decoder
//! interpolates, and the second as a difference. With a difference of 0 every
//! pixel is the endpoint, whatever its index.
//!
//! The decoder then scales the endpoint to a half float's bits, by 31/64 in
//! the unsigned format and 31/32 in the signed, and drops the fraction. So
//! of the endpoints that decode to a value the least is the value scaled the
//! other way and rounded up. The nearest whole number would not do: for
//! about half of all values it decodes to the value below.

#[cfg(test)]
mod tests;

use super::input::MOST;
use crate::bc6h::fields::Fields;
use crate::bc6h::tables::row;

/// The first endpoint of mode 15 that decodes to `value`, one of
/// [`input`](super::input)'s.
const fn endpoint(value: i16, signed: bool) -> i32 {
    debug_assert!(-MOST <= value && value <= MOST && (signed || value >= 0));
    let magnitude = value.unsigned_abs() as i32;
    let steps = if signed { 32 } else { 64 };
    let least = (magnitude * steps + 30) / 31;
    if value < 0 { -least } else { least }
}

/// The block whose every pixel decodes to `color`, red, green and blue,
/// exactly.
pub(crate) fn block(color: [i16; 3], signed: bool) -> Fields {
    const MODE_15: usize = row(15).expect("mode 15 is a mode");
    let end = color.map(|value| endpoint(value, signed) as u16);
    Fields {
        row: MODE_15,
        partition: 0,
        endpoints: [end, [0; 3], [0; 3], [0; 3]],
        indices: [0; 16],
    }
}
