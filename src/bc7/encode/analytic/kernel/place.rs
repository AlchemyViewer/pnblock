//! A plane's fields put in their places in its block's bits, as both fits
//! leave each plane.

use fearless_simd::prelude::*;
use fearless_simd::{u8x16, u64x8};

use crate::bc7::block::PBits;

use super::{M, U, bit};
use crate::bc7::encode::fit::planes::Shape;

/// Each lane's plane's fields in its block's bits, the places of each
/// field `places` turned from [`PLACES`](super::layout::PLACES),
/// as two halves of 64 bits, eight lanes a vector: each channel's two ends
/// as `stored`, the first the one the anchor's index leaves first; the two
/// P-bits likewise as `p`; and the subset's `indices`. Where the anchor's
/// index has its top bit set, the ends change places and every index turns
/// about, which decodes the same. A plane of no pixel, not in `some`, has
/// no ends, its P-bits held as `shape` holds them, and its indices nothing.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn fields<S: Simd, const N: usize>(
    simd: S,
    places: &[u8x16<S>; 16],
    shape: Shape,
    (stored, p): (&[[U<S>; N]; 2], &[U<S>; 2]),
    indices: &[U<S>; 16],
    some: M<S>,
) -> ([u64x8<S>; 2], [u64x8<S>; 2]) {
    let zero = U::splat(simd, 0);
    let anchor = words_of(places[6]);
    // A plane of no pixel has every index at nothing.
    let subset = some.select(words_of(places[8]) | words_of(places[9]) << 8, zero);
    let anchors = words_of(places[10]) | words_of(places[11]) << 8;
    let turn = turned(simd, indices, (anchor, subset), shape.index_bits);
    let set = index_set(simd, indices, (subset, anchors), shape.index_bits, turn);
    let wide_zero = u64x8::splat(simd, 0);
    let (mut low, mut high) = ([wide_zero; 2], [wide_zero; 2]);
    for k in 0..N {
        let (a, b) = (stored[0][k], stored[1][k]);
        let pair = turn.select(b, a) | turn.select(a, b) << u32::from(shape.bits);
        place_words(
            simd,
            &mut low,
            &mut high,
            some.select(pair, zero),
            words_of(places[k]),
        );
    }
    if shape.p != PBits::None {
        // An end's P-bit apiece, or one the subset's.
        let next = u32::from(shape.p == PBits::Endpoint);
        // A plane of no pixel's held P-bits are those the shape holds,
        // as every lane's of a held shape are rounded; none otherwise.
        let held = if shape.held { p[0] } else { zero };
        let (a, b) = (some.select(p[0], held), some.select(p[1], held));
        let pair = turn.select(b, a) | turn.select(a, b) << next;
        place_words(simd, &mut low, &mut high, pair, words_of(places[4]));
    }
    let (index_low, index_high) = words_of(places[5]).widen();
    place_wide(simd, &mut low, &mut high, set, [index_low, index_high]);
    (low, high)
}

/// The sixteen bytes of `bytes` as whole numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn words_of<S: Simd>(bytes: u8x16<S>) -> U<S> {
    let (low, high) = bytes.widen();
    let (a, b) = low.widen();
    let (c, d) = high.widen();
    a.combine(b).combine(c.combine(d))
}

/// Puts `value` at the bit `at` of a 128-bit number a lane, eight lanes a
/// vector, its low 64 bits in `low` and its high 64 in `high`: what does
/// not reach the high half shifted out of it, and the shift of each half
/// held under 64, which every instruction set takes alike.
#[cfg_attr(not(debug_assertions), inline(always))]
fn place<S: Simd>(simd: S, halves: (&mut u64x8<S>, &mut u64x8<S>), value: u64x8<S>, at: u64x8<S>) {
    let (low, high) = halves;
    let most = u64x8::splat(simd, 63);
    let below = at.simd_lt(u64x8::splat(simd, 64));
    let zero = u64x8::splat(simd, 0);
    *low |= below.select(simd.shlv_u64x8(value, at & most), zero);
    let up = simd.shrv_u64x8(value >> 1, (most - at) & most);
    let over = simd.shlv_u64x8(value, (at - u64x8::splat(simd, 64)) & most);
    *high |= below.select(up, over);
}

/// [`place`] for sixteen lanes, each half of `value` and `at`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn place_wide<S: Simd>(
    simd: S,
    low: &mut [u64x8<S>; 2],
    high: &mut [u64x8<S>; 2],
    value: [u64x8<S>; 2],
    at: [u64x8<S>; 2],
) {
    for half in 0..2 {
        place(
            simd,
            (&mut low[half], &mut high[half]),
            value[half],
            at[half],
        );
    }
}

/// [`place`] for sixteen lanes of values and places within 32 bits.
#[cfg_attr(not(debug_assertions), inline(always))]
fn place_words<S: Simd>(
    simd: S,
    low: &mut [u64x8<S>; 2],
    high: &mut [u64x8<S>; 2],
    value: U<S>,
    at: U<S>,
) {
    let (value_low, value_high) = value.widen();
    let (at_low, at_high) = at.widen();
    place_wide(simd, low, high, [value_low, value_high], [at_low, at_high]);
}

/// Where each lane's anchor's index, of the pixel `anchor` (the first
/// pixel's, but for a subset after the first, which is anchored further
/// on), has its top bit set: there the plane's ends change places and its
/// indices turn about. Nowhere for a lane of no pixel in `subset`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn turned<S: Simd>(
    simd: S,
    indices: &[U<S>; 16],
    (anchor, subset): (U<S>, U<S>),
    index_bits: u8,
) -> M<S> {
    let zero = U::splat(simd, 0);
    let top = 1u32 << (index_bits - 1);
    let farthest = anchor.reduce_max() as usize;
    let mut at_anchor = indices[0];
    for (pixel, &index) in indices.iter().enumerate().take(farthest + 1).skip(1) {
        let here = anchor.simd_eq(U::splat(simd, pixel as u32));
        at_anchor = here.select(index, at_anchor);
    }
    (at_anchor & U::splat(simd, top)).simd_ne(zero) & subset.simd_ne(zero)
}

/// The indices of each lane's subset, `subset`, a bit each, as their block
/// holds them: each pixel's after those before it, an anchor's a bit short
/// where `anchors` has it, all turned about where `turn`; as two halves of
/// 64 bits.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn index_set<S: Simd>(
    simd: S,
    indices: &[U<S>; 16],
    (subset, anchors): (U<S>, U<S>),
    index_bits: u8,
    turn: M<S>,
) -> [u64x8<S>; 2] {
    let zero = U::splat(simd, 0);
    let top = 1u32 << (index_bits - 1);
    let flip = turn.select(U::splat(simd, 2 * top - 1), zero);
    // The first eight pixels' and the last eight's.
    let width = U::splat(simd, u32::from(index_bits));
    let (mut first_eight, mut last_eight) = (zero, zero);
    let mut offset = zero;
    let mut middle = offset;
    for (pixel, &index) in indices.iter().enumerate() {
        let value = bit(simd, subset, pixel).select(index ^ flip, zero);
        if pixel < 8 {
            first_eight |= simd.shlv_u32x16(value, offset);
        } else {
            last_eight |= simd.shlv_u32x16(value, offset - middle);
        }
        offset = offset + width - ((anchors >> pixel as u32) & U::splat(simd, 1));
        if pixel == 7 {
            middle = offset;
        }
    }
    let (first_low, first_high) = first_eight.widen();
    let (last_low, last_high) = last_eight.widen();
    let (middle_low, middle_high) = middle.widen();
    [
        first_low | simd.shlv_u64x8(last_low, middle_low),
        first_high | simd.shlv_u64x8(last_high, middle_high),
    ]
}
