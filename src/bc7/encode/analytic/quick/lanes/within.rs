//! A block looked for within a limit, among the choices fitted for it: what
//! an escalation asks of `Fast` and `Default`.
//!
//! An effort keeps the choice of least error. An escalation encodes a block
//! again because it is over a threshold, and is after one that is not: where
//! the block of least error is over too, another of the choices fitted often
//! is not, for a little more error. Every choice is fitted already, so
//! looking takes a decode each. It is
//! [`encode_within`](super::super::super::encode_within) with the planes'
//! shares in place of fits.

use fearless_simd::prelude::*;
use fearless_simd::u8x16;

use super::super::super::grey_kept;
use super::super::super::kernel::layout::LAYOUTS;
use super::{Work, own_texels_of};
use crate::encode::color::check::Limit;
use crate::encode::color::weigh::Weigh;

/// A block as coded: its choice's bits, its bytes and its error.
type Made = (u16, [u8; 16], u64);

/// The `at`th block held to `limit`: `own`, what the effort keeps of its
/// choices, or `one`, a grey block's bytes as one channel, as [`grey_kept`]
/// says, where that is not over; otherwise the one of least error that is not
/// over, of `one` and the block's choices, whose first plane's job is `job`
/// and whose planes are all fitted; and where all of them are over, the first
/// again.
///
/// A function of its own, as few encodes hold their blocks to a limit.
#[inline(never)]
pub(in crate::bc7::encode::analytic) fn held_to<S: Simd>(
    simd: S,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    limit: Limit,
    job: usize,
    (own, one): (Made, [u8; 16]),
) -> Made {
    simd.vectorize(
        #[inline(always)]
        || held_in(simd, work, at, weigh, limit, job, (own, one)),
    )
}

/// [`held_to`], made in the place it is called.
#[cfg_attr(not(debug_assertions), inline(always))]
fn held_in<S: Simd>(
    simd: S,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    limit: Limit,
    job: usize,
    (own, one): (Made, [u8; 16]),
) -> Made {
    let weights = &weigh.at(work.held[at]).weights;
    let grey = work.grey[at];
    let one = (6, one, grey);
    let is_grey = grey != u64::MAX;
    let kept = if grey_kept((own.0 & 7) as u8, own.2, grey) {
        one
    } else {
        own
    };
    let pixels = Held::of(simd, work, at, weights, limit);
    if !pixels.over(&kept.1) {
        return kept;
    }
    let mut best = None;
    if is_grey && !pixels.over(&one.1) {
        best = Some(one);
    }
    let held = u16::from(work.held[at]);
    let mut next = job;
    for &bits in &work.listed[at][..usize::from(work.listed_count[at])] {
        let layout = &LAYOUTS[usize::from((bits & 511) << 1 | held)];
        let places = &work.place[next..next + usize::from(layout.count)];
        next += places.len();
        // A grey block's mode 6 is the rule's.
        if is_grey && bits & 7 == 6 {
            continue;
        }
        let mut error = 0;
        if layout.opaque {
            // A mode that stores no alpha decodes it to 255.
            error = u64::from(weights[3]) * work.moments[at].below_opaque();
        }
        let mut packed = layout.header;
        for &place in places {
            let place = usize::from(place);
            error += u64::from(work.errors[place]);
            packed |= u128::from(work.low[place]) | u128::from(work.high[place]) << 64;
        }
        let better = match best {
            Some((_, _, least)) => error < least,
            None => true,
        };
        let bytes = packed.to_le_bytes();
        if better && !pixels.over(&bytes) {
            best = Some((bits, bytes, error));
        }
    }
    best.unwrap_or(kept)
}

/// A block's pixels held to a limit, four rows of four pixels: what
/// [`Limit::over`] reads, made once for every choice of the block.
struct Held<S: Simd> {
    pixels: [u8x16<S>; 4],
    looked_at: [u8x16<S>; 4],
    threshold: u8x16<S>,
}

impl<S: Simd> Held<S> {
    /// Those of the `at`th block, held to `limit` in the channels of non-zero
    /// weight in `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, work: &Work, at: usize, weights: &[u32; 4], limit: Limit) -> Self {
        let texels = own_texels_of(work, at);
        let looked_at = limit.looked_at(&texels, weights);
        let zero = u8x16::splat(simd, 0);
        let mut held = Self {
            pixels: [zero; 4],
            looked_at: [zero; 4],
            threshold: u8x16::splat(simd, limit.threshold),
        };
        for row in 0..4 {
            let from = 4 * row;
            let pixels = texels.rgba[from..from + 4].as_flattened();
            held.pixels[row] = u8x16::from_slice(simd, pixels);
            let looked_at = looked_at[from..from + 4].as_flattened();
            held.looked_at[row] = u8x16::from_slice(simd, looked_at);
        }
        held
    }

    /// Whether the block coded as `bytes` is over the limit.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn over(&self, bytes: &[u8; 16]) -> bool {
        let simd = self.threshold.simd;
        let decoded = crate::bc7::fast::block(simd, bytes);
        let mut most = u8x16::splat(simd, 0);
        for (row, got) in decoded.into_iter().enumerate() {
            let pixels = self.pixels[row];
            let apart =
                simd.saturating_sub_u8x16(pixels, got) | simd.saturating_sub_u8x16(got, pixels);
            most = most.max(apart & self.looked_at[row]);
        }
        most.simd_gt(self.threshold).to_bitmask() != 0
    }
}
