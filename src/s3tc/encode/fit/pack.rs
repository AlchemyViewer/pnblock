//! Blocks from what the fits find of them ([`Coded`]) to their bytes
//! ([`Fits`]).

use fearless_simd::prelude::*;
use fearless_simd::{u8x64, u32x16};

use super::batch::{Batch, Halves};
use super::error::{Error, Weights};
use super::lanes::Lanes;
use super::line::{Ends, Line, number, picked};
use super::search::tabled;
use super::{F, How, LANES, M, W};
use crate::s3tc::encode::colors::Palettes;

/// Sixteen blocks as fitted.
#[derive(Clone, Debug)]
pub(crate) struct Fits {
    /// The blocks' bytes, eight blocks and then the rest.
    pub(super) halves: [[u8; 4 * LANES]; 2],
    /// The weighted squared error of each, of the pixels that count; or 0
    /// where it isn't measured.
    pub(crate) errors: [u64; LANES],
    /// The blocks that BC1 reads in the mode of three colours, a bit each:
    /// those whose first endpoint is not the greater, with those of equal
    /// endpoints among them.
    pub(crate) three: u16,
}

impl Fits {
    /// Those of nothing.
    pub(crate) const NONE: Self = Self {
        halves: [[0; 4 * LANES]; 2],
        errors: [0; LANES],
        three: 0,
    };

    /// All sixteen blocks' bytes, eight blocks and then the rest.
    #[inline(always)]
    pub(crate) const fn bytes(&self) -> &[[u8; 4 * LANES]; 2] {
        &self.halves
    }

    /// Takes the block in `lane` of `other`, of `error`, in place of its own.
    #[inline(always)]
    pub(crate) fn take(&mut self, lane: usize, other: &Self, error: u64) {
        let block = *other.block(lane);
        self.halves[lane / 8].as_chunks_mut::<8>().0[lane % 8] = block;
        self.errors[lane] = error;
        let bit = 1 << lane;
        self.three = self.three & !bit | other.three & bit;
    }

    /// The bytes of the block in `lane`.
    #[inline(always)]
    pub(crate) fn block(&self, lane: usize) -> &[u8; 8] {
        &self.halves[lane / 8].as_chunks::<8>().0[lane % 8]
    }
}

/// Blocks as the fits leave them: their endpoints and what else says how
/// their pixels are coded.
pub(super) struct Coded<S: Simd> {
    pub(super) ends: Ends<S>,
    /// Those of three colours.
    pub(super) three: M<S>,
    /// Those of one colour, at place 1.
    pub(super) alone: M<S>,
    pub(super) error: Error<S>,
    /// The places of the pixels of the rest, two bits each, where they are
    /// known.
    pub(super) words: Option<u32x16<S>>,
}

impl<S: Simd> Coded<S> {
    /// Looks up the blocks of one colour, which is the last of their `bounds`,
    /// or black where no pixel counts: with the palette that is nearest, and
    /// of two as near the one that the vendors' roundings stray less from.
    /// Those in `must` can't have four colours.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn look_up<const WEIGHTED: bool>(
        &mut self,
        simd: S,
        batch: &Batch,
        (bounds, must): (&[[W<S>; 2]; 3], M<S>),
        (how, weights): (&How, &Weights),
    ) {
        let colors = [bounds[0][1], bounds[1][1], bounds[2][1]];
        let four = tabled::<S, false>(simd, &colors);
        let half = tabled::<S, true>(simd, &colors);
        let zero = W::splat(simd, 0);
        // The error of a pixel by each, and the most that it is by a vendor's.
        // They are a few steps off, which fits by any weights.
        let [mut four_off, mut half_off, mut four_most, mut half_most] = [zero; 4];
        for channel in 0..3 {
            let weight = W::splat(simd, how.weights[channel] as i32);
            let off = four.values[channel] - colors[channel];
            four_off += off * off * weight;
            let off = half.values[channel] - colors[channel];
            half_off += off * off * weight;
            let most = four.furthest[channel];
            four_most += most * most * weight;
            let most = half.furthest[channel];
            half_most += most * most * weight;
        }
        let mut three = must;
        if how.palettes != Palettes::Four {
            three |= half_off.simd_lt(four_off);
            three |= half_off.simd_eq(four_off) & half_most.simd_lt(four_most);
        }
        let ends = picked(three, &half.ends, &four.ends);
        self.ends = picked(self.alone, &ends, &self.ends);
        self.three |= self.alone & three;
        if how.measured {
            let mut n = u32x16::splat(simd, 16);
            if WEIGHTED {
                n = u32x16::splat(simd, 0);
                for row in &batch.counts {
                    let row = u8x64::load_array_ref(simd, row).bitcast::<u32x16<S>>();
                    n += row & u32x16::splat(simd, 0x0101_0101);
                }
                n = (n * u32x16::splat(simd, 0x0101_0101)) >> 24;
            }
            let error = three.select(half_off, four_off) * n.bitcast::<W<S>>();
            let error = Error::small(simd, error, weights);
            self.error = error.or(self.alone, &self.error, weights);
        }
    }

    /// The blocks' bytes, those with `clear` pixels giving them code 3.
    ///
    /// They are `PLAIN` where every one is of four colours and has more than
    /// one.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn packed<H: Halves<S>, const PLAIN: bool>(
        &self,
        simd: S,
        colors: &Lanes<'_, S, H>,
        clear: u32x16<S>,
        (weights, measured): (&Weights, bool),
        fits: &mut Fits,
    ) {
        let (three, alone) = if PLAIN {
            (M::splat(simd, false), M::splat(simd, false))
        } else {
            (self.three, self.alone)
        };
        let low = u32x16::splat(simd, 0x5555_5555);
        let mut words = if let Some(words) = self.words {
            words
        } else {
            let parts = three.select(F::splat(simd, 2.0), F::splat(simd, 3.0));
            let line = Line::new(simd, &self.ends, &colors.weights, parts);
            line.words(simd, colors.halves)
        };
        words = alone.select(low, words);
        let (first, second) = (number(&self.ends, 0), number(&self.ends, 1));
        // Endpoints in the other mode's order change places.
        let mut swap = first.simd_lt(second);
        let same = first.simd_eq(second);
        if !PLAIN {
            // Endpoints that are the same have one colour, which is code 0.
            words = same.select(u32x16::splat(simd, 0), words);
            swap = (swap ^ three) & !same;
        }
        // Place 0 is code 0 and the last is 1, and the places between follow.
        // In bits, the high one and the low one of a place are `h` and `l`:
        // of four colours a code's are `h ^ l` and `h`, and of three, `l` and
        // `h`.
        words = (swap & !three).select(!words, words);
        let (h, l) = ((words >> 1) & low, words & low);
        let mut codes = ((h ^ l) << 1) | h;
        if !PLAIN {
            let turned = swap.select(low & !(h | l), h);
            codes = three.select((l << 1) | turned, codes) | clear;
        }
        let front = swap.select(second, first) | (swap.select(first, second) << 16);
        let (start, rest) = front.bitcast::<u32x16<S>>().interleave(codes);
        fits.three = (three | same).to_bitmask() as u16;
        start.bitcast::<u8x64<S>>().store_array(&mut fits.halves[0]);
        rest.bitcast::<u8x64<S>>().store_array(&mut fits.halves[1]);
        if measured {
            fits.errors = self.error.numbers(weights);
        }
    }
}
