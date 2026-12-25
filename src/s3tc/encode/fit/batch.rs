//! The colours of sixteen blocks as the fits take them: a [`Batch`], and the
//! halves of its rows in vectors ([`Halves`]).

use fearless_simd::prelude::*;
use fearless_simd::{u8x16, u8x64, u16x32, u32x16};

use super::pack::Fits;
use super::{How, I, LANES, Plan, boxed, fitted};
use crate::s3tc::encode::colors::Colors;

/// The colours of sixteen blocks, ready for the fits: aligned as the widest
/// vectors are, and first in the struct, so that no vector of them straddles
/// two lines of the cache.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Batch {
    /// Red, green and blue: each the blocks' four rows, one block's four
    /// pixels after another's.
    pub(in crate::s3tc::encode) rows: [[[u8; 4 * LANES]; 4]; 3],
    /// For each of a channel's, 255 where the pixel counts, and 0 where not.
    pub(in crate::s3tc::encode) counts: [[u8; 4 * LANES]; 4],
    /// Each block's transparent pixels, both bits of a pixel's code.
    pub(in crate::s3tc::encode) clear: [u32; LANES],
    /// Whether any pixel doesn't count.
    pub(in crate::s3tc::encode) weighted: bool,
}

impl Batch {
    /// Sixteen blocks of black.
    pub(crate) const fn new() -> Self {
        Self {
            rows: [[[0; 4 * LANES]; 4]; 3],
            counts: [[255; 4 * LANES]; 4],
            clear: [0; LANES],
            weighted: false,
        }
    }

    /// Puts up to sixteen blocks in the lanes, the first of them standing in
    /// for those there are too few of. Their weights and palettes are the
    /// fit's to say ([`How`]).
    pub(crate) fn put<'a>(&mut self, blocks: impl IntoIterator<Item = &'a Colors>) {
        let mut count = 0;
        self.weighted = false;
        for (lane, block) in blocks.into_iter().take(LANES).enumerate() {
            self.clear[lane] = 0;
            for (pixel, color) in block.rgb.iter().enumerate() {
                let at = 4 * lane + pixel % 4;
                for (rows, &value) in self.rows.iter_mut().zip(color) {
                    rows[pixel / 4][at] = value;
                }
                let counts = block.counts(pixel);
                self.counts[pixel / 4][at] = if counts { 255 } else { 0 };
                self.weighted |= !counts;
                self.clear[lane] |= (u32::from(block.clear >> pixel & 1) * 3) << (2 * pixel);
            }
            count = lane + 1;
        }
        self.fill(count);
    }

    /// Says that every pixel counts and none is transparent, of the blocks to
    /// be put here next.
    #[inline(always)]
    pub(crate) fn all_count(&mut self) {
        if self.weighted {
            self.counts = [[255; 4 * LANES]; 4];
            self.clear = [0; LANES];
            self.weighted = false;
        }
    }

    /// Says that of the row `y` of the first `count` blocks, the image has only
    /// the first `there` pixels: the rest don't count, and aren't transparent.
    pub(crate) fn absent(&mut self, y: usize, there: usize, count: usize) {
        self.counts[y][there..4 * count].fill(0);
        self.weighted |= there < 4 * count;
        for (lane, clear) in self.clear.iter_mut().enumerate() {
            let own = there.saturating_sub(4 * lane).min(4) as u32;
            let absent = 0xFF & !((1u32 << (2 * own)) - 1);
            *clear &= !(absent << (8 * y as u32));
        }
    }

    /// How many pixels of the first `count` blocks are transparent.
    #[inline(always)]
    pub(crate) fn transparent(&self, count: usize) -> u32 {
        if !self.weighted {
            return 0;
        }
        let codes: u32 = self.clear[..count].iter().map(|c| c.count_ones()).sum();
        codes / 2
    }

    /// Puts the first block in every lane from `count` on.
    pub(crate) fn fill(&mut self, count: usize) {
        let rows = self.rows.iter_mut().flatten();
        for row in rows.chain(&mut self.counts) {
            let (blocks, _) = row.as_chunks_mut::<4>();
            let first = blocks[0];
            blocks[count..].fill(first);
        }
        let first = self.clear[0];
        self.clear[count..].fill(first);
    }

    /// Each block fitted to `plan`.
    #[inline(always)]
    pub(crate) fn blocks<S: Simd>(&self, simd: S, plan: &Plan, how: &How) -> Fits {
        let mut fits = Fits::NONE;
        self.blocks_into(simd, plan, how, &mut fits);
        fits
    }

    /// The same into `fits`, whose errors are left as they are where `how`
    /// doesn't measure them: for the quickest plan, making and moving them
    /// is a part of the time.
    #[inline(always)]
    pub(crate) fn blocks_into<S: Simd>(&self, simd: S, plan: &Plan, how: &How, fits: &mut Fits) {
        if plan.starts.is_empty() {
            self.boxes(simd, how, fits);
        } else {
            self.searches(simd, plan, how, fits);
        }
    }

    /// [`Batch::blocks`] by the plan that searches nothing, and so needs far
    /// less of the stack than the rest.
    #[inline(never)]
    fn boxes<S: Simd>(&self, simd: S, how: &How, fits: &mut Fits) {
        simd.vectorize(
            #[inline(always)]
            || {
                if self.weighted {
                    boxed::<S, true>(simd, self, how, fits);
                } else {
                    boxed::<S, false>(simd, self, how, fits);
                }
            },
        );
    }

    /// [`Batch::blocks`] by a plan that searches.
    #[inline(never)]
    fn searches<S: Simd>(&self, simd: S, plan: &Plan, how: &How, fits: &mut Fits) {
        simd.vectorize(
            #[inline(always)]
            || {
                if self.weighted {
                    fitted::<S, true>(simd, self, plan, how, fits);
                } else {
                    fitted::<S, false>(simd, self, plan, how, fits);
                }
            },
        );
    }
}

/// Both bits of the code of each pixel of a row that `which` has at 255, and
/// not at 0, in each block's lowest byte.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::s3tc::encode) fn codes<S: Simd>(simd: S, which: u8x64<S>) -> u32x16<S> {
    // Two bits to each of a block's four bytes, and then all of them in the
    // highest: a sum of bits none of which meet.
    const CODES: [u8; 16] = [
        3, 12, 48, 192, 3, 12, 48, 192, 3, 12, 48, 192, 3, 12, 48, 192,
    ];
    let codes = which & u8x64::block_splat(u8x16::load_array_ref(simd, &CODES));
    let codes = codes.bitcast::<u32x16<S>>() * u32x16::splat(simd, 0x0101_0101);
    codes >> 24
}

/// A batch's colours in halves of rows, as the loops take them: a row's first
/// and third pixels, and then its second and fourth, so that nothing crosses
/// a lane. A loop or two takes them from the bytes as it goes, and a search
/// has them [`Split`] once.
pub(super) trait Halves<S: Simd>: Copy {
    /// The `half` of `channel`, of eight.
    fn half(self, simd: S, channel: usize, half: usize) -> I<S>;
}

impl<S: Simd> Halves<S> for &Batch {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn half(self, simd: S, channel: usize, half: usize) -> I<S> {
        let row = u8x64::load_array_ref(simd, &self.rows[channel][half / 2]);
        halves(simd, row)[half % 2]
    }
}

/// Every half of a batch.
pub(super) struct Split<S: Simd>(pub(super) [[I<S>; 8]; 3]);

impl<S: Simd> Halves<S> for &Split<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn half(self, _: S, channel: usize, half: usize) -> I<S> {
        self.0[channel][half]
    }
}

/// The first and third bytes of each four of `row`, and the second and fourth.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn halves<S: Simd>(simd: S, row: u8x64<S>) -> [I<S>; 2] {
    let pairs = row.bitcast::<u16x32<S>>();
    let even = pairs & u16x32::splat(simd, 0xFF);
    [even.bitcast(), (pairs >> 8).bitcast()]
}

/// The [`halves`] of a channel's four `rows`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn split<S: Simd>(simd: S, rows: &[[u8; 4 * LANES]; 4]) -> [I<S>; 8] {
    let [a, b] = halves(simd, u8x64::load_array_ref(simd, &rows[0]));
    let [c, d] = halves(simd, u8x64::load_array_ref(simd, &rows[1]));
    let [e, f] = halves(simd, u8x64::load_array_ref(simd, &rows[2]));
    let [g, h] = halves(simd, u8x64::load_array_ref(simd, &rows[3]));
    [a, b, c, d, e, f, g, h]
}
