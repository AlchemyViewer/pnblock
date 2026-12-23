//! The fit kernel: sixteen planes of one shape in a vector's lanes, a lane
//! a plane, fitted by stages.
//!
//! A plane is a block's subset in some of its channels, stored as its mode
//! stores it. Planes of one shape (their count of channels, bits, P-bits
//! and index bits) are fitted together, each lane taking the operations a
//! plane fitted alone takes, on the same numbers in the same order, so the
//! blocks are those of a plane at a time at every instruction set. A fit is
//! made of stages, each taken in the form an effort asks:
//!
//! - **Assign**: each pixel's first level;
//! - **Solve**: the endpoints of least squares for those levels;
//! - **Round**: the endpoints as stored, under each setting of the P-bits;
//! - **Index**: each pixel's last level against them;
//! - **Settle**: what alpha's ends must keep, and the price of a pixel at 0
//!   or 255 whose alpha decodes otherwise.
//!
//! Turning blocks' bytes into lanes ([`load`]) and placing a plane's fields
//! in its block's bits ([`place`]) are shared. Loading a bin's planes into
//! the lanes and storing the blocks stay with the caller, whose batches
//! differ.
//!
//! A product added to a sum where both are whole numbers under 2^24 for
//! every input is one fused multiply-add, where the instruction set has
//! one: exact either way, it is the same number at every level. Nothing
//! else is fused, since a product that rounds would round once fused and
//! twice not.

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, mask32x16, u32x16};

use super::{Tuning, UNLIMITED, price_in};
use crate::encode::color::weigh::Weigh;
use assign::{even, outline, scatter, sums};
use index::along;
use layout::{Shape, WEIGHT_MAGIC};
use round::to_nearest;
use settle::lean::{Extremes, priced_alone};
use settle::{Pins, Priced, priced};

pub(in crate::bc7::encode::analytic) mod assign;
pub(in crate::bc7::encode::analytic) mod index;
pub(in crate::bc7::encode::analytic) mod layout;
pub(in crate::bc7::encode::analytic) mod load;
pub(in crate::bc7::encode::analytic) mod place;
pub(in crate::bc7::encode::analytic) mod round;
#[cfg(any(feature = "unstable-measure", test))]
pub(in crate::bc7::encode::analytic) mod scaled;
pub(in crate::bc7::encode::analytic) mod settle;
pub(in crate::bc7::encode::analytic) mod solve;

pub(in crate::bc7::encode::analytic) type F<S> = f32x16<S>;
pub(in crate::bc7::encode::analytic) type U<S> = u32x16<S>;
pub(in crate::bc7::encode::analytic) type M<S> = mask32x16<S>;
pub(in crate::bc7::encode::analytic) type I<S> = i32x16<S>;

/// Planes a vector's lanes hold.
pub(in crate::bc7::encode::analytic) const LANES: usize = 16;

/// Blocks a batch holds: enough that the bins of a batch fill most of
/// their lanes, and as many as a block's place in its batch, a byte, can
/// number. With half as many, Fast's encode took a tenth longer.
pub(in crate::bc7::encode::analytic) const BATCH: usize = 256;

/// Each lane's bit `bit` of `bits` set, as a mask.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn bit<S: Simd>(simd: S, bits: U<S>, bit: usize) -> M<S> {
    (bits & U::splat(simd, 1 << bit)).simd_ne(U::splat(simd, 0))
}

/// `a` where `take`, `b` otherwise.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn pick<S: Simd>(take: M<S>, a: F<S>, b: F<S>) -> F<S> {
    take.select(a, b)
}

/// Room for the lanes' arrays of sixteen vectors, a vector a pixel: set up
/// once an encode and written in place group after group. Below AVX-512 a
/// vector of sixteen lanes is two or four registers, and such an array
/// lives in memory: as a value of its own it would be set to zeros and
/// copied out for every group.
pub(in crate::bc7::encode::analytic) struct Room<S: Simd> {
    /// A group's pixels in up to four channels.
    pub(in crate::bc7::encode::analytic) x: [[F<S>; 16]; 4],
    /// For each pixel, the lanes whose plane fits it.
    pub(in crate::bc7::encode::analytic) keep: [M<S>; 16],
    /// What a fit writes as it goes.
    pub(in crate::bc7::encode::analytic) fit: Spare<S>,
}

/// The room a fit of sixteen planes writes as it goes ([`Room`]).
pub(in crate::bc7::encode::analytic) struct Spare<S: Simd> {
    /// The planes' pixels each lane fits, the others at nothing; at the
    /// image's edge, those a subset lacks at its mean ([`filled`]).
    pub(in crate::bc7::encode::analytic) kept: [[F<S>; 16]; 4],
    /// Each pixel's place along its plane's axis, and the weight of its
    /// first level.
    pub(in crate::bc7::encode::analytic) at: [F<S>; 16],
    pub(in crate::bc7::encode::analytic) weight: [F<S>; 16],
    /// Each pixel's index: of the fit kept, of a second fit, and of a
    /// plane of one value.
    pub(in crate::bc7::encode::analytic) indices: [[U<S>; 16]; 3],
    /// Each pixel's alpha, and the lanes where it is at 0 or 255
    /// ([`Priced`]).
    pub(in crate::bc7::encode::analytic) value: [I<S>; 16],
    pub(in crate::bc7::encode::analytic) extreme: [M<S>; 16],
}

impl<S: Simd> Room<S> {
    /// Room for an encode's groups at `simd`'s instruction set.
    ///
    /// Out of line, as [`Spare::new`] and [`repeated`] are, so that each part
    /// is written where its caller keeps it: made inline, each array and the
    /// spare was made on the stack and copied in, which took the room's size
    /// in its frame twice over.
    #[inline(never)]
    pub(in crate::bc7::encode::analytic) fn new(simd: S) -> Self {
        let (zero, none) = simd.vectorize(
            #[inline(always)]
            || (F::splat(simd, 0.0), M::from_bitmask(simd, 0)),
        );
        Self {
            x: repeated(repeated(zero)),
            keep: repeated(none),
            fit: Spare::new(simd),
        }
    }
}

impl<S: Simd> Spare<S> {
    /// A [`Room`]'s spare at `simd`'s instruction set, out of line
    /// ([`Room::new`]).
    #[inline(never)]
    fn new(simd: S) -> Self {
        let (zero, none, unsigned, signed) = simd.vectorize(
            #[inline(always)]
            || {
                (
                    F::splat(simd, 0.0),
                    M::from_bitmask(simd, 0),
                    U::splat(simd, 0),
                    I::splat(simd, 0),
                )
            },
        );
        Self {
            kept: repeated(repeated(zero)),
            at: repeated(zero),
            weight: repeated(zero),
            indices: repeated(repeated(unsigned)),
            value: repeated(signed),
            extreme: repeated(none),
        }
    }
}

/// An array of `N` of `value`, made by a function of its own so that it is
/// written where its caller keeps it ([`Room::new`]).
#[inline(never)]
pub(in crate::bc7::encode::analytic) fn repeated<T: Copy, const N: usize>(value: T) -> [T; N] {
    [value; N]
}

/// The first `N` of four channels' arrays, in place.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn channels<T, const N: usize>(
    all: &mut [T; 4],
) -> &mut [T; N] {
    match all.first_chunk_mut::<N>() {
        Some(first) => first,
        None => unreachable!("at most four channels"),
    }
}

/// The planes as fitted, a lane a plane: each end's channels as stored and
/// each end's P-bit, each pixel's index, and the error. The indices are
/// written where the fit was given room for them ([`Spare::indices`]).
pub(in crate::bc7::encode::analytic) struct Fits<'a, S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) stored: [[U<S>; N]; 2],
    pub(in crate::bc7::encode::analytic) p: [U<S>; 2],
    pub(in crate::bc7::encode::analytic) indices: &'a mut [U<S>; 16],
    pub(in crate::bc7::encode::analytic) errors: U<S>,
}

impl<S: Simd, const N: usize> Fits<'_, S, N> {
    /// Takes `other`'s fit of each lane of `lanes`, a bit each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn take(&mut self, other: &Fits<'_, S, N>, lanes: u16) {
        let simd = other.errors.simd;
        let lanes = M::from_bitmask(simd, u64::from(lanes));
        self.take_where(other, lanes);
    }

    /// Takes `other`'s fit of each lane of `lanes`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn take_where(
        &mut self,
        other: &Fits<'_, S, N>,
        lanes: M<S>,
    ) {
        for (stored, other) in self.stored.iter_mut().zip(&other.stored) {
            for (stored, &other) in stored.iter_mut().zip(other) {
                *stored = lanes.select(other, *stored);
            }
        }
        for (p, &other) in self.p.iter_mut().zip(&other.p) {
            *p = lanes.select(other, *p);
        }
        for (index, &other) in self.indices.iter_mut().zip(other.indices.iter()) {
            *index = lanes.select(other, *index);
        }
        self.errors = lanes.select(other.errors, self.errors);
    }

    /// Takes the free fit `free` of each lane whose error is over `margin`
    /// times the free one's: both whole numbers under 2^28, and the
    /// margin at most 15. At a price on `extremes`, in place of that, of
    /// each lane whose error and the price of the pixels at 0 or 255 it
    /// loses are over the free one's: under 2^28 and 2^24; at a price no
    /// error reaches, of each that loses more, or as many and is over.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn keep_free(
        &mut self,
        free: &Fits<'_, S, N>,
        margin: u32,
        extremes: Option<&Priced<'_, S, N>>,
    ) {
        let simd = free.errors.simd;
        let over = match extremes {
            Some(extremes) if extremes.price == UNLIMITED => {
                let (lost, lost_free) = (extremes.lost(self), extremes.lost(free));
                lost.simd_gt(lost_free)
                    | (lost.simd_eq(lost_free) & self.errors.simd_gt(free.errors))
            }
            Some(extremes) => {
                let price = U::splat(simd, extremes.price);
                let pinned = self.errors + price * extremes.lost(self);
                pinned.simd_gt(free.errors + price * extremes.lost(free))
            }
            None => self.errors.simd_gt(free.errors * U::splat(simd, margin)),
        };
        self.take_where(free, over);
    }
}

/// The format's weight of each lane's level `level` of `index_bits` bits:
/// [`bptc::weights`](crate::bptc::weights), by the rounding the corrected indices take it by.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn level_weight<S: Simd>(level: I<S>, index_bits: u8) -> I<S> {
    let simd = level.simd;
    let top = I::splat(simd, (1 << index_bits) - 1);
    let magic = I::splat(simd, WEIGHT_MAGIC[usize::from(index_bits - 2) % 3]);
    (((level << 7) + top) * magic) >> 16
}

/// The value decoded at the weight `w` between the ends as they widen, the
/// first `low` and the step to the second `span`: the format's
/// interpolation, `(64 - w) low + w high + 32` over 64 and its floor, which
/// is `low` and the floor of `w span + 32` over 64.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn decode<S: Simd>(low: I<S>, span: I<S>, w: I<S>) -> I<S> {
    low + ((w * span + I::splat(low.simd, 32)) >> 6)
}

/// Sixteen planes' pixels and weights, a lane a plane, the pixels where
/// they were loaded ([`Room`]).
pub(in crate::bc7::encode::analytic) struct Planes<'a, S: Simd, const N: usize> {
    /// Each channel's sixteen pixels, as floats.
    pub(in crate::bc7::encode::analytic) x: &'a [[F<S>; 16]; N],
    /// The pixels of each plane's subset that the image has, a bit each.
    pub(in crate::bc7::encode::analytic) mask: U<S>,
    /// For each pixel, the lanes whose subset holds it and the image has
    /// it: those its sums and errors count.
    pub(in crate::bc7::encode::analytic) keep: &'a [M<S>; 16],
    /// Each channel's weight, as a float and as a whole number.
    pub(in crate::bc7::encode::analytic) w: [F<S>; N],
    pub(in crate::bc7::encode::analytic) wi: [I<S>; N],
}

/// Endpoints as rounded, a lane a plane: each end's channels as stored and
/// as they widen, whole numbers in floats, and each end's P-bit.
pub(in crate::bc7::encode::analytic) struct Ends<S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) stored: [[U<S>; N]; 2],
    pub(in crate::bc7::encode::analytic) wide: [[F<S>; N]; 2],
    pub(in crate::bc7::encode::analytic) p: [U<S>; 2],
}

/// `code` of `precision` bits as the decoder widens it to eight.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn widen<S: Simd>(code: U<S>, precision: u32) -> U<S> {
    (code << (8 - precision)) | (code >> (2 * precision - 8))
}

/// What the first assignment gives sixteen planes, a lane a plane: the
/// count of each subset's pixels, each channel's sum over them, the sums of
/// the assignment's weights and of their squares, each channel's `Q`, and
/// the real endpoints; and the lanes whose plane has no axis, a bit each.
pub(in crate::bc7::encode::analytic) struct First<S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) n: F<S>,
    pub(in crate::bc7::encode::analytic) sum: [F<S>; N],
    pub(in crate::bc7::encode::analytic) w1: F<S>,
    pub(in crate::bc7::encode::analytic) w2: F<S>,
    pub(in crate::bc7::encode::analytic) q: [F<S>; N],
    pub(in crate::bc7::encode::analytic) targets: [[F<S>; N]; 2],
    pub(in crate::bc7::encode::analytic) flat: u16,
}

/// The endpoints of the planes `planes`, whose first assignment is `first`,
/// rounded by the form with alpha's ends as `pins` say, stored as `shape`
/// ([`round::round`]), and their last indices and error, corrected,
/// `unit` where every weight is 1 ([`index::corrected`]), and at a price
/// on `extremes`, [`settle::priced`]. A pixel's index is written in the
/// lanes `inside` holds for it; the indices go to `indices`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn finish<'f, S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    (planes, inside): (&Planes<'_, S, N>, &[M<S>; 16]),
    first: &First<S, N>,
    pins: Option<&Pins<S, N>>,
    (shape, unit): (Shape, bool),
    extremes: Option<&Priced<'_, S, N>>,
    indices: &'f mut [U<S>; 16],
) -> Fits<'f, S, N> {
    let ends = round::round::<S, N, KIND>(simd, first, &planes.w, pins, shape);
    let mut errors = index::corrected::<S, N>(
        simd,
        (planes, inside),
        &ends,
        (shape.index_bits, unit),
        indices,
    );
    if let Some(extremes) = extremes
        && let Some(changes) =
            priced::<S, N>(simd, (planes.x, &planes.wi), &ends, extremes, indices)
    {
        let mut total = errors.cast_signed();
        for (&wi, &changes) in planes.wi.iter().zip(&changes) {
            total += wi * changes;
        }
        errors = total.cast_unsigned();
    }
    Fits {
        stored: ends.stored,
        p: ends.p,
        indices,
        errors,
    }
}

/// Where a fit's planes go, `T` as fitted: the caller's packing of each
/// plane's fields into its block.
pub(in crate::bc7::encode::analytic) trait Pack<T> {
    /// Packs the sixteen planes `fitted`.
    fn pack(&mut self, fitted: &T);
}

/// Sixteen planes' pixels, a lane a plane: each channel's sixteen, and
/// for each pixel the lanes whose plane fits it.
pub(in crate::bc7::encode::analytic) type Pixels<'a, S, const N: usize> =
    (&'a [[F<S>; 16]; N], &'a [M<S>; 16]);

/// Sixteen planes as the lean fit fits them, a lane a plane: their
/// ends as rounded, each pixel's index, and the error, in total where
/// every weight is 1 and by channel otherwise. Held where the fit made
/// them: moved into a value of their own, they were copied, every bin.
pub(in crate::bc7::encode::analytic) struct LeanFits<'a, S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) rounded: &'a Ends<S, N>,
    pub(in crate::bc7::encode::analytic) indices: &'a [U<S>; 16],
    pub(in crate::bc7::encode::analytic) errors: &'a [F<S>; N],
}

/// The sixteen planes `planes`, the first `count` of them, stored as
/// `shape` and of the settings of the P-bits of row `KIND`, fitted as the
/// quick fit fits them, Fast's and Default's, under `tuning`: the levels
/// spread along each plane's axis over its pixels' span, drawn in by the
/// tuning's insets ([`assign::spread`]), the endpoints of least squares in
/// 32-bit floats ([`solve::quick`]), and [`finish`]; with alpha's ends held as each lane's code in `pins`
/// says ([`settle::pins_of`]); `unit` where every weight is 1, and the
/// price read in a unit of `2^shift`. Pinned, and free where the pinned
/// fit's error is over the free one's by more than the tuning's margin, or
/// at a price, its error and the price of what it loses over the free
/// one's; a plane of one value fitted as one ([`settle::one_value`]).
/// Each plane's ends, P-bits, indices and error go to `out`, which packs
/// them, there to be read in place: a fit of sixteen planes is too large
/// to hand back without a copy. The lanes to be fitted alone, a bit each:
/// those whose plane is of one value and which no setting and index fit
/// as pinned, and at the edge those whose subset lies wholly past the
/// image.
///
/// `edge` is for a bin holding a block at the image's edge: for each
/// pixel, the lanes whose subset holds it, whether the image has it or
/// not. Such a plane is fitted as the quick fit fits it ([`filled`]). A bin
/// of whole blocks has none and pays nothing for edges.
///
/// Every array of sixteen vectors the fit makes is written in `spare`.
#[expect(
    clippy::too_many_arguments,
    reason = "the planes, how they are stored and fitted, the room and where they go"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn fit_quick<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    (planes, edge): (&Planes<'_, S, N>, Option<&[M<S>; 16]>),
    (pins, count): (&[u8; 16], usize),
    shape: Shape,
    (unit, shift): (bool, u8),
    tuning: &Tuning,
    spare: &mut Spare<S>,
    out: &mut impl for<'f> Pack<Fits<'f, S, N>>,
) -> u32 {
    let Spare {
        kept,
        at,
        weight,
        indices,
        value,
        extreme,
    } = spare;
    let [fitted_indices, free_indices, one_indices] = indices;
    let assigned = assign::spread::<S, N>(
        simd,
        planes,
        (shape.index_bits, tuning, edge.is_some()),
        channels(kept),
        (at, weight),
    );
    let first = solve::quick::<S, N>(simd, planes, &assigned);
    let pins = settle::pins_of::<S, N>(simd, pins, &first.targets, shape);
    // The pixels at 0 or 255 of the planes alpha's ends are pinned in,
    // where they have a price; a plane with any has pins.
    let price = price_in(tuning.price_of(), shift);
    let extremes = match &pins {
        Some(pins) if price != 0 => Some(settle::extremes_of::<S, N>(
            simd,
            (planes.x, planes.keep),
            (pins, shape, price),
            (value, extreme),
        )),
        _ => None,
    };
    let extremes = extremes.as_ref();
    // At a block's edge, each pixel of a subset the image lacks is indexed
    // at the subset's mean, as the quick fit sees it ([`filled`]).
    let lacking = match edge {
        Some(inside) => filled::<S, N>(simd, planes, inside, &first, channels(kept)),
        None => None,
    };
    let planes = lacking.as_ref().unwrap_or(planes);
    let inside = edge.unwrap_or(planes.keep);
    let mut fitted = finish::<S, N, KIND>(
        simd,
        (planes, inside),
        &first,
        pins.as_ref(),
        (shape, unit),
        extremes,
        fitted_indices,
    );
    // Pinned, and free where the pinned fit's error is over the free one's
    // by more than the margin, or at a price, its error and the price of
    // what it loses over the free one's.
    let margin = tuning.margin_of();
    if margin != 0 && pins.is_some() {
        let free = finish::<S, N, KIND>(
            simd,
            (planes, inside),
            &first,
            None,
            (shape, unit),
            extremes,
            free_indices,
        );
        fitted.keep_free(&free, margin, extremes);
    }
    let lanes = (1u32 << count) - 1;
    let flat = u32::from(first.flat) & lanes;
    // A plane of no pixel the image has, a subset of a block at its edge
    // wholly past it, is fitted alone, as the quick fit codes it: flat, at
    // the block's own mean.
    let mut alone = match edge {
        Some(_) => planes.mask.simd_eq(U::splat(simd, 0)).to_bitmask() as u32 & lanes,
        None => 0,
    };
    if flat != 0 {
        let mut one = settle::one_value::<S, N, KIND>(
            simd,
            planes,
            &first,
            (pins.as_ref(), shape),
            one_indices,
        );
        alone |= u32::from(one.unreached) & flat;
        if margin != 0 && pins.is_some() {
            // The free fit's indices are taken where they were kept: that
            // room is free again.
            let free =
                settle::one_value::<S, N, KIND>(simd, planes, &first, (None, shape), free_indices);
            one.fitted.keep_free(&free.fitted, margin, extremes);
        }
        fitted.take(&one.fitted, flat as u16);
    }
    out.pack(&fitted);
    alone
}

/// Sixteen planes, a lane a plane, fitted as the lean fit fits them,
/// Fastest's and Faster's: the
/// planes' pixels `x`, those each fits `keep`, and whether every lane's
/// fits all sixteen, `full`; each subset's count `n`, each channel's weight
/// `wv`, and `unit` where every weight is 1; each plane's pixels at 0 and
/// 255 where its alpha counts, `extremes`, which channel of each is alpha,
/// a bit each, and what the P-bits are held at where the shape holds them;
/// under `lean` and the metric `weigh`. The subset's sums and axis, the
/// first levels and their least squares ([`assign::even`]), alpha's ends
/// pinned ([`settle::lean::pins_in`]) and the ends rounded to the nearest
/// codes ([`round::to_nearest`]), the last indices ([`index::along`]), and
/// at a price, the pixels at 0 or 255 moved to a level that keeps them
/// ([`settle::priced`]); the planes go to `out`, which packs them in place.
/// Every array of sixteen vectors the fit makes is written in `spare`.
#[expect(
    clippy::too_many_arguments,
    reason = "the planes, how they are stored and fitted, the room and where they go"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn fit_lean<S: Simd, const N: usize>(
    simd: S,
    ((x, keep), full): (Pixels<'_, S, N>, bool),
    (n, wv, unit): (F<S>, &[F<S>; N], bool),
    (extremes, alpha, held_p): (&Extremes<S>, U<S>, U<S>),
    shape: Shape,
    (lean, weigh): (&super::lean::Lean, &Weigh),
    spare: &mut Spare<S>,
    out: &mut impl for<'a> Pack<LeanFits<'a, S, N>>,
) {
    let Spare {
        kept,
        at,
        indices,
        value,
        extreme,
        ..
    } = spare;
    let [indices, ..] = indices;
    // The plane's sums, over its subset's pixels: where every plane is
    // whole, its pixels as they are, read in place.
    let (sum, products) = if full {
        sums::<S, N>(x)
    } else {
        let kept = channels::<_, N>(kept);
        masked::<S, N>(simd, x, keep, kept);
        sums::<S, N>(kept)
    };
    let s = scatter::<S, N>(n, &sum, &products);
    let axis = outline::<S, N>(&s, wv, lean.turns).axis;
    let top = f32::from((1u16 << shape.index_bits) - 1);
    let pixels = (x, keep);
    let (targets, flat) = if full {
        even::<S, N, true>(simd, pixels, (n, &sum), (wv, &axis, top), at)
    } else {
        even::<S, N, false>(simd, pixels, (n, &sum), (wv, &axis, top), at)
    };
    let pins = settle::lean::pins_in::<S, N>(simd, extremes, alpha, &targets, shape);
    let rounded = to_nearest::<S, N>(
        simd,
        pins.as_ref(),
        &targets,
        wv,
        alpha,
        (shape, held_p),
        flat,
    );
    let (line, scale) = ((&rounded.wide, wv), (top, unit));
    let mut errors = match (full, lean.corrects(&shape)) {
        (true, false) => along::<S, N, true, false>(simd, pixels, line, scale, indices),
        (false, false) => along::<S, N, false, false>(simd, pixels, line, scale, indices),
        (true, true) => along::<S, N, true, true>(simd, pixels, line, scale, indices),
        (false, true) => along::<S, N, false, true>(simd, pixels, line, scale, indices),
    };
    // Pixels at 0 or 255 moved to a level that keeps them, at a price, and
    // each lane's error changed by what that changes. A plane of one
    // channel, alpha alone, keeps every such pixel, so none is checked: each
    // is at an end pinned to it, so its place along the line is 0, or the
    // top level within a rounding (a product times the top over the same
    // product), its index is that end's, and it decodes to the end exactly.
    // Builds with debug assertions check every one and hold it so.
    if let Some(pins) = &pins
        && lean.price != 0
        && (N > 1 || cfg!(debug_assertions))
    {
        let prices = settle::lean::priced_of::<S, N>(
            simd,
            extremes,
            (pins, shape, price_in(lean.price, weigh.shift)),
            (value, extreme),
        );
        // The lanes' 32 bits hold a pixel's error by weights that sum to at
        // most 2^15; past that, a lane at a time in 64.
        let changes = if weigh.sum() <= 1 << 15 {
            let mut wi = [I::splat(simd, 0); N];
            for (wi, w) in wi.iter_mut().zip(wv) {
                *wi = w.to_int::<I<S>>();
            }
            priced::<S, N>(simd, (x, &wi), &rounded, &prices, indices)
        } else {
            priced_alone::<S, N>(simd, (x, &prices), (&rounded.wide, wv), indices)
        };
        debug_assert!(
            N > 1 || changes.is_none(),
            "a plane of alpha alone keeps its pixels at 0 and 255"
        );
        for (k, &changes) in changes.iter().flatten().enumerate() {
            // Whole numbers under 2^24, exact.
            let errors = &mut errors[if unit { 0 } else { k }];
            *errors += changes.to_float::<F<S>>();
        }
    }
    out.pack(&LeanFits {
        rounded: &rounded,
        indices,
        errors: &errors,
    });
}

/// The pixels `x` each lane keeps, `keep`, and the others at nothing, in
/// `kept`: each its own select, written in place.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn masked<S: Simd, const N: usize>(
    simd: S,
    x: &[[F<S>; 16]; N],
    keep: &[M<S>; 16],
    kept: &mut [[F<S>; 16]; N],
) {
    let zero = F::splat(simd, 0.0);
    for (kept, x) in kept.iter_mut().zip(x) {
        for ((kept, &x), &keep) in kept.iter_mut().zip(x).zip(keep) {
            *kept = pick(keep, x, zero);
        }
    }
}

/// The planes `planes`, whose first assignment's counts and sums are
/// `first`'s, as the quick fit sees them for their last indices at a
/// block on the image's edge: each pixel of a lane's subset that the image
/// lacks at the subset's mean in each channel, rounded as the quick fit
/// rounds it, `(2 sum + n) / 2n` and its floor, whole numbers exact in a
/// float, the pixels written in `room`. Nothing where no lane lacks one.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn filled<'a, S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'a, S, N>,
    inside: &[M<S>; 16],
    first: &First<S, N>,
    room: &'a mut [[F<S>; 16]; N],
) -> Option<Planes<'a, S, N>> {
    let mut any = M::from_bitmask(simd, 0);
    for (&inside, &keep) in inside.iter().zip(planes.keep) {
        any |= inside & !keep;
    }
    if any.to_bitmask() == 0 {
        return None;
    }
    let two = F::splat(simd, 2.0);
    for ((x, room), &sum) in planes.x.iter().zip(room.iter_mut()).zip(&first.sum) {
        let mean = ((two * sum + first.n) / (two * first.n)).floor();
        for (((room, &x), &inside), &keep) in room.iter_mut().zip(x).zip(inside).zip(planes.keep) {
            *room = (inside & !keep).select(mean, x);
        }
    }
    Some(Planes {
        x: room,
        mask: planes.mask,
        keep: planes.keep,
        w: planes.w,
        wi: planes.wi,
    })
}
