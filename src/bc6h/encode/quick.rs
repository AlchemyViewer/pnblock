//! The quick fits: sixteen blocks at a time, a block a lane, each to the best
//! of a few blocks, of one subset ([`one`]) or of two ([`two`]).
//!
//! What a lane comes to never depends on another, and nothing here is fused
//! or approximate, so a block comes out the same whatever lies beside it and
//! at every level.
//!
//! # The fit of a line
//!
//! 1. **The line.** The values of a block, or of a half of one, lie about a
//!    line, the first eigenvector of their covariance. Each pixel takes the
//!    nearest index between the outermost values along it. A plan can lay the
//!    indices out in other ways too, and goes on from those that fit best.
//! 2. **Least squares.** The ends that best fit those indices follow, and then
//!    the nearest indices between those ends. A plan does this once or more.
//! 3. **The mode.** Each mode has those ends in its own endpoints. With the
//!    indices held, the error of any ends is a sum of a few numbers that the
//!    pixels gave already ([`lanes::Form`]). So the modes are compared without
//!    another look at the pixels, but for those that the ends say are not worth
//!    it ([`lanes::Worth`]). What rounding takes the first end off by, the
//!    second makes up for as well as it can.
//! 4. **The indices** are the nearest between the endpoints that are stored. A
//!    plan can move those a step at a time where that is better.
//!
//! # Numbers
//!
//! All of it is in single floats. A value is a whole number of sixteen bits,
//! and so is an endpoint, which a float holds with bits to spare. Values are
//! taken from their block's mean, so that the sums of their squares are as
//! exact as the block is flat.

mod lanes;
mod one;
#[cfg(test)]
mod tests;
mod two;

use fearless_simd::prelude::*;

use crate::encode::Effort;
use lanes::{F, Pixels};

/// The blocks fitted at once.
pub(crate) const LANES: usize = 16;

/// How much of the fits is made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// How many ways the indices of one subset are laid out to start with.
    starts: usize,
    /// How many partitions into two subsets are fitted, the likeliest first.
    partitions: usize,
    /// Whether the first end of each half is tried from either side of where it
    /// would be. The second is always where it is best for the first.
    both: bool,
    /// How many times over each endpoint of the best block of either kind is
    /// moved a step wherever that is better.
    sweeps: usize,
}

impl Plan {
    /// One subset. The second start gains 0.05 dB for a tenth more time.
    const FASTEST: Self = Self {
        starts: 2,
        partitions: 0,
        both: false,
        sweeps: 0,
    };

    /// The two likeliest partitions too.
    const FASTER: Self = Self {
        starts: 4,
        partitions: 2,
        ..Self::FASTEST
    };

    /// Four partitions. The next would gain 0.01 dB.
    const FAST: Self = Self {
        partitions: 4,
        ..Self::FASTER
    };

    /// Six partitions, and every care there is. More partitions gain nothing,
    /// and neither do more sweeps.
    const DEFAULT: Self = Self {
        partitions: 6,
        both: true,
        sweeps: 2,
        ..Self::FASTER
    };

    /// Whether blocks are fitted with two subsets, which takes [`Twos`].
    pub(crate) const fn has_two(&self) -> bool {
        self.partitions > 0
    }

    /// The plan of `effort`. The reference search has none, and gets the
    /// default's.
    pub(crate) const fn of(effort: Effort) -> &'static Self {
        match effort {
            Effort::Fastest => &Self::FASTEST,
            Effort::Faster => &Self::FASTER,
            Effort::Fast => &Self::FAST,
            Effort::Default | Effort::Reference => &Self::DEFAULT,
        }
    }
}

/// The values of sixteen blocks, and what an error in each counts for.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Batch {
    /// By channel, pixel and block.
    pub(crate) values: [[[f32; LANES]; 16]; 3],
    /// What a squared error in each counts for, from 0 to 1, where a block's
    /// largest is 1: more would overflow the sums. The first pixel has to count
    /// for something, as one of every image's block does. Not read where every value
    /// of every block counts alike.
    pub(crate) weights: [[[f32; LANES]; 16]; 3],
    /// The blocks all of whose weights are 1, a bit each.
    pub(crate) alike: u16,
}

impl Batch {
    /// Sixteen blocks of 0.
    pub(crate) const fn new() -> Self {
        Self {
            values: [[[0.0; LANES]; 16]; 3],
            weights: [[[1.0; LANES]; 16]; 3],
            alike: u16::MAX,
        }
    }

    /// Each block fitted by `plan`, in the format that is `SIGNED` or not, with
    /// its error where it is `measured`. Without `twos` it has one subset.
    pub(crate) fn blocks<S: Simd, const SIGNED: bool>(
        &self,
        simd: S,
        plan: &Plan,
        measured: bool,
        fits: &mut Fits,
        mut twos: Option<&mut Twos>,
    ) {
        debug_assert!(self.alike == u16::MAX || self.weights_are_in_range());
        if self.alike != u16::MAX {
            self.fitted::<S, SIGNED, true>(simd, plan, measured, fits, twos.as_deref_mut());
        }
        if self.alike == 0 {
            return;
        }
        // The sums of weights of 1 are not rounded as those of none are, and a
        // block is to be the same whatever lies beside it.
        let (words, about, low) = (fits.words, fits.about, fits.low);
        self.fitted::<S, SIGNED, false>(simd, plan, measured, fits, twos);
        for lane in 0..LANES {
            if self.alike >> lane & 1 == 0 {
                for (to, from) in fits.words.iter_mut().zip(&words) {
                    to[lane] = from[lane];
                }
                fits.about[lane] = about[lane];
                fits.low[lane] = low[lane];
            }
        }
    }

    /// Whether every weight is from 0 to 1.
    fn weights_are_in_range(&self) -> bool {
        let mut all = self.weights.as_flattened().as_flattened().iter();
        all.all(|weight| (0.0..=1.0).contains(weight))
    }

    #[inline(never)]
    fn fitted<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
        &self,
        simd: S,
        plan: &Plan,
        measured: bool,
        fits: &mut Fits,
        twos: Option<&mut Twos>,
    ) {
        simd.vectorize(
            #[inline(always)]
            || fitted::<S, SIGNED, WEIGHTED>(simd, self, plan, measured, fits, twos),
        );
    }
}

/// The blocks of a batch: each block's four words, the lowest first.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Fits {
    pub(crate) words: [[u32; LANES]; 4],
    /// Each block's squared error, as the decoder has it, every value of the
    /// pixels that count alike, where the fit was asked for it: about, and the
    /// low 32 bits of the exact sum.
    about: [f32; LANES],
    low: [u32; LANES],
}

impl Fits {
    pub(crate) const fn new() -> Self {
        Self {
            words: [[0; LANES]; 4],
            about: [0.0; LANES],
            low: [0; LANES],
        }
    }

    /// The block of `lane`.
    pub(crate) fn block(&self, lane: usize) -> [u8; 16] {
        let mut block = [0; 16];
        for (bytes, words) in block.as_chunks_mut::<4>().0.iter_mut().zip(&self.words) {
            *bytes = words[lane].to_le_bytes();
        }
        block
    }

    /// The error of `lane`'s.
    pub(crate) fn error(&self, lane: usize) -> u64 {
        // The sum is of 48 squares under 2^32, and the float is off by less
        // than a millionth for each it adds: far less than half of what the low
        // bits leave out. So the nearest number with those bits is the sum.
        let low = self.low[lane];
        let above = (f64::from(self.about[lane]) - f64::from(low)) / 4_294_967_296.0;
        (((above + 0.5) as u64) << 32) + u64::from(low)
    }
}

/// What the fits of two subsets are made in, where a plan has any
/// ([`Plan::has_two`]).
#[derive(Clone, Debug)]
pub(crate) struct Twos {
    ranking: two::Ranked,
    halved: two::Halved,
}

impl Twos {
    pub(crate) const fn new() -> Self {
        Self {
            ranking: two::Ranked::new(),
            halved: two::Halved::new(),
        }
    }
}

/// How much greater the error of a block of one kind can be than that of the
/// other's, for it to be moved.
const NEAR: f32 = 1.5;

/// The quick fit of `batch` by `plan`, in the format that is `SIGNED` or not,
/// with each block's error where it is `measured`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    batch: &Batch,
    plan: &Plan,
    measured: bool,
    fits: &mut Fits,
    twos: Option<&mut Twos>,
) {
    let pixels = Pixels::<S, WEIGHTED>::of(simd, batch);
    // The error is needed to choose between one subset and two.
    let measured = measured || twos.is_some();
    let (mut one, axes) = one::fitted::<S, SIGNED, WEIGHTED>(simd, &pixels, plan, measured);
    // Nothing is better than a block that is exact.
    let left = one.error.by.simd_gt(F::splat(simd, 0.0));
    let Some(Twos { ranking, halved }) = twos.filter(|_| left.any_true()) else {
        one.store(simd, fits);
        return;
    };

    let mut two = two::fitted::<S, SIGNED, WEIGHTED>(simd, &pixels, &axes, plan, ranking);
    if plan.sweeps > 0 {
        // A block of either kind is moved where it could then be the better.
        let near = F::splat(simd, NEAR);
        let (a, b) = (one.error.by, two.error.by);
        let worth = a.simd_lt(b * near) & left;
        if worth.any_true() {
            let moved = one::nudged::<S, SIGNED, WEIGHTED>(simd, &pixels, &one, plan.sweeps);
            one = moved.or(worth, &one);
        }
        let worth = b.simd_lt(a * near);
        if worth.any_true() {
            let moved = two::nudged::<S, SIGNED, WEIGHTED>(simd, &pixels, &two, plan.sweeps);
            two = moved.or(worth, &two);
        }
    }
    one.store(simd, fits);
    two.store(simd, halved);
    let mut error = [0.0; LANES];
    one.error.by.store_array(&mut error);
    for (lane, error) in error.iter().enumerate() {
        if halved.error[lane] < *error {
            let block = halved.block(lane);
            for (bytes, words) in block.as_chunks::<4>().0.iter().zip(&mut fits.words) {
                words[lane] = u32::from_le_bytes(*bytes);
            }
            fits.about[lane] = halved.about[lane];
            fits.low[lane] = halved.low[lane];
        }
    }
}
