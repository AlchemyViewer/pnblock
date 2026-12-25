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
//!    pixels gave already ([`lanes::Form`]). So all of the modes are compared
//!    without another look at the pixels. What rounding takes the first end off
//!    by, the second makes up for as well as it can.
//! 4. **The indices** are the nearest between the endpoints that are stored. A
//!    plan can start again from them, or move the endpoints a step at a time
//!    for as long as that is better.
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
use lanes::Pixels;

/// The blocks fitted at once.
pub(crate) const LANES: usize = 16;

/// How much of the fit is made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// Of one subset.
    one: Care,
    /// How many times the fit of one subset starts again from the endpoints it
    /// has stored.
    again: usize,
    /// How many partitions into two subsets are fitted, the likeliest first.
    partitions: usize,
    /// Of two subsets, for each partition.
    two: Care,
    /// How many times over each endpoint of the best of those is moved a step
    /// wherever that is better.
    sweeps: usize,
}

/// How carefully a line is fitted.
#[derive(Clone, Copy, Debug)]
struct Care {
    /// How many ways the indices are laid out to start with.
    starts: usize,
    /// How many times least squares is made, each from the ends of the last.
    rounds: usize,
    /// Whether each endpoint is tried from either side of where it would be.
    both: bool,
}

impl Care {
    /// With `starts` starts, two rounds of least squares. A third gains a
    /// hundredth of a decibel.
    const fn of(starts: usize) -> Self {
        Self {
            starts,
            rounds: 2,
            both: false,
        }
    }
}

impl Plan {
    /// One subset. The second start gains 0.05 dB for a tenth more time.
    const FASTEST: Self = Self {
        one: Care::of(2),
        again: 0,
        partitions: 0,
        two: Care::of(0),
        sweeps: 0,
    };

    /// The likeliest partition too.
    const FASTER: Self = Self {
        partitions: 1,
        two: Care::of(3),
        ..Self::FASTEST
    };

    /// Another partition, and more starts, which cost less than what follows
    /// them.
    const FAST: Self = Self {
        one: Care::of(4),
        partitions: 2,
        two: Care::of(8),
        ..Self::FASTEST
    };

    /// Six partitions. More of them gain nothing, and neither do more sweeps,
    /// which make a second round of least squares needless.
    const DEFAULT: Self = Self {
        one: Care {
            both: true,
            ..Care::of(4)
        },
        again: 1,
        partitions: 6,
        two: Care {
            rounds: 1,
            both: true,
            ..Care::of(8)
        },
        sweeps: 2,
    };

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
    /// What a squared error in each counts for, read but where every value of
    /// every block counts alike. Zero or more, and finite.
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
    /// its error where it is `measured`.
    pub(crate) fn blocks<S: Simd, const SIGNED: bool>(
        &self,
        simd: S,
        plan: &Plan,
        measured: bool,
        fits: &mut Fits,
    ) {
        if self.alike != u16::MAX {
            self.fitted::<S, SIGNED, true>(simd, plan, measured, fits);
        }
        if self.alike == 0 {
            return;
        }
        // The sums of weights of 1 are not rounded as those of none are, and a
        // block is to be the same whatever lies beside it.
        let (words, about, low) = (fits.words, fits.about, fits.low);
        self.fitted::<S, SIGNED, false>(simd, plan, measured, fits);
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

    #[inline(never)]
    fn fitted<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
        &self,
        simd: S,
        plan: &Plan,
        measured: bool,
        fits: &mut Fits,
    ) {
        simd.vectorize(
            #[inline(always)]
            || fitted::<S, SIGNED, WEIGHTED>(simd, self, plan, measured, fits),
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
    /// What the fits of two subsets are made in.
    ranking: two::Ranked,
    halved: two::Halved,
}

impl Fits {
    pub(crate) const fn new() -> Self {
        Self {
            words: [[0; LANES]; 4],
            about: [0.0; LANES],
            low: [0; LANES],
            ranking: two::Ranked::new(),
            halved: two::Halved::new(),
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

/// The quick fit of `batch` by `plan`, in the format that is `SIGNED` or not,
/// with each block's error where it is `measured`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    batch: &Batch,
    plan: &Plan,
    measured: bool,
    fits: &mut Fits,
) {
    let pixels = Pixels::<S, WEIGHTED>::of(simd, batch);
    // The error is needed to choose between one subset and two.
    let measured = measured || plan.partitions > 0;
    let (fit, axes) = one::fitted::<S, SIGNED, WEIGHTED>(simd, &pixels, plan, measured);
    fit.store(simd, fits);
    if plan.partitions == 0 {
        return;
    }

    let mut error = [0.0; LANES];
    fit.error.by.store_array(&mut error);
    let (ranking, halved) = (&mut fits.ranking, &mut fits.halved);
    two::fitted::<S, SIGNED, WEIGHTED>(simd, &pixels, &axes, plan, ranking, halved);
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
