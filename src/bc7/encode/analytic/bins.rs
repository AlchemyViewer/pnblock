//! A batch's open blocks binned by how their alpha is coded, and each
//! bin's estimates: of its whole blocks first, then of the partitions of
//! those the whole blocks leave open. Every family's batch runs them so,
//! each family with its own estimates.

use fearless_simd::Simd;

use super::kernel::{BATCH, LANES};

const _: () = assert!(BATCH.is_power_of_two(), "a count masked by BATCH - 1");

/// What a block's alpha is: 255 in every pixel, 0 in every pixel and held
/// there, or anything else.
#[derive(Clone, Copy)]
pub(super) enum Bin {
    Held = 0,
    Clear = 1,
    Free = 2,
}

/// The blocks of a batch in each [`Bin`], by their places in the batch.
pub(super) struct Bins {
    at: [[u8; BATCH]; 3],
    count: [usize; 3],
}

impl Bins {
    /// No blocks in any bin.
    pub(super) const NONE: Self = Self {
        at: [[0; BATCH]; 3],
        count: [0; 3],
    };

    /// Adds the `at`th block of the batch to `bin`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn add(&mut self, bin: Bin, at: usize) {
        let bin = bin as usize;
        // A bin holds a batch at most: the mask, a power of two less one,
        // changes no count and spares a check of each.
        self.at[bin][self.count[bin] & (BATCH - 1)] = at as u8;
        self.count[bin] += 1;
    }

    /// The blocks in `bin`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(&self, bin: Bin) -> &[u8] {
        let bin = bin as usize;
        &self.at[bin][..self.count[bin]]
    }
}

/// A family's estimates of a group of blocks, kept in its `Work`: of the
/// whole blocks, and of the partitions of those the whole blocks leave
/// open; of opaque blocks where `HELD`, or of those whose alpha is held at 0
/// where `CLEAR` too.
/// Their arrays of lanes are written in its `Room`, set up once an encode.
pub(super) trait Estimates {
    /// Where the family's estimates and fits keep their numbers.
    type Work;
    /// Where they write their arrays of lanes at an instruction set.
    type Room<S: Simd>;
    /// Whether any block's alpha is held at 0 ([`Bin::Clear`]).
    const CLEARS: bool;

    /// The estimates of the whole blocks of `group`, in the units `wf`.
    /// Whether they settle each block, a bit a lane.
    fn whole<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        places: (&mut Self::Work, &mut Self::Room<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) -> u64;

    /// The estimates of the partitions of the blocks of `group`, which
    /// [`Estimates::whole`] left open.
    fn partitions<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        places: (&mut Self::Work, &mut Self::Room<S>),
        group: &[u8],
        wf: &[f32; 4],
    );
}

/// The estimates of every block in `bins`, a bin at a time, in the units
/// `held_wf` for opaque blocks and `wf` for the others.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn estimate<S: Simd, E: Estimates>(
    simd: S,
    family: &E,
    (work, room): (&mut E::Work, &mut E::Room<S>),
    bins: &Bins,
    (held_wf, wf): (&[f32; 4], &[f32; 4]),
) {
    bin::<S, E, true, false>(simd, family, (work, room), bins.of(Bin::Held), held_wf);
    if E::CLEARS {
        bin::<S, E, true, true>(simd, family, (work, room), bins.of(Bin::Clear), wf);
    }
    bin::<S, E, false, false>(simd, family, (work, room), bins.of(Bin::Free), wf);
}

/// [`estimate`] of the blocks `blocks` of one bin.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn bin<S: Simd, E: Estimates, const HELD: bool, const CLEAR: bool>(
    simd: S,
    family: &E,
    (work, room): (&mut E::Work, &mut E::Room<S>),
    blocks: &[u8],
    wf: &[f32; 4],
) {
    let mut open = [0u8; BATCH];
    let mut open_count = 0;
    for group in blocks.chunks(LANES) {
        let settled = family.whole::<S, HELD, CLEAR>(simd, (work, room), group, wf);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                // The blocks open are a batch's at most, as in `Bins::add`.
                open[open_count & (BATCH - 1)] = at;
                open_count += 1;
            }
        }
    }
    for group in open[..open_count].chunks(LANES) {
        family.partitions::<S, HELD, CLEAR>(simd, (work, room), group, wf);
    }
}
