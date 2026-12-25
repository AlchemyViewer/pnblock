//! A list a block of the choices predicted best, a lane a block.

use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::u8x64;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::super::super::kernel::load::entries;
use super::super::super::kernel::{F, LANES, U, pick};
use super::Work;

/// Each lane's entry at its place `knot`, under 32, of each of three
/// columns: picked out by one shuffle of each column's bytes where AVX-512
/// has it, and read a lane at a time elsewhere, where the shuffle takes many
/// instructions. The same numbers either way.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn entries_at<S: Simd>(
    simd: S,
    columns: (&[f32; 32], &[f32; 32], &[f32; 32]),
    knot: U<S>,
) -> (F<S>, F<S>, F<S>) {
    let (first_column, second_column, third_column) = columns;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx512().is_some() {
        // The bytes of each lane's entry: four from four times its place.
        let first = (knot & U::splat(simd, 31)) << 2;
        let bytes = first | (first << 8) | (first << 16) | (first << 24);
        let indices: u8x64<S> = (bytes + U::splat(simd, 0x0302_0100)).bitcast();
        return (
            entries(simd, first_column, indices),
            entries(simd, second_column, indices),
            entries(simd, third_column, indices),
        );
    }
    let knots: [u32; LANES] = knot.into();
    let (mut first, mut second, mut third) = ([0f32; LANES], [0f32; LANES], [0f32; LANES]);
    for (lane, &knot) in knots.iter().enumerate() {
        let knot = (knot & 31) as usize;
        first[lane] = first_column[knot];
        second[lane] = second_column[knot];
        third[lane] = third_column[knot];
    }
    (
        F::from_slice(simd, &first),
        F::from_slice(simd, &second),
        F::from_slice(simd, &third),
    )
}

/// A list of choices in lanes, a lane a block, that takes a choice offered
/// after every one offered before it, as the predictor's list does.
pub(super) trait Offered<S: Simd> {
    /// Offers `choice`, predicted at `cost`, in every lane.
    fn offer(&mut self, choice: U<S>, cost: F<S>);
}

/// The `KEPT` choices predicted best so far for sixteen blocks, a lane a
/// block, the least first: each place's choice as its bits, and its
/// prediction, infinity where none is yet. Fast's lists and Default's.
///
/// A choice offered is taken at the place of the first held choice
/// predicted over it, the rest moved down, so that of two predicted alike
/// the one offered first stays first: the predictor's list as it takes a
/// choice offered after those it holds. A prediction of no number is over
/// nothing and under nothing, and is never taken. (The predictor's list of
/// one takes one over any, and its longer lists put one after all they
/// hold; no estimate in the lanes is no number, every plane having pixels
/// and every cost being read off finite curves.)
#[derive(Clone, Copy)]
pub(super) struct Ranked<S: Simd, const KEPT: usize> {
    pub(super) choice: [U<S>; KEPT],
    pub(super) cost: [F<S>; KEPT],
}

impl<S: Simd, const KEPT: usize> Ranked<S, KEPT> {
    /// No choice yet.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(simd: S) -> Self {
        Self {
            choice: [U::splat(simd, 0); KEPT],
            cost: [F::splat(simd, f32::INFINITY); KEPT],
        }
    }

    /// Offers `choice`, predicted at `cost`, in every lane, after every
    /// choice offered before it: see the type's account.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn offer(&mut self, choice: U<S>, cost: F<S>) {
        for at in (1..KEPT).rev() {
            let before = cost.simd_lt(self.cost[at - 1]);
            let here = cost.simd_lt(self.cost[at]);
            self.cost[at] = pick(before, self.cost[at - 1], pick(here, cost, self.cost[at]));
            self.choice[at] =
                before.select(self.choice[at - 1], here.select(choice, self.choice[at]));
        }
        let here = cost.simd_lt(self.cost[0]);
        self.cost[0] = pick(here, cost, self.cost[0]);
        self.choice[0] = here.select(choice, self.choice[0]);
    }

    /// The lists of the blocks of `group` as kept in `work`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn load(simd: S, work: &Work, group: &[u8]) -> Self {
        let mut choices = [[0u32; LANES]; KEPT];
        let mut costs = [[f32::INFINITY; LANES]; KEPT];
        for (lane, &at) in group.iter().enumerate() {
            let at = usize::from(at);
            for place in 0..KEPT {
                choices[place][lane] = u32::from(work.listed[at][place]);
                costs[place][lane] = work.listed_cost[at][place];
            }
        }
        let mut list = Self::new(simd);
        for place in 0..KEPT {
            list.choice[place] = U::from_slice(simd, &choices[place]);
            list.cost[place] = F::from_slice(simd, &costs[place]);
        }
        list
    }

    /// Keeps the lists of the blocks of `group` in `work`, each of `KEPT`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn store(&self, work: &mut Work, group: &[u8]) {
        let mut choices = [[0u32; LANES]; KEPT];
        let mut costs = [[0f32; LANES]; KEPT];
        for place in 0..KEPT {
            choices[place] = self.choice[place].into();
            costs[place] = self.cost[place].into();
        }
        for (lane, &at) in group.iter().enumerate() {
            let at = usize::from(at);
            for place in 0..KEPT {
                work.listed[at][place] = choices[place][lane] as u16;
                work.listed_cost[at][place] = costs[place][lane];
            }
            work.listed_count[at] = KEPT as u8;
        }
    }
}

impl<S: Simd, const KEPT: usize> Offered<S> for Ranked<S, KEPT> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        Ranked::offer(self, choice, cost);
    }
}

#[cfg(test)]
mod tests;
