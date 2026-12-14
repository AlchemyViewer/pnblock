//! Round: a plane's real endpoints as stored, under each setting of its
//! P-bits.

use core::ops::{Add, Mul, Sub};

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, f64x8, i32x16, mask32x16, mask64x8, u32x16};

type F<S> = f32x16<S>;
type U<S> = u32x16<S>;
type M<S> = mask32x16<S>;
type I<S> = i32x16<S>;
type D<S> = f64x8<S>;

use crate::block::PBits;

use super::super::lean::Shape;
use super::super::quick::{SETTING_COUNTS, SETTINGS};
use super::settle::Pins;
use super::{Ends, First, widen};

/// Sixteen numbers in 64-bit floats, eight lanes a vector, the lanes in
/// order.
#[derive(Clone, Copy)]
pub(in crate::encode::analytic) struct Wide<S: Simd>([D<S>; 2]);

/// A mask of sixteen lanes of 64 bits, eight a vector.
#[derive(Clone, Copy)]
pub(in crate::encode::analytic) struct Twin<S: Simd>([mask64x8<S>; 2]);

impl<S: Simd> Wide<S> {
    /// The sixteen lanes of `x`, exactly.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn of(x: F<S>) -> Self {
        let (low, high) = x.widen();
        Self([low, high])
    }

    /// `x` in every lane.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn splat(simd: S, x: f64) -> Self {
        Self([D::splat(simd, x); 2])
    }

    /// Whether each lane is under `other`'s.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn under(self, other: Self) -> Twin<S> {
        Twin([self.0[0].simd_lt(other.0[0]), self.0[1].simd_lt(other.0[1])])
    }
}

impl<S: Simd> Add for Wide<S> {
    type Output = Self;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(self, rhs: Self) -> Self {
        Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1]])
    }
}

impl<S: Simd> Sub for Wide<S> {
    type Output = Self;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sub(self, rhs: Self) -> Self {
        Self([self.0[0] - rhs.0[0], self.0[1] - rhs.0[1]])
    }
}

impl<S: Simd> Mul for Wide<S> {
    type Output = Self;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn mul(self, rhs: Self) -> Self {
        Self([self.0[0] * rhs.0[0], self.0[1] * rhs.0[1]])
    }
}

impl<S: Simd> Twin<S> {
    /// The lanes of the bits `bits`, the lowest the first.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn of(simd: S, bits: u16) -> Self {
        Self([
            mask64x8::from_bitmask(simd, u64::from(bits & 0xFF)),
            mask64x8::from_bitmask(simd, u64::from(bits >> 8)),
        ])
    }

    /// A bit a lane, the first lowest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn bits(self) -> u16 {
        (self.0[0].to_bitmask() | self.0[1].to_bitmask() << 8) as u16
    }

    /// `a` where set, `b` otherwise.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn select(self, a: Wide<S>, b: Wide<S>) -> Wide<S> {
        Wide([
            self.0[0].select(a.0[0], b.0[0]),
            self.0[1].select(a.0[1], b.0[1]),
        ])
    }
}

/// Of the four pairs of an end's two values and the other's, scored by
/// their forms `forms[l][h]`, the least and which pair, as the quick fit
/// picks: the pair farthest apart first, so that it is kept where another
/// is as good, then both lower, both upper and the pair nearest together,
/// a later one kept only where its form is less. `turn` says the first
/// real end lies above the second, as a mask and a bit a lane. The pair
/// kept is the lanes that take each end's upper value, a bit a lane.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn least_pair<S: Simd>(
    forms: &[[Wide<S>; 2]; 2],
    turn: Twin<S>,
    turned: u16,
) -> (Wide<S>, u16, u16) {
    let apart = turn.select(forms[1][0], forms[0][1]);
    let near = turn.select(forms[0][1], forms[1][0]);
    let mut least = apart;
    let mut better = [0u16; 3];
    for (better, form) in better.iter_mut().zip([forms[0][0], forms[1][1], near]) {
        let under = form.under(least);
        least = under.select(form, least);
        *better = under.bits();
    }
    // The last that was better: both lower, both upper, or the pair
    // nearest together; or the pair farthest apart.
    let [lower, upper, nearest] = better;
    let both_upper = upper & !nearest;
    let farthest = !(lower | upper | nearest);
    let first = both_upper | (!turned & nearest) | (turned & farthest);
    let second = both_upper | (!turned & farthest) | (turned & nearest);
    (least, first, second)
}

/// The codes beside `value` of `precision` bits over the P-bits `p` where
/// `paired`, a lane a plane: `[under, under widened, over, over widened]`
/// as the quick fit's table holds them, made by the same rule.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn beside<S: Simd>(
    value: U<S>,
    precision: u8,
    paired: bool,
    p: U<S>,
) -> [U<S>; 4] {
    let simd = value.simd;
    let precision = u32::from(precision);
    let step = if paired { 2 } else { 1 };
    let mut code = value >> (8 - precision);
    if paired {
        code = code - ((code ^ p) & U::splat(simd, 1));
    }
    // Signed whole numbers as patterns of 32 bits: a code under nothing,
    // with its top bit set, is on its way to being replaced.
    let sign = U::splat(simd, 1 << 31);
    let negative = (code & sign).simd_ne(U::splat(simd, 0));
    let past = widen(code, precision).simd_gt(value) & !negative;
    code = past.select(code - U::splat(simd, step), code);
    let most = (1u32 << precision) - 1;
    let none = (code & sign).simd_ne(U::splat(simd, 0));
    let next = code + U::splat(simd, step);
    let fits = next.simd_le(U::splat(simd, most));
    let over = none.select(p, fits.select(next, code));
    let code = none.select(p, code);
    let shift = u32::from(paired);
    [
        code >> shift,
        widen(code, precision),
        over >> shift,
        widen(over, precision),
    ]
}

/// Whether each lane of `x` outside `flat`, a bit a lane, is a whole
/// number of magnitude under `2^bits`.
#[expect(
    clippy::float_cmp,
    reason = "a whole number is equal to itself made whole, exactly"
)]
pub(in crate::encode::analytic) fn whole_under<S: Simd>(x: Wide<S>, bits: u32, flat: u16) -> bool {
    let bound = (1u64 << bits) as f64;
    let mut every = true;
    for (half, x) in x.0.iter().enumerate() {
        let values: [f64; 8] = (*x).into();
        for (at, &value) in values.iter().enumerate() {
            let outside = flat >> (8 * half + at) & 1 == 0;
            every &=
                !outside || (value < bound && value > -bound && value == (value as i64) as f64);
        }
    }
    every
}

/// `n * wide - sum`: an end's value in a channel, `wide` as it widens, in
/// the form's measure, `n` times it less the channel's sum.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn about<S: Simd>(n: F<S>, wide: U<S>, sum: F<S>) -> Wide<S> {
    Wide::of(n * wide.cast_signed().to_float::<F<S>>() - sum)
}

/// Each setting of the P-bits of row `KIND` rounded, a lane a plane: for
/// each, the pair of codes each channel's ends take, and where there are
/// more settings than one, the setting's forms summed by the channels'
/// weights; the real endpoints as whole numbers; and, where there is one
/// setting, each end's codes in each channel.
pub(in crate::encode::analytic) struct Candidates<S: Simd, const N: usize> {
    values: [[U<S>; N]; 2],
    uppers: [[[u16; 2]; N]; 4],
    totals: [Wide<S>; 4],
    kept: [[[U<S>; 4]; 2]; N],
}

/// The endpoints of the planes whose first assignment is `first`, their
/// channels weighed by `w`, stored as `shape`, with alpha's ends as `pins`
/// say: [`Plane::fit_along`](super::super::quick::Plane::fit_along)'s rounding of the real endpoints by the form
/// under each setting of the P-bits of row `KIND` ([`each_setting`]), the
/// setting of least form kept, the first of those as good
/// ([`least_form`]), and its ends ([`ends_of`]).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn round<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    first: &First<S, N>,
    w: &[F<S>; N],
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> Ends<S, N> {
    let candidates = each_setting::<S, N, KIND>(simd, first, w, pins, shape);
    let chosen = least_form::<S, N, KIND>(simd, &candidates, pins, shape);
    ends_of::<S, N, KIND>(simd, &candidates, &chosen, pins, shape)
}

/// The planes whose first assignment is `first`, their channels weighed by
/// `w`, stored as `shape`, with alpha's ends as `pins` say, rounded under
/// each setting of the P-bits of row `KIND`: each channel's pair of the
/// codes beside its real ends of least form, the pair farthest apart kept
/// where another is as good, and each setting's forms summed by the
/// channels' weights.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn each_setting<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    first: &First<S, N>,
    w: &[F<S>; N],
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> Candidates<S, N> {
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    // The P-bit of each row of codes beside a value the settings read: the
    // one setting's, or each.
    let alone = settings.len() == 1;
    let rows = if alone { 1 } else { 2 };
    let row_bits = if alone {
        [u32::from(settings[0][0]); 2]
    } else {
        [0, 1]
    };
    let ones = [M::from_bitmask(simd, 0), M::from_bitmask(simd, 0xFFFF)];
    let mut values = [[U::splat(simd, 0); N]; 2];
    for (values, targets) in values.iter_mut().zip(&first.targets) {
        for (value, &target) in values.iter_mut().zip(targets) {
            *value = target.to_int::<I<S>>().cast_unsigned();
        }
    }
    // The form's factors: `a`, `2 * b` and `g`, whole numbers.
    let (n, w1, w2) = (first.n, first.w1, first.w2);
    let a = Wide::of(w2);
    let twice_b = Wide::of(F::splat(simd, 2.0) * (F::splat(simd, 64.0) * w1 - w2));
    let g = Wide::of(F::splat(simd, 4096.0) * n - F::splat(simd, 128.0) * w1 + w2);
    let zero = Wide::splat(simd, 0.0);
    // For each setting and channel, the lanes that take each end's upper
    // value, and each setting's forms summed by the channels' weights.
    let mut uppers = [[[0u16; 2]; N]; 4];
    let mut totals = [zero; 4];
    // Each end's codes in each channel, kept where there is one setting.
    let mut kept = [[[U::splat(simd, 0); 4]; 2]; N];
    for k in 0..N {
        let q = Wide::of(F::splat(simd, 128.0) * first.q[k]);
        let sum = first.sum[k];
        let turn_lanes = first.targets[0][k].simd_gt(first.targets[1][k]);
        let turned = turn_lanes.to_bitmask() as u16;
        let turn = Twin::of(simd, turned);
        // Under each row's P-bit, each end's two values in the form's
        // measure, and each end's own terms, `g * e0^2 + q * e0` and
        // `a * e1^2 - q * e1`, and the factor of the term of both.
        let mut t0 = [[zero; 2]; 2];
        let mut t1 = [[zero; 2]; 2];
        let mut cross = [[zero; 2]; 2];
        let mut e1 = [[zero; 2]; 2];
        for row in 0..rows {
            let p = U::splat(simd, row_bits[row]);
            let mut low = beside(values[0][k], precision, paired, p);
            let mut high = beside(values[1][k], precision, paired, p);
            if let Some(pins) = pins {
                let row_ones = ones[(row_bits[row] & 1) as usize];
                pins.apply(&mut low, 0, k, pins.reach(0, row_ones, paired));
                pins.apply(&mut high, 1, k, pins.reach(1, row_ones, paired));
            }
            let e0 = [about(n, low[1], sum), about(n, low[3], sum)];
            e1[row] = [about(n, high[1], sum), about(n, high[3], sum)];
            if alone {
                kept[k] = [low, high];
            }
            for l in 0..2 {
                t0[row][l] = e0[l] * (g * e0[l] + q);
                cross[row][l] = twice_b * e0[l];
                t1[row][l] = e1[row][l] * (a * e1[row][l] - q);
                debug_assert!(
                    whole_under(t0[row][l], 44, first.flat)
                        && whole_under(t1[row][l], 44, first.flat)
                        && whole_under(cross[row][l] * e1[row][l], 44, first.flat),
                    "a form's terms whole numbers a float holds"
                );
            }
        }
        let weight = Wide::of(w[k]);
        for (s, setting) in settings.iter().enumerate() {
            let (r0, r1) = if alone {
                (0, 0)
            } else {
                (usize::from(setting[0] & 1), usize::from(setting[1] & 1))
            };
            let mut forms = [[zero; 2]; 2];
            for (l, forms) in forms.iter_mut().enumerate() {
                for (h, form) in forms.iter_mut().enumerate() {
                    *form = t0[r0][l] + cross[r0][l] * e1[r1][h] + t1[r1][h];
                }
            }
            let (least, l, h) = least_pair(&forms, turn, turned);
            uppers[s][k] = [l, h];
            if !alone {
                totals[s] = totals[s] + weight * least;
                debug_assert!(
                    whole_under(totals[s], 50, first.flat),
                    "a setting's forms by the weights whole numbers a float holds"
                );
            }
        }
    }
    Candidates {
        values,
        uppers,
        totals,
        kept,
    }
}

/// The setting of least form in each lane of `candidates`, a bit a lane a
/// setting, the first of those as good; a setting that cannot reach what
/// `pins` hold is none. Where there is one setting, it.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn least_form<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    candidates: &Candidates<S, N>,
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> [u16; 4] {
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let paired = shape.p != PBits::None;
    let alone = settings.len() == 1;
    let totals = &candidates.totals;
    // The setting of least form, the first of those as good; one that
    // cannot reach what is pinned is none.
    let mut chosen = [0u16; 4];
    if alone {
        chosen[0] = u16::MAX;
    } else {
        let mut best = Wide::splat(simd, f64::INFINITY);
        for (s, setting) in settings.iter().enumerate() {
            let mut total = totals[s];
            if let Some(pins) = pins {
                let dead = pins.dead(*setting, paired);
                if dead != 0 {
                    total = Twin::of(simd, dead).select(Wide::splat(simd, f64::INFINITY), total);
                }
            }
            let better = total.under(best);
            best = better.select(total, best);
            let bits = better.bits();
            for chosen in &mut chosen[..s] {
                *chosen &= !bits;
            }
            chosen[s] = bits;
        }
    }
    chosen
}

/// The endpoints of `candidates` under the setting each lane takes,
/// `chosen`, a bit a lane a setting, stored as `shape`, with alpha's ends
/// as `pins` say: each end's codes beside its real value under the P-bit
/// it takes, and of those the pair of the setting taken.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn ends_of<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    candidates: &Candidates<S, N>,
    chosen: &[u16; 4],
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> Ends<S, N> {
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let alone = settings.len() == 1;
    let (values, uppers, kept) = (&candidates.values, &candidates.uppers, &candidates.kept);
    let mut p_bits = [0u16; 2];
    for (s, setting) in settings.iter().enumerate() {
        for end in 0..2 {
            if setting[end] == 1 {
                p_bits[end] |= chosen[s];
            }
        }
    }
    let p_ones = [
        M::from_bitmask(simd, u64::from(p_bits[0])),
        M::from_bitmask(simd, u64::from(p_bits[1])),
    ];
    let p = [
        p_ones[0].select(U::splat(simd, 1), U::splat(simd, 0)),
        p_ones[1].select(U::splat(simd, 1), U::splat(simd, 0)),
    ];
    // Each end's values under its P-bit as kept, and the pair kept.
    let mut stored = [[U::splat(simd, 0); N]; 2];
    let mut wide = [[U::splat(simd, 0); N]; 2];
    for k in 0..N {
        for end in 0..2 {
            let mut upper = 0;
            for s in 0..settings.len() {
                upper |= chosen[s] & uppers[s][k][end];
            }
            let near = if alone {
                kept[k][end]
            } else {
                let mut near = beside(values[end][k], precision, paired, p[end]);
                if let Some(pins) = pins {
                    pins.apply(&mut near, end, k, pins.reach(end, p_ones[end], paired));
                }
                near
            };
            let upper = M::from_bitmask(simd, u64::from(upper));
            stored[end][k] = upper.select(near[2], near[0]);
            wide[end][k] = upper.select(near[3], near[1]);
        }
    }
    Ends { stored, wide, p }
}
