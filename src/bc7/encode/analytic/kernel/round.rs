//! Round: a plane's real endpoints as stored, under each setting of its
//! P-bits.

use fearless_simd::prelude::*;

use super::{F, I, M, U};

use crate::bc7::block::PBits;
use crate::bc7::encode::fit::planes::Shape;

use super::layout::{SETTING_COUNTS, SETTINGS};
use super::settle::Pins;
use super::{Ends, First, bit, pick, widen};

/// Of the four pairs of an end's two values and the other's, scored by
/// their forms `forms[l][h]`, the least and which pair, as the quick fit
/// picks: the pair farthest apart first, so that it is kept where another
/// is as good, then both lower, both upper and the pair nearest together,
/// a later one kept only where its form is less. `turn` says the first
/// real end lies above the second, as a mask and a bit a lane. The pair
/// kept is the lanes that take each end's upper value, a bit a lane.
#[cfg_attr(not(debug_assertions), inline(always))]
fn least_pair<S: Simd>(forms: &[[F<S>; 2]; 2], turn: M<S>, turned: u16) -> (F<S>, u16, u16) {
    let apart = turn.select(forms[1][0], forms[0][1]);
    let near = turn.select(forms[0][1], forms[1][0]);
    let mut least = apart;
    let mut better = [0u16; 3];
    for (better, form) in better.iter_mut().zip([forms[0][0], forms[1][1], near]) {
        let under = form.simd_lt(least);
        least = under.select(form, least);
        *better = under.to_bitmask() as u16;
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
///
/// Each half is a function of its own in a debug build, whose frames hold
/// every value a function names: one after the other, their frames are
/// never on the stack together.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn beside<S: Simd>(
    value: U<S>,
    precision: u8,
    paired: bool,
    p: U<S>,
) -> [U<S>; 4] {
    let precision = u32::from(precision);
    let code = code_under(value, precision, paired, p);
    codes_around(code, precision, paired, p)
}

/// The code under `value`, of `precision` bits over the P-bits `p` where
/// `paired`, for [`beside`]: the last that widens to `value` or less, its
/// top bit set where there is none.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn code_under<S: Simd>(value: U<S>, precision: u32, paired: bool, p: U<S>) -> U<S> {
    let simd = value.simd;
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
    past.select(code - U::splat(simd, step), code)
}

/// The code `code` under a value and the next over it, of `precision`
/// bits over the P-bits `p` where `paired`, each as it is stored and as it
/// widens, for [`beside`]: the lowest code where `code` is none, and `code`
/// again where it is the highest.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn codes_around<S: Simd>(code: U<S>, precision: u32, paired: bool, p: U<S>) -> [U<S>; 4] {
    let simd = code.simd;
    let step = if paired { 2 } else { 1 };
    let sign = U::splat(simd, 1 << 31);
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

/// `n * wide - sum`: an end's value in a channel, `wide` as it widens, in
/// the form's measure, `n` times it less the channel's sum.
#[cfg_attr(not(debug_assertions), inline(always))]
fn about<S: Simd>(n: F<S>, wide: U<S>, sum: F<S>) -> F<S> {
    n * wide.cast_signed().to_float::<F<S>>() - sum
}

/// Each setting of the P-bits of row `KIND` rounded, a lane a plane: for
/// each, the pair of codes each channel's ends take, and where there are
/// more settings than one, the setting's forms summed by the channels'
/// weights; and the real endpoints as whole numbers. The codes beside each
/// end are made again for the setting taken ([`ends_of`]), the same as
/// rounded: kept, they were set and copied for every group.
pub(in crate::bc7::encode::analytic) struct Candidates<S: Simd, const N: usize> {
    values: [[U<S>; N]; 2],
    uppers: [[[u16; 2]; N]; 4],
    totals: [F<S>; 4],
}

/// The form of a channel of sixteen planes under their first assignment, a
/// lane a plane: the count of the pixels and their sum, which an end's value
/// is measured by ([`about`]), and the factors `a`, `2 * b`, `g` and
/// `128 * Q`.
#[derive(Clone, Copy)]
pub(super) struct Form<S: Simd> {
    n: F<S>,
    sum: F<S>,
    a: F<S>,
    twice_b: F<S>,
    g: F<S>,
    q: F<S>,
}

impl<S: Simd> Form<S> {
    /// The form of an assignment of `n` pixels whose weights sum to `w1` and
    /// their squares to `w2`, of no channel yet.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn of(n: F<S>, w1: F<S>, w2: F<S>) -> Self {
        let simd = n.simd;
        let zero = F::splat(simd, 0.0);
        Self {
            n,
            sum: zero,
            a: w2,
            twice_b: F::splat(simd, 2.0) * (F::splat(simd, 64.0) * w1 - w2),
            g: F::splat(simd, 4096.0) * n - F::splat(simd, 128.0) * w1 + w2,
            q: zero,
        }
    }

    /// The form in a channel whose pixels sum to `sum` and whose `Q` is `q`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn channel(self, sum: F<S>, q: F<S>) -> Self {
        let q = F::splat(q.simd, 128.0) * q;
        Self { sum, q, ..self }
    }
}

/// The endpoints of the planes whose first assignment is `first`, their
/// channels weighed by `w`, stored as `shape`, with alpha's ends as `pins`
/// say: [`Plane::fit_along`](super::super::quick::Plane::fit_along)'s rounding of the real endpoints by the form
/// under each setting of the P-bits of row `KIND` ([`each_setting`]), the
/// setting of least form kept, the first of those as good
/// ([`least_form`]), and its ends ([`ends_of`]).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn round<S: Simd, const N: usize, const KIND: usize>(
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
/// each setting of the P-bits of row `KIND`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn each_setting<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    first: &First<S, N>,
    w: &[F<S>; N],
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> Candidates<S, N> {
    let mut candidates = Candidates::new(simd, &first.targets);
    // Whole numbers under 2^24, exact.
    let form = Form::of(first.n, first.w1, first.w2);
    for k in 0..N {
        let form = form.channel(first.sum[k], first.q[k]);
        candidates.round::<KIND>(simd, k, (&form, w[k]), &first.targets, pins, shape);
    }
    candidates
}

impl<S: Simd, const N: usize> Candidates<S, N> {
    /// The real endpoints `targets`, no channel rounded yet.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(simd: S, targets: &[[F<S>; N]; 2]) -> Self {
        let mut values = [[U::splat(simd, 0); N]; 2];
        for (values, targets) in values.iter_mut().zip(targets) {
            for (value, &target) in values.iter_mut().zip(targets) {
                *value = target.to_int::<I<S>>().cast_unsigned();
            }
        }
        Self {
            values,
            uppers: [[[0; 2]; N]; 4],
            totals: [F::splat(simd, 0.0); 4],
        }
    }

    /// Rounds the channel `k` of the real endpoints `targets` under each
    /// setting of the P-bits of row `KIND`, stored as `shape`, with alpha's
    /// ends as `pins` say: for each, the pair of the codes beside its real
    /// ends of least `form`, the pair farthest apart kept where another is
    /// as good, and its form added to the setting's by the channel's weight.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn round<const KIND: usize>(
        &mut self,
        simd: S,
        k: usize,
        (form, weight): (&Form<S>, F<S>),
        targets: &[[F<S>; N]; 2],
        pins: Option<&Pins<S, N>>,
        shape: Shape,
    ) {
        let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
        let paired = shape.p != PBits::None;
        let precision = shape.bits + u8::from(paired);
        // The P-bit of each row of codes beside a value the settings read:
        // the one setting's, or each.
        let alone = settings.len() == 1;
        let rows = if alone { 1 } else { 2 };
        let row_bits = if alone {
            [u32::from(settings[0][0]); 2]
        } else {
            [0, 1]
        };
        let ones = [M::from_bitmask(simd, 0), M::from_bitmask(simd, 0xFFFF)];
        let zero = F::splat(simd, 0.0);
        let &Form {
            n,
            sum,
            a,
            twice_b,
            g,
            q,
        } = form;
        let turn_lanes = targets[0][k].simd_gt(targets[1][k]);
        let turned = turn_lanes.to_bitmask() as u16;
        // Under each row's P-bit, each end's two values in the form's
        // measure, and each end's own terms, `g * e0^2 + q * e0` and
        // `a * e1^2 - q * e1`, and the factor of the term of both.
        let mut t0 = [[zero; 2]; 2];
        let mut t1 = [[zero; 2]; 2];
        let mut cross = [[zero; 2]; 2];
        let mut e1 = [[zero; 2]; 2];
        for row in 0..rows {
            let p = U::splat(simd, row_bits[row]);
            let mut low = beside(self.values[0][k], precision, paired, p);
            let mut high = beside(self.values[1][k], precision, paired, p);
            if let Some(pins) = pins {
                let row_ones = ones[(row_bits[row] & 1) as usize];
                pins.apply(&mut low, 0, k, pins.reach(0, row_ones, paired));
                pins.apply(&mut high, 1, k, pins.reach(1, row_ones, paired));
            }
            let e0 = [about(n, low[1], sum), about(n, low[3], sum)];
            e1[row] = [about(n, high[1], sum), about(n, high[3], sum)];
            for l in 0..2 {
                t0[row][l] = e0[l] * (g * e0[l] + q);
                cross[row][l] = twice_b * e0[l];
                t1[row][l] = e1[row][l] * (a * e1[row][l] - q);
            }
        }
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
            let (least, l, h) = least_pair(&forms, turn_lanes, turned);
            self.uppers[s][k] = [l, h];
            if !alone {
                self.totals[s] += weight * least;
            }
        }
    }
}

/// The setting of least form in each lane of `candidates`, a bit a lane a
/// setting, the first of those as good; a setting that cannot reach what
/// `pins` hold is none. Where there is one setting, it.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn least_form<S: Simd, const N: usize, const KIND: usize>(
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
        let mut best = F::splat(simd, f32::INFINITY);
        for (s, setting) in settings.iter().enumerate() {
            let mut total = totals[s];
            if let Some(pins) = pins {
                let dead = pins.dead(*setting, paired);
                if dead != 0 {
                    total = M::from_bitmask(simd, u64::from(dead))
                        .select(F::splat(simd, f32::INFINITY), total);
                }
            }
            let better = total.simd_lt(best);
            best = better.select(total, best);
            let bits = better.to_bitmask() as u16;
            for chosen in &mut chosen[..s] {
                *chosen &= !bits;
            }
            chosen[s] = bits;
        }
    }
    chosen
}

// A row of one setting holds both ends' P-bits alike: [`each_setting`]
// rounds its codes under the first, and [`ends_of`] makes them again under
// each end's own.
const _: () = {
    let mut kind = 0;
    while kind < 4 {
        assert!(
            SETTING_COUNTS[kind] != 1 || SETTINGS[kind][0][0] == SETTINGS[kind][0][1],
            "one setting's P-bits alike"
        );
        kind += 1;
    }
};

/// The endpoints of `candidates` under the setting each lane takes,
/// `chosen`, a bit a lane a setting, stored as `shape`, with alpha's ends
/// as `pins` say: each end's codes beside its real value under the P-bit
/// it takes, and of those the pair of the setting taken. Where there is
/// one setting, its P-bits are each lane's, both alike in every row of
/// one ([`SETTINGS`]): the codes [`each_setting`] rounded by.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn ends_of<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    candidates: &Candidates<S, N>,
    chosen: &[u16; 4],
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> Ends<S, N> {
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let (values, uppers) = (&candidates.values, &candidates.uppers);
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
    let mut wide = [[F::splat(simd, 0.0); N]; 2];
    for k in 0..N {
        for end in 0..2 {
            let mut upper = 0;
            for s in 0..settings.len() {
                upper |= chosen[s] & uppers[s][k][end];
            }
            let mut near = beside(values[end][k], precision, paired, p[end]);
            if let Some(pins) = pins {
                pins.apply(&mut near, end, k, pins.reach(end, p_ones[end], paired));
            }
            let upper = M::from_bitmask(simd, u64::from(upper));
            stored[end][k] = upper.select(near[2], near[0]);
            wide[end][k] = upper.select(near[3], near[1]).to_float::<F<S>>();
        }
    }
    Ends { stored, wide, p }
}

/// The value nearest `target` of the two [`beside`] it: as stored, as it
/// widens, and its distance. Where `forced`, the one over it where `up`,
/// under otherwise: the lean fit's `code` a lane a plane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn code<S: Simd>(
    beside: &[U<S>; 4],
    target: F<S>,
    up: M<S>,
    forced: M<S>,
) -> (U<S>, F<S>, F<S>) {
    let under_wide = beside[1].to_float::<F<S>>();
    let over_wide = beside[3].to_float::<F<S>>();
    let (under, over) = (target - under_wide, over_wide - target);
    let up = forced.select(up, over.simd_lt(under));
    (
        up.select(beside[2], beside[0]),
        pick(up, over_wide, under_wide),
        pick(up, over, under),
    )
}

/// The lean fit's `round_ends` a lane a plane: the endpoints nearest `targets` as
/// `shape` stores them, each end's P-bit the one that leaves its channels
/// nearest, alpha's ends as `pins` say, and where the shape holds the
/// P-bits, each lane's `held_p`. `alpha` has a lane's bit `k` set where its
/// `k`th channel is alpha.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn to_nearest<S: Simd, const N: usize>(
    simd: S,
    pins: Option<&Pins<S, N>>,
    targets: &[[F<S>; N]; 2],
    w: &[F<S>; N],
    alpha: U<S>,
    (shape, held_p): (Shape, U<S>),
    flat: M<S>,
) -> Ends<S, N> {
    let zero = F::splat(simd, 0.0);
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let mut is_alpha = [M::from_bitmask(simd, 0); N];
    for (k, is_alpha) in is_alpha.iter_mut().enumerate() {
        *is_alpha = bit(simd, alpha, k);
    }
    // Each end's pin, as the lanes' pins say: where it is pinned, where to
    // 255, and what to as stored and as it widens.
    let none = M::from_bitmask(simd, 0);
    let (pinned, to_255, pinned_code, pinned_wide) = match pins {
        Some(pins) => (
            pins.pinned,
            pins.high,
            pins.code,
            [
                pins.wide[0].to_float::<F<S>>(),
                pins.wide[1].to_float::<F<S>>(),
            ],
        ),
        None => ([none; 2], [none; 2], [U::splat(simd, 0); 2], [zero; 2]),
    };
    let mut stored = [[U::splat(simd, 0); N]; 2];
    let mut wide = [[zero; N]; 2];
    let up = [M::from_bitmask(simd, 0), M::from_bitmask(simd, 0xFFFF)];
    let mut values = [[U::splat(simd, 0); N]; 2];
    for end in 0..2 {
        for k in 0..N {
            values[end][k] = targets[end][k].to_int::<U<S>>();
        }
    }
    if !paired || shape.held {
        // One row of values: no P-bits, or both held, at each lane's
        // `held_p`.
        let p_row = if paired { held_p } else { U::splat(simd, 0) };
        for end in 0..2 {
            for k in 0..N {
                let near = beside(values[end][k], precision, paired, p_row);
                let (code, value, _) = code(&near, targets[end][k], up[end], flat);
                let pin = pinned[end] & is_alpha[k];
                stored[end][k] = pin.select(pinned_code[end], code);
                wide[end][k] = pick(pin, pinned_wide[end], value);
            }
        }
        return Ends {
            stored,
            wide,
            p: [p_row; 2],
        };
    }
    // Two rows, a P-bit each: each end under each, and its distance.
    let mut lifts = [zero; N];
    for k in 0..N {
        lifts[k] = pick(is_alpha[k], F::splat(simd, 4.0), F::splat(simd, 1.0));
    }
    let mut codes = [[[U::splat(simd, 0); N]; 2]; 2];
    let mut widened = [[[zero; N]; 2]; 2];
    let mut distance = [[zero; 2]; 2];
    for bit in 0..2 {
        for end in 0..2 {
            let mut far = zero;
            for k in 0..N {
                let near = beside(values[end][k], precision, true, U::splat(simd, bit as u32));
                let (code, value, off) = code(&near, targets[end][k], up[end], flat);
                codes[bit][end][k] = code;
                widened[bit][end][k] = value;
                far += lifts[k] * w[k] * off * off;
            }
            distance[bit][end] = far;
        }
    }
    // 255 is the greatest value stored over a P-bit of 1, and 0 the least
    // over 0: a pinned end reaches its value over one P-bit only, whose
    // row takes it.
    let mut reachable = [[M::from_bitmask(simd, 0xFFFF); 2]; 2];
    for end in 0..2 {
        let high = pinned[end] & to_255[end];
        let low = pinned[end] & !to_255[end];
        reachable[0][end] = !high;
        reachable[1][end] = !low;
        for k in 0..N {
            for (bit, take) in [(0, low & is_alpha[k]), (1, high & is_alpha[k])] {
                codes[bit][end][k] = take.select(pinned_code[end], codes[bit][end][k]);
                widened[bit][end][k] = pick(take, pinned_wide[end], widened[bit][end][k]);
            }
        }
    }
    let ones = if shape.p == PBits::Subset {
        let one = (distance[1][0] + distance[1][1]).simd_lt(distance[0][0] + distance[0][1]);
        [one, one]
    } else {
        [
            !reachable[0][0] | (reachable[1][0] & distance[1][0].simd_lt(distance[0][0])),
            !reachable[0][1] | (reachable[1][1] & distance[1][1].simd_lt(distance[0][1])),
        ]
    };
    let mut p = [U::splat(simd, 0); 2];
    for end in 0..2 {
        for k in 0..N {
            stored[end][k] = ones[end].select(codes[1][end][k], codes[0][end][k]);
            wide[end][k] = pick(ones[end], widened[1][end][k], widened[0][end][k]);
        }
        p[end] = ones[end].select(U::splat(simd, 1), U::splat(simd, 0));
    }
    Ends { stored, wide, p }
}
