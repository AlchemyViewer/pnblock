//! The quick fit's endpoints: an assignment's sums ([`Sums`]), the real
//! endpoints of least squares they give, and those rounded to stored values
//! by the form, under each setting of the P-bits. The module above derives
//! them.

use core::hint::select_unpredictable;

use crate::bc7::block::PBits;
use crate::bc7::encode::scalar;

use super::super::kernel::layout::{SETTING_COUNTS, SETTINGS};
use super::super::stats::{Moments, PAIR, moments_into};
use super::Plane;
use super::index::PADDED;

/// A value of `precision` bits as the decoder widens it to eight
/// ([`scalar::widen`]), as a signed number; `code` is never negative.
pub(super) const fn widen(code: i32, precision: u8) -> i32 {
    scalar::widen(code as u32, precision) as i32
}

/// The two values an endpoint's channel can take beside `value` as codes
/// of `precision` bits, the lowest a P-bit and that `p` where `paired`:
/// the greatest at `value` or under it and the next above, each as it is
/// stored and as it widens, `[under, under widened, over, over widened]`.
/// Where there is none on one side, both are the nearest there is.
const fn beside(value: u8, precision: u8, paired: bool, p: u8) -> [u8; 4] {
    let value = value as i32;
    let (p, step) = if paired { (p as i32, 2) } else { (0, 1) };
    // A code is the stored bits over the P-bit: of the codes that end in
    // this P-bit, the greatest whose top bits are the value's or less, and
    // the one before where that widens past the value.
    let mut code = value >> (8 - precision);
    if paired {
        code -= (code ^ p) & 1;
    }
    if code >= 0 && widen(code, precision) > value {
        code -= step;
    }
    let most = (1 << precision) - 1;
    let over = if code < 0 {
        // Nothing at the value or under it: the least there is.
        code = p;
        code
    } else if code + step <= most {
        code + step
    } else {
        code
    };
    let shift = if paired { 1 } else { 0 };
    [
        (code >> shift) as u8,
        widen(code, precision) as u8,
        (over >> shift) as u8,
        widen(over, precision) as u8,
    ]
}

/// The row of [`BESIDE`] for codes of `precision` bits, 5 to 8, the lowest
/// a P-bit and that `p` where `paired`.
pub(in crate::bc7::encode::analytic) const fn row(precision: u8, paired: bool, p: u8) -> u8 {
    3 * (precision - 5) + if paired { 1 + (p & 1) } else { 0 }
}

/// [`beside`] for every value, a row for each precision of 5 to 8 bits,
/// without a P-bit and over each P-bit: 12 kilobytes.
pub(in crate::bc7::encode::analytic) static BESIDE: [[[u8; 4]; 256]; 12] = {
    let mut table = [[[0; 4]; 256]; 12];
    let mut precision = 5;
    while precision <= 8 {
        let mut kind = 0;
        while kind < 3 {
            let (paired, p) = (kind > 0, if kind == 2 { 1 } else { 0 });
            let mut value = 0;
            while value < 256 {
                table[row(precision, paired, p) as usize][value] =
                    beside(value as u8, precision, paired, p);
                value += 1;
            }
            kind += 1;
        }
        precision += 1;
    }
    table
};

/// Of the four pairs of an end's two values and the other's, scored by
/// their forms `forms[l][h]`, the least and which pair: the pair farthest
/// apart first, so that it is kept where another is as good, then both
/// lower, both upper, and the pair nearest together; `turn` says the
/// first real end lies above the second. Each pick is a select, and the
/// pair kept a code of the four, read back as its two halves from a
/// constant of four bits a half.
#[inline(always)]
fn least_pair(forms: [[f32; 2]; 2], turn: bool) -> (f32, usize, usize) {
    let (apart, near) =
        select_unpredictable(turn, (forms[1][0], forms[0][1]), (forms[0][1], forms[1][0]));
    let mut least = apart;
    let mut code = 0u32;
    for (next, form) in [(1, forms[0][0]), (2, forms[1][1]), (3, near)] {
        let better = form < least;
        least = select_unpredictable(better, form, least);
        code = select_unpredictable(better, next, code);
    }
    // By code, the first end's half and the second's: (0, 1), (0, 0),
    // (1, 1), (1, 0) unturned, the ends' halves swapped turned.
    let (firsts, seconds) = select_unpredictable(turn, (0b0101u32, 0b1100), (0b1100, 0b0101));
    (
        least,
        ((firsts >> code) & 1) as usize,
        ((seconds >> code) & 1) as usize,
    )
}

/// The value an end takes from the two beside its real one in a row of
/// [`BESIDE`], `[under, under widened, over, over widened]`: the lower
/// where `half` is 0 and the upper where 1, as stored and as it widens.
#[inline(always)]
fn pair_of(beside: [u8; 4], half: usize) -> [u8; 2] {
    let pair = u32::from_le_bytes(beside) >> (16 * (half & 1));
    [pair as u8, (pair >> 8) as u8]
}

/// The sums an assignment of indices is to the fit: see the module's
/// account of them.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Sums {
    /// The pixels, `n`.
    pub(super) n: i64,
    /// Of `w`.
    pub(super) w1: i64,
    /// Of `w^2`.
    pub(super) w2: i64,
    /// Of `w * (n * x - s)`, a channel each.
    pub(super) q: [i64; 4],
}

impl Sums {
    /// The form's factors `a`, `2 * b` and `g`, and `128 * Q` of
    /// `channel`, in 32-bit floats: whole numbers, exact.
    pub(super) fn factors(&self, channel: usize) -> [f32; 4] {
        [
            self.w2 as f32,
            (2 * (64 * self.w1 - self.w2)) as f32,
            (4096 * self.n - 128 * self.w1 + self.w2) as f32,
            (128 * self.q[channel]) as f32,
        ]
    }

    /// `4096 * n^2` times the squared error of `channel` with the
    /// endpoints `e0` and `e1`, each `n` times a code value less the
    /// channel's sum, less what does not depend on them: in 32-bit
    /// floats, each end's own term, `e0 * (g * e0 + q)` and
    /// `e1 * (a * e1 - q)`, and the term of both, `2 * b * e0` times `e1`,
    /// summed in that order, each step rounded as the lanes round it.
    pub(super) fn form(&self, channel: usize, e0: f32, e1: f32) -> f32 {
        let [a, twice_b, g, q] = self.factors(channel);
        e0 * (g * e0 + q) + twice_b * e0 * e1 + e1 * (a * e1 - q)
    }

    /// The real endpoints at which the form is least, in code values: an
    /// end a row, a channel a column, each held within 0 to 255, for the
    /// first `N` channels. `sum` is each channel's sum over the pixels.
    #[inline(always)]
    pub(super) fn targets_of<const N: usize>(&self, sum: &[i64; 4]) -> [[f32; 4]; 2] {
        let n = self.n as f32;
        let divisor = self.n * self.w2 - self.w1 * self.w1;
        let mut targets = [[0.0; 4]; 2];
        for channel in 0..N {
            // Each end is the mean and a step from it along the line. A
            // channel of one value has no step, and its mean is found
            // exactly.
            let mean = sum[channel] as f32 / n;
            let [low, high] = if divisor == 0 {
                // One index for every pixel: any endpoints that meet the
                // mean there. The mean at both ends does.
                [mean; 2]
            } else {
                // `n * divisor` is at most 2^24, which a float holds.
                let over = 1.0 / (self.n * divisor) as f32;
                let q = self.q[channel] as f32;
                let (w1, rest) = (self.w1 as f32, (64 * self.n - self.w1) as f32);
                [mean - (q * w1) * over, mean + (q * rest) * over]
            };
            targets[0][channel] = low.clamp(0.0, 255.0);
            targets[1][channel] = high.clamp(0.0, 255.0);
        }
        targets
    }
}

/// Two endpoints as stored, and as the decoder widens them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Ends {
    /// Each end's stored value in each channel.
    pub(super) stored: [[u8; 4]; 2],
    /// Each end's value in each channel, widened to eight bits.
    pub(super) wide: [[u8; 4]; 2],
    /// Each end's P-bit.
    pub(super) p: [u8; 2],
}

impl Plane<'_> {
    /// The settings the two ends' P-bits can take.
    pub(super) const fn settings(&self) -> &'static [[u8; 2]] {
        match self.p {
            PBits::None => &[[0, 0]],
            _ if self.p_one => &[[1, 1]],
            PBits::Endpoint => &[[0, 0], [0, 1], [1, 0], [1, 1]],
            PBits::Subset => &[[0, 0], [1, 1]],
        }
    }

    /// The two values an endpoint's channel can take beside `value`, over
    /// the P-bit `p` where the mode has P-bits: the greatest at `value` or
    /// under it and the next above, each as it is stored and as it widens.
    /// Where there is none on one side, both are the nearest there is.
    ///
    /// Read from [`BESIDE`], which [`beside`] made when the crate was
    /// compiled, for every precision a mode has.
    pub(super) fn beside(&self, value: u8, p: u8) -> [(u8, u8); 2] {
        let paired = self.p != PBits::None;
        let precision = self.bits + u8::from(paired);
        let [under, under_wide, over, over_wide] = if (5..=8).contains(&precision) {
            BESIDE[usize::from(row(precision, paired, p)) % BESIDE.len()][usize::from(value)]
        } else {
            beside(value, precision, paired, p)
        };
        [(under, under_wide), (over, over_wide)]
    }

    /// The stored value under the P-bit `p` that decodes to `value`, 0 or
    /// 255, and that value; nothing where the P-bit cannot reach it.
    pub(super) fn pinned(&self, value: u8, p: u8) -> Option<(u8, u8)> {
        if self.p != PBits::None && p != u8::from(value == 255) {
            return None;
        }
        let stored = if value == 255 {
            ((1u16 << self.bits) - 1) as u8
        } else {
            0
        };
        Some((stored, value))
    }

    /// The sums of the assignment `indices` over the pixels of `mask`, `n` of
    /// them, for a plane of `N` channels.
    ///
    /// Each pixel's weight is 0 outside the mask, so that each sum is over
    /// all sixteen lanes. Every sum fits 32 bits: `W1` is at most 1,024,
    /// `W2` 65,536 and each `w * x` 261,120.
    ///
    /// The sums are moments of four planes of sixteen ([`moments_into`]):
    /// each pixel's weight, 0 outside the mask, and the plane's first three
    /// channels. The weights' sum is `W1`, their products with themselves
    /// `W2` and with each channel each `w * x`; a fourth channel's are by
    /// the pixel. Made so, the compiler makes each sum sixteen lanes at a
    /// time, which, written for themselves, the sums are not: with the
    /// planes' other products, which nothing reads, they cost less.
    #[inline(always)]
    pub(super) fn sums_of<const N: usize>(
        &self,
        indices: &[u8; 16],
        mask: u16,
        n: u32,
        sum: &[i64; 4],
    ) -> Sums {
        let weights = &PADDED[usize::from(self.index_bits - 2) % 3];
        let x = &self.stats.x;
        let mut planes = [[0u8; 16]; 4];
        for (pixel, w) in planes[0].iter_mut().enumerate() {
            *w = weights[usize::from(indices[pixel] & 15)] * u8::from(mask >> pixel & 1 != 0);
        }
        for (plane, &channel) in planes[1..].iter_mut().zip(&self.channels[..N.min(3)]) {
            *plane = x[channel & 3];
        }
        let mut moments = Moments::default();
        moments_into(&planes, 0, &mut moments);
        let products = &moments.products;
        let mut wx = [0i64; 4];
        for (wx, &pair) in wx.iter_mut().zip(&PAIR[0][1..]) {
            *wx = i64::from(products[pair]);
        }
        if N == 4 {
            let mut fourth = 0;
            for (&w, &x) in planes[0].iter().zip(&x[self.channels[3] & 3]) {
                fourth += u32::from(w) * u32::from(x);
            }
            wx[3] = i64::from(fourth);
        }
        let mut sums = Sums {
            n: i64::from(n),
            w1: i64::from(moments.sum[0]),
            w2: i64::from(products[PAIR[0][0]]),
            ..Sums::default()
        };
        for channel in 0..N {
            sums.q[channel] = sums.n * wx[channel] - sum[channel] * sums.w1;
        }
        sums
    }

    /// The row of [`BESIDE`] for the plane's codes over the P-bit `p`.
    fn row(&self, p: u8) -> &'static [[u8; 4]; 256] {
        let paired = self.p != PBits::None;
        let precision = self.bits + u8::from(paired);
        debug_assert!(
            (5..=8).contains(&precision),
            "every mode's codes have a row"
        );
        &BESIDE[usize::from(row(precision.clamp(5, 8), paired, p)) % BESIDE.len()]
    }

    /// The endpoints for the assignment `sums` are of, under each setting
    /// of the P-bits, each with its form: those nearest the real ones,
    /// `targets`, with alpha pinned where exact extremes ask, each end's
    /// values read from [`BESIDE`].
    ///
    /// Each end's two values, their measure about the mean and their terms
    /// follow from the end's own P-bit, and so does whether it can be
    /// pinned: all are made for each P-bit first, and each setting then
    /// only scores its four pairs. A setting that cannot reach the alpha
    /// pinned is no fit, its form the greatest number; its endpoints are
    /// never read.
    pub(super) fn solve_each<const N: usize>(
        &self,
        sums: &Sums,
        sum: &[i64; 4],
        targets: &[[f32; 4]; 2],
    ) -> [(Ends, f32); 4] {
        match self.p {
            PBits::None => self.solve_settings::<N, 2>(sums, sum, targets),
            _ if self.p_one => self.solve_settings::<N, 3>(sums, sum, targets),
            PBits::Endpoint => self.solve_settings::<N, 0>(sums, sum, targets),
            PBits::Subset => self.solve_settings::<N, 1>(sums, sum, targets),
        }
    }

    /// [`Plane::solve_each`] for the settings of one kind of P-bits,
    /// `KIND` a row of [`SETTINGS`]: each setting's pair of P-bits is then
    /// known where the code is made, and every value is read from a fixed
    /// place.
    #[inline(never)]
    fn solve_settings<const N: usize, const KIND: usize>(
        &self,
        sums: &Sums,
        sum: &[i64; 4],
        targets: &[[f32; 4]; 2],
    ) -> [(Ends, f32); 4] {
        let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
        debug_assert_eq!(settings, self.settings());
        // A row of the table for each P-bit; without P-bits, both the same.
        let rows = [self.row(0), self.row(u8::from(self.p != PBits::None))];
        // Each end's pinned code under each P-bit, where exact extremes pin
        // it, and the settings that cannot reach what is pinned.
        let mut pins = [[None; 2]; 2];
        let mut dead = [false; 4];
        if self.keep.active() {
            let at = self.keep.at;
            let wanted = self
                .keep
                .wanted(usize::from(targets[0][at] <= targets[1][at]));
            for end in 0..2 {
                pins[end] = [0, 1].map(|bit| wanted[end].and_then(|v| self.pinned(v, bit)));
            }
            for (dead, &p) in dead.iter_mut().zip(settings) {
                for end in 0..2 {
                    *dead |= wanted[end].is_some() && pins[end][usize::from(p[end] & 1)].is_none();
                }
            }
        }
        let mut all = [(Ends::default(), 0.0f32); 4];
        for (fit, &p) in all.iter_mut().zip(settings) {
            fit.0.p = p;
        }
        for channel in 0..N {
            let (first, second) = (targets[0][channel], targets[1][channel]);
            // Under each P-bit, each end's two values, as stored and as
            // they widen: `[under, under widened, over, over widened]`.
            let mut low = rows.map(|row| row[usize::from(first as u8)]);
            let mut high = rows.map(|row| row[usize::from(second as u8)]);
            // Exact extremes pin alpha's ends, the higher in alpha to 255
            // and the other to 0, as the subset holds them.
            if channel == self.keep.at {
                for bit in 0..2 {
                    if let Some((code, wide)) = pins[0][bit] {
                        low[bit] = [code, wide, code, wide];
                    }
                    if let Some((code, wide)) = pins[1][bit] {
                        high[bit] = [code, wide, code, wide];
                    }
                }
            }
            let total = sum[channel];
            let [a, twice_b, g, q] = sums.factors(channel);
            let e = |wide: u8| (sums.n * i64::from(wide) - total) as f32;
            let e0 = low.map(|values| [e(values[1]), e(values[3])]);
            let e1 = high.map(|values| [e(values[1]), e(values[3])]);
            // Each end's own terms, `g * e0^2 + q * e0` and `a * e1^2 - q *
            // e1`, and the factor of the term of both.
            let t0 = e0.map(|pair| pair.map(|e0| e0 * (g * e0 + q)));
            let t1 = e1.map(|pair| pair.map(|e1| e1 * (a * e1 - q)));
            let cross = e0.map(|pair| pair.map(|e0| twice_b * e0));
            let turn = first > second;
            let weight = self.weight[self.channels[channel] & 3] as f32;
            for (setting, fit) in all[..settings.len()].iter_mut().enumerate() {
                let p = SETTINGS[KIND][setting];
                let (p0, p1) = (usize::from(p[0] & 1), usize::from(p[1] & 1));
                let form = |l: usize, h: usize| t0[p0][l] + cross[p0][l] * e1[p1][h] + t1[p1][h];
                let forms = [[form(0, 0), form(0, 1)], [form(1, 0), form(1, 1)]];
                let (least, l, h) = least_pair(forms, turn);
                debug_assert_eq!(least, sums.form(channel, e0[p0][l], e1[p1][h]));
                let (under, over) = (pair_of(low[p0], l), pair_of(high[p1], h));
                fit.0.stored[0][channel] = under[0];
                fit.0.wide[0][channel] = under[1];
                fit.0.stored[1][channel] = over[0];
                fit.0.wide[1][channel] = over[1];
                fit.1 += weight * least;
            }
        }
        // A setting that is no fit is the greatest number.
        for (fit, &dead) in all.iter_mut().zip(&dead) {
            if dead {
                fit.1 = f32::INFINITY;
            }
        }
        all
    }

    /// [`Plane::solve_each`] under the one setting `p` of the P-bits, both ends'
    /// alike, with nothing pinned, for a plane of `N` channels: each
    /// channel's two values beside each real end read from [`BESIDE`], and
    /// the four pairs scored by the form in the same 32-bit floats, the
    /// first of those as good kept.
    pub(super) fn solve_one<const N: usize>(
        &self,
        sums: &Sums,
        sum: &[i64; 4],
        targets: &[[f32; 4]; 2],
        p: [u8; 2],
    ) -> (Ends, f32) {
        let beside = self.row(p[0]);
        let mut ends = Ends {
            p,
            ..Ends::default()
        };
        let mut total = 0.0;
        for channel in 0..N {
            let (first, second) = (targets[0][channel], targets[1][channel]);
            let low = beside[usize::from(first as u8)];
            let high = beside[usize::from(second as u8)];
            let [a, twice_b, g, q] = sums.factors(channel);
            let e = |wide: u8| (sums.n * i64::from(wide) - sum[channel]) as f32;
            let e0 = [e(low[1]), e(low[3])];
            let e1 = [e(high[1]), e(high[3])];
            let t0 = e0.map(|e0| e0 * (g * e0 + q));
            let t1 = e1.map(|e1| e1 * (a * e1 - q));
            let cross = e0.map(|e0| twice_b * e0);
            let form = |l: usize, h: usize| t0[l] + cross[l] * e1[h] + t1[h];
            let forms = [[form(0, 0), form(0, 1)], [form(1, 0), form(1, 1)]];
            let (least, l, h) = least_pair(forms, first > second);
            debug_assert_eq!(
                least,
                sums.form(channel, e0[l], e1[h]),
                "the form of the pair kept"
            );
            let (under, over) = (pair_of(low, l), pair_of(high, h));
            ends.stored[0][channel] = under[0];
            ends.wide[0][channel] = under[1];
            ends.stored[1][channel] = over[0];
            ends.wide[1][channel] = over[1];
            total += self.weight[self.channels[channel] & 3] as f32 * least;
        }
        (ends, total)
    }
}
