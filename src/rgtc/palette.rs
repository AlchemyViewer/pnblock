//! The palettes of RGTC's channel, a function for each profile: the eight
//! values a block's three-bit codes pick from, made from its two endpoints
//! in integers. The reference decoder reads them, and the fast decoder's
//! palettes in lanes are held to them.
//!
//! A palette's entry is a [`Value`], an exact fraction of the channel's
//! range, from which each output takes its own precision.

#[cfg(test)]
mod tests;

use crate::profile::Profile;

/// What a code decodes to: the fraction `num / den` of the channel's
/// range, from 0 to 1 unsigned and from -1 to 1 signed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Value {
    pub(crate) num: i32,
    pub(crate) den: i32,
    /// Whether the hardware a profile follows reads this value back as
    /// the float a unit in the last place below the quotient rounded.
    pub(crate) low: bool,
}

impl Value {
    /// To eight bits unsigned: the fraction of 255, rounded to nearest,
    /// halves up.
    pub(crate) fn unorm8(self) -> u8 {
        half_up(i64::from(self.num) * 255, i64::from(self.den)) as u8
    }

    /// To sixteen bits unsigned: the fraction of 65,535, rounded to
    /// nearest, halves up.
    pub(crate) fn unorm16(self) -> u16 {
        half_up(i64::from(self.num) * 65_535, i64::from(self.den)) as u16
    }

    /// To eight bits signed: the fraction of 127, rounded to nearest,
    /// halves away from zero.
    pub(crate) fn snorm8(self) -> i8 {
        half_away(i64::from(self.num) * 127, i64::from(self.den)) as i8
    }

    /// To sixteen bits signed: the fraction of 32,767, rounded to nearest,
    /// halves away from zero.
    pub(crate) fn snorm16(self) -> i16 {
        half_away(i64::from(self.num) * 32_767, i64::from(self.den)) as i16
    }

    /// To a float: the fraction rounded to nearest, or the float below
    /// that where [`Value::low`]. The numerator and the denominator are
    /// below 2^24, and so exact as floats, and a float division rounds its
    /// quotient to nearest.
    pub(crate) fn float(self) -> f32 {
        let quotient = self.num as f32 / self.den as f32;
        f32::from_bits(quotient.to_bits() - u32::from(self.low))
    }
}

/// `num / den` rounded to nearest, halves up, for `num >= 0`.
fn half_up(num: i64, den: i64) -> i64 {
    (2 * num + den) / (2 * den)
}

/// `num / den` rounded to nearest, halves away from zero.
fn half_away(num: i64, den: i64) -> i64 {
    num.signum() * half_up(num.abs(), den)
}

/// Where a code lies among a block's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// `k` parts in `m` of the way from the first endpoint to the second:
    /// the first endpoint at `k = 0`, the second at `k = m`.
    Mix { k: i32, m: i32 },
    /// The least value: 0, or -1 signed.
    Least,
    /// The greatest value: 1.
    Most,
}

/// Where `code` lies, in a block whose first endpoint is greater than its
/// second (`seven`, six values between them) or not (four between, then
/// the least and the greatest): the table of the RGTC chapter.
pub(crate) const fn place(code: usize, seven: bool) -> Place {
    let m = if seven { 7 } else { 5 };
    match code {
        0 => Place::Mix { k: 0, m },
        1 => Place::Mix { k: m, m },
        6 if !seven => Place::Least,
        7 if !seven => Place::Most,
        _ => Place::Mix {
            k: code as i32 - 1,
            m,
        },
    }
}

/// A signed endpoint as every palette but [`Profile::Apple`]'s reads it:
/// -128 means -1, as -127 does, and is read as -127 before the endpoints
/// are compared.
pub(crate) fn signed_end(byte: u8) -> i32 {
    i32::from(byte as i8).max(-127)
}

/// The palette of an unsigned channel whose endpoints are `a` and `b`.
pub(crate) fn unsigned(profile: Profile, a: u8, b: u8) -> [Value; 8] {
    let (a, b) = (i32::from(a), i32::from(b));
    match profile {
        Profile::Exact => exact(a, b, 255),
        Profile::Intel => intel(a, b, false),
        Profile::Amd => amd(a, b, false),
        Profile::Nvidia => nvidia(a, b, false),
        Profile::Apple => apple(a, b, false),
    }
}

/// The palette of a signed channel whose endpoints are the bytes `a` and
/// `b`, two's complement.
pub(crate) fn signed(profile: Profile, a: u8, b: u8) -> [Value; 8] {
    let read: fn(u8) -> i32 = match profile {
        Profile::Apple => |byte| i32::from(byte as i8),
        _ => signed_end,
    };
    let (a, b) = (read(a), read(b));
    match profile {
        Profile::Exact => exact(a, b, 127),
        Profile::Intel => intel(a, b, true),
        Profile::Amd => amd(a, b, true),
        Profile::Nvidia => nvidia(a, b, true),
        Profile::Apple => apple(a, b, true),
    }
}

/// The palette of BC3's alpha, a channel of eight bits whose endpoints
/// are `a` and `b`.
pub(crate) fn alpha(profile: Profile, a: u8, b: u8) -> [u8; 8] {
    let (a, b) = (i32::from(a), i32::from(b));
    let seven = a > b;
    core::array::from_fn(|code| {
        let value = match (profile, place(code, seven)) {
            (_, Place::Least) => 0,
            (_, Place::Most) => 255,
            (Profile::Exact, Place::Mix { k, m }) => ((m - k) * a + k * b + m / 2) / m,
            (Profile::Intel, Place::Mix { k, m }) => {
                let w = weight(k, m, 256);
                ((256 - w) * a + w * b + 128) >> 8
            }
            (Profile::Amd | Profile::Apple, Place::Mix { k, m }) => {
                let w = weight(k, m, 64);
                ((64 - w) * a + w * b + 32) >> 6
            }
            (Profile::Nvidia, Place::Mix { k: 0, .. }) => a,
            (Profile::Nvidia, Place::Mix { k, m }) if k == m => b,
            (Profile::Nvidia, Place::Mix { k, m }) => {
                // A step from one endpoint (`nvidia_steps` says which):
                // `d`, the difference times one, two or four, by 36 parts
                // in 256, or 48 where four values lie between the
                // endpoints, and an eighth of `d`, rounded down, added.
                // That makes 36.125 or 48.125 parts in 256, then rounded.
                let (from_b, steps) = nvidia_steps(k, m);
                let step = nvidia_step(m);
                let (base, d) = if from_b { (b, -(b - a)) } else { (a, b - a) };
                let d = d * steps;
                base + ((step * d + (d >> 3) + 128) >> 8)
            }
        };
        value as u8
    })
}

/// A weight of `k` in `m`, of `one`, rounded to nearest: no weight lies
/// halfway, `m` being odd.
pub(crate) const fn weight(k: i32, m: i32, one: i32) -> i32 {
    (2 * k * one + m) / (2 * m)
}

/// [`Profile::Exact`]'s palette: each value the exact fraction the
/// chapter's table gives, with endpoints `a` and `b` of `top`, 255 or 127.
fn exact(a: i32, b: i32, top: i32) -> [Value; 8] {
    let seven = a > b;
    core::array::from_fn(|code| match place(code, seven) {
        Place::Mix { k, m } => Value {
            num: (m - k) * a + k * b,
            den: m * top,
            low: false,
        },
        Place::Least => least(top == 127),
        Place::Most => most(),
    })
}

/// The least value: 0, or -1 signed.
const fn least(signed: bool) -> Value {
    Value {
        num: if signed { -1 } else { 0 },
        den: 1,
        low: false,
    }
}

/// The greatest value: 1.
const fn most() -> Value {
    Value {
        num: 1,
        den: 1,
        low: false,
    }
}

/// [`Profile::Intel`]'s palette: weights of `k` in `m` of 65,536, rounded,
/// mixing the endpoints in eight bits of fraction, rounded, and the
/// result widened to sixteen bits: unsigned, `t + (t >> 8)`; signed, the
/// magnitude `|t| + (|t| >> 7) + (|t| >> 14)`.
fn intel(a: i32, b: i32, signed: bool) -> [Value; 8] {
    let seven = a > b;
    core::array::from_fn(|code| match place(code, seven) {
        Place::Mix { k, m } => {
            let w = weight(k, m, 65_536);
            // An arithmetic shift: rounded down where negative.
            let t = ((65_536 - w) * a + w * b + 128) >> 8;
            if signed {
                let magnitude = t.abs() + (t.abs() >> 7) + (t.abs() >> 14);
                Value {
                    num: t.signum() * magnitude,
                    den: 32_767,
                    low: false,
                }
            } else {
                Value {
                    num: t + (t >> 8),
                    den: 65_535,
                    low: false,
                }
            }
        }
        Place::Least => least(signed),
        Place::Most => most(),
    })
}

/// The unsigned sums for which [`Profile::Amd`]'s hardware reads back the
/// float below the quotient over 16,320 rounded: found by measuring every
/// value, and none signed.
pub(crate) const AMD_LOW: [i32; 13] = [
    9, 13, 767, 1279, 1534, 1789, 2303, 2558, 2813, 3068, 3323, 3578, 3833,
];

/// [`Profile::Amd`]'s palette: weights of `k` in `m` of 64, rounded, and
/// the sums of the endpoints by them over 16,320, or 8,128 signed: 64 times
/// 255 and 127.
fn amd(a: i32, b: i32, signed: bool) -> [Value; 8] {
    let seven = a > b;
    let den = if signed { 8_128 } else { 16_320 };
    core::array::from_fn(|code| match place(code, seven) {
        Place::Mix { k, m } => {
            let w = weight(k, m, 64);
            let num = (64 - w) * a + w * b;
            Value {
                num,
                den,
                low: !signed && AMD_LOW.contains(&num),
            }
        }
        Place::Least => least(signed),
        Place::Most => most(),
    })
}

/// [`Profile::Apple`]'s palette: [`amd`]'s sums, with no float below its
/// quotient, and none less than -1. A signed endpoint of -128 is compared
/// and mixed as it is, and so a sum can pass -8,128, which is -1.
fn apple(a: i32, b: i32, signed: bool) -> [Value; 8] {
    amd(a, b, signed).map(|value| Value {
        num: value.num.max(-value.den),
        den: value.den,
        low: false,
    })
}

/// [`Profile::Nvidia`]'s step a level of difference between the endpoints,
/// in 256ths, with `m` levels between them: 36 for seven (eight values),
/// 48 for five.
pub(crate) const fn nvidia_step(m: i32) -> i32 {
    if m == 7 { 36 } else { 48 }
}

/// [`Profile::Nvidia`]'s widening of a signed endpoint `e` to sixteen bits:
/// `(|e| * 16513) >> 6`, its sign put back.
pub(crate) const NVIDIA_WIDEN: i32 = 16_513;

/// For [`Profile::Nvidia`]'s value `k` in `m` of the way between the
/// endpoints: whether it steps from the second endpoint (or the first),
/// and how many times the difference, one, two or four.
pub(crate) const fn nvidia_steps(k: i32, m: i32) -> (bool, i32) {
    match (m, k) {
        (7, 1 | 2 | 4) | (5, 1 | 2) => (false, k),
        _ => (true, m - k),
    }
}

/// [`Profile::Nvidia`]'s palette: the endpoints widened to sixteen bits,
/// unsigned `x * 257`, signed `(|x| * 16513) >> 6` with the sign put back,
/// and the values between them steps of 36 (or of 48, four between) a
/// level of difference from one endpoint.
fn nvidia(a: i32, b: i32, signed: bool) -> [Value; 8] {
    let seven = a > b;
    let widen = |x: i32| {
        if signed {
            x.signum() * ((x.abs() * NVIDIA_WIDEN) >> 6)
        } else {
            x * 257
        }
    };
    let den = if signed { 32_767 } else { 65_535 };
    core::array::from_fn(|code| match place(code, seven) {
        Place::Mix { k, m } => {
            let num = if k == 0 {
                widen(a)
            } else if k == m {
                widen(b)
            } else {
                let (from_b, steps) = nvidia_steps(k, m);
                let step = nvidia_step(m);
                if from_b {
                    widen(b) - step * steps * (b - a)
                } else {
                    widen(a) + step * steps * (b - a)
                }
            };
            Value {
                num,
                den,
                low: false,
            }
        }
        Place::Least => least(signed),
        Place::Most => most(),
    })
}
