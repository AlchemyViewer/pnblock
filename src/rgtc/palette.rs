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

    /// To a float: the fraction rounded to nearest. The numerator and the
    /// denominator are below 2^24, and so exact as floats, and a float
    /// division rounds its quotient to nearest.
    pub(crate) fn float(self) -> f32 {
        self.num as f32 / self.den as f32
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

/// A signed endpoint as the palette reads it: -128 means -1, as -127
/// does, and is read as -127 before the endpoints are compared.
pub(crate) fn signed_end(byte: u8) -> i32 {
    i32::from(byte as i8).max(-127)
}

/// The palette of an unsigned channel whose endpoints are `a` and `b`.
pub(crate) fn unsigned(profile: Profile, a: u8, b: u8) -> [Value; 8] {
    let (a, b) = (i32::from(a), i32::from(b));
    match profile {
        Profile::Exact => exact(a, b, 255),
    }
}

/// The palette of a signed channel whose endpoints are the bytes `a` and
/// `b`, two's complement.
pub(crate) fn signed(profile: Profile, a: u8, b: u8) -> [Value; 8] {
    let (a, b) = (signed_end(a), signed_end(b));
    match profile {
        Profile::Exact => exact(a, b, 127),
    }
}

/// The palette of BC3's alpha, a channel of eight bits whose endpoints
/// are `a` and `b`.
pub(crate) fn alpha(profile: Profile, a: u8, b: u8) -> [u8; 8] {
    match profile {
        Profile::Exact => unsigned(profile, a, b).map(Value::unorm8),
    }
}

/// [`Profile::Exact`]'s palette: each value the exact fraction the
/// chapter's table gives, with endpoints `a` and `b` of `top`, 255 or 127.
fn exact(a: i32, b: i32, top: i32) -> [Value; 8] {
    let seven = a > b;
    core::array::from_fn(|code| match place(code, seven) {
        Place::Mix { k, m } => Value {
            num: (m - k) * a + k * b,
            den: m * top,
        },
        Place::Least => Value {
            num: if top == 255 { 0 } else { -1 },
            den: 1,
        },
        Place::Most => Value { num: 1, den: 1 },
    })
}
