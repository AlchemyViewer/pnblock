//! The fields of S3TC's blocks, read from eight bytes by a `parse` and
//! written back by a `pack`: [`Color`], the colour block of BC1, BC2 and
//! BC3, and [`Explicit`], BC2's alpha.
//!
//! BC1's block is a colour block. BC2's and BC3's are sixteen bytes, their
//! alpha first and then a colour block; BC3's alpha is an RGTC
//! [`Block`](crate::rgtc::block::Block), unsigned.
//!
//! Each is a little-endian number of 64 bits, and every number is a block,
//! so neither way can fail.
//!
//! No field says which [`Mode`] a colour block is in: the order of its
//! endpoints does. [`Color::in_mode`] puts them in the order a mode needs.

#[cfg(test)]
mod tests;

/// The two ways a block of BC1 holds its colours.
///
/// Each pixel picks one of four. The order of the block's two endpoint
/// colours, as 16-bit numbers, says which four they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// The two endpoints, and two colours between them, a third and two
    /// thirds of the way. The first endpoint is the greater. BC2 and BC3 read
    /// every block so, whatever its order.
    Four,
    /// The two endpoints, the colour halfway between them, and black. The
    /// first endpoint is not the greater. In BC1 with alpha the black is
    /// transparent, and a block with a transparent pixel is always in this
    /// mode.
    Three,
}

/// A colour block, as it is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Color {
    /// The two endpoints, RGB565. [`endpoint`] makes one from its red, green
    /// and blue.
    pub(crate) ends: [u16; 2],
    /// Each pixel's code, 0 to 3, in rows from the top left.
    pub(crate) codes: [u8; 16],
}

/// The endpoint whose red, green and blue are `fields`, of five, six and
/// five bits: what [`palette::fields`](super::palette::fields) takes apart.
pub(crate) const fn endpoint([r, g, b]: [u8; 3]) -> u16 {
    debug_assert!(r < 32 && g < 64 && b < 32);
    (r as u16) << 11 | (g as u16) << 5 | b as u16
}

impl Color {
    /// Reads the fields of the block `bytes`.
    pub(crate) fn parse(bytes: &[u8; 8]) -> Self {
        let bits = u64::from_le_bytes(*bytes);
        Self {
            ends: [bits as u16, (bits >> 16) as u16],
            codes: core::array::from_fn(|pixel| (bits >> (32 + 2 * pixel)) as u8 & 3),
        }
    }

    /// Writes the block's eight bytes.
    pub(crate) fn pack(&self) -> [u8; 8] {
        debug_assert!(self.codes.iter().all(|&code| code < 4), "{self:?}");
        let codes = self
            .codes
            .iter()
            .rev()
            .fold(0, |codes, &code| codes << 2 | u64::from(code));
        let [first, second] = self.ends.map(u64::from);
        (codes << 32 | second << 16 | first).to_le_bytes()
    }

    /// The mode BC1 reads the block in.
    pub(crate) const fn mode(&self) -> Mode {
        if self.ends[0] > self.ends[1] {
            Mode::Four
        } else {
            Mode::Three
        }
    }

    /// The block in `mode` whose pixels are those `codes` pick between the
    /// endpoints `ends`: code 0 is `ends[0]`, 1 is `ends[1]`, and the rest
    /// are `mode`'s, whichever endpoint is the greater.
    ///
    /// Endpoints in the other mode's order change places, and the codes
    /// with them. Under [`Profile::Exact`](crate::Profile::Exact) every
    /// pixel then decodes to the same colour; a vendor's rounding may tell
    /// the two ends of the line apart.
    ///
    /// Equal endpoints can't be in [`Mode::Four`]. All its colours are then
    /// one, so the block given has code 0 at every pixel, which reads the
    /// same in either mode.
    pub(crate) fn in_mode(mode: Mode, ends: [u16; 2], codes: [u8; 16]) -> Self {
        let block = Self { ends, codes };
        if block.mode() == mode {
            return block;
        }
        let [first, second] = ends;
        if first == second {
            return Self {
                ends,
                codes: [0; 16],
            };
        }
        Self {
            ends: [second, first],
            codes: codes.map(|code| match (mode, code) {
                (_, 0 | 1) => 1 - code,
                (Mode::Four, _) => 5 - code,
                // The colour halfway and black belong to neither end.
                (Mode::Three, _) => code,
            }),
        }
    }
}

/// BC2's alpha block, as it is stored: each pixel's alpha, 0 to 15, in
/// rows from the top left. It decodes to 17 times that.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "for BC2's encoder: only the tests use it yet")
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Explicit(pub(crate) [u8; 16]);

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "for BC2's encoder: only the tests use it yet")
)]
impl Explicit {
    /// Reads the alphas of the block `bytes`.
    pub(crate) fn parse(bytes: &[u8; 8]) -> Self {
        let bits = u64::from_le_bytes(*bytes);
        Self(core::array::from_fn(|pixel| {
            (bits >> (4 * pixel)) as u8 & 15
        }))
    }

    /// Writes the block's eight bytes.
    pub(crate) fn pack(&self) -> [u8; 8] {
        debug_assert!(self.0.iter().all(|&alpha| alpha < 16), "{self:?}");
        self.0
            .iter()
            .rev()
            .fold(0, |bits, &alpha| bits << 4 | u64::from(alpha))
            .to_le_bytes()
    }
}
