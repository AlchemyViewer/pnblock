//! The fields of an RGTC channel's block: [`Block`], read from eight
//! bytes by [`Block::parse`] and written back by [`Block::pack`].
//!
//! One channel is a whole block of BC4, half of one of BC5 (red, then
//! green) and the first half of one of BC3, its alpha, which is unsigned.
//!
//! The block is a little-endian number of 64 bits: a byte for each of the
//! two endpoints, then three bits a pixel. Every number is a block, so
//! neither way can fail.
//!
//! No field says which [`Mode`] a block is in: the order of its endpoints
//! does. [`Block::in_mode`] puts them in the order a mode needs.

#[cfg(test)]
mod tests;

use super::palette::signed_end;

/// The two ways a block of BC4 holds its values.
///
/// Each half of a block of BC5 has the same two.
///
/// Each pixel picks one of eight values. The order of the block's two
/// endpoints says which eight they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// The two endpoints and six values evenly between them. The first
    /// endpoint is the greater.
    Eight,
    /// The two endpoints, four values evenly between them, and the least and
    /// the greatest value the format has. It suits a mask, whose blocks mix
    /// those two with values in between. The first endpoint is not the
    /// greater.
    Six,
}

/// A channel's block, as it is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    /// The two endpoints: a byte each, two's complement in a signed
    /// format.
    pub(crate) ends: [u8; 2],
    /// Each pixel's code, 0 to 7, in rows from the top left.
    pub(crate) codes: [u8; 16],
}

impl Block {
    /// Reads the fields of the block `bytes`. Only the tests read blocks
    /// back so: the decoders read a block their own way, and check this.
    #[cfg(test)]
    pub(crate) fn parse(bytes: &[u8; 8]) -> Self {
        let bits = u64::from_le_bytes(*bytes);
        Self {
            ends: [bytes[0], bytes[1]],
            codes: core::array::from_fn(|pixel| (bits >> (16 + 3 * pixel)) as u8 & 7),
        }
    }

    /// Writes the block's eight bytes.
    pub(crate) fn pack(&self) -> [u8; 8] {
        debug_assert!(self.codes.iter().all(|&code| code < 8), "{self:?}");
        let codes = self
            .codes
            .iter()
            .rev()
            .fold(0, |codes, &code| codes << 3 | u64::from(code));
        (codes << 16 | u64::from(u16::from_le_bytes(self.ends))).to_le_bytes()
    }

    /// The mode the block is read in, its endpoints `signed` or not.
    pub(crate) fn mode(&self, signed: bool) -> Mode {
        let [first, second] = if signed {
            self.ends.map(signed_end)
        } else {
            self.ends.map(i32::from)
        };
        if first > second {
            Mode::Eight
        } else {
            Mode::Six
        }
    }

    /// The block in `mode` whose pixels are those `codes` pick between the
    /// endpoints `ends`, `signed` or not: code 0 is `ends[0]`, 1 is
    /// `ends[1]`, and the rest are `mode`'s, whichever endpoint is the
    /// greater.
    ///
    /// Endpoints in the other mode's order change places, and the codes
    /// with them. Under [`Profile::Exact`](crate::Profile::Exact) every
    /// pixel then decodes to the same value; a vendor's rounding may tell
    /// the two ends of the line apart.
    ///
    /// Equal endpoints can't be in [`Mode::Eight`]. All its values are then
    /// one, so the block given has code 0 at every pixel, which reads the
    /// same in either mode.
    ///
    /// A signed endpoint of -128 means -127, and hardware differs on it, so
    /// it is written as -127.
    ///
    /// The fits put their endpoints in order themselves; only the tests make
    /// blocks so.
    #[cfg(test)]
    pub(crate) fn in_mode(mode: Mode, signed: bool, ends: [u8; 2], codes: [u8; 16]) -> Self {
        let ends = if signed {
            ends.map(|end| signed_end(end) as u8)
        } else {
            ends
        };
        let block = Self { ends, codes };
        if block.mode(signed) == mode {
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
                (Mode::Eight, _) => 9 - code,
                (Mode::Six, 2..=5) => 7 - code,
                // The least and the greatest value belong to neither end.
                (Mode::Six, _) => code,
            }),
        }
    }
}
