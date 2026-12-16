//! [`Choice`]: how one block is to be coded, short of its endpoints and
//! indices.
//!
//! BC7 gives an encoder 285 ways to lay a block out before it fits a single
//! endpoint: a mode, and within the mode a partition of the pixels into
//! subsets, or a rotation of the channels and a choice of which indices
//! interpolate the colours. Everything in the encoder that decides makes a
//! `Choice`, and one fitter obeys it, so a search, a prediction and a hint
//! read from a file all meet the fitter at the same place.
//!
//! The counts are Table.M's, of `ARB_texture_compression_bptc`: 16
//! partitions in mode 0, 64 in each of modes 1, 2, 3 and 7, four rotations
//! by two index selections in mode 4, four rotations in mode 5 and nothing
//! to choose in mode 6.

use core::fmt;

use crate::bc7::block::{Block, Mode};

/// How a block is to be coded: its mode, and the mode's partition, or its
/// rotation and index selector.
///
/// A choice fits nine bits ([`Choice::bits`]): the mode's number in the low
/// three, and above them the partition, or the rotation with the index
/// selector over it. Only what a mode has can be chosen, so every choice is
/// one a block can hold.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Choice(u16);

impl Choice {
    /// How many choices there are.
    pub const COUNT: usize = 285;

    /// The choice of `mode` with these fields; none where the mode lacks
    /// one that is set, or has fewer partitions.
    ///
    /// A mode of one subset takes partition 0, one without a rotation takes
    /// rotation 0, and only mode 4 takes an index selector.
    #[must_use]
    pub const fn new(
        mode: Mode,
        partition: u8,
        rotation: u8,
        index_selector: bool,
    ) -> Option<Self> {
        if partition >= mode.partitions()
            || rotation > if mode.rotates() { 3 } else { 0 }
            || index_selector && !mode.selects_indices()
        {
            return None;
        }
        let rest = if mode.rotates() {
            rotation | (index_selector as u8) << 2
        } else {
            partition
        };
        Some(Self(mode.number() as u16 | (rest as u16) << 3))
    }

    /// The choice a block was coded by; none where a field of the block
    /// does not fit its mode.
    #[must_use]
    pub const fn of(block: &Block) -> Option<Self> {
        Self::new(
            block.mode,
            block.partition,
            block.rotation,
            block.index_selector,
        )
    }

    /// The choice as a number under 512.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// The choice [`Choice::bits`] gave as `bits`; none for a number that
    /// is no choice's.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Option<Self> {
        if bits >= 512 {
            return None;
        }
        let Some(mode) = Mode::new((bits & 7) as u8) else {
            return None;
        };
        let rest = (bits >> 3) as u8;
        if mode.rotates() {
            if rest >= 8 {
                return None;
            }
            Self::new(mode, 0, rest & 3, rest & 4 != 0)
        } else {
            Self::new(mode, rest, 0, false)
        }
    }

    /// Every choice, in the order of [`Choice::bits`].
    pub fn all() -> impl Iterator<Item = Self> {
        (0..512).filter_map(Self::from_bits)
    }

    /// The choices of `mode`: its partitions in order, or its rotations in
    /// order under each index selection.
    pub fn of_mode(mode: Mode) -> impl Iterator<Item = Self> {
        (0..64).filter_map(move |rest| Self::from_bits(u16::from(mode.number()) | rest << 3))
    }

    /// The mode.
    #[must_use]
    pub const fn mode(self) -> Mode {
        match Mode::new((self.0 & 7) as u8) {
            Some(mode) => mode,
            None => unreachable!(),
        }
    }

    /// The partition; 0 in a mode of one subset.
    #[must_use]
    pub const fn partition(self) -> u8 {
        if self.mode().rotates() {
            0
        } else {
            (self.0 >> 3) as u8
        }
    }

    /// The rotation, 0 to 3; 0 in a mode without one.
    #[must_use]
    pub const fn rotation(self) -> u8 {
        if self.mode().rotates() {
            (self.0 >> 3) as u8 & 3
        } else {
            0
        }
    }

    /// Whether the secondary indices interpolate the colours, which only
    /// mode 4 can choose.
    #[must_use]
    pub const fn index_selector(self) -> bool {
        self.mode().rotates() && self.0 >> 5 != 0
    }
}

impl fmt::Debug for Choice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = self.mode();
        let mut choice = f.debug_struct("Choice");
        choice.field("mode", &mode.number());
        if mode.partitions() > 1 {
            choice.field("partition", &self.partition());
        }
        if mode.rotates() {
            choice.field("rotation", &self.rotation());
        }
        if mode.selects_indices() {
            choice.field("index_selector", &self.index_selector());
        }
        choice.finish()
    }
}
