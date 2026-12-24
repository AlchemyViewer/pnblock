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

/// How a block is coded: its mode, and the mode's partition, or its
/// rotation and index selector.
///
/// BC7 offers 285 ways to lay a block out before any endpoints are fitted:
/// 16 partitions in mode 0, 64 in each of modes 1, 2, 3 and 7, four
/// rotations by two index selections in mode 4, four rotations in mode 5,
/// and a single layout in mode 6. These are the counts in Table.M of
/// `ARB_texture_compression_bptc`.
///
/// A choice fits in nine bits ([`Choice::bits`]): the mode's number in the
/// low three, and above them the partition, or the rotation with the index
/// selector above it. Only what a mode has can be chosen, so every choice
/// is one a block can hold.
///
/// [`Choice::of`] reads the choice a block was coded with, and
/// [`Job::choices`](crate::bc7::Job::choices) encodes each block as the
/// choice you give it says:
///
/// ```
/// use pnblock::bc7::{Block, Choice, Mode};
///
/// // A mode 1 block in partition 13, packed to its 16 bytes.
/// let mode = Mode::new(1).unwrap();
/// let mut block = Block::new(mode);
/// block.partition = 13;
/// let bytes = block.pack()?;
///
/// // The choice it was coded with, read back from the bytes.
/// let choice = Choice::of(&Block::parse(&bytes).unwrap()).unwrap();
/// assert_eq!(choice, Choice::new(mode, 13, 0, false).unwrap());
/// assert_eq!((choice.mode(), choice.partition()), (mode, 13));
///
/// // Choices store as nine bits.
/// assert_eq!(Choice::from_bits(choice.bits()), Some(choice));
/// # Ok::<(), pnblock::bc7::PackError>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Choice(u16);

impl Choice {
    /// The number of choices.
    pub const COUNT: usize = 285;

    /// Creates the choice of `mode` with these fields.
    ///
    /// Returns `None` if a field is set that the mode doesn't have, or if
    /// the mode has fewer partitions. A mode with one subset takes
    /// partition 0, a mode without rotations takes rotation 0, and only
    /// mode 4 takes an index selector.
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

    /// Returns the choice a block was coded with.
    ///
    /// Returns `None` if the block's partition, rotation or index selector
    /// doesn't fit its mode.
    #[must_use]
    pub const fn of(block: &Block) -> Option<Self> {
        Self::new(
            block.mode,
            block.partition,
            block.rotation,
            block.index_selector,
        )
    }

    /// Returns the choice as a number below 512.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Returns the choice that [`Choice::bits`] gave as `bits`.
    ///
    /// Returns `None` if no choice gives that number.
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

    /// Returns every choice, in the order of [`Choice::bits`].
    pub fn all() -> impl Iterator<Item = Self> {
        (0..512).filter_map(Self::from_bits)
    }

    /// Returns the choices of `mode`: its partitions in order, or its
    /// rotations in order under each index selection.
    pub fn of_mode(mode: Mode) -> impl Iterator<Item = Self> {
        (0..64).filter_map(move |rest| Self::from_bits(u16::from(mode.number()) | rest << 3))
    }

    /// Returns the mode.
    #[must_use]
    pub const fn mode(self) -> Mode {
        match Mode::new((self.0 & 7) as u8) {
            Some(mode) => mode,
            None => unreachable!(),
        }
    }

    /// Returns the partition, which is 0 in a mode with one subset.
    #[must_use]
    pub const fn partition(self) -> u8 {
        if self.mode().rotates() {
            0
        } else {
            (self.0 >> 3) as u8
        }
    }

    /// Returns the rotation, from 0 to 3, which is 0 in a mode without
    /// rotations.
    #[must_use]
    pub const fn rotation(self) -> u8 {
        if self.mode().rotates() {
            (self.0 >> 3) as u8 & 3
        } else {
            0
        }
    }

    /// Returns whether the secondary indices interpolate the colours, which
    /// only mode 4 can choose.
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
