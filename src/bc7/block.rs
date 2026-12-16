//! One BC7 block's fields: [`Block`], read from sixteen bytes by
//! [`Block::parse`] and written back by [`Block::pack`].
//!
//! Written from the appendix of `ARB_texture_compression_bptc`, "BPTC
//! Compressed Texture Image Format": the block is a little-endian number
//! of 128 bits; the mode is the count of zeros under its lowest one; the
//! fields follow in one order for every mode, each as wide as Table.M
//! says; and one index a subset, its anchor's, is stored a bit short. The
//! Khronos Data Format Specification's BPTC chapter says the same and
//! adds each field's bits (its table 124), which the tests hold the
//! layout to.
//!
//! [`Block::decode`] is the specification's decoder for one block:
//! endpoints widened to eight bits, each pixel interpolated between its
//! subset's two by the weight of its index, and the rotation last.
//!
//! The module holds BC7 alone. Other block formats (BC4 and BC5 are
//! planned) get modules of their own beside the tables and the decoders,
//! which are likewise a format each.

#[cfg(test)]
pub(crate) mod tests;

use crate::tables::{self, LAYOUTS, Layout, MODES, ModeInfo};

/// One of BC7's eight modes, 0 to 7: which fields a block has and how wide
/// each is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mode(u8);

/// The P-bits of a mode: a low bit shared by the channels of an endpoint,
/// stored once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PBits {
    /// The mode has none.
    None,
    /// One for each endpoint.
    Endpoint,
    /// One for each subset, under both of its endpoints.
    Subset,
}

impl Mode {
    /// Every mode, in order.
    pub const ALL: [Self; 8] = [
        Self(0),
        Self(1),
        Self(2),
        Self(3),
        Self(4),
        Self(5),
        Self(6),
        Self(7),
    ];

    /// The mode numbered `number`, of 0 to 7.
    #[must_use]
    pub const fn new(number: u8) -> Option<Self> {
        if number < 8 { Some(Self(number)) } else { None }
    }

    /// The mode of a block whose first byte is `first`: the zeros under
    /// its lowest one. A first byte of 0 is reserved and has none.
    #[must_use]
    pub const fn of(first: u8) -> Option<Self> {
        if first == 0 {
            None
        } else {
            Some(Self(first.trailing_zeros() as u8))
        }
    }

    /// The mode's number.
    #[must_use]
    pub const fn number(self) -> u8 {
        self.0
    }

    pub(crate) const fn info(self) -> &'static ModeInfo {
        &MODES[self.0 as usize]
    }

    pub(crate) const fn layout(self) -> &'static Layout {
        &LAYOUTS[self.0 as usize]
    }

    /// The subsets a block's pixels are divided into, 1 to 3, each with
    /// endpoints of its own.
    #[must_use]
    pub const fn subsets(self) -> u8 {
        self.info().subsets
    }

    /// The partitions to choose from: 1 where there is one subset, and 16
    /// or 64.
    #[must_use]
    pub const fn partitions(self) -> u8 {
        1 << self.info().partition_bits
    }

    /// Whether a block has a rotation, which swaps alpha with a colour
    /// channel.
    #[must_use]
    pub const fn rotates(self) -> bool {
        self.info().rotation_bits != 0
    }

    /// Whether a block chooses which of its two sets of indices
    /// interpolates the colours.
    #[must_use]
    pub const fn selects_indices(self) -> bool {
        self.info().index_selection_bits != 0
    }

    /// The bits stored of each colour channel of an endpoint.
    #[must_use]
    pub const fn color_bits(self) -> u8 {
        self.info().color_bits
    }

    /// The bits stored of an endpoint's alpha; 0 where every pixel's alpha
    /// is 255.
    #[must_use]
    pub const fn alpha_bits(self) -> u8 {
        self.info().alpha_bits
    }

    /// The mode's P-bits.
    #[must_use]
    pub const fn p_bits(self) -> PBits {
        let m = self.info();
        if m.endpoint_p_bits != 0 {
            PBits::Endpoint
        } else if m.shared_p_bits != 0 {
            PBits::Subset
        } else {
            PBits::None
        }
    }

    /// The bits of a primary index.
    #[must_use]
    pub const fn index_bits(self) -> u8 {
        self.info().index_bits
    }

    /// The bits of a secondary index; 0 where a block has one set of
    /// indices.
    #[must_use]
    pub const fn index_bits2(self) -> u8 {
        self.info().index_bits2
    }
}

/// A field of a [`Block`] that does not fit the block's mode, which
/// [`Block::pack`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PackError {
    /// The partition is not one of the mode's.
    #[error("partition {0} is not one of the mode's")]
    Partition(u8),
    /// The rotation is over 3, or set where the mode has none.
    #[error("rotation {0} does not fit the mode")]
    Rotation(u8),
    /// The index selector is set where the mode has none.
    #[error("the mode has no index selector to set")]
    IndexSelector,
    /// An endpoint's channel is wider than the mode stores, or set in a
    /// subset or a channel the mode lacks.
    #[error("channel {channel} of end {end} of subset {subset} does not fit its field")]
    Endpoint {
        /// The subset, 0 to 2.
        subset: u8,
        /// The end, 0 or 1.
        end: u8,
        /// The channel, 0 to 3 for red, green, blue and alpha.
        channel: u8,
    },
    /// A P-bit is over 1, set where the mode has none, or differs from the
    /// one it shares a subset with.
    #[error("the P-bit of end {end} of subset {subset} does not fit the mode")]
    PBit {
        /// The subset, 0 to 2.
        subset: u8,
        /// The end, 0 or 1.
        end: u8,
    },
    /// A primary index is wider than the mode stores: an anchor's field is
    /// a bit shorter than the others.
    #[error("the index of pixel {pixel} does not fit its field")]
    Index {
        /// The pixel, 0 to 15 in rows from the top left.
        pixel: u8,
    },
    /// A secondary index is wider than the mode stores, or set where the
    /// mode has none.
    #[error("the secondary index of pixel {pixel} does not fit its field")]
    Index2 {
        /// The pixel, 0 to 15 in rows from the top left.
        pixel: u8,
    },
}

/// The fields of one block, as they are stored.
///
/// A field the block's mode lacks is 0. The pixels are numbered 0 to 15 in
/// rows from the top left, and the channels 0 to 3 for red, green, blue
/// and alpha as they are before the rotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    /// The mode.
    pub mode: Mode,
    /// Which of the mode's partitions divides the pixels into subsets.
    pub partition: u8,
    /// The rotation, 0 to 3: over 0, alpha is swapped with red, green or
    /// blue once the pixels are interpolated.
    pub rotation: u8,
    /// With two sets of indices of different widths (mode 4), whether the
    /// secondary interpolate the colours and the primary the alpha.
    pub index_selector: bool,
    /// Each subset's two endpoints, as `[subset][end][channel]`: the bits
    /// stored, not yet widened to eight.
    pub endpoints: [[[u8; 4]; 2]; 3],
    /// The P-bit under each endpoint, as `[subset][end]`. Where a subset
    /// shares one, both ends hold it.
    pub p_bits: [[u8; 2]; 3],
    /// Each pixel's primary index.
    pub indices: [u8; 16],
    /// Each pixel's secondary index.
    pub indices2: [u8; 16],
}

/// `width` bits of `bits` from bit `first`.
fn take(bits: u128, first: u8, width: u8) -> u8 {
    ((bits >> first) & ((1 << width) - 1)) as u8
}

/// Sets `width` bits of `bits`, which are clear, from bit `first` to
/// `value`, where it fits.
fn put(bits: &mut u128, first: u8, width: u8, value: u8) -> bool {
    if u16::from(value) >> width != 0 {
        return false;
    }
    // A field of no width may lie at the block's end, where no shift
    // reaches.
    if value != 0 {
        *bits |= u128::from(value) << first;
    }
    true
}

impl Block {
    /// A block of `mode` with every field 0.
    #[must_use]
    pub const fn new(mode: Mode) -> Self {
        Self {
            mode,
            partition: 0,
            rotation: 0,
            index_selector: false,
            endpoints: [[[0; 4]; 2]; 3],
            p_bits: [[0; 2]; 3],
            indices: [0; 16],
            indices2: [0; 16],
        }
    }

    /// The fields of the block `bytes`; none where its first byte is 0,
    /// which is reserved.
    #[must_use]
    pub fn parse(bytes: &[u8; 16]) -> Option<Self> {
        let mode = Mode::of(bytes[0])?;
        let (m, at) = (mode.info(), mode.layout());
        let bits = u128::from_le_bytes(*bytes);
        let mut block = Self::new(mode);
        block.partition = take(bits, at.partition, m.partition_bits);
        block.rotation = take(bits, at.rotation, m.rotation_bits);
        block.index_selector = take(bits, at.index_selection, m.index_selection_bits) != 0;
        for endpoint in 0..m.endpoints() {
            let (subset, end) = (endpoint / 2, endpoint % 2);
            for (channel, stored) in block.endpoints[subset][end].iter_mut().enumerate() {
                let first = at.endpoint(m, channel, endpoint);
                *stored = take(bits, first, m.channel_bits(channel));
            }
            if m.has_p_bits() {
                let first = at.p_bits + m.p_bit_of(endpoint) as u8;
                block.p_bits[subset][end] = take(bits, first, 1);
            }
        }
        let anchors = block.anchor_mask();
        let anchor = |pixel: usize| (anchors >> pixel & 1) as u8;
        let mut first = at.indices;
        for (pixel, index) in block.indices.iter_mut().enumerate() {
            let width = m.index_bits - anchor(pixel);
            *index = take(bits, first, width);
            first += width;
        }
        if m.index_bits2 != 0 {
            for (pixel, index) in block.indices2.iter_mut().enumerate() {
                let width = m.index_bits2 - anchor(pixel);
                *index = take(bits, first, width);
                first += width;
            }
        }
        debug_assert_eq!(first, at.end, "a mode's fields fill the block");
        Some(block)
    }

    /// The sixteen bytes of the block.
    ///
    /// # Errors
    ///
    /// [`PackError`] names the first field that does not fit the mode: one
    /// wider than the mode stores, or set where the mode has no such
    /// field. An anchor's index with its top bit set is such a field;
    /// [`Block::order_anchors`] clears those.
    pub fn pack(&self) -> Result<[u8; 16], PackError> {
        let (m, at) = (self.mode.info(), self.mode.layout());
        let mut bits = 1u128 << self.mode.0;
        if !put(&mut bits, at.partition, m.partition_bits, self.partition) {
            return Err(PackError::Partition(self.partition));
        }
        if !put(&mut bits, at.rotation, m.rotation_bits, self.rotation) {
            return Err(PackError::Rotation(self.rotation));
        }
        let selector = u8::from(self.index_selector);
        if !put(
            &mut bits,
            at.index_selection,
            m.index_selection_bits,
            selector,
        ) {
            return Err(PackError::IndexSelector);
        }
        for endpoint in 0..6 {
            let (subset, end) = (endpoint / 2, endpoint % 2);
            let held = endpoint < m.endpoints();
            for (channel, &stored) in self.endpoints[subset][end].iter().enumerate() {
                let width = if held { m.channel_bits(channel) } else { 0 };
                let first = at.endpoint(m, channel, endpoint % m.endpoints());
                if !put(&mut bits, first, width, stored) {
                    return Err(PackError::Endpoint {
                        subset: subset as u8,
                        end: end as u8,
                        channel: channel as u8,
                    });
                }
            }
            let p = self.p_bits[subset][end];
            let width = u8::from(held && m.has_p_bits());
            let first = at.p_bits + m.p_bit_of(endpoint % m.endpoints()) as u8;
            // An end that shares its subset's bit sets the same bit again.
            if !put(&mut bits, first, width, p)
                || p != self.p_bits[subset][0] && m.shared_p_bits != 0
            {
                return Err(PackError::PBit {
                    subset: subset as u8,
                    end: end as u8,
                });
            }
        }
        let anchors = self.anchor_mask();
        let anchor = |pixel: usize| (anchors >> pixel & 1) as u8;
        let mut first = at.indices;
        for (pixel, &index) in self.indices.iter().enumerate() {
            let width = m.index_bits - anchor(pixel);
            if !put(&mut bits, first, width, index) {
                return Err(PackError::Index { pixel: pixel as u8 });
            }
            first += width;
        }
        for (pixel, &index) in self.indices2.iter().enumerate() {
            let width = m.index_bits2.saturating_sub(anchor(pixel));
            if !put(&mut bits, first, width, index) {
                return Err(PackError::Index2 { pixel: pixel as u8 });
            }
            first += width;
        }
        Ok(bits.to_le_bytes())
    }

    /// The sixteen bytes of a block whose every field fits its mode, as an
    /// encode makes it: what [`Block::pack`] gives, without its checks. A
    /// field is put in place with no test of its width, and a P-bit an end
    /// shares with its subset is put twice; [`Block::pack`] would refuse a
    /// block where either matters, and a debug assertion holds the two
    /// alike.
    pub(crate) fn bytes(&self) -> [u8; 16] {
        // Each mode's own packer, where every field's width and place is a
        // constant.
        let bytes = match self.mode.0 {
            0 => self.bytes_in::<0>(),
            1 => self.bytes_in::<1>(),
            2 => self.bytes_in::<2>(),
            3 => self.bytes_in::<3>(),
            4 => self.bytes_in::<4>(),
            5 => self.bytes_in::<5>(),
            6 => self.bytes_in::<6>(),
            _ => self.bytes_in::<7>(),
        };
        debug_assert_eq!(self.pack(), Ok(bytes), "a block's fields fit its mode");
        bytes
    }

    /// [`Block::bytes`] of a block of mode `MODE`.
    #[inline(always)]
    pub(crate) fn bytes_in<const MODE: u8>(&self) -> [u8; 16] {
        let mode = Mode(MODE);
        let (m, at) = (mode.info(), mode.layout());
        let mut bits = 1u128 << MODE;
        // A field of no width may lie at the block's end, where no shift
        // reaches.
        if m.partition_bits != 0 {
            bits |= u128::from(self.partition) << at.partition;
        }
        if m.rotation_bits != 0 {
            bits |= u128::from(self.rotation) << at.rotation;
        }
        if m.index_selection_bits != 0 {
            bits |= u128::from(self.index_selector) << at.index_selection;
        }
        let ends = m.endpoints();
        for endpoint in 0..ends {
            let stored = &self.endpoints[endpoint / 2][endpoint % 2];
            for (channel, &value) in stored.iter().enumerate() {
                if m.channel_bits(channel) != 0 {
                    bits |= u128::from(value) << at.endpoint(m, channel, endpoint);
                }
            }
            if m.has_p_bits() {
                let p = self.p_bits[endpoint / 2][endpoint % 2];
                bits |= u128::from(p) << (at.p_bits + m.p_bit_of(endpoint) as u8);
            }
        }
        // Each set of indices gathered in 64 bits, which hold any (sixteen
        // of four bits less an anchor's top one), and put in place once.
        // With one subset the only anchor is the first pixel, and every
        // index has a place known beforehand.
        let anchors = if m.subsets == 1 {
            1
        } else {
            self.anchor_mask()
        };
        let gather = |indices: &[u8; 16], width: u8| -> (u64, u8) {
            if m.subsets == 1 {
                let mut set = u64::from(indices[0]);
                for (pixel, &index) in (1u8..).zip(&indices[1..]) {
                    set |= u64::from(index) << (pixel * width - 1);
                }
                return (set, 16 * width - 1);
            }
            let (mut set, mut shift) = (0u64, 0u8);
            for (pixel, &index) in indices.iter().enumerate() {
                set |= u64::from(index) << shift;
                shift += width - (anchors >> pixel & 1) as u8;
            }
            (set, shift)
        };
        let (set, length) = gather(&self.indices, m.index_bits);
        bits |= u128::from(set) << at.indices;
        if m.index_bits2 != 0 {
            let (set, _) = gather(&self.indices2, m.index_bits2);
            bits |= u128::from(set) << (at.indices + length);
        }
        bits.to_le_bytes()
    }

    /// The subset `pixel` is in, by the block's partition.
    ///
    /// # Panics
    ///
    /// Panics if `pixel` is over 15.
    #[must_use]
    pub fn subset(&self, pixel: usize) -> usize {
        usize::from(tables::partition(self.mode.subsets(), self.partition_cut())[pixel])
    }

    /// The partition cut to the bits the mode stores of it, as the decoder
    /// reads it: a power of two of them, 1, 16 or 64.
    fn partition_cut(&self) -> u8 {
        self.partition & (self.mode.partitions() - 1)
    }

    /// The pixel that is the anchor of `subset`, whose index is stored a
    /// bit short. A subset the mode lacks has pixel 0.
    #[must_use]
    pub fn anchor(&self, subset: usize) -> usize {
        let anchors = tables::anchors(self.mode.subsets(), self.partition_cut());
        usize::from(anchors.get(subset).copied().unwrap_or(0))
    }

    /// Whether `pixel` is its own subset's anchor: what [`Block::anchor_mask`]
    /// is held to.
    #[cfg(test)]
    fn is_anchor(&self, pixel: usize) -> bool {
        self.anchor(self.subset(pixel)) == pixel
    }

    /// The pixels that are anchors, a bit each: those that are their own
    /// subset's anchor. Each subset's anchor is one, where it is in that
    /// subset, and no other pixel is.
    fn anchor_mask(&self) -> u16 {
        let mut mask = 0;
        for subset in 0..3 {
            let pixel = self.anchor(subset);
            if self.subset(pixel) == subset {
                mask |= 1 << pixel;
            }
        }
        mask
    }

    /// An endpoint as the decoder interpolates it, each channel widened to
    /// eight bits: the stored bits at the top, the P-bit under them where
    /// the mode has one, and the top bits again in what is left. A mode
    /// that stores no alpha has 255. Where the mode stores one P-bit a
    /// subset ([`PBits::Subset`]), both ends take the first end's.
    ///
    /// # Panics
    ///
    /// Panics if `subset` is over 2 or `end` over 1.
    #[must_use]
    pub fn endpoint(&self, subset: usize, end: usize) -> [u8; 4] {
        let m = self.mode.info();
        let stored = match self.mode.p_bits() {
            PBits::Subset => 0,
            PBits::None | PBits::Endpoint => end,
        };
        let p = u16::from(self.p_bits[subset][stored] & 1);
        core::array::from_fn(|channel| {
            let width = m.channel_bits(channel);
            if width == 0 {
                return 255;
            }
            let stored = u16::from(self.endpoints[subset][end][channel]);
            let mut value = (stored << (8 - width)) & 0xFF;
            let mut precision = width;
            if m.has_p_bits() {
                value |= p << (7 - width);
                precision += 1;
            }
            (value | value >> precision) as u8
        })
    }

    /// The block's sixteen pixels as RGBA, in rows from the top left, by
    /// the specification's decoder.
    ///
    /// A field wider than the mode stores, which [`Block::pack`] refuses,
    /// is cut to its width.
    #[must_use]
    pub fn decode(&self) -> [[u8; 4]; 16] {
        let m = self.mode.info();
        // The primary indices interpolate every channel where there are no
        // others. Where there are, they take the colours and the secondary
        // the alpha, or the other way about under the index selector.
        let first = (&self.indices, m.index_bits);
        let second = (&self.indices2, m.index_bits2);
        let (color, alpha) = if m.index_bits2 == 0 {
            (first, first)
        } else if self.index_selector && self.mode.selects_indices() {
            (second, first)
        } else {
            (first, second)
        };
        let weight = |(indices, bits): (&[u8; 16], u8), pixel: usize| {
            let index = indices[pixel] & ((1 << bits) - 1);
            u32::from(tables::weights(bits)[usize::from(index)])
        };
        let ends: [[[u8; 4]; 2]; 3] =
            core::array::from_fn(|subset| [self.endpoint(subset, 0), self.endpoint(subset, 1)]);
        core::array::from_fn(|pixel| {
            let [low, high] = ends[self.subset(pixel)];
            let mut texel: [u8; 4] = core::array::from_fn(|channel| {
                let w = weight(if channel < 3 { color } else { alpha }, pixel);
                let (low, high) = (u32::from(low[channel]), u32::from(high[channel]));
                (((64 - w) * low + w * high + 32) >> 6) as u8
            });
            if m.rotation_bits != 0 {
                match self.rotation & 3 {
                    0 => {}
                    channel => texel.swap(3, usize::from(channel) - 1),
                }
            }
            texel
        })
    }

    /// Makes the block one [`Block::pack`] takes where only its anchors
    /// stand in the way, without changing what it decodes to.
    ///
    /// An anchor's index has no top bit in the block. Where one is set
    /// here, the two endpoints its index runs between change places and
    /// every index between them is counted from the other end, which
    /// interpolates the same values: the weights mirror each other.
    pub fn order_anchors(&mut self) {
        let m = self.mode.info();
        if m.index_bits2 == 0 {
            for subset in 0..usize::from(m.subsets) {
                let top = 1 << (m.index_bits - 1);
                if self.indices[self.anchor(subset)] & top == 0 {
                    continue;
                }
                self.endpoints[subset].swap(0, 1);
                self.p_bits[subset].swap(0, 1);
                for pixel in 0..16 {
                    if self.subset(pixel) == subset {
                        self.indices[pixel] ^= 2 * top - 1;
                    }
                }
            }
            return;
        }
        // Two sets of indices, and one subset: the colours' endpoints turn
        // with the indices that interpolate them, and the alphas' with
        // theirs.
        let (color, alpha) = if self.index_selector { (1, 0) } else { (0, 1) };
        for (set, channels) in [(color, 0..3), (alpha, 3..4)] {
            let (indices, bits) = if set == 0 {
                (&mut self.indices, m.index_bits)
            } else {
                (&mut self.indices2, m.index_bits2)
            };
            let top = 1 << (bits - 1);
            if indices[0] & top == 0 {
                continue;
            }
            for index in indices {
                *index ^= 2 * top - 1;
            }
            let [low, high] = &mut self.endpoints[0];
            for channel in channels {
                core::mem::swap(&mut low[channel], &mut high[channel]);
            }
        }
    }
}
