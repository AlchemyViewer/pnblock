//! BC7's tables: the eight modes. The partitions of a block into two and
//! three subsets, each subset's anchor, and the interpolation weights are
//! BC6H's too ([`crate::bptc`]).
//!
//! Transcribed by script from the appendix of `ARB_texture_compression_bptc`
//! (revision 9, 2019-10-30): Table.M, with Table.P2, Table.P3, Table.A2,
//! Table.A3a, Table.A3b and the three lists of interpolation factors. The
//! same script read the BPTC chapter of the Khronos Data Format
//! Specification 1.4 (its tables 122 and 127 to 132) and found every entry
//! the same. The tests hold the tables to digests taken then, and to that
//! chapter's tables 124 to 126, which give each field's bits and the bit
//! each bit of an expanded endpoint comes from.
//!
//! [`Layout`] is derived. The specification gives the fields' order
//! (partition, rotation, index selection, colour, alpha, P-bits, primary
//! indices, secondary indices, from the bit after the mode's upward) and
//! their widths, and a field's first bit is the sum of the widths before
//! it.

#[cfg(test)]
mod tests;

/// A row of Table.M: what a mode's fields are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ModeInfo {
    /// NS, the subsets a block is divided into.
    pub(crate) subsets: u8,
    /// PB, the bits of the partition number.
    pub(crate) partition_bits: u8,
    /// RB, the bits of the rotation.
    pub(crate) rotation_bits: u8,
    /// ISB, the bits of the index selection.
    pub(crate) index_selection_bits: u8,
    /// CB, the bits of each colour channel of each endpoint.
    pub(crate) color_bits: u8,
    /// AB, the bits of each endpoint's alpha.
    pub(crate) alpha_bits: u8,
    /// EPB, the P-bits of each endpoint.
    pub(crate) endpoint_p_bits: u8,
    /// SPB, the P-bits a subset's two endpoints share.
    pub(crate) shared_p_bits: u8,
    /// IB, the bits of each primary index.
    pub(crate) index_bits: u8,
    /// IB2, the bits of each secondary index.
    pub(crate) index_bits2: u8,
}

/// A row of Table.M, its columns in the table's order after the mode.
const fn mode(row: [u8; 10]) -> ModeInfo {
    ModeInfo {
        subsets: row[0],
        partition_bits: row[1],
        rotation_bits: row[2],
        index_selection_bits: row[3],
        color_bits: row[4],
        alpha_bits: row[5],
        endpoint_p_bits: row[6],
        shared_p_bits: row[7],
        index_bits: row[8],
        index_bits2: row[9],
    }
}

impl ModeInfo {
    /// The endpoints a block holds, two a subset.
    pub(crate) const fn endpoints(&self) -> usize {
        2 * self.subsets as usize
    }

    /// The bits stored of `channel`, 0 to 3 for red, green, blue and alpha,
    /// of each endpoint.
    pub(crate) const fn channel_bits(&self, channel: usize) -> u8 {
        if channel < 3 {
            self.color_bits
        } else {
            self.alpha_bits
        }
    }

    /// Whether a P-bit, of either kind, sits under each stored channel.
    pub(crate) const fn has_p_bits(&self) -> bool {
        self.endpoint_p_bits + self.shared_p_bits != 0
    }

    /// The P-bits a block holds.
    pub(crate) const fn p_bits(&self) -> usize {
        self.subsets as usize * (2 * self.endpoint_p_bits + self.shared_p_bits) as usize
    }

    /// Which of a block's P-bits is under endpoint `endpoint`, the
    /// subset's number twice plus the end.
    pub(crate) const fn p_bit_of(&self, endpoint: usize) -> usize {
        if self.shared_p_bits != 0 {
            endpoint / 2
        } else {
            endpoint
        }
    }

    /// The bits of a block's primary indices, an anchor a subset one bit
    /// short.
    pub(crate) const fn index_field(&self) -> u8 {
        16 * self.index_bits - self.subsets
    }
}

/// The first bit of each of a mode's fields; a field the mode lacks is
/// where the next begins.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub(crate) partition: u8,
    pub(crate) rotation: u8,
    pub(crate) index_selection: u8,
    /// Red's first bit; an endpoint's channel is at [`Layout::endpoint`].
    pub(crate) color: u8,
    pub(crate) alpha: u8,
    pub(crate) p_bits: u8,
    pub(crate) indices: u8,
    pub(crate) indices2: u8,
    /// The bit after the last field: 128 in every mode.
    pub(crate) end: u8,
}

impl Layout {
    const fn of(number: usize) -> Self {
        let m = &MODES[number];
        let ends = 2 * m.subsets;
        // The mode is its number in zeros and then a one.
        let partition = number as u8 + 1;
        let rotation = partition + m.partition_bits;
        let index_selection = rotation + m.rotation_bits;
        let color = index_selection + m.index_selection_bits;
        let alpha = color + 3 * ends * m.color_bits;
        let p_bits = alpha + ends * m.alpha_bits;
        let indices = p_bits + m.p_bits() as u8;
        let indices2 = indices + m.index_field();
        let end = if m.index_bits2 == 0 {
            indices2
        } else {
            indices2 + 16 * m.index_bits2 - m.subsets
        };
        Self {
            partition,
            rotation,
            index_selection,
            color,
            alpha,
            p_bits,
            indices,
            indices2,
            end,
        }
    }

    /// The first bit of `channel` of `endpoint` in mode `m`: a channel's
    /// endpoints lie together, first by endpoint and then by subset, red
    /// before green before blue, and alpha after the colours.
    pub(crate) const fn endpoint(&self, m: &ModeInfo, channel: usize, endpoint: usize) -> u8 {
        if channel < 3 {
            self.color + ((channel * m.endpoints() + endpoint) as u8) * m.color_bits
        } else {
            self.alpha + endpoint as u8 * m.alpha_bits
        }
    }
}

/// Each mode's [`Layout`].
pub(crate) static LAYOUTS: [Layout; 8] = {
    let mut all = [Layout::of(0); 8];
    let mut n = 1;
    while n < 8 {
        all[n] = Layout::of(n);
        n += 1;
    }
    all
};

/// Table.M, a row a mode: NS, PB, RB, ISB, CB, AB, EPB, SPB, IB and IB2.
pub(crate) static MODES: [ModeInfo; 8] = [
    mode([3, 4, 0, 0, 4, 0, 1, 0, 3, 0]),
    mode([2, 6, 0, 0, 6, 0, 0, 1, 3, 0]),
    mode([3, 6, 0, 0, 5, 0, 0, 0, 2, 0]),
    mode([2, 6, 0, 0, 7, 0, 1, 0, 2, 0]),
    mode([1, 0, 2, 1, 5, 6, 0, 0, 2, 3]),
    mode([1, 0, 2, 0, 7, 8, 0, 0, 2, 2]),
    mode([1, 0, 0, 0, 7, 7, 1, 0, 4, 0]),
    mode([2, 6, 0, 0, 5, 5, 1, 0, 2, 0]),
];
