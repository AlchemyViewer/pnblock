//! BC6H's tables: the fourteen modes, and where each puts its fields among
//! a block's first 82 bits.
//!
//! Transcribed by `tools/bc6h_tables.py` from section 20.2 of the Khronos
//! Data Format Specification 1.4: [`MODES`] from its table 134 and
//! [`FIELDS`] from its table 135. The script also read the section's
//! tables 136 and 137, which give every bit of every mode one by one, and
//! the appendix of `ARB_texture_compression_bptc` (its Table.MF and
//! Table.F), and found all of them the same as tables 134 and 135, bit for
//! bit. The tests hold [`FIELDS`] to tables 136 and 137 again.
//!
//! The partitions, their anchors and the interpolation weights are BC7's
//! as well ([`crate::bptc`]): BC6H takes the first 32 of BC7's partitions into
//! two subsets, with their anchors, and BC7's weights of 3 and 4 bits.

#[cfg(test)]
mod tests;

/// A row of table 134: what a mode stores.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ModeInfo {
    /// The mode's number: a block's low two bits where they are 0 or 1,
    /// and its low five bits otherwise.
    pub(crate) number: u8,
    /// Whether E1, E2 and E3 are stored as differences from E0.
    pub(crate) transformed: bool,
    /// PB, the bits of the partition: 5, or 0 in a mode of one subset.
    pub(crate) partition_bits: u8,
    /// EPB, the bits of each channel of E0, and of every endpoint once
    /// the differences are added to it.
    pub(crate) endpoint_bits: u8,
    /// The bits stored of each channel of the other endpoints, red, green
    /// and blue: the delta bits where the mode is transformed, EPB where
    /// it is not.
    pub(crate) delta_bits: [u8; 3],
}

const fn mode(
    number: u8,
    transformed: bool,
    partition_bits: u8,
    endpoint_bits: u8,
    delta_bits: [u8; 3],
) -> ModeInfo {
    ModeInfo {
        number,
        transformed,
        partition_bits,
        endpoint_bits,
        delta_bits,
    }
}

impl ModeInfo {
    /// The subsets a block is divided into: 2 where it has a partition.
    pub(crate) const fn subsets(&self) -> usize {
        if self.partition_bits == 0 { 1 } else { 2 }
    }

    /// The endpoints a block holds, two a subset: E0 to E1, or E0 to E3.
    pub(crate) const fn endpoints(&self) -> usize {
        2 * self.subsets()
    }

    /// The bits stored of `channel`, red, green or blue, of `endpoint`.
    pub(crate) const fn bits(&self, endpoint: usize, channel: usize) -> u8 {
        if endpoint == 0 {
            self.endpoint_bits
        } else {
            self.delta_bits[channel]
        }
    }

    /// The bits of each index: 3 where there are two subsets, 4 where
    /// there is one.
    pub(crate) const fn index_bits(&self) -> u8 {
        if self.partition_bits == 0 { 4 } else { 3 }
    }

    /// The block's bit pixel 0's index begins at, after the fields.
    pub(crate) const fn indices(&self) -> u8 {
        if self.partition_bits == 0 { 65 } else { 82 }
    }
}

/// A variable of table 135, numbered as the fields name it: the mode, the
/// partition, then each endpoint's red, green and blue.
pub(crate) type Var = u8;

pub(crate) const M: Var = 0;
pub(crate) const PB: Var = 1;
const R0: Var = endpoint(0, 0);
const G0: Var = endpoint(0, 1);
const B0: Var = endpoint(0, 2);
const R1: Var = endpoint(1, 0);
const G1: Var = endpoint(1, 1);
const B1: Var = endpoint(1, 2);
const R2: Var = endpoint(2, 0);
const G2: Var = endpoint(2, 1);
const B2: Var = endpoint(2, 2);
const R3: Var = endpoint(3, 0);
const G3: Var = endpoint(3, 1);
const B3: Var = endpoint(3, 2);

/// The variable of `channel` of endpoint `endpoint`.
pub(crate) const fn endpoint(endpoint: usize, channel: usize) -> Var {
    (2 + 3 * endpoint + channel) as Var
}

/// A field of table 135, `va..b`: the next `|a - b| + 1` bits of the
/// block, from the lowest, go into variable `v`'s bits `b`, then the next
/// toward `a`, and on to `a`. Where `a < b` the bits are reversed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Field {
    pub(crate) var: Var,
    pub(crate) a: u8,
    pub(crate) b: u8,
}

const fn f(var: Var, a: u8, b: u8) -> Field {
    Field { var, a, b }
}

impl Field {
    /// The bits the field takes of the block.
    pub(crate) const fn len(&self) -> u8 {
        self.a.abs_diff(self.b) + 1
    }

    /// The variable's bit the field's `k`th bit goes into.
    pub(crate) const fn bit(&self, k: u8) -> u8 {
        if self.a >= self.b {
            self.b + k
        } else {
            self.b - k
        }
    }
}

/// The row of [`MODES`] of each mode number of five bits: 14, past the
/// rows, where the number is reserved (19, 23, 27 and 31) or is none of a
/// mode's.
pub(crate) const MODES_BY_NUMBER: [u8; 32] = {
    let mut all = [14; 32];
    let mut row = 0;
    while row < MODES.len() {
        all[MODES[row].number as usize] = row as u8;
        row += 1;
    }
    all
};

/// The row of [`MODES`] of a block whose first byte is `first`; none where
/// its mode is reserved.
pub(crate) const fn row(first: u8) -> Option<usize> {
    let number = if first & 3 < 2 { first & 3 } else { first & 31 };
    match MODES_BY_NUMBER[number as usize] {
        14 => None,
        row => Some(row as usize),
    }
}

/// Table 134, a row a mode: its number, whether it is transformed, PB,
/// EPB, and the delta bits (EPB again where it is not transformed).
pub(crate) static MODES: [ModeInfo; 14] = [
    mode(0, true, 5, 10, [5, 5, 5]),
    mode(1, true, 5, 7, [6, 6, 6]),
    mode(2, true, 5, 11, [5, 4, 4]),
    mode(6, true, 5, 11, [4, 5, 4]),
    mode(10, true, 5, 11, [4, 4, 5]),
    mode(14, true, 5, 9, [5, 5, 5]),
    mode(18, true, 5, 8, [6, 5, 5]),
    mode(22, true, 5, 8, [5, 6, 5]),
    mode(26, true, 5, 8, [5, 5, 6]),
    mode(30, false, 5, 6, [6, 6, 6]),
    mode(3, false, 0, 10, [10, 10, 10]),
    mode(7, true, 0, 11, [9, 9, 9]),
    mode(11, true, 0, 12, [8, 8, 8]),
    mode(15, true, 0, 16, [4, 4, 4]),
];

/// Table 135: each mode's fields, from the block's bit 0 up, a row of
/// [`MODES`] each.
#[rustfmt::skip]
pub(crate) static FIELDS: [&[Field]; 14] = [
    // Mode 0.
    &[f(M, 1, 0), f(G2, 4, 4), f(B2, 4, 4), f(B3, 4, 4), f(R0, 9, 0), f(G0, 9, 0), f(B0, 9, 0), f(R1, 4, 0), f(G3, 4, 4), f(G2, 3, 0), f(G1, 4, 0), f(B3, 0, 0), f(G3, 3, 0), f(B1, 4, 0), f(B3, 1, 1), f(B2, 3, 0), f(R2, 4, 0), f(B3, 2, 2), f(R3, 4, 0), f(B3, 3, 3), f(PB, 4, 0)],
    // Mode 1.
    &[f(M, 1, 0), f(G2, 5, 5), f(G3, 4, 4), f(G3, 5, 5), f(R0, 6, 0), f(B3, 0, 0), f(B3, 1, 1), f(B2, 4, 4), f(G0, 6, 0), f(B2, 5, 5), f(B3, 2, 2), f(G2, 4, 4), f(B0, 6, 0), f(B3, 3, 3), f(B3, 5, 5), f(B3, 4, 4), f(R1, 5, 0), f(G2, 3, 0), f(G1, 5, 0), f(G3, 3, 0), f(B1, 5, 0), f(B2, 3, 0), f(R2, 5, 0), f(R3, 5, 0), f(PB, 4, 0)],
    // Mode 2.
    &[f(M, 4, 0), f(R0, 9, 0), f(G0, 9, 0), f(B0, 9, 0), f(R1, 4, 0), f(R0, 10, 10), f(G2, 3, 0), f(G1, 3, 0), f(G0, 10, 10), f(B3, 0, 0), f(G3, 3, 0), f(B1, 3, 0), f(B0, 10, 10), f(B3, 1, 1), f(B2, 3, 0), f(R2, 4, 0), f(B3, 2, 2), f(R3, 4, 0), f(B3, 3, 3), f(PB, 4, 0)],
    // Mode 6.
    &[f(M, 4, 0), f(R0, 9, 0), f(G0, 9, 0), f(B0, 9, 0), f(R1, 3, 0), f(R0, 10, 10), f(G3, 4, 4), f(G2, 3, 0), f(G1, 4, 0), f(G0, 10, 10), f(G3, 3, 0), f(B1, 3, 0), f(B0, 10, 10), f(B3, 1, 1), f(B2, 3, 0), f(R2, 3, 0), f(B3, 0, 0), f(B3, 2, 2), f(R3, 3, 0), f(G2, 4, 4), f(B3, 3, 3), f(PB, 4, 0)],
    // Mode 10.
    &[f(M, 4, 0), f(R0, 9, 0), f(G0, 9, 0), f(B0, 9, 0), f(R1, 3, 0), f(R0, 10, 10), f(B2, 4, 4), f(G2, 3, 0), f(G1, 3, 0), f(G0, 10, 10), f(B3, 0, 0), f(G3, 3, 0), f(B1, 4, 0), f(B0, 10, 10), f(B2, 3, 0), f(R2, 3, 0), f(B3, 1, 1), f(B3, 2, 2), f(R3, 3, 0), f(B3, 4, 4), f(B3, 3, 3), f(PB, 4, 0)],
    // Mode 14.
    &[f(M, 4, 0), f(R0, 8, 0), f(B2, 4, 4), f(G0, 8, 0), f(G2, 4, 4), f(B0, 8, 0), f(B3, 4, 4), f(R1, 4, 0), f(G3, 4, 4), f(G2, 3, 0), f(G1, 4, 0), f(B3, 0, 0), f(G3, 3, 0), f(B1, 4, 0), f(B3, 1, 1), f(B2, 3, 0), f(R2, 4, 0), f(B3, 2, 2), f(R3, 4, 0), f(B3, 3, 3), f(PB, 4, 0)],
    // Mode 18.
    &[f(M, 4, 0), f(R0, 7, 0), f(G3, 4, 4), f(B2, 4, 4), f(G0, 7, 0), f(B3, 2, 2), f(G2, 4, 4), f(B0, 7, 0), f(B3, 3, 3), f(B3, 4, 4), f(R1, 5, 0), f(G2, 3, 0), f(G1, 4, 0), f(B3, 0, 0), f(G3, 3, 0), f(B1, 4, 0), f(B3, 1, 1), f(B2, 3, 0), f(R2, 5, 0), f(R3, 5, 0), f(PB, 4, 0)],
    // Mode 22.
    &[f(M, 4, 0), f(R0, 7, 0), f(B3, 0, 0), f(B2, 4, 4), f(G0, 7, 0), f(G2, 5, 5), f(G2, 4, 4), f(B0, 7, 0), f(G3, 5, 5), f(B3, 4, 4), f(R1, 4, 0), f(G3, 4, 4), f(G2, 3, 0), f(G1, 5, 0), f(G3, 3, 0), f(B1, 4, 0), f(B3, 1, 1), f(B2, 3, 0), f(R2, 4, 0), f(B3, 2, 2), f(R3, 4, 0), f(B3, 3, 3), f(PB, 4, 0)],
    // Mode 26.
    &[f(M, 4, 0), f(R0, 7, 0), f(B3, 1, 1), f(B2, 4, 4), f(G0, 7, 0), f(B2, 5, 5), f(G2, 4, 4), f(B0, 7, 0), f(B3, 5, 5), f(B3, 4, 4), f(R1, 4, 0), f(G3, 4, 4), f(G2, 3, 0), f(G1, 4, 0), f(B3, 0, 0), f(G3, 3, 0), f(B1, 5, 0), f(B2, 3, 0), f(R2, 4, 0), f(B3, 2, 2), f(R3, 4, 0), f(B3, 3, 3), f(PB, 4, 0)],
    // Mode 30.
    &[f(M, 4, 0), f(R0, 5, 0), f(G3, 4, 4), f(B3, 0, 0), f(B3, 1, 1), f(B2, 4, 4), f(G0, 5, 0), f(G2, 5, 5), f(B2, 5, 5), f(B3, 2, 2), f(G2, 4, 4), f(B0, 5, 0), f(G3, 5, 5), f(B3, 3, 3), f(B3, 5, 5), f(B3, 4, 4), f(R1, 5, 0), f(G2, 3, 0), f(G1, 5, 0), f(G3, 3, 0), f(B1, 5, 0), f(B2, 3, 0), f(R2, 5, 0), f(R3, 5, 0), f(PB, 4, 0)],
    // Mode 3.
    &[f(M, 4, 0), f(R0, 9, 0), f(G0, 9, 0), f(B0, 9, 0), f(R1, 9, 0), f(G1, 9, 0), f(B1, 9, 0)],
    // Mode 7.
    &[f(M, 4, 0), f(R0, 9, 0), f(G0, 9, 0), f(B0, 9, 0), f(R1, 8, 0), f(R0, 10, 10), f(G1, 8, 0), f(G0, 10, 10), f(B1, 8, 0), f(B0, 10, 10)],
    // Mode 11.
    &[f(M, 4, 0), f(R0, 9, 0), f(G0, 9, 0), f(B0, 9, 0), f(R1, 7, 0), f(R0, 10, 11), f(G1, 7, 0), f(G0, 10, 11), f(B1, 7, 0), f(B0, 10, 11)],
    // Mode 15.
    &[f(M, 4, 0), f(R0, 9, 0), f(G0, 9, 0), f(B0, 9, 0), f(R1, 3, 0), f(R0, 10, 15), f(G1, 3, 0), f(G0, 10, 15), f(B1, 3, 0), f(B0, 10, 15)],
];
