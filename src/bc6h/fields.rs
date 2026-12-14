//! A BC6H block's fields, read a bit at a time: its mode, its partition,
//! its endpoints as stored, and each pixel's index.

use super::tables::{FIELDS, M, MODES, PB, endpoint, row};
use crate::tables::ANCHORS2;

/// A block's fields, as table 135 and the section's text place them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fields {
    /// The block's row of [`MODES`].
    pub(crate) row: usize,
    /// The partition into two subsets; 0 in a mode of one subset.
    pub(crate) partition: u8,
    /// Each endpoint's red, green and blue as stored, before any sign
    /// extension or transform: E0 to E3, or E0 and E1 and two of zeros.
    pub(crate) endpoints: [[u16; 3]; 4],
    /// Each pixel's index, in rows from the top left.
    pub(crate) indices: [u8; 16],
}

/// The `width` bits of `bits` from bit `first` up.
fn take(bits: u128, first: u32, width: u32) -> u16 {
    ((bits >> first) & ((1 << width) - 1)) as u16
}

impl Fields {
    /// The fields of the block `bytes`; none where its mode is reserved.
    pub(crate) fn parse(bytes: &[u8; 16]) -> Option<Self> {
        let bits = u128::from_le_bytes(*bytes);
        let row = row(bytes[0])?;
        let m = &MODES[row];

        // Table 135: each field's bits in turn, from bit 0, into its
        // variable's bits.
        let mut vars = [0u16; 14];
        let mut at = 0;
        for field in FIELDS[row] {
            for k in 0..field.len() {
                vars[usize::from(field.var)] |= take(bits, at, 1) << field.bit(k);
                at += 1;
            }
        }
        debug_assert_eq!(at, u32::from(m.indices()));
        debug_assert_eq!(vars[usize::from(M)], u16::from(m.number));
        let endpoints = core::array::from_fn(|end| {
            core::array::from_fn(|channel| vars[usize::from(endpoint(end, channel))])
        });
        let partition = vars[usize::from(PB)] as u8;

        // The section's offsets of each pixel's index, from the first's: an
        // index a bit short at pixel 0 and, with two subsets, at the second
        // subset's anchor, whose top bit is an implicit 0. With one subset
        // there is no second anchor, which 16 stands for.
        let (first, width) = (u32::from(m.indices()), u32::from(m.index_bits()));
        let anchor = if m.subsets() == 2 {
            u32::from(ANCHORS2[usize::from(partition)])
        } else {
            16
        };
        let indices = core::array::from_fn(|pixel| {
            let p = pixel as u32;
            let (offset, width) = match p {
                0 => (first, width - 1),
                _ if p < anchor => (first + width * p - 1, width),
                _ if p == anchor => (first + width * p - 1, width - 1),
                _ => (first + width * p - 2, width),
            };
            take(bits, offset, width) as u8
        });
        Some(Self {
            row,
            partition,
            endpoints,
            indices,
        })
    }
}
