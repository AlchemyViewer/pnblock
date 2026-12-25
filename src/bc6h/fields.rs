//! A BC6H block's fields: its mode, its partition, its endpoints as stored,
//! and each pixel's index. [`Fields::parse`] reads them a bit at a time, and
//! [`Fields::pack`] writes them back.
//!
//! Every bit of a block belongs to a field, so a block of any mode is what
//! its fields pack to.
//!
//! In most modes the endpoints after the first are stored as differences
//! from it. [`Fields::whole`] gives each endpoint in full, as the decoder
//! has it, and [`Fields::stored`] takes such endpoints apart again.

#[cfg(test)]
mod tests;

use super::tables::{FIELDS, M, MODES, ModeInfo, PB, endpoint, row};
use crate::bptc::ANCHORS2;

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

/// `x`, of `bits` bits, sign-extended.
pub(crate) const fn sign_extend(x: i32, bits: u8) -> i32 {
    let unused = 32 - bits as u32;
    (x << unused) >> unused
}

/// The first bit of `pixel`'s index and the bits it has, in a block of the
/// mode `m` and the partition `partition`: the section's offsets from the
/// first index. An index is a bit short at pixel 0 and, with two subsets, at
/// the second subset's anchor, whose top bit is an implicit 0.
fn index_place(m: &ModeInfo, partition: u8, pixel: u32) -> (u32, u32) {
    let (first, width) = (u32::from(m.indices()), u32::from(m.index_bits()));
    // With one subset there is no second anchor, which 16 stands for.
    let anchor = if m.subsets() == 2 {
        u32::from(ANCHORS2[usize::from(partition)])
    } else {
        16
    };
    match pixel {
        0 => (first, width - 1),
        p if p < anchor => (first + width * p - 1, width),
        p if p == anchor => (first + width * p - 1, width - 1),
        p => (first + width * p - 2, width),
    }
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

        let indices = core::array::from_fn(|pixel| {
            let (first, width) = index_place(m, partition, pixel as u32);
            take(bits, first, width) as u8
        });
        Some(Self {
            row,
            partition,
            endpoints,
            indices,
        })
    }

    /// The block's endpoints in full, in the format that is signed where
    /// `signed` is set: E0 to E3, each a number of the mode's endpoint bits
    /// (EPB), below 0 only in the signed format. Those the mode lacks are 0.
    ///
    /// They are the section's sign extension and transform. Every endpoint
    /// is sign-extended where the format is signed, and every one but E0
    /// where the mode is transformed, from the bits it is stored in. Then E0
    /// is added to each other endpoint of a transformed mode, and the sum is
    /// wrapped at EPB bits: in the signed format as a signed number of them,
    /// so it is sign-extended again.
    pub(crate) fn whole(&self, signed: bool) -> [[i32; 3]; 4] {
        let m = &MODES[self.row];
        let mut ends = [[0i32; 3]; 4];
        for (end, values) in ends.iter_mut().enumerate().take(m.endpoints()) {
            for (channel, value) in values.iter_mut().enumerate() {
                let x = i32::from(self.endpoints[end][channel]);
                let extend = signed || (end > 0 && m.transformed);
                *value = if extend {
                    sign_extend(x, m.bits(end, channel))
                } else {
                    x
                };
            }
        }
        if m.transformed {
            let base = ends[0];
            for values in ends.iter_mut().take(m.endpoints()).skip(1) {
                for (value, base) in values.iter_mut().zip(base) {
                    let wrapped = (base + *value) & ((1 << m.endpoint_bits) - 1);
                    *value = if signed {
                        sign_extend(wrapped, m.endpoint_bits)
                    } else {
                        wrapped
                    };
                }
            }
        }
        ends
    }
}

/// What only an encoder needs.
#[cfg(any(feature = "encode", test))]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "for the encoder: only the tests use it yet")
)]
impl Fields {
    /// Writes the block's sixteen bytes, which [`Fields::parse`] reads as
    /// these fields.
    ///
    /// Every field has to fit its mode: an endpoint the bits it is stored
    /// in, an anchor's index one bit less than the others have, and what the
    /// mode lacks has to be 0. A debug assertion checks it.
    pub(crate) fn pack(&self) -> [u8; 16] {
        debug_assert!(self.fits(), "{self:?}");
        let m = &MODES[self.row];
        let var = |var: u8| -> u16 {
            match var {
                M => u16::from(m.number),
                PB => u16::from(self.partition),
                _ => {
                    let at = usize::from(var - endpoint(0, 0));
                    self.endpoints[at / 3][at % 3]
                }
            }
        };
        let (mut bits, mut at) = (0u128, 0);
        for field in FIELDS[self.row] {
            // The variable's bits from the field's lowest to its highest,
            // and turned around where the field has them so.
            let len = u32::from(field.len());
            let some = take(var(field.var).into(), field.a.min(field.b).into(), len);
            let some = if field.a < field.b {
                some.reverse_bits() >> (16 - len)
            } else {
                some
            };
            bits |= u128::from(some) << at;
            at += len;
        }
        for (pixel, &index) in (0..).zip(&self.indices) {
            bits |= u128::from(index) << index_place(m, self.partition, pixel).0;
        }
        bits.to_le_bytes()
    }

    /// Whether every field fits the block's mode, and those the mode lacks
    /// are 0.
    fn fits(&self) -> bool {
        let Some(m) = MODES.get(self.row) else {
            return false;
        };
        let ends = self.endpoints.iter().enumerate().all(|(end, values)| {
            values.iter().enumerate().all(|(channel, &value)| {
                let held = end < m.endpoints();
                let width = if held { m.bits(end, channel) } else { 0 };
                u32::from(value) >> width == 0
            })
        });
        u32::from(self.partition) >> m.partition_bits == 0
            && ends
            && (0..).zip(&self.indices).all(|(pixel, &index)| {
                u32::from(index) >> index_place(m, self.partition, pixel).1 == 0
            })
    }

    /// The endpoints `ends`, as [`Fields::whole`] gives them, as a block of
    /// row `row` of [`MODES`] stores them; none where the mode can't hold
    /// one of their differences from E0.
    ///
    /// A difference may be taken the short way around: the decoder wraps the
    /// sum, so an endpoint near one end of the range is near the other end
    /// too.
    pub(crate) fn stored(row: usize, ends: &[[i32; 3]; 4]) -> Option<[[u16; 3]; 4]> {
        let m = &MODES[row];
        let mut endpoints = [[0; 3]; 4];
        for (end, stored) in endpoints.iter_mut().enumerate().take(m.endpoints()) {
            for (channel, stored) in stored.iter_mut().enumerate() {
                let value = ends[end][channel];
                debug_assert!(
                    (-(1 << (m.endpoint_bits - 1))..1 << m.endpoint_bits).contains(&value),
                    "{value} is not of {} bits",
                    m.endpoint_bits
                );
                let width = m.bits(end, channel);
                let mask = (1 << width) - 1;
                if end > 0 && m.transformed {
                    let apart = sign_extend(value - ends[0][channel], m.endpoint_bits);
                    if sign_extend(apart, width) != apart {
                        return None;
                    }
                    *stored = (apart & mask) as u16;
                } else {
                    *stored = (value & mask) as u16;
                }
            }
        }
        Some(endpoints)
    }
}
