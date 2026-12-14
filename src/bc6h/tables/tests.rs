//! The tables against the Data Format Specification's tables 136 and 137,
//! which give each bit of each mode one by one.

use super::{FIELDS, M, MODES, PB, endpoint, row};
use std::format;

use crate::bc6h::fields::Fields;
use crate::tables::ANCHORS2;

/// Each block bit a mode's fields reach, as `16 * variable + bit`, in the
/// block's order.
fn expand(row: usize) -> std::vec::Vec<u8> {
    FIELDS[row]
        .iter()
        .flat_map(|field| (0..field.len()).map(move |k| 16 * field.var + field.bit(k)))
        .collect()
}

#[test]
fn every_bit_of_every_mode_is_where_tables_136_and_137_have_it() {
    for (n, bits) in BITS.iter().enumerate() {
        let expanded = expand(n);
        let width = MODES[n].indices();
        assert_eq!(
            expanded.len(),
            usize::from(width),
            "mode {}",
            MODES[n].number
        );
        assert_eq!(
            expanded[..],
            bits[..expanded.len()],
            "mode {}",
            MODES[n].number
        );
        // The tables give the bits up to 81 for every mode, and so the first
        // indices of a mode of one subset.
        assert!(bits[expanded.len()..].iter().all(|&bit| bit == 255));
    }
}

/// Each bit of a block of each mode, set alone beside the mode's bits,
/// read as a field: it is the bit of the variable tables 136 and 137 name,
/// or of the index the section's offsets give.
#[test]
fn every_bit_of_a_block_is_read_where_the_tables_put_it() {
    for (n, m) in MODES.iter().enumerate() {
        let mode_bits = if m.number < 2 { 2 } else { 5 };
        let mode = u128::from(m.number);
        for bit in mode_bits..128 {
            let bytes = (mode | (1 << bit)).to_le_bytes();
            let fields = Fields::parse(&bytes).expect("the mode is not reserved");
            let mut set = std::vec::Vec::new();
            for (end, values) in fields.endpoints.iter().enumerate() {
                for (channel, &value) in values.iter().enumerate() {
                    if value != 0 {
                        let var = endpoint(end, channel);
                        set.push((var, value.trailing_zeros() as u8, value.count_ones()));
                    }
                }
            }
            if fields.partition != 0 {
                let value = fields.partition;
                set.push((PB, value.trailing_zeros() as u8, value.count_ones()));
            }
            let indices: std::vec::Vec<(usize, u8)> = fields
                .indices
                .iter()
                .enumerate()
                .filter(|&(_, &index)| index != 0)
                .map(|(pixel, &index)| (pixel, index))
                .collect();
            let name = format!("mode {} bit {bit}", m.number);
            let code = BITS[n].get(bit).copied().unwrap_or(255);
            if code != 255 {
                assert_eq!(set, [(code / 16, code % 16, 1)], "{name}");
                assert!(indices.is_empty(), "{name}");
                continue;
            }
            // An index bit: the section's offsets, with pixel 0's index and
            // the second anchor's a bit short.
            assert!(set.is_empty(), "{name}");
            let width = usize::from(m.index_bits());
            let anchor = if m.subsets() == 2 {
                usize::from(ANCHORS2[usize::from(fields.partition)])
            } else {
                16
            };
            let mut at = usize::from(m.indices());
            let mut expected = None;
            for pixel in 0..16 {
                let short = pixel == 0 || pixel == anchor;
                let bits = width - usize::from(short);
                if (at..at + bits).contains(&bit) {
                    expected = Some((pixel, 1u8 << (bit - at)));
                }
                at += bits;
            }
            assert_eq!(at, 128, "{name}");
            assert_eq!(indices, std::vec::Vec::from_iter(expected), "{name}");
        }
    }
}

#[test]
fn every_variable_takes_each_of_its_bits_once() {
    for (n, m) in MODES.iter().enumerate() {
        let mut taken = [0u32; 14];
        for code in expand(n) {
            let (var, bit) = (usize::from(code / 16), code % 16);
            assert_eq!(taken[var] & (1 << bit), 0, "mode {} {code}", m.number);
            taken[var] |= 1 << bit;
        }
        let widths = |bits: u8| (1u32 << bits) - 1;
        assert_eq!(
            taken[usize::from(M)],
            widths(if m.number < 2 { 2 } else { 5 })
        );
        assert_eq!(taken[usize::from(PB)], widths(m.partition_bits));
        for end in 0..4 {
            for channel in 0..3 {
                let expected = if end < m.endpoints() {
                    widths(m.bits(end, channel))
                } else {
                    0
                };
                let var = usize::from(endpoint(end, channel));
                assert_eq!(taken[var], expected, "mode {} E{end}", m.number);
            }
        }
    }
}

#[test]
fn the_mode_is_the_blocks_first_bits_in_order() {
    for (n, m) in MODES.iter().enumerate() {
        let width = if m.number < 2 { 2 } else { 5 };
        let bits = expand(n);
        for (at, &code) in bits.iter().enumerate().take(width) {
            assert_eq!(code, 16 * M + at as u8, "mode {}", m.number);
        }
        assert!(bits[width..].iter().all(|&code| code / 16 != M));
        // The mode's own number fits the bits that hold it.
        assert!(m.number < 1 << width);
        // A mode that is not transformed stores every endpoint at EPB.
        assert_eq!(m.transformed, m.delta_bits != [m.endpoint_bits; 3]);
    }
}

#[test]
fn every_first_byte_has_its_mode_or_none() {
    for first in 0..=255u8 {
        let number = if first & 3 < 2 { first & 3 } else { first & 31 };
        let found = row(first).map(|row| MODES[row].number);
        let reserved = matches!(number, 19 | 23 | 27 | 31);
        assert_eq!(found, (!reserved).then_some(number), "{first:#04x}");
    }
}

/// Tables 136 and 137, as the script read them: a row of [`MODES`] each,
/// and for each of a block's bits 0 to 81 its variable and bit, as `16 *
/// variable + bit` with the variables numbered as [`super::Var`] numbers
/// them; 255 for a bit of an index.
#[rustfmt::skip]
const BITS: [[u8; 82]; 14] = [
    // Mode 0.
    [0, 1, 148, 164, 212, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 80, 81, 82, 83, 84, 196, 144, 145, 146, 147, 96, 97, 98, 99, 100, 208, 192, 193, 194, 195, 112, 113, 114, 115, 116, 209, 160, 161, 162, 163, 128, 129, 130, 131, 132, 210, 176, 177, 178, 179, 180, 211, 16, 17, 18, 19, 20],
    // Mode 1.
    [0, 1, 149, 196, 197, 32, 33, 34, 35, 36, 37, 38, 208, 209, 164, 48, 49, 50, 51, 52, 53, 54, 165, 210, 148, 64, 65, 66, 67, 68, 69, 70, 211, 213, 212, 80, 81, 82, 83, 84, 85, 144, 145, 146, 147, 96, 97, 98, 99, 100, 101, 192, 193, 194, 195, 112, 113, 114, 115, 116, 117, 160, 161, 162, 163, 128, 129, 130, 131, 132, 133, 176, 177, 178, 179, 180, 181, 16, 17, 18, 19, 20],
    // Mode 2.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 80, 81, 82, 83, 84, 42, 144, 145, 146, 147, 96, 97, 98, 99, 58, 208, 192, 193, 194, 195, 112, 113, 114, 115, 74, 209, 160, 161, 162, 163, 128, 129, 130, 131, 132, 210, 176, 177, 178, 179, 180, 211, 16, 17, 18, 19, 20],
    // Mode 6.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 80, 81, 82, 83, 42, 196, 144, 145, 146, 147, 96, 97, 98, 99, 100, 58, 192, 193, 194, 195, 112, 113, 114, 115, 74, 209, 160, 161, 162, 163, 128, 129, 130, 131, 208, 210, 176, 177, 178, 179, 148, 211, 16, 17, 18, 19, 20],
    // Mode 10.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 80, 81, 82, 83, 42, 164, 144, 145, 146, 147, 96, 97, 98, 99, 58, 208, 192, 193, 194, 195, 112, 113, 114, 115, 116, 74, 160, 161, 162, 163, 128, 129, 130, 131, 209, 210, 176, 177, 178, 179, 212, 211, 16, 17, 18, 19, 20],
    // Mode 14.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 40, 164, 48, 49, 50, 51, 52, 53, 54, 55, 56, 148, 64, 65, 66, 67, 68, 69, 70, 71, 72, 212, 80, 81, 82, 83, 84, 196, 144, 145, 146, 147, 96, 97, 98, 99, 100, 208, 192, 193, 194, 195, 112, 113, 114, 115, 116, 209, 160, 161, 162, 163, 128, 129, 130, 131, 132, 210, 176, 177, 178, 179, 180, 211, 16, 17, 18, 19, 20],
    // Mode 18.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 196, 164, 48, 49, 50, 51, 52, 53, 54, 55, 210, 148, 64, 65, 66, 67, 68, 69, 70, 71, 211, 212, 80, 81, 82, 83, 84, 85, 144, 145, 146, 147, 96, 97, 98, 99, 100, 208, 192, 193, 194, 195, 112, 113, 114, 115, 116, 209, 160, 161, 162, 163, 128, 129, 130, 131, 132, 133, 176, 177, 178, 179, 180, 181, 16, 17, 18, 19, 20],
    // Mode 22.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 208, 164, 48, 49, 50, 51, 52, 53, 54, 55, 149, 148, 64, 65, 66, 67, 68, 69, 70, 71, 197, 212, 80, 81, 82, 83, 84, 196, 144, 145, 146, 147, 96, 97, 98, 99, 100, 101, 192, 193, 194, 195, 112, 113, 114, 115, 116, 209, 160, 161, 162, 163, 128, 129, 130, 131, 132, 210, 176, 177, 178, 179, 180, 211, 16, 17, 18, 19, 20],
    // Mode 26.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 209, 164, 48, 49, 50, 51, 52, 53, 54, 55, 165, 148, 64, 65, 66, 67, 68, 69, 70, 71, 213, 212, 80, 81, 82, 83, 84, 196, 144, 145, 146, 147, 96, 97, 98, 99, 100, 208, 192, 193, 194, 195, 112, 113, 114, 115, 116, 117, 160, 161, 162, 163, 128, 129, 130, 131, 132, 210, 176, 177, 178, 179, 180, 211, 16, 17, 18, 19, 20],
    // Mode 30.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 196, 208, 209, 164, 48, 49, 50, 51, 52, 53, 149, 165, 210, 148, 64, 65, 66, 67, 68, 69, 197, 211, 213, 212, 80, 81, 82, 83, 84, 85, 144, 145, 146, 147, 96, 97, 98, 99, 100, 101, 192, 193, 194, 195, 112, 113, 114, 115, 116, 117, 160, 161, 162, 163, 128, 129, 130, 131, 132, 133, 176, 177, 178, 179, 180, 181, 16, 17, 18, 19, 20],
    // Mode 3.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
    // Mode 7.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 80, 81, 82, 83, 84, 85, 86, 87, 88, 42, 96, 97, 98, 99, 100, 101, 102, 103, 104, 58, 112, 113, 114, 115, 116, 117, 118, 119, 120, 74, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
    // Mode 11.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 80, 81, 82, 83, 84, 85, 86, 87, 43, 42, 96, 97, 98, 99, 100, 101, 102, 103, 59, 58, 112, 113, 114, 115, 116, 117, 118, 119, 75, 74, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
    // Mode 15.
    [0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 80, 81, 82, 83, 47, 46, 45, 44, 43, 42, 96, 97, 98, 99, 63, 62, 61, 60, 59, 58, 112, 113, 114, 115, 79, 78, 77, 76, 75, 74, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
];
