//! Packing against parsing, which the tables' tests hold to the
//! specification bit by bit, and the endpoints in full against those stored.

use super::Fields;
use crate::bc6h::tables::MODES;
use crate::bc7::block::tests::Random;
use crate::testing::fresh;

/// Blocks of each mode and partition that a test tries.
const COUNT: usize = 64;

/// The fields of random blocks of every mode and partition, with the block
/// each was read from.
fn blocks(seed: u64) -> impl Iterator<Item = ([u8; 16], Fields)> {
    let mut random = Random(fresh(seed));
    let shapes = MODES.iter().flat_map(|m| {
        let partitions = if m.subsets() == 2 { 32 } else { 1 };
        (0..partitions).map(move |partition| (m, partition))
    });
    shapes.flat_map(move |(m, partition)| {
        let blocks: [_; COUNT] = core::array::from_fn(|_| {
            let mut bits = u128::from(random.next()) << 64 | u128::from(random.next());
            let mode = if m.number < 2 { 3 } else { 31 };
            bits = bits & !mode | u128::from(m.number);
            if m.subsets() == 2 {
                bits = bits & !(31 << 77) | partition << 77;
            }
            let bytes = bits.to_le_bytes();
            let fields = Fields::parse(&bytes).expect("a mode that is not reserved");
            assert_eq!(MODES[fields.row].number, m.number);
            assert_eq!(u128::from(fields.partition), partition);
            (bytes, fields)
        });
        blocks
    })
}

#[test]
fn every_block_is_what_its_fields_pack_to() {
    let mut count = 0;
    for (bytes, fields) in blocks(62) {
        assert_eq!(fields.pack(), bytes, "{fields:?}");
        count += 1;
    }
    assert_eq!(count, COUNT * (10 * 32 + 4));
}

/// Each bit of each mode and partition alone, so that none is lost where two
/// would hide it.
#[test]
fn every_bit_of_every_mode_packs_to_its_place() {
    for m in &MODES {
        let mode_bits = if m.number < 2 { 2 } else { 5 };
        let partitions = if m.subsets() == 2 { 32 } else { 1 };
        for partition in 0..partitions {
            for bit in mode_bits..128 {
                let bits = u128::from(m.number) | partition << 77 | 1 << bit;
                let bytes = bits.to_le_bytes();
                let fields = Fields::parse(&bytes).expect("a mode that is not reserved");
                assert_eq!(fields.pack(), bytes, "mode {} bit {bit}", m.number);
            }
        }
    }
}

#[test]
fn a_field_too_wide_for_its_mode_does_not_fit() {
    for (_, fields) in blocks(63).step_by(COUNT) {
        let m = &MODES[fields.row];
        assert!(fields.fits());
        let mut other = fields;
        other.partition = 1 << m.partition_bits;
        assert!(!other.fits(), "{other:?}");
        for end in 0..4 {
            for channel in 0..3 {
                let mut other = fields;
                let held = end < m.endpoints();
                let width = if held { m.bits(end, channel) } else { 0 };
                // Sixteen bits fill the number that holds them.
                if width < 16 {
                    other.endpoints[end][channel] = 1 << width;
                    assert!(!other.fits(), "{other:?}");
                }
            }
        }
        let anchor = if m.subsets() == 2 {
            crate::bptc::ANCHORS2[usize::from(fields.partition)]
        } else {
            0
        };
        for pixel in 0..16 {
            let short = pixel == 0 || pixel == usize::from(anchor);
            let mut other = fields;
            other.indices[pixel] = 1 << (m.index_bits() - u8::from(short));
            assert!(!other.fits(), "{other:?}");
            other.indices[pixel] -= 1;
            assert!(other.fits(), "{other:?}");
        }
        let mut other = fields;
        other.row = MODES.len();
        assert!(!other.fits());
    }
}

/// Random blocks' differences often take a sum past the endpoints' range,
/// where the decoder wraps it, and such a block is as good as another.
#[test]
fn endpoints_in_full_are_stored_as_they_were() {
    let mut wrapped = 0;
    for (_, fields) in blocks(64) {
        let m = &MODES[fields.row];
        for signed in [false, true] {
            let ends = fields.whole(signed);
            assert_eq!(
                Fields::stored(fields.row, &ends),
                Some(fields.endpoints),
                "signed {signed}: {fields:?}"
            );
            let (least, over) = if signed {
                (-(1 << (m.endpoint_bits - 1)), 1 << (m.endpoint_bits - 1))
            } else {
                (0, 1 << m.endpoint_bits)
            };
            for (end, values) in ends.iter().enumerate() {
                for (channel, &value) in values.iter().enumerate() {
                    assert!((least..over).contains(&value), "{fields:?}");
                    let apart = value - ends[0][channel];
                    let reach = 1 << (m.bits(end, channel) - 1);
                    if m.transformed && end < m.endpoints() && apart.abs() > reach {
                        wrapped += 1;
                    }
                }
            }
        }
    }
    assert!(wrapped > 1000, "{wrapped} endpoints of wrapped sums");
}

#[test]
fn a_difference_reaches_a_step_further_down_than_up() {
    for (row, m) in MODES.iter().enumerate() {
        if !m.transformed {
            continue;
        }
        let base = 1 << (m.endpoint_bits - 2);
        for end in 1..m.endpoints() {
            for channel in 0..3 {
                let reach = 1 << (m.bits(end, channel) - 1);
                let store = |apart: i32| {
                    let mut ends = [[0; 3]; 4];
                    for values in ends.iter_mut().take(m.endpoints()) {
                        *values = [base; 3];
                    }
                    ends[end][channel] += apart;
                    Fields::stored(row, &ends)
                };
                let name = std::format!("mode {} E{end}", m.number);
                assert!(store(-reach).is_some(), "{name}");
                assert!(store(reach - 1).is_some(), "{name}");
                assert_eq!(store(-reach - 1), None, "{name}");
                assert_eq!(store(reach), None, "{name}");
            }
        }
    }
}
