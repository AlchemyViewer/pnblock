//! The tables against what they were transcribed from and against the
//! Data Format Specification's other tables.

use super::{LAYOUTS, MODES};
use crate::bptc::{
    ANCHORS2, ANCHORS3A, ANCHORS3B, PARTITIONS2, PARTITIONS3, WEIGHTS2, WEIGHTS3, WEIGHTS4,
    anchors, partition, weights,
};

/// FNV-1a, 64 bits.
fn digest(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xCBF2_9CE4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
    })
}

#[test]
fn the_tables_are_as_transcribed() {
    let modes = MODES.iter().flat_map(|m| {
        [
            m.subsets,
            m.partition_bits,
            m.rotation_bits,
            m.index_selection_bits,
            m.color_bits,
            m.alpha_bits,
            m.endpoint_p_bits,
            m.shared_p_bits,
            m.index_bits,
            m.index_bits2,
        ]
    });
    assert_eq!(digest(modes), MODES_DIGEST);
    assert_eq!(
        digest(PARTITIONS2.iter().flatten().copied()),
        PARTITIONS2_DIGEST
    );
    assert_eq!(
        digest(PARTITIONS3.iter().flatten().copied()),
        PARTITIONS3_DIGEST
    );
    let all = ANCHORS2.iter().chain(&ANCHORS3A).chain(&ANCHORS3B);
    assert_eq!(digest(all.copied()), ANCHORS_DIGEST);
    let all = WEIGHTS2.iter().chain(&WEIGHTS3).chain(&WEIGHTS4);
    assert_eq!(digest(all.copied()), WEIGHTS_DIGEST);
}

/// The first and last bits of a field of mode `number` by this crate's
/// layout, for a cell of the specification's table.
fn field(number: usize, name: &str, which: usize) -> (u8, u8) {
    let (m, at) = (&MODES[number], &LAYOUTS[number]);
    let channel = |channel| {
        let first = at.endpoint(m, channel, which);
        (first, m.channel_bits(channel))
    };
    let (first, width) = match name {
        "M" => (0, number as u8 + 1),
        "PB" => (at.partition, m.partition_bits),
        "RB" => (at.rotation, m.rotation_bits),
        "ISB" => (at.index_selection, m.index_selection_bits),
        "R" => channel(0),
        "G" => channel(1),
        "B" => channel(2),
        "A" => channel(3),
        "EPB" => (at.p_bits + which as u8, m.endpoint_p_bits),
        "SPB" => (at.p_bits + which as u8, m.shared_p_bits),
        "IB" => (at.indices, m.index_field()),
        "IB2" => (at.indices2, 16 * m.index_bits2 - m.subsets),
        _ => panic!("{name} is no field"),
    };
    assert_ne!(width, 0, "mode {number} has no {name}");
    (first, first + width - 1)
}

#[test]
fn every_field_is_where_the_data_format_specification_has_it() {
    let mut bits = [0u32; 8];
    for &(number, name, which, first, last) in LAYOUT {
        assert_eq!(
            field(number, name, which),
            (first, last),
            "mode {number} {name} {which}"
        );
        bits[number] += u32::from(last - first) + 1;
    }
    // The table's cells are all of a block, so no field is left unchecked.
    assert_eq!(bits, [128; 8]);
}

#[test]
fn every_mode_fills_the_block() {
    for (number, at) in LAYOUTS.iter().enumerate() {
        assert_eq!(at.end, 128, "mode {number}");
    }
}

#[test]
fn the_weights_are_the_specifications_formulas_and_mirror_each_other() {
    // "These weights may also be calculated as follows", after its table
    // 132.
    for index in 0..4u8 {
        assert_eq!(WEIGHTS2[usize::from(index)], index * 21 + (index >> 1));
    }
    for index in 0..8u8 {
        assert_eq!(WEIGHTS3[usize::from(index)], index * 9 + (index >> 2));
    }
    for index in 0..16u8 {
        let weight = (index << 2) + (index >> 2) + ((index >> 1) & 1);
        assert_eq!(WEIGHTS4[usize::from(index)], weight);
    }
    // The fast decoder and the ordering of anchors both lean on this.
    for bits in 2..=4 {
        let weights = weights(bits);
        assert_eq!(weights.len(), 1 << bits);
        for (index, &weight) in weights.iter().enumerate() {
            assert_eq!(weights[weights.len() - 1 - index], 64 - weight);
        }
    }
}

#[test]
fn every_subset_has_pixels_and_its_anchor_among_them() {
    for subsets in 1..=3u8 {
        for number in 0..64 {
            let subset = partition(subsets, number);
            let anchors = anchors(subsets, number);
            assert_eq!(subset[0], 0, "the first pixel is in the first subset");
            assert_eq!(anchors[0], 0);
            for s in 0..subsets {
                assert!(subset.contains(&s), "{subsets} subsets, partition {number}");
                let anchor = usize::from(anchors[usize::from(s)]);
                assert_eq!(subset[anchor], s, "{subsets} subsets, partition {number}");
            }
            assert!(subset.iter().all(|&s| s < subsets));
        }
    }
}

#[test]
fn the_partitions_differ() {
    for table in [&PARTITIONS2, &PARTITIONS3] {
        for (number, one) in table.iter().enumerate() {
            assert!(!table[..number].contains(one), "partition {number}");
        }
    }
}

// Digests of the tables as the script that transcribed them read them from
// the ARB extension's text: FNV-1a over each table's entries, a byte each.
const MODES_DIGEST: u64 = 0x95B1_33B4_ED74_ACE3;
const PARTITIONS2_DIGEST: u64 = 0x2727_FB54_E811_A0A9;
const PARTITIONS3_DIGEST: u64 = 0x2B0C_F934_53FD_AF67;
const ANCHORS_DIGEST: u64 = 0x3055_1589_F724_FCD4;
const WEIGHTS_DIGEST: u64 = 0x930C_0B23_E290_D501;

/// The cells of the Data Format Specification's table 124: a mode, a field,
/// which of several (an endpoint or a P-bit), and its first and last bits.
const LAYOUT: &[(usize, &str, usize, u8, u8)] = &[
    (0, "M", 0, 0, 0),
    (0, "PB", 0, 1, 4),
    (0, "R", 0, 5, 8),
    (0, "R", 1, 9, 12),
    (0, "R", 2, 13, 16),
    (0, "R", 3, 17, 20),
    (0, "R", 4, 21, 24),
    (0, "R", 5, 25, 28),
    (0, "G", 0, 29, 32),
    (0, "G", 1, 33, 36),
    (0, "G", 2, 37, 40),
    (0, "G", 3, 41, 44),
    (0, "G", 4, 45, 48),
    (0, "G", 5, 49, 52),
    (0, "B", 0, 53, 56),
    (0, "B", 1, 57, 60),
    (0, "B", 2, 61, 64),
    (0, "B", 3, 65, 68),
    (0, "B", 4, 69, 72),
    (0, "B", 5, 73, 76),
    (0, "EPB", 0, 77, 77),
    (0, "EPB", 1, 78, 78),
    (0, "EPB", 2, 79, 79),
    (0, "EPB", 3, 80, 80),
    (0, "EPB", 4, 81, 81),
    (0, "EPB", 5, 82, 82),
    (0, "IB", 0, 83, 127),
    (1, "M", 0, 0, 1),
    (1, "PB", 0, 2, 7),
    (1, "R", 0, 8, 13),
    (1, "R", 1, 14, 19),
    (1, "R", 2, 20, 25),
    (1, "R", 3, 26, 31),
    (1, "G", 0, 32, 37),
    (1, "G", 1, 38, 43),
    (1, "G", 2, 44, 49),
    (1, "G", 3, 50, 55),
    (1, "B", 0, 56, 61),
    (1, "B", 1, 62, 67),
    (1, "B", 2, 68, 73),
    (1, "B", 3, 74, 79),
    (1, "SPB", 0, 80, 80),
    (1, "SPB", 1, 81, 81),
    (1, "IB", 0, 82, 127),
    (2, "M", 0, 0, 2),
    (2, "PB", 0, 3, 8),
    (2, "R", 0, 9, 13),
    (2, "R", 1, 14, 18),
    (2, "R", 2, 19, 23),
    (2, "R", 3, 24, 28),
    (2, "R", 4, 29, 33),
    (2, "R", 5, 34, 38),
    (2, "G", 0, 39, 43),
    (2, "G", 1, 44, 48),
    (2, "G", 2, 49, 53),
    (2, "G", 3, 54, 58),
    (2, "G", 4, 59, 63),
    (2, "G", 5, 64, 68),
    (2, "B", 0, 69, 73),
    (2, "B", 1, 74, 78),
    (2, "B", 2, 79, 83),
    (2, "B", 3, 84, 88),
    (2, "B", 4, 89, 93),
    (2, "B", 5, 94, 98),
    (2, "IB", 0, 99, 127),
    (3, "M", 0, 0, 3),
    (3, "PB", 0, 4, 9),
    (3, "R", 0, 10, 16),
    (3, "R", 1, 17, 23),
    (3, "R", 2, 24, 30),
    (3, "R", 3, 31, 37),
    (3, "G", 0, 38, 44),
    (3, "G", 1, 45, 51),
    (3, "G", 2, 52, 58),
    (3, "G", 3, 59, 65),
    (3, "B", 0, 66, 72),
    (3, "B", 1, 73, 79),
    (3, "B", 2, 80, 86),
    (3, "B", 3, 87, 93),
    (3, "EPB", 0, 94, 94),
    (3, "EPB", 1, 95, 95),
    (3, "EPB", 2, 96, 96),
    (3, "EPB", 3, 97, 97),
    (3, "IB", 0, 98, 127),
    (4, "M", 0, 0, 4),
    (4, "RB", 0, 5, 6),
    (4, "ISB", 0, 7, 7),
    (4, "R", 0, 8, 12),
    (4, "R", 1, 13, 17),
    (4, "G", 0, 18, 22),
    (4, "G", 1, 23, 27),
    (4, "B", 0, 28, 32),
    (4, "B", 1, 33, 37),
    (4, "A", 0, 38, 43),
    (4, "A", 1, 44, 49),
    (4, "IB", 0, 50, 80),
    (4, "IB2", 0, 81, 127),
    (5, "M", 0, 0, 5),
    (5, "RB", 0, 6, 7),
    (5, "R", 0, 8, 14),
    (5, "R", 1, 15, 21),
    (5, "G", 0, 22, 28),
    (5, "G", 1, 29, 35),
    (5, "B", 0, 36, 42),
    (5, "B", 1, 43, 49),
    (5, "A", 0, 50, 57),
    (5, "A", 1, 58, 65),
    (5, "IB", 0, 66, 96),
    (5, "IB2", 0, 97, 127),
    (6, "M", 0, 0, 6),
    (6, "R", 0, 7, 13),
    (6, "R", 1, 14, 20),
    (6, "G", 0, 21, 27),
    (6, "G", 1, 28, 34),
    (6, "B", 0, 35, 41),
    (6, "B", 1, 42, 48),
    (6, "A", 0, 49, 55),
    (6, "A", 1, 56, 62),
    (6, "EPB", 0, 63, 63),
    (6, "EPB", 1, 64, 64),
    (6, "IB", 0, 65, 127),
    (7, "M", 0, 0, 7),
    (7, "PB", 0, 8, 13),
    (7, "R", 0, 14, 18),
    (7, "R", 1, 19, 23),
    (7, "R", 2, 24, 28),
    (7, "R", 3, 29, 33),
    (7, "G", 0, 34, 38),
    (7, "G", 1, 39, 43),
    (7, "G", 2, 44, 48),
    (7, "G", 3, 49, 53),
    (7, "B", 0, 54, 58),
    (7, "B", 1, 59, 63),
    (7, "B", 2, 64, 68),
    (7, "B", 3, 69, 73),
    (7, "A", 0, 74, 78),
    (7, "A", 1, 79, 83),
    (7, "A", 2, 84, 88),
    (7, "A", 3, 89, 93),
    (7, "EPB", 0, 94, 94),
    (7, "EPB", 1, 95, 95),
    (7, "EPB", 2, 96, 96),
    (7, "EPB", 3, 97, 97),
    (7, "IB", 0, 98, 127),
];
