//! A block's fields against the Data Format Specification's tables, bytes
//! made by hand, and each other.

use crate::testing::fresh;
use std::vec::Vec;

use super::{Block, Mode, PBits, PackError};
use crate::bc7::tables::{LAYOUTS, MODES};

/// SplitMix64: the tests' random numbers.
pub(crate) struct Random(pub(crate) u64);

impl Random {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    /// Sixteen random bytes that are a block of `mode`.
    pub(crate) fn block(&mut self, mode: Mode) -> [u8; 16] {
        let bits = u128::from(self.next()) << 64 | u128::from(self.next());
        let mode = 1u128 << mode.number();
        ((bits & !(mode - 1)) | mode).to_le_bytes()
    }
}

/// A block of `mode` with every field random and in range; its anchors'
/// indices may have their top bits set.
pub(crate) fn random_fields(random: &mut Random, mode: Mode) -> Block {
    let mut block = Block::new(mode);
    let mut below = |limit: u32| random.below(u64::from(limit)) as u8;
    block.partition = below(u32::from(mode.partitions()));
    if mode.rotates() {
        block.rotation = below(4);
    }
    block.index_selector = mode.selects_indices() && below(2) == 1;
    let subsets = usize::from(mode.subsets());
    for (ends, p_bits) in block
        .endpoints
        .iter_mut()
        .zip(&mut block.p_bits)
        .take(subsets)
    {
        for end in ends {
            for stored in &mut end[..3] {
                *stored = below(1 << mode.color_bits());
            }
            end[3] = below(1 << mode.alpha_bits());
        }
        *p_bits = match mode.p_bits() {
            PBits::None => [0, 0],
            PBits::Endpoint => [below(2), below(2)],
            PBits::Subset => [below(2); 2],
        };
    }
    for (index, index2) in block.indices.iter_mut().zip(&mut block.indices2) {
        *index = below(1 << mode.index_bits());
        if mode.index_bits2() != 0 {
            *index2 = below(1 << mode.index_bits2());
        }
    }
    block
}

#[test]
fn a_reserved_first_byte_has_no_fields() {
    assert_eq!(Block::parse(&[0; 16]), None);
    assert_eq!(
        Block::parse(&[0, 255, 255, 255, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        None
    );
    assert_eq!(Mode::of(0), None);
    assert_eq!(Mode::new(8), None);
    for number in 0..8 {
        // The mode is the zeros under the lowest one, whatever is above.
        for above in [0, 0xFF] {
            let first = ((1u32 << number) | (above << (number + 1))) as u8;
            assert_eq!(Mode::of(first), Mode::new(number));
        }
    }
}

#[test]
fn bytes_parse_and_pack_to_themselves() {
    let mut random = Random(fresh(1));
    for mode in Mode::ALL {
        for _ in 0..20_000 {
            let bytes = random.block(mode);
            let block = Block::parse(&bytes).expect("the first byte is not 0");
            assert_eq!(block.mode, mode);
            assert_eq!(block.pack(), Ok(bytes), "{block:?}");
        }
    }
}

#[test]
fn fields_pack_and_parse_to_themselves() {
    let mut random = Random(fresh(2));
    for mode in Mode::ALL {
        for _ in 0..20_000 {
            let mut block = random_fields(&mut random, mode);
            block.order_anchors();
            let bytes = block.pack().expect("every field is in range");
            assert_eq!(Block::parse(&bytes), Some(block));
        }
    }
}

/// Every field of mode `mode` as a way to set it in a block, with its
/// first bit, its width, and the error a value too wide for it gives.
type Field = (
    &'static str,
    u8,
    u8,
    fn(&mut Block, usize, u8),
    usize,
    PackError,
);

fn fields(mode: Mode) -> Vec<Field> {
    let (m, at) = (
        &MODES[usize::from(mode.number())],
        &LAYOUTS[usize::from(mode.number())],
    );
    let mut all: Vec<Field> = Vec::new();
    all.push((
        "partition",
        at.partition,
        m.partition_bits,
        |b, _, v| b.partition = v,
        0,
        PackError::Partition(0),
    ));
    all.push((
        "rotation",
        at.rotation,
        m.rotation_bits,
        |b, _, v| b.rotation = v,
        0,
        PackError::Rotation(0),
    ));
    all.push((
        "index selector",
        at.index_selection,
        m.index_selection_bits,
        |b, _, v| b.index_selector = v != 0,
        0,
        PackError::IndexSelector,
    ));
    for endpoint in 0..m.endpoints() {
        let (subset, end) = ((endpoint / 2) as u8, (endpoint % 2) as u8);
        for channel in 0..4 {
            all.push((
                "endpoint",
                at.endpoint(m, channel, endpoint),
                m.channel_bits(channel),
                |b, n, v| b.endpoints[n / 8][n / 4 % 2][n % 4] = v,
                4 * endpoint + channel,
                PackError::Endpoint {
                    subset,
                    end,
                    channel: channel as u8,
                },
            ));
        }
        if m.endpoint_p_bits != 0 {
            all.push((
                "P-bit",
                at.p_bits + endpoint as u8,
                1,
                |b, n, v| b.p_bits[n / 2][n % 2] = v,
                endpoint,
                PackError::PBit { subset, end },
            ));
        }
    }
    if m.shared_p_bits != 0 {
        for subset in 0..m.subsets {
            all.push((
                "shared P-bit",
                at.p_bits + subset,
                1,
                |b, n, v| b.p_bits[n] = [v; 2],
                usize::from(subset),
                PackError::PBit { subset, end: 0 },
            ));
        }
    }
    all
}

#[test]
fn each_field_packs_to_its_own_bits_and_no_others() {
    for mode in Mode::ALL {
        let empty = Block::new(mode);
        let none = u128::from_le_bytes(empty.pack().expect("an empty block packs"));
        assert_eq!(none, 1 << mode.number(), "an empty block is its mode's bit");
        let mut seen = none;
        for (name, first, width, set, which, error) in fields(mode) {
            for value in 0..=255u8 {
                let mut block = empty;
                set(&mut block, which, value);
                if u32::from(value) >> width != 0 {
                    // Too wide for the field, or set in one the mode lacks.
                    if name == "index selector" && value > 1 {
                        continue;
                    }
                    let found = block.pack().expect_err("the value does not fit");
                    let same = match (found, error) {
                        (PackError::Partition(v), PackError::Partition(_))
                        | (PackError::Rotation(v), PackError::Rotation(_)) => v == value,
                        (found, error) => found == error,
                    };
                    assert!(same, "mode {mode:?} {name} {which}: {found:?}");
                    continue;
                }
                let bits = u128::from_le_bytes(block.pack().expect("the value fits"));
                assert_eq!(
                    bits,
                    none | u128::from(value) << first,
                    "mode {mode:?} {name} {which} = {value}"
                );
                assert_eq!(Block::parse(&bits.to_le_bytes()), Some(block));
                seen |= bits;
            }
        }
        // The indices, a pixel at a time: an anchor's is a bit short, and
        // each begins where the one before ended.
        let m = &MODES[usize::from(mode.number())];
        let first = LAYOUTS[usize::from(mode.number())].indices;
        for partition in 0..mode.partitions() {
            let mut at = first;
            for set in 0..2 {
                let bits = if set == 0 {
                    m.index_bits
                } else {
                    m.index_bits2
                };
                for pixel in 0..16 {
                    let mut block = empty;
                    block.partition = partition;
                    let base = u128::from_le_bytes(block.pack().expect("a partition packs"));
                    let width = bits.saturating_sub(u8::from(block.is_anchor(pixel)));
                    for value in 0..=16u8 {
                        let mut block = block;
                        if set == 0 {
                            block.indices[pixel] = value;
                        } else {
                            block.indices2[pixel] = value;
                        }
                        if value >> width != 0 {
                            let error = if set == 0 {
                                PackError::Index { pixel: pixel as u8 }
                            } else {
                                PackError::Index2 { pixel: pixel as u8 }
                            };
                            assert_eq!(block.pack(), Err(error), "mode {mode:?}");
                            continue;
                        }
                        let bits = u128::from_le_bytes(block.pack().expect("the index fits"));
                        // A set the mode lacks is of no width, at the block's end.
                        let field = u128::from(value).checked_shl(u32::from(at)).unwrap_or(0);
                        assert_eq!(bits, base | field, "mode {mode:?} pixel {pixel}");
                        assert_eq!(Block::parse(&bits.to_le_bytes()), Some(block));
                        seen |= bits & !base;
                    }
                    at += width;
                }
            }
            assert_eq!(at, 128, "mode {mode:?} partition {partition}");
        }
        // All but the zeros under the mode's bit, which are the mode's too.
        assert_eq!(
            seen | (none - 1),
            !0,
            "mode {mode:?}: every bit of a block is in a field"
        );
    }
}

#[test]
fn a_field_of_a_subset_the_mode_lacks_is_refused() {
    for mode in Mode::ALL {
        for subset in usize::from(mode.subsets())..3 {
            for end in 0..2 {
                for channel in 0..4 {
                    let mut block = Block::new(mode);
                    block.endpoints[subset][end][channel] = 1;
                    let error = PackError::Endpoint {
                        subset: subset as u8,
                        end: end as u8,
                        channel: channel as u8,
                    };
                    assert_eq!(block.pack(), Err(error));
                }
                let mut block = Block::new(mode);
                block.p_bits[subset][end] = 1;
                let error = PackError::PBit {
                    subset: subset as u8,
                    end: end as u8,
                };
                assert_eq!(block.pack(), Err(error));
            }
        }
        if mode.p_bits() == PBits::Subset {
            // A shared bit is one bit: its two ends agree.
            let mut block = Block::new(mode);
            block.p_bits[1] = [1, 0];
            assert_eq!(block.pack(), Err(PackError::PBit { subset: 1, end: 1 }));
            block.p_bits[1] = [0, 1];
            assert_eq!(block.pack(), Err(PackError::PBit { subset: 1, end: 1 }));
        }
        if mode.p_bits() == PBits::None {
            let mut block = Block::new(mode);
            block.p_bits[0] = [0, 1];
            assert_eq!(block.pack(), Err(PackError::PBit { subset: 0, end: 1 }));
        }
    }
}

#[test]
fn the_endpoints_bits_are_where_the_data_format_specification_has_them() {
    let mut random = Random(fresh(3));
    for mode in Mode::ALL {
        let sources = &SOURCES[usize::from(mode.number())];
        for _ in 0..2_000 {
            let bytes = random.block(mode);
            let bits = u128::from_le_bytes(bytes);
            let block = Block::parse(&bytes).expect("the first byte is not 0");
            let ends = 2 * usize::from(mode.subsets());
            for (endpoint, sources) in sources.iter().enumerate().take(ends) {
                let widened = block.endpoint(endpoint / 2, endpoint % 2);
                for (widened, sources) in widened.iter().zip(sources) {
                    for (bit, &from) in sources.iter().enumerate() {
                        let expected = from == 255 || (bits >> from) & 1 == 1;
                        let found = (widened >> bit) & 1 == 1;
                        assert_eq!(found, expected, "mode {mode:?} endpoint {endpoint}");
                    }
                }
            }
        }
    }
}

#[test]
fn ordering_anchors_changes_no_pixel() {
    let mut random = Random(fresh(4));
    for mode in Mode::ALL {
        let mut turned = 0;
        for _ in 0..5_000 {
            let block = random_fields(&mut random, mode);
            let mut ordered = block;
            ordered.order_anchors();
            assert_eq!(ordered.decode(), block.decode(), "{block:?}");
            assert!(ordered.pack().is_ok(), "{ordered:?}");
            turned += u32::from(ordered != block);
            let mut again = ordered;
            again.order_anchors();
            assert_eq!(again, ordered);
        }
        assert!(turned > 1_000, "mode {mode:?} turned {turned}");
    }
}

/// The specification's interpolation, written out again.
fn mix(low: u32, high: u32, weight: u32) -> u8 {
    (((64 - weight) * low + weight * high + 32) >> 6) as u8
}

/// Sets `width` bits of `bits` from bit `first`.
fn set(bits: &mut u128, first: u32, width: u32, value: u128) {
    assert_eq!(value >> width, 0, "the value fits the field");
    *bits |= value << first;
}

// The three tests below build blocks bit by bit from the Data Format
// Specification's table 124, with the positions written out as numbers,
// and work out the pixels from its text. They share nothing with the
// parser but the specification.

#[test]
fn a_mode_6_block_made_by_hand_decodes_as_worked_out() {
    let mut bits = 0u128;
    set(&mut bits, 6, 1, 1);
    // R0, R1, G0, G1, B0, B1, A0, A1: seven bits each from bit 7.
    let stored = [3u32, 120, 127, 0, 64, 65, 0, 127];
    for (n, &value) in stored.iter().enumerate() {
        set(&mut bits, 7 + 7 * n as u32, 7, u128::from(value));
    }
    // The P-bits of the two endpoints: bits 63 and 64.
    set(&mut bits, 63, 1, 0);
    set(&mut bits, 64, 1, 1);
    // Pixel 0's index in three bits from bit 65, then four bits a pixel.
    let indices = [5u32, 0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    set(&mut bits, 65, 3, u128::from(indices[0]));
    for pixel in 1..16 {
        set(
            &mut bits,
            64 + 4 * pixel,
            4,
            u128::from(indices[pixel as usize]),
        );
    }
    let weights = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
    let block = Block::parse(&bits.to_le_bytes()).expect("mode 6");
    let found = block.decode();
    for pixel in 0..16 {
        let w = weights[indices[pixel] as usize];
        let expected: [u8; 4] = core::array::from_fn(|channel| {
            // Seven bits over the endpoint's P-bit.
            let low = stored[2 * channel] << 1;
            let high = stored[2 * channel + 1] << 1 | 1;
            mix(low, high, w)
        });
        assert_eq!(found[pixel], expected, "pixel {pixel}");
    }
}

#[test]
fn a_mode_1_block_made_by_hand_decodes_as_worked_out() {
    let mut bits = 0u128;
    set(&mut bits, 1, 1, 1);
    // Partition 13 from bit 2: its top two rows are subset 0 and its
    // bottom two subset 1, and subset 1's anchor is pixel 15.
    set(&mut bits, 2, 6, 13);
    // Six bits each from bit 8: red's four endpoints, then green's, then
    // blue's.
    let stored = [[1u32, 62, 33, 20], [63, 0, 5, 50], [10, 11, 60, 2]];
    for (channel, ends) in stored.iter().enumerate() {
        for (endpoint, &value) in ends.iter().enumerate() {
            set(
                &mut bits,
                8 + 6 * (4 * channel + endpoint) as u32,
                6,
                u128::from(value),
            );
        }
    }
    // A P-bit a subset: bits 80 and 81.
    let p = [1u32, 0];
    set(&mut bits, 80, 1, 1);
    set(&mut bits, 81, 1, 0);
    // Three bits a pixel from bit 82, less one for pixel 0 and one for
    // pixel 15.
    let indices = [3u32, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 2];
    let mut at = 82;
    for (pixel, &index) in indices.iter().enumerate() {
        let width = if pixel == 0 || pixel == 15 { 2 } else { 3 };
        set(&mut bits, at, width, u128::from(index));
        at += width;
    }
    assert_eq!(at, 128);
    let weights = [0, 9, 18, 27, 37, 46, 55, 64];
    let found = Block::parse(&bits.to_le_bytes()).expect("mode 1").decode();
    for pixel in 0..16 {
        let subset = pixel / 8;
        let w = weights[indices[pixel] as usize];
        let mut expected = [0, 0, 0, 255];
        for channel in 0..3 {
            // Six bits over the subset's P-bit, and the top bit again
            // under that.
            let widen = |stored: u32| stored << 2 | p[subset] << 1 | stored >> 5;
            let low = widen(stored[channel][2 * subset]);
            let high = widen(stored[channel][2 * subset + 1]);
            expected[channel] = mix(low, high, w);
        }
        assert_eq!(found[pixel], expected, "pixel {pixel}");
    }
}

#[test]
fn a_mode_4_block_made_by_hand_decodes_as_worked_out() {
    for rotation in 0..4u32 {
        for selector in 0..2u32 {
            let mut bits = 0u128;
            set(&mut bits, 4, 1, 1);
            set(&mut bits, 5, 2, u128::from(rotation));
            set(&mut bits, 7, 1, u128::from(selector));
            // R0, R1, G0, G1, B0, B1 in five bits each from bit 8, then
            // A0 and A1 in six each from bit 38.
            let color = [[31u32, 2], [7, 19], [0, 30]];
            let alpha = [5u32, 60];
            for (channel, ends) in color.iter().enumerate() {
                for (end, &value) in ends.iter().enumerate() {
                    set(
                        &mut bits,
                        8 + 5 * (2 * channel + end) as u32,
                        5,
                        u128::from(value),
                    );
                }
            }
            set(&mut bits, 38, 6, u128::from(alpha[0]));
            set(&mut bits, 44, 6, u128::from(alpha[1]));
            // Two-bit indices from bit 50 and three-bit from bit 81, each
            // a bit short for pixel 0.
            let two = [1u32, 3, 2, 1, 0, 0, 1, 2, 3, 3, 2, 1, 0, 2, 1, 3];
            let three = [2u32, 7, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6];
            let (mut at, mut at2) = (50, 81);
            for pixel in 0..16 {
                let short = u32::from(pixel == 0);
                set(&mut bits, at, 2 - short, u128::from(two[pixel]));
                set(&mut bits, at2, 3 - short, u128::from(three[pixel]));
                at += 2 - short;
                at2 += 3 - short;
            }
            assert_eq!((at, at2), (81, 128));
            let weights2 = [0, 21, 43, 64];
            let weights3 = [0, 9, 18, 27, 37, 46, 55, 64];
            let found = Block::parse(&bits.to_le_bytes()).expect("mode 4").decode();
            for pixel in 0..16 {
                // The secondary indices take the colours where the
                // selector is set, and the alpha where it is clear.
                let (wc, wa) = if selector == 1 {
                    (
                        weights3[three[pixel] as usize],
                        weights2[two[pixel] as usize],
                    )
                } else {
                    (
                        weights2[two[pixel] as usize],
                        weights3[three[pixel] as usize],
                    )
                };
                let mut expected = [0u8; 4];
                for channel in 0..3 {
                    let widen = |stored: u32| stored << 3 | stored >> 2;
                    expected[channel] = mix(widen(color[channel][0]), widen(color[channel][1]), wc);
                }
                let widen = |stored: u32| stored << 2 | stored >> 4;
                expected[3] = mix(widen(alpha[0]), widen(alpha[1]), wa);
                if rotation != 0 {
                    expected.swap(3, rotation as usize - 1);
                }
                assert_eq!(
                    found[pixel], expected,
                    "rotation {rotation} selector {selector} pixel {pixel}"
                );
            }
        }
    }
}

/// The Data Format Specification's tables 125 and 126, as
/// `[mode][endpoint][channel][bit]`: the bit of the block that each bit of
/// each widened endpoint is, the least significant first, and 255 for a bit
/// that is always set.
const SOURCES: [[[[u8; 8]; 4]; 6]; 8] = [
    [
        [
            [6, 7, 8, 77, 5, 6, 7, 8],
            [30, 31, 32, 77, 29, 30, 31, 32],
            [54, 55, 56, 77, 53, 54, 55, 56],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [10, 11, 12, 78, 9, 10, 11, 12],
            [34, 35, 36, 78, 33, 34, 35, 36],
            [58, 59, 60, 78, 57, 58, 59, 60],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [14, 15, 16, 79, 13, 14, 15, 16],
            [38, 39, 40, 79, 37, 38, 39, 40],
            [62, 63, 64, 79, 61, 62, 63, 64],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [18, 19, 20, 80, 17, 18, 19, 20],
            [42, 43, 44, 80, 41, 42, 43, 44],
            [66, 67, 68, 80, 65, 66, 67, 68],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [22, 23, 24, 81, 21, 22, 23, 24],
            [46, 47, 48, 81, 45, 46, 47, 48],
            [70, 71, 72, 81, 69, 70, 71, 72],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [26, 27, 28, 82, 25, 26, 27, 28],
            [50, 51, 52, 82, 49, 50, 51, 52],
            [74, 75, 76, 82, 73, 74, 75, 76],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [13, 80, 8, 9, 10, 11, 12, 13],
            [37, 80, 32, 33, 34, 35, 36, 37],
            [61, 80, 56, 57, 58, 59, 60, 61],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [19, 80, 14, 15, 16, 17, 18, 19],
            [43, 80, 38, 39, 40, 41, 42, 43],
            [67, 80, 62, 63, 64, 65, 66, 67],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [25, 81, 20, 21, 22, 23, 24, 25],
            [49, 81, 44, 45, 46, 47, 48, 49],
            [73, 81, 68, 69, 70, 71, 72, 73],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [31, 81, 26, 27, 28, 29, 30, 31],
            [55, 81, 50, 51, 52, 53, 54, 55],
            [79, 81, 74, 75, 76, 77, 78, 79],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [[0; 8]; 4],
        [[0; 8]; 4],
    ],
    [
        [
            [11, 12, 13, 9, 10, 11, 12, 13],
            [41, 42, 43, 39, 40, 41, 42, 43],
            [71, 72, 73, 69, 70, 71, 72, 73],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [16, 17, 18, 14, 15, 16, 17, 18],
            [46, 47, 48, 44, 45, 46, 47, 48],
            [76, 77, 78, 74, 75, 76, 77, 78],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [21, 22, 23, 19, 20, 21, 22, 23],
            [51, 52, 53, 49, 50, 51, 52, 53],
            [81, 82, 83, 79, 80, 81, 82, 83],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [26, 27, 28, 24, 25, 26, 27, 28],
            [56, 57, 58, 54, 55, 56, 57, 58],
            [86, 87, 88, 84, 85, 86, 87, 88],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [31, 32, 33, 29, 30, 31, 32, 33],
            [61, 62, 63, 59, 60, 61, 62, 63],
            [91, 92, 93, 89, 90, 91, 92, 93],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [36, 37, 38, 34, 35, 36, 37, 38],
            [66, 67, 68, 64, 65, 66, 67, 68],
            [96, 97, 98, 94, 95, 96, 97, 98],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [94, 10, 11, 12, 13, 14, 15, 16],
            [94, 38, 39, 40, 41, 42, 43, 44],
            [94, 66, 67, 68, 69, 70, 71, 72],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [95, 17, 18, 19, 20, 21, 22, 23],
            [95, 45, 46, 47, 48, 49, 50, 51],
            [95, 73, 74, 75, 76, 77, 78, 79],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [96, 24, 25, 26, 27, 28, 29, 30],
            [96, 52, 53, 54, 55, 56, 57, 58],
            [96, 80, 81, 82, 83, 84, 85, 86],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [97, 31, 32, 33, 34, 35, 36, 37],
            [97, 59, 60, 61, 62, 63, 64, 65],
            [97, 87, 88, 89, 90, 91, 92, 93],
            [255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [[0; 8]; 4],
        [[0; 8]; 4],
    ],
    [
        [
            [10, 11, 12, 8, 9, 10, 11, 12],
            [20, 21, 22, 18, 19, 20, 21, 22],
            [30, 31, 32, 28, 29, 30, 31, 32],
            [42, 43, 38, 39, 40, 41, 42, 43],
        ],
        [
            [15, 16, 17, 13, 14, 15, 16, 17],
            [25, 26, 27, 23, 24, 25, 26, 27],
            [35, 36, 37, 33, 34, 35, 36, 37],
            [48, 49, 44, 45, 46, 47, 48, 49],
        ],
        [[0; 8]; 4],
        [[0; 8]; 4],
        [[0; 8]; 4],
        [[0; 8]; 4],
    ],
    [
        [
            [14, 8, 9, 10, 11, 12, 13, 14],
            [28, 22, 23, 24, 25, 26, 27, 28],
            [42, 36, 37, 38, 39, 40, 41, 42],
            [50, 51, 52, 53, 54, 55, 56, 57],
        ],
        [
            [21, 15, 16, 17, 18, 19, 20, 21],
            [35, 29, 30, 31, 32, 33, 34, 35],
            [49, 43, 44, 45, 46, 47, 48, 49],
            [58, 59, 60, 61, 62, 63, 64, 65],
        ],
        [[0; 8]; 4],
        [[0; 8]; 4],
        [[0; 8]; 4],
        [[0; 8]; 4],
    ],
    [
        [
            [63, 7, 8, 9, 10, 11, 12, 13],
            [63, 21, 22, 23, 24, 25, 26, 27],
            [63, 35, 36, 37, 38, 39, 40, 41],
            [63, 49, 50, 51, 52, 53, 54, 55],
        ],
        [
            [64, 14, 15, 16, 17, 18, 19, 20],
            [64, 28, 29, 30, 31, 32, 33, 34],
            [64, 42, 43, 44, 45, 46, 47, 48],
            [64, 56, 57, 58, 59, 60, 61, 62],
        ],
        [[0; 8]; 4],
        [[0; 8]; 4],
        [[0; 8]; 4],
        [[0; 8]; 4],
    ],
    [
        [
            [17, 18, 94, 14, 15, 16, 17, 18],
            [37, 38, 94, 34, 35, 36, 37, 38],
            [57, 58, 94, 54, 55, 56, 57, 58],
            [77, 78, 94, 74, 75, 76, 77, 78],
        ],
        [
            [22, 23, 95, 19, 20, 21, 22, 23],
            [42, 43, 95, 39, 40, 41, 42, 43],
            [62, 63, 95, 59, 60, 61, 62, 63],
            [82, 83, 95, 79, 80, 81, 82, 83],
        ],
        [
            [27, 28, 96, 24, 25, 26, 27, 28],
            [47, 48, 96, 44, 45, 46, 47, 48],
            [67, 68, 96, 64, 65, 66, 67, 68],
            [87, 88, 96, 84, 85, 86, 87, 88],
        ],
        [
            [32, 33, 97, 29, 30, 31, 32, 33],
            [52, 53, 97, 49, 50, 51, 52, 53],
            [72, 73, 97, 69, 70, 71, 72, 73],
            [92, 93, 97, 89, 90, 91, 92, 93],
        ],
        [[0; 8]; 4],
        [[0; 8]; 4],
    ],
];

#[test]
fn the_anchor_mask_is_each_pixel_that_is_its_subsets_anchor() {
    for mode in Mode::ALL {
        for partition in 0..mode.partitions() {
            let block = Block {
                partition,
                ..Block::new(mode)
            };
            for pixel in 0..16 {
                assert_eq!(
                    block.anchor_mask() >> pixel & 1 != 0,
                    block.is_anchor(pixel),
                    "{mode:?} {partition} {pixel}"
                );
            }
        }
    }
}

#[test]
fn a_valid_blocks_bytes_are_its_packing() {
    // Every field at its least, its greatest and between, in every mode.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as u8
    };
    for mode in Mode::ALL {
        for round in 0..400 {
            let mut bytes = [0u8; 16];
            for byte in &mut bytes {
                *byte = next();
            }
            // A block parsed from any bytes of the mode is valid; one with
            // its anchors ordered too.
            let low = ((2u16 << mode.number()) - 1) as u8;
            bytes[0] = (bytes[0] & !low) | 1 << mode.number();
            let Some(mut block) = Block::parse(&bytes) else {
                continue;
            };
            assert_eq!(block.bytes(), bytes, "{mode:?} round {round}");
            block.order_anchors();
            assert_eq!(Ok(block.bytes()), block.pack(), "{mode:?} round {round}");
        }
    }
}
