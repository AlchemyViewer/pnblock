//! A block's fields through the crate's own interface: any bytes parse and
//! pack to themselves, any fields in range pack and parse to themselves,
//! and no fields at all make the packer or the decoder panic.

use pnblock::bc7::{Block, Mode, PBits};
use pnblock::{Decoder, Format, PixelFormat, PixelsMut};
use proptest::prelude::*;

/// Sixteen bytes that are a block of a mode drawn evenly from the eight.
fn blocks() -> impl Strategy<Value = [u8; 16]> {
    (any::<[u8; 16]>(), 0..8u32).prop_map(|(mut bytes, mode)| {
        bytes[0] = (bytes[0] | 1) << mode;
        bytes
    })
}

/// A block with any byte at all in every field.
fn any_fields() -> impl Strategy<Value = Block> {
    (
        0..8u8,
        any::<(u8, u8, bool)>(),
        any::<[[[u8; 4]; 2]; 3]>(),
        any::<[[u8; 2]; 3]>(),
        any::<[u8; 16]>(),
        any::<[u8; 16]>(),
    )
        .prop_map(
            |(
                mode,
                (partition, rotation, index_selector),
                endpoints,
                p_bits,
                indices,
                indices2,
            )| {
                let mut block = Block::new(Mode::new(mode).expect("a mode's number"));
                block.partition = partition;
                block.rotation = rotation;
                block.index_selector = index_selector;
                block.endpoints = endpoints;
                block.p_bits = p_bits;
                block.indices = indices;
                block.indices2 = indices2;
                block
            },
        )
}

/// `block` with every field cut to what its mode stores, and the fields
/// its mode lacks cleared. Its anchors' indices may have their top bits
/// set.
fn cut(mut block: Block) -> Block {
    let mode = block.mode;
    block.partition %= mode.partitions();
    block.rotation = if mode.rotates() {
        block.rotation % 4
    } else {
        0
    };
    block.index_selector &= mode.selects_indices();
    for subset in 0..3 {
        let held = subset < usize::from(mode.subsets());
        for end in 0..2 {
            for (channel, value) in block.endpoints[subset][end].iter_mut().enumerate() {
                let bits = if !held {
                    0
                } else if channel < 3 {
                    mode.color_bits()
                } else {
                    mode.alpha_bits()
                };
                *value = (u16::from(*value) & ((1 << bits) - 1)) as u8;
            }
            block.p_bits[subset][end] = match mode.p_bits() {
                _ if !held => 0,
                PBits::None => 0,
                PBits::Endpoint => block.p_bits[subset][end] & 1,
                PBits::Subset => block.p_bits[subset][0] & 1,
            };
        }
    }
    for pixel in 0..16 {
        block.indices[pixel] &= (1 << mode.index_bits()) - 1;
        block.indices2[pixel] &= (1 << mode.index_bits2()) - 1;
    }
    block
}

/// The block `bytes` as the reference decoder and the fast one give it.
fn decoded(bytes: &[u8; 16]) -> [[u8; 4]; 16] {
    let mut pixels = [[0u8; 64]; 2];
    for (out, decoder) in pixels
        .iter_mut()
        .zip([Decoder::reference(), Decoder::new()])
    {
        let out = PixelsMut::new(out, 4, 4, 16, PixelFormat::Rgba8);
        decoder
            .decode(Format::Bc7, bytes, out)
            .expect("one block is four pixels by four");
    }
    assert_eq!(
        pixels[0], pixels[1],
        "the fast decoder against the reference"
    );
    let (texels, _) = pixels[0].as_chunks::<4>();
    texels.try_into().expect("sixteen pixels")
}

proptest! {
    #[test]
    fn bytes_parse_and_pack_to_themselves(bytes in blocks()) {
        let block = Block::parse(&bytes).expect("the first byte is not 0");
        prop_assert_eq!(Mode::of(bytes[0]), Some(block.mode));
        // A parsed block is one whose fields are in range, with nothing
        // set that its mode lacks.
        prop_assert_eq!(cut(block), block);
        prop_assert_eq!(block.pack(), Ok(bytes));
        prop_assert_eq!(block.decode(), decoded(&bytes));
        // Its anchors' indices are short by the bit that would turn them.
        let mut ordered = block;
        ordered.order_anchors();
        prop_assert_eq!(ordered, block);
    }

    #[test]
    fn a_reserved_first_byte_has_no_fields_and_decodes_to_zeros(mut bytes in any::<[u8; 16]>()) {
        bytes[0] = 0;
        prop_assert_eq!(Block::parse(&bytes), None);
        prop_assert_eq!(decoded(&bytes), [[0; 4]; 16]);
    }

    #[test]
    fn fields_in_range_pack_and_parse_to_themselves(block in any_fields()) {
        let block = cut(block);
        let mut ordered = block;
        ordered.order_anchors();
        prop_assert_eq!(ordered.decode(), block.decode());
        let bytes = ordered.pack().expect("every field is in range");
        prop_assert_eq!(Block::parse(&bytes), Some(ordered));
        prop_assert_eq!(decoded(&bytes), block.decode());
    }

    #[test]
    fn any_fields_pack_or_are_refused(block in any_fields()) {
        // Out of range, a field is cut to its width by the decoder and
        // named by the packer; neither panics.
        prop_assert_eq!(block.decode(), cut(block).decode());
        let mut ordered = block;
        ordered.order_anchors();
        prop_assert_eq!(ordered.decode(), block.decode());
        match block.pack() {
            Ok(bytes) => {
                prop_assert_eq!(Block::parse(&bytes), Some(block));
                prop_assert_eq!(cut(block), block);
            }
            Err(error) => {
                prop_assert!(!error.to_string().is_empty());
                // The only fault a block in range can have is an anchor's
                // index with its top bit set.
                if cut(block) == block {
                    prop_assert!(ordered.pack().is_ok(), "{:?}", error);
                }
            }
        }
    }
}

#[test]
fn a_mode_says_what_its_blocks_hold() {
    // Table.M of the ARB extension, a row a mode: subsets, partitions,
    // rotation, index selector, colour bits, alpha bits, P-bits, and the
    // two widths of index.
    let table = [
        (3, 16, false, false, 4, 0, PBits::Endpoint, 3, 0),
        (2, 64, false, false, 6, 0, PBits::Subset, 3, 0),
        (3, 64, false, false, 5, 0, PBits::None, 2, 0),
        (2, 64, false, false, 7, 0, PBits::Endpoint, 2, 0),
        (1, 1, true, true, 5, 6, PBits::None, 2, 3),
        (1, 1, true, false, 7, 8, PBits::None, 2, 2),
        (1, 1, false, false, 7, 7, PBits::Endpoint, 4, 0),
        (2, 64, false, false, 5, 5, PBits::Endpoint, 2, 0),
    ];
    for (mode, row) in Mode::ALL.into_iter().zip(table) {
        let found = (
            mode.subsets(),
            mode.partitions(),
            mode.rotates(),
            mode.selects_indices(),
            mode.color_bits(),
            mode.alpha_bits(),
            mode.p_bits(),
            mode.index_bits(),
            mode.index_bits2(),
        );
        assert_eq!(found, row, "{mode:?}");
        assert_eq!(Mode::new(mode.number()), Some(mode));
        assert_eq!(Mode::of(1 << mode.number()), Some(mode));
    }
}
