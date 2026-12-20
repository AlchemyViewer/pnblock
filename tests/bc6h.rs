//! BC6H through the crate's own interface: blocks made by hand decode to
//! the values the specification gives them, and every decoder gives the
//! same pixels, for any blocks, size and stride, and writes no others.

use pnblock::{Decoder, Format, Level, PixelFormat, PixelsMut, Profile};
use proptest::prelude::*;

/// Every decoder: the fast decoder at each level the host has, and the
/// reference.
fn decoders() -> Vec<Decoder> {
    let mut all = vec![Decoder::new()];
    all.extend(Level::available().map(|level| Decoder::at(level).expect("a level the host has")));
    all.push(Decoder::reference());
    all
}

/// A block whose fields are `fields`, each `(first bit, width, value)`,
/// and whose other bits are zeros.
fn block(fields: &[(u32, u32, u32)]) -> [u8; 16] {
    let mut bits = 0u128;
    for &(first, width, value) in fields {
        assert!(value < 1 << width);
        bits |= u128::from(value) << first;
    }
    bits.to_le_bytes()
}

/// The pixels of one block as half floats, red, green, blue and alpha, by
/// every decoder, which agree.
fn halves(format: Format, bytes: &[u8; 16]) -> [[u16; 4]; 16] {
    let mut first = None;
    for decoder in decoders() {
        let mut out = [0u8; 4 * 4 * 8];
        let pixels = PixelsMut::new(&mut out, 4, 4, 32, PixelFormat::Rgba16f);
        decoder
            .decode(format, bytes, pixels)
            .expect("a block's sizes");
        let texels: [[u16; 4]; 16] = core::array::from_fn(|pixel| {
            core::array::from_fn(|channel| {
                let at = 8 * pixel + 2 * channel;
                u16::from_le_bytes([out[at], out[at + 1]])
            })
        });
        assert_eq!(*first.get_or_insert(texels), texels, "{decoder:?}");
    }
    first.expect("there is a decoder")
}

#[test]
fn a_block_of_one_color_in_mode_3_decodes_to_its_unquantized_value() {
    // Mode 3: one subset, ten bits an endpoint, untransformed. Red at its
    // largest, green at 0, blue at 512, both ends alike.
    let ends = [(1023, 10), (0, 10), (512, 10)];
    let mut fields = vec![(0, 5, 3)];
    for end in 0..2 {
        for (channel, &(value, width)) in ends.iter().enumerate() {
            fields.push((5 + 30 * end + 10 * channel as u32, width, value));
        }
    }
    let bytes = block(&fields);
    // Red: 0xFFFF, scaled by 31/64 to 65504, the largest half. Blue:
    // `((512 << 15) + 0x4000) >> 9` is 32800, and `32800 * 31 >> 6` is
    // 15887.
    let expected = [0x7BFF, 0, 15887, 0x3C00];
    assert_eq!(halves(Format::Bc6hUfloat, &bytes), [expected; 16]);
    // Signed, 1023 and 512 are -1 and -512 in ten bits. -1 unquantizes to
    // -(`((1 << 15) + 0x4000) >> 9`), -96, which scales to `96 * 31 >> 5`,
    // 93 (0x5D), with the sign. -512 is the least, which unquantizes to -0x7FFF
    // and scales to -65504.
    let expected = [0x8000 | 0x5D, 0, 0xFBFF, 0x3C00];
    assert_eq!(halves(Format::Bc6hSfloat, &bytes), [expected; 16]);
}

#[test]
fn mode_15_reads_e0s_high_bits_reversed_and_minus_0x8000_is_minus_infinity() {
    // Mode 15: one subset, E0 of sixteen bits, whose top six bits of each
    // channel are stored reversed after that channel's difference; the
    // differences are 0, so every pixel is E0.
    let reversed = |value: u32| (value >> 10).reverse_bits() >> 26;
    let ends: [u32; 3] = [0x8000, 0x7FFF, 0x8001];
    let mut fields = vec![(0, 5, 15)];
    for (channel, &value) in ends.iter().enumerate() {
        let channel = channel as u32;
        fields.push((5 + 10 * channel, 10, value & 0x3FF));
        fields.push((39 + 10 * channel, 6, reversed(value)));
    }
    let bytes = block(&fields);
    // Signed: -0x8000 scales to minus infinity, and 0x7FFF and -0x7FFF to
    // the largest finite halves.
    let expected = [0xFC00, 0x7BFF, 0xFBFF, 0x3C00];
    assert_eq!(halves(Format::Bc6hSfloat, &bytes), [expected; 16]);
    // Unsigned, the same bits are 0x8000, 0x7FFF and 0x8001, scaled by
    // 31/64.
    let expected = [0x3E00, 0x3DFF, 0x3E00, 0x3C00];
    assert_eq!(halves(Format::Bc6hUfloat, &bytes), [expected; 16]);
}

#[test]
fn a_signed_value_that_scales_to_zero_is_plus_zero() {
    // Mode 15 again, with E0 at -1, 1 and -2 in sixteen bits and
    // differences of 0: every pixel is E0. Signed, -1 and 1 scale to a
    // magnitude of `31 >> 5`, 0, and are +0 whatever their sign; -2 scales
    // to 1, with the sign.
    let reversed = |value: u32| (value >> 10).reverse_bits() >> 26;
    let ends: [u32; 3] = [0xFFFF, 0x0001, 0xFFFE];
    let mut fields = vec![(0, 5, 15)];
    for (channel, &value) in ends.iter().enumerate() {
        let channel = channel as u32;
        fields.push((5 + 10 * channel, 10, value & 0x3FF));
        fields.push((39 + 10 * channel, 6, reversed(value)));
    }
    let bytes = block(&fields);
    let expected = [0, 0, 0x8001, 0x3C00];
    assert_eq!(halves(Format::Bc6hSfloat, &bytes), [expected; 16]);
    // A block of random bytes whose interpolation gives -1 at one texel.
    let bytes = [
        0x0a, 0xb8, 0x01, 0x8e, 0x8d, 0x1e, 0xd1, 0xe0, 0x8a, 0xf3, 0x75, 0xd3, 0xf8, 0x58, 0xc5,
        0x4b,
    ];
    let texels = halves(Format::Bc6hSfloat, &bytes);
    assert_eq!(texels[13][1], 0);
    for texel in texels {
        assert!(!texel.contains(&0x8000), "{texel:04x?}");
    }
}

#[test]
fn a_reserved_mode_decodes_to_black_and_an_alpha_of_one() {
    for mode in [19, 23, 27, 31] {
        let mut bytes = [0xA7u8; 16];
        bytes[0] = (bytes[0] & !31) | mode;
        for format in [Format::Bc6hUfloat, Format::Bc6hSfloat] {
            assert_eq!(halves(format, &bytes), [[0, 0, 0, 0x3C00]; 16]);
        }
    }
}

/// A block's first bits in each of the fourteen modes, the two modes of
/// two bits first, then in each reserved mode.
const MODE_NUMBERS: [u8; 18] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31,
];

const PROFILES: [Profile; 5] = [
    Profile::Exact,
    Profile::Intel,
    Profile::Amd,
    Profile::Nvidia,
    Profile::Apple,
];

#[test]
fn every_profile_decodes_bc6h_alike() {
    // Random bytes under each mode's bits, the reserved ones too, twice
    // each: 36 blocks, six rows of six. Every decoder under every profile
    // writes the bytes the free decode does, the fast decoder's under
    // Profile::Exact.
    let mut blocks = Vec::new();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for n in 0..36 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let mut bytes = (u128::from(state) << 64 | u128::from(state.rotate_left(17))).to_le_bytes();
        let number = MODE_NUMBERS[n % MODE_NUMBERS.len()];
        let bits = if number < 2 { 3 } else { 31 };
        bytes[0] = (bytes[0] & !bits) | number;
        blocks.extend_from_slice(&bytes);
    }
    for format in [Format::Bc6hUfloat, Format::Bc6hSfloat] {
        for &pixels in format.pixel_formats() {
            let stride = pixels.row_bytes(24).expect("a small image");
            let len = pixels.len(24, 24, stride).expect("a small image");
            let mut expected = vec![0u8; len];
            let to = PixelsMut::new(&mut expected, 24, 24, stride, pixels);
            pnblock::decode(format, &blocks, to).expect("sizes that agree");
            for decoder in decoders() {
                for profile in PROFILES {
                    let decoder = decoder.with_profile(profile);
                    let mut out = vec![0u8; len];
                    let to = PixelsMut::new(&mut out, 24, 24, stride, pixels);
                    decoder
                        .decode(format, &blocks, to)
                        .expect("sizes that agree");
                    assert!(out == expected, "{format:?} to {pixels:?} by {decoder:?}");
                }
            }
        }
    }
}

/// The single float of the half float `half`, by its definition, in
/// arithmetic of doubles, which holds each value exactly. BC6H makes no
/// NaN.
fn single(half: u16) -> f32 {
    let (exponent, mantissa) = (i32::from((half >> 10) & 31), f64::from(half & 0x3FF));
    let magnitude = match exponent {
        0 => mantissa / 1024.0 / 16384.0,
        31 => f64::INFINITY,
        _ => (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15),
    };
    (if half >> 15 == 1 {
        -magnitude
    } else {
        magnitude
    }) as f32
}

/// An image's blocks: random bytes, a mode in all but one in four drawn
/// from the fourteen and the reserved ones.
fn blocks(count: usize) -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec((any::<[u8; 16]>(), 0..24usize), count).prop_map(|blocks| {
        let mut all = Vec::with_capacity(16 * blocks.len());
        for (mut bytes, mode) in blocks {
            if let Some(&number) = MODE_NUMBERS.get(mode) {
                let bits = if number < 2 { 3 } else { 31 };
                bytes[0] = (bytes[0] & !bits) | number;
            }
            all.extend_from_slice(&bytes);
        }
        all
    })
}

/// A width, a height, the image's blocks, what the stride has over a row,
/// what the buffer has over the image, and the format.
fn images() -> impl Strategy<Value = (u32, u32, Vec<u8>, usize, usize, Format)> {
    (0..=21u32, 0..=21u32).prop_flat_map(|(width, height)| {
        let count = (width.div_ceil(4) * height.div_ceil(4)) as usize;
        (
            Just(width),
            Just(height),
            blocks(count),
            0..=9usize,
            0..=9usize,
            prop_oneof![Just(Format::Bc6hUfloat), Just(Format::Bc6hSfloat)],
        )
    })
}

proptest! {
    #[test]
    fn every_decoder_gives_the_same_pixels_and_writes_no_others(
        (width, height, blocks, over, tail, format) in images(),
    ) {
        let (w, h) = (width as usize, height as usize);
        let mut halves: Option<(Vec<u8>, usize)> = None;
        for pixels in [PixelFormat::Rgba16f, PixelFormat::Rgba32f] {
            let size = pixels.bytes_per_pixel();
            let stride = size * w + over;
            let len = if h == 0 { tail } else { stride * (h - 1) + size * w + tail };
            let mut first: Option<Vec<u8>> = None;
            for decoder in decoders() {
                let mut out = vec![0xE7u8; len];
                let to = PixelsMut::new(&mut out, width, height, stride, pixels);
                prop_assert_eq!(decoder.decode(format, &blocks, to), Ok(()));
                // Nothing between the rows' pixels or after them is written.
                // An image of no pixels across may have a stride of none.
                for (at, &byte) in out.iter().enumerate() {
                    let inside = stride > 0 && at / stride < h && at % stride < size * w;
                    if !inside {
                        prop_assert_eq!(byte, 0xE7, "{:?} at {}", decoder, at);
                    }
                }
                match &first {
                    Some(first) => prop_assert!(*first == out, "{:?}", decoder),
                    None => first = Some(out),
                }
            }
            let out = first.expect("there is a decoder");
            // Each single float is its half float's value.
            if let Some((halves, half_stride)) = halves.take() {
                for y in 0..h {
                    for value in 0..4 * w {
                        let at = y * half_stride + 2 * value;
                        let half = u16::from_le_bytes([halves[at], halves[at + 1]]);
                        let at = y * stride + 4 * value;
                        let found = f32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                        prop_assert_eq!(found.to_bits(), single(half).to_bits());
                    }
                }
            } else {
                halves = Some((out, stride));
            }
        }
    }
}
