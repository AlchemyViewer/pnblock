//! The decoder through the crate's own interface: the sizes it checks,
//! and every decoder alike for any blocks, size, stride and format.

use pnblock::bc7::Block;
use pnblock::{Decoder, Error, Format, Level, PixelFormat, PixelsMut, Profile};
use proptest::prelude::*;

/// Decodes of sizes that need not agree, as the fuzz targets hold them.
#[path = "decode/sizes.rs"]
mod sizes;

/// The fast decoder as it makes itself, and held to each instruction set
/// level the host has, with the names to report them by.
fn fast_decoders() -> Vec<(String, Decoder)> {
    let mut all = vec![
        ("new".to_string(), Decoder::new()),
        ("default".to_string(), Decoder::default()),
    ];
    all.extend(Level::available().map(|level| {
        let decoder = Decoder::at(level).expect("a level the host has");
        (format!("{level:?}"), decoder)
    }));
    all
}

#[test]
fn a_decoder_is_held_to_the_levels_the_machine_has_and_no_others() {
    let available: Vec<Level> = Level::available().collect();
    // The best first, which is what a decoder takes unasked.
    assert_eq!(Decoder::new().level(), available.first().copied());
    assert_eq!(Decoder::default().level(), Decoder::new().level());
    assert_eq!(Decoder::reference().level(), None);
    let all = [
        Level::Avx512,
        Level::Avx2,
        Level::Sse4_2,
        Level::Neon,
        Level::WasmSimd128,
    ];
    for level in all {
        let decoder = Decoder::at(level);
        assert_eq!(decoder.is_some(), available.contains(&level), "{level:?}");
        if let Some(decoder) = decoder {
            // The level asked for, or the build's own where that is
            // better: one the machine has either way.
            let runs = decoder.level().expect("a decoder held to a level has one");
            assert!(available.contains(&runs), "{level:?} runs {runs:?}");
            assert!(format!("{decoder:?}").contains(&format!("{runs:?}")));
        }
    }
    for level in &available {
        assert!(all.contains(level));
    }
    // An x86 machine has no ARM instructions, and so on round.
    let x86 = [Level::Avx512, Level::Avx2, Level::Sse4_2];
    assert!(!(available.contains(&Level::Neon) && x86.iter().any(|l| available.contains(l))));
    assert_eq!(
        format!("{:?}", Decoder::reference()),
        "Decoder { reference: true, profile: Exact }"
    );
}

/// An image's blocks: random bytes, with each block's mode drawn evenly
/// from the eight and the reserved first byte.
fn blocks(count: usize) -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec((any::<[u8; 16]>(), 0..9u32), count).prop_map(|blocks| {
        let mut all = Vec::with_capacity(16 * blocks.len());
        for (mut bytes, mode) in blocks {
            bytes[0] = if mode == 8 { 0 } else { (bytes[0] | 1) << mode };
            all.extend_from_slice(&bytes);
        }
        all
    })
}

/// A width, a height, the image's blocks, what the stride has over a row,
/// what the buffer has over the image, and the format.
fn images() -> impl Strategy<Value = (u32, u32, Vec<u8>, usize, usize, PixelFormat)> {
    (0..=21u32, 0..=21u32).prop_flat_map(|(width, height)| {
        let count = (width.div_ceil(4) * height.div_ceil(4)) as usize;
        (
            Just(width),
            Just(height),
            blocks(count),
            0..=9usize,
            0..=9usize,
            prop_oneof![Just(PixelFormat::Rgba8), Just(PixelFormat::Bgra8)],
        )
    })
}

proptest! {
    #[test]
    fn every_decoder_gives_the_blocks_own_pixels_and_writes_no_others(
        (width, height, blocks, over, tail, format) in images(),
    ) {
        let (w, h) = (width as usize, height as usize);
        let stride = 4 * w + over;
        let len = if h == 0 { tail } else { stride * (h - 1) + 4 * w + tail };
        // What the fields of each block decode to, placed by hand.
        let mut expected = vec![0xE7u8; len];
        let across = w.div_ceil(4);
        for y in 0..h {
            for x in 0..w {
                let n = across * (y / 4) + x / 4;
                let bytes: &[u8; 16] = blocks[16 * n..16 * n + 16].try_into().unwrap();
                let [r, g, b, a] = match Block::parse(bytes) {
                    Some(block) => block.decode()[4 * (y % 4) + x % 4],
                    None => [0; 4],
                };
                let pixel = match format {
                    PixelFormat::Bgra8 => [b, g, r, a],
                    _ => [r, g, b, a],
                };
                expected[y * stride + 4 * x..][..4].copy_from_slice(&pixel);
            }
        }
        let mut decoders = fast_decoders();
        decoders.push(("reference".to_string(), Decoder::reference()));
        for (name, decoder) in decoders {
            let mut out = vec![0xE7u8; len];
            let pixels = PixelsMut::new(&mut out, width, height, stride, format);
            prop_assert_eq!(decoder.decode(Format::Bc7, &blocks, pixels), Ok(()));
            prop_assert!(out == expected, "{} at {}x{}, stride {}", name, width, height, stride);
        }
        let mut out = vec![0xE7u8; len];
        let pixels = PixelsMut::new(&mut out, width, height, stride, format);
        prop_assert_eq!(pnblock::decode(Format::Bc7, &blocks, pixels), Ok(()));
        prop_assert!(out == expected);
    }
}

/// Every decoder, the reference among them.
fn decoders() -> Vec<Decoder> {
    let mut all: Vec<Decoder> = fast_decoders().into_iter().map(|(_, d)| d).collect();
    all.push(Decoder::reference());
    all
}

#[test]
fn blocks_that_are_not_the_images_are_refused() {
    for decoder in decoders() {
        // Five pixels by nine are two blocks by three.
        for found in [0, 16, 95, 97, 112] {
            let blocks = vec![0x40u8; found];
            let mut out = vec![7u8; 4 * 5 * 9];
            let pixels = PixelsMut::new(&mut out, 5, 9, 20, PixelFormat::Rgba8);
            let result = decoder.decode(Format::Bc7, &blocks, pixels);
            let refused = matches!(
                result,
                Err(Error::Blocks {
                    width: 5,
                    height: 9,
                    expected: 96,
                    found: given,
                    ..
                }) if given == found
            );
            assert!(refused, "{result:?}");
            assert!(out.iter().all(|&byte| byte == 7), "nothing is written");
        }
    }
}

#[test]
fn an_output_too_small_for_the_image_is_refused() {
    let blocks = vec![0x40u8; 96];
    for decoder in decoders() {
        let mut out = vec![7u8; 4 * 5 * 9];
        let pixels = PixelsMut::new(&mut out, 5, 9, 19, PixelFormat::Rgba8);
        let result = decoder.decode(Format::Bc7, &blocks, pixels);
        let refused = matches!(
            result,
            Err(Error::Stride {
                width: 5,
                stride: 19,
                row: 20,
                ..
            })
        );
        assert!(refused, "{result:?}");
        assert_eq!(
            result.map_err(|error| error.to_string()),
            Err("a stride of 19 bytes is less than a row of 5 pixels, which takes 20".to_string())
        );
        // Eight strides and the last row's twenty bytes.
        for stride in [20, 33] {
            let expected = 8 * stride + 20;
            let mut out = vec![7u8; expected - 1];
            let pixels = PixelsMut::new(&mut out, 5, 9, stride, PixelFormat::Rgba8);
            let result = decoder.decode(Format::Bc7, &blocks, pixels);
            let refused = matches!(
                result,
                Err(Error::Pixels { expected: e, found: f, .. }) if (e, f) == (expected, expected - 1)
            );
            assert!(refused, "{result:?}");
            let message = format!(
                "the pixels take {expected} bytes, and {} were given",
                expected - 1
            );
            assert_eq!(result.map_err(|error| error.to_string()), Err(message));
            assert!(out.iter().all(|&byte| byte == 7), "nothing is written");
            let mut out = vec![7u8; expected];
            let pixels = PixelsMut::new(&mut out, 5, 9, stride, PixelFormat::Rgba8);
            assert_eq!(decoder.decode(Format::Bc7, &blocks, pixels), Ok(()));
        }
    }
}

#[test]
fn an_image_of_no_pixels_takes_no_blocks_and_writes_nothing() {
    for decoder in decoders() {
        for (width, height) in [(0, 0), (0, 7), (7, 0)] {
            let mut out = [7u8; 8];
            let pixels = PixelsMut::new(&mut out, width, height, 0, PixelFormat::Rgba8);
            assert_eq!(decoder.decode(Format::Bc7, &[], pixels), Ok(()));
            assert_eq!(out, [7; 8]);
            let pixels = PixelsMut::new(&mut out, width, height, 0, PixelFormat::Rgba8);
            let error = decoder.decode(Format::Bc7, &[0; 16], pixels);
            assert!(matches!(
                error,
                Err(Error::Blocks {
                    expected: 0,
                    found: 16,
                    ..
                })
            ));
        }
    }
}

#[test]
fn an_image_past_what_can_be_addressed_is_refused() {
    for decoder in decoders() {
        let mut out = [0u8; 16];
        let pixels = PixelsMut::new(&mut out, u32::MAX, u32::MAX, 16, PixelFormat::Rgba8);
        let error = decoder.decode(Format::Bc7, &[], pixels);
        // Its blocks alone are 2^64 bytes: more than a `usize` on any
        // target, so the size never reaches the comparison with the
        // blocks given.
        let refused = matches!(
            error,
            Err(Error::TooLarge {
                width: u32::MAX,
                height: u32::MAX,
                ..
            })
        );
        assert!(refused, "{error:?}");
        assert!(error.is_err_and(|error| error.to_string().contains("4294967295")));
    }
}

#[test]
fn a_decoder_follows_the_exact_profile_unless_set_to_another() {
    assert_eq!(Profile::default(), Profile::Exact);
    for decoder in decoders() {
        assert_eq!(decoder.profile(), Profile::Exact);
        let set = decoder.with_profile(Profile::Exact);
        assert_eq!(set.profile(), Profile::Exact);
        // The profile leaves which code decodes as it was.
        assert_eq!(set.level(), decoder.level());
        assert_eq!(format!("{set:?}"), format!("{decoder:?}"));
        assert!(format!("{set:?}").contains("profile: Exact"));
    }
}

const PROFILES: [Profile; 5] = [
    Profile::Exact,
    Profile::Intel,
    Profile::Amd,
    Profile::Nvidia,
    Profile::Apple,
];

#[test]
fn a_decoder_keeps_the_profile_it_is_set_to() {
    for decoder in decoders() {
        for profile in PROFILES {
            let set = decoder.with_profile(profile);
            assert_eq!(set.profile(), profile);
            assert_eq!(set.level(), decoder.level());
            assert!(format!("{set:?}").contains(&format!("profile: {profile:?}")));
        }
    }
}

#[test]
fn bc7_decodes_alike_under_every_profile_but_for_apples_reserved_alpha() {
    // Random bytes under each mode's bit: every mode, and the reserved
    // first byte, whose blocks are zeros but for an alpha of 255 by
    // Apple's. The image is cut within its last blocks, across and down,
    // and one of those is reserved; nothing past a row is written.
    let mut blocks = Vec::new();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for n in 0..36 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let mut bytes = (u128::from(state) << 64 | u128::from(state.rotate_left(17))).to_le_bytes();
        bytes[0] = if n % 9 == 8 {
            0
        } else {
            (bytes[0] | 1) << (n % 9)
        };
        blocks.extend_from_slice(&bytes);
    }
    assert_eq!(blocks[16 * 35], 0, "the last block is reserved");
    let (width, height, stride) = (22, 23, 4 * 22 + 5);
    for decoder in decoders() {
        for pixels in [PixelFormat::Rgba8, PixelFormat::Bgra8] {
            let decode = |profile: Profile| {
                let mut out = vec![0xE7u8; stride * (height - 1) + 4 * width + 3];
                let (w, h) = (width as u32, height as u32);
                let to = PixelsMut::new(&mut out, w, h, stride, pixels);
                decoder
                    .with_profile(profile)
                    .decode(Format::Bc7, &blocks, to)
                    .expect("sizes that agree");
                out
            };
            let exact = decode(Profile::Exact);
            let mut opaque = exact.clone();
            let mut reserved = 0;
            for (y, x) in (0..height).flat_map(|y| (0..width).map(move |x| (y, x))) {
                if blocks[16 * (y / 4 * 6 + x / 4)] == 0 {
                    let at = y * stride + 4 * x;
                    assert_eq!(opaque[at..at + 4], [0; 4]);
                    opaque[at + 3] = 255;
                    reserved += 1;
                }
            }
            assert!(reserved > 16, "more than a block's pixels");
            for profile in PROFILES {
                let expected = if profile == Profile::Apple {
                    &opaque
                } else {
                    &exact
                };
                assert!(
                    decode(profile) == *expected,
                    "{pixels:?}, {decoder:?} by {profile:?}"
                );
            }
        }
    }
}

const FORMATS: [Format; 11] = [
    Format::Bc1Rgb,
    Format::Bc1Rgba,
    Format::Bc2,
    Format::Bc3,
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
    Format::Bc6hUfloat,
    Format::Bc6hSfloat,
    Format::Bc7,
];

const PIXELS: [PixelFormat; 11] = [
    PixelFormat::Rgba8,
    PixelFormat::Bgra8,
    PixelFormat::Rgb8,
    PixelFormat::R8,
    PixelFormat::Rg8,
    PixelFormat::R16,
    PixelFormat::Rg16,
    PixelFormat::Rgba16f,
    PixelFormat::Rgba32f,
    PixelFormat::R32f,
    PixelFormat::Rg32f,
];

/// Whether a decoder takes blocks of `format` to `pixels`: the table of
/// pairs, written out apart from the queries.
fn decodes(format: Format, pixels: PixelFormat) -> bool {
    use PixelFormat::{Bgra8, R8, R16, R32f, Rg8, Rg16, Rg32f, Rgba8, Rgba16f, Rgba32f};
    match format {
        Format::Bc4Unorm => matches!(pixels, Rgba8 | Bgra8 | R8 | R16 | R32f),
        Format::Bc4Snorm => matches!(pixels, R8 | R16 | R32f),
        Format::Bc5Unorm => matches!(pixels, Rgba8 | Bgra8 | Rg8 | Rg16 | Rg32f),
        Format::Bc5Snorm => matches!(pixels, Rg8 | Rg16 | Rg32f),
        Format::Bc6hUfloat | Format::Bc6hSfloat => matches!(pixels, Rgba16f | Rgba32f),
        Format::Bc1Rgb | Format::Bc1Rgba | Format::Bc2 | Format::Bc3 | Format::Bc7 => {
            matches!(pixels, Rgba8 | Bgra8)
        }
        _ => false,
    }
}

/// Every pair of a block format and a pixel format that no decoder takes.
fn refused() -> impl Iterator<Item = (Format, PixelFormat)> {
    FORMATS
        .into_iter()
        .flat_map(|format| PIXELS.map(move |pixels| (format, pixels)))
        .filter(|&(format, pixels)| !decodes(format, pixels))
}

#[test]
fn blocks_asked_for_a_pixel_format_they_do_not_decode_to_are_refused_first() {
    // BC1 to BC3 and BC7 to two each, BC4 and BC5 to five unsigned and
    // three signed, BC6H to two each; none to RGB8, which only an encode
    // reads.
    assert_eq!(refused().count(), 11 * 11 - (5 * 2 + 2 * 5 + 2 * 3 + 2 * 2));
    assert!(refused().any(|(format, pixels)| format == Format::Bc7 && pixels == PixelFormat::Rgb8));
    // A stride and a buffer that hold five pixels by nine of any format,
    // and a buffer that holds none.
    let stride = 16 * 5;
    for (format, pixels) in refused() {
        let refused = |result: Result<(), Error>| {
            matches!(
                result,
                Err(Error::Format { format: f, pixels: p, .. }) if (f, p) == (format, pixels)
            )
        };
        let whole = 6 * format.block_bytes();
        // The blocks of five pixels by nine, too many of them, and an
        // image of none.
        for (count, width, height) in [(whole, 5, 9), (whole + 1, 5, 9), (0, 0, 0)] {
            let blocks = vec![0x40u8; count];
            for len in [stride * 9, 0] {
                for decoder in decoders() {
                    let mut out = vec![7u8; len];
                    let to = PixelsMut::new(&mut out, width, height, stride, pixels);
                    let found = decoder.decode(format, &blocks, to);
                    assert!(refused(found), "{found:?}: {decoder:?}");
                    assert!(out.iter().all(|&byte| byte == 7), "nothing is written");
                }
                let mut out = vec![7u8; len];
                let to = PixelsMut::new(&mut out, width, height, stride, pixels);
                let found = pnblock::decode(format, &blocks, to);
                assert!(refused(found), "{found:?}");
                assert!(out.iter().all(|&byte| byte == 7), "nothing is written");
            }
        }
    }
    let mut out = [0u8; 4 * 4 * 16];
    let to = PixelsMut::new(&mut out, 4, 4, 4 * 16, PixelFormat::Rgba32f);
    let found = pnblock::decode(Format::Bc4Unorm, &[0; 8], to);
    assert_eq!(
        found.map_err(|error| error.to_string()),
        Err("Bc4Unorm blocks do not decode to Rgba32f pixels".to_string())
    );
}

#[test]
fn bc7_takes_sixteen_bytes_a_block_and_four_a_pixel() {
    assert_eq!(Format::Bc7.block_bytes(), 16);
    for decoder in decoders() {
        // Eight bytes a block are too few.
        let blocks = vec![0x40u8; 48];
        let mut out = vec![7u8; 4 * 5 * 9];
        let pixels = PixelsMut::new(&mut out, 5, 9, 20, PixelFormat::Bgra8);
        let result = decoder.decode(Format::Bc7, &blocks, pixels);
        let refused = matches!(
            result,
            Err(Error::Blocks {
                width: 5,
                height: 9,
                expected: 96,
                found: 48,
                ..
            })
        );
        assert!(refused, "{result:?}");
        // Four bytes a pixel, not fewer.
        let blocks = vec![0x40u8; 96];
        let pixels = PixelsMut::new(&mut out, 5, 9, 19, PixelFormat::Bgra8);
        let result = decoder.decode(Format::Bc7, &blocks, pixels);
        let refused = matches!(
            result,
            Err(Error::Stride {
                width: 5,
                stride: 19,
                row: 20,
                ..
            })
        );
        assert!(refused, "{result:?}");
        assert!(out.iter().all(|&byte| byte == 7), "nothing is written");
    }
}

#[test]
fn a_format_says_what_its_blocks_hold() {
    use PixelFormat::{R16, Rg16, Rgba8, Rgba16f};
    // Channels, alpha, signed, float, and the pixel format that keeps it
    // all.
    let held = FORMATS.map(|format| {
        (
            format.channels(),
            format.has_alpha(),
            format.is_signed(),
            format.is_float(),
            format.full_pixel_format(),
        )
    });
    assert_eq!(
        held,
        [
            (3, false, false, false, Rgba8),
            (4, true, false, false, Rgba8),
            (4, true, false, false, Rgba8),
            (4, true, false, false, Rgba8),
            (1, false, false, false, R16),
            (1, false, true, false, R16),
            (2, false, false, false, Rg16),
            (2, false, true, false, Rg16),
            (3, false, false, true, Rgba16f),
            (3, false, true, true, Rgba16f),
            (4, true, false, false, Rgba8),
        ]
    );
    let blocks = FORMATS.map(Format::block_bytes);
    assert_eq!(blocks, [8, 8, 16, 16, 8, 8, 16, 16, 16, 16, 16]);
    // Every format here codes four pixels by four, and an image's blocks
    // are counted by its block's width and height.
    assert_eq!(FORMATS.map(Format::block_size), [(4, 4); 11]);
    for format in FORMATS {
        let (across, down) = format.block_size();
        for (width, height) in [(1u32, 1u32), (4, 4), (5, 9), (10, 6), (17, 3)] {
            let count = width.div_ceil(across) * height.div_ceil(down);
            let bytes = count as usize * format.block_bytes();
            assert_eq!(format.blocks_len(width, height), Some(bytes), "{format:?}");
        }
    }
    let pixels = PIXELS.map(|pixels| (pixels.channels(), pixels.bytes_per_pixel()));
    assert_eq!(
        pixels,
        [
            (4, 4),
            (4, 4),
            (3, 3),
            (1, 1),
            (2, 2),
            (1, 2),
            (2, 4),
            (4, 8),
            (4, 16),
            (1, 4),
            (2, 8)
        ]
    );
    for format in FORMATS {
        for pixels in PIXELS {
            let listed = format.pixel_formats().contains(&pixels);
            assert_eq!(
                format.decodes_to(pixels),
                listed,
                "{format:?} to {pixels:?}"
            );
        }
    }
    assert_eq!(
        Format::Bc7.pixel_formats(),
        [PixelFormat::Rgba8, PixelFormat::Bgra8]
    );
    for format in [Format::Bc6hUfloat, Format::Bc6hSfloat] {
        let floats = [PixelFormat::Rgba16f, PixelFormat::Rgba32f];
        assert_eq!(format.pixel_formats(), floats);
    }
    for format in FORMATS {
        for pixels in PIXELS {
            assert_eq!(format.decodes_to(pixels), decodes(format, pixels));
        }
    }
}

#[test]
fn the_sizes_asked_of_an_image_past_what_can_be_addressed_are_none() {
    // 2^30 blocks by 2^30 of sixteen bytes are 2^64 bytes.
    assert_eq!(Format::Bc7.blocks_len(u32::MAX, u32::MAX), None);
    assert_eq!(
        Format::Bc7.blocks_len(u32::MAX, 4),
        usize::try_from(1u64 << 34).ok()
    );
    let row = PixelFormat::Rgba32f.row_bytes(u32::MAX);
    assert_eq!(row, usize::try_from(16 * u64::from(u32::MAX)).ok());
    assert_eq!(PixelFormat::R8.len(7, 2, usize::MAX), None);
    // An image of no pixels takes no bytes, whatever its stride.
    assert_eq!(PixelFormat::Rgba8.len(0, 9, 99), Some(0));
    assert_eq!(PixelFormat::Rgba8.len(9, 0, 99), Some(0));
    assert_eq!(Format::Bc1Rgb.blocks_len(0, 9), Some(0));
}

proptest! {
    #[test]
    fn buffers_sized_by_the_queries_pass_and_a_byte_less_is_refused(
        width in 0..=21u32,
        height in 0..=21u32,
        over in 0..=9usize,
    ) {
        for format in FORMATS {
            for &pixels in format.pixel_formats() {
                let count = format.blocks_len(width, height).expect("a small image");
                let blocks = vec![0x40u8; count];
                let row = pixels.row_bytes(width).expect("a small image");
                let stride = row + over;
                let len = pixels.len(width, height, stride).expect("a small image");
                for decoder in decoders() {
                    let mut out = vec![7u8; len];
                    let to = PixelsMut::new(&mut out, width, height, stride, pixels);
                    prop_assert_eq!(decoder.decode(format, &blocks, to), Ok(()));
                    if len > 0 {
                        let mut out = vec![7u8; len - 1];
                        let to = PixelsMut::new(&mut out, width, height, stride, pixels);
                        let found = decoder.decode(format, &blocks, to);
                        let refused = matches!(
                            found,
                            Err(Error::Pixels { expected, found, .. })
                                if (expected, found) == (len, len - 1)
                        );
                        prop_assert!(refused, "{:?}", found);
                    }
                    let more = vec![0x40u8; count + format.block_bytes()];
                    let mut out = vec![7u8; len];
                    let to = PixelsMut::new(&mut out, width, height, stride, pixels);
                    let found = decoder.decode(format, &more, to);
                    let refused = matches!(found, Err(Error::Blocks { .. }));
                    prop_assert!(refused);
                }
            }
        }
    }
}

/// What one decode has wrong with its sizes, if anything.
#[derive(Clone, Copy, Debug)]
enum Off {
    Nothing,
    Width(u32),
    Height(u32),
    Stride(u64),
    /// The stride so many bytes short of a row.
    StrideShort(usize),
    /// The buffer so many bytes short of the image.
    BufferShort(usize),
    /// So many bytes of blocks too many, or where negative too few.
    Blocks(isize),
}

/// How many bytes a size is out by: one or two, as likely as not.
fn near() -> impl Strategy<Value = usize> {
    prop_oneof![1..=2usize, 1..=40usize]
}

/// What is wrong with a decode: nothing in three of nine.
fn off() -> impl Strategy<Value = Off> {
    prop_oneof![
        3 => Just(Off::Nothing),
        1 => any::<u32>().prop_map(Off::Width),
        1 => any::<u32>().prop_map(Off::Height),
        1 => any::<u64>().prop_map(Off::Stride),
        1 => near().prop_map(Off::StrideShort),
        1 => near().prop_map(Off::BufferShort),
        1 => (near(), any::<bool>()).prop_map(|(by, over)| {
            Off::Blocks(if over { by as isize } else { -(by as isize) })
        }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// Every decoder refuses sizes exactly where they do not agree, writing
    /// nothing, and otherwise writes inside the image alone, the same as
    /// every other: [`sizes::Sizes::check`], whose input a failing case's
    /// bytes are.
    #[test]
    fn a_decode_is_refused_exactly_where_its_sizes_do_not_agree(
        (format, other, profile) in (0..FORMATS.len(), 0..4 * PIXELS.len(), 0..PROFILES.len()),
        (width, height) in (0..=21u32, 0..=21u32),
        (over, tail) in (0..=9usize, 0..=9usize),
        off in off(),
        bytes in prop::collection::vec(any::<u8>(), 36 * 16 + 40),
    ) {
        let (format, profile) = (FORMATS[format], PROFILES[profile]);
        // A pixel format the blocks decode to, or one time in four any.
        let own = format.pixel_formats();
        let pixels = PIXELS.get(other).copied().unwrap_or(own[other % own.len()]);
        let row = pixels.row_bytes(width).expect("a small image");
        let mut stride = row + over;
        let mut len = pixels.len(width, height, stride).expect("a small image") + tail;
        let mut count = format.blocks_len(width, height).expect("a small image");
        let (mut given_width, mut given_height) = (width, height);
        match off {
            Off::Nothing => {}
            Off::Width(any) => given_width = any,
            Off::Height(any) => given_height = any,
            Off::Stride(any) => stride = usize::try_from(any).unwrap_or(usize::MAX),
            Off::StrideShort(by) => stride = row.saturating_sub(by),
            Off::BufferShort(by) => len = len.saturating_sub(tail + by),
            Off::Blocks(by) => count = count.saturating_add_signed(by),
        }
        let mut input = Vec::new();
        input.extend(given_width.to_le_bytes());
        input.extend(given_height.to_le_bytes());
        input.extend((stride as u64).to_le_bytes());
        input.extend(u16::try_from(len).expect("a small image").to_le_bytes());
        input.push(0);
        input.extend(&bytes[..count]);
        let (sizes, blocks) = sizes::Sizes::read(&input, format).expect("long enough");
        let fast: Vec<Decoder> = fast_decoders()
            .into_iter()
            .map(|(_, decoder)| decoder.with_profile(profile))
            .collect();
        let reference = Decoder::reference().with_profile(profile);
        sizes.check(reference, &fast, format, pixels, blocks);
    }
}

/// Any width or height, as likely small, or near a power of two.
fn sides() -> impl Strategy<Value = u32> {
    prop_oneof![
        any::<u32>(),
        0..=70u32,
        (0..32u32, 0..=4u32).prop_map(|(bit, by)| (1u32 << bit).wrapping_add(by).wrapping_sub(2)),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// The bytes an image takes, in blocks, in a row and in all, are the
    /// sums made in numbers too wide to overflow, and none where a `usize`
    /// does not hold them.
    #[test]
    fn the_sizes_asked_are_the_sums_in_wider_numbers(
        (width, height) in (sides(), sides()),
        stride in prop_oneof![any::<u64>(), 0..=1u64 << 20, sides().prop_map(u64::from)],
    ) {
        let held = |bytes: u128| usize::try_from(bytes).ok();
        let (w, h) = (u128::from(width), u128::from(height));
        for format in FORMATS {
            let (across, down) = format.block_size();
            let count = w.div_ceil(u128::from(across)) * h.div_ceil(u128::from(down));
            let bytes = count * format.block_bytes() as u128;
            prop_assert_eq!(format.blocks_len(width, height), held(bytes), "{:?}", format);
        }
        let Ok(stride) = usize::try_from(stride) else {
            return Ok(());
        };
        for pixels in PIXELS {
            let row = w * pixels.bytes_per_pixel() as u128;
            prop_assert_eq!(pixels.row_bytes(width), held(row), "{:?}", pixels);
            let bytes = if row == 0 || h == 0 { 0 } else { stride as u128 * (h - 1) + row };
            // A row that a `usize` does not hold has no length, even in an
            // image of no rows.
            let expected = held(row).and(held(bytes));
            let found = pixels.len(width, height, stride);
            prop_assert_eq!(found, expected, "{:?}", pixels);
        }
    }
}

/// The formats whose decoders have joined BC7's, but BC7, whose blocks
/// have tests of their own above.
const NEW: [Format; 8] = [
    Format::Bc1Rgb,
    Format::Bc1Rgba,
    Format::Bc2,
    Format::Bc3,
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
];

proptest! {
    #[test]
    fn every_decoder_of_every_format_gives_the_same_pixels_and_writes_no_others(
        width in 0..=13u32,
        height in 0..=13u32,
        over in 0..=9usize,
        tail in 0..=9usize,
        bytes in prop::collection::vec(any::<u8>(), 16 * 16),
    ) {
        for (format, profile) in NEW.into_iter().flat_map(|format| PROFILES.map(|profile| (format, profile))) {
            let count = format.blocks_len(width, height).expect("a small image");
            let blocks = &bytes[..count];
            for &pixels in format.pixel_formats() {
                let row = pixels.row_bytes(width).expect("a small image");
                let stride = row + over;
                let len = pixels.len(width, height, stride).expect("a small image") + tail;
                let decode = |decoder: Decoder| {
                    let mut out = vec![0xE7u8; len];
                    let to = PixelsMut::new(&mut out, width, height, stride, pixels);
                    let decoder = decoder.with_profile(profile);
                    decoder.decode(format, blocks, to).map(|()| out)
                };
                let expected = decode(Decoder::reference()).expect("sizes that agree");
                // Nothing but each row's pixels is written.
                for (n, &byte) in expected.iter().enumerate() {
                    let inside = row > 0 && n / stride < height as usize && n % stride < row;
                    prop_assert!(inside || byte == 0xE7, "{:?} to {:?} by {:?}: byte {}", format, pixels, profile, n);
                }
                for (name, decoder) in fast_decoders() {
                    let found = decode(decoder).expect("sizes that agree");
                    prop_assert!(found == expected, "{:?} to {:?} by {:?} at {}", format, pixels, profile, name);
                }
            }
        }
    }
}

/// Decodes one block of `format` to `pixels` with every decoder, and
/// holds them alike.
fn one_block(format: Format, block: &[u8], pixels: PixelFormat) -> Vec<u8> {
    let decode = |decoder: Decoder| {
        let mut out = vec![0; 16 * pixels.bytes_per_pixel()];
        let to = PixelsMut::new(&mut out, 4, 4, 4 * pixels.bytes_per_pixel(), pixels);
        decoder
            .decode(format, block, to)
            .expect("a block of four pixels by four");
        out
    };
    let expected = decode(Decoder::reference());
    for (name, decoder) in fast_decoders() {
        assert_eq!(
            decode(decoder),
            expected,
            "{format:?} to {pixels:?} by {name}"
        );
    }
    expected
}

#[test]
fn bc1_has_four_colors_where_the_first_endpoint_is_greater_and_three_and_black_otherwise() {
    // Pure red and pure blue, each row's codes 0, 1, 2 and 3.
    let (red, blue) = (0xF800u16.to_le_bytes(), 0x001Fu16.to_le_bytes());
    let four = [red[0], red[1], blue[0], blue[1], 0xE4, 0xE4, 0xE4, 0xE4];
    let three = [blue[0], blue[1], red[0], red[1], 0xE4, 0xE4, 0xE4, 0xE4];
    let row = |pixels: &[u8]| pixels[..16].to_vec();
    // The exact thirds of 255 and 0, rounded: 170 and 85.
    let thirds = [
        255, 0, 0, 255, 0, 0, 255, 255, 170, 0, 85, 255, 85, 0, 170, 255,
    ];
    for format in [Format::Bc1Rgb, Format::Bc1Rgba] {
        assert_eq!(row(&one_block(format, &four, PixelFormat::Rgba8)), thirds);
    }
    // The midpoint of 255 and 0 is 127.5, rounded up; then black, opaque
    // or transparent.
    let opaque = [
        0, 0, 255, 255, 255, 0, 0, 255, 128, 0, 128, 255, 0, 0, 0, 255,
    ];
    assert_eq!(
        row(&one_block(Format::Bc1Rgb, &three, PixelFormat::Rgba8)),
        opaque
    );
    let mut clear = opaque;
    clear[15] = 0;
    assert_eq!(
        row(&one_block(Format::Bc1Rgba, &three, PixelFormat::Rgba8)),
        clear
    );
    // BGRA8 swaps red and blue.
    let bgra = one_block(Format::Bc1Rgba, &three, PixelFormat::Bgra8);
    assert_eq!(row(&bgra)[..8], [255, 0, 0, 255, 0, 0, 255, 255]);
    // BC2 and BC3 have four colours whatever the endpoints' order.
    let mut bc2 = vec![0xFF; 8];
    bc2.extend_from_slice(&three);
    let found = one_block(Format::Bc2, &bc2, PixelFormat::Rgba8);
    assert_eq!(
        row(&found),
        [
            0, 0, 255, 255, 255, 0, 0, 255, 85, 0, 170, 255, 170, 0, 85, 255
        ]
    );
}

#[test]
fn bc2s_alpha_is_four_bits_times_17_and_bc3s_an_rgtc_channel() {
    // BC2: alphas 0 to 15 across the block.
    let mut bc2 = 0xFEDC_BA98_7654_3210u64.to_le_bytes().to_vec();
    bc2.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);
    let found = one_block(Format::Bc2, &bc2, PixelFormat::Rgba8);
    let alpha: Vec<u8> = found.chunks(4).map(|pixel| pixel[3]).collect();
    assert_eq!(alpha, (0..16).map(|a| 17 * a).collect::<Vec<u8>>());
    // BC3: alpha 255 and 0, six values between, each code twice.
    let mut codes = 0u64;
    for pixel in 0..16 {
        codes |= (pixel % 8) << (3 * pixel);
    }
    let codes = codes.to_le_bytes();
    let mut bc3 = vec![
        255, 0, codes[0], codes[1], codes[2], codes[3], codes[4], codes[5],
    ];
    bc3.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);
    let found = one_block(Format::Bc3, &bc3, PixelFormat::Bgra8);
    let alpha: Vec<u8> = found.chunks(4).map(|pixel| pixel[3]).take(8).collect();
    // 255 * k / 7, rounded: 218.6, 182.1, 145.7, 109.3, 72.9, 36.4.
    assert_eq!(alpha, [255, 0, 219, 182, 146, 109, 73, 36]);
}

#[test]
fn bc4_and_bc5_give_exact_sevenths_and_fifths_and_fill_the_channels_they_lack() {
    let mut codes = 0u64;
    for pixel in 0..16 {
        codes |= (pixel % 8) << (3 * pixel);
    }
    let codes = codes.to_le_bytes();
    let channel = |a: u8, b: u8| {
        [
            a, b, codes[0], codes[1], codes[2], codes[3], codes[4], codes[5],
        ]
    };
    // Sevenths of 65535, rounded: 56173.3 is 6/7.
    let found = one_block(Format::Bc4Unorm, &channel(255, 0), PixelFormat::R16);
    let words: Vec<u16> = found
        .chunks(2)
        .map(|w| u16::from_le_bytes([w[0], w[1]]))
        .take(8)
        .collect();
    let sevenths: Vec<u16> = [7, 0, 6, 5, 4, 3, 2, 1]
        .iter()
        .map(|k| ((k * 65_535 + 3) / 7) as u16)
        .collect();
    assert_eq!(words, sevenths);
    // Fifths, then 0 and 1.
    let found = one_block(Format::Bc4Unorm, &channel(0, 255), PixelFormat::R8);
    assert_eq!(found[..8], [0, 255, 51, 102, 153, 204, 0, 255]);
    // A float is the fraction rounded.
    let found = one_block(Format::Bc4Unorm, &channel(255, 0), PixelFormat::R32f);
    let third: Vec<f32> = found
        .chunks(4)
        .map(|f| f32::from_le_bytes(f.try_into().unwrap()))
        .collect();
    assert_eq!(third[2], 6.0 / 7.0);
    // Signed: -128 is -127, compared after it is read so.
    let minus = |a: i8, b: i8| channel(a as u8, b as u8);
    let found = one_block(Format::Bc4Snorm, &minus(-127, -128), PixelFormat::R16);
    let words: Vec<i16> = found
        .chunks(2)
        .map(|w| i16::from_le_bytes([w[0], w[1]]))
        .take(8)
        .collect();
    assert_eq!(
        words,
        [
            -32_767, -32_767, -32_767, -32_767, -32_767, -32_767, -32_767, 32_767
        ]
    );
    let found = one_block(Format::Bc4Snorm, &minus(-128, 127), PixelFormat::R8);
    // -127 and 127 have four values between: -76.2, -25.4, 25.4, 76.2.
    assert_eq!(found[..8], [0x81, 0x7F, 0xB4, 0xE7, 0x19, 0x4C, 0x81, 0x7F]);
    // RGBA8: BC4's red, then 0, 0, 255; BC5's red and green, then 0, 255.
    let found = one_block(Format::Bc4Unorm, &channel(200, 200), PixelFormat::Rgba8);
    assert_eq!(found[..4], [200, 0, 0, 255]);
    let mut two = channel(200, 200).to_vec();
    two.extend_from_slice(&channel(100, 100));
    let found = one_block(Format::Bc5Unorm, &two, PixelFormat::Rgba8);
    assert_eq!(found[..4], [200, 100, 0, 255]);
    let found = one_block(Format::Bc5Unorm, &two, PixelFormat::Bgra8);
    assert_eq!(found[..4], [0, 100, 200, 255]);
    let found = one_block(Format::Bc5Unorm, &two, PixelFormat::Rg16);
    assert_eq!(found[..4], [200, 200, 100, 100]);
}

// The long sweeps: the fast decoders against the reference on millions of
// random blocks of every format. They are ignored by default, and meant for
// a release build (CONTRIBUTING.md).
//
// They reach the levels that `Level` names. The vector code runs at two
// more, which it does not: the scalar fallback, and x86's SSE2. The unit
// tests beside each fast decoder (`src/*/fast/tests.rs`) hold it to the
// reference at those as well: on fewer random blocks, on every mode and
// partition of BC6H and BC7, and on the palettes of BC1 to BC5.

/// SplitMix64: the same numbers on any machine.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    /// Sixteen random bytes.
    fn bytes(&mut self) -> [u8; 16] {
        (u128::from(self.next()) << 64 | u128::from(self.next())).to_le_bytes()
    }
}

/// Decodes `blocks` of `format` as an image `across` blocks wide, over
/// bytes that are all `fill`.
fn image(
    decoder: Decoder,
    format: Format,
    pixels: PixelFormat,
    blocks: &[u8],
    across: usize,
    fill: u8,
) -> Vec<u8> {
    let count = blocks.len() / format.block_bytes();
    let (width, height) = (4 * across, 4 * count / across);
    let stride = width * pixels.bytes_per_pixel();
    let mut out = vec![fill; stride * height];
    let to = PixelsMut::new(&mut out, width as u32, height as u32, stride, pixels);
    decoder
        .decode(format, blocks, to)
        .expect("sizes that agree");
    out
}

/// Holds the decode of `blocks` of `format` at every level the machine has,
/// to each pixel format and by each of `profiles`, to the reference's, and
/// names the first block that differs. The two decode over different bytes,
/// so that one neither writes shows too.
fn alike(format: Format, profiles: &[Profile], blocks: &[u8], across: usize) {
    let levels: Vec<Level> = Level::available().collect();
    assert!(
        !levels.is_empty(),
        "a machine with none of `Level`'s levels"
    );
    for &profile in profiles {
        for &pixels in format.pixel_formats() {
            let slow = |blocks: &[u8], across: usize| {
                let decoder = Decoder::reference().with_profile(profile);
                image(decoder, format, pixels, blocks, across, 0xA5)
            };
            let expected = slow(blocks, across);
            for &level in &levels {
                let fast = |blocks: &[u8], across: usize| {
                    let decoder = Decoder::at(level).expect("a level the machine has");
                    let decoder = decoder.with_profile(profile);
                    image(decoder, format, pixels, blocks, across, 0x5A)
                };
                if fast(blocks, across) == expected {
                    continue;
                }
                for (n, one) in blocks.chunks_exact(format.block_bytes()).enumerate() {
                    assert_eq!(
                        fast(one, 1),
                        slow(one, 1),
                        "{format:?} block {n} to {pixels:?} by {profile:?} at {level:?}: {one:02x?}"
                    );
                }
                panic!("an image differs at {level:?} where none of its blocks does");
            }
        }
    }
}

/// `count` blocks of BC1 to BC3 of random bytes, and some whose colour or
/// alpha endpoints are equal.
fn s3tc_blocks(random: &mut Random, format: Format, count: usize) -> Vec<u8> {
    let mut blocks = vec![0; format.block_bytes() * count];
    for block in blocks.as_chunks_mut::<8>().0 {
        *block = random.next().to_le_bytes();
        if random.below(8) == 0 {
            block[2] = block[0];
            block[3] = block[1];
        }
    }
    blocks
}

#[test]
#[ignore = "a million blocks of each format at every level: for an optimised build"]
fn random_bc1_to_bc3_blocks_decode_as_the_reference_at_length() {
    let mut random = Random(32);
    for _ in 0..16 {
        for format in [Format::Bc1Rgb, Format::Bc1Rgba, Format::Bc2, Format::Bc3] {
            let blocks = s3tc_blocks(&mut random, format, 1 << 16);
            alike(format, &PROFILES, &blocks, 256);
        }
    }
}

/// `count` blocks of BC4 or BC5 of random bytes, and some with equal
/// endpoints, or with the signed endpoints -127 and -128 in either order.
fn rgtc_blocks(random: &mut Random, format: Format, count: usize) -> Vec<u8> {
    let mut blocks = vec![0; format.block_bytes() * count];
    for block in blocks.as_chunks_mut::<8>().0 {
        *block = random.next().to_le_bytes();
        match random.below(8) {
            0 => block[1] = block[0],
            1 => (block[0], block[1]) = (0x81, 0x80),
            2 => (block[0], block[1]) = (0x80, 0x81),
            _ => {}
        }
    }
    blocks
}

#[test]
#[ignore = "a million blocks of each format at every level: for an optimised build"]
fn random_bc4_and_bc5_blocks_decode_as_the_reference_at_length() {
    let mut random = Random(22);
    for _ in 0..16 {
        for format in [
            Format::Bc4Unorm,
            Format::Bc4Snorm,
            Format::Bc5Unorm,
            Format::Bc5Snorm,
        ] {
            let blocks = rgtc_blocks(&mut random, format, 1 << 16);
            alike(format, &PROFILES, &blocks, 256);
        }
    }
}

/// The numbers of BC6H's modes: a block's low two bits where they are 0 or
/// 1, and its low five bits otherwise.
const BC6H_MODES: [u8; 14] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15];

/// `count` blocks of BC6H: one in four of random bytes, and the rest random
/// but for a mode drawn evenly from the fourteen.
fn bc6h_blocks(random: &mut Random, count: usize) -> Vec<u8> {
    let mut blocks = Vec::with_capacity(16 * count);
    for n in 0..count {
        let mut bytes = random.bytes();
        if n % 4 != 0 {
            let number = BC6H_MODES[random.below(14) as usize];
            let bits = if number < 2 { 3 } else { 31 };
            bytes[0] = (bytes[0] & !bits) | number;
        }
        blocks.extend_from_slice(&bytes);
    }
    blocks
}

#[test]
#[ignore = "four million blocks at every level: for an optimised build"]
fn random_bc6h_blocks_decode_as_the_reference_at_length() {
    let mut random = Random(14);
    for _ in 0..16 {
        let blocks = bc6h_blocks(&mut random, 1 << 18);
        // The profiles say how BC1 to BC5 round.
        for format in [Format::Bc6hUfloat, Format::Bc6hSfloat] {
            alike(format, &[Profile::Exact], &blocks, 256);
        }
    }
}

/// `count` blocks of BC7: one in four of random bytes, whose modes thin out
/// by halves from mode 0, and the rest of a mode drawn evenly.
fn bc7_blocks(random: &mut Random, count: usize) -> Vec<u8> {
    let mut blocks = Vec::with_capacity(16 * count);
    for n in 0..count {
        let bytes = if n % 4 == 0 {
            random.bytes()
        } else {
            // The mode is drawn before the bytes.
            let mode = 1u128 << random.below(8);
            let bits = u128::from_le_bytes(random.bytes());
            ((bits & !(mode - 1)) | mode).to_le_bytes()
        };
        blocks.extend_from_slice(&bytes);
    }
    blocks
}

#[test]
#[ignore = "four million blocks at every level: for an optimised build"]
fn random_bc7_blocks_decode_as_the_reference_at_length() {
    let mut random = Random(7);
    for _ in 0..16 {
        let blocks = bc7_blocks(&mut random, 1 << 18);
        alike(Format::Bc7, &[Profile::Exact], &blocks, 256);
    }
}
