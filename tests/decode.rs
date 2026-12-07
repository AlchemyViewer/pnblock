//! The decoder through the crate's own interface: the sizes it checks,
//! and every decoder alike for any blocks, size, stride and format.

use pnblock::block::Block;
use pnblock::{Decoder, Error, Level, PixelFormat, PixelsMut};
use proptest::prelude::*;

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
        "Decoder { reference: true }"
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
            let pixels = PixelsMut::new(&mut out, stride, format);
            prop_assert_eq!(decoder.decode(&blocks, width, height, pixels), Ok(()));
            prop_assert!(out == expected, "{} at {}x{}, stride {}", name, width, height, stride);
        }
        let mut out = vec![0xE7u8; len];
        let pixels = PixelsMut::new(&mut out, stride, format);
        prop_assert_eq!(pnblock::decode(&blocks, width, height, pixels), Ok(()));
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
            let pixels = PixelsMut::new(&mut out, 20, PixelFormat::Rgba8);
            let error = Error::Blocks {
                width: 5,
                height: 9,
                expected: 96,
                found,
            };
            assert_eq!(decoder.decode(&blocks, 5, 9, pixels), Err(error));
            assert!(out.iter().all(|&byte| byte == 7), "nothing is written");
        }
    }
}

#[test]
fn an_output_too_small_for_the_image_is_refused() {
    let blocks = vec![0x40u8; 96];
    for decoder in decoders() {
        let mut out = vec![7u8; 4 * 5 * 9];
        let pixels = PixelsMut::new(&mut out, 19, PixelFormat::Rgba8);
        let error = Error::Stride {
            width: 5,
            stride: 19,
        };
        assert_eq!(decoder.decode(&blocks, 5, 9, pixels), Err(error));
        // Eight strides and the last row's twenty bytes.
        for stride in [20, 33] {
            let expected = 8 * stride + 20;
            let mut out = vec![7u8; expected - 1];
            let pixels = PixelsMut::new(&mut out, stride, PixelFormat::Rgba8);
            let error = Error::Output {
                expected,
                found: expected - 1,
            };
            assert_eq!(decoder.decode(&blocks, 5, 9, pixels), Err(error));
            assert!(out.iter().all(|&byte| byte == 7), "nothing is written");
            let mut out = vec![7u8; expected];
            let pixels = PixelsMut::new(&mut out, stride, PixelFormat::Rgba8);
            assert_eq!(decoder.decode(&blocks, 5, 9, pixels), Ok(()));
        }
    }
}

#[test]
fn an_image_of_no_pixels_takes_no_blocks_and_writes_nothing() {
    for decoder in decoders() {
        for (width, height) in [(0, 0), (0, 7), (7, 0)] {
            let mut out = [7u8; 8];
            let pixels = PixelsMut::new(&mut out, 0, PixelFormat::Rgba8);
            assert_eq!(decoder.decode(&[], width, height, pixels), Ok(()));
            assert_eq!(out, [7; 8]);
            let pixels = PixelsMut::new(&mut out, 0, PixelFormat::Rgba8);
            let error = decoder.decode(&[0; 16], width, height, pixels);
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
        let pixels = PixelsMut::new(&mut out, 16, PixelFormat::Rgba8);
        let error = decoder.decode(&[], u32::MAX, u32::MAX, pixels);
        // Its blocks alone are 2^64 bytes: more than a `usize` on any
        // target, so the size never reaches the comparison with the
        // blocks given.
        let too_large = Error::TooLarge {
            width: u32::MAX,
            height: u32::MAX,
        };
        assert_eq!(error, Err(too_large));
        assert!(too_large.to_string().contains("4294967295"));
    }
}
