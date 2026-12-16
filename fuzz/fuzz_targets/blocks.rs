//! Decoding any bytes as blocks of any format the crate decodes, to any
//! pixel format it decodes to, by any profile, never panics, gives the
//! same pixels by the fast decoder at every instruction set the machine
//! has as by the reference, and writes nothing outside the image.
//!
//! The input's first four bytes choose the decode: the first, the format;
//! the second, the pixel format among the format's in bits 0-3 and the
//! profile in bits 4-5; the third, the image's width less 1 in bits 0-4
//! and what the stride has over a row in bits 5-7; the fourth, the rows
//! cut from the last row of blocks in bits 0-1 and what the buffer has
//! over the image in bits 2-4. The rest is the blocks, as many whole rows
//! of them as there are.

#![no_main]

mod held;

use libfuzzer_sys::fuzz_target;
use pnblock::{Decoder, Format, Level, PixelsMut, Profile};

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

const PROFILES: [Profile; 4] = [
    Profile::Exact,
    Profile::Intel,
    Profile::Amd,
    Profile::Nvidia,
];

/// The fast decoder as it makes itself, and held to each instruction set
/// level the machine has.
fn fast() -> Vec<Decoder> {
    let mut all = vec![Decoder::new()];
    all.extend(Level::available().filter_map(Decoder::at));
    all
}

fuzz_target!(|data: &[u8]| {
    held::hold(data);
    let [format, choice, shape, cut, blocks @ ..] = data else {
        return;
    };
    let format = FORMATS[usize::from(*format) % FORMATS.len()];
    let formats = format.pixel_formats();
    if formats.is_empty() {
        return;
    }
    let pixels = formats[usize::from(choice & 15) % formats.len()];
    let profile = PROFILES[usize::from(choice >> 4) & 3];
    let width = usize::from(shape & 31) + 1;
    let (across, size) = (width.div_ceil(4), format.block_bytes());
    let down = blocks.len() / (size * across);
    if down == 0 {
        return;
    }
    let blocks = &blocks[..size * across * down];
    let height = 4 * down - usize::from(cut & 3);
    let bytes = pixels.bytes_per_pixel();
    let row = bytes * width;
    let stride = row + bytes * usize::from(shape >> 5);
    let len = stride * (height - 1) + row + usize::from((cut >> 2) & 7);
    let decode = |decoder: Decoder| {
        let mut out = vec![0xD2u8; len];
        let (w, h) = (width as u32, height as u32);
        let to = PixelsMut::new(&mut out, w, h, stride, pixels);
        decoder
            .with_profile(profile)
            .decode(format, blocks, to)
            .expect("sizes that agree");
        out
    };
    let expected = decode(Decoder::reference());
    for (n, &byte) in expected.iter().enumerate() {
        let inside = n / stride < height && n % stride < row;
        assert!(inside || byte == 0xD2, "byte {n} outside the image");
    }
    for decoder in fast() {
        assert_eq!(
            decode(decoder),
            expected,
            "{format:?} to {pixels:?} by {profile:?}, {decoder:?}"
        );
    }
});
