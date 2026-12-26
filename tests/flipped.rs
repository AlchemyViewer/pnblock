//! Images whose last row is the buffer's first: every decode and every encode
//! of one is that of the same image with its rows turned over.

mod random;

use pnblock::{Decoder, Format, Level, PixelFormat, PixelsMut, Profile};
use random::Random;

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

/// Widths and heights of blocks cut at the right, at the bottom, at both and
/// at neither, of one row of blocks and of more.
const SIZES: [(u32, u32); 7] = [
    (1, 1),
    (5, 3),
    (4, 9),
    (16, 16),
    (21, 8),
    (70, 37),
    (300, 6),
];

impl Random {
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let words = std::iter::repeat_with(|| self.next().to_le_bytes());
        words.flatten().take(len).collect()
    }
}

/// `packed`, rows of `row` bytes, from the last to the first, each with `past`
/// bytes of `fill` after it but for the last.
fn turned(packed: &[u8], row: usize, past: usize, fill: u8) -> Vec<u8> {
    let mut rows: Vec<u8> = Vec::new();
    for (n, line) in packed.rchunks_exact(row).enumerate() {
        if n > 0 {
            rows.resize(rows.len() + past, fill);
        }
        rows.extend_from_slice(line);
    }
    rows
}

/// Every decoder, of every format to every pixel format by every profile, and
/// no byte between the rows is written.
#[test]
fn a_flipped_decode_is_the_upright_one_turned_over() {
    const PROFILES: [Profile; 5] = [
        Profile::Exact,
        Profile::Amd,
        Profile::Apple,
        Profile::Intel,
        Profile::Nvidia,
    ];
    let mut random = Random(1);
    let decoders = Level::available().map(|level| Decoder::at(level).expect("a level it has"));
    let decoders: Vec<Decoder> = decoders
        .chain([Decoder::new(), Decoder::reference()])
        .collect();
    for format in FORMATS {
        for (width, height) in SIZES {
            let len = format.blocks_len(width, height).expect("a small size");
            let mut blocks = random.bytes(len);
            // A few of BC7's reserved mode, which Apple's profile decodes apart.
            blocks.iter_mut().step_by(5 * 16).for_each(|byte| *byte = 0);
            for &pixels in format.pixel_formats() {
                let row = pixels.row_bytes(width).expect("a small size");
                let len = pixels.len(width, height, row).expect("a small size");
                for profile in PROFILES {
                    for decoder in &decoders {
                        let decoder = decoder.with_profile(profile);
                        let what =
                            format!("{format:?} to {pixels:?}, {width} by {height}, {decoder:?}");
                        let mut upright = vec![0; len];
                        let out = PixelsMut::new(&mut upright, width, height, row, pixels);
                        decoder.decode(format, &blocks, out).expect(&what);
                        for past in [0, 7] {
                            let want = turned(&upright, row, past, 0xA5);
                            let mut got = vec![0xA5; want.len()];
                            let out = PixelsMut::new(&mut got, width, height, row + past, pixels);
                            decoder.decode(format, &blocks, out.flipped()).expect(&what);
                            assert!(got == want, "{what}, {past} bytes past");
                        }
                        // Turned over twice, it is upright again.
                        let mut twice = vec![0; len];
                        let out = PixelsMut::new(&mut twice, width, height, row, pixels);
                        let out = out.flipped().flipped();
                        decoder.decode(format, &blocks, out).expect(&what);
                        assert!(twice == upright, "{what}");
                    }
                }
            }
        }
    }
}

/// A flipped buffer is refused as an upright one is, and not written.
#[test]
fn a_flipped_decode_is_refused_as_an_upright_one() {
    let mut pixels = [9; 4 * 8 * 4];
    for (blocks, len, stride) in [(16, 128, 16), (32, 127, 16), (32, 128, 15)] {
        let blocks = &[1; 32][..blocks];
        let mut decode = |flip: bool| {
            let out = PixelsMut::new(&mut pixels[..len], 4, 8, stride, PixelFormat::Rgba8);
            let out = if flip { out.flipped() } else { out };
            pnblock::decode(Format::Bc7, blocks, out)
        };
        let refused = decode(false);
        assert!(refused.is_err());
        assert_eq!(decode(true), refused);
    }
    assert_eq!(pixels, [9; 128]);
    // No image has a row to turn over.
    let none = PixelsMut::new(&mut [], 4, 0, 16, PixelFormat::Rgba8).flipped();
    assert_eq!(pnblock::decode(Format::Bc7, &[], none), Ok(()));
}

#[cfg(feature = "encode")]
mod encodes {
    use pnblock::{Effort, Format, Level, PixelFormat, Pixels, bc6h, bc7, rgtc, s3tc};

    use super::{FORMATS, Random, SIZES, turned};

    const EFFORTS: [Effort; 5] = [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
        Effort::Reference,
    ];

    /// Pixels that ramp down and across, with some noise, alpha of every kind,
    /// and no two rows alike.
    fn image(random: &mut Random, row: usize, height: u32) -> Vec<u8> {
        let mut bytes = random.bytes(row * height as usize);
        for (n, byte) in bytes.iter_mut().enumerate() {
            let (x, y) = (n % row, n / row);
            *byte = (*byte % 24).wrapping_add((x * 3 + y * 11) as u8);
            if n % 4 == 3 && x / 16 % 3 != 0 {
                *byte = [0, 255][x / 16 % 3 - 1];
            }
        }
        bytes
    }

    /// Holds `encode`, of an image and its blocks to a report, to what it makes
    /// of the image turned over in memory.
    fn holds<Report: PartialEq + std::fmt::Debug>(
        format: Format,
        random: &mut Random,
        (width, height): (u32, u32),
        what: &str,
        encode: impl Fn(Pixels<'_>, &mut [u8]) -> Report,
    ) {
        for pixels in [
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
            PixelFormat::Rgb8,
            PixelFormat::R8,
            PixelFormat::Rg8,
            PixelFormat::R16,
            PixelFormat::Rg16,
            PixelFormat::Rgba16f,
            PixelFormat::Rgba32f,
        ] {
            if !format.encodes_from(pixels) {
                continue;
            }
            let row = pixels.row_bytes(width).expect("a small size");
            let upright = image(random, row, height);
            let len = format.blocks_len(width, height).expect("a small size");
            let mut want = vec![0; len];
            let packed = Pixels::packed(&upright, width, height, pixels);
            let report = encode(packed, &mut want);
            for past in [0, 5] {
                let over = turned(&upright, row, past, 0xC3);
                let over = Pixels::new(&over, width, height, row + past, pixels).flipped();
                let mut got = vec![0; len];
                let what = format!("{format:?} from {over:?}, {what}");
                assert_eq!(encode(over, &mut got), report, "{what}");
                assert!(got == want, "{what}");
            }
        }
    }

    /// The efforts for an image of `size`: `Reference` for a small one alone.
    fn efforts(size: (u32, u32)) -> impl Iterator<Item = Effort> {
        EFFORTS
            .into_iter()
            .filter(move |&effort| effort != Effort::Reference || size == (5, 3))
    }

    /// The levels to encode at: each the machine has, and none given, as a
    /// build without `std` may have none of them.
    fn levels() -> impl Iterator<Item = Option<Level>> {
        Level::available().map(Some).chain([None])
    }

    #[test]
    fn a_flipped_encode_to_bc1_to_bc5_is_the_turned_images() {
        let mut random = Random(2);
        for size in SIZES {
            for effort in efforts(size) {
                for format in FORMATS {
                    if let Some(settings) = s3tc::Settings::for_format(format, effort) {
                        let settings = settings.with_threshold(12).with_escalation(Effort::Fast);
                        for level in levels() {
                            let encoder = match level {
                                Some(level) => s3tc::Encoder::at(settings, level).expect("a level"),
                                None => s3tc::Encoder::new(settings),
                            };
                            let what = format!("{encoder:?}");
                            holds(format, &mut random, size, &what, |pixels, blocks| {
                                encoder.encode(pixels, blocks).expect("sizes that agree")
                            });
                        }
                    } else if let Some(settings) = rgtc::Settings::for_format(format, effort) {
                        for level in levels() {
                            let encoder = match level {
                                Some(level) => rgtc::Encoder::at(settings, level).expect("a level"),
                                None => rgtc::Encoder::new(settings),
                            };
                            let what = format!("{encoder:?}");
                            holds(format, &mut random, size, &what, |pixels, blocks| {
                                encoder.encode(pixels, blocks).expect("sizes that agree")
                            });
                        }
                    }
                }
            }
        }
    }

    /// At every effort but the reference search, which is slow: its images are
    /// flipped in the checks of `tests/bc6h_encode/input.rs`.
    #[test]
    fn a_flipped_encode_to_bc6h_is_the_turned_images() {
        let mut random = Random(5);
        for size in SIZES {
            for effort in &EFFORTS[..4] {
                for format in [Format::Bc6hUfloat, Format::Bc6hSfloat] {
                    let settings = bc6h::Settings::for_format(format, *effort).expect("BC6H");
                    for level in levels() {
                        let encoder = match level {
                            Some(level) => bc6h::Encoder::at(settings, level).expect("a level"),
                            None => bc6h::Encoder::new(settings),
                        };
                        let what = format!("{encoder:?}");
                        holds(format, &mut random, size, &what, |pixels, blocks| {
                            encoder.encode(pixels, blocks).expect("sizes that agree")
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn a_flipped_encode_to_bc7_is_the_turned_images() {
        let mut random = Random(3);
        for size in SIZES {
            for effort in efforts(size) {
                let plain = bc7::Settings::new(effort);
                let every = plain
                    .with_threshold(12)
                    .with_escalation(Effort::Fast)
                    .with_alpha_counts(true)
                    .with_exact_extremes(true);
                #[cfg(feature = "unstable-rdo")]
                let every = every.with_rdo(bc7::Rdo::Standard);
                for settings in [plain, every] {
                    for level in levels() {
                        let encoder = match level {
                            Some(level) => bc7::Encoder::at(settings, level).expect("a level"),
                            None => bc7::Encoder::new(settings),
                        };
                        let what = format!("{encoder:?}");
                        holds(Format::Bc7, &mut random, size, &what, |pixels, blocks| {
                            encoder.encode(pixels, blocks).expect("sizes that agree")
                        });
                    }
                }
            }
        }
    }

    /// Images large enough to share, over threads.
    #[test]
    #[cfg(feature = "parallel")]
    fn a_flipped_encode_over_threads_is_the_turned_images() {
        let pool = pnblock::rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build();
        let pool = pool.expect("a pool");
        let mut random = Random(4);
        let size = (513, 517);
        for effort in [Effort::Fast, Effort::Default] {
            let settings = bc7::Settings::new(effort);
            #[cfg(feature = "unstable-rdo")]
            let settings = settings.with_rdo(bc7::Rdo::Standard);
            let encoder = bc7::Encoder::new(settings);
            holds(
                Format::Bc7,
                &mut random,
                size,
                "threads",
                |pixels, blocks| {
                    let job = encoder.job(pixels, blocks).parallel_in(&pool);
                    job.encode().expect("sizes that agree")
                },
            );
            let encoder = s3tc::Encoder::new(s3tc::Settings::bc3(effort));
            holds(
                Format::Bc3,
                &mut random,
                size,
                "threads",
                |pixels, blocks| {
                    let job = encoder.job(pixels, blocks).parallel_in(&pool);
                    job.encode().expect("sizes that agree")
                },
            );
            let encoder = rgtc::Encoder::new(rgtc::Settings::bc5(effort));
            holds(
                Format::Bc5Unorm,
                &mut random,
                size,
                "threads",
                |pixels, blocks| {
                    let job = encoder.job(pixels, blocks).parallel_in(&pool);
                    job.encode().expect("sizes that agree")
                },
            );
            let encoder = bc6h::Encoder::new(bc6h::Settings::bc6h(effort));
            holds(
                Format::Bc6hUfloat,
                &mut random,
                size,
                "threads",
                |pixels, blocks| {
                    let job = encoder.job(pixels, blocks).parallel_in(&pool);
                    job.encode().expect("sizes that agree")
                },
            );
        }
    }
}
