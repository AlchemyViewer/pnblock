//! The digests that the Node tests hold the package to, `digests.txt`,
//! taken here from the Rust API on the machine the test runs on: what the
//! package decodes and encodes is what the native library does.
//!
//! Each line is a case's name and the FNV-1a digest of what it gives. The
//! blocks, the pixels and the names are made here as `common.mjs` makes
//! them. A change to what the encoder writes moves the encodes' lines:
//! `PNBLOCK_BLESS=1 cargo test --package pnblock-wasm --features
//! unstable-rdo` writes the file again.
//!
//! The file holds the cases of RDO too, so the test needs the package's
//! `unstable-rdo` feature.
#![cfg(feature = "unstable-rdo")]

use std::env;
use std::fmt::Write as _;
use std::fs;

use pnblock::bc6h;
use pnblock::bc7::{Encoder, Mode, Rdo, Report, Settings};
use pnblock::rgtc::{self, Channel};
use pnblock::s3tc;
use pnblock::{Decoder, Effort, Format, Metric, PixelFormat, Pixels, PixelsMut, Profile};

/// The images' size, whose last blocks reach past both edges.
const WIDTH: u32 = 125;
const HEIGHT: u32 = 67;

const FORMATS: [(&str, Format); 11] = [
    ("bc1-rgb-unorm", Format::Bc1Rgb),
    ("bc1-rgba-unorm", Format::Bc1Rgba),
    ("bc2-rgba-unorm", Format::Bc2),
    ("bc3-rgba-unorm", Format::Bc3),
    ("bc4-r-unorm", Format::Bc4Unorm),
    ("bc4-r-snorm", Format::Bc4Snorm),
    ("bc5-rg-unorm", Format::Bc5Unorm),
    ("bc5-rg-snorm", Format::Bc5Snorm),
    ("bc6h-rgb-ufloat", Format::Bc6hUfloat),
    ("bc6h-rgb-float", Format::Bc6hSfloat),
    ("bc7-rgba-unorm", Format::Bc7),
];

const PIXEL_FORMATS: [(&str, PixelFormat); 10] = [
    ("r8", PixelFormat::R8),
    ("rg8", PixelFormat::Rg8),
    ("rgba8", PixelFormat::Rgba8),
    ("bgra8", PixelFormat::Bgra8),
    ("r16", PixelFormat::R16),
    ("rg16", PixelFormat::Rg16),
    ("rgba16f", PixelFormat::Rgba16f),
    ("rgba32f", PixelFormat::Rgba32f),
    ("r32f", PixelFormat::R32f),
    ("rg32f", PixelFormat::Rg32f),
];

/// The pixels that BC1 to BC6H are encoded from.
const SOURCES: [(&str, PixelFormat); 9] = [
    ("rgba8", PixelFormat::Rgba8),
    ("bgra8", PixelFormat::Bgra8),
    ("rgb8", PixelFormat::Rgb8),
    ("r8", PixelFormat::R8),
    ("rg8", PixelFormat::Rg8),
    ("r16", PixelFormat::R16),
    ("rg16", PixelFormat::Rg16),
    ("rgba16f", PixelFormat::Rgba16f),
    ("rgba32f", PixelFormat::Rgba32f),
];

const PROFILES: [(&str, Profile); 5] = [
    ("exact", Profile::Exact),
    ("amd", Profile::Amd),
    ("intel", Profile::Intel),
    ("nvidia", Profile::Nvidia),
    ("apple", Profile::Apple),
];

const EFFORTS: [(&str, Effort); 4] = [
    ("fastest", Effort::Fastest),
    ("faster", Effort::Faster),
    ("fast", Effort::Fast),
    ("default", Effort::Default),
];

/// Marsaglia's xorshift of 32 bits, which JavaScript's bitwise operators
/// also give.
struct Random(u32);

impl Random {
    fn next(&mut self) -> [u8; 4] {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0.to_le_bytes()
    }
}

/// FNV-1a of `data`.
fn digest(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Random blocks for an image of `format`, in every mode where it has
/// them: BC6H's are its lowest 5 bits, and BC7's the lowest bit set of its
/// first byte, or none.
fn blocks(format: Format) -> Vec<u8> {
    let mut random = Random(0x2545_f491);
    let size = format.block_bytes();
    let len = format.blocks_len(WIDTH, HEIGHT).expect("a small image");
    let mut blocks: Vec<u8> = (0..len).map(|_| random.next()[3]).collect();
    for (n, block) in blocks.chunks_exact_mut(size).enumerate() {
        if format.is_float() {
            block[0] = (block[0] & 0xe0) | (n % 32) as u8;
        } else if format == Format::Bc7 {
            let mode = n % 9;
            let first = (u32::from(block[0]) << (mode + 1)) | (1 << mode);
            block[0] = (first & 0xff) as u8;
        }
    }
    blocks
}

/// An RGBA image with blocks of every kind an encode treats apart: smooth
/// and noisy, opaque, cut out and blended, of one colour, grey, and of two
/// colours.
fn image() -> Vec<u8> {
    let mut random = Random(0x9e37_79b9);
    let mut pixels = Vec::new();
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let noise = random.next();
            let (column, row) = (x / 4, y / 4);
            let smooth = [
                (x * 2 + u32::from(noise[0] & 3)) as u8,
                (y * 3 + u32::from(noise[1] & 3)) as u8,
                (x + y + u32::from(noise[2] & 3)) as u8,
                255,
            ];
            let [r, g, b, _] = smooth;
            pixels.extend(match (column + 3 * row) % 8 {
                1 => [r, g, b, if (x + 2 * y) % 3 == 0 { 0 } else { 255 }],
                2 => [r, g, b, (x * 16 + y * 8) as u8],
                3 => {
                    let flat = [(column * 7) as u8, (row * 11) as u8, 90];
                    let alpha = [255, 0, 96][(column % 3) as usize];
                    [flat[0], flat[1], flat[2], alpha]
                }
                4 => [noise[0], noise[1], noise[2], 255],
                5 => [g, g, g, 255],
                6 if (x ^ y) & 1 == 0 => [200, 30, 60, 255],
                6 => [20, 130, 240, 255],
                // Clear throughout, whatever its colours: over a threshold
                // only where they count.
                7 if column % 2 == 0 => [noise[0], noise[1], noise[2], 0],
                7 => noise,
                _ => smooth,
            });
        }
    }
    pixels
}

/// Every option an encode takes, by the name `common.mjs` gives the case.
fn settings(effort: Effort) -> [(&'static str, Settings); 13] {
    let plain = Settings::new(effort);
    let counted = plain.with_threshold(16);
    [
        ("plain", plain),
        ("perceptual", plain.with_metric(Metric::Perceptual)),
        (
            "light weights",
            plain.with_metric(Metric::Weights([30, 59, 11, 100])),
        ),
        (
            "heavy weights",
            plain.with_metric(Metric::Weights([299, 587, 114, 1000])),
        ),
        ("no alpha", plain.with_metric(Metric::Weights([1, 1, 1, 0]))),
        ("rdo", plain.with_rdo(Rdo::Standard)),
        ("rdo of a normal map", plain.with_rdo(Rdo::NormalMap)),
        ("threshold", counted),
        ("escalation", counted.with_escalation(Effort::Default)),
        (
            "clear colour ignored",
            counted.with_clear_color_ignored(true),
        ),
        ("alpha counts", plain.with_alpha_counts(true)),
        ("exact extremes", plain.with_exact_extremes(true)),
        (
            "every option",
            counted
                .with_metric(Metric::Perceptual)
                .with_rdo(Rdo::Standard)
                .with_escalation(Effort::Fast)
                .with_clear_color_ignored(true)
                .with_alpha_counts(true)
                .with_exact_extremes(true),
        ),
    ]
}

/// `report` in bytes: its sums and modes, then each count after a byte that
/// says whether it was made.
fn report_bytes(report: &Report) -> Vec<u8> {
    let modes = (0..8).filter_map(Mode::new).map(|m| report.blocks_of(m));
    let mut bytes: Vec<u8> = [report.error(), report.worst(), report.pixels()]
        .into_iter()
        .chain(modes)
        .flat_map(u64::to_le_bytes)
        .collect();
    let alpha = report.alpha();
    for count in [
        report.over(),
        alpha.map(|alpha| alpha.clear()),
        alpha.map(|alpha| alpha.opaque()),
        alpha.map(|alpha| alpha.partial()),
        report.rewritten(),
    ] {
        bytes.push(u8::from(count.is_some()));
        bytes.extend(count.unwrap_or(0).to_le_bytes());
    }
    bytes
}

/// The bits of a half float, from 16 bits that count up from the least to the
/// greatest: from 0, or where it is `signed` from below 0. The furthest from
/// 0 are infinity and NaN.
fn half(value: u16, signed: bool) -> u16 {
    match (signed, value >> 15) {
        (false, _) => value >> 1,
        (true, 0) => !value,
        (true, _) => value & 0x7fff,
    }
}

/// The bits of a single float with the sign, exponent and mantissa of the
/// half float `bits`, and `low` below its last bit. Where that is infinity or
/// NaN, this is a number too large for a half float.
fn single(bits: u16, low: u8) -> u32 {
    let sign = u32::from(bits >> 15) << 31;
    let size = (u32::from(bits & 0x7fff) << 13) | (u32::from(low) << 5);
    sign | (size + (112 << 23))
}

/// The RGBA `image` as pixels of `format`, whose channels are its first. A
/// value of 16 bits has another channel for its low byte: red has blue, and
/// green alpha. A `signed` value has its top bit flipped, so that 0 becomes
/// the least there is. A float has the channel after its own.
fn converted(image: &[u8], format: PixelFormat, signed: bool) -> Vec<u8> {
    let top = if signed { 0x80 } else { 0 };
    let (image, _) = image.as_chunks::<4>();
    let convert = |&[r, g, b, a]: &[u8; 4]| match format {
        PixelFormat::Bgra8 => vec![b, g, r, a],
        PixelFormat::Rgb8 => vec![r, g, b],
        PixelFormat::R8 => vec![r ^ top],
        PixelFormat::Rg8 => vec![r ^ top, g ^ top],
        PixelFormat::R16 => vec![b, r ^ top],
        PixelFormat::Rg16 => vec![b, r ^ top, a, g ^ top],
        PixelFormat::Rgba16f | PixelFormat::Rgba32f => [[r, g], [g, b], [b, a], [a, r]]
            .into_iter()
            .flat_map(|value| {
                let bits = half(u16::from_be_bytes(value), signed);
                match format {
                    PixelFormat::Rgba16f => bits.to_le_bytes().to_vec(),
                    _ => single(bits, a).to_le_bytes().to_vec(),
                }
            })
            .collect(),
        _ => vec![r, g, b, a],
    };
    image.iter().flat_map(convert).collect()
}

/// Every option an encode of BC1, BC2 or BC3 takes, by the name `common.mjs`
/// gives the case, but for the perceptual metric: its weights may be tuned
/// again.
fn s3tc_settings(plain: s3tc::Settings) -> Vec<(&'static str, s3tc::Settings)> {
    let light = Metric::Weights([30, 59, 11, 100]);
    let heavy = Metric::Weights([299, 587, 114, 1000]);
    let counted = plain.with_threshold(8);
    let every = counted.with_metric(light).with_escalation(Effort::Fast);
    let mut settings = vec![
        ("plain", plain),
        ("light weights", plain.with_metric(light)),
        ("heavy weights", plain.with_metric(heavy)),
        ("threshold", counted),
        ("escalation", counted.with_escalation(Effort::Default)),
    ];
    let clear = ("clear colour ignored", plain.with_clear_color_ignored(true));
    let every = match plain.format() {
        Format::Bc1Rgb => {
            settings.push(("black", plain.with_black(true)));
            every.with_black(true)
        }
        Format::Bc1Rgba => {
            settings.push(("alpha cutoff", plain.with_alpha_cutoff(200)));
            every.with_alpha_cutoff(200)
        }
        Format::Bc2 => {
            settings.push(clear);
            every.with_clear_color_ignored(true)
        }
        _ => {
            settings.push(clear);
            settings.push(("exact extremes", plain.with_exact_extremes(true)));
            every
                .with_clear_color_ignored(true)
                .with_exact_extremes(true)
        }
    };
    settings.push(("every option", every));
    settings
}

/// The `report` of an encode to `format`, BC1, BC2 or BC3, in bytes: its
/// PSNR, the sums and counts that the package gives of the format, then the
/// blocks over a threshold after a byte that says whether they were counted.
fn s3tc_report_bytes(format: Format, report: &s3tc::Report) -> Vec<u8> {
    let bc1 = matches!(format, Format::Bc1Rgb | Format::Bc1Rgba);
    let mut counts = vec![report.error(), report.worst(), report.pixels()];
    if bc1 {
        counts.push(report.transparent());
    }
    counts.push(report.blocks());
    if bc1 {
        counts.extend([s3tc::Mode::Four, s3tc::Mode::Three].map(|mode| report.blocks_of(mode)));
    }
    if format == Format::Bc3 {
        let modes = [rgtc::Mode::Eight, rgtc::Mode::Six];
        counts.extend(modes.map(|mode| report.alpha_blocks_of(mode)));
    }
    let mut bytes = report.psnr().to_le_bytes().to_vec();
    bytes.extend(counts.into_iter().flat_map(u64::to_le_bytes));
    bytes.push(u8::from(report.over().is_some()));
    bytes.extend(report.over().unwrap_or(0).to_le_bytes());
    bytes
}

/// Every option an encode of BC4 or BC5 takes, by the name `common.mjs`
/// gives the case; those that choose a channel only where the pixels are of
/// `colors`.
fn rgtc_settings(plain: rgtc::Settings, colors: bool) -> Vec<(&'static str, rgtc::Settings)> {
    let mut settings = vec![
        ("plain", plain),
        ("exact extremes", plain.with_exact_extremes(true)),
    ];
    if colors && plain.format() == Format::Bc4Unorm {
        settings.extend([
            ("green", plain.with_channel(Channel::Green)),
            ("blue", plain.with_channel(Channel::Blue)),
            ("alpha", plain.with_channel(Channel::Alpha)),
        ]);
    }
    settings
}

/// The `report` of a BC4 or BC5 encode in bytes: its floats, then its
/// counts.
fn rgtc_report_bytes(report: &rgtc::Report) -> Vec<u8> {
    let floats = [report.error(), report.worst(), report.psnr()];
    let counts = [
        report.pixels(),
        report.blocks(),
        report.blocks_of(rgtc::Mode::Eight),
        report.blocks_of(rgtc::Mode::Six),
    ];
    let floats = floats.into_iter().flat_map(f64::to_le_bytes);
    floats
        .chain(counts.into_iter().flat_map(u64::to_le_bytes))
        .collect()
}

/// The `report` of a BC6H encode in bytes: its floats, then its counts.
fn bc6h_report_bytes(report: &bc6h::Report) -> Vec<u8> {
    let floats = [report.error(), report.worst(), report.psnr()];
    let counts = [report.pixels(), report.blocks()];
    let floats = floats.into_iter().flat_map(f64::to_le_bytes);
    floats
        .chain(counts.into_iter().flat_map(u64::to_le_bytes))
        .collect()
}

/// Every case, a line each.
fn lines() -> String {
    let mut lines = String::new();
    let mut add = |name: &str, data: &[u8]| {
        writeln!(lines, "{name}: {:016x}", digest(data)).expect("a String takes any line");
    };
    for (from, format) in FORMATS {
        let blocks = blocks(format);
        for (to, pixels) in PIXEL_FORMATS {
            if !format.decodes_to(pixels) {
                continue;
            }
            let row = pixels.row_bytes(WIDTH).expect("a small image");
            let mut out = vec![0; pixels.len(WIDTH, HEIGHT, row).expect("a small image")];
            for (by, profile) in PROFILES {
                Decoder::new()
                    .with_profile(profile)
                    .decode(
                        format,
                        &blocks,
                        PixelsMut::new(&mut out, WIDTH, HEIGHT, row, pixels),
                    )
                    .expect("sizes that agree");
                add(&format!("decode {from} to {to}, {by}"), &out);
            }
        }
    }
    let image = image();
    add("the image", &image);
    for (name, effort) in EFFORTS {
        for (option, settings) in settings(effort) {
            let pixels = Pixels::rgba8(&image, WIDTH, HEIGHT, 4 * WIDTH as usize);
            let len = Format::Bc7.blocks_len(WIDTH, HEIGHT);
            let mut written = vec![0; len.expect("a small image")];
            let report = Encoder::new(settings)
                .encode(pixels, &mut written)
                .expect("sizes that agree");
            written.extend(report_bytes(&report));
            add(&format!("encode {name}, {option}"), &written);
        }
    }
    for (to, format) in FORMATS {
        for (from, source) in SOURCES {
            if !format.encodes_from(source) {
                continue;
            }
            let image = converted(&image, source, format.is_signed());
            let pixels = Pixels::packed(&image, WIDTH, HEIGHT, source);
            for (name, effort) in EFFORTS {
                if let Some(plain) = s3tc::Settings::for_format(format, effort) {
                    for (option, settings) in s3tc_settings(plain) {
                        let (mut written, report) = s3tc::Encoder::new(settings)
                            .encode_to_vec(pixels)
                            .expect("sizes that agree");
                        written.extend(s3tc_report_bytes(format, &report));
                        add(
                            &format!("encode {to} from {from}, {name}, {option}"),
                            &written,
                        );
                    }
                }
                if let Some(plain) = bc6h::Settings::for_format(format, effort) {
                    let (mut written, report) = bc6h::Encoder::new(plain)
                        .encode_to_vec(pixels)
                        .expect("sizes that agree");
                    written.extend(bc6h_report_bytes(&report));
                    add(&format!("encode {to} from {from}, {name}, plain"), &written);
                }
                let Some(plain) = rgtc::Settings::for_format(format, effort) else {
                    continue;
                };
                for (option, settings) in rgtc_settings(plain, source.channels() > 2) {
                    let (mut written, report) = rgtc::Encoder::new(settings)
                        .encode_to_vec(pixels)
                        .expect("sizes that agree");
                    written.extend(rgtc_report_bytes(&report));
                    add(
                        &format!("encode {to} from {from}, {name}, {option}"),
                        &written,
                    );
                }
            }
        }
    }
    lines
}

#[test]
fn the_packages_digests_are_the_rust_apis() {
    let lines = lines();
    if env::var_os("PNBLOCK_BLESS").is_some() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/digests.txt");
        fs::write(path, &lines).expect("the file can be written");
        return;
    }
    let held = include_str!("digests.txt");
    for (now, held) in lines.lines().zip(held.lines()) {
        assert_eq!(now, held, "PNBLOCK_BLESS=1 writes digests.txt again");
    }
    assert_eq!(lines.lines().count(), held.lines().count());
}
