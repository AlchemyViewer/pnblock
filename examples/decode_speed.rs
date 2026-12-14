//! Times the decoder on made-up blocks, a megapixel image at a time, and
//! prints megapixels a second: the least time of many decodes, at each
//! instruction set named.
//!
//! ```text
//! cargo run --release -p pnblock --example decode_speed -- [--format F] [--pixels P] [--profile R] [--size N] [--seconds S] [LEVEL...]
//! ```
//!
//! A format is `bc1rgb`, `bc1rgba`, `bc2`, `bc3`, `bc4unorm`, `bc4snorm`,
//! `bc5unorm`, `bc5snorm`, `bc6hufloat`, `bc6hsfloat` or `bc7`, the
//! default. A pixel format is `rgba8`, `bgra8`, `r8`, `rg8`, `r16`,
//! `rg16`, `rgba16f`, `rgba32f`, `r32f` or `rg32f`; the default is the one
//! that keeps all a format's blocks hold ([`Format::pixel_format`]). A
//! format that does not decode to the pixel format is reported and not
//! timed. A profile is `exact`, the default, `intel`, `amd` or `nvidia`.
//!
//! A level is `best`, `avx512`, `avx2`, `sse4.2`, `neon`, `wasm` or
//! `reference`; with none named, every one the machine has and the
//! reference. The blocks are random bytes. BC7's are random under each
//! mode's bit, so every partition and every field value turns up: `mixed`
//! draws the mode of each block evenly from the eight, and the other rows
//! hold one mode each. BC6H's `mixed` draws each block's mode evenly from
//! the fourteen. Pin the process to a core before believing the figures.

use std::time::{Duration, Instant};

use pnblock::{Decoder, Format, Level, PixelFormat, PixelsMut, Profile};

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// `count` BC7 blocks of random bytes, each of the mode `mode` gives its
/// number.
fn bc7_blocks(count: usize, seed: u64, mode: impl Fn(u64) -> u32) -> Vec<u8> {
    let mut random = Random(seed);
    let mut all = Vec::with_capacity(16 * count);
    for _ in 0..count {
        let bits = u128::from(random.next()) << 64 | u128::from(random.next());
        let bit = 1u128 << mode(random.next());
        all.extend_from_slice(&((bits & !(bit - 1)) | bit).to_le_bytes());
    }
    all
}

/// BC6H's mode numbers.
const BC6H_MODES: [u8; 14] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15];

/// `count` BC6H blocks of random bytes, each of a mode drawn evenly from
/// the fourteen.
fn bc6h_blocks(count: usize, seed: u64) -> Vec<u8> {
    let mut random = Random(seed);
    let mut all = Vec::with_capacity(16 * count);
    for _ in 0..count {
        let mut bytes = (u128::from(random.next()) << 64 | u128::from(random.next())).to_le_bytes();
        let number = BC6H_MODES[(random.next() % 14) as usize];
        let bits = if number < 2 { 3 } else { 31 };
        bytes[0] = (bytes[0] & !bits) | number;
        all.extend_from_slice(&bytes);
    }
    all
}

/// `count` blocks of `bytes` random bytes each.
fn random_blocks(count: usize, bytes: usize, seed: u64) -> Vec<u8> {
    let mut random = Random(seed);
    let mut all = Vec::with_capacity(bytes * count + 8);
    while all.len() < bytes * count {
        all.extend_from_slice(&random.next().to_le_bytes());
    }
    all.truncate(bytes * count);
    all
}

/// The formats by the names the command line takes.
const FORMATS: [(&str, Format); 11] = [
    ("bc1rgb", Format::Bc1Rgb),
    ("bc1rgba", Format::Bc1Rgba),
    ("bc2", Format::Bc2),
    ("bc3", Format::Bc3),
    ("bc4unorm", Format::Bc4Unorm),
    ("bc4snorm", Format::Bc4Snorm),
    ("bc5unorm", Format::Bc5Unorm),
    ("bc5snorm", Format::Bc5Snorm),
    ("bc6hufloat", Format::Bc6hUfloat),
    ("bc6hsfloat", Format::Bc6hSfloat),
    ("bc7", Format::Bc7),
];

/// The pixel formats by the names the command line takes.
const PIXELS: [(&str, PixelFormat); 10] = [
    ("rgba8", PixelFormat::Rgba8),
    ("bgra8", PixelFormat::Bgra8),
    ("r8", PixelFormat::R8),
    ("rg8", PixelFormat::Rg8),
    ("r16", PixelFormat::R16),
    ("rg16", PixelFormat::Rg16),
    ("rgba16f", PixelFormat::Rgba16f),
    ("rgba32f", PixelFormat::Rgba32f),
    ("r32f", PixelFormat::R32f),
    ("rg32f", PixelFormat::Rg32f),
];

/// The profiles by the names the command line takes.
const PROFILES: [(&str, Profile); 4] = [
    ("exact", Profile::Exact),
    ("intel", Profile::Intel),
    ("amd", Profile::Amd),
    ("nvidia", Profile::Nvidia),
];

/// The levels by the names the command line takes.
const LEVELS: [(&str, Level); 5] = [
    ("avx512", Level::Avx512),
    ("avx2", Level::Avx2),
    ("sse4.2", Level::Sse4_2),
    ("neon", Level::Neon),
    ("wasm", Level::WasmSimd128),
];

/// The decoder `name` asks for, where the machine has it.
fn decoder(name: &str) -> Option<Decoder> {
    match name {
        "best" => Some(Decoder::new()),
        "reference" => Some(Decoder::reference()),
        _ => {
            let (_, level) = LEVELS.iter().find(|(named, _)| *named == name)?;
            Decoder::at(*level)
        }
    }
}

fn main() {
    let mut size = 1024u32;
    let mut seconds = 1.0f64;
    let (mut format, mut pixels) = ("bc7".to_string(), None);
    let mut profile = "exact".to_string();
    let mut names = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--size" => size = args.next().and_then(|v| v.parse().ok()).expect("a size"),
            "--seconds" => seconds = args.next().and_then(|v| v.parse().ok()).expect("seconds"),
            "--format" => format = args.next().expect("a format"),
            "--pixels" => pixels = Some(args.next().expect("a pixel format")),
            "--profile" => profile = args.next().expect("a profile"),
            _ => names.push(arg),
        }
    }
    let (_, format) = *FORMATS
        .iter()
        .find(|(name, _)| *name == format)
        .expect("a format of those named");
    let (_, profile) = *PROFILES
        .iter()
        .find(|(name, _)| *name == profile)
        .expect("a profile of those named");
    let pixels = pixels.map_or(format.pixel_format(), |pixels| {
        let (_, pixels) = PIXELS
            .iter()
            .find(|(name, _)| *name == pixels)
            .expect("a pixel format of those named");
        *pixels
    });
    if names.is_empty() {
        let has: Vec<Level> = Level::available().collect();
        names = LEVELS
            .iter()
            .filter(|(_, level)| has.contains(level))
            .map(|(name, _)| (*name).to_string())
            .collect();
        names.push("reference".to_string());
    }
    let count = (size as usize).div_ceil(4).pow(2);
    let sets = if format == Format::Bc7 {
        let mut sets = vec![(
            "mixed".to_string(),
            bc7_blocks(count, 1, |r| (r % 8) as u32),
        )];
        for mode in 0..8u32 {
            sets.push((
                format!("mode {mode}"),
                bc7_blocks(count, 2 + u64::from(mode), |_| mode),
            ));
        }
        sets
    } else if format.is_float() {
        // Random bytes are of modes 0 and 1 half the time.
        vec![
            ("random".to_string(), random_blocks(count, 16, 1)),
            ("mixed".to_string(), bc6h_blocks(count, 2)),
        ]
    } else {
        let blocks = random_blocks(count, format.block_bytes(), 1);
        vec![("random".to_string(), blocks)]
    };
    let stride = pixels.row_bytes(size).expect("a row a usize holds");
    let len = pixels
        .len(size, size, stride)
        .expect("pixels a usize holds");
    let mut out = vec![0u8; len];
    let check = PixelsMut::new(&mut out, stride, pixels);
    if let Err(error) = Decoder::reference().decode(format, &sets[0].1, size, size, check) {
        println!("{format:?} to {pixels:?}: {error}");
        return;
    }
    let megapixels = f64::from(size) * f64::from(size) / 1e6;
    println!(
        "{size} x {size} pixels, {format:?} to {pixels:?} by {profile:?}; megapixels a second, least of the decodes in {seconds} s"
    );
    print!("{:<10}", "");
    for (name, _) in &sets {
        print!("{name:>9}");
    }
    println!();
    for name in &names {
        let Some(decoder) = decoder(name).map(|decoder| decoder.with_profile(profile)) else {
            println!("{name:<10} not on this machine");
            continue;
        };
        print!("{name:<10}");
        for (_, blocks) in &sets {
            let mut least = Duration::MAX;
            let began = Instant::now();
            while began.elapsed().as_secs_f64() < seconds {
                let start = Instant::now();
                let to = PixelsMut::new(&mut out, stride, pixels);
                decoder
                    .decode(format, blocks, size, size, to)
                    .expect("sizes that agree");
                least = least.min(start.elapsed());
            }
            std::hint::black_box(&out);
            print!("{:>9.0}", megapixels / least.as_secs_f64());
        }
        println!();
    }
}
