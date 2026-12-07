//! Times the decoder on made-up blocks, a megapixel image at a time, and
//! prints megapixels a second: the least time of many decodes, at each
//! instruction set named.
//!
//! ```text
//! cargo run --release -p pnblock --example decode_speed -- [--size N] [--seconds S] [LEVEL...]
//! ```
//!
//! A level is `best`, `avx512`, `avx2`, `sse4.2`, `neon`, `wasm` or
//! `reference`; with none named, every one the machine has and the
//! reference. The blocks are
//! random bytes under each mode's bit, so every partition and every field
//! value turns up: `mixed` draws the mode of each block evenly from the
//! eight, and the other rows hold one mode each. Pin the process to a
//! core before believing the figures.

use std::time::{Duration, Instant};

use pnblock::{Decoder, Level, PixelFormat, PixelsMut};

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

/// `count` blocks of random bytes, each of the mode `mode` gives its
/// number.
fn blocks(count: usize, seed: u64, mode: impl Fn(u64) -> u32) -> Vec<u8> {
    let mut random = Random(seed);
    let mut all = Vec::with_capacity(16 * count);
    for _ in 0..count {
        let bits = u128::from(random.next()) << 64 | u128::from(random.next());
        let bit = 1u128 << mode(random.next());
        all.extend_from_slice(&((bits & !(bit - 1)) | bit).to_le_bytes());
    }
    all
}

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
    let mut names = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--size" => size = args.next().and_then(|v| v.parse().ok()).expect("a size"),
            "--seconds" => seconds = args.next().and_then(|v| v.parse().ok()).expect("seconds"),
            _ => names.push(arg),
        }
    }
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
    let mut sets = vec![("mixed".to_string(), blocks(count, 1, |r| (r % 8) as u32))];
    for mode in 0..8u32 {
        sets.push((
            format!("mode {mode}"),
            blocks(count, 2 + u64::from(mode), |_| mode),
        ));
    }
    let stride = 4 * size as usize;
    let mut out = vec![0u8; stride * size as usize];
    let megapixels = f64::from(size) * f64::from(size) / 1e6;
    println!("{size} x {size} pixels; megapixels a second, least of the decodes in {seconds} s");
    print!("{:<10}", "");
    for (name, _) in &sets {
        print!("{name:>9}");
    }
    println!();
    for name in &names {
        let Some(decoder) = decoder(name) else {
            println!("{name:<10} not on this machine");
            continue;
        };
        print!("{name:<10}");
        for (_, blocks) in &sets {
            let mut least = Duration::MAX;
            let began = Instant::now();
            while began.elapsed().as_secs_f64() < seconds {
                let start = Instant::now();
                let pixels = PixelsMut::new(&mut out, stride, PixelFormat::Rgba8);
                decoder
                    .decode(blocks, size, size, pixels)
                    .expect("sizes that agree");
                least = least.min(start.elapsed());
            }
            std::hint::black_box(&out);
            print!("{:>9.0}", megapixels / least.as_secs_f64());
        }
        println!();
    }
}
