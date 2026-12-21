//! Times a BC7 encode on rayon pools of a few sizes against the same encode
//! on one thread, and checks that every encode writes the same blocks and
//! report.
//!
//! ```text
//! cargo run --release --features parallel --example encode_threads -- [OPTION...] FILE.png
//! ```
//!
//! - `--threads LIST`: the pools to time, by their number of threads,
//!   separated by commas (`4,8,16` unless you say).
//! - `--rounds N`: the timed rounds, after one to warm up (5 unless you
//!   say). Each round runs every encode once, so they all see the machine
//!   alike.
//!
//! It times `Fastest` and `Default`, and each with RDO too where the build
//! has it (`--features parallel,unstable-rdo`). Each line gives the least
//! and the median time in milliseconds, megapixels a second at the least
//! time, and how many times faster than one thread that is. Pin the process
//! to whole cores before believing the times: threads that share a core
//! share its vector units.

use std::fs::File;
use std::io::BufReader;
use std::process::ExitCode;
use std::time::Instant;

#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{Encoder, Settings};
use pnblock::rayon::{ThreadPool, ThreadPoolBuilder};
use pnblock::{Effort, Format, Pixels};

/// What the example is run with, for its errors.
const USAGE: &str = "usage: encode_threads [--threads LIST] [--rounds N] FILE.png";

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (mut file, mut rounds, mut threads) = (None, 5usize, vec![4usize, 8, 16]);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rounds" => match args.next().and_then(|n| n.parse().ok()) {
                Some(n) if n > 0 => rounds = n,
                _ => return usage("--rounds takes a number over 0"),
            },
            "--threads" => {
                let list = args.next().unwrap_or_default();
                match list
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()
                {
                    Ok(list) if list.iter().all(|&t| t > 0) => threads = list,
                    _ => return usage("--threads takes numbers over 0, separated by commas"),
                }
            }
            _ if file.is_none() && !arg.starts_with("--") => file = Some(arg),
            _ => return usage(&format!("unknown argument {arg}")),
        }
    }
    let Some(file) = file else {
        return usage("no file given");
    };
    let (rgba, width, height) = match load(&file) {
        Ok(image) => image,
        Err(error) => {
            eprintln!("{file}: {error}");
            return ExitCode::FAILURE;
        }
    };
    let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
    let len = Format::Bc7
        .blocks_len(width, height)
        .expect("an image this platform holds");
    let megapixels = f64::from(width) * f64::from(height) / 1e6;
    let mut pools = Vec::new();
    for &t in &threads {
        match ThreadPoolBuilder::new().num_threads(t).build() {
            Ok(pool) => pools.push((t, pool)),
            Err(error) => {
                eprintln!("a pool of {t} threads: {error}");
                return ExitCode::FAILURE;
            }
        }
    }
    println!("{file}: {width}x{height}");
    println!("setting\tthreads\tleast ms\tmedian ms\tMP/s\tspeed-up");
    let settings = [
        ("fastest", Settings::new(Effort::Fastest)),
        ("default", Settings::new(Effort::Default)),
        #[cfg(feature = "unstable-rdo")]
        (
            "fastest+rdo",
            Settings::new(Effort::Fastest).with_rdo(Rdo::Standard),
        ),
        #[cfg(feature = "unstable-rdo")]
        (
            "default+rdo",
            Settings::new(Effort::Default).with_rdo(Rdo::Standard),
        ),
    ];
    for (name, settings) in settings {
        let encoder = Encoder::new(settings);
        let mut want = vec![0u8; len];
        let report = encoder.encode(pixels, &mut want).expect("a checked image");
        // One thread, then each pool.
        let mut columns: Vec<(String, Option<&ThreadPool>, Vec<f64>)> =
            vec![("1".to_string(), None, Vec::new())];
        for (t, pool) in &pools {
            columns.push((t.to_string(), Some(pool), Vec::new()));
        }
        let mut blocks = vec![0u8; len];
        for round in 0..=rounds {
            for (label, pool, times) in &mut columns {
                let start = Instant::now();
                let got = match pool {
                    None => encoder.encode(pixels, &mut blocks),
                    Some(pool) => encoder.job(pixels, &mut blocks).parallel_in(pool).encode(),
                }
                .expect("a checked image");
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if got != report || blocks != want {
                    eprintln!("{name} on {label} threads wrote other blocks or another report");
                    return ExitCode::FAILURE;
                }
                if round > 0 {
                    times.push(ms);
                }
            }
        }
        let one = least(&columns[0].2);
        for (label, _, times) in &columns {
            let least = least(times);
            println!(
                "{name}\t{label}\t{least:.2}\t{:.2}\t{:.1}\t{:.2}",
                median(times),
                megapixels / least * 1e3,
                one / least,
            );
        }
    }
    ExitCode::SUCCESS
}

/// Prints `problem` and the usage, and gives the failure.
fn usage(problem: &str) -> ExitCode {
    eprintln!("{problem}\n{USAGE}");
    ExitCode::FAILURE
}

fn least(times: &[f64]) -> f64 {
    times.iter().copied().fold(f64::INFINITY, f64::min)
}

fn median(times: &[f64]) -> f64 {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

/// The image in `path` as RGBA, with its width and height.
fn load(path: &str) -> Result<(Vec<u8>, u32, u32), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let size = reader.output_buffer_size().ok_or("too large")?;
    let mut data = vec![0; size];
    let frame = reader.next_frame(&mut data).map_err(|e| e.to_string())?;
    let channels = frame.color_type.samples();
    let pixels = frame.width as usize * frame.height as usize;
    let mut rgba = Vec::with_capacity(4 * pixels);
    for pixel in data[..channels * pixels].chunks_exact(channels) {
        rgba.extend_from_slice(&match *pixel {
            [grey] => [grey, grey, grey, 255],
            [grey, alpha] => [grey, grey, grey, alpha],
            [red, green, blue] => [red, green, blue, 255],
            [red, green, blue, alpha] => [red, green, blue, alpha],
            _ => return Err("an unexpected count of channels".to_string()),
        });
    }
    Ok((rgba, frame.width, frame.height))
}
