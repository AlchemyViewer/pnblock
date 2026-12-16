//! Encodes PNG files to BC7 and prints what came of each: the time,
//! megapixels a second, PSNR against the pixels handed in, the worst block
//! and the count of blocks by mode.
//!
//! ```text
//! cargo run --release -p pnblock --example encode_quality -- [--effort E] [--crop N] [--mode M] [--weights R,G,B,A] FILE.png...
//! ```
//!
//! `--effort` is `fast`, `default` or `reference` (the reference unless
//! told). `--crop N` takes the middle N by N pixels of a larger image,
//! since the reference effort takes milliseconds a block. `--mode M` codes every
//! block in mode M alone, at its best partition or rotation, in place of
//! the search of all eight (an image with alpha takes modes 4 to 7 only).
//! `--weights` sets what a unit of squared error counts for in each
//! channel; `1,1,1,0` says alpha is not looked at, which frees an opaque
//! block's P-bits. An image with an alpha channel is encoded from RGBA,
//! one without from RGB. PSNR is over the colour channels, and over alpha apart where
//! there is one; the error is measured here by decoding the blocks, and
//! checked against the encoder's own report. The last column is a digest
//! of the blocks (FNV-1a, 64 bits), to compare builds and machines by: the
//! same pixels make the same bytes everywhere. Pin the process to a core
//! before believing the times.

use std::fs::File;
use std::io::BufReader;
use std::time::Instant;

use pnblock::bc7::{Block, Choice, Mode};
use pnblock::{
    Decoder, Effort, Encoder, Format, Metric, PixelFormat, Pixels, PixelsMut, Report, Settings,
};

/// An image as RGBA, and whether its file had an alpha channel.
struct Image {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    alpha: bool,
}

fn load(path: &str) -> Result<Image, String> {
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
    Ok(Image {
        width: frame.width,
        height: frame.height,
        rgba,
        alpha: channels % 2 == 0,
    })
}

/// The middle `side` by `side` pixels of `image`, or all of a side that
/// is shorter.
fn crop(image: &Image, side: u32) -> Image {
    let (width, height) = (image.width.min(side), image.height.min(side));
    let (left, top) = ((image.width - width) / 2, (image.height - height) / 2);
    let mut rgba = Vec::with_capacity(4 * width as usize * height as usize);
    for y in top..top + height {
        let from = 4 * (y as usize * image.width as usize + left as usize);
        rgba.extend_from_slice(&image.rgba[from..from + 4 * width as usize]);
    }
    Image {
        width,
        height,
        rgba,
        alpha: image.alpha,
    }
}

/// FNV-1a over `bytes`, 64 bits.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

/// PSNR in decibels for a sum of squared errors over `samples` samples.
fn psnr(error: u64, samples: u64) -> f64 {
    if error == 0 {
        return f64::INFINITY;
    }
    10.0 * (255.0 * 255.0 * samples as f64 / error as f64).log10()
}

/// Encodes `image` with every block in `mode`, each at the best of the
/// mode's choices by the squared error `weights` count.
fn encode_in_mode(
    encoder: &Encoder,
    image: &Image,
    mode: Mode,
    weights: [u16; 4],
    blocks: &mut [u8],
) -> Report {
    let (across, down) = (image.width.div_ceil(4), image.height.div_ceil(4));
    let count = (across * down) as usize;
    let stride = 4 * image.width as usize;
    let pixels = Pixels::rgba8(&image.rgba, image.width, image.height, stride);
    let mut trial = vec![0; blocks.len()];
    let mut best = vec![u64::MAX; count];
    let decoder = Decoder::new();
    let mut decoded = vec![0; image.rgba.len()];
    for choice in Choice::of_mode(mode) {
        encoder
            .encode_as(pixels, &vec![choice; count], &mut trial)
            .expect("sizes that agree");
        let out = PixelsMut::new(
            &mut decoded,
            image.width,
            image.height,
            stride,
            PixelFormat::Rgba8,
        );
        decoder
            .decode(Format::Bc7, &trial, out)
            .expect("sizes that agree");
        for n in 0..count {
            let (left, top) = (4 * (n as u32 % across), 4 * (n as u32 / across));
            let mut error = 0;
            for y in top..image.height.min(top + 4) {
                for x in left..image.width.min(left + 4) {
                    let at = 4 * (y as usize * image.width as usize + x as usize);
                    for channel in 0..4 {
                        let d = u64::from(image.rgba[at + channel].abs_diff(decoded[at + channel]));
                        error += u64::from(weights[channel]) * d * d;
                    }
                }
            }
            if error < best[n] {
                best[n] = error;
                blocks[16 * n..16 * n + 16].copy_from_slice(&trial[16 * n..16 * n + 16]);
            }
        }
    }
    // The blocks kept, through the encoder again for its report.
    let choices: Vec<Choice> = blocks
        .as_chunks::<16>()
        .0
        .iter()
        .map(|bytes| {
            let block = Block::parse(bytes).expect("a block");
            Choice::of(&block).expect("a block's own choice")
        })
        .collect();
    encoder
        .encode_as(pixels, &choices, &mut trial)
        .expect("sizes that agree")
}

fn main() {
    let mut side = None;
    let mut mode = None;
    let mut weights = [1u16; 4];
    let mut effort = Effort::Reference;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--crop" => side = Some(args.next().and_then(|v| v.parse().ok()).expect("a size")),
            "--mode" => {
                let number = args.next().and_then(|v| v.parse().ok()).expect("a mode");
                mode = Some(Mode::new(number).expect("a mode from 0 to 7"));
            }
            "--effort" => {
                effort = match args.next().as_deref() {
                    Some("fast") => Effort::Fast,
                    Some("default") => Effort::Default,
                    Some("reference") => Effort::Reference,
                    _ => panic!("--effort takes fast, default or reference"),
                };
            }
            "--weights" => {
                let list = args.next().expect("four weights");
                let given: Vec<u16> = list.split(',').filter_map(|w| w.parse().ok()).collect();
                weights = given.try_into().expect("four weights, as 1,1,1,0");
            }
            _ => files.push(arg),
        }
    }
    let settings = Settings::new(effort).with_metric(Metric::Weights(weights));
    let encoder = Encoder::new(&settings);
    let decoder = Decoder::new();
    println!(
        "{:<28} {:>9} {:>8} {:>9} {:>8} {:>8} {:>8} {:>7}  {:<36} digest",
        "file",
        "size",
        "seconds",
        "MP/s",
        "ms/block",
        "PSNR",
        "alpha",
        "worst",
        "blocks by mode, 0 to 7"
    );
    let mut all = Report::default();
    let (mut all_seconds, mut all_color, mut all_alpha) = (0.0, 0, 0);
    for path in &files {
        let image = match load(path) {
            Ok(image) => image,
            Err(error) => {
                println!("{path}: {error}");
                continue;
            }
        };
        let image = side.map_or_else(|| crop(&image, u32::MAX), |side| crop(&image, side));
        let (width, height) = (image.width, image.height);
        let count = (width.div_ceil(4) * height.div_ceil(4)) as usize;
        let mut blocks = vec![0; 16 * count];
        let stride = 4 * width as usize;
        // An image without alpha goes in as RGB, three bytes a pixel.
        let rgb: Vec<u8> = image
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let pixels = if image.alpha {
            Pixels::rgba8(&image.rgba, width, height, stride)
        } else {
            Pixels::rgb8(&rgb, width, height, 3 * width as usize)
        };
        let began = Instant::now();
        let report = match mode {
            None => encoder
                .encode(pixels, &mut blocks)
                .expect("sizes that agree"),
            Some(mode) => encode_in_mode(&encoder, &image, mode, weights, &mut blocks),
        };
        let seconds = began.elapsed().as_secs_f64();

        let mut decoded = vec![0; image.rgba.len()];
        let out = PixelsMut::new(&mut decoded, width, height, stride, PixelFormat::Rgba8);
        decoder
            .decode(Format::Bc7, &blocks, out)
            .expect("sizes that agree");
        let (mut color, mut alpha) = (0u64, 0u64);
        for (from, to) in image
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(decoded.as_chunks::<4>().0.iter())
        {
            for channel in 0..4 {
                let d = u64::from(from[channel].abs_diff(to[channel]));
                *(if channel < 3 { &mut color } else { &mut alpha }) += d * d;
            }
        }
        let mut weighted = 0u64;
        let pairs = image.rgba.as_chunks::<4>().0.iter();
        for (from, to) in pairs.zip(decoded.as_chunks::<4>().0.iter()) {
            for channel in 0..4 {
                let d = u64::from(from[channel].abs_diff(to[channel]));
                weighted += u64::from(weights[channel]) * d * d;
            }
        }
        assert_eq!(report.error(), weighted, "the report against a decode");
        assert_eq!(report.pixels(), u64::from(width) * u64::from(height));

        let megapixels = f64::from(width) * f64::from(height) / 1e6;
        let name = std::path::Path::new(path)
            .file_name()
            .map_or(path.as_str(), |name| name.to_str().unwrap_or(path));
        let modes: Vec<String> = Mode::ALL
            .iter()
            .map(|&mode| report.blocks_of(mode).to_string())
            .collect();
        let alpha_psnr = if image.alpha {
            format!("{:8.2}", psnr(alpha, report.pixels()))
        } else {
            format!("{:>8}", "-")
        };
        println!(
            "{:<28} {:>9} {:>8.1} {:>9.5} {:>8.3} {:>8.2} {} {:>7}  {:<36} {:016x}",
            &name[..name.len().min(28)],
            format!("{width}x{height}"),
            seconds,
            megapixels / seconds,
            1e3 * seconds / count as f64,
            psnr(color, 3 * report.pixels()),
            alpha_psnr,
            report.worst(),
            modes.join(" "),
            digest(&blocks),
        );
        all.merge(&report);
        all_seconds += seconds;
        all_color += color;
        all_alpha += alpha;
    }
    if files.len() > 1 && all.blocks() != 0 {
        let modes: Vec<String> = Mode::ALL
            .iter()
            .map(|&mode| all.blocks_of(mode).to_string())
            .collect();
        println!(
            "{:<28} {:>9} {:>8.1} {:>9.5} {:>8.3} {:>8.2} {:>8.2} {:>7}  {}",
            "all, by summed error",
            "",
            all_seconds,
            all.pixels() as f64 / 1e6 / all_seconds,
            1e3 * all_seconds / all.blocks() as f64,
            psnr(all_color, 3 * all.pixels()),
            psnr(all_alpha, all.pixels()),
            all.worst(),
            modes.join(" "),
        );
    }
}
