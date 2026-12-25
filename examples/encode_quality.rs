//! Encodes PNG files to BC7 and prints what came of each: the time,
//! megapixels a second and microseconds a block, PSNR against the pixels
//! handed in, the worst block and the count of blocks by mode.
//!
//! ```text
//! cargo run --release -p pnblock --example encode_quality -- [OPTION...] FILE.png...
//! ```
//!
//! - `--effort E`: `fastest`, `faster`, `fast`, `default` or `reference`
//!   (`default` unless told; the reference effort takes minutes on a
//!   large image).
//! - `--metric M`: `uniform` (unless told) or `perceptual`.
//! - `--weights R,G,B,A`: the metric of those weights, what a unit of
//!   squared error counts for in each channel; `1,1,1,0` says alpha is not
//!   looked at, which frees an opaque block's P-bits. It takes the place of
//!   `--metric`.
//! - `--threshold N`: counts the blocks that decode further than N (0 to
//!   255) from the pixels in a channel the metric weighs, in a column
//!   headed `over`.
//! - `--rdo R`: chooses the blocks again for their size after a
//!   compressor, `standard` or `normal-map`, and counts those it changed
//!   in a column headed `rewritten`. It needs the `unstable-rdo` feature.
//! - `--exact-extremes`: every pixel whose alpha is 0 or 255 decodes to
//!   exactly that.
//! - `--crop N`: takes the middle N by N pixels of a larger image, since
//!   the reference effort takes milliseconds a block.
//! - `--mode M`: codes every block in mode M alone, at its best partition
//!   or rotation by squared error, in place of the search of all eight (an
//!   image with alpha takes modes 4 to 7 only). Its choices are kept as
//!   they are, so it takes neither `--metric perceptual` nor `--rdo`.
//!
//! An unknown switch or value is refused with a message saying what it
//! takes. An image with an alpha channel is encoded from RGBA, one without
//! from RGB. PSNR is over the colour channels, and over alpha apart where
//! there is one; the error is measured here by decoding the blocks, and
//! checked against the encoder's own report except under the perceptual
//! metric, whose weights are the encoder's own. The last column is a digest
//! of the blocks (FNV-1a, 64 bits), to compare builds and machines by: the
//! same pixels make the same bytes everywhere. A file that can't be read is
//! named and passed over, and the example then exits with 1. Pin the process
//! to a core before believing the times.

use std::ffi::OsString;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{Block, Choice, Encoder, Mode, Report, Settings};
use pnblock::{Decoder, Effort, Format, Metric, PixelFormat, Pixels, PixelsMut};

/// What the example is run with, for its errors and `--help`.
const USAGE: &str = "usage: encode_quality [--effort fastest|faster|fast|default|reference] \
                     [--metric uniform|perceptual | --weights R,G,B,A] [--threshold N] \
                     [--rdo standard|normal-map] [--exact-extremes] [--crop N] [--mode M] \
                     FILE.png...";

/// The widest a file's name is shown, in characters.
const NAME: usize = 28;

/// An image as RGBA, and whether its file had an alpha channel.
struct Image {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    alpha: bool,
}

fn load(path: &Path) -> Result<Image, String> {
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
            .job(pixels, &mut trial)
            .choices(&vec![choice; count])
            .encode()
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
        .job(pixels, &mut trial)
        .choices(&choices)
        .encode()
        .expect("sizes that agree")
}

/// What the example was asked to do.
struct Options {
    settings: Settings,
    /// The weights the error is measured by here, as the metric's own;
    /// none under the perceptual metric, whose weights are the encoder's.
    weights: Option<[u16; 4]>,
    side: Option<u32>,
    mode: Option<Mode>,
    files: Vec<PathBuf>,
}

/// The effort named `name`.
fn effort_named(name: &str) -> Option<Effort> {
    Some(match name {
        "fastest" => Effort::Fastest,
        "faster" => Effort::Faster,
        "fast" => Effort::Fast,
        "default" => Effort::Default,
        "reference" => Effort::Reference,
        _ => return None,
    })
}

/// The value given after `switch`, read by `read`, or a message saying
/// what the switch takes.
fn value<T>(
    args: &mut impl Iterator<Item = OsString>,
    switch: &str,
    takes: &str,
    read: impl FnOnce(&str) -> Option<T>,
) -> Result<T, String> {
    let given = args
        .next()
        .ok_or_else(|| format!("{switch} takes {takes}"))?;
    given
        .to_str()
        .and_then(read)
        .ok_or_else(|| format!("{switch} takes {takes}, not {:?}", given.to_string_lossy()))
}

/// The options `args` give, none where they ask for the usage alone.
fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>, String> {
    const EFFORTS: &str = "fastest, faster, fast, default or reference";
    let mut effort = Effort::default();
    let mut metric = None;
    let mut threshold = None;
    #[cfg(feature = "unstable-rdo")]
    let mut rdo = None;
    let mut exact = false;
    let mut side = None;
    let mut mode = None;
    let mut files = Vec::new();
    while let Some(arg) = args.next() {
        let Some(switch) = arg.to_str().filter(|arg| arg.starts_with('-')) else {
            files.push(PathBuf::from(arg));
            continue;
        };
        let set = match switch {
            "--effort" => {
                effort = value(&mut args, switch, EFFORTS, effort_named)?;
                None
            }
            "--metric" => Some(value(
                &mut args,
                switch,
                "uniform or perceptual",
                |name| match name {
                    "uniform" => Some(Metric::Uniform),
                    "perceptual" => Some(Metric::Perceptual),
                    _ => None,
                },
            )?),
            "--weights" => Some(value(
                &mut args,
                switch,
                "four weights, as 1,1,1,0",
                |list| {
                    let given: Option<Vec<u16>> = list.split(',').map(|w| w.parse().ok()).collect();
                    given?.try_into().ok().map(Metric::Weights)
                },
            )?),
            "--threshold" => {
                let takes = "a number from 0 to 255";
                threshold = Some(value(&mut args, switch, takes, |n| n.parse().ok())?);
                None
            }
            #[cfg(feature = "unstable-rdo")]
            "--rdo" => {
                let takes = "standard or normal-map";
                rdo = Some(value(&mut args, switch, takes, |name| match name {
                    "standard" => Some(Rdo::Standard),
                    "normal-map" => Some(Rdo::NormalMap),
                    _ => None,
                })?);
                None
            }
            #[cfg(not(feature = "unstable-rdo"))]
            "--rdo" => {
                return Err("--rdo needs the unstable-rdo feature: run with \
                            --features unstable-rdo"
                    .to_string());
            }
            "--exact-extremes" => {
                exact = true;
                None
            }
            "--crop" => {
                let takes = "a side of 1 pixel or more";
                let read = |n: &str| n.parse().ok().filter(|&n: &u32| n > 0);
                side = Some(value(&mut args, switch, takes, read)?);
                None
            }
            "--mode" => {
                let takes = "a mode from 0 to 7";
                let read = |n: &str| n.parse().ok().and_then(Mode::new);
                mode = Some(value(&mut args, switch, takes, read)?);
                None
            }
            "--help" | "-h" => return Ok(None),
            _ => return Err(format!("there is no switch {switch}")),
        };
        if let Some(set) = set {
            if metric.is_some() {
                return Err("--metric and --weights each set the metric: give one".to_string());
            }
            metric = Some(set);
        }
    }
    let metric = metric.unwrap_or(Metric::Uniform);
    if mode.is_some() && metric == Metric::Perceptual {
        return Err("--mode keeps each block's best by squared error, which \
                    --metric perceptual does not count: leave one out"
            .to_string());
    }
    #[cfg(feature = "unstable-rdo")]
    if mode.is_some() && rdo.is_some() {
        return Err("--rdo changes no block of those --mode chooses: leave one out".to_string());
    }
    if files.is_empty() {
        return Err("no PNG file given".to_string());
    }
    let mut settings = Settings::new(effort).with_metric(metric);
    if let Some(threshold) = threshold {
        settings = settings.with_threshold(threshold);
    }
    #[cfg(feature = "unstable-rdo")]
    if let Some(rdo) = rdo {
        settings = settings.with_rdo(rdo);
    }
    settings = settings.with_exact_extremes(exact);
    let weights = match metric {
        Metric::Uniform => Some([1; 4]),
        Metric::Weights(weights) => Some(weights),
        _ => None,
    };
    Ok(Some(Options {
        settings,
        weights,
        side,
        mode,
        files,
    }))
}

/// The headings of the columns the settings add: the blocks over the
/// threshold and those the pass for size rewrote, where the settings ask
/// for them.
fn headings(settings: &Settings) -> String {
    [
        settings.threshold().map(|_| format!(" {:>6}", "over")),
        #[cfg(feature = "unstable-rdo")]
        settings.rdo().map(|_| format!(" {:>9}", "rewritten")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// Those columns of `report`, which counts what its settings ask for
/// ([`headings`]).
fn counts(report: &Report) -> String {
    [
        report.over().map(|over| format!(" {over:>6}")),
        #[cfg(feature = "unstable-rdo")]
        report
            .rewritten()
            .map(|rewritten| format!(" {rewritten:>9}")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The alpha column of `pixels` pixels whose alpha's squared error is
/// `error`: a dash where there are none, as no image had alpha.
fn alpha_psnr(error: u64, pixels: u64) -> String {
    if pixels == 0 {
        format!("{:>8}", "-")
    } else {
        format!("{:8.2}", psnr(error, pixels))
    }
}

fn main() -> ExitCode {
    let options = match parse(std::env::args_os().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("encode_quality: {error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let Options {
        settings,
        weights,
        side,
        mode,
        files,
    } = options;
    let encoder = Encoder::new(settings);
    let decoder = Decoder::new();
    println!("{settings:?}");
    println!(
        "{:<NAME$} {:>9} {:>8} {:>9} {:>8} {:>8} {:>8} {:>7}{}  {:<36} digest",
        "file",
        "size",
        "seconds",
        "MP/s",
        "µs/block",
        "PSNR",
        "alpha",
        "worst",
        headings(&settings),
        "blocks by mode, 0 to 7"
    );
    let mut all = Report::default();
    let (mut all_seconds, mut all_color) = (0.0, 0);
    // Over the images that have alpha alone, and their pixels.
    let (mut all_alpha, mut alpha_pixels) = (0, 0);
    let mut every_file_read = true;
    for path in &files {
        let image = match load(path) {
            Ok(image) => image,
            Err(error) => {
                println!("{}: {error}", path.display());
                every_file_read = false;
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
            Some(mode) => {
                let weights = weights.expect("weights of the metric --mode takes");
                encode_in_mode(&encoder, &image, mode, weights, &mut blocks)
            }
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
        if let Some(weights) = weights {
            let mut weighted = 0u64;
            let pairs = image.rgba.as_chunks::<4>().0.iter();
            for (from, to) in pairs.zip(decoded.as_chunks::<4>().0.iter()) {
                for channel in 0..4 {
                    let d = u64::from(from[channel].abs_diff(to[channel]));
                    weighted += u64::from(weights[channel]) * d * d;
                }
            }
            assert_eq!(report.error(), weighted, "the report against a decode");
        }
        assert_eq!(report.pixels(), u64::from(width) * u64::from(height));

        let megapixels = f64::from(width) * f64::from(height) / 1e6;
        let counted = counts(&report);
        // The name cut to its first characters, never inside one.
        let name: String = path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .chars()
            .take(NAME)
            .collect();
        let modes: Vec<String> = Mode::ALL
            .iter()
            .map(|&mode| report.blocks_of(mode).to_string())
            .collect();
        let own_alpha = if image.alpha { report.pixels() } else { 0 };
        println!(
            "{:<NAME$} {:>9} {:>8.3} {:>9.5} {:>8.3} {:>8.2} {} {:>7}{}  {:<36} {:016x}",
            name,
            format!("{width}x{height}"),
            seconds,
            megapixels / seconds,
            1e6 * seconds / count as f64,
            psnr(color, 3 * report.pixels()),
            alpha_psnr(alpha, own_alpha),
            report.worst(),
            counted,
            modes.join(" "),
            digest(&blocks),
        );
        all.merge(&report);
        all_seconds += seconds;
        all_color += color;
        if image.alpha {
            all_alpha += alpha;
            alpha_pixels += own_alpha;
        }
    }
    if files.len() > 1 && all.blocks() != 0 {
        let counted = counts(&all);
        let modes: Vec<String> = Mode::ALL
            .iter()
            .map(|&mode| all.blocks_of(mode).to_string())
            .collect();
        println!(
            "{:<NAME$} {:>9} {:>8.3} {:>9.5} {:>8.3} {:>8.2} {} {:>7}{}  {}",
            "all, by summed error",
            "",
            all_seconds,
            all.pixels() as f64 / 1e6 / all_seconds,
            1e6 * all_seconds / all.blocks() as f64,
            psnr(all_color, 3 * all.pixels()),
            alpha_psnr(all_alpha, alpha_pixels),
            all.worst(),
            counted,
            modes.join(" "),
        );
    }
    if every_file_read {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
