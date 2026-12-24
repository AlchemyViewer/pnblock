//! An encode to BC4 or BC5 chosen by bytes, and every promise checked of it:
//! the encoder's tests run it on inputs they make up, and the fuzz target
//! `rgtc` on the fuzzer's.

#[cfg(feature = "parallel")]
#[path = "../threads/mod.rs"]
mod threads;

use pnblock::rgtc::{Channel, Encoder, Mode, Settings};
use pnblock::{Effort, Error, Format, Level, PixelFormat, Pixels, PixelsMut};

/// What the blocks hold before an encode, to see that one refused writes
/// nothing.
const UNTOUCHED: u8 = 0xA5;

/// The bytes of an input that choose the encode; the rest are the pixels.
pub(crate) const HEADER: usize = 5;

/// The most pixels across and down of an image encoded by the exhaustive
/// search, which takes a third of a millisecond a block optimised, and tens of
/// milliseconds fuzzed: two blocks by two.
const SEARCHED: [u32; 2] = [5, 8];

const FORMATS: [Format; 4] = [
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
];

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

const CHANNELS: [Channel; 4] = [Channel::Red, Channel::Green, Channel::Blue, Channel::Alpha];

/// Every pixel format that BC4 or BC5 is encoded from, and one neither is.
const PIXELS: [PixelFormat; 8] = [
    PixelFormat::R8,
    PixelFormat::Rg8,
    PixelFormat::R16,
    PixelFormat::Rg16,
    PixelFormat::Rgba8,
    PixelFormat::Bgra8,
    PixelFormat::Rgb8,
    PixelFormat::Rgba16f,
];

/// Encodes the pixels of `data` as its header says, and holds the encode to
/// what it promises. An input too short for a header is let be.
///
/// The header is a byte each of: the format, the effort and the channel; the
/// pixel format, exact extremes and whether the rows are packed; the width
/// less one; the height less one; and the bytes past each row, with whether
/// the buffer is a byte short.
pub(crate) fn check(data: &[u8]) {
    let Some((&[how, from, width, height, past], bytes)) = data.split_first_chunk::<HEADER>()
    else {
        return;
    };
    let format = FORMATS[usize::from(how & 3)];
    let effort = EFFORTS[usize::from(how >> 2 & 7) % EFFORTS.len()];
    let channel = CHANNELS[usize::from(how >> 5 & 3)];
    let pixels = PIXELS[usize::from(from & 7)];
    let exact = from & 8 != 0;
    let packed = from & 16 != 0;
    let (mut width, mut height) = (u32::from(width) + 1, u32::from(height) % 32 + 1);
    if effort == Effort::Reference {
        width = (width - 1) % SEARCHED[0] + 1;
        height = (height - 1) % SEARCHED[1] + 1;
    }
    let past = if packed { 0 } else { usize::from(past & 31) };
    let short = usize::from(past >= 24);

    let settings = Settings::for_format(format, effort)
        .expect("BC4 or BC5")
        .with_channel(channel)
        .with_exact_extremes(exact);
    let stride = pixels.row_bytes(width).expect("a small size") + past;
    let len = pixels.len(width, height, stride).expect("a small size");
    // The input's bytes over and over, as many as the image takes.
    let source = if bytes.is_empty() { &[0][..] } else { bytes };
    let image = image_bytes(source, len - short);
    let image = if packed {
        Pixels::packed(&image, width, height, pixels)
    } else {
        Pixels::new(&image, width, height, stride, pixels)
    };

    let count = format.blocks_len(width, height).expect("a small size");
    let mut blocks = vec![UNTOUCHED; count];
    let encoder = Encoder::new(settings);
    let result = encoder.encode(image, &mut blocks);
    let what = format!("{settings:?} of {image:?}");
    if !format.encodes_from(pixels) || short != 0 {
        let error = result.expect_err(&what);
        if format.encodes_from(pixels) {
            assert!(matches!(error, Error::Pixels { .. }), "{error}: {what}");
        } else {
            assert!(matches!(error, Error::Source { .. }), "{error}: {what}");
        }
        assert!(blocks.iter().all(|&byte| byte == UNTOUCHED), "{what}");
        return;
    }
    let report = result.expect(&what);

    // Every instruction set writes the same, and reports it so.
    for level in Level::available() {
        let mut again = vec![UNTOUCHED; count];
        let encoder = Encoder::at(settings, level).expect("a level it has");
        assert_eq!(encoder.encode(image, &mut again), Ok(report), "{what}");
        assert!(again == blocks, "{level:?}: {what}");
    }

    // And so do threads. Where the crate is fuzzed, each row of blocks is a
    // band of its own; elsewhere the reference effort alone spreads an image
    // this small.
    #[cfg(feature = "parallel")]
    {
        let mut again = vec![UNTOUCHED; count];
        let job = encoder.job(image, &mut again).parallel_in(threads::pool());
        assert_eq!(job.encode(), Ok(report), "{what}");
        assert!(again == blocks, "threads: {what}");
    };

    // The report is of what the blocks decode to.
    let signed = format.is_signed();
    let channels = usize::from(format.channels());
    let decoded = decode(format, &blocks, width, height);
    let own = values(
        &image_bytes(source, len),
        pixels,
        stride,
        (width, height),
        settings,
    );
    assert_eq!(decoded.len(), own.len(), "{what}");
    let extremes = if signed { [-1.0, 1.0] } else { [0.0, 1.0] };
    let mut error = 0.0;
    for (&decoded, &own) in decoded.iter().zip(&own) {
        let decoded = f64::from(decoded);
        error += (decoded - own).powi(2);
        if exact && extremes.contains(&own) {
            assert_eq!(decoded, own, "an extreme: {what}");
        }
    }
    let wide = matches!(pixels, PixelFormat::R16 | PixelFormat::Rg16);
    let step: f64 = match (wide, signed) {
        (false, false) => 255.0,
        (false, true) => 127.0,
        (true, false) => 65_535.0,
        (true, true) => 32_767.0,
    };
    let told = report.error() / (step * step);
    let slack = 1e-9 * own.len() as f64 + 1e-4 * error;
    assert!((told - error).abs() <= slack, "{told} for {error}: {what}");
    assert!(report.worst() <= report.error(), "{what}");
    assert_eq!(report.pixels(), u64::from(width) * u64::from(height));
    assert_eq!(report.blocks() as usize * format.block_bytes(), count);
    let modes = report.blocks_of(Mode::Eight) + report.blocks_of(Mode::Six);
    assert_eq!(modes, report.blocks() * channels as u64, "{what}");
    if report.error() > 0.0 {
        let range = if signed { 4.0 } else { 1.0 };
        let psnr = 10.0 * (range * own.len() as f64 / told).log10();
        assert!((report.psnr() - psnr).abs() < 1e-6, "{what}");
    } else {
        assert_eq!(report.psnr(), f64::INFINITY, "{what}");
    }

    // Blocks of 8 bits whose values lie within seven steps are exact.
    if !wide {
        let (width, height) = (width as usize, height as usize);
        for (top, left) in (0..height)
            .step_by(4)
            .flat_map(|top| (0..width).step_by(4).map(move |left| (top, left)))
        {
            for channel in 0..channels {
                let places = (top..height.min(top + 4)).flat_map(|y| {
                    (left..width.min(left + 4)).map(move |x| (y * width + x) * channels + channel)
                });
                let of = |values: &dyn Fn(usize) -> f64| -> Vec<i32> {
                    let whole = |at| (values(at) * step).round() as i32;
                    places.clone().map(whole).collect()
                };
                let block = of(&|at| own[at]);
                let (least, most) = (block.iter().min(), block.iter().max());
                if most
                    .zip(least)
                    .is_some_and(|(most, least)| most - least <= 7)
                {
                    assert_eq!(of(&|at| f64::from(decoded[at])), block, "{what}");
                }
            }
        }
    }
}

/// `source` over and over, `len` bytes of it.
fn image_bytes(source: &[u8], len: usize) -> Vec<u8> {
    source.iter().copied().cycle().take(len).collect()
}

/// The values `settings` encode of `bytes`, an image of `pixels` whose rows
/// are `stride` bytes apart, as fractions of the format's range.
fn values(
    bytes: &[u8],
    pixels: PixelFormat,
    stride: usize,
    (width, height): (u32, u32),
    settings: Settings,
) -> Vec<f64> {
    let format = settings.format();
    let signed = format.is_signed();
    let channels = usize::from(format.channels());
    let size = pixels.bytes_per_pixel();
    let mut values = Vec::new();
    for y in 0..height as usize {
        for x in 0..width as usize {
            let pixel = &bytes[y * stride + x * size..][..size];
            for channel in 0..channels {
                let first = if channels == 1 {
                    settings.channel() as usize
                } else {
                    channel
                };
                values.push(match (pixels, signed) {
                    (PixelFormat::R8 | PixelFormat::Rg8, false) => {
                        f64::from(pixel[channel]) / 255.0
                    }
                    (PixelFormat::R8 | PixelFormat::Rg8, true) => {
                        (f64::from(pixel[channel] as i8) / 127.0).max(-1.0)
                    }
                    (PixelFormat::R16 | PixelFormat::Rg16, _) => {
                        let value = [pixel[2 * channel], pixel[2 * channel + 1]];
                        if signed {
                            (f64::from(i16::from_le_bytes(value)) / 32_767.0).max(-1.0)
                        } else {
                            f64::from(u16::from_le_bytes(value)) / 65_535.0
                        }
                    }
                    (PixelFormat::Bgra8, _) => f64::from(pixel[[2, 1, 0, 3][first]]) / 255.0,
                    // RGB8 has an alpha of 255.
                    _ => f64::from(pixel.get(first).copied().unwrap_or(255)) / 255.0,
                });
            }
        }
    }
    values
}

/// The floats `blocks` of `format` decode to, one a channel, with the rows
/// packed.
fn decode(format: Format, blocks: &[u8], width: u32, height: u32) -> Vec<f32> {
    let pixels = match format.channels() {
        1 => PixelFormat::R32f,
        _ => PixelFormat::Rg32f,
    };
    let stride = pixels.row_bytes(width).expect("a size");
    let mut out = vec![0; pixels.len(width, height, stride).expect("a size")];
    let target = PixelsMut::new(&mut out, width, height, stride, pixels);
    pnblock::decode(format, blocks, target).expect("the encoder's own blocks");
    let floats = out.as_chunks::<4>().0.iter();
    floats.map(|&bytes| f32::from_le_bytes(bytes)).collect()
}
