//! An encode to BC6H chosen by bytes, and every promise checked of it: the
//! encoder's tests run it on inputs they make up, and the fuzz target `bc6h`
//! on the fuzzer's.

#[cfg(feature = "parallel")]
#[path = "../threads/mod.rs"]
mod threads;

use pnblock::bc6h::{Encoder, Settings};
use pnblock::{Effort, Error, Format, Level, PixelFormat, Pixels, PixelsMut};

/// What the blocks hold before an encode, to see that one refused writes
/// nothing.
const UNTOUCHED: u8 = 0xA5;

/// The bytes of an input that choose the encode; the rest are the pixels.
pub(crate) const HEADER: usize = 7;

/// The most pixels across and down of an image encoded by the reference
/// search, which takes about 0.15 s a block: a block, or two of them one above
/// the other.
const SEARCHED: [u32; 2] = [4, 5];

const FORMATS: [Format; 2] = [Format::Bc6hUfloat, Format::Bc6hSfloat];

/// The efforts but the reference search, which few inputs take.
const EFFORTS: [Effort; 4] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
];

/// Every pixel format that BC6H is encoded from, and one it isn't.
pub(crate) const PIXELS: [PixelFormat; 3] = [
    PixelFormat::Rgba16f,
    PixelFormat::Rgba32f,
    PixelFormat::Rgba8,
];

/// What is wrong with the sizes of an encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    /// The pixels are a byte short.
    Short,
    /// The stride is a byte short, or packed pixels are a byte too long.
    Stride,
    /// There is room for a block too few.
    Few,
    /// There is room for a block too many.
    Many,
}

/// Encodes the pixels of `data` as its header says, and holds the encode to
/// what it promises. An input too short for a header is let be.
///
/// The header is a byte each of: the format and the effort; the pixel format,
/// and whether the rows are packed and the image flipped; the width less one;
/// the height less one; the bytes past each row, or what is wrong with the
/// sizes; how the pixels of a block differ ([`Shape`]); and the blocks of one
/// colour, a bit for each of eight in turn.
///
/// Where the crate is fuzzed no input takes the reference search, which has
/// some eleven seconds to a block there.
pub(crate) fn check(data: &[u8]) {
    let Some((&[how, from, width, height, past, near, flat], bytes)) =
        data.split_first_chunk::<HEADER>()
    else {
        return;
    };
    let format = FORMATS[usize::from(how & 1)];
    let effort = match how >> 3 {
        31 if !cfg!(fuzzing) => Effort::Reference,
        _ => EFFORTS[usize::from(how >> 1 & 3)],
    };
    let pixels = PIXELS[usize::from(from & 7) % PIXELS.len()];
    let (packed, flipped) = (from & 8 != 0, from & 16 != 0);
    let (mut width, mut height) = (u32::from(width) + 1, u32::from(height) % 32 + 1);
    if effort == Effort::Reference {
        width = (width - 1) % SEARCHED[0] + 1;
        height = (height - 1) % SEARCHED[1] + 1;
    }
    let (past, wrong) = match past & 31 {
        24 | 25 => (0, Some(Wrong::Short)),
        26 | 27 => (0, Some(Wrong::Stride)),
        28 | 29 => (0, Some(Wrong::Few)),
        30 | 31 => (0, Some(Wrong::Many)),
        _ if packed => (0, None),
        past => (usize::from(past), None),
    };

    let settings = Settings::for_format(format, effort).expect("BC6H");
    let row = pixels.row_bytes(width).expect("a small size");
    let stride = row + past;
    let image = Image {
        pixels,
        width: width as usize,
        height: height as usize,
        stride,
        flipped,
    };
    // The input's bytes over and over, as many as the image's pixels take.
    let source = if bytes.is_empty() { &[0][..] } else { bytes };
    let mut source = source.iter().copied().cycle();
    let len = pixels.len(width, height, stride).expect("a small size");
    let mut own = vec![0; len];
    for y in 0..image.height {
        own[image.at(0, y, 0)..][..row].fill_with(|| source.next().expect("no end"));
    }
    if pixels != PixelFormat::Rgba8 {
        image.shaped(&mut own, Shape::of(near), flat);
    }
    let wrap = |bytes| {
        let pixels = if packed {
            Pixels::packed(bytes, width, height, pixels)
        } else {
            let short = usize::from(wrong == Some(Wrong::Stride));
            Pixels::new(bytes, width, height, stride - short, pixels)
        };
        if flipped { pixels.flipped() } else { pixels }
    };

    let encoder = Encoder::new(settings);
    let count = format.blocks_len(width, height).expect("a small size");
    if pixels == PixelFormat::Rgba8 || wrong.is_some() {
        match wrong {
            Some(Wrong::Short) => own.truncate(len - 1),
            Some(Wrong::Stride) if packed => own.push(0),
            _ => {}
        }
        let count = match wrong {
            Some(Wrong::Few) => count - 16,
            Some(Wrong::Many) => count + 16,
            _ => count,
        };
        let mut blocks = vec![UNTOUCHED; count];
        let what = format!("{settings:?} of {:?}, {wrong:?}", wrap(&own));
        let error = encoder.encode(wrap(&own), &mut blocks).expect_err(&what);
        let expected = match wrong {
            _ if pixels == PixelFormat::Rgba8 => matches!(error, Error::Source { .. }),
            Some(Wrong::Stride) if !packed => matches!(error, Error::Stride { .. }),
            Some(Wrong::Few | Wrong::Many) => matches!(error, Error::Blocks { .. }),
            _ => matches!(error, Error::Pixels { .. }),
        };
        assert!(expected, "{error}: {what}");
        assert!(blocks.iter().all(|&byte| byte == UNTOUCHED), "{what}");
        return;
    }
    let what = format!("{settings:?} of {:?}", wrap(&own));
    let mut blocks = vec![UNTOUCHED; count];
    let report = encoder.encode(wrap(&own), &mut blocks).expect(&what);

    // Every instruction set writes the same, and reports it so. The reference
    // search is slow, and is the same code at each of them.
    let every = Level::available().filter(|_| effort != Effort::Reference);
    for level in every {
        let mut again = vec![UNTOUCHED; count];
        let encoder = Encoder::at(settings, level).expect("a level it has");
        let result = encoder.encode(wrap(&own), &mut again);
        assert_eq!(result, Ok(report), "{level:?}: {what}");
        assert!(again == blocks, "{level:?}: {what}");
    }

    // And so do threads. Where the crate is fuzzed, each row of blocks is a
    // band of its own; elsewhere the reference effort alone spreads an image
    // this small.
    #[cfg(feature = "parallel")]
    {
        let mut again = vec![UNTOUCHED; count];
        let job = encoder.job(wrap(&own), &mut again);
        let result = job.parallel_in(threads::pool()).encode();
        assert_eq!(result, Ok(report), "threads: {what}");
        assert!(again == blocks, "threads: {what}");
    };

    // Alpha and the bytes between the rows count for nothing.
    let other = image.with_other_bytes_changed(&own);
    let mut again = vec![UNTOUCHED; count];
    let result = encoder.encode(wrap(&other), &mut again);
    assert_eq!(result, Ok(report), "bytes it doesn't read: {what}");
    assert!(again == blocks, "bytes it doesn't read: {what}");

    // The report is of what the blocks decode to, and every pixel they decode
    // to is a number, those past the image's edges too.
    let signed = format.is_signed();
    let own = image.values(&own, signed);
    let across = image.width.div_ceil(4);
    let decoded = decode(format, &blocks, width.next_multiple_of(4));
    for pixel in &decoded {
        assert!(pixel.iter().all(|value| value.is_finite()), "{what}");
        assert_eq!(pixel[3], 1.0, "{what}");
    }
    let (mut error, mut worst) = (0, 0);
    for (n, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
        assert!(block[0] & 0b10011 != 0b10011, "a reserved mode: {what}");
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let mut colors = Vec::new();
        let mut squares = 0;
        for y in top..image.height.min(top + 4) {
            for x in left..image.width.min(left + 4) {
                let color = own[y * image.width + x];
                let got = decoded[y * 4 * across + x];
                for channel in 0..3 {
                    let got = steps(f64::from(got[channel]), true);
                    squares += u64::from(got.abs_diff(color[channel])).pow(2);
                }
                colors.push(color);
            }
        }
        // One colour is exact. Of more, no block is far worse than their mean
        // alone would be: the docs don't promise it, but a fit that went wrong
        // would show. Measured: only where the values lie a few steps apart is
        // any worse, and by less than a step a value.
        let apart = about_the_mean(&colors);
        let most = match apart {
            0 => 0,
            _ => 2 * apart + 12 * colors.len() as u64,
        };
        assert!(squares <= most, "{colors:?} off by {squares}: {what}");
        error += squares;
        worst = worst.max(squares);
    }
    let found = (report.error(), report.worst());
    assert_eq!(found, (error as f64, worst as f64), "{what}");
    assert_eq!(report.pixels() as usize, own.len(), "{what}");
    assert_eq!(report.blocks() as usize * 16, count, "{what}");
    if error > 0 {
        let values = 3.0 * own.len() as f64;
        let psnr = 10.0 * (65_535f64.powi(2) * values / error as f64).log10();
        assert!((report.psnr() - psnr).abs() < 1e-6, "{psnr}: {what}");
    } else {
        assert_eq!(report.psnr(), f64::INFINITY, "{what}");
    }
}

/// The squared error of `colors` were they all their mean.
fn about_the_mean(colors: &[[i32; 3]]) -> u64 {
    let count = colors.len() as f64;
    let channel = |channel: usize| {
        let values = colors.iter().map(|color| color[channel]);
        let mean = (f64::from(values.clone().sum::<i32>()) / count).round() as i32;
        values
            .map(|value| u64::from(value.abs_diff(mean)).pow(2))
            .sum::<u64>()
    };
    channel(0) + channel(1) + channel(2)
}

/// The value of `number` in a format that is `signed` or not: the number that
/// the encoder's docs say it becomes, counted in half floats from 0.
///
/// NaN becomes 0, and a number past the largest half float, 65,504, becomes
/// it, as one under the least does the least, which in the unsigned format is
/// 0. Any other is rounded to the nearest half float, of two as near to the one
/// whose last bit is 0.
pub(crate) fn steps(number: f64, signed: bool) -> i32 {
    if number.is_nan() {
        return 0;
    }
    let most = 65_504.0;
    let number = number.clamp(if signed { -most } else { 0.0 }, most);
    // From 0 to 2^-13 a half float is 2^-24 from the next. From there on they
    // lie twice as far apart each time the number doubles, 1024 at each
    // distance.
    let (mut before, mut step) = (0, 1.0 / 16_777_216.0);
    while number.abs() / step >= 2_048.0 {
        before += 1_024;
        step *= 2.0;
    }
    let steps = before + (number.abs() / step).round_ties_even() as i32;
    if number < 0.0 { -steps } else { steps }
}

/// How the pixels of each block differ from its first, so that an input has
/// blocks that are smooth too, which bytes of any kind hardly ever make.
#[derive(Clone, Copy, Debug)]
struct Shape {
    /// The low bits of a half float that are each pixel's own, 1 to 15: the
    /// rest are the first pixel's. All of them where 0.
    bits: u32,
    /// Whether each of red, green and blue is the first pixel's throughout.
    held: [bool; 3],
    /// Whether the sign is each pixel's own, whatever the bits.
    sign: bool,
}

impl Shape {
    /// The shape in bits 0 to 3, 4 to 6, and 7 of `byte`.
    fn of(byte: u8) -> Self {
        Self {
            bits: u32::from(byte & 15),
            held: [16, 32, 64].map(|bit| byte & bit != 0),
            sign: byte & 128 != 0,
        }
    }

    /// The bits of the channel `channel` that are each pixel's own, where a
    /// number has `size` bytes: two for a half float, or four for a single,
    /// whose last thirteen bits a half float lacks.
    fn mask(self, channel: usize, size: usize) -> u32 {
        let (sign, past) = if size == 2 { (15, 0) } else { (31, 13) };
        if self.held[channel] {
            0
        } else if self.bits == 0 {
            u32::MAX
        } else {
            ((1 << (self.bits + past)) - 1) | (u32::from(self.sign) << sign)
        }
    }
}

/// How an image lies in its buffer.
#[derive(Clone, Copy, Debug)]
struct Image {
    pixels: PixelFormat,
    width: usize,
    height: usize,
    stride: usize,
    flipped: bool,
}

impl Image {
    /// Where the number in the channel `channel` of the pixel `x` across and
    /// `y` down starts.
    fn at(&self, x: usize, y: usize, channel: usize) -> usize {
        let row = if self.flipped { self.height - 1 - y } else { y };
        row * self.stride + x * self.pixels.bytes_per_pixel() + channel * self.size()
    }

    /// The bytes of a number.
    fn size(&self) -> usize {
        self.pixels.bytes_per_pixel() / 4
    }

    /// Gives the blocks of `bytes` their `shape`, and one colour throughout,
    /// but for its alpha, to each block whose bit in `flat` is set.
    fn shaped(&self, bytes: &mut [u8], shape: Shape, flat: u8) {
        let size = self.size();
        let across = self.width.div_ceil(4);
        for y in 0..self.height {
            for x in 0..self.width {
                let one = flat >> ((y / 4 * across + x / 4) % 8) & 1 == 1;
                for channel in 0..3 {
                    let first = self.at(x & !3, y & !3, channel);
                    let own = self.at(x, y, channel);
                    let mask = if one { 0 } else { shape.mask(channel, size) };
                    for (byte, mask) in mask.to_le_bytes()[..size].iter().enumerate() {
                        let kept = bytes[first + byte] & !mask;
                        bytes[own + byte] = kept | bytes[own + byte] & mask;
                    }
                }
            }
        }
    }

    /// `bytes` with every bit turned over that is not of a pixel's red, green
    /// or blue.
    fn with_other_bytes_changed(&self, bytes: &[u8]) -> Vec<u8> {
        let mut other: Vec<u8> = bytes.iter().map(|byte| !byte).collect();
        let color = 3 * self.size();
        for y in 0..self.height {
            for x in 0..self.width {
                let at = self.at(x, y, 0);
                other[at..at + color].copy_from_slice(&bytes[at..at + color]);
            }
        }
        other
    }

    /// The values that an encode of `bytes` to a format that is `signed` or not
    /// fits, red, green and blue, in rows from the image's top.
    fn values(&self, bytes: &[u8], signed: bool) -> Vec<[i32; 3]> {
        let places = (0..self.height).flat_map(|y| (0..self.width).map(move |x| (x, y)));
        places
            .map(|(x, y)| {
                [0, 1, 2].map(|channel| {
                    let bytes = &bytes[self.at(x, y, channel)..];
                    steps(
                        match self.pixels {
                            PixelFormat::Rgba16f => {
                                number(u16::from_le_bytes([bytes[0], bytes[1]]))
                            }
                            _ => f64::from(f32::from_le_bytes([
                                bytes[0], bytes[1], bytes[2], bytes[3],
                            ])),
                        },
                        signed,
                    )
                })
            })
            .collect()
    }
}

/// The number that the half float of the bits `bits` is, by its definition.
pub(crate) fn number(bits: u16) -> f64 {
    let (exponent, mantissa) = (i32::from(bits >> 10 & 31), f64::from(bits & 1023));
    let magnitude = match exponent {
        0 => mantissa / 16_777_216.0,
        31 if mantissa > 0.0 => f64::NAN,
        31 => f64::INFINITY,
        _ => (1_024.0 + mantissa) * f64::from(1 << (exponent - 1)) / 16_777_216.0,
    };
    if bits >> 15 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// The pixels that `blocks` of `format`, an image `width` across of whole
/// blocks, decode to.
pub(crate) fn decode(format: Format, blocks: &[u8], width: u32) -> Vec<[f32; 4]> {
    // A block has as many pixels as bytes.
    let height = blocks.len() as u32 / width;
    let stride = 16 * width as usize;
    let mut out = vec![0; stride * height as usize];
    let target = PixelsMut::new(&mut out, width, height, stride, PixelFormat::Rgba32f);
    pnblock::decode(format, blocks, target).expect("the encoder's own blocks");
    let floats: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    floats.as_chunks::<4>().0.to_vec()
}
