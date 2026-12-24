//! An encode to BC1, BC2 or BC3 chosen by bytes, and every promise checked of it: the
//! encoder's tests run it on inputs they make up, and the fuzz target `s3tc`
//! on the fuzzer's.

#[cfg(feature = "parallel")]
#[path = "../threads/mod.rs"]
mod threads;

use pnblock::s3tc::{Encoder, Mode, Report, Settings};
use pnblock::{Effort, Error, Format, Level, Metric, PixelFormat, Pixels, PixelsMut, rgtc};

/// What the blocks hold before an encode, to see that one refused writes
/// nothing.
const UNTOUCHED: u8 = 0xA5;

/// The bytes of an input that choose the encode; the rest are the pixels.
pub(crate) const HEADER: usize = 13;

/// The most pixels across and down of an image encoded by the exhaustive
/// search, which takes up to tens of milliseconds a block optimised.
const SEARCHED: [u32; 2] = [9, 4];

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

/// Every pixel format that BC1 is encoded from, and one it isn't.
const PIXELS: [PixelFormat; 4] = [
    PixelFormat::Rgba8,
    PixelFormat::Bgra8,
    PixelFormat::Rgb8,
    PixelFormat::Rg8,
];

/// Encodes the pixels of `data` as its header says, and holds the encode to
/// what it promises. An input too short for a header is let be.
///
/// The header is a byte each of: which of two formats, whether dark pixels may
/// be black, the effort and the metric; the pixel format, whether the rows are
/// packed, the blocks held to a threshold and those over it encoded again,
/// whether the formats are BC2 and BC3 and not the two of BC1, and of those
/// whether extremes are exact and the colour of clear pixels ignored; the
/// width less one; the height less one; the bytes past each row, with whether
/// the buffer is a byte short; the alpha cutoff; and the threshold. Then the
/// weights of red, green and blue, two bytes each, and of heavy ones, alpha's
/// is made of green's.
pub(crate) fn check(data: &[u8]) {
    let Some((header, bytes)) = data.split_first_chunk::<HEADER>() else {
        return;
    };
    let &[how, from, width, height, past, cutoff, threshold, ..] = header;
    let weight = |at: usize| u16::from_le_bytes([header[7 + 2 * at], header[8 + 2 * at]]);
    let weights = [weight(0), weight(1), weight(2)];
    let effort = EFFORTS[usize::from(how >> 2 & 7) % EFFORTS.len()];
    let metric = match how >> 5 & 3 {
        0 => Metric::Uniform,
        1 => Metric::Perceptual,
        // Light weights and any.
        2 => Metric::Weights([weights[0] % 60, weights[1] % 60, weights[2] % 60, 7]),
        _ => Metric::Weights([
            weights[0],
            weights[1],
            weights[2],
            weights[1].rotate_left(7),
        ]),
    };
    let pixels = PIXELS[usize::from(from & 3)];
    let (packed, held, again) = (from & 4 != 0, from & 8 != 0, from & 16 != 0);
    let (mut width, mut height) = (u32::from(width) + 1, u32::from(height) % 32 + 1);
    if effort == Effort::Reference || held && again && threshold & 1 == 1 {
        width = (width - 1) % SEARCHED[0] + 1;
        height = (height - 1) % SEARCHED[1] + 1;
    }
    let past = if packed { 0 } else { usize::from(past & 31) };
    let short = usize::from(past >= 24);

    let mut settings = match (from & 32 != 0, how & 1 != 0) {
        (false, false) => Settings::bc1(effort),
        (false, true) => Settings::bc1_alpha(effort),
        (true, false) => Settings::bc2(effort),
        (true, true) => Settings::bc3(effort),
    };
    settings = settings
        .with_metric(metric)
        .with_black(how & 2 != 0)
        .with_alpha_cutoff(cutoff)
        .with_exact_extremes(from & 64 != 0)
        .with_clear_color_ignored(from & 128 != 0);
    if held {
        settings = settings.with_threshold(threshold);
    }
    let without = settings;
    if again {
        let higher = [Effort::Default, Effort::Reference][usize::from(threshold & 1)];
        settings = settings.with_escalation(higher);
    }
    let format = settings.format();
    let stride = pixels.row_bytes(width).expect("a small size") + past;
    let len = pixels.len(width, height, stride).expect("a small size");
    // The input's bytes over and over, as many as the image takes.
    let source = if bytes.is_empty() { &[0][..] } else { bytes };
    let own: Vec<u8> = source.iter().copied().cycle().take(len).collect();
    let image = &own[..len - short];
    let image = if packed {
        Pixels::packed(image, width, height, pixels)
    } else {
        Pixels::new(image, width, height, stride, pixels)
    };

    let count = format.blocks_len(width, height).expect("a small size");
    let mut blocks = vec![UNTOUCHED; count];
    let encoder = Encoder::new(settings);
    let result = encoder.encode(image, &mut blocks);
    let what = format!("{settings:?} of {image:?}");
    // Whether the weights count a channel the format holds: BC1 has no alpha
    // to fit.
    let colors = format.block_bytes() == 8;
    let counts = !matches!(metric, Metric::Weights([0, 0, 0, alpha]) if colors || alpha == 0);
    if !format.encodes_from(pixels) || !counts || short != 0 {
        let error = result.expect_err(&what);
        let expected = if !format.encodes_from(pixels) {
            matches!(error, Error::Source { .. })
        } else if !counts {
            matches!(error, Error::Weights { .. })
        } else {
            matches!(error, Error::Pixels { .. })
        };
        assert!(expected, "{error}: {what}");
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
    if again {
        let mut first = vec![UNTOUCHED; count];
        let before = Encoder::new(without).encode(image, &mut first);
        let before = before.expect(&what);
        assert!(report.error() <= before.error(), "{what}");
        assert!(held || first == blocks, "{what}");
    }

    let texels = Texels {
        own: rgba(&own, pixels, stride, (width, height)),
        decoded: decode(format, &blocks, (width, height)),
        width: width as usize,
        height: height as usize,
    };
    // Read as BC1 with alpha, no pixel is transparent that should not be, but
    // the black that the settings let dark pixels have.
    let with_alpha = match format {
        Format::Bc1Rgb | Format::Bc1Rgba => decode(Format::Bc1Rgba, &blocks, (width, height)),
        _ => Vec::new(),
    };
    for (own, decoded) in texels.own.iter().zip(&with_alpha) {
        let clear = format == Format::Bc1Rgba && own[3] < cutoff;
        if clear {
            assert_eq!(decoded, &[0; 4], "{what}");
        } else if decoded[3] == 0 {
            assert!(settings.black() && format == Format::Bc1Rgb, "{what}");
        }
    }
    texels.held_to(&settings, &report, &blocks, &what);
}

/// An image's pixels, and what its blocks decode to.
struct Texels {
    own: Vec<[u8; 4]>,
    decoded: Vec<[u8; 4]>,
    width: usize,
    height: usize,
}

impl Texels {
    /// Holds `report` to what the blocks decode to.
    fn held_to(&self, settings: &Settings, report: &Report, blocks: &[u8], what: &str) {
        let weights = match settings.metric() {
            Metric::Uniform => Some([1; 4]),
            Metric::Weights(weights) => Some(weights.map(u64::from)),
            // The efforts' own.
            _ => None,
        };
        let format = settings.format();
        let has_clear = format == Format::Bc1Rgba;
        // BC2 and BC3 hold alpha apart, and their colours are always four.
        let apart = matches!(format, Format::Bc2 | Format::Bc3);
        let channels = if apart { 4 } else { 3 };
        let bytes = if apart { 16 } else { 8 };
        let mut alphas = [0; 2];
        // What the pixels and channels the error is of weigh together.
        let mut weighed = 0;
        let (mut error, mut worst, mut over, mut transparent) = (0, 0, 0, 0);
        let mut modes = [0; 2];
        let across = self.width.div_ceil(4);
        for (n, block) in blocks.chunks(bytes).enumerate() {
            let (left, top) = (4 * (n % across), 4 * (n / across));
            let places = (top..self.height.min(top + 4))
                .flat_map(|y| (left..self.width.min(left + 4)).map(move |x| y * self.width + x));
            let (mut own_error, mut furthest, mut furthest_color) = (0, 0, 0);
            let mut alpha = Vec::new();
            let (mut shown, before) = (Vec::new(), transparent);
            for at in places {
                let (own, decoded) = (self.own[at], self.decoded[at]);
                if has_clear && own[3] < settings.alpha_cutoff() {
                    transparent += 1;
                    continue;
                }
                let ignored = apart && settings.clear_color_ignored() && own[3] == 0;
                if !ignored {
                    shown.push([own[0], own[1], own[2]]);
                }
                for channel in 0..channels {
                    let off = u64::from(own[channel].abs_diff(decoded[channel]));
                    let weight = weights.map_or(1, |weights| weights[channel]);
                    if channel == 3 || !ignored {
                        own_error += weight * off * off;
                        weighed += weight;
                    }
                    if weight != 0 && (channel == 3 || !ignored) {
                        furthest = furthest.max(off);
                        if channel != 3 {
                            furthest_color = furthest_color.max(off);
                        }
                    }
                }
                if apart {
                    alpha.push((own[3], decoded[3]));
                }
            }
            for &(own, decoded) in &alpha {
                let off = own.abs_diff(decoded);
                if format == Format::Bc2 {
                    assert!(off <= 8 && (own % 17 != 0 || off == 0), "{what}");
                } else if settings.exact_extremes() && matches!(own, 0 | 255) {
                    assert_eq!(off, 0, "{what}");
                }
            }
            // Alphas within seven steps of each other are exact in BC3.
            let (least, most) = alpha
                .iter()
                .fold((255, 0), |(a, b), &(own, _)| (own.min(a), own.max(b)));
            if format == Format::Bc3 && most - least <= 7 {
                assert!(alpha.iter().all(|&(own, decoded)| own == decoded), "{what}");
            }
            // One colour comes as near as the format has it.
            let one = shown.iter().all(|color| color == &shown[0]);
            if one && settings.metric() == Metric::Uniform {
                let most = if transparent > before { 2 } else { 1 };
                assert!(
                    furthest_color <= most,
                    "{shown:?} off by {furthest_color}: {what}"
                );
            }
            error += own_error;
            worst = worst.max(own_error);
            over += u64::from(
                settings
                    .threshold()
                    .is_some_and(|limit| furthest > limit.into()),
            );
            let color = &block[bytes - 8..];
            let ends = [0, 2].map(|at| u16::from_le_bytes([color[at], color[at + 1]]));
            if apart {
                let one = ends[0] == ends[1] && color[4..] == [0; 4];
                assert!(ends[0] > ends[1] || one, "not in the order of four: {what}");
            }
            modes[usize::from(!apart && ends[0] <= ends[1])] += 1;
            alphas[usize::from(block[0] <= block[1])] += 1;
        }
        if weights.is_some() {
            assert_eq!((report.error(), report.worst()), (error, worst), "{what}");
            if error != 0 {
                let expected = 10.0 * (65025.0 * weighed as f64 / error as f64).log10();
                assert!(
                    (report.psnr() - expected).abs() < 1e-6,
                    "{expected}: {what}"
                );
            }
        }
        assert_eq!(report.error() == 0, report.psnr() == f64::INFINITY);
        assert_eq!(report.over(), settings.threshold().map(|_| over), "{what}");
        assert_eq!(report.transparent(), transparent, "{what}");
        assert_eq!(report.pixels() as usize, self.own.len(), "{what}");
        assert_eq!(report.blocks() as usize * bytes, blocks.len(), "{what}");
        let counted = [Mode::Four, Mode::Three].map(|mode| report.blocks_of(mode));
        assert_eq!(counted, modes, "{what}");
        let counted = [rgtc::Mode::Eight, rgtc::Mode::Six].map(|mode| report.alpha_blocks_of(mode));
        let alphas = if format == Format::Bc3 {
            alphas
        } else {
            [0; 2]
        };
        assert_eq!(counted, alphas, "{what}");
    }
}

/// The pixels of `bytes`, an image of `pixels` whose rows are `stride` bytes
/// apart, as RGBA.
fn rgba(
    bytes: &[u8],
    pixels: PixelFormat,
    stride: usize,
    (width, height): (u32, u32),
) -> Vec<[u8; 4]> {
    let size = pixels.bytes_per_pixel();
    let places = (0..height as usize).flat_map(|y| (0..width as usize).map(move |x| (x, y)));
    places
        .map(|(x, y)| {
            let pixel = &bytes[y * stride + x * size..][..size];
            match pixels {
                PixelFormat::Bgra8 => [pixel[2], pixel[1], pixel[0], pixel[3]],
                PixelFormat::Rgb8 => [pixel[0], pixel[1], pixel[2], 255],
                _ => [pixel[0], pixel[1], pixel[2], pixel[3]],
            }
        })
        .collect()
}

/// The pixels `blocks` of `format` decode to, as RGBA.
fn decode(format: Format, blocks: &[u8], (width, height): (u32, u32)) -> Vec<[u8; 4]> {
    let stride = 4 * width as usize;
    let mut out = vec![0; stride * height as usize];
    let target = PixelsMut::new(&mut out, width, height, stride, PixelFormat::Rgba8);
    pnblock::decode(format, blocks, target).expect("the encoder's own blocks");
    out.as_chunks::<4>().0.to_vec()
}
