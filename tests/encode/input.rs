//! Encoding any pixels as BC7, with any settings, either refuses sizes
//! that do not agree as documented and writes nothing, or writes blocks
//! that keep every promise an encode makes of them: none is the reserved
//! block, and each block's fields pack back to its bytes; the report says
//! what the blocks decode to (their error by the metric, the worst, the
//! pixels, the modes, the blocks over the threshold and the alpha by
//! class); a block whose pixels are all opaque decodes opaque at each of
//! them wherever alpha counts; with exact extremes every alpha of 0 or 255
//! decodes exactly; and a block of one colour decodes to it exactly and
//! always as the same bytes, and wherever alpha counts, only a block whose
//! pixels are all opaque is coded in a mode without alpha, with the pass for
//! size or without.
//! The same blocks and report come again from an encode with a scratch
//! reused from input to input, of the pixels with every byte outside the
//! image changed, from bands of block rows encoded each below the last,
//! every other band with the scratch, spread over a pool of threads, and at
//! every instruction set the machine has. Told each block's choice
//! (`Job::choices`), with the scratch or without, an encode obeys it,
//! whatever it costs, and reports the blocks it made, with the counts its
//! settings ask for; told the choices an encode made, it makes the same
//! blocks and report again, but where an escalation or the pass for size
//! changed blocks; told one choice too few or too many, it refuses and
//! writes nothing.
//!
//! The input's first sixteen bytes choose the encode: the first, the
//! image's width in bits 0-4 and the bytes a row's stride runs past it in
//! bits 5-7; the second, the height in bits 0-4, the pixel order in bits
//! 5-6 (RGBA, BGRA, RGB, or RGBA in a large image, whose sizes [`size`]
//! says) and the bands' block rows less 1 in bit 7;
//! the third, the effort in bits 0-2 (`Effort`'s order, modulo 5), the
//! metric in bits 3-4 (uniform, perceptual, weights, weights), the pass
//! for size in bits 5-6 (none, standard, normal map, none) and exact
//! extremes in bit 7; the fourth, a threshold in bit 0, an escalation in
//! bit 1 and its effort in bits 2-4, the alpha counts in bit 5, the clear
//! colour ignored in bit 6 and the told choices in bit 7 (the encode's
//! own, then the pixels' bytes two at a time, little-endian, modulo the
//! 285 choices in `Choice::all`'s order); the fifth, the threshold; the
//! sixth, the instruction set the scratch's and the bands' encodes are
//! held to in bits 0-2 (the machine's best, then `Level`'s order), sizes
//! that do not agree in bits 3-5 (pixels a byte short, a stride a byte
//! short, a block too few or too many) and the bytes the buffer runs past
//! the image in bits 6-7; the seventh, a step; the eighth, the flat
//! blocks, block `n` where bit `n % 8` is set; the next eight, the
//! weights, red, green, blue and alpha, two bytes each, little-endian. The
//! rest are the pixels, repeated to fill the buffer, each copy with the
//! step added to every byte of the copy before, so that a short input
//! makes varied pixels and a step of 0 the same ones again; each flat
//! block's pixels are then all its top left pixel, so that blocks of one
//! colour lie beside others. The reference effort, at milliseconds a
//! block, encodes an image of one block or two; of more, the default
//! effort takes its place. A large image is encoded at the machine's best
//! instruction set and the one chosen alone, for the time it takes.
//!
//! The fuzz target `encode` checks libFuzzer's inputs here, and the
//! encoder's tests inputs they make up.

#[cfg(feature = "parallel")]
#[path = "../threads/mod.rs"]
mod threads;

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{Block, Choice, Encoder, Mode, Report, Scratch, Settings};
use pnblock::{Effort, Error, Format, Level, Metric, PixelFormat, Pixels, PixelsMut};

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

/// Every instruction set an encoder can be held to; the machine lacks some.
const LEVELS: [Level; 5] = [
    Level::Avx512,
    Level::Avx2,
    Level::Sse4_2,
    Level::Neon,
    Level::WasmSimd128,
];

/// The scratch every input's encodes reuse, as the previous input left it.
static SCRATCH: Mutex<Option<Box<Scratch>>> = Mutex::new(None);

/// The bytes of a pixel to encode.
#[derive(Clone, Copy, Debug)]
enum Order {
    Rgba,
    Bgra,
    Rgb,
}

impl Order {
    const fn bytes(self) -> usize {
        match self {
            Self::Rgba | Self::Bgra => 4,
            Self::Rgb => 3,
        }
    }

    fn pixels(self, data: &[u8], width: u32, height: u32, stride: usize) -> Pixels<'_> {
        match self {
            Self::Rgba => Pixels::rgba8(data, width, height, stride),
            Self::Bgra => Pixels::bgra8(data, width, height, stride),
            Self::Rgb => Pixels::rgb8(data, width, height, stride),
        }
    }

    /// The pixel at the start of `from`, as RGBA.
    fn rgba(self, from: &[u8]) -> [u8; 4] {
        match self {
            Self::Rgba => [from[0], from[1], from[2], from[3]],
            Self::Bgra => [from[2], from[1], from[0], from[3]],
            Self::Rgb => [from[0], from[1], from[2], 255],
        }
    }
}

/// A refusal of sizes, as its fields read. An [`Error`]'s variants may
/// gain fields, so only the crate makes one; a test reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    Blocks {
        width: u32,
        height: u32,
        expected: usize,
        found: usize,
    },
    Stride {
        width: u32,
        stride: usize,
        row: usize,
    },
    Pixels {
        expected: usize,
        found: usize,
    },
    Choices {
        expected: usize,
        found: usize,
    },
}

impl Refusal {
    /// The refusal `error` is.
    fn of(error: Error) -> Self {
        match error {
            Error::Blocks {
                width,
                height,
                expected,
                found,
                ..
            } => Self::Blocks {
                width,
                height,
                expected,
                found,
            },
            Error::Stride {
                width, stride, row, ..
            } => Self::Stride { width, stride, row },
            Error::Pixels {
                expected, found, ..
            } => Self::Pixels { expected, found },
            Error::Choices {
                expected, found, ..
            } => Self::Choices { expected, found },
            error => panic!("not a refusal of sizes: {error}"),
        }
    }
}

/// Sizes an encode refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    PixelsShort,
    StrideShort,
    BlockTooFew,
    BlockTooMany,
}

/// What a unit of squared error in each channel counts in the report of a
/// block whose pixels are all opaque or not, under `metric` at `effort`:
/// the perceptual metric's weights are each effort's own, in 32nds of the
/// uniform metric's unit, as `src/bc7/encode/weigh.rs` tunes them.
fn counted(metric: Metric, effort: Effort, opaque: bool) -> [u64; 4] {
    match metric {
        Metric::Weights(weights) => weights.map(u64::from),
        Metric::Perceptual if !opaque => [32; 4],
        Metric::Perceptual => match effort {
            Effort::Faster => [24, 51, 21, 32],
            Effort::Fast => [30, 37, 29, 32],
            _ => [21, 58, 17, 32],
        },
        _ => [1; 4],
    }
}

/// The report's counts of pixels by alpha: clear, opaque and in between,
/// in that order; none where the settings don't ask for them.
pub(crate) fn alpha_of(report: &Report) -> Option<[u64; 3]> {
    report
        .alpha()
        .map(|alpha| [alpha.clear(), alpha.opaque(), alpha.partial()])
}

/// Whether `settings` ask for RDO: never in a build without it
/// (`unstable-rdo`).
pub(crate) fn rdo_asked(settings: &Settings) -> bool {
    #[cfg(feature = "unstable-rdo")]
    return settings.rdo().is_some();
    #[cfg(not(feature = "unstable-rdo"))]
    {
        let _ = settings;
        false
    }
}

/// `blocks` decoded as RGBA, a pixel each.
fn decode(blocks: &[u8], width: u32, height: u32) -> Vec<[u8; 4]> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut out = vec![0u8; 4 * w * h];
    let pixels = PixelsMut::new(&mut out, width, height, 4 * w, PixelFormat::Rgba8);
    pnblock::decode(Format::Bc7, blocks, pixels).expect("the image's own blocks");
    out.as_chunks::<4>().0.to_vec()
}

/// The error of `blocks` against `rgba`, the pixels of an image `width`
/// by `height`, as the report counts it under `settings`; the worst
/// block's; and the blocks over the settings' threshold, where they set
/// one.
fn measured(
    blocks: &[u8],
    rgba: &[[u8; 4]],
    (width, height): (usize, usize),
    settings: &Settings,
) -> (u64, u64, Option<u64>) {
    let decoded = decode(blocks, width as u32, height as u32);
    let across = width.div_ceil(4);
    let (mut error, mut worst, mut over) = (0u64, 0u64, 0u64);
    for n in 0..blocks.len() / 16 {
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let present: Vec<usize> = (top..height.min(top + 4))
            .flat_map(|y| (left..width.min(left + 4)).map(move |x| y * width + x))
            .collect();
        let opaque = present.iter().all(|&at| rgba[at][3] == 255);
        let weights = counted(settings.metric(), settings.effort(), opaque);
        let (mut block, mut far) = (0u64, false);
        for &at in &present {
            let (pixel, decoded) = (rgba[at], decoded[at]);
            for c in 0..4 {
                let d = u64::from(pixel[c].abs_diff(decoded[c]));
                block += weights[c] * d * d;
                let seen = c == 3 || !(settings.clear_color_ignored() && pixel[3] == 0);
                let beyond = settings.threshold().is_some_and(|t| d > u64::from(t));
                far |= weights[c] != 0 && seen && beyond;
            }
        }
        error += block;
        worst = worst.max(block);
        over += u64::from(far);
    }
    (error, worst, settings.threshold().map(|_| over))
}

/// Holds `blocks` to the choices they were told, one a block, and `report`
/// to their modes.
fn obeyed(blocks: &[u8], choices: &[Choice], report: &Report, settings: &Settings) {
    let mut modes = [0u64; 8];
    for (n, (bytes, &choice)) in blocks.as_chunks::<16>().0.iter().zip(choices).enumerate() {
        assert_ne!(bytes[0], 0, "block {n} is the reserved one: {settings:?}");
        let block = Block::parse(bytes).expect("a first byte that is not 0");
        assert_eq!(block.pack(), Ok(*bytes), "block {n}: {settings:?}");
        assert_eq!(
            Choice::of(&block),
            Some(choice),
            "block {n} was told {choice:?}: {settings:?}"
        );
        modes[usize::from(block.mode.number())] += 1;
    }
    assert_eq!(report.blocks(), choices.len() as u64, "{settings:?}");
    for mode in Mode::ALL {
        let blocks = modes[usize::from(mode.number())];
        assert_eq!(report.blocks_of(mode), blocks, "{mode:?}: {settings:?}");
    }
}

/// Whether the header's second byte chooses a large image.
const fn large(tall: u8) -> bool {
    tall >> 5 & 3 == 3
}

/// The width and height of the image that the header's first two bytes
/// choose: up to 31 pixels a side; or, large, 253 to 284 across and 13 to 20
/// down. Those are 256 blocks to 355, and the encoder takes a batch of 256 at
/// a time: a full one, most often with another after it.
pub(crate) fn size(shape: u8, tall: u8) -> (u32, u32) {
    let (x, y) = (u32::from(shape & 31), u32::from(tall & 31));
    if large(tall) {
        (253 + x, 13 + y % 8)
    } else {
        (x, y)
    }
}

/// Encodes as `data` chooses and holds the encode to its promises; panics
/// where one is broken.
pub(crate) fn check(data: &[u8]) {
    let Some((header, rest)) = data.split_first_chunk::<16>() else {
        return;
    };
    let [
        shape,
        tall,
        how,
        asks,
        threshold,
        other,
        step,
        flat,
        weights @ ..,
    ] = *header;
    let (width, height) = size(shape, tall);
    let (w, h) = (width as usize, height as usize);
    let order = [Order::Rgba, Order::Bgra, Order::Rgb, Order::Rgba][usize::from(tall >> 5 & 3)];
    let band = 1 + usize::from(tall >> 7);
    let across = w.div_ceil(4);
    let count = across * h.div_ceil(4);

    // The settings, the reference effort only for an image of one block or
    // two.
    let slow = |effort: Effort| match effort {
        Effort::Reference if count > 2 => Effort::Default,
        effort => effort,
    };
    let effort = slow(EFFORTS[usize::from(how & 7) % 5]);
    let weights: [u16; 4] =
        std::array::from_fn(|c| u16::from_le_bytes([weights[2 * c], weights[2 * c + 1]]));
    let metric = match how >> 3 & 3 {
        0 => Metric::Uniform,
        1 => Metric::Perceptual,
        _ => Metric::Weights(weights),
    };
    // Weights that count nothing are refused, whatever the image.
    if metric == Metric::Weights([0; 4]) {
        let encoder = Encoder::new(Settings::new(effort).with_metric(metric));
        let refused = encoder.encode(Pixels::rgba8(&[0; 4], 1, 1, 4), &mut [0; 16]);
        assert!(matches!(refused, Err(Error::Weights { .. })), "{refused:?}");
        return;
    }
    // RDO where the build has it (`unstable-rdo`); none where it hasn't.
    #[cfg(feature = "unstable-rdo")]
    let rdo = match how >> 5 & 3 {
        1 => Some(Rdo::Standard),
        2 => Some(Rdo::NormalMap),
        _ => None,
    };
    let mut settings = Settings::new(effort).with_metric(metric);
    settings = settings.with_exact_extremes(how >> 7 == 1);
    if asks & 1 == 1 {
        settings = settings.with_threshold(threshold);
    }
    if asks >> 1 & 1 == 1 {
        settings = settings.with_escalation(slow(EFFORTS[usize::from(asks >> 2 & 7) % 5]));
    }
    settings = settings
        .with_alpha_counts(asks >> 5 & 1 == 1)
        .with_clear_color_ignored(asks >> 6 & 1 == 1);
    // The settings without the pass for size, and with it where it is
    // asked for.
    #[cfg(feature = "unstable-rdo")]
    let plain = settings;
    #[cfg(feature = "unstable-rdo")]
    if let Some(rdo) = rdo {
        settings = settings.with_rdo(rdo);
    }
    let encoder = Encoder::new(settings);
    let chosen = match other & 7 {
        k @ 1..=5 => Encoder::at(settings, LEVELS[usize::from(k) - 1]).unwrap_or(encoder),
        _ => encoder,
    };
    let fault = match other >> 3 & 7 {
        1 => Some(Fault::PixelsShort),
        2 => Some(Fault::StrideShort),
        3 => Some(Fault::BlockTooFew),
        4 => Some(Fault::BlockTooMany),
        _ => None,
    };

    // The pixels, and the blocks' buffer.
    let row = order.bytes() * w;
    let stride = match fault {
        Some(Fault::StrideShort) => row.saturating_sub(1),
        _ => row + usize::from(shape >> 5),
    };
    let needed = if w == 0 || h == 0 {
        0
    } else {
        stride * (h - 1) + row
    };
    let len = match fault {
        Some(Fault::PixelsShort) => needed.saturating_sub(1),
        _ => needed + usize::from(other >> 6),
    };
    let source = if rest.is_empty() { &[0][..] } else { rest };
    let mut buffer: Vec<u8> = (0..len)
        .map(|i| {
            let copy = (i / source.len()) as u8;
            source[i % source.len()].wrapping_add(copy.wrapping_mul(step))
        })
        .collect();
    let bytes = order.bytes();
    for n in (0..count).filter(|n| flat >> (n % 8) & 1 == 1) {
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let from = top * stride + bytes * left;
        for y in top..h.min(top + 4) {
            for x in left..w.min(left + 4) {
                let to = y * stride + bytes * x;
                if from + bytes <= len && to + bytes <= len {
                    buffer.copy_within(from..from + bytes, to);
                }
            }
        }
    }
    let image = order.pixels(&buffer, width, height, stride);
    let expected = 16 * count;
    let blocks_len = match fault {
        Some(Fault::BlockTooFew) if expected > 0 => expected - 16,
        Some(Fault::BlockTooFew | Fault::BlockTooMany) => expected + 16,
        _ => expected,
    };

    // What the sizes come to, in the order an encode checks them.
    let refusal = if blocks_len != expected {
        Some(Refusal::Blocks {
            width,
            height,
            expected,
            found: blocks_len,
        })
    } else if count == 0 {
        None
    } else if stride < row {
        Some(Refusal::Stride { width, stride, row })
    } else if buffer.len() < needed {
        Some(Refusal::Pixels {
            expected: needed,
            found: buffer.len(),
        })
    } else {
        None
    };
    let mut blocks = vec![0xE7u8; blocks_len];
    let result = encoder.encode(image, &mut blocks);
    // A check that panicked while it held the scratch leaves it as any
    // encode may: the next takes it as it is.
    let mut scratch = SCRATCH.lock().unwrap_or_else(PoisonError::into_inner);
    let scratch = scratch.get_or_insert_with(|| {
        const NEW: Scratch = Scratch::new();
        Box::new(NEW)
    });
    if let Some(refusal) = refusal {
        assert_eq!(result.map_err(Refusal::of), Err(refusal), "{settings:?}");
        assert!(blocks.iter().all(|&byte| byte == 0xE7), "written");
        let result = chosen.job(image, &mut blocks).scratch(scratch).encode();
        let result = result.map_err(Refusal::of);
        assert_eq!(result, Err(refusal), "{settings:?}, with a scratch");
        assert!(blocks.iter().all(|&byte| byte == 0xE7), "written");
        return;
    }
    let report = result.unwrap_or_else(|error| panic!("{error}: {settings:?}"));

    // The pixels as RGBA, and the blocks as they decode.
    let mut rgba = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            rgba.push(order.rgba(&buffer[y * stride + order.bytes() * x..]));
        }
    }
    let decoded = decode(&blocks, width, height);

    // Each block held to its pixels, and what the report says of it.
    let alpha_weighed = counted(metric, effort, false)[3] != 0;
    let mut solid = HashMap::new();
    let (mut error, mut worst, mut modes) = (0u64, 0u64, [0u64; 8]);
    let (mut over, mut alpha) = (0u64, [0u64; 3]);
    for (n, bytes) in blocks.as_chunks::<16>().0.iter().enumerate() {
        assert_ne!(bytes[0], 0, "block {n} is the reserved one: {settings:?}");
        let block = Block::parse(bytes).expect("a first byte that is not 0");
        assert_eq!(block.pack(), Ok(*bytes), "block {n}: {settings:?}");
        modes[usize::from(block.mode.number())] += 1;
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let present: Vec<usize> = (top..h.min(top + 4))
            .flat_map(|y| (left..w.min(left + 4)).map(move |x| y * w + x))
            .collect();
        let opaque = present.iter().all(|&at| rgba[at][3] == 255);
        let weights = counted(metric, effort, opaque);
        let (mut block_error, mut far) = (0u64, false);
        for &at in &present {
            let (pixel, decoded) = (rgba[at], decoded[at]);
            for c in 0..4 {
                let d = u64::from(pixel[c].abs_diff(decoded[c]));
                block_error += weights[c] * d * d;
                let seen = c == 3 || !(settings.clear_color_ignored() && pixel[3] == 0);
                far |= weights[c] != 0 && seen && d > u64::from(threshold);
            }
            alpha[match pixel[3] {
                0 => 0,
                255 => 1,
                _ => 2,
            }] += 1;
            if settings.exact_extremes() && alpha_weighed && matches!(pixel[3], 0 | 255) {
                assert_eq!(
                    decoded[3], pixel[3],
                    "an extreme alpha in block {n}: {settings:?}"
                );
            }
        }
        error += block_error;
        worst = worst.max(block_error);
        over += u64::from(far);
        if opaque && alpha_weighed {
            for &at in &present {
                assert_eq!(decoded[at][3], 255, "block {n} is opaque: {settings:?}");
            }
        }
        if !opaque && alpha_weighed {
            assert_ne!(
                block.mode.alpha_bits(),
                0,
                "block {n} has alpha: {settings:?}"
            );
        }
        // A block of one colour.
        let color = rgba[present[0]];
        if present.iter().all(|&at| rgba[at] == color) {
            for &at in &present {
                assert_eq!(
                    decoded[at], color,
                    "block {n} is of one colour: {settings:?}"
                );
            }
            let same = *solid.entry(color).or_insert_with(|| {
                let one = Encoder::new(Settings::new(Effort::Fastest));
                let mut bytes = [0u8; 16];
                let pixels = Pixels::rgba8(&color, 1, 1, 4);
                one.job(pixels, &mut bytes)
                    .scratch(scratch)
                    .encode()
                    .expect("a pixel");
                bytes
            });
            assert_eq!(
                *bytes, same,
                "block {n} of one colour {color:?}: {settings:?}"
            );
        }
    }
    assert_eq!(report.error(), error, "{settings:?}");
    assert_eq!(report.worst(), worst, "{settings:?}");
    assert_eq!(report.pixels(), (w * h) as u64, "{settings:?}");
    assert_eq!(report.blocks(), count as u64, "{settings:?}");
    for mode in Mode::ALL {
        let blocks = modes[usize::from(mode.number())];
        assert_eq!(report.blocks_of(mode), blocks, "{mode:?}: {settings:?}");
    }
    // Counted where the settings ask, if only to 0, and none otherwise.
    let over = settings.threshold().map(|_| over);
    assert_eq!(report.over(), over, "{settings:?}");
    let alpha = settings.alpha_counts().then_some(alpha);
    assert_eq!(alpha_of(&report), alpha, "{settings:?}");
    #[cfg(feature = "unstable-rdo")]
    if settings.rdo().is_none() {
        assert_eq!(report.rewritten(), None, "{settings:?}");
    } else if effort == Effort::Reference {
        assert_eq!(report.rewritten(), Some(0), "{settings:?}");
    } else {
        // The blocks the pass wrote other than the effort made them.
        let mut made = vec![0u8; blocks.len()];
        Encoder::new(plain)
            .encode(image, &mut made)
            .expect("sizes that agree");
        let changed = blocks
            .as_chunks::<16>()
            .0
            .iter()
            .zip(made.as_chunks::<16>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(report.rewritten(), Some(changed as u64), "{settings:?}");
    }

    // With a scratch from the inputs before, held to the level chosen, of
    // the pixels with every byte the image does not have changed.
    let whole = (blocks, report);
    let mut changed = buffer.clone();
    for (i, byte) in changed.iter_mut().enumerate() {
        if !(w > 0 && i / stride < h && i % stride < row) {
            *byte ^= 0xFF;
        }
    }
    let mut blocks = vec![0x3Cu8; expected];
    let pixels = order.pixels(&changed, width, height, stride);
    let report = chosen
        .job(pixels, &mut blocks)
        .scratch(scratch)
        .encode()
        .expect("sizes that agree");
    assert!((blocks, report) == whole, "a scratch: {settings:?}");

    // In bands of block rows, each below the last, every other one with
    // the scratch.
    let mut blocks = vec![0x3Cu8; expected];
    let mut merged = Report::default();
    let mut top = 0;
    while top < h {
        let rows = (4 * band).min(h - top);
        // An image of no width has no pixels to start a band at.
        let from = buffer.get(stride * top..).unwrap_or_default();
        let pixels = order.pixels(from, width, rows as u32, stride);
        let (done, below) = blocks.split_at_mut(16 * across * (top / 4));
        let above = done
            .len()
            .checked_sub(16 * across)
            .map_or(&[][..], |at| &done[at..]);
        let blocks = &mut below[..16 * across * rows.div_ceil(4)];
        let job = chosen.job(pixels, blocks).below(above);
        let job = if top / (4 * band) % 2 == 0 {
            job.scratch(scratch)
        } else {
            job
        };
        let report = job.encode().expect("sizes that agree");
        merged.merge(&report);
        top += rows;
    }
    // An image of no rows has no bands: merging none counts nothing,
    // where its own encode counts what the settings ask.
    assert!(
        h == 0 || (blocks, merged) == whole,
        "bands of {band}: {settings:?}"
    );

    // Spread over threads, the caller's with the scratch. Where the crate is
    // fuzzed, each row of blocks is a band of its own; elsewhere only RDO's
    // pass and the reference effort spread an image this small.
    #[cfg(feature = "parallel")]
    {
        let mut blocks = vec![0x3Cu8; expected];
        let job = chosen.job(image, &mut blocks).scratch(scratch);
        let report = job.parallel_in(threads::pool()).encode();
        let report = report.expect("sizes that agree");
        assert!((blocks, report) == whole, "threads: {settings:?}");
    };

    // At every instruction set the machine has, but the best, at which the
    // first encode ran; not a large image, whose encodes above were at the
    // one chosen.
    for level in LEVELS {
        let Some(at) = Encoder::at(settings, level) else {
            continue;
        };
        if large(tall) || at.level() == encoder.level() {
            continue;
        }
        let mut blocks = vec![0x3Cu8; expected];
        let report = at.encode(image, &mut blocks).expect("sizes that agree");
        assert!((blocks, report) == whole, "{level:?}: {settings:?}");
    }

    if asks >> 7 == 0 {
        return;
    }
    // Told the choices the encode made, the same blocks and report again,
    // but where an escalation or the pass for size changed blocks; with the
    // scratch, which an encode told its choices does not use.
    let made: Vec<Choice> = whole
        .0
        .as_chunks::<16>()
        .0
        .iter()
        .map(|bytes| {
            let block = Block::parse(bytes).expect("a first byte that is not 0");
            Choice::of(&block).expect("a block's fields fit its mode")
        })
        .collect();
    let mut blocks = vec![0x3Cu8; expected];
    let report = encoder
        .job(image, &mut blocks)
        .choices(&made)
        .scratch(scratch)
        .encode()
        .expect("a choice for each block");
    obeyed(&blocks, &made, &report, &settings);
    let escalated = settings.escalation().is_some() && settings.threshold().is_some();
    let rewritten = rdo_asked(&settings) && effort != Effort::Reference;
    if !escalated && !rewritten {
        assert!(
            (blocks, report) == whole,
            "the encode's choices: {settings:?}"
        );
    }

    // Told choices of the input's own, each obeyed, whatever it costs, and
    // the error the blocks make counted. The counts are those the settings
    // ask for: the pixels' alpha as the encode's own, and none of the
    // blocks chosen again for its size.
    let all: Vec<Choice> = Choice::all().collect();
    let told: Vec<Choice> = (0..count)
        .map(|n| {
            let at = |i: usize| source[i % source.len()];
            let pick = u16::from_le_bytes([at(2 * n), at(2 * n + 1)]);
            all[usize::from(pick) % all.len()]
        })
        .collect();
    let mut blocks = vec![0x3Cu8; expected];
    let report = encoder
        .job(image, &mut blocks)
        .choices(&told)
        .encode()
        .expect("a choice for each block");
    obeyed(&blocks, &told, &report, &settings);
    let (error, worst, over) = measured(&blocks, &rgba, (w, h), &settings);
    assert_eq!(report.error(), error, "told choices: {settings:?}");
    assert_eq!(report.worst(), worst, "told choices: {settings:?}");
    assert_eq!(report.over(), over, "told choices: {settings:?}");
    assert_eq!(
        report.alpha(),
        whole.1.alpha(),
        "told choices: {settings:?}"
    );
    #[cfg(feature = "unstable-rdo")]
    assert_eq!(
        report.rewritten(),
        settings.rdo().map(|_| 0),
        "told choices: {settings:?}"
    );

    // One choice too few, or for an image of no blocks one too many,
    // refused with nothing written.
    let wrong = if count > 0 {
        &told[..count - 1]
    } else {
        &all[..1]
    };
    let mut blocks = vec![0x3Cu8; expected];
    let result = encoder.job(image, &mut blocks).choices(wrong).encode();
    let refusal = Refusal::Choices {
        expected: count,
        found: wrong.len(),
    };
    assert_eq!(result.map_err(Refusal::of), Err(refusal), "{settings:?}");
    assert!(blocks.iter().all(|&byte| byte == 0x3C), "written");
}
