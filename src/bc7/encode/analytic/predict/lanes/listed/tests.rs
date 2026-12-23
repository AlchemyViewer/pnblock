use super::super::super::super::Holds;
use super::super::tests::{image, limit};
use super::*;
use crate::bc7::encode::perceptual;
use crate::encode::Metric;
use crate::encode::color::check::Limit;
use std::vec;

/// The image `pixels` encoded as [`Effort::Default`](crate::Effort::Default)
/// encodes a block at a time.
fn by_block(
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    (weigh, tuning, limit): (&Weigh, &Tuning, Option<Limit>),
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    let level = crate::decode::best();
    for (n, bytes) in blocks.iter_mut().enumerate() {
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let fitted = encode_within(level, &mut stats, &texels, weigh, tuning, &FAMILIES, limit);
        *bytes = fitted.block.bytes();
        report.count(fitted.block.mode, texels.mask.count_ones(), fitted.error);
    }
    report
}

/// The encode with the planes of the choices checked in lanes makes the
/// blocks and the report of the encode a block at a time, at every
/// instruction set the machine has, the scalar fallback included, under
/// several metrics: weights that sum, over their greatest common
/// divisor, to as much as the fit's lanes hold or less; with alpha of no
/// weight; to more, where each block's choices are fitted alone; with a
/// colour of none, where the image is encoded a block at a time; and the
/// perceptual metric's. On a thread of a large stack, since the
/// fallback's lanes, one at a time and unoptimised, take far more than a
/// test thread has.
#[test]
fn every_level_makes_the_blocks_of_a_block_at_a_time() {
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(every_level_alike)
        .expect("a thread")
        .join()
        .expect("no panic");
}

fn every_level_alike() {
    let mut brought = 0;
    // One batch with blocks past the image's edges, several, and
    // alpha's soft edges.
    for (width, height, seed, soft) in [
        (37, 29, 7, false),
        (130, 45, 8, false),
        (37, 29, 7, true),
        (130, 45, 8, true),
    ] {
        let rgba = image(width, height, seed, soft);
        let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        let count = across * height.div_ceil(4);
        // Read in their unit, as an encode reads them, and an opaque
        // block's apart.
        for weigh in [
            [1; 4],
            [1, 2, 3, 4],
            [1, 1, 1, 7],
            [2, 1, 1, 1],
            // Alpha of no weight, carried in the lanes; a colour of
            // none, encoded a block at a time.
            [1, 1, 1, 0],
            [3, 5, 1, 0],
            [0, 1, 1, 1],
            [1, 0, 1, 1],
            // As much as the lanes hold, and 256 over a divisor of 2.
            [9, 1, 1, 244],
            [200, 30, 20, 6],
            // More than the lanes hold, over a divisor of 1; alpha of
            // no weight among them.
            [65535, 7, 4097, 300],
            [299, 587, 114, 1000],
            [299, 587, 114, 0],
        ]
        .map(Weigh::normalised)
        .into_iter()
        .chain([perceptual::weigh(
            Metric::Perceptual,
            crate::Effort::Default,
        )]) {
            // As an encode holds its blocks, and as an escalation does.
            for (exact, tuning, limit) in [
                (false, &DEFAULT, None),
                (true, &DEFAULT_EXACT, None),
                (false, &DEFAULT, limit(16, false)),
                (true, &DEFAULT_EXACT, limit(6, true)),
            ] {
                let mut first = vec![[0u8; 16]; count];
                let expected = by_block(&pixels, &mut first, across, (&weigh, tuning, limit));
                if limit.is_some() {
                    let mut plain = vec![[0u8; 16]; count];
                    by_block(&pixels, &mut plain, across, (&weigh, tuning, None));
                    brought += plain.iter().zip(&first).filter(|(a, b)| a != b).count();
                }
                for level in crate::decode::every_level() {
                    let mut blocks = vec![[0u8; 16]; count];
                    let report = super::super::super::encode_listed(
                        level,
                        &pixels,
                        &mut blocks,
                        across,
                        &weigh,
                        Holds { exact, limit },
                    );
                    assert!(
                        blocks == first && report == expected,
                        "{level:?}, {weigh:?}, exact {exact}, {limit:?}"
                    );
                }
            }
        }
    }
    assert!(brought > 0, "some blocks are brought within the limit");
}
