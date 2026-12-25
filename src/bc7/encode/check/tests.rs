use std::format;
use std::vec;
use std::vec::Vec;

use fearless_simd::Level;

use super::Bc7;
use crate::bc7::encode::perceptual;
use crate::bc7::encode::{Effort, Encoder, Metric, Settings};
use crate::encode::color::AlphaCounts;
use crate::encode::color::check::{Limit, RUN, over};
use crate::encode::color::source::Order;
use crate::pixels::{PixelFormat, Pixels, PixelsMut};
use crate::testing::{fallback, fresh, standard_rdo};

/// Each run's mask marks the blocks with a pixel off by more than the
/// threshold in a weighed channel, the colour of clear pixels left out
/// where asked, and no other, and its errors are those the encode's
/// report sums, of every channel either way, at every level the machine
/// has: on an image of RGBA with some pixels clear and a band opaque,
/// its BGRA behind a stride with other bytes in its gaps, and its RGB,
/// wider than a run and cut at both edges, with weights the lanes sum,
/// weights too large for them, weights that leave red out, and weights
/// of opaque blocks apart.
#[test]
fn a_runs_mask_marks_the_blocks_over_and_no_other() {
    let (width, height) = (150u32, 9u32);
    for own in [0x2545_f491, fresh(0x2545_f491)] {
        let mut seed = own as u32 | 1;
        let rgba: Vec<u8> = (0..width * height * 4)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let ramp = (i / 4 % width * 3 + i / 4 / width * 11) as u8;
                if i % 4 == 3 && i / 4 % width < 32 {
                    255
                } else if i % 4 == 3 && (i / 4).is_multiple_of(5) {
                    0
                } else if seed >> 29 == 0 {
                    (seed >> 21) as u8
                } else {
                    ramp
                }
            })
            .collect();
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        // Five bytes past each row, which no pixel reads.
        let gapped = 4 * width as usize + 5;
        let mut bgra = vec![0x5au8; gapped * height as usize];
        for (row, from) in bgra.chunks_mut(gapped).zip(rgba.chunks(4 * width as usize)) {
            let (row, _) = row.as_chunks_mut::<4>();
            for (to, p) in row.iter_mut().zip(from.as_chunks::<4>().0) {
                *to = [p[2], p[1], p[0], p[3]];
            }
        }
        let across = width.div_ceil(4) as usize;
        let count = across * height.div_ceil(4) as usize;
        let best = Level::try_detect().unwrap_or(Level::baseline());
        let levels: Vec<Level> = [best, Level::baseline()]
            .into_iter()
            .chain(fallback())
            .collect();
        let mut clear_left_out = false;
        let rgba8 = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
        let bgra8 = Pixels::bgra8(&bgra, width, height, gapped);
        let rgb8 = Pixels::rgb8(&rgb, width, height, 3 * width as usize);
        for (pixels, metric) in [
            (rgba8, Metric::Uniform),
            (bgra8, Metric::Uniform),
            (rgba8, Metric::Weights([3, 5, 1, 0])),
            (bgra8, Metric::Weights([0, 5, 9, 2])),
            (rgb8, Metric::Uniform),
            (rgba8, Metric::Weights([65535, 7, 4097, 300])),
            (bgra8, Metric::Weights([300, 7, 4097, 65535])),
            (rgba8, Metric::Perceptual),
            (bgra8, Metric::Perceptual),
            (rgb8, Metric::Perceptual),
        ] {
            let weigh = perceptual::weigh(metric, Effort::Fastest).counted();
            // The channels weighed, the same in a block of either kind.
            let weights = weigh.weights;
            let mut blocks = vec![0u8; 16 * count];
            let report = Encoder::new(Settings::new(Effort::Fastest).with_metric(metric))
                .encode(pixels, &mut blocks)
                .expect("sizes that agree");
            let mut decoded = vec![0u8; 4 * (width * height) as usize];
            crate::decode(
                crate::Format::Bc7,
                &blocks,
                PixelsMut::new(
                    &mut decoded,
                    width,
                    height,
                    4 * width as usize,
                    PixelFormat::Rgba8,
                ),
            )
            .expect("sizes that agree");
            let (blocks, _) = blocks.as_chunks::<16>();
            for (threshold, clear) in [(0u8, false), (6, false), (20, false), (0, true), (6, true)]
            {
                let limit = Limit {
                    threshold,
                    clear_color_ignored: clear,
                    error_of_shown: false,
                    cutoff: 0,
                };
                let mut want = vec![false; count];
                let mut color_alone = vec![false; count];
                for (n, off) in want.iter_mut().enumerate() {
                    let (bx, by) = (4 * (n % across), 4 * (n / across));
                    for y in by..(by + 4).min(height as usize) {
                        for x in bx..(bx + 4).min(width as usize) {
                            let at = y * width as usize + x;
                            let src: [u8; 4] = if Order::of(&pixels) == Order::Rgb {
                                [rgb[3 * at], rgb[3 * at + 1], rgb[3 * at + 2], 255]
                            } else {
                                rgba[4 * at..4 * at + 4].try_into().unwrap()
                            };
                            let got = &decoded[4 * at..4 * at + 4];
                            let beyond =
                                |c: usize| weights[c] != 0 && src[c].abs_diff(got[c]) > threshold;
                            let hidden = clear && src[3] == 0;
                            *off |= (0..4).any(|c| beyond(c) && !(hidden && c < 3));
                            color_alone[n] |= hidden && (0..3).any(beyond);
                        }
                    }
                }
                for &level in &levels {
                    let (mut sum, mut worst) = (0u64, 0u64);
                    let mut decoded = [0u8; RUN * 64];
                    for (row, line) in blocks.chunks(across).enumerate() {
                        for (r, run) in line.chunks(RUN).enumerate() {
                            let mut errors = [u64::MAX; RUN];
                            let mask = over(
                                level,
                                Bc7,
                                &pixels,
                                run,
                                (r * RUN, row),
                                &weigh,
                                limit,
                                Some(&mut errors),
                                &mut decoded,
                            );
                            assert_eq!(
                                mask,
                                over(
                                    level,
                                    Bc7,
                                    &pixels,
                                    run,
                                    (r * RUN, row),
                                    &weigh,
                                    limit,
                                    None,
                                    &mut decoded,
                                )
                            );
                            for &e in &errors[..run.len()] {
                                sum += e;
                                worst = worst.max(e);
                            }
                            for k in 0..run.len() {
                                let n = row * across + r * RUN + k;
                                assert_eq!(
                                    mask >> k & 1 == 1,
                                    want[n],
                                    "block {n}, over {threshold}, clear {clear}, {level:?}"
                                );
                            }
                            assert_eq!(
                                mask.checked_shr(run.len() as u32).unwrap_or(0),
                                0,
                                "no bit past the run"
                            );
                        }
                    }
                    assert_eq!(
                        (sum, worst),
                        (report.error(), report.worst()),
                        "{metric:?} at {level:?}"
                    );
                }
                assert!(want.iter().any(|&o| o) || threshold == 20);
                clear_left_out |= want.iter().zip(&color_alone).any(|(&o, &c)| c && !o);
            }
        }
        assert!(
            clear_left_out || own != 0x2545_f491,
            "some block over only in a clear pixel's colour"
        );
    }
}

/// The pixels of an image as RGBA, BGRA and RGB, each behind a stride
/// with other bytes in its gaps and no byte past its last row.
struct Orders {
    rgba: Vec<u8>,
    bgra: Vec<u8>,
    rgb: Vec<u8>,
    /// The RGBA with every alpha 255: the pixels the RGB stands for.
    opaque: Vec<u8>,
}

/// The bytes past each row of [`Orders`], of four bytes a pixel and of
/// three.
const GAPS: [usize; 2] = [3, 2];

impl Orders {
    /// `rgba`, an image `width` pixels wide and packed, in every order.
    fn of(rgba: &[u8], width: usize) -> Self {
        let height = rgba.len() / (4 * width);
        let (four, three) = (4 * width + GAPS[0], 3 * width + GAPS[1]);
        let mut orders = Self {
            rgba: vec![0xa5; four * (height - 1) + 4 * width],
            bgra: vec![0xa5; four * (height - 1) + 4 * width],
            rgb: vec![0x5a; three * (height - 1) + 3 * width],
            opaque: rgba.to_vec(),
        };
        for (n, p) in rgba.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (n % width, n / width);
            orders.rgba[y * four + 4 * x..][..4].copy_from_slice(p);
            orders.bgra[y * four + 4 * x..][..4].copy_from_slice(&[p[2], p[1], p[0], p[3]]);
            orders.rgb[y * three + 3 * x..][..3].copy_from_slice(&p[..3]);
            orders.opaque[4 * n + 3] = 255;
        }
        orders
    }
}

/// RGBA, BGRA and RGB pixels of one image check alike: the same
/// blocks and the same report, its blocks over and its alpha counts,
/// at every level, under weights the lanes sum, weights too large for
/// them and weights that leave red out, with escalation and RDO and
/// without, on images cut at the right and the bottom, whole, and wider
/// than a run. RGB checks as its pixels made opaque do in RGBA.
#[test]
fn rgba_bgra_and_rgb_pixels_check_alike() {
    let mut seed = fresh(0x9e37_79b9) as u32 | 1;
    let mut some_over = [false; 2];
    for (width, height) in [
        (1usize, 1usize),
        (3, 6),
        (4, 4),
        (7, 2),
        (13, 11),
        (136, 8),
        (150, 9),
    ] {
        // Noise and ramps; alpha clear, soft and opaque, and every
        // third column of blocks opaque.
        let rgba: Vec<u8> = (0..4 * width * height)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let (x, y) = (i / 4 % width, i / 4 / width);
                match (i % 4, seed >> 28) {
                    (3, _) if (x / 4).is_multiple_of(3) => 255,
                    (3, 0..=3) => 0,
                    (3, 4..=5) => (seed >> 20) as u8,
                    (3, _) => 255,
                    (_, 0) => (seed >> 20) as u8,
                    (c, _) => (x * 7 + y * 13 + c * 50) as u8,
                }
            })
            .collect();
        let orders = Orders::of(&rgba, width);
        let (w, h) = (width as u32, height as u32);
        let (four, three) = (4 * width + GAPS[0], 3 * width + GAPS[1]);
        let count = width.div_ceil(4) * height.div_ceil(4);
        // The alpha counts, by hand.
        let mut alpha = [0u64; 3];
        for p in rgba.as_chunks::<4>().0 {
            alpha[match p[3] {
                0 => 0,
                255 => 1,
                _ => 2,
            }] += 1;
        }
        for metric in [
            Metric::Uniform,
            Metric::Weights([0, 5, 9, 2]),
            Metric::Weights([300, 7, 4097, 65535]),
            Metric::Perceptual,
        ] {
            let plain = Settings::new(Effort::Fastest).with_metric(metric);
            for settings in [
                plain.with_alpha_counts(true),
                plain.with_threshold(0).with_alpha_counts(true),
                plain
                    .with_threshold(8)
                    .with_clear_color_ignored(true)
                    .with_alpha_counts(true),
                plain.with_threshold(6).with_escalation(Effort::Fast),
                plain
                    .with_threshold(6)
                    .with_clear_color_ignored(true)
                    .with_escalation(Effort::Default)
                    .with_alpha_counts(true),
                standard_rdo(plain.with_threshold(12)),
            ] {
                for level in crate::level::every_level() {
                    let encoder = Encoder {
                        level: Some(level),
                        ..Encoder::new(settings)
                    };
                    let encode = |pixels| {
                        let mut blocks = vec![0u8; 16 * count];
                        let report = encoder
                            .encode(pixels, &mut blocks)
                            .expect("sizes that agree");
                        (blocks, report)
                    };
                    let what = format!("{width}x{height}, {settings:?} at {level:?}");
                    let want = encode(Pixels::rgba8(&rgba, w, h, 4 * width));
                    let opaque = encode(Pixels::rgba8(&orders.opaque, w, h, 4 * width));
                    assert!(
                        encode(Pixels::rgba8(&orders.rgba, w, h, four)) == want,
                        "RGBA behind a stride, {what}"
                    );
                    assert!(
                        encode(Pixels::bgra8(&orders.bgra, w, h, four)) == want,
                        "BGRA, {what}"
                    );
                    assert!(
                        encode(Pixels::rgb8(&orders.rgb, w, h, three)) == opaque,
                        "RGB, {what}"
                    );
                    if settings.alpha_counts() {
                        let all = (width * height) as u64;
                        let none = AlphaCounts::NONE;
                        assert_eq!(want.1.alpha(), Some(none.with(alpha)), "{what}");
                        assert_eq!(opaque.1.alpha(), Some(none.with([0, all, 0])), "{what}");
                    }
                    for (seen, (_, report)) in some_over.iter_mut().zip([&want, &opaque]) {
                        *seen |= report.over().is_some_and(|n| n > 0);
                    }
                }
            }
        }
    }
    assert_eq!(
        some_over, [true; 2],
        "some blocks over, with alpha and opaque"
    );
}
