//! The halves of BC2's and BC3's blocks: the alpha against BC4's encoder and
//! the nearest values, and the colours in the order of four.

use crate::testing::fresh;
use std::vec::Vec;

use super::nearest;
use crate::bc7::block::tests::Random;
use crate::encode::color::texels::Texels;
use crate::encode::{Effort, Metric};
use crate::level::Level;
use crate::pixels::{PixelFormat, Pixels};
use crate::profile::Profile;
use crate::rgtc::{self, Channel};
use crate::s3tc::block::{Color, Explicit, Mode};
use crate::s3tc::{Encoder, Report, Settings, reference};

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

/// An image's width and height, neither a multiple of four, and a row of
/// blocks more than one batch wide.
const SIZE: (u32, u32) = (70, 7);

/// RGBA of blocks smooth, flat and noisy, their alpha with many 0s and 255s.
fn image(random: &mut Random, (width, height): (u32, u32)) -> Vec<u8> {
    let mut rgba = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let spread = [1, 12, 256][(x / 4 % 3) as usize];
            let near = |random: &mut Random, at: u32| (u64::from(at) + random.below(spread)) as u8;
            let at = [40 + x, 90 + 3 * y, 200 - x, 2 * x + 9 * y];
            let mut pixel = at.map(|at| near(random, at));
            if x / 4 % 5 == 0 {
                pixel[3] = [0, 255, pixel[3]][random.below(3) as usize];
            }
            rgba.extend(pixel);
        }
    }
    rgba
}

fn encoded(settings: Settings, pixels: Pixels<'_>) -> (Vec<[u8; 16]>, Report) {
    let count = pixels.width.div_ceil(4) * pixels.height.div_ceil(4);
    let mut blocks = std::vec![[0; 16]; count as usize];
    let encoder = Encoder::new(settings);
    let report = encoder.encode(pixels, blocks.as_flattened_mut());
    (blocks, report.expect("sizes"))
}

#[test]
fn bc2s_alpha_is_the_nearest_of_sixteen() {
    for alpha in 0..=255 {
        let own = nearest(alpha);
        let off = (own * 17).abs_diff(alpha);
        assert!((0..16u8).all(|other| (other * 17).abs_diff(alpha) >= off));
    }
    let mut random = Random(fresh(620));
    let rgba = image(&mut random, SIZE);
    let pixels = Pixels::packed(&rgba, SIZE.0, SIZE.1, PixelFormat::Rgba8);
    for effort in EFFORTS {
        let (blocks, report) = encoded(Settings::bc2(effort), pixels);
        for (n, block) in blocks.iter().enumerate() {
            let alpha = Explicit::parse(block.as_chunks::<8>().0.first().expect("a half"));
            let (left, top) = (4 * (n % 18), 4 * (n / 18));
            for (pixel, &found) in alpha.0.iter().enumerate() {
                let (x, y) = (left + pixel % 4, top + pixel / 4);
                if x < SIZE.0 as usize && y < SIZE.1 as usize {
                    let own = rgba[(y * SIZE.0 as usize + x) * 4 + 3];
                    assert_eq!(found, nearest(own), "{effort:?}: block {n}, pixel {pixel}");
                }
            }
        }
        for mode in [rgtc::Mode::Eight, rgtc::Mode::Six] {
            assert_eq!(report.alpha_blocks_of(mode), 0);
        }
    }
}

#[test]
fn bc3s_alpha_is_what_bc4s_encoder_writes() {
    let mut random = Random(fresh(621));
    let rgba = image(&mut random, SIZE);
    let grey: Vec<u8> = rgba.chunks(4).map(|pixel| pixel[3]).collect();
    let bgra: Vec<u8> = rgba
        .chunks(4)
        .flat_map(|p| [p[2], p[1], p[0], p[3]])
        .collect();
    for effort in EFFORTS {
        for exact in [false, true] {
            let alone = rgtc::Settings::bc4(effort).with_exact_extremes(exact);
            assert_eq!(alone.channel(), Channel::Red);
            let grey = Pixels::packed(&grey, SIZE.0, SIZE.1, PixelFormat::R8);
            let mut expected = std::vec![0; 18 * 2 * 8];
            let own = rgtc::Encoder::new(alone).encode(grey, &mut expected);
            let own = own.expect("sizes");
            let settings = Settings::bc3(effort).with_exact_extremes(exact);
            for (data, format) in [(&rgba, PixelFormat::Rgba8), (&bgra, PixelFormat::Bgra8)] {
                let pixels = Pixels::packed(data, SIZE.0, SIZE.1, format);
                let (blocks, report) = encoded(settings, pixels);
                for (block, expected) in blocks.iter().zip(expected.as_chunks::<8>().0) {
                    assert_eq!(&block[..8], expected, "{settings:?}, {format:?}");
                }
                for mode in [rgtc::Mode::Eight, rgtc::Mode::Six] {
                    assert_eq!(report.alpha_blocks_of(mode), own.blocks_of(mode));
                }
            }
        }
    }
}

#[test]
fn an_image_without_alpha_is_opaque() {
    let mut random = Random(fresh(622));
    let rgba = image(&mut random, SIZE);
    let rgb: Vec<u8> = rgba
        .chunks(4)
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let pixels = Pixels::packed(&rgb, SIZE.0, SIZE.1, PixelFormat::Rgb8);
    for effort in EFFORTS {
        for settings in [Settings::bc2(effort), Settings::bc3(effort)] {
            let (blocks, _) = encoded(settings, pixels);
            let bytes = blocks.as_flattened();
            let mut decoded = std::vec![0; 72 * 8 * 4];
            let into = crate::PixelsMut::new(&mut decoded, 72, 8, 72 * 4, PixelFormat::Rgba8);
            crate::decode(settings.format(), bytes, into).expect("sizes");
            assert!(
                decoded.chunks(4).all(|pixel| pixel[3] == 255),
                "{settings:?}"
            );
            // Opaque pixels that have an alpha come to the same blocks, those
            // past the image's edge too.
            let opaque: Vec<u8> = rgb
                .chunks(3)
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect();
            let opaque = Pixels::packed(&opaque, SIZE.0, SIZE.1, PixelFormat::Rgba8);
            assert_eq!(encoded(settings, opaque).0, blocks, "{settings:?}");
        }
    }
}

/// Holds the figures of `report`, those of `blocks` as `encoder` made them of
/// `pixels`, to what the reference decoder makes of the blocks.
fn figures_hold(encoder: &Encoder, pixels: &Pixels<'_>, blocks: &[[u8; 16]], report: &Report) {
    let (settings, weights) = (encoder.settings, encoder.counting.own.weights);
    let across = (pixels.width as usize).div_ceil(4);
    let (mut error, mut worst, mut weighed, mut over) = (0u64, 0, 0u64, 0);
    for (n, block) in blocks.iter().enumerate() {
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let decoded = reference::texels(Profile::Exact, settings.format(), block);
        let (mut own, mut furthest) = (0, 0);
        for pixel in (0..16).filter(|&pixel| texels.has(pixel)) {
            let (texel, decoded) = (texels.rgba[pixel], decoded[pixel]);
            let unseen = settings.clear_color_ignored() && texel[3] == 0;
            for channel in if unseen { 3 } else { 0 }..4 {
                let off = texel[channel].abs_diff(decoded[channel]);
                own += u64::from(weights[channel]) * u64::from(off).pow(2);
                weighed += u64::from(weights[channel]);
                if weights[channel] != 0 {
                    furthest = furthest.max(off);
                }
            }
        }
        error += own;
        worst = worst.max(own);
        over += u64::from(settings.threshold().is_some_and(|most| furthest > most));
    }
    let what = (settings, pixels);
    assert_eq!((report.error(), report.worst()), (error, worst), "{what:?}");
    let counted = settings.threshold().map(|_| over);
    assert_eq!(report.over(), counted, "{what:?}");
    let psnr = if error == 0 {
        f64::INFINITY
    } else {
        10.0 * libm::log10(255.0 * 255.0 * weighed as f64 / error as f64)
    };
    assert_eq!(report.psnr().to_bits(), psnr.to_bits(), "{what:?}");
}

/// What a report says comes from the fits and from the pixels, and is what the
/// blocks decode to all the same: under every setting, and at every level.
#[test]
fn a_report_is_of_what_the_blocks_decode_to() {
    let metrics = [
        Metric::Uniform,
        Metric::Perceptual,
        Metric::Weights([3, 6, 1, 2]),
        // The colours' have a common divisor, and alpha's another.
        Metric::Weights([600, 1200, 300, 7]),
        Metric::Weights([299, 587, 114, 1000]),
        Metric::Weights([u16::MAX; 4]),
        Metric::Weights([4, 0, 0, 0]),
        Metric::Weights([0, 0, 0, 9]),
    ];
    let ways: [fn(Settings) -> Settings; 6] = [
        |settings| settings,
        |settings| settings.with_exact_extremes(true),
        |settings| settings.with_clear_color_ignored(true),
        |settings| settings.with_threshold(12),
        |settings| {
            let settings = settings.with_threshold(12);
            settings.with_escalation(Effort::Default)
        },
        |settings| {
            let settings = settings.with_exact_extremes(true).with_threshold(6);
            let settings = settings.with_clear_color_ignored(true);
            settings.with_escalation(Effort::Fast)
        },
    ];
    let mut random = Random(fresh(626));
    for effort in EFFORTS {
        for (m, metric) in metrics.into_iter().enumerate() {
            for (w, way) in ways.iter().enumerate() {
                // The search is slow, so it has a few blocks, by each metric
                // and in each way but not by both.
                let reference = effort == Effort::Reference;
                if reference && m % ways.len() != w {
                    continue;
                }
                let size = if reference { (9, 3) } else { SIZE };
                let mut data = image(&mut random, size);
                if random.below(4) == 0 {
                    // Alphas all but alike, as most of a texture's are.
                    for pixel in data.chunks_mut(4) {
                        pixel[3] = 252 + random.below(4) as u8;
                    }
                }
                let format = [PixelFormat::Rgba8, PixelFormat::Bgra8, PixelFormat::Rgb8]
                    [random.below(3) as usize];
                if format == PixelFormat::Rgb8 {
                    data = data.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
                }
                let pixels = Pixels::packed(&data, size.0, size.1, format);
                for settings in [Settings::bc2(effort), Settings::bc3(effort)] {
                    let settings = way(settings.with_metric(metric));
                    let (blocks, report) = encoded(settings, pixels);
                    figures_hold(&Encoder::new(settings), &pixels, &blocks, &report);
                    for level in Level::available().filter(|_| !reference) {
                        let encoder = Encoder::at(settings, level).expect("a level it has");
                        let mut again = blocks.clone();
                        let found = encoder.encode(pixels, again.as_flattened_mut());
                        assert_eq!(found, Ok(report), "{level:?}, {settings:?}");
                        assert_eq!(again, blocks, "{level:?}, {settings:?}");
                    }
                }
            }
        }
    }
}

/// Every decoder reads the colours of these formats as four, whatever the
/// order of their endpoints, but one that reads them as BC1's does too.
#[test]
fn colors_are_in_the_order_of_four() {
    let mut random = Random(fresh(623));
    let rgba = image(&mut random, SIZE);
    let pixels = Pixels::packed(&rgba, SIZE.0, SIZE.1, PixelFormat::Rgba8);
    for effort in EFFORTS {
        for settings in [Settings::bc2(effort), Settings::bc3(effort)] {
            for ignored in [false, true] {
                let settings = settings.with_clear_color_ignored(ignored);
                let (blocks, report) = encoded(settings, pixels);
                for block in &blocks {
                    let color = Color::parse(&block.as_chunks::<8>().0[1]);
                    let [first, second] = color.ends;
                    let same = first == second && color.codes == [0; 16];
                    assert!(first > second || same, "{settings:?}: {color:?}");
                }
                assert_eq!(report.blocks_of(Mode::Four), blocks.len() as u64);
                assert_eq!(
                    (report.blocks_of(Mode::Three), report.transparent()),
                    (0, 0)
                );
            }
        }
    }
}

/// The colour of a clear pixel changes nothing where it is ignored, and the
/// pixels that show come out closer over an image, though not in every block
/// but by the search for the best.
#[test]
fn the_color_of_clear_pixels_can_be_left_out() {
    const SIZE: (u32, u32) = (70, 103);
    let mut random = Random(fresh(624));
    let mut rgba = image(&mut random, SIZE);
    for (n, pixel) in rgba.chunks_mut(4).enumerate() {
        pixel[3] = if n % 3 == 0 { 0 } else { pixel[3].max(1) };
    }
    let mut other = rgba.clone();
    for pixel in other.chunks_mut(4).filter(|pixel| pixel[3] == 0) {
        for value in &mut pixel[..3] {
            *value = random.next() as u8;
        }
    }
    for effort in EFFORTS {
        // The search is slow, so it has the first blocks alone, clear ones
        // among them.
        let (wide, high) = if effort == Effort::Reference {
            (22, 7)
        } else {
            SIZE
        };
        let stride = 4 * SIZE.0 as usize;
        let [one, two] =
            [&rgba, &other].map(|data| Pixels::new(data, wide, high, stride, PixelFormat::Rgba8));
        // The error of each block, in the colours that show.
        let shown = |settings: Settings, blocks: &[[u8; 16]]| -> Vec<u64> {
            let [across, down] = [wide, high].map(|size| size.next_multiple_of(4));
            let row = 4 * across as usize;
            let mut decoded = std::vec![0; row * down as usize];
            let into = crate::PixelsMut::new(&mut decoded, across, down, row, PixelFormat::Rgba8);
            crate::decode(settings.format(), blocks.as_flattened(), into).expect("sizes");
            let mut errors = std::vec![0; blocks.len()];
            for (y, own) in rgba.chunks(stride).take(high as usize).enumerate() {
                let own = own.chunks(4).take(wide as usize).enumerate();
                for (x, own) in own.filter(|(_, own)| own[3] != 0) {
                    let got = &decoded[y * row + 4 * x..];
                    for channel in 0..3 {
                        let off = own[channel].abs_diff(got[channel]);
                        errors[y / 4 * (row / 16) + x / 4] += u64::from(off).pow(2);
                    }
                }
            }
            errors
        };
        for settings in [Settings::bc2(effort), Settings::bc3(effort)] {
            let ignoring = settings.with_clear_color_ignored(true);
            let [plain, ignored] = [settings, ignoring].map(|s| encoded(s, one).0);
            assert_eq!(ignored, encoded(ignoring, two).0, "{ignoring:?}");
            assert_ne!(plain, encoded(settings, two).0);
            let (less, more) = (shown(ignoring, &ignored), shown(settings, &plain));
            let closer = if effort == Effort::Reference {
                // The search finds the best block, but where it ends early:
                // it may in noise, which every third block is.
                let mut pairs = less.iter().zip(&more).enumerate();
                pairs.all(|(n, (less, more))| n % 3 == 2 || less <= more)
            } else {
                less.iter().sum::<u64>() < more.iter().sum()
            };
            assert!(closer, "{settings:?}: {less:?}, {more:?}");
        }
    }
}

/// An escalation keeps the nearer of two blocks by what shows, and so not by a
/// colour that the settings ignore.
#[test]
fn an_escalation_keeps_the_block_that_shows_less_error() {
    const SIZE: (u32, u32) = (70, 15);
    let mut random = Random(fresh(625));
    let mut rgba = image(&mut random, SIZE);
    for (n, pixel) in rgba.chunks_mut(4).enumerate() {
        if n % 4 == 1 {
            pixel.copy_from_slice(&[random.next() as u8, random.next() as u8, 3, 0]);
        }
    }
    let pixels = Pixels::packed(&rgba, SIZE.0, SIZE.1, PixelFormat::Rgba8);
    let (across, wide) = (18, SIZE.0 as usize);
    let errors = |settings: Settings, blocks: &[[u8; 16]]| -> Vec<u64> {
        let mut decoded = std::vec![0; 72 * 16 * 4];
        let into = crate::PixelsMut::new(&mut decoded, 72, 16, 72 * 4, PixelFormat::Rgba8);
        crate::decode(settings.format(), blocks.as_flattened(), into).expect("sizes");
        let mut errors = std::vec![0; blocks.len()];
        for (n, own) in rgba.chunks(4).enumerate() {
            let (x, y) = (n % wide, n / wide);
            let unseen = settings.clear_color_ignored() && own[3] == 0;
            for channel in if unseen { 3 } else { 0 }..4 {
                let off = own[channel].abs_diff(decoded[(y * 72 + x) * 4 + channel]);
                errors[y / 4 * across + x / 4] += u64::from(off).pow(2);
            }
        }
        errors
    };
    for ignored in [false, true] {
        for plain in [
            Settings::bc2(Effort::Fastest),
            Settings::bc3(Effort::Fastest),
        ] {
            let plain = plain.with_clear_color_ignored(ignored);
            let slower = plain.with_effort(Effort::Default);
            // Every block that isn't exact is encoded again.
            let both = plain.with_threshold(0).with_escalation(Effort::Default);
            let (blocks, report) = encoded(both, pixels);
            let kept = errors(both, &blocks);
            let [first, second] =
                [plain, slower].map(|settings| errors(settings, &encoded(settings, pixels).0));
            let mut better = 0;
            for (n, &kept) in kept.iter().enumerate() {
                let (first, second) = (first[n], second[n]);
                // A block at the image's edge is encoded again with the pixels
                // it lacks repeated, so not to the block of a whole encode.
                if n % across == across - 1 || n / across == 3 {
                    assert!(kept <= first, "{both:?}: block {n}, {kept} over {first}");
                } else {
                    assert_eq!(kept, first.min(second), "{both:?}: block {n}");
                    better += u32::from(second < first);
                }
            }
            assert!(better > 5, "{both:?}: {better}");
            assert_eq!(report.error(), kept.iter().sum::<u64>(), "{both:?}");
        }
    }
}
