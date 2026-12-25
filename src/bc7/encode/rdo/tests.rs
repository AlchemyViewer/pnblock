use super::*;
use crate::bc7::encode::perceptual;
use crate::bc7::encode::{Effort, Encoder, Report, Settings};
use crate::encode::Metric;
use crate::testing::{fresh, standard_rdo};

/// An image of soft gradients and noise, with an alpha of 0 and 255
/// in parts.
fn image(width: usize, height: usize) -> std::vec::Vec<u8> {
    image_of(fresh(PICTURE), width, height)
}

/// The seed whose image the tests take to see a pass for size change blocks.
const PICTURE: u64 = 0x2545_F491;

/// [`image`], of one seed.
fn image_of(seed: u64, width: usize, height: usize) -> std::vec::Vec<u8> {
    let mut seed = seed as u32 | 1;
    let mut noise = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 9) as u8
    };
    let mut out = std::vec::Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let alpha = match (x / 8 + y / 8) % 3 {
                0 => 255,
                1 => 0,
                _ => (x * 7 + y) as u8,
            };
            out.extend([
                (x * 3) as u8 + noise(),
                (y * 2) as u8 + noise(),
                ((x + y) * 2) as u8,
                alpha,
            ]);
        }
    }
    out
}

fn encoded(pixels: &Pixels<'_>, effort: Effort) -> std::vec::Vec<[u8; 16]> {
    let count = (pixels.width as usize).div_ceil(4) * (pixels.height as usize).div_ceil(4);
    let mut blocks = std::vec![0u8; 16 * count];
    let encoder = Encoder::new(Settings::new(effort));
    encoder.encode(*pixels, &mut blocks).unwrap();
    blocks.as_chunks::<16>().0.to_vec()
}

#[test]
fn the_tally_is_the_blocks_error() {
    let (width, height) = (37, 30);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let weights = [1; 4];
    for lambda in [0.0, 20.0, 400.0] {
        let mut blocks = encoded(&pixels, Effort::Fast);
        let given = blocks.clone();
        let rdo = Rdo {
            cap: Some(24),
            ..Rdo::new(lambda)
        };
        let level = crate::level::best();
        let tally = rewrite(level, &pixels, &mut blocks, &Weigh::weights(weights), &rdo);
        let across = width.div_ceil(4);
        let (mut before, mut after) = (0, 0);
        for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
            let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
            let (old, new) = (
                crate::bc7::reference::texels(old),
                crate::bc7::reference::texels(new),
            );
            before += texels.error(&old, &weights);
            after += texels.error(&new, &weights);
            // Alpha decoded exactly stays so, and no channel goes past
            // the cap or the block's own furthest.
            for pixel in (0..16).filter(|&p| texels.has(p)) {
                let source = texels.rgba[pixel];
                if matches!(source[3], 0 | 255) && old[pixel][3] == source[3] {
                    assert_eq!(new[pixel][3], source[3], "block {n} pixel {pixel}");
                }
            }
            let furthest = |d: &[[u8; 4]; 16]| {
                (0..16)
                    .filter(|&p| texels.has(p))
                    .flat_map(|p| (0..4).map(move |c| texels.rgba[p][c].abs_diff(d[p][c])))
                    .max()
                    .unwrap_or(0)
            };
            assert!(furthest(&new) <= furthest(&old).max(24), "block {n}");
        }
        assert_eq!((tally.error_before, tally.error_after), (before, after));
        assert_eq!(tally.kinds.iter().sum::<u64>(), tally.blocks);
        if lambda > 0.0 {
            assert!(tally.kinds[KEPT] < tally.blocks, "some blocks change");
        } else {
            assert!(after <= before, "no lambda, no more error");
        }
    }
}

#[test]
fn no_channel_passes_its_slack() {
    let (width, height) = (41, 26);
    for seed in [PICTURE, fresh(PICTURE)] {
        let data = image_of(seed, width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        for (weights, slack) in [([1; 4], 0.0), ([3, 5, 1, 0], 0.0), ([1; 4], 0.5)] {
            let mut blocks = encoded(&pixels, Effort::Fastest);
            let given = blocks.clone();
            let rdo = Rdo {
                slack: Some(slack),
                ..Rdo::new(1e6)
            };
            let tally = rewrite(
                crate::level::best(),
                &pixels,
                &mut blocks,
                &Weigh::weights(weights),
                &rdo,
            );
            assert!(
                seed != PICTURE || tally.kinds[KEPT] < tally.blocks,
                "some blocks change"
            );
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let (old, new) = (
                    crate::bc7::reference::texels(old),
                    crate::bc7::reference::texels(new),
                );
                for c in 0..4 {
                    let error = |d: &[[u8; 4]; 16]| {
                        let sum: u64 = (0..16)
                            .filter(|&p| texels.has(p))
                            .map(|p| u64::from(texels.rgba[p][c].abs_diff(d[p][c])).pow(2))
                            .sum();
                        u64::from(weights[c]) * sum
                    };
                    let most = error(&old) + (error(&old) as f64 * slack) as u64;
                    assert!(error(&new) <= most, "block {n} channel {c}");
                }
            }
        }
    }
}

#[test]
fn no_block_passes_its_guard() {
    let (width, height) = (38, 29);
    for seed in [PICTURE, fresh(PICTURE)] {
        let data = image_of(seed, width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        let weights = [2, 1, 1, 3];
        let guards = [
            Guard {
                growth: 0.5,
                floor: 40,
                mean: 0.0,
            },
            Guard {
                growth: 1.0,
                floor: 0,
                mean: 0.25,
            },
        ];
        for (guard, mean_of) in [
            (guards[0], MeanOf::Image),
            (guards[1], MeanOf::Image),
            (guards[1], MeanOf::Row),
            (guards[1], MeanOf::Rows),
        ] {
            let mut blocks = encoded(&pixels, Effort::Fast);
            let given = blocks.clone();
            let rdo = Rdo {
                guard: Some(guard),
                mean_of,
                ..Rdo::new(1e6)
            };
            let tally = rewrite(
                crate::level::best(),
                &pixels,
                &mut blocks,
                &Weigh::weights(weights),
                &rdo,
            );
            assert!(
                seed != PICTURE || tally.kinds[KEPT] < tally.blocks,
                "some blocks change"
            );
            let error = |n: usize, block: &[u8; 16]| {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                texels.error(&crate::bc7::reference::texels(block), &weights)
            };
            // The mean each row reads, of the blocks given.
            let rows = given.len() / across;
            let row = |y: usize| -> u64 {
                (across * y..across * (y + 1))
                    .map(|n| error(n, &given[n]))
                    .sum()
            };
            let means: std::vec::Vec<f64> = (0..rows)
                .map(|y| match mean_of {
                    MeanOf::Image => tally.error_before as f64 / given.len() as f64,
                    MeanOf::Row => row(y) as f64 / across as f64,
                    MeanOf::Rows => {
                        (0..=y).map(row).sum::<u64>() as f64 / (across * (y + 1)) as f64
                    }
                })
                .collect();
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let floor = guard.floor.max((means[n / across] * guard.mean) as u64);
                let before = error(n, old);
                let most = (before + (before as f64 * guard.growth) as u64).max(floor);
                assert!(error(n, new) <= most, "{mean_of:?} block {n}");
            }
        }
    }
}

#[test]
fn the_cap_holds_only_what_a_threshold_counts() {
    // Green weighs nothing, and the colour of clear pixels is left out:
    // neither is held, and every other byte keeps a block within the
    // cap or no further past it.
    let (width, height) = (37, 26);
    for seed in [PICTURE, fresh(PICTURE)] {
        let data = image_of(seed, width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        let weights = [2, 0, 1, 1];
        for clear_color_ignored in [false, true] {
            let mut blocks = encoded(&pixels, Effort::Fast);
            let given = blocks.clone();
            let rdo = Rdo {
                cap: Some(10),
                clear_color_ignored,
                ..Rdo::new(1e6)
            };
            let level = crate::level::best();
            let tally = rewrite(level, &pixels, &mut blocks, &Weigh::weights(weights), &rdo);
            assert!(
                seed != PICTURE || tally.kinds[KEPT] < tally.blocks,
                "some blocks change"
            );
            let mut past = 0;
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let held = counted(&texels, &weights, clear_color_ignored);
                let (old, new) = (
                    crate::bc7::reference::texels(old),
                    crate::bc7::reference::texels(new),
                );
                let furthest = |d: &[[u8; 4]; 16], mask: u64| {
                    (0..16)
                        .filter(|&p| texels.has(p))
                        .flat_map(|p| (0..4).map(move |c| (p, c)))
                        .filter(|&(p, c)| mask >> (4 * p + c) & 1 != 0)
                        .map(|(p, c)| texels.rgba[p][c].abs_diff(d[p][c]))
                        .max()
                        .unwrap_or(0)
                };
                assert!(
                    furthest(&new, held) <= furthest(&old, held).max(10),
                    "block {n}"
                );
                past +=
                    u32::from(furthest(&new, ALL & !held) > furthest(&old, ALL & !held).max(10));
            }
            assert!(
                seed != PICTURE || past > 0,
                "bytes the cap leaves out go past it"
            );
        }
    }
}

#[test]
fn weights_alike_in_finer_units_choose_as_the_uniform_metric() {
    // Every weight 32 in 32nds of the unit: the lambda, the floor and
    // the errors all count 32 times as much, and the same blocks win.
    let (width, height) = (33, 21);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let finer = Weigh {
        weights: [32; 4],
        opaque: [32; 4],
        shift: 5,
        factor: 1,
    };
    let rdo = Rdo {
        guard: Some(Guard {
            growth: 1.0,
            floor: 4,
            mean: 1.0,
        }),
        ..Rdo::new(0.25)
    };
    let level = crate::level::best();
    let mut uniform = encoded(&pixels, Effort::Fast);
    let mut fine = uniform.clone();
    let a = rewrite(level, &pixels, &mut uniform, &Weigh::weights([1; 4]), &rdo);
    let b = rewrite(level, &pixels, &mut fine, &finer, &rdo);
    assert_eq!(uniform, fine);
    assert_eq!(a.kinds, b.kinds);
    assert_eq!(32 * a.error_after, b.error_after);
}

/// Weights past what the lanes hold leave every block as it is, and the
/// report too, but that it counts the blocks changed, at 0: at each effort,
/// with a threshold, an escalation and alpha counts and without. The encode
/// makes no pass to say so.
#[test]
fn weights_past_the_lanes_change_no_block_and_no_report() {
    let passes = |weights| {
        let settings = Settings::new(Effort::Fast).with_metric(Metric::Weights(weights));
        Encoder::new(standard_rdo(settings)).passes(false).size
    };
    assert!(passes([85, 100, 69, 1]).is_some(), "255 in all");
    assert!(passes([85, 100, 70, 1]).is_none(), "256 in all");
    let (width, height) = (37, 30);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    for effort in [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
    ] {
        for weights in [
            [299, 587, 114, 1000],
            [65535, 7, 4097, 300],
            // A common divisor of 10, and 1,000 over it.
            [2990, 5870, 1140, 0],
        ] {
            let plain = Settings::new(effort).with_metric(Metric::Weights(weights));
            let checked = plain.with_threshold(6).with_alpha_counts(true);
            for settings in [
                plain,
                checked,
                checked.with_escalation(Effort::Default),
                checked
                    .with_escalation(Effort::Fast)
                    .with_clear_color_ignored(true),
            ] {
                let [(want, own), (blocks, report)] =
                    [settings, standard_rdo(settings)].map(|settings| {
                        let mut blocks =
                            std::vec![0u8; 16 * width.div_ceil(4) * height.div_ceil(4)];
                        let report = Encoder::new(settings).encode(pixels, &mut blocks).unwrap();
                        (blocks, report)
                    });
                let expected = Report {
                    rewritten: Some(0),
                    ..own
                };
                assert_eq!(report, expected, "{settings:?}");
                assert!(blocks == want, "{settings:?}");
            }
        }
    }
}

#[test]
fn opaque_blocks_count_by_their_own_weights() {
    // Under the perceptual metric an opaque block's error is counted
    // by its colours' weights, any other block's by 32 a channel.
    let (width, height) = (40, 24);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let across = width.div_ceil(4);
    for effort in [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
    ] {
        let weigh = perceptual::weigh(Metric::Perceptual, effort);
        let mut blocks = encoded(&pixels, effort);
        let given = blocks.clone();
        let level = crate::level::best();
        let tally = rewrite(level, &pixels, &mut blocks, &weigh, &Rdo::new(0.25));
        let (mut before, mut after, mut opaque) = (0, 0, 0);
        for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
            let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
            let weights = weigh.at(texels.opaque()).weights;
            opaque += u32::from(texels.opaque());
            before += texels.error(&crate::bc7::reference::texels(old), &weights);
            after += texels.error(&crate::bc7::reference::texels(new), &weights);
        }
        assert!(
            opaque > 0 && opaque < tally.blocks as u32,
            "both kinds of block"
        );
        assert_eq!(
            (tally.error_before, tally.error_after),
            (before, after),
            "{effort:?}"
        );
    }
}

#[test]
fn every_level_writes_the_same_blocks() {
    let (width, height) = (45, 22);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    for effort in [Effort::Fastest, Effort::Fast] {
        for rdo in [
            Rdo::new(2.0),
            Rdo {
                min_match: 3,
                cap: Some(12),
                slack: Some(0.5),
                ..Rdo::new(50.0)
            },
            Rdo {
                guard: Some(Guard {
                    growth: 1.0,
                    floor: 4,
                    mean: 1.0,
                }),
                ..Rdo::new(8.0)
            },
            Rdo {
                guard: Some(Guard {
                    growth: 1.0,
                    floor: 4,
                    mean: 1.0,
                }),
                afresh: true,
                mean_of: MeanOf::Rows,
                ..Rdo::new(8.0)
            },
        ] {
            let mut first: Option<std::vec::Vec<[u8; 16]>> = None;
            for level in crate::level::every_level() {
                let mut blocks = encoded(&pixels, effort);
                rewrite(
                    level,
                    &pixels,
                    &mut blocks,
                    &Weigh::weights([1, 2, 3, 1]),
                    &rdo,
                );
                match &first {
                    None => first = Some(blocks),
                    Some(first) => assert_eq!(first, &blocks, "{level:?}"),
                }
            }
        }
    }
}

/// The rewrite fits in half the stack of a Windows program's main
/// thread at every level, unoptimised too, where each function has a
/// frame of its own; at the fallback level, twice that, as the
/// efforts' vector code does.
#[test]
fn a_rewrite_fits_half_a_main_threads_stack() {
    const HALF_MAIN_STACK: usize = 512 * 1024;
    let (width, height) = (21, 13);
    let data = image_of(PICTURE, width, height);
    for level in crate::level::every_level() {
        let fallback = level.is_fallback();
        let data = &data;
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(HALF_MAIN_STACK * if fallback { 2 } else { 1 })
                .spawn_scoped(scope, move || {
                    let pixels = Pixels::rgba8(data, width as u32, height as u32, 4 * width);
                    let mut blocks = encoded(&pixels, Effort::Fast);
                    rewrite(
                        level,
                        &pixels,
                        &mut blocks,
                        &Weigh::weights([1; 4]),
                        &Rdo::new(5.0),
                    );
                })
                .expect("a thread starts")
                .join()
                .expect("the rewrite fits the stack");
        });
    }
}

#[test]
fn a_row_afresh_takes_nothing_from_the_row_before() {
    // An image a block wide: every block is the first of its row, so
    // afresh none is made from the block before it, and without that
    // some are, as the block before is the block above.
    let (width, height) = (4, 64);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let left = [LEFT, OWN_LEFT, REFIT_LEFT, WHOLE_LEFT];
    for afresh in [false, true] {
        let mut blocks = encoded(&pixels, Effort::Fast);
        let rdo = Rdo {
            afresh,
            ..Rdo::new(1e6)
        };
        let level = crate::level::best();
        let tally = rewrite(level, &pixels, &mut blocks, &Weigh::weights([1; 4]), &rdo);
        let from_left: u64 = left.iter().map(|&kind| tally.kinds[kind]).sum();
        assert_eq!(from_left == 0, afresh, "{tally:?}");
        assert!(tally.kinds[KEPT] < tally.blocks);
    }
}

#[test]
fn a_row_made_exact_is_left_as_it_is() {
    // Blocks of one colour, every other one with a pixel a code value
    // off, which the encode makes exact: at a lambda that prices a
    // byte above any error the second would be a neighbour's, but not
    // in a row all exact. A block of noise lets the pass at its row.
    let (width, height) = (16, 8);
    let mut data = std::vec![0u8; 4 * width * height];
    for y in 0..height {
        for x in 0..width {
            let block = x / 4 + y / 4 * 4;
            let off = u8::from(block % 2 == 1 && x % 4 == 1 && y % 4 == 2);
            data[4 * (y * width + x)..][..4].copy_from_slice(&[120 + off, 64, 200, 255]);
        }
    }
    let level = crate::level::best();
    let weigh = Weigh::weights([1; 4]);
    for noisy in [false, true] {
        if noisy {
            for y in 4..8 {
                for x in 12..16 {
                    let v = (x * 37 + y * 91) as u8;
                    data[4 * (y * width + x)..][..3].copy_from_slice(&[
                        v,
                        v ^ 0x5A,
                        v.wrapping_mul(3),
                    ]);
                }
            }
        }
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let given = encoded(&pixels, Effort::Fast);
        let mut blocks = given.clone();
        let tally = rewrite(level, &pixels, &mut blocks, &weigh, &Rdo::new(1e9));
        assert_eq!(tally.error_before == 0, !noisy, "{tally:?}");
        // The first row is exact either way; the second, with the
        // block of noise, is not.
        assert_eq!(blocks[..4], given[..4]);
        assert_eq!(blocks[4..] == given[4..], !noisy, "{tally:?}");
        // Its blocks of one colour stay as given all the same.
        assert_eq!([blocks[4], blocks[6]], [given[4], given[6]]);
    }
}

#[test]
fn a_block_beside_its_twin_repeats_it() {
    // Two blocks of nearly the same pixels side by side: at a lambda
    // that prices a byte above any error, the second is written as the
    // first's bytes.
    let mut data = std::vec![0u8; 8 * 4 * 4];
    for y in 0..4 {
        for x in 0..8 {
            let near = 6 * u8::from(x >= 4 && (x + y) % 3 == 0);
            let px = [(x % 4 * 40) as u8 + near, (y * 50) as u8, 90 - near, 255];
            data[(y * 8 + x) * 4..][..4].copy_from_slice(&px);
        }
    }
    let pixels = Pixels::rgba8(&data, 8, 4, 32);
    let mut blocks = encoded(&pixels, Effort::Fast);
    assert_ne!(blocks[0], blocks[1]);
    let level = crate::level::best();
    rewrite(
        level,
        &pixels,
        &mut blocks,
        &Weigh::weights([1; 4]),
        &Rdo::new(1e9),
    );
    assert_eq!(blocks[0], blocks[1]);
}

/// The table a pixel and an index at a time, as the decoder works.
fn reference(
    block: &Block,
    texels: &Texels,
    weights: &[u32; 4],
    exact: u16,
    limit: u8,
) -> [[[u32; 16]; 16]; 2] {
    let m = block.mode.info();
    let mut cost = [[[0; 16]; 16]; 2];
    let rotation = usize::from(block.rotation & 3);
    let moved = |stored: usize| match rotation {
        0 => stored,
        r if stored == 3 => r - 1,
        r if stored == r - 1 => 3,
        _ => stored,
    };
    let (color_set, alpha_set) = if m.index_bits2 == 0 {
        (0, 0)
    } else if block.index_selector {
        (1, 0)
    } else {
        (0, 1)
    };
    for pixel in (0..16).filter(|&p| texels.has(p)) {
        let source = texels.rgba[pixel];
        let subset = block.subset(pixel);
        let (low, high) = (block.endpoint(subset, 0), block.endpoint(subset, 1));
        for (set, bits) in [(0, m.index_bits), (1, m.index_bits2)] {
            if bits == 0 {
                continue;
            }
            for (index, &w) in bptc::weights(bits).iter().enumerate() {
                let w = u32::from(w);
                let (mut error, mut barred) = (0, false);
                for stored in 0..4 {
                    let ours = if stored < 3 { color_set } else { alpha_set };
                    if ours != set {
                        continue;
                    }
                    let (lo, hi) = (u32::from(low[stored]), u32::from(high[stored]));
                    let value = (((64 - w) * lo + w * hi + 32) >> 6) as u8;
                    let channel = moved(stored);
                    let d = source[channel].abs_diff(value);
                    barred |= d > limit || channel == 3 && exact >> pixel & 1 != 0 && d != 0;
                    error += weights[channel] * u32::from(d) * u32::from(d);
                }
                cost[set][index][pixel] = error | if barred { BARRED } else { 0 };
            }
        }
    }
    cost
}

#[test]
fn tables_in_lanes_are_a_pixel_at_a_times() {
    let (width, height) = (24, 16);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let across = width / 4;
    for level in crate::level::every_level() {
        fearless_simd::dispatch!(level, simd => {
            for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
                for (n, given) in encoded(&pixels, effort).iter().enumerate() {
                    let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                    let block = Block::parse(given).unwrap();
                    let weights = [3, 1, 2, 5];
                    let (exact, limit) = ((n as u16).wrapping_mul(0x9E37), [255, 9][n % 2]);
                    let all = (limit < u8::MAX).then_some([[limit; 16]; 4]);
                    let target = Target::new(simd, &texels, &weights, exact, all.as_ref());
                    let table = Table::new(simd, &block, u128::from_le_bytes(*given), &target);
                    let want = reference(&block, &texels, &weights, exact, limit);
                    assert_eq!(table.cost, want, "{level:?} {effort:?} block {n}");
                }
            }
        });
    }
}

#[test]
fn a_tables_error_is_the_decoders() {
    // Every block of an encode, its indices replaced by noise: the
    // table of its head gives the error a decode does.
    let (width, height) = (24, 16);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let mut seed = fresh(0x9E37_79B9_7F4A_7C15) | 1;
    let mut noise = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let across = width / 4;
    let level = crate::level::best();
    fearless_simd::dispatch!(level, simd => {
        for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
            for (n, given) in encoded(&pixels, effort).iter().enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let block = Block::parse(given).unwrap();
                let bits = u128::from_le_bytes(*given);
                let target = Target::new(simd, &texels, &[1, 2, 3, 4], 0, None);
                let table = Table::new(simd, &block, bits, &target);
                for _ in 0..8 {
                    let tail = u128::from(noise()) << 64 | u128::from(noise());
                    let candidate = table.head | (tail & !0u128 << table.layout.start);
                    let decoded = crate::bc7::reference::texels(&candidate.to_le_bytes());
                    let error = texels.error(&decoded, &[1, 2, 3, 4]);
                    assert_eq!(table.error(candidate), error, "{effort:?} block {n}");
                }
            }
        }
    });
}

#[test]
fn a_table_filled_again_reads_as_a_new_one() {
    // Every block of three encodes, one after another into one table
    // and one set of nearest indices, as the pass fills them: each
    // candidate's error and the nearest indices are a new table's,
    // whatever block came before, of one set of indices or two.
    let (width, height) = (24, 16);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let mut seed = fresh(0x0123_4567_89AB_CDEF) | 1;
    let mut noise = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let across = width / 4;
    for level in crate::level::every_level() {
        fearless_simd::dispatch!(level, simd => {
            let (mut table, mut nearest) = (Table::empty(), Nearest::empty());
            for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
                for (n, given) in encoded(&pixels, effort).iter().enumerate() {
                    let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                    let block = Block::parse(given).unwrap();
                    let bits = u128::from_le_bytes(*given);
                    let target = Target::new(simd, &texels, &[2, 1, 3, 1], 0, None);
                    let new = Table::new(simd, &block, bits, &target);
                    table.fill(simd, &block, bits, &target);
                    let own = indices_of(&block);
                    assert_eq!(table.sum(&own), new.sum(&own), "{level:?} {effort:?} block {n}");
                    for _ in 0..8 {
                        let tail = u128::from(noise()) << 64 | u128::from(noise());
                        let candidate = new.head | (tail & !0u128 << new.layout.start);
                        assert_eq!(table.error(candidate), new.error(candidate), "block {n}");
                    }
                    let mut fresh = Nearest::empty();
                    new.nearest(simd, &own, &mut fresh);
                    table.nearest(simd, &own, &mut nearest);
                    assert_eq!((nearest.bits, nearest.error), (fresh.bits, fresh.error), "block {n}");
                }
            }
        });
    }
}

#[test]
fn layouts_read_indices_as_the_parser_does() {
    let (width, height) = (24, 16);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let mut seed = fresh(0x5851_F42D_4C95_7F2D) | 1;
    let mut noise = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
        for given in encoded(&pixels, effort) {
            let bits = u128::from_le_bytes(given);
            let layout = Layout::of(&Block::parse(&given).unwrap());
            // Any bits after the head are some block's indices.
            for _ in 0..8 {
                let tail = u128::from(noise()) << 64 | u128::from(noise());
                let keep = (1u128 << layout.start) - 1;
                let other = (bits & keep) | (tail & !keep);
                let block = Block::parse(&other.to_le_bytes()).unwrap();
                assert_eq!(layout.indices(other), indices_of(&block));
            }
        }
    }
}

#[test]
fn held_is_the_decoders() {
    // Blocks of encodes, at the image's edges too, and blocks of noise.
    let (width, height) = (27, 18);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let across = width.div_ceil(4);
    let mut seed = fresh(0x2545_F491_4F6C_DD1D) | 1;
    let mut noise = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for level in crate::level::every_level() {
        fearless_simd::dispatch!(level, simd => {
            for effort in [Effort::Fastest, Effort::Fast] {
                for (n, given) in encoded(&pixels, effort).iter().enumerate() {
                    let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                    let mut noisy = (u128::from(noise()) << 64 | u128::from(noise())).to_le_bytes();
                    noisy[0] |= 1 << (n % 8);
                    // Every byte, and those a cap holds with a channel
                    // of no weight and clear colour left out.
                    let some = counted(&texels, &[1, 0, 2, 1], true);
                    for bytes in [*given, noisy] {
                        for mask in [ALL, some] {
                            let decoded = crate::bc7::reference::texels(&bytes);
                            let (mut exact, mut furthest, mut errors) = (0u16, 0u8, [0u64; 4]);
                            for p in (0..16).filter(|&p| texels.has(p)) {
                                let (source, out) = (texels.rgba[p], decoded[p]);
                                if matches!(source[3], 0 | 255) && out[3] == source[3] {
                                    exact |= 1 << p;
                                }
                                for c in 0..4 {
                                    let d = source[c].abs_diff(out[c]);
                                    if mask >> (4 * p + c) & 1 != 0 {
                                        furthest = furthest.max(d);
                                    }
                                    errors[c] += u64::from(d) * u64::from(d);
                                }
                            }
                            let expected = Held { exact, furthest, errors };
                            assert_eq!(held(simd, &bytes, &texels, mask), expected, "{level:?} {n}");
                        }
                    }
                }
            }
        });
    }
}

/// At every level, for runs of any length a byte can give and bits up
/// to [`MOST_BITS`], where a run longer than a block or a shift past a
/// lane's width could let the lanes and the scalar code part.
#[test]
fn sizes_in_lanes_are_size() {
    let mut seed = fresh(0x0123_4567_89AB_CDEF) | 1;
    let mut noise = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let prices = [
        (16, 8),
        (MOST_BITS, MOST_BITS),
        (MOST_BITS, 1),
        (1, MOST_BITS),
    ];
    for level in crate::level::every_level() {
        for min_match in (0..=17).chain([31, 32, 33, 64, 200, u8::MAX]) {
            for (match_bits, literal_bits) in prices {
                let rdo = Rdo {
                    match_bits,
                    literal_bits,
                    min_match,
                    ..Rdo::new(1.0)
                };
                fearless_simd::dispatch!(level, simd => {
                    for carry in [None, Some(Source::Left), Some(Source::Above)] {
                        for _ in 0..16 {
                            // Runs are likelier than noise gives them.
                            let masks: [[u32; 16]; 2] = core::array::from_fn(|_| {
                                core::array::from_fn(|_| {
                                    let (a, b) = (noise(), noise());
                                    ((a | b | (a >> 16)) & 0xFFFF) as u32
                                })
                            });
                            let (bits, trails) = sizes(
                                simd,
                                U::from_slice(simd, &masks[0]),
                                U::from_slice(simd, &masks[1]),
                                carry,
                                &rdo,
                            );
                            let (bits, trails): ([u32; 16], [u32; 16]) =
                                (bits.into(), trails.into());
                            for lane in 0..16 {
                                let want = size(masks[0][lane], masks[1][lane], carry, &rdo);
                                assert_eq!(
                                    (bits[lane], trails[lane]),
                                    want,
                                    "{level:?} {rdo:?}"
                                );
                            }
                        }
                    }
                });
            }
        }
    }
}

#[test]
fn size_counts_runs() {
    let rdo = Rdo::new(1.0);
    // Nothing repeated: sixteen bytes.
    assert_eq!(size(0, 0, None, &rdo), (128, 0));
    // The block before whole: one run, to the end.
    assert_eq!(size(0xFFFF, 0, None, &rdo), (16, 1));
    // That going on from the block before's run costs nothing.
    assert_eq!(size(0xFFFF, 0, Some(Source::Left), &rdo), (0, 1));
    // Three bytes are short of a run but for going on from one.
    assert_eq!(size(0b111, 0, None, &rdo), (128, 0));
    assert_eq!(size(0b111, 0, Some(Source::Left), &rdo), (13 * 8, 0));
    // Runs from both neighbours that touch are one stretch.
    assert_eq!(size(0x00FF, 0xFF00, None, &rdo), (16, 2));
}

#[test]
fn refits_in_lanes_are_a_pixel_at_a_times() {
    let (width, height) = (26, 17);
    let data = image(width, height);
    let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
    let across = width.div_ceil(4);
    for level in crate::level::every_level() {
        fearless_simd::dispatch!(level, simd => {
            for (effort, weights) in [(Effort::Fastest, [1; 4]), (Effort::Fast, [3, 1, 2, 5]), (Effort::Default, [1; 4])] {
                let blocks = encoded(&pixels, effort);
                for n in 0..blocks.len() {
                    // A neighbour's fields, fitted to this block's pixels.
                    let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                    let theirs = Block::parse(&blocks[(n * 7 + 3) % blocks.len()]).unwrap();
                    let target = Target::new(simd, &texels, &weights, 0, None);
                    let want = refit_ends(&theirs, &texels, &weights);
                    assert_eq!(refit(simd, &theirs, &target), want, "{level:?} {effort:?} {n}");
                }
            }
        });
    }
}

#[test]
fn refit_reaches_the_least_squares_of_exact_indices() {
    // A block of mode 6 that decodes exactly is refitted to itself.
    let mut block = Block::new(crate::bc7::block::Mode::new(6).unwrap());
    block.endpoints[0] = [[10, 20, 30, 127], [100, 90, 80, 127]];
    block.p_bits[0] = [1, 1];
    for (pixel, index) in block.indices.iter_mut().enumerate() {
        *index = (pixel as u8 * 5) % 8;
    }
    let texels = Texels {
        rgba: block.decode(),
        mask: u16::MAX,
    };
    let fitted = refit_ends(&block, &texels, &[1; 4]);
    assert_eq!(texels.error(&fitted.decode(), &[1; 4]), 0);
    let level = crate::level::best();
    fearless_simd::dispatch!(level, simd => {
        let target = Target::new(simd, &texels, &[1; 4], 0, None);
        assert_eq!(refit(simd, &block, &target), fitted);
    });
}

#[test]
fn same_finds_equal_bytes() {
    let a = u128::from_le_bytes(*b"abcdefghijklmnop");
    let b = u128::from_le_bytes(*b"abXdefghijkXmnoX");
    assert_eq!(same(a, b), 0b0111_0111_1111_1011);
    assert_eq!(same(a, a), 0xFFFF);
}
