//! The analytical encoder's pieces against what they promise: the
//! statistics against sums made the long way, the model's eigenvalue
//! against a matrix's own, and every block the quick fit makes against
//! the encoder's rules.

use crate::testing::fresh;
use std::vec::Vec;

use super::model::{self, Curve, KNOTS, principal};
use super::predict::{self, Candidate, Form, MOST, Shortlist};
use super::stats::{self, Moments, PAIR, SECOND, Stats};
use super::{Extremes, Tuning, encode, fit, plain, plain_every};
use crate::bc7::block::{Block, Mode};
use crate::bc7::choice::Choice;
use crate::bc7::encode::fit::pack;
use crate::bc7::encode::grey::{self, Grey};
use crate::bptc;
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;

/// Numbers that look random.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
}

/// The square root the encoder takes without `std` rounds as the
/// processor's does, which the build with `std` takes, so that the two
/// builds make the same bytes: on one in every 61 numbers from 0 to
/// infinity, and on those beside each power of two.
#[test]
fn the_square_root_without_std_is_the_processors() {
    let same = |bits: u32| {
        let x = f32::from_bits(bits);
        assert_eq!(libm::sqrtf(x).to_bits(), x.sqrt().to_bits(), "{x:e}");
    };
    let top = f32::INFINITY.to_bits();
    for bits in (0..=top).step_by(61) {
        same(bits);
    }
    for power in (0..=top).step_by(1 << 23) {
        for bits in power.saturating_sub(2)..=(power + 2).min(top) {
            same(bits);
        }
    }
}

/// Every bit widens to a byte of all ones where it is set, and of none
/// where not.
#[test]
fn each_bit_widens_to_its_own_byte() {
    for bits in 0..=u8::MAX {
        let wide = super::bytes_of(bits).to_le_bytes();
        for (bit, &byte) in wide.iter().enumerate() {
            let set = bits >> bit & 1 != 0;
            assert_eq!(byte, if set { 0xFF } else { 0 }, "{bits:08b}");
        }
    }
}

/// A block of one of several kinds, by `kind`: noise, a gradient with a
/// little noise, two colours, nearly one colour, a few values a channel,
/// and each of those opaque or with alpha.
fn made(kind: u32, random: &mut Random) -> Texels {
    let mut rgba = [[0u8; 4]; 16];
    let base: [u8; 4] = core::array::from_fn(|_| random.next() as u8);
    let other: [u8; 4] = core::array::from_fn(|_| random.next() as u8);
    for (pixel, texel) in rgba.iter_mut().enumerate() {
        for channel in 0..4 {
            let (from, to) = (i32::from(base[channel]), i32::from(other[channel]));
            let value = match kind % 5 {
                0 => random.next() as i32 & 255,
                1 => {
                    let along = (pixel % 4 + pixel / 4) as i32;
                    from + (to - from) * along / 6 + (random.next() % 5) as i32 - 2
                }
                2 => {
                    if (random.next() >> 3) & 1 == 0 {
                        from
                    } else {
                        to
                    }
                }
                3 => from + (random.next() % 3) as i32 - 1,
                _ => from + 16 * (random.next() % 4) as i32,
            };
            texel[channel] = value.clamp(0, 255) as u8;
        }
        if (kind / 5).is_multiple_of(2) {
            texel[3] = 255;
        }
    }
    // Every third block lacks some of its pixels, as at an image's edge.
    let mask = match (kind / 10) % 3 {
        0 => u16::MAX,
        1 => 0x3333,
        _ => 0x00FF,
    };
    for (pixel, texel) in rgba.iter_mut().enumerate() {
        if mask >> pixel & 1 == 0 {
            *texel = [0; 4];
        }
    }
    Texels { rgba, mask }
}

/// Whether an encode of `texels` under `tuning` may be in `mode`: one of the
/// modes asked for, mode 5 for one colour, mode 6, or the mode of a rule
/// that codes the block. Those are mode 3 for a grey block of two values and
/// mode 4 for a block with alpha of two colours.
fn allowed(texels: &Texels, tuning: &Tuning, mode: u8) -> bool {
    tuning.modes >> mode & 1 != 0
        || match mode {
            3 => Grey::of(texels).as_ref().and_then(grey::two).is_some(),
            4 => tuning.two_colors && !texels.opaque() && texels.two_colors(),
            5 | 6 => true,
            _ => false,
        }
}

/// Every mode's choices, or a few of each in a build with debug
/// assertions: the first, the last and every seventh.
fn choices() -> Vec<Choice> {
    let every = !cfg!(debug_assertions);
    Mode::ALL
        .into_iter()
        .flat_map(|mode| {
            let all: Vec<Choice> = Choice::of_mode(mode).collect();
            let last = all.len() - 1;
            all.into_iter()
                .enumerate()
                .filter(move |&(at, _)| every || at % 7 == 0 || at == last)
                .map(|(_, choice)| choice)
        })
        .collect()
}

/// The choice of mode 6.
fn six() -> Choice {
    Choice::new(Mode::new(6).expect("a mode"), 0, 0, false).expect("a choice")
}

#[test]
fn a_subsets_moments_are_its_pixels_sums() {
    let mut random = Random(fresh(11));
    for kind in 0..60 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        for &mask in SECOND.iter().chain(&[u16::MAX, 0, 1]) {
            let moments = stats.subset(mask);
            let mut long = Moments::default();
            for pixel in 0..16 {
                if mask >> pixel & 1 == 0 || !texels.has(pixel) {
                    continue;
                }
                long.n += 1;
                let texel = texels.rgba[pixel];
                for c in 0..4 {
                    long.sum[c] += u32::from(texel[c]);
                    for d in c..4 {
                        long.products[PAIR[c][d]] += u32::from(texel[c]) * u32::from(texel[d]);
                    }
                }
            }
            assert_eq!(moments, long);
            // The rest of the block is the whole less the subset.
            assert_eq!(stats.whole.less(&moments), stats.subset(!mask));
            // And its scatter is the sum of products about the mean,
            // times the count.
            for c in 0..4 {
                for d in 0..4 {
                    let mut about = 0i64;
                    for pixel in 0..16 {
                        if mask >> pixel & 1 == 0 || !texels.has(pixel) {
                            continue;
                        }
                        let n = i64::from(long.n);
                        let x = n * i64::from(texels.rgba[pixel][c]) - i64::from(long.sum[c]);
                        let y = n * i64::from(texels.rgba[pixel][d]) - i64::from(long.sum[d]);
                        about += x * y;
                    }
                    let n = i64::from(long.n.max(1));
                    assert_eq!(i64::from(moments.scatter(c, d)) * n, about);
                }
            }
        }
    }
}

/// The largest eigenvalue of the symmetric matrix `m`, by Jacobi's
/// rotations in 64-bit floats.
fn largest(mut m: [[f64; 4]; 4]) -> f64 {
    for _ in 0..60 {
        for p in 0..4 {
            for q in p + 1..4 {
                if m[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in &mut m {
                    let (a, b) = (row[p], row[q]);
                    row[p] = c * a - s * b;
                    row[q] = s * a + c * b;
                }
                let (first, second) = (m[p], m[q]);
                for k in 0..4 {
                    m[p][k] = c * first[k] - s * second[k];
                    m[q][k] = s * first[k] + c * second[k];
                }
            }
        }
    }
    (0..4).map(|i| m[i][i]).fold(0.0, f64::max)
}

#[test]
fn the_models_eigenvalue_is_the_matrixs_largest_from_under() {
    for seed in [13, fresh(13)] {
        let mut random = Random(seed);
        let (mut worst, mut sum, mut count) = (0f64, 0f64, 0f64);
        for kind in 0..300 {
            let texels = made(kind, &mut random);
            let stats = Stats::of(&texels);
            let weight = [1.0, 2.0, 1.0, if kind % 2 == 0 { 1.0 } else { 0.0 }];
            for channels in [&[0usize, 1, 2][..], &[0, 1, 2, 3], &[3]] {
                let turns = Tuning::DEFAULT.model_turns;
                let outline = principal(&stats.whole, channels, &weight, turns);
                // The same matrix with each channel scaled by the root of its
                // weight, where it is symmetric.
                let mut matrix = [[0f64; 4]; 4];
                let mut trace = 0.0;
                for (i, &c) in channels.iter().enumerate() {
                    for (j, &d) in channels.iter().enumerate() {
                        let scale = (f64::from(weight[c]) * f64::from(weight[d])).sqrt();
                        matrix[i][j] = scale * f64::from(stats.whole.scatter(c, d));
                    }
                    trace += matrix[i][i];
                }
                let exact = largest(matrix);
                let (found, of) = (f64::from(outline.l1), f64::from(outline.trace));
                assert!((of - trace).abs() <= 1e-5 * trace + 1e-3);
                // A Rayleigh quotient is never over the largest eigenvalue.
                assert!(found <= exact * (1.0 + 1e-5) + 1e-3, "{found} over {exact}");
                if trace > 0.0 {
                    worst = worst.max((exact - found) / trace);
                    sum += (exact - found) / trace;
                    count += 1.0;
                }
            }
        }
        // How far short is a measure of these blocks, not of any.
        if seed != 13 {
            continue;
        }
        // A few multiplications fall short where two eigenvalues are close,
        // by no more than the two differ, and where the vector they begin
        // from has little of the axis in it. These blocks are made to be
        // hard: noise, and channels that have nothing to do with each other.
        assert!(worst < 0.25, "short by {worst} of the trace at worst");
        assert!(
            sum / count < 0.02,
            "short by {} of the trace in the mean",
            sum / count
        );
    }
}

/// A channel that varies most, alone, beside two lesser ones that move as
/// one: the axis is the two's, which the first channel's column has no
/// part of.
#[test]
fn the_axis_is_found_where_the_channel_that_varies_most_is_not_on_it() {
    let mut rgba = [[255u8; 4]; 16];
    for (pixel, texel) in rgba.iter_mut().enumerate() {
        // Red by rows, green and blue together by columns.
        let (row, column) = ((pixel / 4) as u8, (pixel % 4) as u8);
        *texel = [100 + 11 * row, 60 + 10 * column, 90 + 10 * column, 255];
    }
    let texels = Texels {
        rgba,
        mask: u16::MAX,
    };
    let stats = Stats::of(&texels);
    let outline = principal(&stats.whole, &[0, 1, 2], &[1.0; 4], 3);
    // Red's variance is 121 of 321 parts, and the pair's 200.
    assert!(
        (outline.l1 / outline.trace - 200.0 / 321.0).abs() < 1e-3,
        "{outline:?}"
    );
    assert!(outline.axis[0].abs() < 1e-3 * outline.axis[1].abs());
    assert!((outline.axis[1] - outline.axis[2]).abs() < 1e-3 * outline.axis[1].abs());
}

#[test]
fn pixels_on_a_line_leave_the_line_nothing() {
    for (from, step) in [([10u8, 20, 30], [3i32, 2, 1]), ([200, 100, 0], [-5, 0, 9])] {
        let mut rgba = [[255u8; 4]; 16];
        for (pixel, texel) in rgba.iter_mut().enumerate() {
            for channel in 0..3 {
                texel[channel] = (i32::from(from[channel]) + step[channel] * pixel as i32) as u8;
            }
        }
        let texels = Texels {
            rgba,
            mask: u16::MAX,
        };
        let stats = Stats::of(&texels);
        let outline = principal(&stats.whole, &[0, 1, 2], &[1.0; 4], 3);
        assert!(outline.l1 > 0.0);
        assert!(
            outline.trace - outline.l1 <= 1e-3 * outline.trace,
            "{outline:?}"
        );
    }
}

#[test]
fn a_curve_is_read_between_its_entries() {
    let mut curve = Curve {
        line: 1.0,
        cost: [0.0; KNOTS],
    };
    for (knot, cost) in curve.cost.iter_mut().enumerate() {
        *cost = (knot * knot) as f32;
    }
    // At each entry's own spread, the entry.
    assert_eq!(curve.at(0.0).to_bits(), 0f32.to_bits());
    let mut spread = 0.125f32;
    for knot in 1..KNOTS {
        assert_eq!(curve.at(spread), curve.cost[knot], "at {spread}");
        // Half way to the next, half way between; past the last, the
        // last.
        let between = curve.at(1.5 * spread);
        let next = curve.cost[(knot + 1).min(KNOTS - 1)];
        assert_eq!(
            between,
            f32::midpoint(curve.cost[knot], next),
            "at {}",
            1.5 * spread
        );
        spread *= 2.0;
    }
    assert_eq!(curve.at(0.0625), 0.5);
    assert_eq!(curve.at(1e9), curve.cost[KNOTS - 1]);
    // The plan's curve is a straight line, which the entries follow; mode
    // 6's, with alpha fitted, has eight bits of each of four channels.
    let steps = 4.0 * super::model::step(8) * super::model::step(8);
    assert_eq!(Tuning::PLANNED.model[model::M6], Curve::planned(16, steps));
    let planned = Curve::planned(16, 12.0);
    for spread in [0.0f32, 0.05, 0.3, 7.0, 100.0, 5000.0, 16384.0] {
        let exact = spread / 225.0 + 12.0 / 18.0;
        assert!(
            (planned.at(spread) - exact).abs() <= 1e-5 * exact,
            "at {spread}"
        );
    }
}

/// Four kinds' curves laid out entry by entry give each kind's cost as its
/// own curve read at the same place gives it, to the bit: under each entry,
/// between entries, past the last, by a mean weight and by none.
#[test]
fn curves_laid_out_are_read_as_each_curve() {
    use super::model::{Laid, Place};
    let mut random = Random(fresh(61));
    for model in [model::FITTED, predict::PLANNED] {
        let kinds = [model::M5_COLOR, model::M4_LONE_2, model::M1, model::M6];
        let laid = Laid::of(&model, kinds);
        for round in 0..20_000 {
            let spread = match round % 4 {
                0 => (random.next() % 1000) as f32 / 4096.0,
                1 => (random.next() % 20_000) as f32,
                2 => 0.125 * (1u32 << (random.next() % 19)) as f32,
                _ => f32::from_bits(random.next() >> 1) % 1e6,
            };
            let (line, mean, nf) = (
                (random.next() % 50_000) as f32 / 7.0,
                (1 + random.next() % 9) as f32 / 3.0,
                (1 + random.next() % 16) as f32,
            );
            let place = Place::of(spread);
            let unit = laid.costs::<true>(nf, (line, mean, place));
            let weighted = laid.costs::<false>(nf, (line, mean, place));
            for (lane, &kind) in kinds.iter().enumerate() {
                let curve = &model[kind];
                let read = curve.read(place);
                let own = |cost: f32| (curve.line * line + nf * cost).to_bits();
                assert_eq!(unit[lane].to_bits(), own(read), "{spread} as {kind}");
                assert_eq!(weighted[lane].to_bits(), own(mean * read), "{spread}");
            }
        }
    }
}

#[test]
fn the_list_is_every_choice_of_its_families_in_order_of_prediction() {
    let mut random = Random(fresh(17));
    for kind in 0..60 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        // Two colours alike on every pixel are never put in planes apart:
        // each of the two loses its rotation of mode 5 and both of mode 4.
        let apart = |rotation| super::stats::parts(stats.whole.tied(), rotation);
        let left_out = 3 * (0..4).filter(|&rotation| apart(rotation)).count();
        let opaque = texels.opaque();
        let shortlists = [
            (Shortlist::Every, 64),
            (Shortlist::Shape(5), 5),
            (Shortlist::Proxy(9), 9),
        ];
        for (shortlist, partitions) in shortlists {
            let tuning = Tuning {
                shortlist,
                settle: 0.0,
                modes: 0b1111_1010,
                narrow: [0.0; 3],
                margin: 0.0,
                ..Tuning::DEFAULT
            };
            let mut list = [Candidate::NONE; MOST];
            let count = predict::rank(&stats, opaque, &[1; 4], &tuning, &mut list);
            // Mode 6, mode 5's four rotations, mode 4's eight, and the
            // partitions of modes 1 and 3, or of mode 7.
            let two = if opaque { 2 } else { 1 };
            assert_eq!(count, 13 - left_out + two * partitions, "{texels:?}");
            for pair in list[..count].windows(2) {
                assert!(pair[0].predicted <= pair[1].predicted);
            }
            let mut seen: Vec<Choice> = list[..count].iter().map(|c| c.choice).collect();
            for candidate in &list[..count] {
                assert!(candidate.predicted >= 0.0 && candidate.predicted.is_finite());
                let mode = candidate.choice.mode().number();
                assert!(![0, 2].contains(&mode));
                assert!(opaque || mode >= 4, "{:?}", candidate.choice);
                assert!(!opaque || mode != 7, "{:?}", candidate.choice);
            }
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), count);
            // A shorter list is the longer one's start, and the same list
            // comes again.
            for size in [1, 4, 8] {
                let mut short = [Candidate::NONE; 8];
                let kept = predict::rank(&stats, opaque, &[1; 4], &tuning, &mut short[..size]);
                assert_eq!(kept, size);
                for (a, b) in list[..size].iter().zip(&short[..size]) {
                    assert_eq!(a.choice, b.choice);
                    assert_eq!(a.predicted.to_bits(), b.predicted.to_bits());
                }
            }
        }
        // Only the modes asked for.
        let tuning = Tuning {
            modes: 1 << 6 | 1 << 5,
            narrow: [0.0; 3],
            margin: 0.0,
            ..Tuning::DEFAULT
        };
        let mut list = [Candidate::NONE; MOST];
        let count = predict::rank(&stats, opaque, &[1; 4], &tuning, &mut list);
        let parted = (0..4).filter(|&rotation| apart(rotation)).count();
        assert_eq!(count, 5 - parted);
    }
}

#[test]
fn settling_leaves_out_the_partitions_and_nothing_else() {
    let mut random = Random(fresh(23));
    let partitioned = |choice: Choice| [0, 1, 2, 3, 7].contains(&choice.mode().number());
    for kind in 0..60 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        let opaque = texels.opaque();
        for weights in [[1u32; 4], [1, 1, 1, 0]] {
            let rank = |settle: f32| {
                let tuning = Tuning {
                    settle,
                    narrow: [0.0; 3],
                    margin: 0.0,
                    ..Tuning::DEFAULT
                };
                let mut list = [Candidate::NONE; MOST];
                let count = predict::rank(&stats, opaque, &weights, &tuning, &mut list);
                list[..count].to_vec()
            };
            let every = rank(0.0);
            let six = every
                .iter()
                .find(|candidate| candidate.choice.mode().number() == 6)
                .expect("mode 6 is predicted")
                .predicted;
            // At mode 6's own prediction nothing is left out, and just
            // above it every partition is, the rest kept in their order.
            let at = rank(six);
            let above = rank(f32::from_bits(six.to_bits() + 1));
            let unsettled: Vec<Candidate> = every
                .iter()
                .copied()
                .filter(|candidate| !partitioned(candidate.choice))
                .collect();
            for (list, expected) in [(&at, &every), (&above, &unsettled)] {
                assert_eq!(list.len(), expected.len(), "kind {kind}");
                for (a, b) in list.iter().zip(expected.iter()) {
                    assert_eq!(a.choice, b.choice, "kind {kind}");
                    assert_eq!(a.predicted.to_bits(), b.predicted.to_bits());
                }
            }
        }
    }
}

#[test]
fn a_channel_of_weight_0_changes_nothing_the_predictor_says() {
    let mut random = Random(fresh(31));
    for kind in 0..120 {
        let texels = made(kind, &mut random);
        let opaque = texels.opaque();
        for free in 0..4 {
            // The free channel at other values, every pixel the same where
            // it is alpha so that the block stays as opaque as it was.
            let mut other = texels;
            for (pixel, texel) in other.rgba.iter_mut().enumerate() {
                if other.mask >> pixel & 1 != 0 {
                    texel[free] = if free == 3 && opaque {
                        255
                    } else {
                        random.next() as u8
                    };
                }
            }
            if free == 3 && opaque {
                continue;
            }
            // A channel alike another on every pixel is kept beside it,
            // whatever it weighs.
            if [&texels, &other].map(|t| Stats::of(t).whole.tied()) != [0; 2] {
                continue;
            }
            let mut weights = [1, 2, 1, 1];
            weights[free] = 0;
            let tuning = Tuning {
                shortlist: Shortlist::Proxy(8),
                ..Tuning::DEFAULT
            };
            let mut lists = [
                std::vec![Candidate::NONE; MOST],
                std::vec![Candidate::NONE; MOST],
            ];
            let mut counts = [0; 2];
            for ((list, count), texels) in lists.iter_mut().zip(&mut counts).zip([&texels, &other])
            {
                *count = predict::rank(&Stats::of(texels), opaque, &weights, &tuning, list);
            }
            assert_eq!(counts[0], counts[1], "channel {free} of {texels:?}");
            for (a, b) in lists[0][..counts[0]].iter().zip(&lists[1][..counts[1]]) {
                assert_eq!(a.choice, b.choice, "kind {kind}, channel {free}");
                assert_eq!(a.predicted.to_bits(), b.predicted.to_bits());
            }
        }
    }
}

/// A flat opaque block, its alpha given no weight: modes 4 and 5, which
/// code such a block exactly, are on the list, as they are where alpha is
/// held.
#[test]
fn a_flat_opaque_block_with_alpha_free_lists_modes_4_and_5() {
    // A block of the texture that lost most, as near as made up:
    // two colours a code value apart, and blue at its top.
    let values = [
        127u8, 128, 127, 128, 126, 127, 128, 128, 127, 126, 127, 128, 128, 127, 128, 128,
    ];
    let rgba: [[u8; 4]; 16] =
        core::array::from_fn(|pixel| [values[pixel], values[15 - pixel], 255, 255]);
    let texels = Texels {
        rgba,
        mask: u16::MAX,
    };
    let stats = Stats::of(&texels);
    for weights in [[1u32; 4], [1, 1, 1, 0]] {
        let mut list = [Candidate::NONE; 4];
        let count = predict::rank(&stats, true, &weights, &Tuning::DEFAULT, &mut list);
        let modes: Vec<u8> = list[..count]
            .iter()
            .map(|candidate| candidate.choice.mode().number())
            .collect();
        assert!(
            modes.contains(&5) || modes.contains(&4),
            "{weights:?}: {modes:?}"
        );
        let fitted = encode(&texels, &weights, &Tuning::DEFAULT);
        let uniform = encode(&texels, &[1; 4], &Tuning::DEFAULT);
        if weights[3] == 0 {
            // More freedom is never worse in the colours.
            assert!(
                fitted.error <= uniform.error,
                "{} over {}",
                fitted.error,
                uniform.error
            );
        }
    }
}

/// Holds `block`, fitted to `texels` as `choice` with the error `fitted`
/// by its own account, to the encoder's rules.
fn check(texels: &Texels, choice: Choice, block: &Block, weights: &[u32; 4], fitted: u64) {
    assert_eq!(Choice::of(block), Some(choice));
    let (bytes, error) = pack(texels, block, weights);
    assert_eq!(error, fitted, "the fit's account of {choice:?}");
    assert_ne!(bytes[0], 0, "the reserved block");
    assert_eq!(
        Block::parse(&bytes),
        Some(*block),
        "fields in range, anchors ordered"
    );
    let decoded = crate::bc7::reference::texels(&bytes);
    assert_eq!(texels.error(&decoded, weights), error);
    if texels.opaque() && weights[3] != 0 {
        assert!(
            decoded.iter().all(|texel| texel[3] == 255),
            "an opaque block decodes opaque: {choice:?}"
        );
    }
}

#[test]
fn every_block_the_quick_fit_makes_keeps_the_encoders_rules() {
    let mut random = Random(fresh(19));
    // The encoder's own, the plainest there is, and one between.
    let tunings = [
        Tuning::DEFAULT,
        Tuning {
            exact_indices: false,
            check_p: false,
            refits: 1,
            inset_count: 1,
            ..Tuning::DEFAULT
        },
        Tuning {
            check_p: false,
            refits: 3,
            inset_count: 4,
            insets: [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [-0.1, -0.1]],
            ..Tuning::DEFAULT
        },
    ];
    for kind in 0..90 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        for weights in [[1u32; 4], [3, 4, 2, 1], [1, 1, 1, 0]] {
            let floor = plain(&texels, &Stats::of(&texels), &weights, u64::MAX).expect("no bound");
            assert_eq!(Choice::of(&floor.block), Some(six()));
            check(&texels, six(), &floor.block, &weights, floor.error);
            for tuning in &tunings {
                for choice in choices() {
                    let fitted = fit(&texels, &stats, choice, &weights, tuning);
                    check(&texels, choice, &fitted.block, &weights, fitted.error);
                }
                // Mode 6 starts from the plainest endpoints where every
                // pick is by the error.
                if tuning.exact_indices && tuning.check_p {
                    let fitted = fit(&texels, &stats, six(), &weights, tuning);
                    assert!(fitted.error <= floor.error, "kind {kind}");
                }
            }
        }
    }
}

#[test]
fn an_encode_keeps_its_promises() {
    let mut random = Random(fresh(29));
    let tunings = [
        Tuning::FAST,
        Tuning::DEFAULT,
        Tuning {
            shortlist: Shortlist::Shape(4),
            modes: 1 << 1 | 1 << 7,
            ..Tuning::DEFAULT
        },
        Tuning {
            exact_indices: false,
            check_p: false,
            ..Tuning::FAST
        },
        // The fit by the error as it decodes, held to the floor.
        Tuning {
            exact_indices: true,
            check_p: true,
            corrected: false,
            inset_count: 3,
            refits: 2,
            floor: true,
            modes: 0b1111_1010,
            ..Tuning::DEFAULT
        },
        Tuning {
            floor: true,
            ..Tuning::FAST
        },
    ];
    for kind in 0..120 {
        let texels = made(kind, &mut random);
        for weights in [[1u32; 4], [1, 1, 1, 0], [2, 3, 1, 4]] {
            // The pixels as an encode by these weights sees them.
            let seen = texels.weighed(&weights);
            let floor = plain(&texels, &Stats::of(&texels), &weights, u64::MAX).expect("no bound");
            for (at, tuning) in tunings.iter().enumerate() {
                let fitted = encode(&texels, &weights, tuning);
                let Some(choice) = Choice::of(&fitted.block) else {
                    panic!("an encode's block has a choice");
                };
                check(&texels, choice, &fitted.block, &weights, fitted.error);
                // Modes 0 to 3 only for opaque blocks where alpha counts, and
                // only the modes asked for or a rule's own.
                let mode = choice.mode().number();
                assert!(seen.opaque() || mode >= 4, "kind {kind}: mode {mode}");
                assert!(
                    allowed(&seen, tuning, mode),
                    "kind {kind}, tuning {at}: mode {mode}"
                );
                // No worse than the floor where it holds, and the fit of
                // its own choice where every pick is by the error and no rule
                // codes the block.
                if tuning.floor {
                    assert!(fitted.error <= floor.error, "kind {kind}, tuning {at}");
                }
                if tuning.exact_indices && tuning.check_p && Grey::of(&seen).is_none() {
                    let again = fit(&seen, &Stats::of(&seen), choice, &weights, tuning);
                    assert_eq!(again.block, fitted.block, "kind {kind}, tuning {at}");
                }
                // More choices of the same list fitted are never worse.
                if at == 0 {
                    let more = Tuning {
                        checked: 4,
                        ..Tuning::FAST
                    };
                    let more = encode(&texels, &weights, &more);
                    assert!(more.error <= fitted.error, "kind {kind}");
                }
            }
        }
    }
    // A block of one colour by the rule.
    let texels = Texels {
        rgba: [[7, 200, 3, 90]; 16],
        mask: u16::MAX,
    };
    let fitted = encode(&texels, &[1; 4], &Tuning::FAST);
    assert_eq!(fitted.error, 0);
    assert_eq!(
        fitted.block,
        crate::bc7::encode::solid::block([7, 200, 3, 90])
    );
}

#[test]
fn the_quick_fit_of_a_gradient_is_near_the_gradient() {
    // A ramp of one step a pixel in each colour: mode 6's sixteen levels
    // between two eight-bit endpoints reach it within a code value.
    let mut rgba = [[255u8; 4]; 16];
    for (pixel, texel) in rgba.iter_mut().enumerate() {
        *texel = [40 + pixel as u8, 90 - pixel as u8, 7 + 2 * pixel as u8, 255];
    }
    let texels = Texels {
        rgba,
        mask: u16::MAX,
    };
    let stats = Stats::of(&texels);
    let fitted = fit(&texels, &stats, six(), &[1; 4], &Tuning::DEFAULT);
    assert!(
        fitted.error <= 3 * 16,
        "a ramp fitted with error {}",
        fitted.error
    );
}

#[test]
fn two_colors_along_a_partition_are_fitted_as_two_subsets_of_one_value() {
    let Some(mode) = Mode::new(1) else {
        unreachable!()
    };
    for partition in [0u8, 13, 26, 63] {
        let subset_of = bptc::partition(2, partition);
        let rgba: [[u8; 4]; 16] = core::array::from_fn(|pixel| {
            if subset_of[pixel] == 0 {
                [200, 40, 90, 255]
            } else {
                [13, 250, 131, 255]
            }
        });
        let texels = Texels {
            rgba,
            mask: u16::MAX,
        };
        let stats = Stats::of(&texels);
        let choice = Choice::new(mode, partition, 0, false).expect("a partition");
        let error = fit(&texels, &stats, choice, &[1; 4], &Tuning::DEFAULT).error;
        // Within a code value in each channel of each pixel.
        assert!(error <= 3 * 16, "partition {partition}: error {error}");
    }
}

/// Under Fast's and Default's tunings a block with alpha whose pixels take
/// two colours at most, alpha apart, is fitted in mode 4 as well as its
/// list ([`Tuning::two_colors`]): never worse than its list alone, and
/// better on some; an opaque block, or one of three colours, is the block
/// its list makes.
#[test]
fn a_block_with_alpha_of_two_colors_is_fitted_in_mode_4_as_well() {
    // By the error alone: whether a choice is taken may turn on another.
    let efforts = [Tuning::FAST, Tuning::DEFAULT].map(|with| {
        let with = Tuning {
            shown: false,
            ..with
        };
        let alone = Tuning {
            two_colors: false,
            ..with
        };
        (with, alone)
    });
    let mut random = Random(fresh(17));
    let mut better = [0; 2];
    for case in 0..3000u32 {
        let colors: [[u8; 3]; 3] =
            core::array::from_fn(|_| core::array::from_fn(|_| random.next() as u8));
        let count = case % 3 + 1;
        let levels = [0, 255, random.next() as u8, random.next() as u8];
        let rgba: [[u8; 4]; 16] = core::array::from_fn(|_| {
            let [r, g, b] = colors[(random.next() % count) as usize];
            let a = if case % 7 == 0 {
                255
            } else {
                levels[(random.next() % 4) as usize]
            };
            [r, g, b, a]
        });
        let texels = Texels {
            rgba,
            mask: if case % 5 == 0 { 0x0777 } else { u16::MAX },
        };
        for weights in [[1; 4], [3, 5, 1, 2]] {
            for ((with, alone), better) in efforts.iter().zip(&mut better) {
                let with = encode(&texels, &weights, with);
                let without = encode(&texels, &weights, alone);
                if texels.two_colors() && !texels.opaque() {
                    assert!(with.error <= without.error, "case {case}, {weights:?}");
                    *better += usize::from(with.error < without.error);
                } else {
                    assert!(
                        with.block == without.block && with.error == without.error,
                        "case {case}, {weights:?}"
                    );
                }
            }
        }
    }
    assert!(better.iter().all(|&better| better > 0), "{better:?}");
}

/// Under [`Tuning::shown`] a block with alpha is the one an opaque block's
/// choices make of it, or one of less error and of a smaller sum of that
/// error and the colours' as they show; and where the block is opaque, or
/// alpha has no weight, the one of least error. The colours' alone may grow.
#[test]
fn a_choice_past_an_opaque_blocks_is_taken_where_it_shows_better() {
    let shown = Tuning::FAST;
    assert!(shown.shown, "Fast's rule");
    let least = Tuning {
        shown: false,
        ..shown
    };
    let plain = Tuning {
        checked_alpha: shown.checked,
        margin_alpha: shown.margin,
        ..least
    };
    let mut random = Random(fresh(23));
    let (mut taken, mut passed) = (0, 0);
    for case in 0..4000u32 {
        // Two colours and what lies between, under alpha that hides many of
        // the pixels and shows a few.
        let ends: [[u8; 4]; 2] = core::array::from_fn(|_| random.next().to_le_bytes());
        let spread = [4, 40, 200][(case % 3) as usize];
        let rgba: [[u8; 4]; 16] = core::array::from_fn(|_| {
            let bytes = random.next().to_le_bytes();
            let along = u32::from(bytes[0]);
            let mut texel = [0u8; 4];
            for (channel, texel) in texel[..3].iter_mut().enumerate() {
                let (a, b) = (u32::from(ends[0][channel]), u32::from(ends[1][channel]));
                let at = (a * (255 - along) + b * along) / 255;
                let noise = u32::from(bytes[1 + channel]) * spread / 255;
                *texel = (at + noise).min(255) as u8;
            }
            let [kind, alpha, ..] = random.next().to_le_bytes();
            texel[3] = match (kind % 8, case % 5) {
                (_, 0) => 255,
                (0..=3, _) => 0,
                (4..=5, _) => alpha % 6,
                (6, _) => alpha,
                _ => 255 - alpha % 20,
            };
            texel
        });
        let texels = Texels {
            rgba,
            mask: if case % 7 == 0 { 0x0777 } else { u16::MAX },
        };
        for weights in [[1; 4], [3, 5, 1, 2], [1, 1, 1, 0]] {
            let [shown, least, plain] =
                [&shown, &least, &plain].map(|tuning| encode(&texels, &weights, tuning));
            if texels.opaque() || weights[3] == 0 {
                assert!(shown.block == least.block, "case {case}, {weights:?}");
                continue;
            }
            if shown.block == plain.block {
                passed += usize::from(least.block != plain.block);
                continue;
            }
            taken += 1;
            let both = |fitted: &crate::bc7::encode::fit::Fitted| {
                let decoded = crate::bc7::reference::texels(&fitted.block.bytes());
                255 * fitted.error + texels.shown_error(&decoded, &weights)
            };
            assert!(shown.error < plain.error, "case {case}, {weights:?}");
            assert!(both(&shown) < both(&plain), "case {case}, {weights:?}");
        }
    }
    assert!(
        taken > 0 && passed > 0,
        "taken {taken}, passed over {passed}"
    );
}

/// Half the stack of a Windows program's main thread.
/// Each switch measured against another encoder's ideas, alone on each
/// effort and all together.
fn leads() -> Vec<Tuning> {
    let no_decode = |tuning: Tuning| Tuning {
        exact_indices: false,
        check_p: false,
        corrected: true,
        inset_count: 1,
        refits: 0,
        ..tuning
    };
    let three = |tuning: Tuning| Tuning {
        modes: tuning.modes | 1 | 1 << 2,
        ..tuning
    };
    let mut all = Vec::new();
    for base in [Tuning::FAST, Tuning::DEFAULT] {
        all.extend([
            Tuning {
                shortlist: Shortlist::Sign(1),
                ..base
            },
            Tuning {
                gates: true,
                ..base
            },
            Tuning { flat: 20.0, ..base },
            no_decode(base),
            Tuning {
                correlation: true,
                ..base
            },
            Tuning {
                packed: true,
                ..base
            },
            Tuning {
                split: true,
                ..three(base)
            },
            three(base),
            Tuning {
                form: Form::Spans,
                ..base
            },
        ]);
    }
    let nearest = Tuning {
        shortlist: Shortlist::Sign(1),
        gates: true,
        flat: 20.0,
        correlation: true,
        packed: true,
        split: true,
        form: Form::Spans,
        settle: 0.0,
        ..no_decode(three(Tuning::FAST))
    };
    all.push(nearest);
    all.push(Tuning {
        floor: false,
        ..nearest
    });
    all.push(Tuning {
        floor: false,
        modes: 1 << 1 | 1 << 3,
        ..Tuning::FAST
    });
    all
}

#[test]
fn every_lead_keeps_the_encoders_promises() {
    let mut random = Random(fresh(31));
    let leads = leads();
    for kind in 0..120 {
        let texels = made(kind, &mut random);
        for weights in [[1u32; 4], [1, 1, 1, 0], [2, 3, 1, 4]] {
            let seen = texels.weighed(&weights);
            let floor = plain(&texels, &Stats::of(&texels), &weights, u64::MAX).expect("no bound");
            for (at, tuning) in leads.iter().enumerate() {
                let fitted = encode(&texels, &weights, tuning);
                let Some(choice) = Choice::of(&fitted.block) else {
                    panic!("an encode's block has a choice");
                };
                check(&texels, choice, &fitted.block, &weights, fitted.error);
                let mode = choice.mode().number();
                assert!(seen.opaque() || mode >= 4, "kind {kind}: mode {mode}");
                assert!(
                    allowed(&seen, tuning, mode),
                    "lead {at}: mode {mode} of {texels:?}"
                );
                if tuning.floor {
                    assert!(fitted.error <= floor.error, "kind {kind}, lead {at}");
                }
            }
        }
    }
}

#[test]
fn three_colors_in_a_partition_into_three_are_found_by_two_splits() {
    let colors = [
        [10u8, 10, 10, 255],
        [120, 130, 110, 255],
        [250, 240, 245, 255],
    ];
    for partition in 0..64u8 {
        let subsets = bptc::partition(3, partition);
        let mut rgba = [[0u8; 4]; 16];
        for (texel, &subset) in rgba.iter_mut().zip(subsets) {
            *texel = colors[usize::from(subset)];
        }
        let texels = Texels {
            rgba,
            mask: u16::MAX,
        };
        let stats = Stats::of(&texels);
        for mode in [0u8, 2] {
            if mode == 0 && partition >= 16 {
                continue;
            }
            let tuning = Tuning {
                modes: 1 << mode,
                split: true,
                ..Tuning::DEFAULT
            };
            let mut list = [Candidate::NONE; 4];
            let count = predict::rank(&stats, true, &[1; 4], &tuning, &mut list);
            assert_eq!(count, 1, "partition {partition}");
            assert_eq!(list[0].choice.partition(), partition, "mode {mode}");
        }
    }
}

#[test]
fn the_floor_by_fewer_levels_is_the_floor_by_every_level() {
    let mut random = Random(fresh(37));
    for kind in 0..600 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        for weights in [[1u32; 4], [1, 1, 1, 0], [2, 3, 1, 4], [0, 5, 0, 1]] {
            let every = plain_every(&texels, &weights, u64::MAX).expect("no bound");
            let fewer = plain(&texels, &stats, &weights, u64::MAX).expect("no bound");
            assert_eq!(fewer.block, every.block, "kind {kind}");
            assert_eq!(fewer.error, every.error, "kind {kind}");
            // A bound stops both at the same place: at the error or over
            // it, nothing.
            for bound in [every.error, every.error + 1, every.error / 2] {
                let a = plain_every(&texels, &weights, bound).map(|f| (f.block, f.error));
                let b = plain(&texels, &stats, &weights, bound).map(|f| (f.block, f.error));
                assert_eq!(a, b, "kind {kind}, bound {bound}");
            }
        }
    }
}

#[test]
fn pinned_ends_reach_every_alpha_of_0_and_255_a_subset_holds() {
    let mut random = Random(fresh(43));
    for kind in 0..120 {
        let mut texels = made(kind, &mut random);
        if kind % 2 == 1 {
            for (pixel, texel) in texels.rgba.iter_mut().enumerate() {
                if pixel % 3 == 0 {
                    texel[3] = 0;
                } else if pixel % 5 == 0 {
                    texel[3] = 255;
                }
            }
        }
        let stats = Stats::of(&texels);
        for weights in [[1u32; 4], [2, 3, 1, 4]] {
            for base in [Tuning::FAST, Tuning::DEFAULT] {
                let tuning = Tuning {
                    extremes: Extremes::Ends,
                    pin_margin: 0,
                    floor: true,
                    ..base
                };
                let fitted = encode(&texels, &weights, &tuning);
                let choice = Choice::of(&fitted.block).expect("a choice");
                check(&texels, choice, &fitted.block, &weights, fitted.error);
                // Pinned ends may keep mode 6 from the plainest block's
                // endpoints, but never the encode from the floor.
                let floor = plain(&texels, &stats, &weights, u64::MAX).expect("no bound");
                assert!(fitted.error <= floor.error, "kind {kind}");
                for choice in choices() {
                    let mode = choice.mode();
                    if mode.alpha_bits() == 0 {
                        continue;
                    }
                    let fitted = fit(&texels, &stats, choice, &weights, &tuning);
                    check(&texels, choice, &fitted.block, &weights, fitted.error);
                    // Each subset's alpha reaches every extreme it holds.
                    let block = &fitted.block;
                    let slot = if mode.rotates() && block.rotation != 0 {
                        usize::from(block.rotation) - 1
                    } else {
                        3
                    };
                    for pixel in 0..16 {
                        let alpha = texels.rgba[pixel][3];
                        if !texels.has(pixel) || (alpha != 0 && alpha != 255) {
                            continue;
                        }
                        let subset = block.subset(pixel);
                        let ends = [
                            block.endpoint(subset, 0)[slot],
                            block.endpoint(subset, 1)[slot],
                        ];
                        assert!(
                            ends.contains(&alpha),
                            "kind {kind}, {choice:?}, pixel {pixel}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn exact_extremes_keep_every_alpha_of_0_and_255() {
    let mut random = Random(fresh(41));
    let mut tunings: Vec<Tuning> = leads()
        .into_iter()
        .chain([Tuning::FAST, Tuning::DEFAULT])
        .map(|tuning| Tuning {
            extremes: Extremes::Exact,
            ..tuning
        })
        .collect();
    tunings.push(Tuning {
        extremes: Extremes::Exact,
        exact_indices: false,
        check_p: false,
        refits: 1,
        ..Tuning::DEFAULT
    });
    let kept = |texels: &Texels, block: &Block, what: &str| {
        let decoded = block.decode();
        for (pixel, (texel, decoded)) in texels.rgba.iter().zip(&decoded).enumerate() {
            if texels.has(pixel) && (texel[3] == 0 || texel[3] == 255) {
                assert_eq!(decoded[3], texel[3], "{what}, pixel {pixel}: {block:?}");
            }
        }
    };
    for kind in 0..120 {
        let mut texels = made(kind, &mut random);
        // Half the blocks have alpha at both extremes in some pixels.
        if kind % 2 == 1 {
            for (pixel, texel) in texels.rgba.iter_mut().enumerate() {
                if pixel % 3 == 0 {
                    texel[3] = 0;
                } else if pixel % 5 == 0 {
                    texel[3] = 255;
                }
            }
        }
        let stats = Stats::of(&texels);
        // Alpha of no weight is free, and kept by nothing.
        for weights in [[1u32; 4], [2, 3, 1, 4]] {
            for (at, tuning) in tunings.iter().enumerate() {
                let fitted = encode(&texels, &weights, tuning);
                let choice = Choice::of(&fitted.block).expect("a choice");
                check(&texels, choice, &fitted.block, &weights, fitted.error);
                kept(
                    &texels,
                    &fitted.block,
                    &std::format!("kind {kind}, tuning {at}"),
                );
            }
            // Every choice that stores alpha, or any on an opaque block.
            for tuning in &tunings[tunings.len() - 3..] {
                for choice in choices() {
                    if choice.mode().alpha_bits() == 0 && !texels.opaque() {
                        continue;
                    }
                    let fitted = fit(&texels, &stats, choice, &weights, tuning);
                    check(&texels, choice, &fitted.block, &weights, fitted.error);
                    kept(
                        &texels,
                        &fitted.block,
                        &std::format!("kind {kind}, {choice:?}"),
                    );
                }
            }
        }
    }
}

const HALF_MAIN_STACK: usize = 512 * 1024;

#[test]
fn a_prediction_and_a_quick_fit_fit_a_main_threads_stack() {
    std::thread::Builder::new()
        .stack_size(HALF_MAIN_STACK)
        .spawn(|| {
            let mut random = Random(23);
            for kind in [0, 5] {
                let texels = made(kind, &mut random);
                let stats = Stats::of(&texels);
                let mut list = [Candidate::NONE; MOST];
                let opaque = texels.opaque();
                let count = predict::rank(&stats, opaque, &[1; 4], &Tuning::DEFAULT, &mut list);
                for candidate in &list[..count] {
                    let fitted = fit(&texels, &stats, candidate.choice, &[1; 4], &Tuning::DEFAULT);
                    assert_eq!(Choice::of(&fitted.block), Some(candidate.choice));
                }
                let fitted = encode(&texels, &[1; 4], &Tuning::DEFAULT);
                assert!(Choice::of(&fitted.block).is_some());
            }
        })
        .expect("a thread starts")
        .join()
        .expect("the fits fit the stack");
}

/// A block whose mode 6, its alpha's ends pinned to 0 and 255, is worse
/// than the plainest block: the floor is checked where ends are pinned.
#[test]
fn pinned_ends_are_still_held_to_the_floor() {
    let alphas = [
        255, 255, 0, 210, 210, 255, 255, 210, 210, 210, 255, 0, 255, 210, 210, 210,
    ];
    let texels = Texels {
        rgba: alphas.map(|alpha| [145, 155, 209, alpha]),
        mask: u16::MAX,
    };
    let stats = Stats::of(&texels);
    let floor = plain(&texels, &stats, &[1; 4], u64::MAX).expect("no bound");
    let exact_picks = Tuning {
        exact_indices: true,
        check_p: true,
        corrected: false,
        inset_count: 3,
        refits: 2,
        ..Tuning::DEFAULT
    };
    for tuning in [Tuning::FAST, Tuning::DEFAULT, exact_picks] {
        assert_eq!(tuning.extremes, Extremes::Ends);
        let tuning = Tuning {
            floor: true,
            ..tuning
        };
        let fitted = encode(&texels, &[1; 4], &tuning);
        assert!(fitted.error <= floor.error);
    }
}

#[test]
fn four_counts_of_bits_at_once_are_four_counts() {
    let mut random = Random(fresh(53));
    for _ in 0..20_000 {
        let masks: [u16; 4] = core::array::from_fn(|_| random.next() as u16);
        assert_eq!(predict::count4(masks), masks.map(u16::count_ones));
    }
    assert_eq!(predict::count4([u16::MAX; 4]), [16; 4]);
    assert_eq!(predict::count4([0; 4]), [0; 4]);
}

/// The outlines found a lane each are those found one at a time, to the
/// bit: every lane's numbers come of the same operations in one order.
#[test]
fn outlines_in_lanes_are_outlines_one_at_a_time() {
    use super::model::{LANES, Principal, principals};
    let bits = |outline: &Principal| {
        (
            outline.trace.to_bits(),
            outline.l1.to_bits(),
            outline.axis.map(f32::to_bits),
        )
    };
    let mut random = Random(fresh(61));
    let sets: [&[usize]; 7] = [
        &[],
        &[3],
        &[0, 2],
        &[0, 1, 2],
        &[1, 2, 3],
        &[0, 1, 2, 3],
        &[2],
    ];
    for kind in 0..200 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        // A lane of nothing, a lane of one pixel, the rest any subset.
        let moments: [Moments; LANES] = core::array::from_fn(|lane| match lane {
            0 if kind % 3 == 0 => Moments::default(),
            1 => stats.subset(1 << (random.next() % 16)),
            _ => stats.subset(random.next() as u16),
        });
        let weight = [1.0, 2.0, 1.0, (kind % 3) as f32];
        for channels in sets {
            for turns in 0..5 {
                let lanes = principals(&moments, channels, &weight, turns);
                for (lane, moments) in lanes.iter().zip(&moments) {
                    let alone = principal(moments, channels, &weight, turns);
                    assert_eq!(bits(lane), bits(&alone), "{channels:?} {turns} {moments:?}");
                }
            }
        }
    }
}

/// Modes 5 and 4 the way taken where every channel has some weight are
/// what the general way makes of them: the same choices in the same order,
/// predicted to the bit, read of the same parts.
#[test]
fn the_rotations_of_a_block_whose_channels_all_count_are_the_general_ones() {
    let mut random = Random(fresh(41));
    let tunings = [
        Tuning::DEFAULT,
        Tuning::FAST,
        Tuning {
            model_turns: 0,
            ..Tuning::FAST
        },
        Tuning {
            closed: true,
            model_turns: 5,
            ..Tuning::DEFAULT
        },
        Tuning {
            modes: 1 << 4,
            ..Tuning::DEFAULT
        },
        Tuning {
            modes: 1 << 5,
            ..Tuning::FAST
        },
    ];
    let weights = [
        [1u32; 4],
        [1, 2, 3, 4],
        [3, 1, 1, 1],
        [1, 1, 1, 7],
        [2, 2, 2, 2],
    ];
    for kind in 0..200 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        let opaque = texels.opaque();
        for tuning in &tunings {
            for weights in &weights {
                let [
                    (general, outline, settled),
                    (lean, lean_outline, lean_settled),
                ] = predict::rotations_both(&stats, opaque, weights, tuning);
                assert!(!general.is_empty());
                assert_eq!(general.len(), lean.len(), "kind {kind}, {weights:?}");
                for (a, b) in general.iter().zip(&lean) {
                    assert_eq!(a.choice, b.choice, "kind {kind}, {weights:?}");
                    assert_eq!(a.predicted.to_bits(), b.predicted.to_bits());
                    assert_eq!(a.parts, b.parts, "kind {kind}, {weights:?}");
                }
                assert_eq!(settled, lean_settled);
                let bits = |outline: &super::model::Principal| {
                    [outline.trace, outline.l1, outline.axis[0], outline.axis[1]].map(f32::to_bits)
                };
                assert_eq!(bits(&outline), bits(&lean_outline));
            }
        }
    }
}

/// The shortlist of one is the partition the list of scores keeps first:
/// the least number of pixels put on the other side, either way round, of
/// two alike the lower partition.
#[test]
fn the_nearest_partition_is_the_first_of_the_least_scores() {
    let mut random = Random(fresh(43));
    for round in 0..20_000 {
        let present = match round % 4 {
            0 => u16::MAX,
            _ => random.next() as u16 | 1,
        };
        let upper = match round % 3 {
            0 => SECOND[(random.next() % 64) as usize] ^ (1 << (random.next() % 16)),
            _ => random.next() as u16,
        } & present;
        let n = present.count_ones();
        let mut expected = (u32::MAX, 0);
        for (partition, &mask) in SECOND.iter().enumerate() {
            let apart = ((upper ^ mask) & present).count_ones();
            let score = apart.min(n - apart);
            if score < expected.0 {
                expected = (score, partition as u8);
            }
        }
        assert_eq!(
            stats::nearest(upper, present),
            expected.1,
            "{upper:016b} {present:016b}"
        );
    }
}

/// The partitions into three a split matches are those the scores, met in
/// order, keep: the first of the best, of the first sixteen and of all.
#[test]
fn the_matched_partitions_are_the_first_of_the_best_scores() {
    let mut random = Random(fresh(47));
    for round in 0..20_000 {
        let present = match round % 4 {
            0 => u16::MAX,
            _ => random.next() as u16 | 3,
        };
        // Three parts of the pixels there are, sometimes a partition's
        // own subsets with a pixel moved.
        let (a, b) = match round % 3 {
            0 => {
                let [one, two] = THIRD_MASKS[(random.next() % 64) as usize];
                (one ^ 1 << (random.next() % 16), two)
            }
            _ => (random.next() as u16, random.next() as u16),
        };
        let parts = [present & !(a | b), present & a & !b, present & b];
        let mut best = (0, 0);
        let mut best_zero = (0, 0);
        for (partition, masks) in THIRD_MASKS.iter().enumerate() {
            let subsets = [
                present & !(masks[0] | masks[1]),
                present & masks[0],
                present & masks[1],
            ];
            let c = |part: usize, subset: usize| (parts[part] & subsets[subset]).count_ones();
            let mut score = 0;
            for [x, y, z] in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                score = score.max(c(0, x) + c(1, y) + c(2, z));
            }
            if partition == 0 || score > best.0 {
                best = (score, partition as u8);
            }
            if partition < 16 {
                best_zero = best;
            }
        }
        assert_eq!(
            stats::matched(parts, present),
            (best_zero.1, best.1),
            "{parts:?} {present:016b}"
        );
    }
}

/// For each partition into three, the pixels of its second subset and of
/// its third.
const THIRD_MASKS: [[u16; 2]; 64] = {
    let mut masks = [[0; 2]; 64];
    let mut partition = 0;
    while partition < 64 {
        let mut pixel = 0;
        while pixel < 16 {
            let subset = bptc::PARTITIONS3[partition][pixel];
            if subset != 0 {
                masks[partition][subset as usize - 1] |= 1 << pixel;
            }
            pixel += 1;
        }
        partition += 1;
    }
    masks
};

/// A partition into two scored alone is scored as it is among others:
/// each choice the shortlist of one gives is in the shortlist of two,
/// predicted to the bit, read of the same parts.
#[test]
fn a_partition_scored_alone_is_scored_as_among_others() {
    let mut random = Random(fresh(53));
    for kind in 0..200 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        let opaque = texels.opaque();
        for weights in [[1u32; 4], [1, 2, 3, 4], [1, 1, 1, 0], [0, 1, 2, 1]] {
            for (one, two) in [
                (Shortlist::Sign(1), Shortlist::Sign(2)),
                (Shortlist::Shape(1), Shortlist::Shape(2)),
                (Shortlist::Proxy(1), Shortlist::Proxy(2)),
            ] {
                let rank = |shortlist| {
                    let tuning = Tuning {
                        shortlist,
                        settle: 0.0,
                        modes: 0b1000_1010,
                        ..Tuning::FAST
                    };
                    let mut list = [Candidate::NONE; MOST];
                    let count = predict::rank_listed(&stats, opaque, &weights, &tuning, &mut list);
                    list[..count].to_vec()
                };
                let (alone, among) = (rank(one), rank(two));
                assert!(!alone.is_empty(), "kind {kind}");
                for candidate in &alone {
                    let other = among
                        .iter()
                        .find(|other| other.choice == candidate.choice)
                        .expect("the partition is among the two");
                    assert_eq!(candidate.predicted.to_bits(), other.predicted.to_bits());
                    assert_eq!(candidate.parts, other.parts, "kind {kind}");
                }
            }
        }
    }
}

/// The eigenvalue held to the trace by a compare is what `min` holds it
/// to, for every trace above nothing, whatever the eigenvalue.
#[test]
fn at_most_the_trace_is_the_least_of_the_two() {
    let mut random = Random(fresh(59));
    let odd = [
        0.0f32,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-45,
        -1e-45,
        f32::MAX,
    ];
    for round in 0..100_000 {
        let trace = match round % 3 {
            0 => f32::from_bits(random.next() >> 2 | 1),
            1 => (random.next() % 1_000_000 + 1) as f32,
            _ => f32::from_bits(1 + round as u32 % 3),
        };
        let l1 = match round % 4 {
            0 => odd[round % odd.len()],
            1 => trace,
            2 => f32::from_bits(random.next()),
            _ => trace * (random.next() % 1000) as f32 / 999.0,
        };
        assert!(trace > 0.0);
        assert_eq!(
            super::model::at_most(l1, trace).to_bits(),
            l1.min(trace).to_bits(),
            "{l1} {trace}"
        );
    }
}

/// Tunings and weights the bound on partitions is held to: the efforts',
/// every partition scored, lists of several lengths, shortlists, the
/// power method for the small planes too, the spans form, which has no
/// bound, and every partition into three; uniform weights, others, and a
/// channel of none.
fn bound_cases() -> (Vec<Tuning>, [[u32; 4]; 6]) {
    let tunings = std::vec![
        Tuning::DEFAULT,
        Tuning {
            settle: 0.0,
            ..Tuning::DEFAULT
        },
        Tuning {
            checked: 2,
            settle: 0.0,
            ..Tuning::DEFAULT
        },
        Tuning {
            checked: 8,
            settle: 0.0,
            modes: 0b1000_1010,
            ..Tuning::DEFAULT
        },
        Tuning {
            shortlist: Shortlist::Proxy(16),
            settle: 0.0,
            ..Tuning::DEFAULT
        },
        Tuning {
            closed: false,
            model_turns: 3,
            settle: 0.0,
            settle_three: 0.0,
            settle_last: 0.0,
            ..Tuning::DEFAULT
        },
        Tuning {
            form: Form::Spans,
            settle: 0.0,
            ..Tuning::DEFAULT
        },
        Tuning {
            split: true,
            settle: 0.0,
            ..Tuning::DEFAULT
        },
        Tuning {
            shortlist: Shortlist::Every,
            settle: 0.0,
            ..Tuning::FAST
        },
        Tuning::FAST,
    ];
    let weights = [
        [1u32; 4],
        [1, 2, 3, 4],
        [3, 1, 1, 1],
        [1, 1, 1, 0],
        [0, 1, 2, 1],
        [2, 2, 2, 2],
    ];
    (tunings, weights)
}

/// How many choices a block whose every choice is predicted as `every`
/// says, the least first, is fitted as under `tuning`, at most: four, or
/// fewer under each of its [`Tuning::narrow`], and no more than are
/// predicted within its [`Tuning::margin`] of the first, or where the block
/// is not `opaque` its [`Tuning::margin_alpha`].
fn fitted(tuning: &Tuning, opaque: bool, every: &[Candidate]) -> usize {
    let best = every[0].predicted;
    let narrowed = match tuning.narrow {
        [_, _, one] if best < one => 1,
        [_, two, _] if best < two => 2,
        [three, _, _] if best < three => 3,
        _ => usize::MAX,
    };
    let margin = tuning.margin_for(opaque);
    if margin <= 0.0 {
        return narrowed;
    }
    let bar = margin * best;
    let within = 1 + every[1..]
        .iter()
        .take_while(|candidate| candidate.predicted <= bar)
        .count();
    narrowed.min(within)
}

/// A block whose best choice is predicted near exact is fitted as fewer
/// choices, as [`Tuning::narrow`] says, the first of the list; one whose
/// later choices are predicted far over its first, as fewer, as
/// [`Tuning::margin`] says; and with nothing to narrow by, as many as the
/// list holds.
#[test]
fn a_block_predicted_near_exact_is_fitted_as_fewer_choices() {
    let mut random = Random(fresh(89));
    let mut narrowed = [0usize; 4];
    for kind in 0..400 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        let opaque = texels.opaque();
        for tuning in [
            Tuning::DEFAULT,
            Tuning {
                narrow: [400.0, 100.0, 25.0],
                ..Tuning::DEFAULT
            },
            Tuning {
                narrow: [0.0; 3],
                margin: 0.0,
                ..Tuning::DEFAULT
            },
            Tuning {
                narrow: [0.0; 3],
                margin: 1.5,
                margin_alpha: 3.0,
                ..Tuning::DEFAULT
            },
        ] {
            let every = predict::rank_in_order(&stats, opaque, &[1; 4], &tuning);
            let every = offered(&tuning, &every, 4);
            let mut list = [Candidate::NONE; 4];
            let count = predict::rank(&stats, opaque, &[1; 4], &tuning, &mut list);
            assert_eq!(
                count,
                every.len().min(4).min(fitted(&tuning, opaque, &every))
            );
            narrowed[count - 1] += 1;
            for (a, b) in list[..count].iter().zip(&every) {
                assert_eq!(a.choice, b.choice);
                assert_eq!(a.predicted.to_bits(), b.predicted.to_bits());
            }
        }
    }
    // Every count is met.
    assert!(narrowed.iter().all(|&count| count > 0), "{narrowed:?}");
}

/// A block with alpha is coded as an encode checking
/// [`Tuning::checked_alpha`] choices codes it, and an opaque block as one
/// checking [`Tuning::checked`].
#[test]
fn a_block_with_alpha_checks_as_many_choices_as_its_own_count() {
    let mut random = Random(fresh(97));
    let mixed = Tuning {
        checked: 2,
        checked_alpha: 4,
        ..Tuning::DEFAULT
    };
    // Copies changed in place: Rust 1.89 fails to compile the same as a
    // closure that builds them.
    let (mut two, mut four) = (mixed, mixed);
    (two.checked, two.checked_alpha) = (2, 0);
    (four.checked, four.checked_alpha) = (4, 0);
    let mut apart = [false; 2];
    for kind in 0..200 {
        let texels = made(kind, &mut random);
        for weights in [[1u32; 4], [2, 3, 1, 4]] {
            let fitted = encode(&texels, &weights, &mixed);
            let own = encode(
                &texels,
                &weights,
                if texels.opaque() { &two } else { &four },
            );
            assert_eq!(fitted.block, own.block, "kind {kind}");
            // Where the counts code a block apart, the right one is taken.
            let other = encode(
                &texels,
                &weights,
                if texels.opaque() { &four } else { &two },
            );
            apart[usize::from(texels.opaque())] |= other.block != fitted.block;
        }
    }
    assert_eq!(apart, [true; 2]);
}

/// A block of two or three colours laid out by a rule, `kind` of ten: halves,
/// quarters, stripes, checks, a corner, a lone pixel, opaque or with alpha.
/// Many partitions of such a block are predicted alike, which is where the
/// order of choices alike shows.
fn alike(kind: u32, random: &mut Random) -> Texels {
    let colors: [[u8; 4]; 3] = core::array::from_fn(|_| {
        let mut color: [u8; 4] = core::array::from_fn(|_| random.next() as u8);
        if kind.is_multiple_of(2) {
            color[3] = 255;
        }
        color
    });
    let mut rgba = [[0u8; 4]; 16];
    for (pixel, texel) in rgba.iter_mut().enumerate() {
        let (x, y) = (pixel % 4, pixel / 4);
        let at = match (kind / 2) % 5 {
            0 => usize::from(y >= 2),
            1 => usize::from(x >= 2) + usize::from(y >= 2),
            2 => x % 2,
            3 => (x + y) % 2,
            _ => usize::from(pixel == 5) + usize::from(pixel == 15),
        };
        *texel = colors[at % 3];
    }
    Texels {
        rgba,
        mask: u16::MAX,
    }
}

/// No partition into two is predicted under the least the bound finds for
/// it, whatever its subsets: a subset at a time, or every partition at
/// once.
#[test]
fn no_partition_is_predicted_under_its_least() {
    let mut random = Random(fresh(67));
    let (tunings, weights) = bound_cases();
    for kind in 0..300 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        let opaque = texels.opaque();
        for tuning in &tunings {
            for weights in &weights {
                let (alone, lanes) = predict::leasts_both(&stats, opaque, weights, tuning);
                let mut every = [Candidate::NONE; MOST];
                let count = predict::rank_listed(&stats, opaque, weights, tuning, &mut every);
                for candidate in &every[..count] {
                    let mode = candidate.choice.mode().number();
                    if ![1, 3, 7].contains(&mode) {
                        continue;
                    }
                    let partition = usize::from(candidate.choice.partition());
                    let predicted = candidate.predicted;
                    assert!(alone[partition] <= predicted, "kind {kind}, {weights:?}");
                    if let Some(lanes) = lanes {
                        assert!(lanes[partition] <= predicted, "kind {kind}, {weights:?}");
                    }
                }
            }
        }
    }
}

/// What a list of `size` is offered of `every`, the whole list in order:
/// all of it, or, where the list is full before the partitions into three
/// and its last choice is predicted under [`Tuning::settle_last`], all but
/// those.
fn offered(tuning: &Tuning, every: &[Candidate], size: usize) -> Vec<Candidate> {
    let three = |candidate: &&Candidate| matches!(candidate.choice.mode().number(), 0 | 2);
    let others: Vec<Candidate> = every.iter().filter(|c| !three(c)).copied().collect();
    if others.len() >= size && others[size - 1].predicted < tuning.settle_last {
        others
    } else {
        every.to_vec()
    }
}

/// A list that passes over the partitions it could not take, and scores
/// some before others, holds the first of the whole list it is
/// [`offered`], every choice offered in the predictor's order and none
/// passed over: the same choices in the same order, predicted to the bit,
/// read of the same parts. Blocks laid out by a rule have many choices
/// predicted alike.
#[test]
fn a_short_list_is_the_head_of_the_whole_list() {
    let mut random = Random(fresh(71));
    let (tunings, weights) = bound_cases();
    let mut spared = 0;
    for kind in 0..340 {
        let texels = if kind < 300 {
            made(kind, &mut random)
        } else {
            alike(kind - 300, &mut random)
        };
        let stats = Stats::of(&texels);
        let opaque = texels.opaque();
        for tuning in &tunings {
            for weights in &weights {
                let every = predict::rank_in_order(&stats, opaque, weights, tuning);
                for size in [1, 2, 4, Tuning::MOST_CHECKED] {
                    let mut short = [Candidate::NONE; Tuning::MOST_CHECKED];
                    let count = predict::rank(&stats, opaque, weights, tuning, &mut short[..size]);
                    let mut whole = [Candidate::NONE; MOST];
                    let all = predict::rank_listed(&stats, opaque, weights, tuning, &mut whole);
                    assert_eq!(all, every.len(), "kind {kind}, {weights:?}");
                    let head = offered(tuning, &every, size);
                    spared += usize::from(head.len() < all);
                    let fitted = if head.is_empty() {
                        0
                    } else {
                        fitted(tuning, opaque, &head)
                    };
                    let most = size.min(head.len());
                    assert_eq!(count, most.min(fitted), "kind {kind}, {weights:?}");
                    for (a, b) in whole[..all].iter().zip(&every) {
                        assert_eq!(a.choice, b.choice, "kind {kind}, {weights:?}");
                        assert_eq!(a.predicted.to_bits(), b.predicted.to_bits());
                        assert_eq!(a.parts, b.parts, "kind {kind}, {weights:?}");
                    }
                    for (a, b) in short[..count].iter().zip(&head) {
                        assert_eq!(a.choice, b.choice, "kind {kind}, {weights:?}, {size}");
                        assert_eq!(a.predicted.to_bits(), b.predicted.to_bits());
                        if size > 1 {
                            assert_eq!(a.parts, b.parts, "kind {kind}, {weights:?}");
                        }
                    }
                }
            }
        }
    }
    assert!(
        spared > 0,
        "some lists are full before partitions into three"
    );
}

/// A list keeps the same choices however they are offered: the least
/// predicted first, and of two alike the one that comes first in the
/// predictor's order, which is the first offered where they are offered in
/// it.
#[test]
fn a_list_offered_out_of_order_keeps_the_choices_in_order() {
    let mut random = Random(fresh(83));
    for round in 0..2_000 {
        let opaque = round % 2 == 0;
        let choices = predict::in_order(opaque);
        // Few values, so that many choices are predicted alike.
        let offers: Vec<(Choice, f32)> = choices
            .iter()
            .map(|&choice| (choice, (random.next() % 6) as f32))
            .collect();
        for size in [1, 2, 4, 8] {
            let in_order = predict::list_of(&offers, size);
            // A stable sort keeps the first offered of two alike first.
            let mut sorted = offers.clone();
            sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
            assert_eq!(in_order, sorted[..size]);
            let mut shuffled = offers.clone();
            for at in (1..shuffled.len()).rev() {
                shuffled.swap(at, random.next() as usize % (at + 1));
            }
            assert_eq!(predict::list_of(&shuffled, size), in_order);
        }
    }
}

/// The second subsets' moments summed four pixels at a time are those
/// summed a pixel at a time.
#[test]
fn every_second_subset_at_once_is_each_alone() {
    let mut random = Random(fresh(73));
    for kind in 0..200 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        let three = stats.seconds::<3>();
        let four = stats.seconds::<4>();
        for (partition, &mask) in SECOND.iter().enumerate() {
            let moments = stats.subset(mask);
            assert_eq!(four.n[partition], moments.n as i32);
            assert_eq!(three.n[partition], moments.n as i32);
            for channel in 0..4 {
                assert_eq!(four.sums[channel][partition], moments.sum[channel] as i32);
            }
            for channel in 0..3 {
                assert_eq!(three.sums[channel][partition], moments.sum[channel] as i32);
            }
            let mut pair = 0;
            for c in 0..4 {
                for d in c..4 {
                    let product = moments.products[PAIR[c][d]] as i32;
                    assert_eq!(four.products[pair][partition], product);
                    pair += 1;
                }
            }
            let mut pair = 0;
            for c in 0..3 {
                for d in c..3 {
                    let product = moments.products[PAIR[c][d]] as i32;
                    assert_eq!(three.products[pair][partition], product);
                    pair += 1;
                }
            }
        }
    }
}

/// A subset's moments are the same made from the planes as from the
/// pixels' packed terms, which are made once every partition's subsets
/// have been summed at once; and a pixel the image lacks is nothing in the
/// planes and in every sum, whatever the texels hold there.
#[test]
fn a_subsets_moments_are_alike_by_planes_and_by_terms() {
    let mut random = Random(fresh(83));
    for kind in 0..200 {
        let mut texels = made(kind, &mut random);
        // What the texels hold where the image has no pixel is not read.
        let mask = texels.mask;
        for (pixel, texel) in texels.rgba.iter_mut().enumerate() {
            if mask >> pixel & 1 == 0 {
                *texel = core::array::from_fn(|_| random.next() as u8);
            }
        }
        let planes = Stats::of(&texels);
        let terms = Stats::of(&texels);
        let _ = terms.seconds::<4>();
        for plane in &planes.x {
            for (pixel, &value) in plane.iter().enumerate() {
                assert!(texels.has(pixel) || value == 0);
            }
        }
        for round in 0..64 {
            let mask = match round {
                0 => u16::MAX,
                1 => 0,
                _ => random.next() as u16,
            };
            assert_eq!(planes.subset(mask), terms.subset(mask), "{mask:016b}");
        }
        assert_eq!(planes.whole, planes.subset(u16::MAX));
    }
}

/// The root from above is never under the square root of a normal number,
/// and within a part in two hundred of it.
#[test]
fn the_root_from_above_is_over_the_root_and_near_it() {
    let mut random = Random(fresh(79));
    for round in 0..200_000u32 {
        let x = match round % 4 {
            0 => f32::from_bits(0x0080_0000 + random.next() % 0x7F00_0000),
            1 => (random.next() % 100_000 + 1) as f32,
            2 => f32::from_bits(0x3F80_0000 + round),
            _ => f32::from_bits(0x0080_0000 + round),
        };
        assert!(x.is_normal());
        let above = super::model::root_above(x);
        let root = f64::from(x).sqrt();
        assert!(f64::from(above) >= root, "{x}");
        assert!(f64::from(above) <= root * 1.005, "{x}");
    }
    assert_eq!(super::model::root_above(0.0).to_bits(), 0);
}

/// Partitions into two scored at once, from every second subset's moments
/// summed together, are what the general way makes of them, a batch of
/// four outlined from each subset's moments: the same choices in the same
/// order, predicted to the bit, read of the same parts; under every tuning
/// and weights the bound is held to, and on blocks laid out by a rule.
#[test]
fn partitions_scored_at_once_are_scored_as_the_general_way_scores_them() {
    let mut random = Random(fresh(97));
    let (tunings, weights) = bound_cases();
    let mut compared = 0;
    for kind in 0..240 {
        let texels = if kind < 200 {
            made(kind, &mut random)
        } else {
            alike(kind - 200, &mut random)
        };
        let stats = Stats::of(&texels);
        let opaque = texels.opaque();
        for tuning in &tunings {
            for weights in &weights {
                let [general, at_once] = predict::partitions_both(&stats, opaque, weights, tuning);
                if at_once.is_empty() {
                    continue;
                }
                compared += 1;
                assert_eq!(general.len(), at_once.len(), "kind {kind}, {weights:?}");
                for (a, b) in general.iter().zip(&at_once) {
                    assert_eq!(a.choice, b.choice, "kind {kind}, {weights:?}");
                    assert_eq!(
                        a.predicted.to_bits(),
                        b.predicted.to_bits(),
                        "kind {kind}, {weights:?}, {:?}",
                        a.choice
                    );
                    assert_eq!(a.parts, b.parts, "kind {kind}, {weights:?}");
                }
            }
        }
    }
    assert!(compared > 1_000, "{compared}");
}

/// A choice's planes fitted in any order make the same block where the
/// choice is fitted whole, and give it up where its error reaches the
/// bound, in any order: under each bound from nothing to past the whole
/// error, each order of the planes the choice has gives a block of error
/// at or over the bound exactly where the whole fit's error is, and the
/// whole fit's block where it is under.
#[test]
fn a_choices_planes_in_any_order_are_kept_or_given_up_alike() {
    let mut random = Random(fresh(101));
    let orders: [[u8; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut given_up = 0;
    for kind in 0..60 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        for weights in [[1u32; 4], [3, 4, 2, 1]] {
            for choice in choices() {
                let whole = fit(&texels, &stats, choice, &weights, &Tuning::DEFAULT);
                let m = choice.mode().info();
                let planes = usize::from(m.subsets) * if m.index_bits2 == 0 { 1 } else { 2 };
                for bound in [0, 1, whole.error / 2, whole.error, whole.error + 1] {
                    for order in orders {
                        // Only the orders of the planes there are.
                        if order[..planes]
                            .iter()
                            .any(|&plane| usize::from(plane) >= planes)
                        {
                            continue;
                        }
                        let fitted = super::fit_under(
                            &texels,
                            &stats,
                            choice,
                            &Weigh::weights(weights),
                            &Tuning::DEFAULT,
                            bound,
                            &predict::Axes::NONE,
                            order,
                        );
                        if whole.error < bound {
                            assert_eq!(fitted.block, whole.block, "{choice:?} {order:?}");
                            assert_eq!(fitted.error, whole.error, "{choice:?} {order:?}");
                        } else {
                            assert!(fitted.error >= bound, "{choice:?} {order:?} {bound}");
                            given_up += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(given_up > 1_000, "{given_up}");
}

/// The order a later choice's planes are fitted in is a permutation of
/// its planes, for every choice, block and weights; a partition's subsets
/// go by their count of pixels, the greatest first.
#[test]
fn a_later_choices_order_is_of_its_planes() {
    let mut random = Random(fresh(103));
    for kind in 0..60 {
        let texels = made(kind, &mut random);
        let stats = Stats::of(&texels);
        for weights in [[1u32; 4], [3, 4, 2, 1], [1, 1, 1, 0]] {
            for choice in Choice::all() {
                let m = choice.mode().info();
                let planes = usize::from(m.subsets) * if m.index_bits2 == 0 { 1 } else { 2 };
                let order = super::order(choice, &stats, &weights);
                let mut seen = [false; 3];
                for &plane in &order[..planes] {
                    let plane = usize::from(plane);
                    assert!(plane < planes, "{choice:?} {order:?}");
                    assert!(!seen[plane], "{choice:?} {order:?}");
                    seen[plane] = true;
                }
                if m.subsets > 1 {
                    let of = bptc::partition(m.subsets, choice.partition());
                    let size = |subset: u8| of.iter().map(|&at| u8::from(at == subset)).sum::<u8>();
                    for pair in order[..planes].windows(2) {
                        assert!(size(pair[0]) >= size(pair[1]), "{choice:?} {order:?}");
                    }
                }
            }
        }
    }
}

/// A block weighed with alpha counting more ([`Tuning::alpha_weight`]),
/// and fitted with alpha's ends unpinned past a margin
/// ([`Tuning::pin_margin`]), reports the error the metric gives what it
/// decodes to, and an encode's own choice makes it again.
#[test]
fn a_block_weighed_otherwise_reports_the_metrics_error() {
    let mut random = Random(fresh(107));
    for (alpha_weight, pin_margin) in [(2, 0), (3, 1), (1, 2)] {
        for tuning in [Tuning::FAST, Tuning::DEFAULT] {
            let tuning = Tuning {
                alpha_weight,
                pin_margin,
                ..tuning
            };
            for kind in 0..60 {
                let texels = made(kind, &mut random);
                for weights in [[1u32; 4], [3, 4, 2, 1]] {
                    let fitted = encode(&texels, &weights, &tuning);
                    let bytes = fitted.block.bytes();
                    let decoded = crate::bc7::reference::texels(&bytes);
                    assert_eq!(texels.error(&decoded, &weights), fitted.error, "{kind}");
                    // A block of one colour, or of one channel, is coded by
                    // a rule, not chosen.
                    if texels.solid().is_some() || Grey::of(&texels).is_some() {
                        continue;
                    }
                    let choice = Choice::of(&fitted.block).expect("a choice");
                    let stats = Stats::of(&texels);
                    let again = super::fit_chosen_by(
                        &texels,
                        &stats,
                        choice,
                        &Weigh::weights(weights),
                        &tuning,
                    );
                    assert_eq!(again.block, fitted.block, "{kind} made again");
                    assert_eq!(again.error, fitted.error, "{kind} made again");
                }
            }
        }
    }
}
