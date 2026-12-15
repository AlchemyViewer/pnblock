//! The cluster fit against brute force where brute force can be afforded:
//! every assignment of indices, every assignment the order allows, and
//! every pair of endpoints of a plane of one channel.

use std::format;
use std::vec::Vec;

use proptest::prelude::*;

use super::super::cuts;
use super::*;

/// The shapes of plane with two-bit indices the modes have: channels,
/// stored bits, P-bits, whether those are held at 1.
const SHAPES: [(usize, u8, PBits, bool); 8] = [
    // Mode 2 and mode 3.
    (3, 5, PBits::None, false),
    (3, 7, PBits::Endpoint, false),
    // Mode 4's colours and its lone channel.
    (3, 5, PBits::None, false),
    (1, 6, PBits::None, false),
    // Mode 5's colours and its lone channel.
    (3, 7, PBits::None, false),
    (1, 8, PBits::None, false),
    // Mode 7, and with an opaque block's alpha held.
    (4, 5, PBits::Endpoint, false),
    (3, 5, PBits::Endpoint, true),
];

/// Mode 4's lone channel with two-bit indices.
const LONE_4: usize = 3;
/// Mode 5's lone channel.
const LONE_5: usize = 5;

const ALL: How = How {
    kept: MOST_KEPT,
    turns: 2,
    refine: false,
    ranked: [0; 4],
    settings: 0,
    runs: false,
    polish: Polish::None,
};

/// One cut fitted, the best of sixteen by their rounded endpoints.
const ONE: How = How {
    kept: 1,
    ranked: [MOST_KEPT as u8; 4],
    ..ALL
};

fn plane(shape: usize, x: &[[u8; 4]], weight: [u32; 4]) -> Plane {
    let (channels, bits, p, p_one) = SHAPES[shape];
    let mut plane = Plane {
        n: x.len(),
        x: [[0; 4]; 16],
        channels,
        weight,
        bits,
        p,
        p_one,
        index_bits: 2,
        keep: super::super::Keep::NONE,
    };
    for (to, from) in plane.x.iter_mut().zip(x) {
        // A channel the plane lacks is never read: leave it 0.
        to[..channels].copy_from_slice(&from[..channels]);
    }
    plane
}

/// SplitMix64: the same numbers on any machine.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, most: u64) -> u64 {
        self.next() % most
    }
}

/// `count` pixels of one of three kinds, by `kind`: noise over a span, a
/// ramp between two colours with a little noise, or two colours with a
/// little noise, which is where a cut does what spreading the indices
/// over a span cannot.
fn pixels(random: &mut Random, kind: u64, count: usize) -> Vec<[u8; 4]> {
    let ends: [[i32; 4]; 2] =
        core::array::from_fn(|_| core::array::from_fn(|_| random.below(256) as i32));
    let span = 1 + random.below(64) as i32;
    (0..count)
        .map(|at| {
            let r = random.next();
            core::array::from_fn(|c| {
                let noise = ((r >> (8 * c)) & 7) as i32 - 3;
                let value = match kind % 3 {
                    0 => ends[0][c] + ((r >> (8 * c)) % span as u64) as i32,
                    1 => {
                        let w = 64 * at as i32 / count as i32;
                        ((64 - w) * ends[0][c] + w * ends[1][c]) / 64 + noise
                    }
                    _ => ends[usize::from(r >> 40 & 1 != 0)][c] + noise,
                };
                value.clamp(0, 255) as u8
            })
        })
        .collect()
}

/// The squared error, each channel's by its weight, left by the line of
/// least squares through each channel's values against the weights of
/// `indices`: the error of those indices with endpoints unrounded.
fn unrounded(plane: &Plane, indices: &[u8]) -> f64 {
    let weights = tables::weights(2);
    let n = plane.n as f64;
    let w: Vec<f64> = indices
        .iter()
        .map(|&index| f64::from(weights[usize::from(index)]))
        .collect();
    let w_mean = w.iter().sum::<f64>() / n;
    let w_spread: f64 = w.iter().map(|w| (w - w_mean).powi(2)).sum();
    let mut error = 0.0;
    for c in 0..plane.channels {
        let x: Vec<f64> = plane.x[..plane.n].iter().map(|x| f64::from(x[c])).collect();
        let x_mean = x.iter().sum::<f64>() / n;
        let x_spread: f64 = x.iter().map(|x| (x - x_mean).powi(2)).sum();
        let both: f64 = w
            .iter()
            .zip(&x)
            .map(|(w, x)| (w - w_mean) * (x - x_mean))
            .sum();
        let left = if w_spread == 0.0 {
            x_spread
        } else {
            x_spread - both * both / w_spread
        };
        error += f64::from(plane.weight[c]) * left;
    }
    error
}

/// The unrounded error the scan's score stands for.
fn of_score(plane: &Plane, score: f32) -> f64 {
    let centred = plane.centred();
    let mut squares = 0.0;
    for c in 0..plane.channels {
        let sum: f64 = centred[..plane.n]
            .iter()
            .map(|x| f64::from(x[c]).powi(2))
            .sum();
        squares += f64::from(plane.weight[c]) * sum;
    }
    let n = plane.n as f64;
    (squares - n * f64::from(score)) / (n * n)
}

/// The indices of a cut of `n` sorted pixels.
fn indices_of(cut: [u8; 3], n: usize) -> [u8; 16] {
    let mut indices = [0; 16];
    for (pixel, index) in indices[..n].iter_mut().enumerate() {
        *index = cut.iter().filter(|&&end| usize::from(end) <= pixel).count() as u8;
    }
    indices
}

/// Every assignment of indices to `n` pixels, each in turn.
fn every_assignment(n: usize, mut each: impl FnMut(&[u8; 16])) {
    let mut indices = [0u8; 16];
    loop {
        each(&indices);
        let Some(at) = (0..n).find(|&at| indices[at] < 3) else {
            return;
        };
        indices[..at].fill(0);
        indices[at] += 1;
    }
}

/// How near two errors are to count as alike, for floating point.
fn alike(a: f64, b: f64, scale: f64) -> bool {
    (a - b).abs() <= 1e-4 * scale + 1e-3
}

/// The weighted sum of squares about the mean: the scale errors are
/// judged on.
fn spread_of(plane: &Plane) -> f64 {
    unrounded(plane, &[0; 16][..plane.n])
}

/// The squared error of `plane` with the endpoints `ends` and each pixel
/// at `indices`, by the decoder's own formula.
fn decoded(plane: &Plane, ends: &Ends, indices: &[u8]) -> u64 {
    let weights = tables::weights(2);
    let mut error = 0;
    for (x, &index) in plane.x[..plane.n].iter().zip(indices) {
        let w = u32::from(weights[usize::from(index)]);
        for c in 0..plane.channels {
            let low = u32::from(plane.widen(ends.stored[0][c], ends.p[0]));
            let high = u32::from(plane.widen(ends.stored[1][c], ends.p[1]));
            let value = ((64 - w) * low + w * high + 32) >> 6;
            let difference = u64::from(value.abs_diff(u32::from(x[c])));
            error += u64::from(plane.weight[c]) * difference * difference;
        }
    }
    error
}

fn polishes() -> impl Strategy<Value = Polish> {
    prop_oneof![
        Just(Polish::None),
        (1..=4u8).prop_map(Polish::Rounding),
        (1..=4u8).prop_map(Polish::RoundingAndBits),
        Just(Polish::Walk),
        (1..=3u8).prop_map(Polish::Channels),
        Just(Polish::Reference),
    ]
}

fn planes() -> impl Strategy<Value = Plane> {
    let weight = prop_oneof![
        3 => Just([1u32; 4]),
        1 => prop::array::uniform4(0..4u32),
        1 => any::<[u16; 4]>().prop_map(|w| w.map(u32::from)),
    ];
    (0..SHAPES.len(), any::<u64>(), 1..=16usize, weight).prop_map(|(shape, seed, n, weight)| {
        let mut random = Random(seed);
        let kind = random.next();
        plane(shape, &pixels(&mut random, kind, n), weight)
    })
}

#[test]
fn the_cuts_kept_are_ordered_and_ties_keep_the_first() {
    let mut best = Best::new(3);
    for (score, at) in [(1.0, 0), (2.0, 1), (2.0, 2), (0.5, 3), (2.0, 3), (3.0, 4)] {
        best.offer(score, [at, 0, 0]);
    }
    let kept: Vec<(f32, u8)> = best
        .kept()
        .iter()
        .map(|scored| (scored.score, scored.cut[0]))
        .collect();
    assert_eq!(kept, [(3.0, 4), (2.0, 1), (2.0, 2)]);
}

#[test]
fn every_cut_is_scored_once() {
    // Few enough pixels that every cut is kept.
    for n in 1..=2 {
        let x: Vec<[u8; 4]> = (0..n).map(|at| [40 * at as u8 + 7, 3, 90, 0]).collect();
        let mut plane = plane(1, &x, [1; 4]);
        plane.order(4);
        let mut best = Best::new(MOST_KEPT);
        plane.scan(&EVERY_PLACE, plane.n, &mut best);
        assert_eq!(best.count as u64, cuts(n, 4));
        let mut seen: Vec<[u8; 3]> = best.kept().iter().map(|scored| scored.cut).collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), best.count);
    }
    assert_eq!(cuts(16, 4), 969);
}

proptest! {
    #[test]
    fn a_score_is_the_error_of_its_cut_unrounded_and_the_best_is_the_least(
        plane in planes().prop_filter("few pixels", |plane| plane.n <= 8)
    ) {
        let mut sorted = plane;
        sorted.order(4);
        let mut best = Best::new(MOST_KEPT);
        sorted.scan(&EVERY_PLACE, sorted.n, &mut best);
        let scale = spread_of(&sorted);
        for scored in best.kept() {
            let direct = unrounded(&sorted, &indices_of(scored.cut, sorted.n)[..sorted.n]);
            let scored_error = of_score(&sorted, scored.score);
            prop_assert!(alike(direct, scored_error, scale), "{direct} against {scored_error}");
        }
        // Every assignment that never falls along the sorted pixels: the
        // best scored is the least of them.
        let mut least = f64::INFINITY;
        every_assignment(sorted.n, |indices| {
            if indices[..sorted.n].windows(2).all(|pair| pair[0] <= pair[1]) {
                least = least.min(unrounded(&sorted, &indices[..sorted.n]));
            }
        });
        let first = unrounded(&sorted, &indices_of(best.kept()[0].cut, sorted.n)[..sorted.n]);
        prop_assert!(alike(first, least, scale), "{first} against {least}");
    }

    #[test]
    fn a_fit_is_valid_and_the_same_every_time(
        plane in planes(),
        kept in 1..=MOST_KEPT,
        refine in any::<bool>(),
        ranked in prop_oneof![Just(0), 1..=MOST_KEPT as u8],
        settings in 0..=4u8,
        runs in any::<bool>(),
        polish in polishes(),
    ) {
        let how = How { kept, turns: 2, refine, ranked: [ranked; 4], settings, runs, polish };
        let fit = plane.cluster(&how);
        prop_assert!(plane.settings().contains(&fit.ends.p));
        for end in fit.ends.stored {
            for (c, stored) in end.into_iter().enumerate() {
                let most = if c < plane.channels { plane.most() } else { 0 };
                prop_assert!(stored <= most);
            }
        }
        // The error is the decoder's, and no pixel has a better index.
        prop_assert_eq!(fit.error, decoded(&plane, &fit.ends, &fit.indices));
        for pixel in 0..plane.n {
            prop_assert_eq!(plane.nearest(&fit.ends, plane.x[pixel]), fit.indices[pixel]);
        }
        prop_assert!(fit.indices[plane.n..].iter().all(|&index| index == 0));
        let again = plane.cluster(&how);
        prop_assert_eq!((again.ends, again.indices, again.error), (fit.ends, fit.indices, fit.error));
        // Keeping more cuts never does worse, refining never, and
        // searching never.
        let plain = How { refine: false, polish: Polish::None, ..how };
        let more = How { kept: MOST_KEPT, ..plain };
        prop_assert!(plane.cluster(&more).error <= plane.cluster(&plain).error);
        let refined = How { refine: true, ..plain };
        prop_assert!(plane.cluster(&refined).error <= plane.cluster(&plain).error);
        let unsearched = How { polish: Polish::None, ..how };
        prop_assert!(fit.error <= plane.cluster(&unsearched).error);
    }
}

#[test]
fn along_one_channel_the_order_reaches_the_best_of_every_assignment() {
    // In one channel, the indices that decode nearest any endpoints never
    // fall along the values (or never rise, which is the same with the
    // ends changed over), so the least-squares line of the best cut is the
    // best of every assignment.
    let mut random = Random(11);
    for n in 1..=7 {
        for round in 0..24 {
            let x = pixels(&mut random, round, n);
            let shape = if round % 2 == 0 { LONE_4 } else { LONE_5 };
            let mut sorted = plane(shape, &x, [1; 4]);
            sorted.order(4);
            let mut best = Best::new(1);
            sorted.scan(&EVERY_PLACE, n, &mut best);
            let found = unrounded(&sorted, &indices_of(best.kept()[0].cut, n)[..n]);
            let mut least = f64::INFINITY;
            every_assignment(n, |indices| {
                least = least.min(unrounded(&sorted, &indices[..n]));
            });
            assert!(
                alike(found, least, spread_of(&sorted)),
                "{n} pixels: {found} against {least}"
            );
        }
    }
}

/// The fit by brute force over every assignment of indices: each solved
/// for its least-squares endpoints, quantised under each setting of the
/// P-bits, and each pixel then at its nearest index.
fn every_assignment_fitted(plane: &Plane) -> u64 {
    let mut least = u64::MAX;
    every_assignment(plane.n, |indices| {
        least = least.min(plane.solve(indices).error);
    });
    least
}

/// Over `rounds` made-up planes of each shape and of 2 to `most` pixels:
/// the summed error of the cluster fit kept as `how`, of the reference
/// fit, and of the best of every assignment, and how often each of the
/// first two is at that least or under it.
fn against_every_assignment(
    rounds: u64,
    most: usize,
    how: &How,
) -> [(u64, u64, u64, usize, usize); 8] {
    let mut random = Random(5);
    core::array::from_fn(|shape| {
        let mut figures = (0, 0, 0, 0, 0);
        for round in 0..rounds {
            let n = 2 + (round as usize) % (most - 1);
            let plane = plane(shape, &pixels(&mut random, round, n), [1; 4]);
            let cluster = plane.cluster(how).error;
            let reference = plane.fit().error;
            let least = every_assignment_fitted(&plane);
            figures.0 += cluster;
            figures.1 += reference;
            figures.2 += least;
            figures.3 += usize::from(cluster <= least);
            figures.4 += usize::from(reference <= least);
        }
        figures
    })
}

#[test]
fn small_subsets_are_fitted_nearly_as_well_as_every_assignment_fits_them() {
    // Up to five pixels: 1,024 assignments a plane. Endpoints quantised,
    // the best assignment by its unrounded error need not be the best, and
    // the reference fit, which searches the stored values, can beat any
    // assignment's own endpoints. Measured when this was written: within
    // 2.3% of the least in sum for every shape, and at it in 32 to 47 of
    // 48 planes.
    for (shape, (cluster, reference, least, at_least, _)) in against_every_assignment(48, 5, &ONE)
        .into_iter()
        .enumerate()
    {
        let found = format!(
            "shape {shape}: {cluster} against {least} (reference {reference}), the least in {at_least}"
        );
        assert!(100 * cluster <= 103 * least, "{found}");
        assert!(at_least >= 32, "{found}");
    }
}

#[test]
#[ignore = "minutes unoptimised: run it in release"]
fn small_subsets_against_every_assignment_at_length() {
    for (kept, ranked) in [(1, 0), (4, 0), (16, 0), (1, 16), (2, 16)] {
        let how = How {
            kept,
            ranked: [ranked; 4],
            ..ALL
        };
        for (shape, figures) in against_every_assignment(400, 6, &how)
            .into_iter()
            .enumerate()
        {
            std::println!(
                "kept {kept}, ranked {ranked}, shape {shape}: cluster, reference, least, cluster at least, reference at least: {figures:?}"
            );
        }
    }
}

/// The least error any endpoints give a plane of one channel, by trying
/// every pair of stored values.
fn least_of_all(plane: &Plane) -> u64 {
    let mut least = u64::MAX;
    for low in 0..=plane.most() {
        for high in low..=plane.most() {
            let ends = Ends {
                stored: [[low, 0, 0, 0], [high, 0, 0, 0]],
                p: [0, 0],
            };
            least = least.min(plane.assign(&ends).error);
        }
    }
    least
}

/// The summed error of `planes` made-up planes of one channel and of
/// `shape` as the cluster fit keeps `how`, the least any endpoints give
/// them, and how many are fitted to that least.
fn fitted_against_the_least(shape: usize, planes: u64, how: &How) -> (u64, u64, usize) {
    let mut random = Random(7 + shape as u64);
    let (mut fitted, mut least, mut same) = (0, 0, 0);
    for round in 0..planes {
        let n = 1 + random.below(16) as usize;
        let plane = plane(shape, &pixels(&mut random, round, n), [1; 4]);
        let fit = plane.cluster(how);
        let best = least_of_all(&plane);
        assert!(fit.error >= best, "better than every pair of endpoints");
        fitted += fit.error;
        least += best;
        same += usize::from(fit.error == best);
    }
    (fitted, least, same)
}

#[test]
fn a_plane_of_one_channel_is_fitted_nearly_as_well_as_any_endpoints_can_fit_it() {
    // Mode 4's lone channel with two-bit indices: 2,080 pairs of endpoints
    // a plane.
    // Measured when this was written: 5,989 against 5,953, the least in
    // 37 of 40.
    let (fitted, least, same) = fitted_against_the_least(LONE_4, 40, &ONE);
    let found = format!("{fitted} against {least}, the least in {same}");
    assert!(1000 * fitted <= 1015 * least, "{found}");
    assert!(same >= 36, "{found}");
}

#[test]
#[ignore = "a minute unoptimised: run it in release"]
fn a_plane_of_one_channel_against_any_endpoints_at_length() {
    // Mode 4's lone channel and mode 5's, which has 32,896 pairs of
    // endpoints a plane.
    for (kept, ranked) in [(1, 0), (4, 0), (16, 0), (1, 16), (2, 16)] {
        for refine in [false, true] {
            let how = How {
                kept,
                refine,
                ranked: [ranked; 4],
                ..ALL
            };
            for shape in [LONE_4, LONE_5] {
                let figures = fitted_against_the_least(shape, 400, &how);
                std::println!(
                    "kept {kept}, ranked {ranked}, refine {refine}, shape {shape}: fitted, least, at least: {figures:?}"
                );
            }
        }
    }
}

#[test]
fn a_flat_plane_is_solved_outright() {
    let x = [[200, 13, 77, 255]; 6];
    for shape in 0..SHAPES.len() {
        let plane = plane(shape, &x, [1; 4]);
        let fit = plane.cluster(&ALL);
        assert_eq!(fit.error, plane.flat().expect("one value").error);
    }
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "a plane that keeps no extremes")]
fn a_plane_that_keeps_extremes_is_refused() {
    // Mode 7's plane, its alpha at 0 and 255.
    let x = [[200, 13, 77, 255], [10, 90, 40, 0], [60, 60, 60, 128]];
    let mut plane = plane(4, &x, [1; 4]);
    plane.keep = super::super::Keep::of(&plane.x[..plane.n], 3);
    plane.cluster(&ALL);
}

/// Planes of every shape, of 1 to 16 pixels, of every kind of pixels, under
/// several weights, none at all among them, which scores every cut alike.
fn every_kind_of_plane() -> Vec<Plane> {
    let mut random = Random(23);
    let mut planes = Vec::new();
    for shape in 0..SHAPES.len() {
        for n in 1..=16 {
            for kind in 0..3 {
                for weight in [
                    [1; 4],
                    [3, 5, 1, 0],
                    [0, 1, 1, 7],
                    [200, 30, 20, 6],
                    [65_535; 4],
                    [0; 4],
                ] {
                    planes.push(plane(shape, &pixels(&mut random, kind, n), weight));
                }
            }
        }
    }
    planes
}

/// The lanes sort, keep the cuts one cut at a time keeps, with their scores
/// to the bit, rank them again and fit the same, at every instruction set
/// the machine has, the scalar fallback included: on a thread of a large
/// stack, since the fallback's lanes, unoptimised, take more than a test
/// thread has.
#[test]
fn every_level_sorts_scans_ranks_and_fits_as_one_cut_at_a_time() {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(every_level_alike)
        .expect("a thread")
        .join()
        .expect("no panic");
}

fn every_level_alike() {
    let hows = [
        How { kept: 1, ..ONE },
        How { kept: 2, ..ONE },
        How {
            kept: 4,
            ranked: [0; 4],
            ..ALL
        },
        ALL,
        How {
            settings: 1,
            runs: true,
            ..ONE
        },
        How {
            ranked: [16, 8, 4, 2],
            settings: 2,
            polish: Polish::Walk,
            ..ONE
        },
        How {
            runs: true,
            polish: Polish::Rounding(2),
            ..ONE
        },
        How {
            polish: Polish::RoundingAndBits(3),
            ..ONE
        },
    ];
    for plane in every_kind_of_plane() {
        let mut sorted = plane;
        let order = sorted.order(2);
        for level in crate::level::every_level() {
            let mut at = plane;
            assert_eq!(lanes::order_at(level, &mut at, 2), order, "{level:?}");
            assert_eq!(at.x, sorted.x, "{level:?}");
        }
        for level in crate::level::every_level() {
            for ends in [sorted.first(&[0; 15]).ends, sorted.fit().ends] {
                let expected = sorted.assign_two(&ends);
                let found = lanes::assign_at(level, &sorted, &ends);
                assert_eq!(
                    (found.indices, found.error),
                    (expected.indices, expected.error),
                    "{level:?}"
                );
            }
        }
        for runs in [false, true] {
            let (stops, count) = sorted.stops(runs);
            for most in [1, 4, MOST_KEPT] {
                let mut one_at_a_time = Best::new(most);
                sorted.scan(&stops, count, &mut one_at_a_time);
                let expected: Vec<(u32, [u8; 3])> = one_at_a_time
                    .kept()
                    .iter()
                    .map(|scored| (scored.score.to_bits(), scored.cut))
                    .collect();
                for level in crate::level::every_level() {
                    let best = lanes::best_at(level, &sorted, &stops, count, most);
                    let found: Vec<(u32, [u8; 3])> = best
                        .kept()
                        .iter()
                        .map(|scored| (scored.score.to_bits(), scored.cut))
                        .collect();
                    assert_eq!(
                        found, expected,
                        "{level:?}, {most} kept, runs {runs}, {} pixels",
                        plane.n
                    );
                }
                if most == MOST_KEPT {
                    for kept in [1, 3, MOST_KEPT] {
                        let mut expected = [[0; 3]; MOST_KEPT];
                        let count = sorted.rerank(one_at_a_time.kept(), kept, &mut expected);
                        for level in crate::level::every_level() {
                            let mut found = [[0; 3]; MOST_KEPT];
                            let found_count = lanes::rerank_at(
                                level,
                                &sorted,
                                one_at_a_time.kept(),
                                kept,
                                &mut found,
                            );
                            assert_eq!(
                                found[..found_count],
                                expected[..count],
                                "{level:?}, {kept} kept of those ranked again"
                            );
                        }
                    }
                }
            }
        }
        for how in &hows {
            let fit = plane.cluster(how);
            for level in crate::level::every_level() {
                let at = plane.cluster_at(level, how);
                assert_eq!(
                    (at.ends, at.indices, at.error),
                    (fit.ends, fit.indices, fit.error),
                    "{level:?}, {how:?}"
                );
            }
        }
    }
}

/// Each stored value the table gives under a target is the one the search
/// finds, for every shape, target and P-bit.
#[test]
fn the_tables_give_what_the_search_finds() {
    for shape in 0..SHAPES.len() {
        let plane = plane(shape, &[[0; 4]], [1; 4]);
        for p in 0..2 {
            for stored in 0..=plane.most() {
                assert_eq!(
                    plane.widened(stored, p),
                    i64::from(plane.widen(stored, p)),
                    "shape {shape}"
                );
            }
            for target in 0..=255 {
                assert_eq!(
                    plane.under_target(target, p),
                    plane.under(target, p),
                    "shape {shape}, P-bit {p}, target {target}"
                );
            }
        }
    }
}

proptest! {
    /// A cut is fitted as the reference fit fits it.
    #[test]
    fn a_cut_is_fitted_as_the_reference_fit_fits_it(
        plane in planes(),
        places in any::<[u8; 3]>(),
    ) {
        let mut cut = places.map(|place| place % (plane.n as u8 + 1));
        cut.sort_unstable();
        let mut first = [0; 15];
        first[..3].copy_from_slice(&cut);
        let expected = plane.first(&first);
        let found = plane.fit_cut(&plane.prefix(), cut, 0, Plane::assign_two);
        prop_assert_eq!(
            (found.ends, found.indices, found.error),
            (expected.ends, expected.indices, expected.error)
        );
        // Under fewer settings of the P-bits, never better.
        for settings in 1..=4 {
            prop_assert!(plane.fit_cut(&plane.prefix(), cut, settings, Plane::assign_two).error >= found.error);
        }
    }
}

/// The shapes of plane with three-bit indices: modes 0 and 1, and mode 4's
/// colours and lone channel.
const THREE_BIT: [(usize, u8, PBits); 4] = [
    (3, 4, PBits::Endpoint),
    (3, 6, PBits::Subset),
    (3, 5, PBits::None),
    (1, 6, PBits::None),
];

proptest! {
    /// A search of the stored values never makes a fit worse, and leaves
    /// each pixel at its nearest index with the error the decoder makes,
    /// with indices of two bits or three.
    #[test]
    fn a_search_never_makes_a_fit_worse(
        plane in planes(),
        three in prop::option::of(0..THREE_BIT.len()),
        stored in any::<[[u8; 4]; 2]>(),
        p in any::<[bool; 2]>(),
        polish in polishes(),
    ) {
        let mut plane = plane;
        if let Some(shape) = three {
            (plane.channels, plane.bits, plane.p) = THREE_BIT[shape];
            plane.index_bits = 3;
            plane.p_one = false;
        }
        let setting = plane.settings()[usize::from(p[0]) % plane.settings().len()];
        let mut ends = Ends { stored: [[0; 4]; 2], p: setting };
        for (end, stored) in ends.stored.iter_mut().zip(stored) {
            for channel in 0..plane.channels {
                end[channel] = (u16::from(stored[channel]) % (u16::from(plane.most()) + 1)) as u8;
            }
        }
        let start = plane.assign(&ends);
        let fit = plane.polish(start, polish);
        prop_assert!(fit.error <= start.error);
        prop_assert_eq!(fit.error, plane.assign(&fit.ends).error);
        prop_assert_eq!(fit.indices, plane.assign(&fit.ends).indices);
    }
}
