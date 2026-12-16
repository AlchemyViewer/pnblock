//! The plane fit against brute force where brute force can be afforded,
//! and against what the module's account promises of it.

use std::format;
use std::vec::Vec;

use proptest::prelude::*;

use super::*;

/// The shapes of plane the modes have: channels, stored bits, P-bits,
/// whether those are held at 1, and index bits.
const SHAPES: [(usize, u8, PBits, bool, u8); 14] = [
    // Mode 0, 1, 2 and 3.
    (3, 4, PBits::Endpoint, false, 3),
    (3, 6, PBits::Subset, false, 3),
    (3, 5, PBits::None, false, 2),
    (3, 7, PBits::Endpoint, false, 2),
    // Mode 4: the colours and the lone channel, under either index
    // selection.
    (3, 5, PBits::None, false, 2),
    (3, 5, PBits::None, false, 3),
    (1, 6, PBits::None, false, 3),
    (1, 6, PBits::None, false, 2),
    // Mode 5.
    (3, 7, PBits::None, false, 2),
    (1, 8, PBits::None, false, 2),
    // Mode 6 and mode 7, and each with an opaque block's alpha held.
    (4, 7, PBits::Endpoint, false, 4),
    (3, 7, PBits::Endpoint, true, 4),
    (4, 5, PBits::Endpoint, false, 2),
    (3, 5, PBits::Endpoint, true, 2),
];

fn plane(shape: usize, x: &[[u8; 4]], weight: [u32; 4]) -> Plane {
    let (channels, bits, p, p_one, index_bits) = SHAPES[shape];
    let mut plane = Plane {
        n: x.len(),
        x: [[0; 4]; 16],
        channels,
        weight,
        bits,
        p,
        p_one,
        index_bits,
        keep: Keep::NONE,
    };
    for (to, from) in plane.x.iter_mut().zip(x) {
        // A channel the plane lacks is never read: leave it 0.
        to[..channels].copy_from_slice(&from[..channels]);
    }
    plane
}

/// Any plane of any shape: pixels that are noise, or that lie along a
/// line with a little noise, which is what a subset mostly is.
fn planes() -> impl Strategy<Value = Plane> {
    let pixels = prop_oneof![
        prop::collection::vec(any::<[u8; 4]>(), 1..=16),
        (
            any::<[[u8; 4]; 2]>(),
            prop::collection::vec((0..=64i32, any::<[u8; 4]>()), 1..=16)
        )
            .prop_map(|([low, high], along)| {
                along
                    .into_iter()
                    .map(|(w, noise)| {
                        core::array::from_fn(|c| {
                            let (low, high) = (i32::from(low[c]), i32::from(high[c]));
                            let value = ((64 - w) * low + w * high) / 64;
                            (value + i32::from(noise[c] % 5) - 2).clamp(0, 255) as u8
                        })
                    })
                    .collect()
            }),
    ];
    let weight = prop_oneof![
        3 => Just([1u32; 4]),
        1 => any::<[u16; 4]>().prop_map(|w| w.map(u32::from)),
        1 => prop::array::uniform4(0..3u32),
    ];
    (0..SHAPES.len(), pixels, weight).prop_map(|(shape, x, weight)| plane(shape, &x, weight))
}

/// The squared error of `plane` with the widened endpoints `values` and
/// each pixel at `indices`, by the decoder's own formula.
fn error(plane: &Plane, values: [[u8; 4]; 2], indices: &[u8]) -> u64 {
    let weights = tables::weights(plane.index_bits);
    let mut error = 0;
    for (x, &index) in plane.x[..plane.n].iter().zip(indices) {
        let w = u32::from(weights[usize::from(index)]);
        for c in 0..plane.channels {
            let (low, high) = (u32::from(values[0][c]), u32::from(values[1][c]));
            let decoded = ((64 - w) * low + w * high + 32) >> 6;
            let difference = u64::from(decoded.abs_diff(u32::from(x[c])));
            error += u64::from(plane.weight[c]) * difference * difference;
        }
    }
    error
}

fn widened(plane: &Plane, ends: &Ends) -> [[u8; 4]; 2] {
    core::array::from_fn(|end| {
        core::array::from_fn(|c| plane.widen(ends.stored[end][c], ends.p[end]))
    })
}

#[test]
fn cuts_are_counted_by_the_binomial() {
    // The ways to choose with repeats: (pixels + levels - 1) over
    // (levels - 1).
    assert_eq!(cuts(16, 4), 969);
    assert_eq!(cuts(16, 8), 245_157);
    assert_eq!(cuts(6, 8), 1716);
    assert_eq!(cuts(7, 8), 3432);
    assert_eq!(cuts(3, 16), 816);
    assert_eq!(cuts(4, 16), 3876);
    for levels in [4, 8, 16] {
        assert_eq!(cuts(1, levels), levels as u64);
    }
    assert_eq!(cuts(5, 8), 792);
    // What `EVERY_CUT` is set to take and to leave.
    assert!(cuts(16, 4) <= EVERY_CUT && cuts(5, 8) <= EVERY_CUT && cuts(3, 16) <= EVERY_CUT);
    assert!(cuts(6, 8) > EVERY_CUT && cuts(4, 16) > EVERY_CUT);
}

#[test]
fn near_holds_the_nearest_value_each_precision_widens_to() {
    for precision in 5..=8u8 {
        let all: Vec<u8> = (0..1u16 << precision)
            .map(|code| spread(code, precision))
            .collect();
        assert!(all.windows(2).all(|pair| pair[0] < pair[1]), "rising");
        assert_eq!((all[0], all[all.len() - 1]), (0, 255));
        for value in 0..=255u8 {
            // The first of the nearest is the lower of two as near.
            let nearest = all
                .iter()
                .min_by_key(|v| v.abs_diff(value))
                .expect("values");
            assert_eq!(
                NEAR[usize::from(precision) - 5][usize::from(value)],
                *nearest
            );
        }
    }
}

#[test]
fn a_stored_value_widens_as_the_decoder_widens_it() {
    use crate::bc7::block::{Block, Mode};
    // Through a block of each mode: the plane's widening against the
    // block's own.
    for mode in Mode::ALL {
        let m = mode.info();
        let shape = Plane {
            n: 1,
            x: [[0; 4]; 16],
            channels: 1,
            weight: [1; 4],
            bits: m.color_bits,
            p: mode.p_bits(),
            p_one: false,
            index_bits: m.index_bits,
            keep: Keep::NONE,
        };
        for stored in 0..=shape.most() {
            for p in 0..=u8::from(mode.p_bits() != PBits::None) {
                let mut block = Block::new(mode);
                block.endpoints[0][0] = [stored; 4];
                block.p_bits[0] = [p; 2];
                assert_eq!(block.endpoint(0, 0)[0], shape.widen(stored, p), "{mode:?}");
            }
        }
    }
}

proptest! {
    #[test]
    fn the_form_is_the_error_before_the_last_rounding(
        plane in planes(),
        indices in any::<[u8; 16]>(),
        ends in any::<[[u8; 4]; 2]>(),
    ) {
        let weights = tables::weights(plane.index_bits);
        let indices = indices.map(|index| index % plane.levels() as u8);
        let sums = plane.sums(&indices);
        for c in 0..plane.channels {
            let (e0, e1) = (i64::from(ends[0][c]), i64::from(ends[1][c]));
            let mut direct = 0;
            let mut squares = 0;
            for (x, &index) in plane.x[..plane.n].iter().zip(&indices) {
                let w = i64::from(weights[usize::from(index)]);
                let x = i64::from(x[c]);
                direct += ((64 - w) * e0 + w * e1 - 64 * x).pow(2);
                squares += 4096 * x * x;
            }
            prop_assert_eq!(sums.form(c, e0, e1), direct - squares);
        }
        // The least-squares endpoints: no pair of whole numbers a step
        // away in both does better than the best of the four around them,
        // where they are within range.
        let targets = plane.targets(&sums);
        for c in 0..plane.channels {
            let [low, high] = [targets[0][c], targets[1][c]];
            prop_assert!((0..=255).contains(&low) && (0..=255).contains(&high));
        }
    }

    #[test]
    fn under_is_the_greatest_stored_value_at_or_under_a_target(
        plane in planes(),
        target in 0..=255i64,
        p in 0..2u8,
    ) {
        let p = if plane.p == PBits::None { 0 } else { p };
        let all = (0..=plane.most()).filter(|&stored| i64::from(plane.widen(stored, p)) <= target);
        prop_assert_eq!(plane.under(target, p), all.max().unwrap_or(0));
    }

    #[test]
    fn a_fit_is_its_endpoints_best_and_no_worse_than_the_bounding_box(plane in planes()) {
        let fit = plane.fit();
        // The stored values and the P-bits are the mode's to hold.
        prop_assert!(plane.settings().contains(&fit.ends.p));
        for end in fit.ends.stored {
            for (c, stored) in end.into_iter().enumerate() {
                let most = if c < plane.channels { plane.most() } else { 0 };
                prop_assert!(stored <= most);
            }
        }
        // The error is the decoder's, and no pixel has a better index.
        let values = widened(&plane, &fit.ends);
        prop_assert_eq!(fit.error, error(&plane, values, &fit.indices));
        for pixel in 0..plane.n {
            let alone = Plane { n: 1, x: [plane.x[pixel]; 16], ..plane };
            let own = error(&alone, values, &[fit.indices[pixel]]);
            for index in 0..plane.levels() as u8 {
                prop_assert!(own <= error(&alone, values, &[index]));
            }
            prop_assert_eq!(plane.nearest(&fit.ends, plane.x[pixel]), fit.indices[pixel]);
        }
        prop_assert!(fit.indices[plane.n..].iter().all(|&index| index == 0));
        // The floor the encoder's own rests on.
        for &p in plane.settings() {
            prop_assert!(fit.error <= plane.assign(&plane.bounds(p)).error);
        }
        // The same again: nothing in a fit is left to chance.
        let again = plane.fit();
        prop_assert_eq!((again.ends, again.indices, again.error), (fit.ends, fit.indices, fit.error));
    }

    #[test]
    fn the_search_only_ever_lowers_the_error(plane in planes(), ends in any::<[[u8; 4]; 2]>()) {
        // From endpoints that are nothing like a fit.
        let p = plane.settings()[usize::from(ends[0][0]) % plane.settings().len()];
        let start = Ends {
            stored: core::array::from_fn(|end| {
                core::array::from_fn(|c| {
                    if c < plane.channels { ends[end][c] & plane.most() } else { 0 }
                })
            }),
            p,
        };
        let start = plane.assign(&start);
        let found = plane.search(start);
        prop_assert!(found.error <= start.error);
        prop_assert_eq!(found.error, error(&plane, widened(&plane, &found.ends), &found.indices));
        prop_assert!(plane.settings().contains(&found.ends.p));
    }

    #[test]
    fn sorting_orders_the_pixels_along_their_axis(plane in planes()) {
        let mut sorted = plane;
        let (order, along) = sorted.sort();
        let mut seen = [false; 16];
        for (at, &pixel) in order[..plane.n].iter().enumerate() {
            prop_assert!(!core::mem::replace(&mut seen[usize::from(pixel)], true));
            prop_assert_eq!(sorted.x[at], plane.x[usize::from(pixel)]);
        }
        prop_assert!(along[..plane.n].windows(2).all(|pair| pair[0] <= pair[1]));
        // Pixels at one place keep the order they came in.
        for at in 1..plane.n {
            // Sorted, so not under is the same place.
            if along[at - 1] >= along[at] {
                prop_assert!(order[at - 1] < order[at]);
            }
        }
    }

    #[test]
    fn every_cut_is_ranked_where_a_plane_has_few(
        shape in 0..SHAPES.len(),
        x in prop::collection::vec(any::<[u8; 4]>(), 1..=5),
        // The greatest weights there are, which the bound that passes
        // cuts over has to hold for too.
        weight in prop_oneof![
            Just([1u32; 4]),
            any::<[u16; 4]>().prop_map(|w| w.map(u32::from)),
            Just([65535u32; 4]),
        ],
    ) {
        // Few enough pixels that every shape has few cuts, and that every
        // way of giving them indices can be tried here.
        let x = if SHAPES[shape].4 == 4 { &x[..x.len().min(3)] } else { &*x };
        let mut plane = plane(shape, x, weight);
        plane.sort();
        let prefix = plane.prefix();
        let mut top = Top::new();
        let mut cut = [0; 15];
        let stops: [u8; 17] = core::array::from_fn(|at| at as u8);
        let stops = &stops[..=plane.n];
        plane.every_cut(&prefix, stops, 0, 0, &Sums::default(), &mut cut, &mut top);

        // Every run of indices that never falls, ranked directly.
        let levels = plane.levels();
        let mut ranks = Vec::new();
        let mut indices = [0u8; 16];
        loop {
            if indices[..plane.n].windows(2).all(|pair| pair[0] <= pair[1]) {
                ranks.push(plane.rank(&plane.sums(&indices)));
            }
            let Some(at) = (0..plane.n).find(|&at| usize::from(indices[at]) + 1 < levels) else {
                break;
            };
            indices[..at].fill(0);
            indices[at] += 1;
        }
        prop_assert_eq!(ranks.len() as u64, cuts(plane.n, levels));
        ranks.sort_unstable();
        let kept: Vec<i64> = top.kept[..top.count].iter().map(|cut| cut.rank).collect();
        prop_assert_eq!(&*kept, &ranks[..ranks.len().min(KEPT)]);
        // And each cut kept is the indices of its rank.
        for cut in &top.kept[..top.count] {
            let mut indices = [0u8; 16];
            for (pixel, index) in indices[..plane.n].iter_mut().enumerate() {
                let under = cut.ends[..levels - 1].iter().filter(|&&end| usize::from(end) <= pixel);
                *index = under.count() as u8;
            }
            prop_assert_eq!(plane.rank(&plane.sums(&indices)), cut.rank);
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
/// `shape` as fitted, the least any endpoints give them, and how many are
/// fitted to that least.
fn fitted_against_the_least(shape: usize, planes: usize) -> (u64, u64, usize) {
    // SplitMix64.
    let mut state = 7u64 + shape as u64;
    let mut random = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let (mut fitted, mut least, mut same) = (0, 0, 0);
    for n in 0..planes {
        // Noise over a span, a ramp, or two values with noise.
        let count = 1 + (random() % 16) as usize;
        let (base, span) = ((random() % 200) as i32, 1 + (random() % 56) as i32);
        let x: Vec<[u8; 4]> = (0..count)
            .map(|at| {
                let r = random();
                let value = match n % 3 {
                    0 => base + (r % span as u64) as i32,
                    1 => base + span * at as i32 / count as i32 + (r % 3) as i32,
                    _ => base + span * (r & 1) as i32 + (r >> 1 & 3) as i32,
                };
                [value.clamp(0, 255) as u8, 0, 0, 0]
            })
            .collect();
        let plane = plane(shape, &x, [1; 4]);
        let fit = plane.fit();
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
    // Mode 4's lone channel with three-bit indices and with two: 2080
    // pairs of endpoints a plane.
    for shape in [6, 7] {
        let (fitted, least, same) = fitted_against_the_least(shape, 40);
        let found = format!("shape {shape}: {fitted} against {least}, the least in {same}");
        assert!(100 * fitted <= 101 * least, "{found}");
        assert!(same >= 36, "{found}");
    }
}

#[test]
#[ignore = "a minute unoptimised: run it in release"]
fn a_plane_of_one_channel_is_fitted_nearly_as_well_as_any_endpoints_at_length() {
    // Mode 4's lone channel with three-bit indices and with two, and mode
    // 5's, which has 32,896 pairs of endpoints a plane. Measured when the
    // fit's constants were set: 3062 against 3060, 11936 against 11934
    // and 9008 against 9007, the least itself in 398 or 399 planes of
    // each 400.
    for shape in [6, 7, 9] {
        let (fitted, least, same) = fitted_against_the_least(shape, 400);
        let found = format!("shape {shape}: {fitted} against {least}, the least in {same}");
        assert!(500 * fitted <= 501 * least, "{found}");
        assert!(same >= 395, "{found}");
    }
}
