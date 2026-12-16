//! The fit under a form against the uniform fit where the two must agree,
//! against the definition of the error, and against brute force where
//! brute force can be afforded.

use std::format;
use std::vec::Vec;

use proptest::prelude::*;

use super::*;
use crate::bc7::block::PBits;
use crate::bc7::encode::plane::Keep;

/// The shapes of plane the modes have: channels, stored bits, P-bits,
/// whether those are held at 1, and index bits.
const SHAPES: [(usize, u8, PBits, bool, u8); 10] = [
    (3, 4, PBits::Endpoint, false, 3),
    (3, 6, PBits::Subset, false, 3),
    (3, 5, PBits::None, false, 2),
    (3, 5, PBits::None, false, 3),
    (1, 6, PBits::None, false, 3),
    (1, 6, PBits::None, false, 2),
    (3, 7, PBits::None, false, 2),
    (1, 8, PBits::None, false, 2),
    (4, 7, PBits::Endpoint, false, 4),
    (3, 7, PBits::Endpoint, true, 4),
];

/// The maths the fit takes without `std` gives what the processor's does,
/// which the build with `std` takes, so that the two builds make the same
/// bytes: every quarter from -300 to 300, halves among them, and numbers
/// of every size and sign, one in every 2^40 of the bits.
#[test]
fn the_float_maths_without_std_is_the_processors() {
    let same = |x: f64| {
        assert_eq!(libm::round(x).to_bits(), x.round().to_bits(), "{x:e}");
        assert_eq!(libm::floor(x).to_bits(), x.floor().to_bits(), "{x:e}");
        if x >= 0.0 {
            assert_eq!(libm::sqrt(x).to_bits(), x.sqrt().to_bits(), "{x:e}");
        }
    };
    for quarter in -1200..=1200 {
        same(f64::from(quarter) / 4.0);
    }
    for bits in (0..=u64::MAX - (1 << 40)).step_by(1 << 40) {
        let x = f64::from_bits(bits);
        if x.is_finite() {
            same(x);
        }
    }
}

fn plane(shape: usize, x: &[[u8; 4]]) -> Plane {
    let (channels, bits, p, p_one, index_bits) = SHAPES[shape];
    let mut plane = Plane {
        n: x.len(),
        x: [[0; 4]; 16],
        channels,
        weight: [1; 4],
        bits,
        p,
        p_one,
        index_bits,
        keep: Keep::NONE,
    };
    for (to, from) in plane.x.iter_mut().zip(x) {
        to[..channels].copy_from_slice(&from[..channels]);
    }
    plane
}

/// Pixels that are noise, or that lie along a line with a little noise.
fn pixels() -> impl Strategy<Value = Vec<[u8; 4]>> {
    prop_oneof![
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
    ]
}

/// A form over a plane's channels that is never negative: the first three
/// channels coupled by `rows` (their form is `rows^T rows`) and scaled,
/// the fourth alone with `alpha`.
fn form_of(rows: [[i8; 3]; 3], alpha: u16, channels: usize) -> ([[i64; 4]; 4], [bool; 4]) {
    let mut form = [[0i64; 4]; 4];
    let colours = channels.min(3);
    for c in 0..colours {
        for d in 0..colours {
            form[c][d] = rows
                .iter()
                .map(|row| i64::from(row[c]) * i64::from(row[d]))
                .sum();
        }
    }
    if channels == 4 {
        form[3][3] = i64::from(alpha);
    }
    (form, [true, true, true, false])
}

/// The error of `weighed` with the endpoints `ends` and each pixel at
/// `indices`, by the decoder's formula and the definition of the error.
fn defined(weighed: &Weighed, ends: &Ends, indices: &[u8]) -> u64 {
    let plane = &weighed.plane;
    let weights = tables::weights(plane.index_bits);
    let mut error = 0i64;
    for (pixel, (x, &index)) in plane.x[..plane.n].iter().zip(indices).enumerate() {
        let w = i64::from(weights[usize::from(index)]);
        let d: Vec<i64> = (0..plane.channels)
            .map(|c| {
                let low = i64::from(plane.widen(ends.stored[0][c], ends.p[0]));
                let high = i64::from(plane.widen(ends.stored[1][c], ends.p[1]));
                (((64 - w) * low + w * high + 32) >> 6) - i64::from(x[c])
            })
            .collect();
        error += weighed.constant[pixel] as i64;
        for c in 0..plane.channels {
            let scale = if weighed.scaled[c] {
                i64::from(weighed.scale[pixel])
            } else {
                1
            };
            for e in 0..plane.channels {
                error += scale * weighed.form[c][e] * d[c] * d[e];
            }
            error += 2 * weighed.linear[pixel][c] * d[c];
        }
    }
    u64::try_from(error).expect("an error is never negative")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn a_diagonal_form_with_every_scale_one_is_the_uniform_fit(
        shape in 0..SHAPES.len(),
        x in pixels(),
        weight in prop_oneof![
            3 => Just([1u32; 4]),
            1 => any::<[u16; 4]>().prop_map(|w| w.map(u32::from)),
            1 => prop::array::uniform4(0..3u32),
        ],
        scaled in any::<[bool; 4]>(),
    ) {
        let mut plane = plane(shape, &x);
        plane.weight = weight;
        let mut form = [[0i64; 4]; 4];
        for c in 0..4 {
            form[c][c] = i64::from(weight[c]);
        }
        let uniform = plane.fit();
        let weighed = Weighed::new(plane, form, scaled).fit();
        prop_assert_eq!(weighed.ends, uniform.ends);
        prop_assert_eq!(weighed.indices, uniform.indices);
        prop_assert_eq!(weighed.error, uniform.error);
    }

    #[test]
    fn a_fit_accounts_its_error_exactly_and_is_no_worse_than_the_bounding_box(
        shape in 0..SHAPES.len(),
        x in pixels(),
        rows in any::<[[i8; 3]; 3]>(),
        alpha in 0..300u16,
        scale in prop::array::uniform16(prop_oneof![2 => Just(0u32), 3 => 0..=255u32]),
        linear in prop::array::uniform16(prop::array::uniform4(-20_000..20_000i64)),
        lent in any::<bool>(),
    ) {
        let plane = plane(shape, &x);
        let (form, scaled) = form_of(rows, alpha, plane.channels);
        let mut weighed = Weighed::new(plane, form, scaled);
        weighed.scale = scale;
        weighed.toward = [128, 64, 32, 0];
        if lent {
            // A linear term lent by another plane comes with that plane's
            // error, which is never less than what the term can take off.
            weighed.linear = linear.map(|o| {
                core::array::from_fn(|c| if c < plane.channels { o[c] } else { 0 })
            });
            weighed.constant = core::array::from_fn(|pixel| {
                let o = weighed.linear[pixel];
                (0..4).map(|c| o[c].unsigned_abs() * 255).sum::<u64>() * 2
            });
        }
        let fit = weighed.fit();
        prop_assert_eq!(fit.error, defined(&weighed, &fit.ends, &fit.indices[..plane.n]));
        let mut prepared = weighed;
        prepared.prepare();
        for &p in plane.settings() {
            let plain = prepared.assign(&prepared.bounds(p));
            prop_assert!(fit.error <= plain.error);
        }
    }

    #[test]
    fn a_pixel_that_never_shows_takes_the_index_nearest_where_it_is_drawn(
        x in prop::collection::vec(any::<[u8; 4]>(), 2..=16),
        toward in any::<[u8; 4]>(),
    ) {
        // Mode 5's colours: every pixel but the first shows.
        let plane = plane(6, &x);
        let mut weighed = Weighed::new(plane, form_of([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0, 3).0, [true; 4]);
        weighed.scale[0] = 0;
        weighed.toward = toward;
        let fit = weighed.fit();
        let decoded = weighed.decode(&fit, 0);
        let distance = |entry: [u8; 4]| -> u64 {
            (0..3).map(|c| u64::from(entry[c].abs_diff(toward[c])).pow(2)).sum()
        };
        for level in 0..plane.levels() {
            let entry: [u8; 4] =
                core::array::from_fn(|c| if c < 3 { plane.column_of(&fit.ends, c)[level] } else { 0 });
            prop_assert!(distance(decoded) <= distance(entry));
        }
    }
}

/// The least error any endpoints give `weighed`, a plane of one channel,
/// by trying every pair of stored values.
fn least_of_all(weighed: &Weighed) -> u64 {
    let mut prepared = *weighed;
    prepared.prepare();
    let mut least = u64::MAX;
    for low in 0..=prepared.plane.most() {
        for high in 0..=prepared.plane.most() {
            let ends = Ends {
                stored: [[low, 0, 0, 0], [high, 0, 0, 0]],
                p: [0, 0],
            };
            least = least.min(prepared.assign(&ends).error);
        }
    }
    least
}

#[test]
fn a_plane_of_one_channel_with_scales_and_lent_terms_is_fitted_nearly_as_well_as_any() {
    // SplitMix64.
    let mut state = 11u64;
    let mut random = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    // Mode 4's lone channel with three-bit indices and with two.
    for shape in [4, 5] {
        let (mut fitted, mut least, mut same) = (0, 0, 0);
        let planes = 40;
        for n in 0..planes {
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
            let mut form = [[0i64; 4]; 4];
            form[0][0] = 1 + (random() % 40) as i64;
            let mut weighed = Weighed::new(plane(shape, &x), form, [true, false, false, false]);
            for pixel in 0..count {
                weighed.scale[pixel] = (random() % 256) as u32;
                // What a coupled channel's error lends: a pull of a few
                // code values, and the error that pays for it.
                let pull = (random() % 9) as i64 - 4;
                let lent = i64::from(weighed.scale[pixel]) * form[0][0] * pull;
                weighed.linear[pixel][0] = lent;
                weighed.constant[pixel] =
                    (i64::from(weighed.scale[pixel]) * form[0][0] * pull * pull) as u64;
            }
            let fit = weighed.fit();
            let best = least_of_all(&weighed);
            assert!(fit.error >= best, "better than every pair of endpoints");
            fitted += fit.error;
            least += best;
            same += usize::from(fit.error == best);
        }
        let found = format!("shape {shape}: {fitted} against {least}, the least in {same}");
        assert!(100 * fitted <= 101 * least, "{found}");
        assert!(same >= 34, "{found}");
    }
}
