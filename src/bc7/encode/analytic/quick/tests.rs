//! The quick fit's parts, each held to what its derivation says of it.

use super::*;
use crate::bc7::block::{Block, Mode};
use crate::encode::color::texels::Texels;
use crate::testing::fresh;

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

fn noise(random: &mut Random) -> Texels {
    let mut rgba = [[0; 4]; 16];
    for texel in &mut rgba {
        *texel = core::array::from_fn(|_| random.next() as u8);
    }
    Texels {
        rgba,
        mask: u16::MAX,
    }
}

/// A plane of `stats` in `mode`'s colours, or its colours and alpha.
fn plane(stats: &Stats, mode: u8, count: usize, mask: u16) -> Plane<'_> {
    let mode = Mode::new(mode).expect("a mode");
    Plane {
        stats,
        mask,
        channels: [0, 1, 2, 3],
        count,
        weight: [1; 4],
        shift: 0,
        bits: mode.color_bits(),
        p: mode.p_bits(),
        p_one: false,
        index_bits: mode.index_bits(),
        keep: Keep::NONE,
    }
}

#[test]
fn the_values_beside_a_value_are_the_decoders_and_enclose_it() {
    // Every mode's colours: with a P-bit an endpoint, with one a subset,
    // and with none.
    for number in 0..8 {
        let mode = Mode::new(number).expect("a mode");
        let stats = Stats::of(&Texels {
            rgba: [[0; 4]; 16],
            mask: u16::MAX,
        });
        let plane = plane(&stats, number, 3, u16::MAX);
        for &p in plane.settings() {
            for value in 0..=255u8 {
                let [under, over] = plane.beside(value, p[0]);
                // As the decoder widens what is stored.
                let mut block = Block::new(mode);
                for (stored, wide) in [under, over] {
                    block.endpoints[0][0][0] = stored;
                    block.p_bits[0] = if mode.p_bits() == PBits::None {
                        [0, 0]
                    } else {
                        [p[0]; 2]
                    };
                    assert_eq!(block.endpoint(0, 0)[0], wide, "mode {number}, {value}");
                    assert!(u16::from(stored) < 1 << mode.color_bits());
                }
                assert!(under.1 <= over.1);
                // The value lies between the two; where nothing is at it
                // or under it, both are the least there is, and where
                // nothing is over it, both the greatest.
                if under.1 > value {
                    assert_eq!(under, over, "nothing under {value} in mode {number}");
                    assert_eq!(under.0, 0);
                } else if under == over {
                    assert_eq!(u16::from(over.0), (1 << mode.color_bits()) - 1);
                } else {
                    assert!(
                        over.1 > value,
                        "{value} is past both {under:?} and {over:?}"
                    );
                }
                // No stored value lies strictly between the two.
                for stored in 0..1u16 << mode.color_bits() {
                    block.endpoints[0][0][0] = stored as u8;
                    let wide = block.endpoint(0, 0)[0];
                    assert!(
                        wide <= under.1 || wide >= over.1,
                        "mode {number}: {wide} lies between {under:?} and {over:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_form_is_the_squared_error_short_of_the_last_rounding() {
    let mut random = Random(fresh(3));
    for round in 0..200 {
        let texels = noise(&mut random);
        let stats = Stats::of(&texels);
        let mask = if round % 2 == 0 {
            u16::MAX
        } else {
            random.next() as u16 | 1
        };
        let plane = plane(&stats, if round % 3 == 0 { 6 } else { 1 }, 3, mask);
        let indices: [u8; 16] =
            core::array::from_fn(|_| (random.next() % plane.levels() as u32) as u8);
        let moments = stats.subset(mask);
        let sum: [i64; 4] = core::array::from_fn(|c| i64::from(moments.sum[c]));
        let sums = plane.sums(&indices, mask, &sum);
        let n = i64::from(moments.n);
        let weights = bptc::weights(plane.index_bits);
        for channel in 0..3 {
            let (low, high) = (
                i64::from(random.next() % 256),
                i64::from(random.next() % 256),
            );
            // 4096 * n^2 times the error, each pixel's value and its
            // decoded one both times 64 * n.
            let mut exact = 0;
            let mut squares = 0;
            for pixel in 0..16 {
                if mask >> pixel & 1 == 0 {
                    continue;
                }
                let w = i64::from(weights[usize::from(indices[pixel])]);
                let x = i64::from(stats.x[channel][pixel]);
                let difference = n * ((64 - w) * low + w * high) - 64 * n * x;
                exact += difference * difference;
                let about = n * x - sum[channel];
                squares += about * about;
            }
            let form = sums.exact_form(channel, n * low - sum[channel], n * high - sum[channel]);
            assert_eq!(form + 4096 * squares, exact);
        }
    }
}

#[test]
fn every_setting_at_once_is_each_setting_alone() {
    let mut random = Random(fresh(17));
    let mut pinned = 0;
    for round in 0..4000 {
        let mut texels = noise(&mut random);
        // Alpha at its extremes here and there, for exact extremes to pin.
        for texel in &mut texels.rgba {
            match random.next() % 4 {
                0 => texel[3] = 0,
                1 => texel[3] = 255,
                _ => {}
            }
        }
        let stats = Stats::of(&texels);
        let mask = [u16::MAX, 0x6969, 0x0F3F, 0x0001][round % 4];
        let mode = [6, 1, 3, 5, 4, 7, 0, 2][round % 8];
        let count = [4, 3, 3, 3, 2, 4, 3, 3][round % 8];
        let mut plane = Plane {
            weight: [[1, 1, 1, 1], [3, 0, 7, 2], [65535, 1, 300, 65535]][round % 3],
            p_one: round % 5 == 0,
            ..plane(&stats, mode, count, mask)
        };
        // The lone alpha of modes 4 and 5.
        if round % 7 == 0 {
            plane.channels = [3, 0, 0, 0];
            plane.count = 1;
        }
        if round % 2 == 0 {
            plane.keep = plane.keep_of(mask);
            pinned += usize::from(plane.keep.active());
        }
        let indices: [u8; 16] =
            core::array::from_fn(|_| (random.next() % plane.levels() as u32) as u8);
        let moments = stats.subset(mask);
        let sum: [i64; 4] = core::array::from_fn(|channel| {
            if channel < plane.count {
                i64::from(moments.sum[plane.channels[channel]])
            } else {
                0
            }
        });
        let sums = plane.sums(&indices, mask, &sum);
        let targets = sums.targets(&sum, plane.count);
        let (all, count) = plane.solve(&sums, &sum);
        assert_eq!(count, plane.settings().len());
        for (fit, &p) in all.iter().zip(plane.settings()) {
            let alone = plane.quantise(&sums, &sum, &targets, p);
            if alone.1.is_infinite() {
                assert!(fit.1.is_infinite(), "round {round}, {p:?}");
            } else {
                assert_eq!(*fit, alone, "round {round}, {p:?}");
            }
        }
    }
    assert!(pinned > 500, "{pinned} planes pinned");
}

#[test]
fn the_real_endpoints_are_where_the_form_is_least() {
    let mut random = Random(fresh(5));
    let mut inside = 0;
    for _ in 0..200 {
        let texels = noise(&mut random);
        let stats = Stats::of(&texels);
        let plane = plane(&stats, 6, 4, u16::MAX);
        let indices: [u8; 16] = core::array::from_fn(|_| (random.next() % 16) as u8);
        let sum: [i64; 4] = core::array::from_fn(|c| i64::from(stats.whole.sum[c]));
        let sums = plane.sums(&indices, u16::MAX, &sum);
        let targets = sums.targets(&sum, 4);
        for channel in 0..4 {
            let at = |low: f64, high: f64| -> f64 {
                let (e0, e1) = (
                    16.0 * low - sum[channel] as f64,
                    16.0 * high - sum[channel] as f64,
                );
                let (a, w1) = (sums.w2 as f64, sums.w1 as f64);
                let (b, g) = (64.0 * w1 - a, 4096.0 * 16.0 - 128.0 * w1 + a);
                g * e0 * e0 + 2.0 * b * e0 * e1 + a * e1 * e1
                    - 128.0 * sums.q[channel] as f64 * (e1 - e0)
            };
            let (low, high) = (
                f64::from(targets[0][channel]),
                f64::from(targets[1][channel]),
            );
            // An end held at the range's edge is not where the form is
            // least; one inside it is, and no step from there lowers it.
            if [low, high].iter().any(|end| *end <= 0.0 || *end >= 255.0) {
                continue;
            }
            inside += 1;
            let least = at(low, high);
            for (down, up) in [(0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)] {
                assert!(at(low + down, high + up) >= least - least.abs() * 1e-4 - 1.0);
            }
        }
    }
    assert!(inside > 100, "{inside} pairs of endpoints inside the range");
}

#[test]
fn the_index_along_the_line_is_the_nearest_point_on_it() {
    let mut random = Random(fresh(7));
    for round in 0..300 {
        let texels = noise(&mut random);
        let stats = Stats::of(&texels);
        let plane = plane(&stats, if round % 2 == 0 { 6 } else { 1 }, 3, u16::MAX);
        let mut ends = Ends::default();
        for end in &mut ends.wide {
            for value in &mut end[..3] {
                *value = random.next() as u8;
            }
        }
        let indices = plane.along(&ends, &stats.x);
        let weights = bptc::weights(plane.index_bits);
        let (low, high) = (ends.wide[0], ends.wide[1]);
        for pixel in 0..16 {
            // The distance to each level's point on the line, times 64,
            // squared: the index found has the least, and no lower index
            // has as little.
            let distance = |level: usize| -> i64 {
                let w = i64::from(weights[level]);
                (0..3)
                    .map(|c| {
                        let point = (64 - w) * i64::from(low[c]) + w * i64::from(high[c]);
                        (point - 64 * i64::from(stats.x[c][pixel])).pow(2)
                    })
                    .sum()
            };
            let found = usize::from(indices[pixel]);
            if low[..3] == high[..3] {
                assert_eq!(found, 0);
                continue;
            }
            for level in 0..plane.levels() {
                assert!(distance(found) <= distance(level), "pixel {pixel}");
                if level < found {
                    assert!(distance(found) < distance(level), "pixel {pixel}");
                }
            }
        }
    }
}

#[test]
fn the_extent_by_halves_is_the_least_and_greatest() {
    let mut random = Random(fresh(19));
    for round in 0..2000 {
        let values: [u8; 16] = core::array::from_fn(|_| match round % 3 {
            0 => random.next() as u8,
            1 => 100 + (random.next() % 3) as u8,
            _ => [0, 255][(random.next() % 2) as usize],
        });
        let (least, most) = extent(&values);
        assert_eq!(Some(&least), values.iter().min());
        assert_eq!(Some(&most), values.iter().max());
    }
}

#[test]
fn the_weight_by_the_magic_factor_is_the_formats() {
    for bits in [2u8, 3, 4] {
        let weights = bptc::weights(bits);
        let top = weights.len() as i32 - 1;
        let magic = WEIGHT_MAGIC[usize::from(bits - 2)];
        for (level, &w) in weights.iter().enumerate() {
            let level = level as i32;
            assert_eq!(
                ((128 * level + top) * magic) >> 16,
                i32::from(w),
                "bits {bits}"
            );
        }
    }
}

#[test]
fn the_folded_count_of_midpoints_is_the_count_of_every_one() {
    let mut random = Random(fresh(11));
    for bits in [2u8, 3, 4] {
        let weights = bptc::weights(bits);
        let top = weights.len() - 1;
        // Symmetric, as the fold needs.
        for (level, &w) in weights.iter().enumerate() {
            assert_eq!(w + weights[top - level], 64);
        }
        for length in [1i64, 2, 3, 7, 64, 1000, 65_025, 1 << 36] {
            let mut middles = [0i64; 15];
            for (middle, pair) in middles.iter_mut().zip(weights.windows(2)) {
                *middle = i64::from(pair[0] + pair[1]) * length;
            }
            let middles = &middles[..top];
            let lower = &middles[..top / 2];
            let every = |place: i64| middles.iter().filter(|&&m| place > m).count();
            // Each midpoint and either side of it, and places at random
            // within and past the line.
            let mut places = [0i64; 5 + 5 * 15 + 200];
            places[..5].copy_from_slice(&[-1, 0, 1, 128 * length, 128 * length + 1]);
            for (near, &m) in places[5..].as_chunks_mut::<5>().0.iter_mut().zip(middles) {
                *near = [m - 2, m - 1, m, m + 1, m + 2];
            }
            for place in &mut places[5 + 5 * 15..] {
                let r = i64::from(random.next() % 1_000_000) - 100_000;
                *place = r * length / 6000;
            }
            for place in places {
                assert_eq!(
                    folded(place, length, lower, top),
                    every(place),
                    "bits {bits}, length {length}, place {place}"
                );
            }
        }
    }
}

#[test]
fn the_corrected_index_is_the_nearer_of_the_two_beside_the_projection() {
    let mut random = Random(fresh(13));
    for round in 0..3000 {
        let texels = noise(&mut random);
        let stats = Stats::of(&texels);
        let mode = [6, 1, 3, 5, 4, 7, 0, 2][round % 8];
        let count = [4, 3, 3, 3, 2, 4, 3, 3][round % 8];
        let subset = [u16::MAX, 0x6969, 0x0F3F][round % 3];
        let weights = match round % 4 {
            0 => [1, 1, 1, 1],
            1 => [3, 0, 7, 2],
            2 => [65535, 1, 300, 65535],
            _ => [0, 0, 0, 0],
        };
        let mut plane = Plane {
            weight: weights,
            ..plane(&stats, mode, count, subset)
        };
        for bits in [2u8, 3, 4] {
            plane.index_bits = bits;
            let mut ends = Ends::default();
            for end in &mut ends.wide {
                for value in &mut end[..count] {
                    *value = if round % 9 == 0 {
                        77
                    } else {
                        random.next() as u8
                    };
                }
            }
            let values = stats.x;
            let (indices, error) = plane.corrected(&ends, &values);
            // By its account: the level along the line, and the next on
            // the side of the projection where it decodes nearer.
            let along = plane.along(&ends, &values);
            let table = bptc::weights(bits);
            let decode = |level: usize, pixel: usize| -> u64 {
                let w = u32::from(table[level]);
                let mut error = 0;
                for channel in 0..count {
                    let (low, high) = (
                        u32::from(ends.wide[0][channel]),
                        u32::from(ends.wide[1][channel]),
                    );
                    let decoded = (((64 - w) * low + w * high + 32) >> 6) as u8;
                    let d = u64::from(decoded.abs_diff(values[channel][pixel]));
                    error += u64::from(weights[channel]) * d * d;
                }
                error
            };
            let mut length = 0i64;
            for channel in 0..count {
                let d = i64::from(ends.wide[1][channel]) - i64::from(ends.wide[0][channel]);
                length += i64::from(weights[channel]) * d * d;
            }
            let mut total = 0;
            for pixel in 0..16 {
                if subset >> pixel & 1 == 0 {
                    assert_eq!(indices[pixel], 0);
                    continue;
                }
                let level = usize::from(along[pixel]);
                let mut at = 0i64;
                for channel in 0..count {
                    let d = i64::from(ends.wide[1][channel]) - i64::from(ends.wide[0][channel]);
                    at += i64::from(weights[channel])
                        * d
                        * (i64::from(values[channel][pixel]) - i64::from(ends.wide[0][channel]));
                }
                let other = if length == 0 {
                    None
                } else if 64 * at > i64::from(table[level]) * length {
                    Some(level + 1).filter(|&other| other < table.len())
                } else {
                    level.checked_sub(1)
                };
                let mut best = (level, decode(level, pixel));
                if let Some(other) = other {
                    let error = decode(other, pixel);
                    if error < best.1 || error == best.1 && other < level {
                        best = (other, error);
                    }
                }
                assert_eq!(
                    usize::from(indices[pixel]),
                    best.0,
                    "round {round}, bits {bits}"
                );
                total += best.1;
            }
            assert_eq!(error, total, "round {round}, bits {bits}");
        }
    }
}

/// Endpoints for a test: at random, or one value, or a step or two apart.
fn ends_for(random: &mut Random, round: usize, count: usize) -> Ends {
    let mut ends = Ends::default();
    for channel in 0..count {
        let first = random.next() as u8;
        let second = match round % 5 {
            0 => first,
            1 => first.saturating_add((random.next() % 3) as u8),
            2 => first.saturating_sub((random.next() % 3) as u8),
            _ => random.next() as u8,
        };
        ends.wide[0][channel] = first;
        ends.wide[1][channel] = second;
    }
    ends
}

#[test]
fn the_pair_either_side_of_the_projection_gives_the_corrected_index() {
    let mut random = Random(fresh(29));
    let mut tried = [0usize; 4];
    for round in 0..12_000 {
        let mut texels = noise(&mut random);
        // Pixels near the endpoints too, and some the image lacks.
        if round % 3 == 0 {
            let base = random.next() as u8;
            for texel in &mut texels.rgba {
                *texel = texel.map(|_| base.wrapping_add((random.next() % 5) as u8));
            }
        }
        if round % 7 == 0 {
            texels.mask = random.next() as u16 | 1;
        }
        let stats = Stats::of(&texels);
        let subset = [u16::MAX, 0x6969, 0x0F3F, 0x0001][round % 4];
        let weight = match round % 6 {
            0..=2 => [1, 1, 1, 1],
            3 => [3, 0, 7, 2],
            4 => [65535, 1, 300, 65535],
            _ => [0, 0, 0, 0],
        };
        // The image's values, and the subset's mean where it has none.
        let values = Plane {
            weight,
            ..plane(&stats, 6, 4, subset)
        }
        .values(&stats.subset(subset));
        for count in 1..=4 {
            let mut channels = [0, 1, 2, 3];
            channels.swap(0, round % 4);
            let mut plane = Plane {
                channels,
                count,
                weight,
                ..plane(&stats, 5, count, subset)
            };
            for bits in [2u8, 3, 4] {
                plane.index_bits = bits;
                let ends = ends_for(&mut random, round, count);
                let expected = match count {
                    1 => plane.corrected_of::<1>(&ends, &values),
                    2 => plane.corrected_of::<2>(&ends, &values),
                    3 => plane.corrected_of::<3>(&ends, &values),
                    _ => plane.corrected_of::<4>(&ends, &values),
                };
                assert_eq!(
                    plane.corrected(&ends, &values),
                    expected,
                    "round {round}, {count} channels, bits {bits}, {ends:?}"
                );
                tried[count - 1] += 1;
            }
        }
    }
    assert_eq!(tried, [36_000; 4]);
}

#[test]
fn one_channel_by_its_pair_is_corrected_for_every_two_endpoints() {
    // Every pair of endpoints, each pixel at one of them, a step beside
    // one or between them.
    let mut random = Random(fresh(31));
    for first in 0..=255u8 {
        for second in (0..=255u8).step_by(3) {
            let mut rgba = [[0u8; 4]; 16];
            let middle = first.midpoint(second);
            let near = [
                first,
                second,
                first.saturating_add(1),
                first.saturating_sub(1),
                second.saturating_add(1),
                second.saturating_sub(1),
                middle,
                middle.saturating_add(1),
            ];
            for (pixel, texel) in rgba.iter_mut().enumerate() {
                texel[0] = if pixel < 8 {
                    near[pixel]
                } else {
                    random.next() as u8
                };
            }
            let stats = Stats::of(&Texels {
                rgba,
                mask: u16::MAX,
            });
            let mut plane = plane(&stats, 5, 1, u16::MAX);
            let mut ends = Ends::default();
            ends.wide[0][0] = first;
            ends.wide[1][0] = second;
            for bits in [2u8, 3, 4] {
                plane.index_bits = bits;
                assert_eq!(
                    plane.corrected(&ends, &stats.x),
                    plane.corrected_of::<1>(&ends, &stats.x),
                    "{first} to {second}, bits {bits}"
                );
            }
        }
    }
}

#[test]
fn the_fit_in_fixed_counts_is_the_general_fit() {
    let mut random = Random(fresh(37));
    let mut small = 0;
    for round in 0..6000 {
        let mut texels = noise(&mut random);
        match round % 4 {
            // Near a line, near one value, or one value.
            0 => {
                let base: [u8; 4] = core::array::from_fn(|_| random.next() as u8);
                for (pixel, texel) in texels.rgba.iter_mut().enumerate() {
                    for (channel, value) in texel.iter_mut().enumerate() {
                        let jitter = (random.next() % 5) as i32 - 2;
                        let step = [7, -5, 3, 9][channel] * pixel as i32;
                        *value = (i32::from(base[channel]) + step + jitter).clamp(0, 255) as u8;
                    }
                }
            }
            1 => {
                let base: [u8; 4] = core::array::from_fn(|_| random.next() as u8);
                for texel in &mut texels.rgba {
                    *texel = base.map(|value| value.saturating_add((random.next() % 3) as u8));
                }
            }
            2 if round % 8 == 2 => {
                let base = texels.rgba[0];
                texels.rgba = [base; 16];
            }
            _ => {}
        }
        // Alpha at its extremes here and there, for the ends to keep.
        for texel in &mut texels.rgba {
            match random.next() % 6 {
                0 => texel[3] = 0,
                1 => texel[3] = 255,
                _ => {}
            }
        }
        if round % 9 == 0 {
            texels.mask = random.next() as u16 | 1;
        }
        let stats = Stats::of(&texels);
        let subset = [u16::MAX, 0x6969, 0x0F3F, 0x0001, 0xFFFE][round % 5];
        let weight = match round % 5 {
            0..=2 => [1, 1, 1, 1],
            3 => [3, 0, 7, 2],
            _ => [65535, 1, 300, 65535],
        };
        let mode = [6, 1, 3, 5, 4, 7, 0, 2][round % 8];
        let count = [4, 3, 3, 3, 2, 4, 3, 3][round % 8];
        let mut plane = Plane {
            weight,
            p_one: round % 5 == 0,
            ..plane(&stats, mode, count, subset)
        };
        // The lone channel of modes 4 and 5, and a pair of colours.
        match round % 7 {
            0 => {
                plane.channels = [3, 0, 0, 0];
                plane.count = 1;
            }
            1 => {
                plane.channels = [(round / 7) % 3, 0, 0, 0];
                plane.count = 1;
            }
            2 => {
                plane.channels = [1, 2, 0, 0];
                plane.count = 2;
            }
            _ => {}
        }
        if round % 11 == 0 {
            plane.index_bits = [2, 3, 4][(round / 11) % 3];
        }
        let mut tuning = if round % 2 == 0 {
            Tuning::FAST
        } else {
            Tuning::DEFAULT
        };
        // Exact extremes are kept the quick way by a price, and the general
        // way by taking only the levels that keep them: not alike.
        if round % 3 == 0 {
            tuning.extremes = [Extremes::Free, Extremes::Ends][(round / 3) % 2];
        }
        // The general way pins where the plane keeps anything, and puts no
        // price on extremes.
        tuning.pin_margin = 0;
        tuning.extreme_price = 0;
        if round % 13 == 0 {
            tuning.insets[0] = [0.0625, -0.0625];
        }
        let fitted = plane.fit(&tuning);
        // The general way, for the same plane and what it keeps.
        let kept = if tuning.extremes == Extremes::Free {
            plane
        } else {
            let keep = plane.keep_of(plane.mask & stats.mask);
            if keep.active() {
                Plane { keep, ..plane }
            } else {
                plane
            }
        };
        assert_eq!(fitted, kept.general(&tuning), "round {round}");
        small += usize::from(matches!(
            (plane.count, plane.index_bits),
            (1..=3, 2 | 3) | (3 | 4, 4) | (4, 2)
        ));
    }
    assert!(small > 4000, "{small} planes in fixed counts");
}

/// The sums of an assignment, made as moments of the weights' plane and
/// the channels', are the sums by the pixel: of each weight, of its
/// square, and of its product with each channel's value, over the mask's
/// pixels, for every count of channels, every width of index, and channels
/// in any order.
#[test]
fn the_sums_by_moments_are_the_sums_by_the_pixel() {
    let mut random = Random(fresh(67));
    for round in 0..20_000 {
        let stats = Stats::of(&noise(&mut random));
        let count = 1 + round % 4;
        let index_bits = [2, 3, 4][(round / 4) % 3];
        let mut plane = Plane {
            index_bits,
            ..plane(&stats, 6, count, random.next() as u16)
        };
        for channel in &mut plane.channels[..count] {
            *channel = random.next() as usize % 4;
        }
        let top = (1u32 << index_bits) - 1;
        let indices: [u8; 16] = core::array::from_fn(|_| (random.next() % (top + 1)) as u8);
        let sum: [i64; 4] = core::array::from_fn(|_| i64::from(random.next() % 4081));
        let n = plane.mask.count_ones();
        let sums = plane.sums(&indices, plane.mask, &sum);
        let weights = bptc::weights(index_bits);
        let (mut w1, mut w2, mut wx) = (0i64, 0i64, [0i64; 4]);
        for pixel in (0..16).filter(|&pixel| plane.mask >> pixel & 1 != 0) {
            let w = i64::from(weights[usize::from(indices[pixel])]);
            w1 += w;
            w2 += w * w;
            for (wx, &channel) in wx.iter_mut().zip(&plane.channels[..count]) {
                *wx += w * i64::from(stats.x[channel][pixel]);
            }
        }
        let n = i64::from(n);
        assert_eq!((sums.n, sums.w1, sums.w2), (n, w1, w2), "round {round}");
        for channel in 0..count {
            let q = n * wx[channel] - sum[channel] * w1;
            assert_eq!(sums.q[channel], q, "round {round}, channel {channel}");
        }
    }
}

/// Each axis the predictor keeps for the fit is the fit's own, to the bit:
/// what [`axis`] finds for the plane's channels of its pixels, by one turn
/// more than the model takes, for blocks opaque and with alpha, with all
/// their pixels and some, under several weights and turns.
#[test]
fn the_axes_the_predictor_keeps_are_the_fits_own() {
    use super::super::predict;
    let mut random = Random(fresh(59));
    let tunings = [
        Tuning::FAST,
        Tuning::DEFAULT,
        // Partitions scored on every block.
        Tuning {
            settle: 0.0,
            ..Tuning::FAST
        },
        Tuning {
            model_turns: 0,
            fit_turns: 1,
            settle: 0.0,
            ..Tuning::FAST
        },
        Tuning {
            model_turns: 3,
            fit_turns: 4,
            ..Tuning::DEFAULT
        },
    ];
    let weights = [[1u32; 4], [1, 2, 3, 4], [3, 1, 1, 1], [2, 2, 2, 2]];
    let mut kept = [0usize; 2];
    for round in 0..400 {
        let mut texels = noise(&mut random);
        if round % 3 == 0 {
            // Near a line.
            let base: [u8; 4] = core::array::from_fn(|_| random.next() as u8);
            for (pixel, texel) in texels.rgba.iter_mut().enumerate() {
                for (channel, value) in texel.iter_mut().enumerate() {
                    let jitter = (random.next() % 5) as i32 - 2;
                    let step = [7, -5, 3, 9][channel] * pixel as i32;
                    *value = (i32::from(base[channel]) + step + jitter).clamp(0, 255) as u8;
                }
            }
        }
        if round % 2 == 0 {
            for texel in &mut texels.rgba {
                texel[3] = 255;
            }
        }
        if round % 5 == 0 {
            texels.mask = random.next() as u16 | 1;
            for (pixel, texel) in texels.rgba.iter_mut().enumerate() {
                if texels.mask >> pixel & 1 == 0 {
                    *texel = [0; 4];
                }
            }
        }
        let stats = Stats::of(&texels);
        for tuning in &tunings {
            for weights in &weights {
                let axes = predict::axes_of(&stats, texels.opaque(), weights, tuning);
                for (channels, mask, given) in axes {
                    let moments = stats.moments(mask & stats.mask);
                    let weight = |channel: usize| weights[channel] as f32;
                    let turns = tuning.fit_turns;
                    let found = match *channels.as_slice() {
                        [a, b, c] => axis::<3>(&moments, &[a, b, c], &[a, b, c].map(weight), turns)
                            .map(|[x, y, z]| [x, y, z, 0.0]),
                        [a, b, c, d] => {
                            axis::<4>(&moments, &[a, b, c, d], &[a, b, c, d].map(weight), turns)
                        }
                        _ => panic!("{channels:?}: an axis is kept of three or four channels"),
                    };
                    let bits = |axis: [f32; 4]| axis.map(f32::to_bits);
                    assert_eq!(found.map(bits), Some(bits(given)), "round {round}");
                    kept[usize::from(mask != u16::MAX)] += 1;
                }
            }
        }
    }
    assert!(kept[0] > 4000 && kept[1] > 1000, "{kept:?} axes kept");
}

#[test]
fn a_subset_of_one_value_is_fitted_within_a_code_value() {
    // Every value of a channel beside a few of the others, in each mode
    // the quick fit has and under each way of holding the P-bits.
    for (mode, count, p_one) in [(6, 4, false), (6, 3, true), (1, 3, false)] {
        for others in [0u8, 1, 128, 254, 255] {
            for value in 0..=255u8 {
                let mut color = [others; 4];
                color[1] = value;
                let texels = Texels {
                    rgba: [color; 16],
                    mask: u16::MAX,
                };
                let stats = Stats::of(&texels);
                let plane = Plane {
                    p_one,
                    ..plane(&stats, mode, count, u16::MAX)
                };
                let fitted = plane.fit(&Tuning::DEFAULT);
                let weights = bptc::weights(plane.index_bits);
                let w = u32::from(weights[usize::from(fitted.indices[0])]);
                assert!(
                    fitted
                        .indices
                        .iter()
                        .all(|&index| index == fitted.indices[0])
                );
                assert!(usize::from(fitted.indices[0]) < plane.levels() / 2);
                for channel in 0..count {
                    // As the decoder widens and interpolates them.
                    let wide = |end: usize| {
                        let pair = plane.beside(color[channel], fitted.p[end]);
                        let found = pair
                            .iter()
                            .find(|(stored, _)| *stored == fitted.stored[end][channel]);
                        u32::from(found.expect("one of the two beside the value").1)
                    };
                    let decoded = ((64 - w) * wide(0) + w * wide(1) + 32) >> 6;
                    let off = decoded.abs_diff(u32::from(color[channel]));
                    // Eight bits with a P-bit an endpoint reach every
                    // colour but one that holds both a 0 and a 255, which
                    // want the two P-bits either way round. Seven bits
                    // with the P-bit held miss 0 by one. Mode 1's seven
                    // bits, with one P-bit for the pair, reach within one
                    // of any value, but for a colour that holds both ends
                    // of the range, of which one P-bit serves one end.
                    let low = color.iter().any(|&v| v < 2);
                    let high = color.iter().any(|&v| v > 253);
                    let most = match (mode, p_one) {
                        (6, false) => u32::from(color.contains(&0) && color.contains(&255)),
                        (6, true) => 1,
                        _ => 1 + u32::from(low && high),
                    };
                    assert!(off <= most, "mode {mode}: {color:?} decodes {off} off");
                }
            }
        }
    }
}

#[test]
fn the_nearest_index_by_fewer_levels_is_the_nearest_by_every_level() {
    let mut random = Random(fresh(41));
    let mut tried = 0;
    for round in 0..6000 {
        // Pixels of every spread: noise, near a line, near one value.
        let kind = round % 3;
        let base: [u8; 4] = core::array::from_fn(|_| random.next() as u8);
        let mut rgba = [[0u8; 4]; 16];
        for (pixel, texel) in rgba.iter_mut().enumerate() {
            for channel in 0..4 {
                let jitter = (random.next() % 7) as i32 - 3;
                texel[channel] = match kind {
                    0 => random.next() as u8,
                    1 => (i32::from(base[channel]) + 9 * pixel as i32 + jitter).clamp(0, 255) as u8,
                    _ => (i32::from(base[channel]) + jitter).clamp(0, 255) as u8,
                };
            }
        }
        let mask = if round % 5 == 0 { 0x0F3F } else { u16::MAX };
        let texels = Texels { rgba, mask };
        let stats = Stats::of(&texels);
        let mode = [6, 1, 3, 5, 4, 7, 0, 2][round % 8];
        let count = [4, 3, 3, 3, 2, 4, 3, 3][round % 8];
        let subset = if round % 2 == 0 { u16::MAX } else { 0x6969 };
        let weights = match round % 4 {
            0 => [1, 1, 1, 1],
            1 => [3, 0, 7, 2],
            2 => [65535, 1, 300, 65535],
            _ => [0, 0, 0, 0],
        };
        let mut plane = Plane {
            weight: weights,
            ..plane(&stats, mode, count, subset)
        };
        for bits in [2u8, 3, 4] {
            plane.index_bits = bits;
            let mut ends = Ends::default();
            for end in &mut ends.wide {
                for value in &mut end[..count] {
                    *value = if round % 9 == 0 {
                        77
                    } else {
                        random.next() as u8
                    };
                }
            }
            let values = stats.x;
            let every = plane.nearest_every(&ends, &values);
            let fewer = plane.nearest(&ends, &values, u64::MAX).expect("no bound");
            assert_eq!(
                fewer, every,
                "round {round}, bits {bits}, weights {weights:?}"
            );
            // And with a bound: nothing at or over it, the same under it.
            for bound in [every.1, every.1 + 1, every.1 / 2] {
                let bounded = plane.nearest(&ends, &values, bound);
                if every.1 < bound {
                    assert_eq!(bounded, Some(every));
                } else {
                    assert_eq!(bounded, None);
                }
            }
            tried += 1;
        }
    }
    assert_eq!(tried, 18000);
}
