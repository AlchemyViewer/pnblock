//! The measuring hooks on settings past what an encode gives them: each is
//! refused with the panic its docs give, or taken as its docs say, and
//! nothing overflows, as the ci profile, with overflow checks on, holds.
//!
//! They build with the `unstable-measure` feature, which also needs
//! `RUSTFLAGS='--cfg pnblock_unstable'`.
#![cfg(feature = "unstable-measure")]

use pnblock::bc7::{Choice, Encoder, Mode, Settings};
use pnblock::measure::{
    self, Cluster, Guard, MOST_BITS, Polish, Rdo, Shape, Shortlist, SubsetPlane, Tuning,
};
use pnblock::metrics::{self, ALPHA, Color, LUMA, MOST_ROW, Measure, Visibility};
use pnblock::{Effort, Error, Format, Level, Metric, PixelFormat, Pixels, PixelsMut};

/// An image of `width` by `height` RGBA pixels as hard on the arithmetic as
/// can be: channels at 0 or 255 or noise, and alpha at 0, 255 or between.
fn harsh(width: u32, height: u32) -> Vec<u8> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut rgba = vec![0u8; 4 * (width * height) as usize];
    for (n, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let noise = state.to_le_bytes();
        for (c, value) in pixel.iter_mut().enumerate() {
            *value = match (n / 3 + c) % 4 {
                0 => 0,
                1 => 255,
                _ => noise[c],
            };
        }
        // Alpha mostly whole, so that colour shows in full beside clear
        // pixels.
        pixel[3] = match noise[5] % 5 {
            0 => 0,
            1 => noise[6],
            _ => 255,
        };
    }
    rgba
}

/// An image of colour gradients with noise, all opaque.
fn photo(width: u32, height: u32) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rgba = vec![0u8; 4 * (width * height) as usize];
    for (n, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let (x, y) = (n as u32 % width, n as u32 / width);
        let noise = (state % 9) as u32;
        *pixel = [
            (x * 255 / width + noise).min(255) as u8,
            (y * 255 / height + 8 - noise).min(255) as u8,
            ((x ^ y) * 7 % 256) as u8,
            255,
        ];
    }
    rgba
}

/// The blocks of an image of `width` by `height`, zeros.
fn blocks_of(width: u32, height: u32) -> Vec<u8> {
    vec![0u8; 16 * (width.div_ceil(4) * height.div_ceil(4)) as usize]
}

/// The RGBA8 decode of `blocks`, an image of `width` by `height`.
fn decoded(blocks: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut out = vec![0u8; 4 * (width * height) as usize];
    let to = PixelsMut::new(
        &mut out,
        width,
        height,
        4 * width as usize,
        PixelFormat::Rgba8,
    );
    pnblock::decode(Format::Bc7, blocks, to).expect("sizes that agree");
    out
}

/// The sixteen pixels of the block at `left` and `top` of `rgba`, an image
/// `width` across.
fn block_at(rgba: &[u8], width: u32, left: u32, top: u32) -> [[u8; 4]; 16] {
    core::array::from_fn(|pixel| {
        let (x, y) = (left + pixel as u32 % 4, top + pixel as u32 / 4);
        let at = 4 * (y * width + x) as usize;
        rgba[at..at + 4].try_into().expect("four bytes")
    })
}

#[test]
#[should_panic(expected = "a plane with two- or three-bit indices")]
fn the_quick_polish_refuses_a_plane_of_four_bit_indices() {
    let rgba = photo(4, 4);
    let block = block_at(&rgba, 4, 0, 0);
    let mode = Mode::new(6).expect("mode 6");
    let choice = Choice::of_mode(mode).next().expect("mode 6's choice");
    let [plane, ..] = measure::subset_planes(&block, Metric::Uniform, choice, 4);
    let plane = plane.expect("mode 6's plane");
    assert_eq!(plane.index_bits(), 4);
    // The quick fit alone takes it.
    let _ = plane.quick(&Tuning::DEFAULT);
    let _ = plane.quick_polished(&Tuning::DEFAULT, Polish::Rounding(2));
}

#[test]
fn a_plane_given_outright_is_fitted_as_a_blocks_own() {
    let (opaque, clear) = (photo(4, 4), harsh(4, 4));
    let mut seen = 0;
    // The modes whose planes have every pixel of the block, with no
    // rotation: an opaque block's alpha is held, and mode 4 or 5 then has
    // no plane of it.
    for (rgba, opaque) in [(&opaque, true), (&clear, false)] {
        let block = block_at(rgba, 4, 0, 0);
        for choice in Choice::all()
            .filter(|choice| matches!(choice.mode().number(), 4..=6) && choice.rotation() == 0)
        {
            for index_bits in 2..=4 {
                let planes = measure::subset_planes(&block, Metric::Uniform, choice, index_bits);
                for own in planes.iter().flatten() {
                    let shape = Shape {
                        mode: choice.mode(),
                        lone: own.lone,
                        opaque,
                        index_bits,
                    };
                    let pixels =
                        block.map(|pixel| if own.lone { [pixel[3], 0, 0, 0] } else { pixel });
                    let given = SubsetPlane::of(shape, &pixels);
                    assert!(given.sorts_as(own), "{shape:?}");
                    assert_eq!(given.reference(), own.reference(), "{shape:?}");
                    let tuning = Tuning::DEFAULT;
                    assert_eq!(given.quick(&tuning), own.quick(&tuning), "{shape:?}");
                    seen += 1;
                }
            }
        }
    }
    // Opaque, the colours of mode 4 under each index selection, of mode 5
    // and of mode 6; then those and three lone channels.
    assert_eq!(seen, 4 + 7);
}

#[test]
fn rows_at_their_bound_encode_and_measure_without_overflow() {
    let most = MOST_ROW as i32;
    // The rows of the largest form, each entry at the bound, and luma
    // above chroma at the weights that reach it.
    let rows = [[most; 3], [most, -most, most], [-most, most, most]];
    let measures = [
        Measure {
            color: Color::Rows { rows, alpha: ALPHA },
            visible: false,
        },
        Measure {
            color: Color::Rows { rows, alpha: ALPHA },
            visible: true,
        },
        Measure::perceptual(256.0, 256.0).visible(),
    ];
    let (width, height) = (10, 7);
    let rgba = harsh(width, height);
    let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
    // Every channel of every pixel at the far end from its own.
    let far: Vec<u8> = rgba
        .iter()
        .map(|&v| if v < 128 { 255 } else { 0 })
        .collect();
    for measure in &measures {
        let mut blocks = blocks_of(width, height);
        let report =
            metrics::encode(pixels, 0..height, &mut blocks, measure).expect("sizes that agree");
        let decoded = decoded(&blocks, width, height);
        assert_eq!(
            report.error(),
            metrics::error(pixels, &decoded, measure),
            "{measure:?}"
        );
        assert!(metrics::error(pixels, &far, measure) > report.error());
    }
    // The sum over a larger image of errors as large as can be, with
    // alpha's weight at its most, is held at what a u64 holds.
    let (width, height) = (64, 64);
    let rgba = harsh(width, height);
    let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
    let far: Vec<u8> = rgba
        .iter()
        .map(|&v| if v < 128 { 255 } else { 0 })
        .collect();
    let measure = Measure {
        color: Color::Rows {
            rows,
            alpha: u32::MAX,
        },
        visible: true,
    };
    assert_eq!(metrics::error(pixels, &far, &measure), u64::MAX);
}

/// A report's PSNR takes the image's pixels as its error does. An opaque
/// image's is the same whether colour is counted by what shows or alike
/// everywhere, though its error is 255 times as much. That of an image that
/// partly shows is of what its pixels' colours count for.
#[test]
fn a_psnr_is_of_what_the_error_counts() {
    let (width, height) = (10, 7);
    let encode = |rgba: &[u8], measure: &Measure| {
        let pixels = Pixels::rgba8(rgba, width, height, 4 * width as usize);
        let mut blocks = blocks_of(width, height);
        let report = metrics::encode(pixels, 0..height, &mut blocks, measure);
        (report.expect("sizes that agree"), blocks)
    };
    let opaque = photo(width, height);
    let weights = [[1, 1, 1, 1], [1, 4, 2, 9], [3, 6, 1, 0]];
    for color in weights.map(Color::Weights) {
        let [plain, seen] = [false, true].map(|visible| Measure { color, visible });
        let ((plain, blocks), (seen, same)) = (encode(&opaque, &plain), encode(&opaque, &seen));
        assert_eq!(blocks, same, "{color:?}");
        assert_eq!(seen.error(), 255 * plain.error(), "{color:?}");
        assert!((seen.psnr() - plain.psnr()).abs() < 1e-9, "{color:?}");
    }
    // Every pixel shows by 51 of 255, and alpha counts in full.
    let faint = opaque.as_chunks::<4>().0;
    let faint: Vec<u8> = faint
        .iter()
        .flat_map(|&[r, g, b, _]| [r, g, b, 51])
        .collect();
    let measure = Measure {
        color: Color::Weights([1, 4, 2, 9]),
        visible: true,
    };
    let (report, _) = encode(&faint, &measure);
    let weight = f64::from(width * height * (51 * (1 + 4 + 2) + 255 * 9));
    let psnr = 10.0 * (255.0 * 255.0 * weight / report.error() as f64).log10();
    assert!((report.psnr() - psnr).abs() < 1e-9);
    // `Default` by what shows takes an opaque image as it does by the metric.
    for metric in [Metric::Uniform, Metric::Perceptual] {
        let pixels = Pixels::rgba8(&opaque, width, height, 4 * width as usize);
        let mut blocks = blocks_of(width, height);
        let settings = Settings::new(Effort::Default).with_metric(metric);
        let plain = Encoder::new(settings).encode(pixels, &mut blocks);
        let shape = Visibility::Linear;
        let seen = metrics::encode_default(pixels, &mut blocks, metric, shape, None);
        let [plain, seen] = [plain, seen].map(|report| report.expect("sizes that agree").psnr());
        assert!((plain - seen).abs() < 1e-9, "{metric:?}: {plain}, {seen}");
    }
}

/// Packed pixels are held to the image's length here as in any encode, for
/// some of its rows as for all of them.
#[test]
fn an_encode_refuses_packed_pixels_of_another_length() {
    let measure = Measure {
        color: Color::Weights([1; 4]),
        visible: false,
    };
    let rgba = photo(8, 8);
    for rows in [0..8, 4..8, 0..0] {
        let mut blocks = blocks_of(8, rows.end - rows.start);
        let packed = Pixels::packed(&rgba, 8, 8, PixelFormat::Rgba8);
        let result = metrics::encode(packed, rows.clone(), &mut blocks, &measure);
        assert!(result.is_ok(), "{rows:?}: {result:?}");
        for wrong in [Pixels::packed(&rgba, 8, 4, PixelFormat::Rgba8), {
            Pixels::packed(&rgba[..252], 8, 8, PixelFormat::Rgba8)
        }] {
            let rows = rows.start.min(wrong.height())..rows.end.min(wrong.height());
            let mut blocks = blocks_of(8, rows.end - rows.start);
            let result = metrics::encode(wrong, rows.clone(), &mut blocks, &measure);
            assert!(
                matches!(result, Err(Error::Pixels { .. })),
                "{rows:?}: {result:?}"
            );
        }
    }
}

#[test]
#[should_panic(expected = "rows whose entries are within 4096 either way")]
fn an_encode_refuses_rows_past_their_bound() {
    let rgba = photo(4, 4);
    let pixels = Pixels::rgba8(&rgba, 4, 4, 16);
    let measure = Measure {
        color: Color::Rows {
            rows: [LUMA, [MOST_ROW as i32 + 1, 0, 0], [0; 3]],
            alpha: ALPHA,
        },
        visible: false,
    };
    let _ = metrics::encode(pixels, 0..4, &mut blocks_of(4, 4), &measure);
}

#[test]
#[should_panic(expected = "rows whose entries are within 4096 either way")]
fn a_measure_refuses_rows_past_their_bound() {
    let rgba = photo(4, 4);
    let pixels = Pixels::rgba8(&rgba, 4, 4, 16);
    let measure = Measure {
        color: Color::Rows {
            rows: [LUMA, [0; 3], [0, -(MOST_ROW as i32) - 1, 0]],
            alpha: ALPHA,
        },
        visible: false,
    };
    let _ = metrics::error(pixels, &rgba, &measure);
}

#[test]
fn a_shortlist_of_none_lists_no_choice_of_two_subsets() {
    let (width, height) = (32, 32);
    let (smooth, rough) = (photo(width, height), harsh(width, height));
    let pixels = Pixels::rgba8(&rough, width, height, 4 * width as usize);
    let blocks: Vec<[[u8; 4]; 16]> = (0..64)
        .flat_map(|n| {
            [&smooth, &rough].map(|image| block_at(image, width, 4 * (n % 8), 4 * (n / 8)))
        })
        .collect();
    let empty = measure::Ranked {
        choice: Choice::all().next().expect("a choice"),
        predicted: 0.0,
        parts: [measure::Part::default(); 3],
    };
    // How many choices of two subsets `tuning`'s lists for the blocks hold.
    let twos = |tuning: &Tuning| -> usize {
        let mut twos = 0;
        let mut ranked = vec![empty; measure::CHOICES];
        for block in &blocks {
            let count = measure::rank(block, Metric::Uniform, tuning, &mut ranked);
            assert!(count > 0, "{tuning:?}");
            twos += ranked[..count]
                .iter()
                .filter(|ranked| matches!(ranked.choice.mode().number(), 1 | 3 | 7))
                .count();
        }
        twos
    };
    for shortlist in [Shortlist::Sign(0), Shortlist::Shape(0), Shortlist::Proxy(0)] {
        for base in [Tuning::DEFAULT, Tuning::FAST] {
            let tuning = Tuning { shortlist, ..base };
            assert_eq!(twos(&tuning), 0, "{shortlist:?}");
            let one = Tuning {
                shortlist: match shortlist {
                    Shortlist::Sign(_) => Shortlist::Sign(1),
                    Shortlist::Shape(_) => Shortlist::Shape(1),
                    _ => Shortlist::Proxy(1),
                },
                ..base
            };
            assert!(twos(&one) > 0, "{shortlist:?}");
            let _ = measure::predict_all(&blocks, Metric::Uniform, &tuning, true);
            for effort in [Effort::Fast, Effort::Default] {
                let mut out = blocks_of(width, height);
                measure::encode_at(pixels, &mut out, Metric::Uniform, effort, &tuning)
                    .expect("sizes that agree");
            }
        }
    }
}

/// An encode of `rgba`, `width` by `height`, at `effort`, for the pass for
/// size to rewrite.
fn given(rgba: &[u8], width: u32, height: u32, effort: Effort) -> Vec<u8> {
    let pixels = Pixels::rgba8(rgba, width, height, 4 * width as usize);
    let mut blocks = blocks_of(width, height);
    Encoder::new(Settings::new(effort))
        .encode(pixels, &mut blocks)
        .expect("sizes that agree");
    blocks
}

/// The blocks the pass for size under `rdo` writes from `given`, an
/// encode of `rgba`, `width` by `height`, at each level the machine has,
/// which all agree.
fn rewritten(
    rgba: &[u8],
    width: u32,
    height: u32,
    given: &[u8],
    metric: Metric,
    rdo: &Rdo,
) -> Vec<u8> {
    let pixels = Pixels::rgba8(rgba, width, height, 4 * width as usize);
    let mut first: Option<Vec<u8>> = None;
    for level in Level::available() {
        let mut blocks = given.to_vec();
        measure::rdo_at(level, pixels, &mut blocks, metric, rdo)
            .expect("a level the machine has")
            .expect("sizes that agree");
        match &first {
            Some(first) => assert!(*first == blocks, "{level:?} {rdo:?}"),
            None => first = Some(blocks),
        }
    }
    first.expect("a level")
}

#[test]
fn a_run_longer_than_a_block_is_never_found_at_any_level() {
    let (width, height) = (24, 20);
    let rgba = photo(width, height);
    let given = given(&rgba, width, height, Effort::Fast);
    // A lambda at which a block of the one before or above, whole, is
    // worth its error where a run of it is found.
    let run = |min_match| {
        let rdo = Rdo {
            min_match,
            ..Rdo::new(1000.0)
        };
        rewritten(&rgba, width, height, &given, Metric::Uniform, &rdo)
    };
    let none = run(17);
    for min_match in [18, 32, 33, 64, 200, u8::MAX] {
        assert!(run(min_match) == none, "{min_match}");
    }
    // Runs a block long are found.
    assert!(run(16) != none);
}

#[test]
fn a_slack_or_growth_past_any_error_is_held_at_the_most_a_u64_holds() {
    let (width, height) = (24, 20);
    let rgba = harsh(width, height);
    let given = given(&rgba, width, height, Effort::Default);
    for metric in [Metric::Uniform, Metric::Perceptual] {
        // A guard that allows any error is none.
        let free = rewritten(&rgba, width, height, &given, metric, &Rdo::new(2.0));
        // A slack that allows any growth, where there is error to grow.
        let slack = Rdo {
            slack: Some(1e300),
            ..Rdo::new(2.0)
        };
        let slack = rewritten(&rgba, width, height, &given, metric, &slack);
        for (share, growth) in [(1e300, 1e300), (f64::MAX, f64::INFINITY)] {
            let guard = Some(Guard {
                growth,
                floor: u64::MAX,
                mean: growth,
            });
            let rdo = Rdo {
                guard,
                ..Rdo::new(2.0)
            };
            let guarded = rewritten(&rgba, width, height, &given, metric, &rdo);
            assert!(guarded == free, "{metric:?} {growth}");
            let rdo = Rdo {
                slack: Some(share),
                guard,
                ..Rdo::new(2.0)
            };
            let both = rewritten(&rgba, width, height, &given, metric, &rdo);
            assert!(both == slack, "{metric:?} {share} {growth}");
        }
    }
}

#[test]
fn bits_at_their_bound_price_alike_at_every_level() {
    let (width, height) = (24, 20);
    let rgba = photo(width, height);
    let given = given(&rgba, width, height, Effort::Fast);
    for min_match in [1, 4, 16] {
        let rdo = Rdo {
            match_bits: MOST_BITS,
            literal_bits: MOST_BITS,
            min_match,
            ..Rdo::new(1e-6)
        };
        let _ = rewritten(&rgba, width, height, &given, Metric::Uniform, &rdo);
    }
}

#[test]
#[should_panic(expected = "a byte and a stretch priced at 16777216 bits at most")]
fn bits_past_their_bound_are_refused() {
    let rgba = photo(8, 8);
    let mut blocks = given(&rgba, 8, 8, Effort::Fast);
    let pixels = Pixels::rgba8(&rgba, 8, 8, 32);
    let rdo = Rdo {
        match_bits: MOST_BITS + 1,
        ..Rdo::new(1.0)
    };
    let _ = measure::rdo(pixels, &mut blocks, Metric::Uniform, &rdo);
}

// The long sweeps: the fits of a plane against brute force, on made-up
// planes. They are ignored by default, and take seconds in the ci profile,
// where CI runs them: with the hooks, a release build of the library takes
// more memory than its runner has (CONTRIBUTING.md). The plane fit's unit
// tests hold the same on fewer planes.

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

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }
}

/// The shape of mode `mode`'s colours, with alpha where the mode has it
/// beside them.
const fn colors(mode: usize, index_bits: u8) -> Shape {
    Shape {
        mode: Mode::ALL[mode],
        lone: false,
        opaque: false,
        index_bits,
    }
}

/// The shape of mode `mode`'s lone channel.
const fn lone(mode: usize, index_bits: u8) -> Shape {
    Shape {
        lone: true,
        ..colors(mode, index_bits)
    }
}

/// Every shape of plane with two-bit indices the modes have: mode 2's and
/// mode 3's, modes 4's and 5's colours and lone channels, and mode 7's,
/// alone and under an opaque block's alpha.
const TWO_BIT: [Shape; 8] = [
    colors(2, 2),
    colors(3, 2),
    colors(4, 2),
    lone(4, 2),
    colors(5, 2),
    lone(5, 2),
    colors(7, 2),
    Shape {
        opaque: true,
        ..colors(7, 2)
    },
];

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

/// The cluster fit that fits `kept` cuts, the best of `ranked` ranked
/// again where that is not 0.
fn keeping(kept: usize, ranked: u8) -> Cluster {
    Cluster {
        kept,
        ranked: [ranked; 4],
        ..Cluster::DEFAULT
    }
}

/// How a fit does on some planes against the least error brute force finds
/// for each.
#[derive(Clone, Copy, Debug, Default)]
struct Against {
    /// The fit's error, summed over the planes.
    fitted: u64,
    /// The least error, summed.
    least: u64,
    /// The planes the fit brings to the least or under it.
    at_least: usize,
    /// Those it brings under it.
    under: usize,
}

impl Against {
    /// Sums what `fit` makes of each of `planes`, given with its least
    /// error.
    fn of(planes: &[(SubsetPlane, u64)], fit: impl Fn(&SubsetPlane) -> u64) -> Self {
        let mut sums = Self::default();
        for (plane, least) in planes {
            let fitted = fit(plane);
            sums.fitted += fitted;
            sums.least += least;
            sums.at_least += usize::from(fitted <= *least);
            sums.under += usize::from(fitted < *least);
        }
        sums
    }

    /// Whether the fit's error is at most `most` thousandths of the least,
    /// and at it or under in `fewest` planes or more.
    fn within(&self, most: u64, fewest: usize) -> bool {
        1000 * self.fitted <= most * self.least && self.at_least >= fewest
    }
}

/// The least error of every assignment of two-bit indices to `plane`'s
/// pixels, each with its least-squares endpoints, quantised.
fn least_of_every_assignment(plane: &SubsetPlane) -> u64 {
    let mut indices = [0u8; 16];
    let mut least = u64::MAX;
    loop {
        least = least.min(plane.with_indices(&indices));
        let Some(at) = (0..plane.pixels()).find(|&at| indices[at] < 3) else {
            return least;
        };
        indices[..at].fill(0);
        indices[at] += 1;
    }
}

#[test]
#[ignore = "minutes unoptimised: run it in the ci profile"]
fn small_subsets_against_every_assignment_at_length() {
    let mut random = Random(5);
    for shape in TWO_BIT {
        // Planes of 2 to 6 pixels: up to 4,096 assignments each.
        let planes: Vec<(SubsetPlane, u64)> = (0..400)
            .map(|round| {
                let count = 2 + round as usize % 5;
                let plane = SubsetPlane::of(shape, &pixels(&mut random, round, count));
                let least = least_of_every_assignment(&plane);
                (plane, least)
            })
            .collect();
        // The reference fit searches the stored values, which can beat any
        // assignment's own endpoints: measured when this was written, at
        // the least or under it in sum for every shape, and in 393 planes
        // or more of each 400.
        let reference = Against::of(&planes, SubsetPlane::reference);
        let found = format!("{shape:?}: the reference fit, {reference:?}");
        println!("{found}");
        assert!(reference.within(1000, 390), "{found}");
        // The cluster fit, by how many cuts it fits and how many it ranks
        // again first, and a little past the worst shape measured when
        // this was written: 7.29 times the least and 158 planes at it,
        // 1.117 and 313, 1.008 and 374, 1.037 and 241, 1.018 and 308.
        for (kept, ranked, most, fewest) in [
            (1, 0, 7500, 150),
            (4, 0, 1130, 305),
            (16, 0, 1012, 365),
            (1, 16, 1045, 230),
            (2, 16, 1025, 300),
        ] {
            let cluster = Against::of(&planes, |plane| plane.cluster(&keeping(kept, ranked)));
            let found = format!("{shape:?}: {kept} kept of {ranked} ranked, {cluster:?}");
            println!("{found}");
            assert!(cluster.within(most, fewest), "{found}");
        }
    }
}

/// The least error any endpoints give `plane`, of one channel and of
/// `shape`, by trying every pair of stored values.
fn least_of_any_endpoints(shape: Shape, plane: &SubsetPlane) -> u64 {
    assert!(shape.lone);
    let most = u8::MAX >> (8 - shape.mode.alpha_bits());
    let mut least = u64::MAX;
    for low in 0..=most {
        for high in low..=most {
            let ends = [[low, 0, 0, 0], [high, 0, 0, 0]];
            least = least.min(plane.with_ends(ends, [0; 2]));
        }
    }
    least
}

#[test]
#[ignore = "a minute unoptimised: run it in the ci profile"]
fn a_plane_of_one_channel_against_any_endpoints_at_length() {
    // Mode 4's lone channel and mode 5's, which has 32,896 pairs of
    // endpoints a plane.
    for (shape, seed) in [(lone(4, 2), 10), (lone(5, 2), 12)] {
        let mut random = Random(seed);
        let planes: Vec<(SubsetPlane, u64)> = (0..400)
            .map(|round| {
                let count = 1 + random.below(16) as usize;
                let plane = SubsetPlane::of(shape, &pixels(&mut random, round, count));
                let least = least_of_any_endpoints(shape, &plane);
                (plane, least)
            })
            .collect();
        // A little past the worse shape measured when this was written:
        // 3.083 times the least and 239 planes at it, and 1.884 and 270
        // refined; then, refined or not, 1.005 and 333, 1.004 and 338,
        // 1.006 and 312, 1.005 and 325.
        for (kept, ranked, refine, most, fewest) in [
            (1, 0, false, 3200, 230),
            (1, 0, true, 1950, 260),
            (4, 0, false, 1008, 325),
            (4, 0, true, 1008, 325),
            (16, 0, false, 1007, 330),
            (16, 0, true, 1007, 330),
            (1, 16, false, 1009, 305),
            (1, 16, true, 1009, 305),
            (2, 16, false, 1008, 315),
            (2, 16, true, 1008, 315),
        ] {
            let how = Cluster {
                refine,
                ..keeping(kept, ranked)
            };
            let cluster = Against::of(&planes, |plane| plane.cluster(&how));
            let found =
                format!("{shape:?}: {kept} kept of {ranked} ranked, refined {refine}, {cluster:?}");
            println!("{found}");
            assert_eq!(cluster.under, 0, "better than any endpoints: {found}");
            assert!(cluster.within(most, fewest), "{found}");
        }
    }
}

/// The pixels of plane `n` of one channel: noise over a span, a ramp, or
/// two values with noise.
fn one_channel(random: &mut Random, n: u64) -> Vec<[u8; 4]> {
    let count = 1 + random.below(16) as usize;
    let (base, span) = (random.below(200) as i32, 1 + random.below(56) as i32);
    (0..count)
        .map(|at| {
            let r = random.next();
            let value = match n % 3 {
                0 => base + (r % span as u64) as i32,
                1 => base + span * at as i32 / count as i32 + (r % 3) as i32,
                _ => base + span * (r & 1) as i32 + (r >> 1 & 3) as i32,
            };
            [value.clamp(0, 255) as u8, 0, 0, 0]
        })
        .collect()
}

#[test]
#[ignore = "a minute unoptimised: run it in the ci profile"]
fn a_plane_of_one_channel_is_fitted_nearly_as_well_as_any_endpoints_at_length() {
    // Mode 4's lone channel with three-bit indices and with two, and mode
    // 5's, which has 32,896 pairs of endpoints a plane. Measured when the
    // fit's constants were set: 3062 against 3060, 11936 against 11934
    // and 9008 against 9007, the least itself in 398 or 399 planes of
    // each 400.
    for (shape, seed) in [(lone(4, 3), 13), (lone(4, 2), 14), (lone(5, 2), 16)] {
        let mut random = Random(seed);
        let planes: Vec<(SubsetPlane, u64)> = (0..400)
            .map(|n| {
                let plane = SubsetPlane::of(shape, &one_channel(&mut random, n));
                let least = least_of_any_endpoints(shape, &plane);
                (plane, least)
            })
            .collect();
        let reference = Against::of(&planes, SubsetPlane::reference);
        let found = format!("{shape:?}: the reference fit, {reference:?}");
        println!("{found}");
        assert_eq!(reference.under, 0, "better than any endpoints: {found}");
        assert!(reference.within(1002, 395), "{found}");
    }
}
