//! The measuring hooks on settings past what an encode gives them: each is
//! refused with the panic its docs give, or taken as its docs say, and
//! nothing overflows, as the ci profile, with overflow checks on, holds.
//!
//! They build with the `unstable-measure` feature, which also needs
//! `RUSTFLAGS='--cfg pnblock_unstable'`.
#![cfg(feature = "unstable-measure")]

use pnblock::bc7::{Choice, Encoder, Mode, Settings};
use pnblock::measure::{self, Guard, MOST_BITS, Polish, Rdo, Shortlist, Tuning};
use pnblock::metrics::{self, ALPHA, Color, LUMA, MOST_ROW, Measure};
use pnblock::{Effort, Format, Level, Metric, PixelFormat, Pixels, PixelsMut};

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
