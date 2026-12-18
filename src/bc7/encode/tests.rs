//! The encoder's frames: an encode fits a main thread's stack, in an
//! unoptimised build too.

use std::format;
use std::vec;
use std::vec::Vec;

use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::bc7::encode::weigh::Weigh;
use crate::bc7::encode::{Effort, Encoder, Settings};
use crate::pixels::Pixels;

/// Half the stack of a Windows program's main thread.
const HALF_MAIN_STACK: usize = 512 * 1024;

/// An encode with the reference effort, and one told each mode, fit in
/// half the stack of a Windows program's main thread unoptimised, where
/// a frame holds every value its function ever names. The fit ranks cuts
/// by a function that calls itself once an index, sixteen deep in mode 6,
/// and its search holds a few kilobytes of sums.
#[test]
fn encodes_in_every_mode_fit_a_main_threads_stack() {
    std::thread::Builder::new()
        .stack_size(HALF_MAIN_STACK)
        .spawn(|| {
            // Noise with alpha, which nothing solves early, seven pixels
            // by six: four blocks, with both cut edges.
            let mut state = 9u64;
            let rgba: Vec<u8> = (0..4 * 7 * 6)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    (state >> 56) as u8
                })
                .collect();
            let pixels = Pixels::rgba8(&rgba, 7, 6, 28);
            let encoder = Encoder::new(Settings::new(Effort::Reference));
            let mut blocks = [0u8; 64];
            for mode in Mode::ALL {
                let choice = Choice::of_mode(mode).last().expect("a mode has choices");
                encoder
                    .job(pixels, &mut blocks)
                    .choices(&[choice; 4])
                    .encode()
                    .expect("sizes that agree");
            }
            encoder
                .encode(pixels, &mut blocks)
                .expect("sizes that agree");
        })
        .expect("a thread starts")
        .join()
        .expect("the encodes fit the stack");
}

/// An encode with each effort that takes its blocks in batches through
/// vector code, the lean efforts, [`Effort::Fast`] and [`Effort::Default`],
/// and one that encodes every block again with [`Effort::Default`], fits
/// half the stack of a Windows program's main thread unoptimised at every
/// level of vector code, and the whole of it at the scalar fallback: its
/// batch of blocks, the blocks gathered to encode again, and the frames of
/// its vector code, where every value a function names is kept and a
/// vector of sixteen lanes is many narrower ones, or at the fallback
/// sixteen of everything.
#[test]
fn lean_encodes_fit_a_main_threads_stack() {
    // Noise, and noise with alpha, which nothing settles early: more
    // blocks than a batch holds, with cut edges.
    let (width, height) = (70, 37);
    let mut state = 5u64;
    let rgba: Vec<u8> = (0..4 * width * height)
        .map(|at| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let alpha = at % 4 == 3 && at / (4 * width) < height / 2;
            if alpha { 255 } else { (state >> 56) as u8 }
        })
        .collect();
    for level in crate::decode::every_level() {
        let fallback = matches!(level, fearless_simd::Level::Fallback(_));
        let stack = if fallback {
            2 * HALF_MAIN_STACK
        } else {
            HALF_MAIN_STACK
        };
        let rgba = &rgba;
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(stack)
                .spawn_scoped(scope, move || {
                    // Each encode says what it runs before it starts, on
                    // stderr, which nothing holds back: a test that
                    // overflows its stack aborts, and its last line names
                    // the encode that did.
                    std::eprintln!("{level:?} on a thread of {} KB", stack / 1024);
                    let pixels = Pixels::rgba8(rgba, width as u32, height as u32, 4 * width);
                    let mut blocks = vec![0u8; 16 * width.div_ceil(4) * height.div_ceil(4)];
                    let again = Settings::new(Effort::Fastest)
                        .with_threshold(0)
                        .with_escalation(Effort::Default);
                    for settings in [
                        Settings::new(Effort::Fastest),
                        Settings::new(Effort::Faster),
                        Settings::new(Effort::Fast),
                        Settings::new(Effort::Default),
                        again,
                    ] {
                        let encoder = Encoder {
                            level: Some(level),
                            ..Encoder::new(settings)
                        };
                        std::eprintln!("  {settings:?}");
                        encoder
                            .encode(pixels, &mut blocks)
                            .expect("sizes that agree");
                    }
                    // Default with colour counted by what shows, whose
                    // Scaled planes have frames of their own.
                    std::eprintln!("  Default, colour counted by what shows");
                    let (chunks, _) = blocks.as_chunks_mut::<16>();
                    crate::bc7::encode::analytic::predict::encode_listed_visible(
                        level,
                        &pixels,
                        chunks,
                        width.div_ceil(4),
                        &Weigh::of(crate::Metric::Uniform, Effort::Default),
                        crate::bc7::encode::visible::Visible::Root,
                        false,
                    );
                })
                .expect("a thread starts")
                .join()
                .expect("the encodes fit the stack");
        });
    }
}

/// Weights a power of two times others, read in a unit that much larger,
/// make the blocks the others make, of the same modes, at an error that
/// power times theirs: every threshold an effort works to is read in the
/// uniform metric's units, whatever units its weights are in. Each effort
/// at every level, on noise, ramps and flat colour with alpha opaque, soft
/// and cut out, and with weights whose sum the lanes of the fit hold and
/// past it, an opaque block's apart from the others' too.
#[test]
fn weights_in_a_larger_unit_make_the_same_blocks() {
    let (width, height) = (44, 36);
    let mut state = 3u64;
    let mut rgba = Vec::with_capacity(4 * width * height);
    for y in 0..height {
        for x in 0..width {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let noise = (state >> 32).to_le_bytes();
            let ramp = (8 * x + 3 * y) as u8;
            let pixel = match (x / 11 + y / 9) % 4 {
                0 => [noise[0], noise[1], noise[2], 255],
                1 => [ramp, ramp / 2 + noise[0] % 9, 200 - ramp / 4, 255],
                2 => [90 + noise[1] % 5, 140, 60 + noise[2] % 3, (40 * x) as u8],
                _ => [ramp, noise[2], 30, if noise[3] < 128 { 0 } else { 255 }],
            };
            rgba.extend_from_slice(&pixel);
        }
    }
    let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
    let tiny = Pixels::rgba8(&rgba[..4 * 8], 4, 2, 16);
    let blocks_of = |pixels: &Pixels<'_>| 16 * pixels.width.div_ceil(4) * pixels.height.div_ceil(4);
    for effort in [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
        Effort::Reference,
    ] {
        let (pixels, levels): (_, Vec<_>) = if effort == Effort::Reference {
            (tiny, vec![crate::decode::best()])
        } else {
            (pixels, crate::decode::every_level().collect())
        };
        // Weights all 1 but an opaque block's, apart.
        let apart = Weigh {
            opaque: [1, 2, 1, 1],
            ..Weigh::weights([1; 4])
        };
        for (weigh, shifts) in [
            (Weigh::weights([1; 4]), 1..=6),
            (Weigh::weights([3, 5, 1, 2]), 1..=5),
            (Weigh::weights([2, 1, 1, 0]), 1..=6),
            (apart, 1..=6),
        ] {
            for level in levels.iter().copied() {
                let made = |weigh: Weigh| {
                    let encoder = Encoder {
                        counted: weigh,
                        weigh,
                        level: Some(level),
                        ..Encoder::new(Settings::new(effort))
                    };
                    let mut blocks = vec![0u8; blocks_of(&pixels) as usize];
                    let report = encoder
                        .encode(pixels, &mut blocks)
                        .expect("sizes that agree");
                    (blocks, report)
                };
                let (expected, report) = made(weigh);
                for shift in shifts.clone() {
                    let (blocks, at) = made(Weigh {
                        weights: weigh.weights.map(|weight| weight << shift),
                        opaque: weigh.opaque.map(|weight| weight << shift),
                        shift,
                        factor: 1,
                    });
                    let what = format!("{effort:?} at {level:?}, {weigh:?} by 2^{shift}");
                    assert!(blocks == expected, "{what}");
                    assert_eq!(at.error, report.error << shift, "{what}");
                    assert_eq!(at.worst, report.worst << shift, "{what}");
                    assert_eq!(at.modes, report.modes, "{what}");
                }
            }
        }
    }
}
