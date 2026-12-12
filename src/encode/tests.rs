//! The encoder's frames: an encode fits a main thread's stack, in an
//! unoptimised build too.

use std::vec;
use std::vec::Vec;

use crate::block::Mode;
use crate::choice::Choice;
use crate::encode::{Effort, Encoder, Settings};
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
            let encoder = Encoder::new(&Settings::new(Effort::Reference));
            let mut blocks = [0u8; 64];
            for mode in Mode::ALL {
                let choice = Choice::of_mode(mode).last().expect("a mode has choices");
                encoder
                    .encode_as(pixels, &[choice; 4], &mut blocks)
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
        let rgba = &rgba;
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(if fallback {
                    2 * HALF_MAIN_STACK
                } else {
                    HALF_MAIN_STACK
                })
                .spawn_scoped(scope, move || {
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
                            ..Encoder::new(&settings)
                        };
                        encoder
                            .encode(pixels, &mut blocks)
                            .expect("sizes that agree");
                    }
                })
                .expect("a thread starts")
                .join()
                .expect("the encodes fit the stack");
        });
    }
}
