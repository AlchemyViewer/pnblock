//! What the reference effort promises of any block, by the reference decoder.

use std::vec::Vec;

use super::best;
use crate::bc6h::encode::Fitted;
use crate::bc6h::encode::input::MOST;
use crate::bc6h::encode::texels::Texels;
use crate::bc6h::fields::Fields;
use crate::bc6h::palette::bits;
use crate::bc6h::reference;
use crate::bc6h::tables::MODES;
use crate::bc7::block::tests::Random;
use crate::bptc::PARTITIONS2;
use crate::testing::fresh;

/// Blocks of every kind, unsigned and signed, `count` of each kind, and what
/// each is.
pub(crate) fn blocks(random: &mut Random, count: usize) -> Vec<(Texels, &'static str)> {
    let mut all = Vec::new();
    for signed in [false, true] {
        let least = if signed { -i32::from(MOST) } else { 0 };
        let value = |v: i32| v.clamp(least, i32::from(MOST)) as i16;
        let any =
            |random: &mut Random| least + random.below((i32::from(MOST) - least + 1) as u64) as i32;
        for _ in 0..count {
            let mut add = |name, pixels: [[i16; 3]; 16]| {
                all.push((Texels::uniform(&pixels, signed), name));
            };
            add(
                "noise",
                [(); 16].map(|()| [(); 3].map(|()| value(any(random)))),
            );
            let (a, b) = ([(); 3].map(|()| any(random)), [(); 3].map(|()| any(random)));
            add(
                "two colours",
                [(); 16].map(|()| if random.below(2) == 0 { a } else { b }.map(value)),
            );
            let spread = 1 + random.below(2000) as i32;
            add(
                "near one colour",
                [(); 16].map(|()| {
                    a.map(|v| value(v + random.below(spread as u64) as i32 - spread / 2))
                }),
            );
            add(
                "a gradient",
                core::array::from_fn(|pixel| {
                    let t = (pixel % 4 + pixel / 4) as i32;
                    core::array::from_fn(|c| value(a[c] + (b[c] - a[c]) * t / 6))
                }),
            );
            add(
                "the ends of the range",
                [(); 16].map(|()| {
                    [(); 3]
                        .map(|()| [least, 0, 1, i32::from(MOST)][random.below(4) as usize] as i16)
                }),
            );
            add("one colour", [a.map(value); 16]);
            // Each part a gradient of its own, which no one line runs through.
            let partition = random.below(32) as usize;
            let (c, d) = ([(); 3].map(|()| any(random)), [(); 3].map(|()| any(random)));
            add(
                "two parts",
                core::array::from_fn(|pixel| {
                    let first = PARTITIONS2[partition][pixel] == 0;
                    let (from, to) = if first { (a, b) } else { (c, d) };
                    core::array::from_fn(|c| value(from[c] + (to[c] - from[c]) * pixel as i32 / 15))
                }),
            );
            add(
                "one colour but for a pixel",
                core::array::from_fn(|pixel| if pixel == 11 { b } else { a }.map(value)),
            );
        }
    }
    all
}

/// Holds `fitted` to what any block an encode makes is held to: its bytes
/// are its fields, nothing decodes past the format's greatest value, and the
/// error is what the decoder makes of it.
pub(crate) fn checked(texels: &Texels, fitted: &Fitted) {
    let bytes = fitted.fields.pack();
    assert_eq!(Fields::parse(&bytes), Some(fitted.fields));
    let mut error = 0.0;
    for (pixel, decoded) in reference::texels(&bytes, texels.signed).iter().enumerate() {
        for (channel, &half) in decoded[..3].iter().enumerate() {
            let magnitude = i32::from(half & 0x7FFF);
            assert!(magnitude <= i32::from(MOST), "{half:#06x} of {fitted:?}");
            let value = if half >> 15 == 1 {
                -magnitude
            } else {
                magnitude
            };
            assert_eq!(bits(value), half);
            error += texels.error(channel, pixel, value);
        }
    }
    assert!(
        (error - fitted.error).abs() <= 1e-9 * error,
        "{error} is not {}",
        fitted.error
    );
}

#[test]
fn every_block_keeps_its_promises() {
    let mut random = Random(fresh(68));
    for (texels, name) in blocks(&mut random, 1) {
        let fitted = best(&texels);
        checked(&texels, &fitted);
        if name == "two parts" {
            assert_eq!(MODES[fitted.fields.row].subsets(), 2, "{fitted:?}");
        }
        if name == "one colour" {
            assert!(fitted.error <= 0.0, "{fitted:?}");
        }
    }
}

/// A pixel that doesn't count changes no block, whatever its values.
#[test]
fn a_pixel_of_no_weight_has_no_say() {
    // The search is near the best and not sure of it, so of any blocks at all
    // this holds as a rule: these are chosen.
    let mut random = Random(69);
    for (texels, name) in blocks(&mut random, 1) {
        // Its values are still among those the search begins from, so it may
        // end elsewhere, but as a rule about as well.
        let mut without = texels;
        for weights in &mut without.weights {
            weights[5] = 0.0;
        }
        let (all, fitted) = (best(&texels), best(&without));
        checked(&without, &fitted);
        assert!(
            fitted.error <= all.error * 1.01 + 1.0,
            "{name}: {} for {}",
            fitted.error,
            all.error
        );
    }
}

/// Weights a channel each: by those that count red alone, red is coded no
/// worse than where all three count.
#[test]
fn a_channel_that_alone_counts_is_coded_the_better() {
    // As a rule, and of these blocks.
    let mut random = Random(70);
    for (texels, name) in blocks(&mut random, 1) {
        let mut red = texels;
        red.weights[1] = [0.0; 16];
        red.weights[2] = [0.0; 16];
        let (alone, all) = (best(&red), red.measured(best(&texels).fields));
        checked(&red, &alone);
        assert!(
            alone.error <= all.error * 1.01 + 1.0,
            "{name}: {} for {}",
            alone.error,
            all.error
        );
    }
}

/// The bytes of some blocks, the same on every machine.
#[test]
fn every_machine_makes_the_same_blocks() {
    let mut random = Random(71);
    let mut digest = 0xCBF2_9CE4_8422_2325u64;
    for (mut texels, _) in blocks(&mut random, 1) {
        for _ in 0..2 {
            for byte in best(&texels).fields.pack() {
                digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3);
            }
            // And by weights that are no whole numbers.
            for (n, weight) in texels.weights.as_flattened_mut().iter_mut().enumerate() {
                *weight = 1.0 / (3 + n % 7) as f64;
            }
        }
    }
    assert_eq!(digest, 0x38EF_EC6F_4818_EB1E, "{digest:#018x}");
}
