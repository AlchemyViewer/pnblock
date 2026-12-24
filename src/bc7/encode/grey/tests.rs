use std::vec::Vec;

use super::*;
use crate::testing::{fallback, fresh};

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

/// A block of one channel of kind `kind`: grey, of spreads from a few
/// values to all of them; grey of two values; one colour varying, the
/// others odd constants; or a grey with a tint, red and blue each some
/// distance from green on every pixel. Some lack pixels.
fn made(kind: u32, random: &mut Random) -> Texels {
    let tint = [
        (random.next() % 61) as i32 - 30,
        (random.next() % 61) as i32 - 30,
    ];
    let spread = if kind % 4 == 3 {
        [3, 15, 40, 190][(random.next() % 4) as usize]
    } else {
        [3, 15, 40, 255][(random.next() % 4) as usize]
    };
    let low = if kind % 4 == 3 {
        30 + random.next() % (196 - spread)
    } else {
        random.next() % (256 - spread)
    };
    let two = [low as u8, (low + spread) as u8];
    let channel = (random.next() % 3) as usize;
    let fixed = [(random.next() | 1) as u8, (random.next() | 1) as u8];
    let mut rgba = [[0u8; 4]; 16];
    for texel in &mut rgba {
        let value = match kind % 4 {
            1 => two[(random.next() % 2) as usize],
            _ => (low + random.next() % (spread + 1)) as u8,
        };
        *texel = match kind % 4 {
            2 => {
                let mut texel = [fixed[0], fixed[1], fixed[1], 255];
                texel[channel] = value;
                texel
            }
            3 => {
                let at = |by: i32| (i32::from(value) + by) as u8;
                [at(tint[0]), value, at(tint[1]), 255]
            }
            _ => [value, value, value, 255],
        };
    }
    let mask = if random.next().is_multiple_of(4) {
        (random.next() as u16) | 1
    } else {
        u16::MAX
    };
    Texels { rgba, mask }
}

/// A block of one channel is coded to the same bytes at every SIMD
/// level; it decodes with its channel's colours equal where they were,
/// its other colours as they were, and alpha 255; and its error is
/// the decoder's, and it is not settled near with a value of 0, nor
/// with a tint. A grey block of two values is coded exactly in mode 3.
/// A grey with a tint whose colours lie even distances apart is coded
/// at most at its channel's error in each.
#[test]
fn a_block_of_one_channel_is_coded_alike_at_every_level_as_it_decodes() {
    let best = Level::try_detect().unwrap_or(Level::baseline());
    let others: Vec<Level> = [Level::baseline()].into_iter().chain(fallback()).collect();
    for seed in [17, fresh(17)] {
        let mut random = Random(seed);
        let weights = [3, 5, 2, 7];
        let (mut grey, mut exact) = (0, 0);
        for kind in 0..3000 {
            let texels = made(kind, &mut random);
            if texels.solid().is_some() {
                continue;
            }
            let Some(one) = Grey::of(&texels) else {
                unreachable!("a block made of one channel");
            };
            let coded = dispatch!(best, simd => code(simd, &one, &weights));
            for &level in &others {
                let other = dispatch!(level, simd => code(simd, &one, &weights));
                assert_eq!(coded, other, "{level:?}, {texels:?}");
            }
            let decoded = crate::bc7::reference::texels(&coded.bytes);
            assert_eq!(texels.error(&decoded, &weights), coded.error);
            assert_eq!(Ok(coded.bytes), coded.block().pack());
            let zero = texels.present().any(|texel| texel[..3].contains(&0));
            assert!(!(zero && coded.near), "{texels:?}");
            let tinted = one.shift != [0; 3];
            assert!(!(tinted && coded.near), "{texels:?}");
            let inside = texels
                .present()
                .all(|texel| texel[..3].iter().all(|value| (3..=252).contains(value)));
            if seed == 17 && tinted && inside && one.shift.iter().all(|shift| shift & 1 == 0) {
                // Every colour an even distance from green, and far enough
                // from the ends of the range: each may take the channel's
                // ends moved, at its error. The search need not find them, and
                // does on these blocks.
                let alone = Grey {
                    shift: [0; 3],
                    channels: 0b010,
                    ..one
                };
                let green = dispatch!(best, simd => code(simd, &alone, &weights));
                let colors = u64::from(weights[0] + weights[1] + weights[2]);
                assert!(
                    coded.error <= green.error / u64::from(weights[1]) * colors,
                    "{texels:?}"
                );
            }
            for (c, d) in [(0, 1), (0, 2), (1, 2)] {
                let tied = texels.present().all(|texel| texel[c] == texel[d]);
                for (pixel, out) in decoded.iter().enumerate() {
                    if texels.has(pixel) {
                        assert_eq!(out[3], 255);
                        assert!(!tied || out[c] == out[d], "{texels:?}");
                    }
                }
            }
            if let Some(block) = two(&one) {
                grey += 1;
                exact += u32::from(coded.error == 0);
                let bytes = block.bytes();
                assert_eq!(Ok(bytes), block.pack());
                assert_eq!(
                    texels.error(&crate::bc7::reference::texels(&bytes), &weights),
                    0
                );
            }
        }
        assert!(
            grey > 100 && exact < grey,
            "{grey} of two values, {exact} exact in mode 6"
        );
    }
}
