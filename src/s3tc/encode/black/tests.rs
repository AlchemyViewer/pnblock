//! Blocks with black against those without, and the best there are.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::dispatch;

use super::blocks as fitted;
use crate::bc7::block::tests::Random;
use crate::format::Format;
use crate::level::{best as best_level, every_level};
use crate::s3tc::block::Color;
use crate::s3tc::encode::colors::tests::{WEIGHTS, at_an_edge, blocks, decoded_error, whole};
use crate::s3tc::encode::colors::{Colors, Palettes};
use crate::s3tc::encode::exhaustive::best;
use crate::s3tc::encode::fit::{Batch, How, LANES, Plan};

#[test]
fn black_makes_no_block_worse_and_some_better() {
    let mut random = Random(fresh(590));
    let mut better = [0; 4];
    for round in 0..24 {
        let weights = WEIGHTS[round % WEIGHTS.len()];
        let mut texels = Vec::new();
        while texels.len() < LANES {
            let mut kinds = blocks(&mut random, 255);
            // Bright colours of three kinds beside black, and all but black.
            let bright = [(); 3].map(|()| [(); 3].map(|()| 60 + random.below(196) as u8));
            kinds.push(whole(core::array::from_fn(|pixel| match pixel % 4 {
                3 => [random.below(12) as u8; 3],
                kind => bright[kind],
            })));
            kinds.push(whole([[random.below(9) as u8, 3, 1]; 16].map(|mut one| {
                one[1] = random.below(6) as u8;
                one
            })));
            for kind in kinds {
                texels.push(if random.below(4) == 0 {
                    at_an_edge(&mut random, kind)
                } else {
                    kind
                });
            }
        }
        texels.truncate(LANES);
        let colors: Vec<_> = texels
            .iter()
            .map(|texels| Colors::new(texels, weights, Palettes::Black))
            .collect();
        let mut batch = Batch::new();
        batch.put(&colors);
        let how = How {
            weights,
            palettes: Palettes::Black,
            measured: true,
        };
        for (plan, better) in Plan::EVERY.iter().zip(&mut better) {
            let without = dispatch!(best_level(), simd => batch.blocks(simd, plan, &how));
            let with = dispatch!(best_level(), simd => fitted(simd, &batch, plan, &how));
            for (lane, texels) in texels.iter().enumerate() {
                let block = Color::parse(with.block(lane));
                let error = with.errors[lane];
                assert!(
                    error <= without.errors[lane],
                    "{plan:?}, {weights:?}: {texels:?}"
                );
                let decoded = decoded_error(texels, weights, 0, (Format::Bc1Rgb, &block));
                assert_eq!(decoded, error, "{plan:?}, {weights:?}: {texels:?}");
                let three = with.three >> lane & 1 != 0;
                assert_eq!(block.ends[0] <= block.ends[1], three, "{block:?}");
                if error < without.errors[lane] {
                    *better += 1;
                } else {
                    assert_eq!(with.block(lane), without.block(lane), "{texels:?}");
                }
            }
            for level in every_level() {
                let again = dispatch!(level, simd => fitted(simd, &batch, plan, &how));
                for lane in 0..LANES {
                    assert_eq!(again.block(lane), with.block(lane), "{level:?}, {plan:?}");
                }
                assert_eq!((again.errors, again.three), (with.errors, with.three));
            }
        }
        // The reference finds the best block with black too.
        for (lane, colors) in colors.iter().enumerate().take(3) {
            let with = dispatch!(best_level(), simd => fitted(simd, &batch, &Plan::DEFAULT, &how));
            assert!(best(best_level(), colors).error <= with.errors[lane]);
        }
    }
    assert!(better.iter().all(|&better| better > 20), "{better:?}");
}
