//! The scale against the reference decoder's fractions, and the error
//! against sums made by hand.

use crate::testing::fresh;

use super::{Source, Values};
use crate::bc7::block::tests::Random;
use crate::profile::Profile;
use crate::rgtc::block::Block;
use crate::rgtc::palette;
use crate::rgtc::reference;

pub(crate) const SOURCES: [Source; 4] = [
    Source::Unorm8,
    Source::Snorm8,
    Source::Unorm16,
    Source::Snorm16,
];

/// `value` as a number on the scale of `source`, by the decoder's own
/// fraction.
pub(crate) fn on_scale(source: Source, value: palette::Value) -> i32 {
    let most = i64::from(source.scale().most);
    let (num, den) = (i64::from(value.num), i64::from(value.den));
    assert_eq!(num * most % den, 0, "{value:?} is whole for {source:?}");
    (num * most / den) as i32
}

#[test]
fn every_palette_is_the_reference_decoders() {
    for source in SOURCES {
        let signed = source.signed();
        for ends in (0..=u16::MAX).map(u16::to_le_bytes) {
            let expected = if signed {
                palette::signed(Profile::Exact, ends[0], ends[1])
            } else {
                palette::unsigned(Profile::Exact, ends[0], ends[1])
            };
            let mode = Block {
                ends,
                codes: [0; 16],
            }
            .mode(signed);
            let read = if signed {
                ends.map(palette::signed_end)
            } else {
                ends.map(i32::from)
            };
            assert_eq!(
                source.scale().palette(mode, read),
                expected.map(|value| on_scale(source, value)),
                "{source:?} between {ends:?}"
            );
        }
    }
}

#[test]
fn every_value_of_a_source_is_its_fraction_of_the_scale() {
    for source in SOURCES {
        let (top, most) = (source.top(), i64::from(source.scale().most));
        let least = if source.signed() { -top - 1 } else { 0 };
        for value in least..=top {
            let values = Values::new(source, [value; 16], [1; 16]);
            let (found, _) = values.counted().next().expect("a value that counts");
            // The least signed number of a width means the one over it.
            let meant = i64::from(value.max(-top));
            assert_eq!(
                i64::from(found) * i64::from(top),
                meant * most,
                "{value} of {source:?}"
            );
        }
    }
}

#[test]
fn steps_are_exact_where_whole_and_give_every_value_back() {
    for source in SOURCES {
        let ends = source.scale().ends[1];
        for value in -source.top()..=source.top() {
            if value < 0 && !source.signed() {
                continue;
            }
            let step = source.step(value);
            if value * ends % source.top() == 0 {
                let whole = value * ends / source.top();
                assert_eq!(
                    step.to_bits(),
                    (whole as f32).to_bits(),
                    "{value} of {source:?}"
                );
            }
            let back = (step * (1.0 / source.per_step())).round();
            assert_eq!(back as i32, value, "{value} of {source:?}");
        }
    }
}

#[test]
fn an_error_is_the_sum_over_the_pixels_of_what_the_decoder_reads() {
    let mut random = Random(fresh(510));
    for source in SOURCES {
        let top = i64::from(source.top());
        for _ in 0..4_000 {
            let raw: [i32; 16] = core::array::from_fn(|_| {
                let value = random.below(top as u64 + 1) as i32;
                if source.signed() && random.below(2) == 1 {
                    -value
                } else {
                    value
                }
            });
            let weights =
                (u128::from(random.next()) << 64 | u128::from(random.next())).to_le_bytes();
            let bytes = random.next().to_le_bytes();
            let decoded = reference::channel(Profile::Exact, source.signed(), &bytes);
            // In units of the value's step by the fraction's denominator.
            let scale = i128::from(source.scale().most);
            let expected: i128 = (0..16)
                .map(|pixel| {
                    let (num, den) = (decoded[pixel].num, decoded[pixel].den);
                    let whole = i128::from(top) * i128::from(den);
                    let apart = i128::from(raw[pixel]) * i128::from(den)
                        - i128::from(num) * i128::from(top);
                    let apart = apart * scale;
                    assert_eq!(apart % whole, 0);
                    i128::from(weights[pixel]) * (apart / whole).pow(2)
                })
                .sum();
            let values = Values::new(source, raw, weights);
            let found = values.error(&Block::parse(&bytes));
            assert_eq!(i128::from(found), expected, "{values:?} as {bytes:?}");
        }
    }
}

#[test]
fn the_greatest_error_there_is_fits() {
    // Every value the greatest, and every pixel decoded to the least.
    for source in SOURCES {
        let end = if source.signed() { -127_i8 as u8 } else { 0 };
        let block = Block {
            ends: [end; 2],
            codes: [0; 16],
        };
        let values = Values::new(source, [source.top(); 16], [255; 16]);
        let scale = source.scale();
        let apart = (i128::from(scale.most) - i128::from(scale.least)).pow(2);
        let expected = 16 * 255 * apart;
        assert_eq!(i128::from(values.error(&block)), expected, "{source:?}");
        assert!(expected < 1 << 63, "{source:?}");
    }
}
