//! The fit under a measure: what it accounts against the decode, against
//! the fit by weights where the two must agree, and what a pixel that never
//! shows may change.

use proptest::prelude::*;

use super::*;
use crate::bc7::block::Mode;
use crate::bptc;

/// Blocks of every kind the measures care for: noise, a ramp, two colours,
/// and cut-outs whose clear pixels hold colour of their own.
fn blocks() -> impl Strategy<Value = Texels> {
    let rgba = prop_oneof![
        any::<[[u8; 4]; 16]>(),
        (any::<[[u8; 4]; 2]>(), any::<[u8; 16]>()).prop_map(|([low, high], noise)| {
            core::array::from_fn(|pixel| {
                let w = 4 * (pixel as i32 % 4 + pixel as i32 / 4);
                core::array::from_fn(|c| {
                    let (low, high) = (i32::from(low[c]), i32::from(high[c]));
                    let value = ((24 - w) * low + w * high) / 24;
                    (value + i32::from(noise[pixel] % 7) - 3).clamp(0, 255) as u8
                })
            })
        }),
        (any::<[[u8; 4]; 2]>(), any::<u16>()).prop_map(|(two, mask)| {
            core::array::from_fn(|pixel| two[usize::from(mask >> pixel & 1)])
        }),
        (any::<[[u8; 3]; 16]>(), any::<u16>(), any::<u8>()).prop_map(|(color, mask, edge)| {
            core::array::from_fn(|pixel| {
                let alpha = if mask >> pixel & 1 == 0 {
                    0
                } else {
                    edge | 0x80
                };
                let [r, g, b] = color[pixel];
                [r, g, b, alpha]
            })
        }),
        any::<[[u8; 3]; 16]>().prop_map(|color| color.map(|[r, g, b]| [r, g, b, 255])),
    ];
    let mask = prop_oneof![4 => Just(u16::MAX), 1 => 1..=u16::MAX];
    (rgba, mask).prop_map(|(mut rgba, mask)| {
        for (pixel, texel) in rgba.iter_mut().enumerate() {
            if mask >> pixel & 1 == 0 {
                *texel = [0; 4];
            }
        }
        Texels { rgba, mask }
    })
}

/// A form over the colours of three rows, and alpha's weight.
fn form_of(rows: [[i8; 3]; 3], alpha: u16) -> [[i64; 4]; 4] {
    let mut form = [[0i64; 4]; 4];
    for c in 0..3 {
        for d in 0..3 {
            form[c][d] = rows
                .iter()
                .map(|row| i64::from(row[c]) * i64::from(row[d]))
                .sum();
        }
    }
    form[3][3] = i64::from(alpha);
    form
}

/// Any choice.
fn choices() -> impl Strategy<Value = Choice> {
    (0..8u8).prop_flat_map(|mode| {
        let mode = Mode::new(mode).unwrap_or_else(|| unreachable!("modes 0 to 7"));
        let all: std::vec::Vec<Choice> = Choice::of_mode(mode).collect();
        prop::sample::select(all)
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn under_weights_the_fit_by_a_form_is_the_fit_by_weights(
        texels in blocks(),
        choice in choices(),
        weights in prop_oneof![
            3 => Just([1u32; 4]),
            1 => any::<[u8; 4]>().prop_map(|w| w.map(u32::from)),
        ],
    ) {
        let mut form = [[0i64; 4]; 4];
        for c in 0..4 {
            form[c][c] = i64::from(weights[c]);
        }
        let by_weights =
            fit(&texels, choice, (&weights, false), u64::MAX).unwrap_or_else(|| unreachable!());
        let by_form = formed(&texels, choice, &form, None, u64::MAX).unwrap_or_else(|| unreachable!());
        prop_assert_eq!(by_form.block, by_weights.block);
        prop_assert_eq!(by_form.error, by_weights.error);
    }

    #[test]
    fn the_error_a_fit_accounts_is_its_decodes_by_the_definition(
        texels in blocks(),
        choice in choices(),
        rows in any::<[[i8; 3]; 3]>(),
        alpha in 0..2000u16,
        visible in prop_oneof![
            1 => Just(None),
            2 => prop::array::uniform16(prop_oneof![Just(0u8), Just(255u8), any::<u8>()]).prop_map(Some),
        ],
    ) {
        let measure = Measure { form: form_of(rows, alpha), visible };
        let fitted = fit_measured(&texels, choice, &measure, u64::MAX).unwrap_or_else(|| unreachable!());
        let (_, error) = pack_measured(&texels, &fitted.block, &measure);
        prop_assert_eq!(fitted.error, error);
    }

    #[test]
    fn color_that_never_shows_changes_no_block(
        texels in blocks(),
        choice in choices(),
        rows in any::<[[i8; 3]; 3]>(),
        visible in prop::array::uniform16(prop_oneof![2 => Just(0u8), 1 => any::<u8>()]),
        other in any::<[[u8; 3]; 16]>(),
    ) {
        let measure = Measure { form: form_of(rows, 3), visible: Some(visible) };
        let mut changed = texels;
        for (pixel, texel) in changed.rgba.iter_mut().enumerate() {
            if visible[pixel] == 0 && texels.has(pixel) {
                texel[..3].copy_from_slice(&other[pixel]);
            }
        }
        // Colour that never shows can still make a block one colour, or not;
        // and a subset where nothing shows is fitted to the colour it has.
        prop_assume!(texels.solid().is_none() && changed.solid().is_none());
        let m = choice.mode().info();
        let subset_of = bptc::partition(m.subsets, choice.partition());
        for subset in 0..m.subsets {
            let present = (0..16).filter(|&p| subset_of[p] == subset && texels.has(p));
            prop_assume!(present.clone().next().is_none() || present.into_iter().any(|p| visible[p] != 0));
        }
        prop_assume!((0..16).any(|p| texels.has(p) && visible[p] != 0));
        let fitted = fit_measured(&texels, choice, &measure, u64::MAX).unwrap_or_else(|| unreachable!());
        let again = fit_measured(&changed, choice, &measure, u64::MAX).unwrap_or_else(|| unreachable!());
        prop_assert_eq!(fitted.block, again.block);
        prop_assert_eq!(fitted.error, again.error);
    }

    #[test]
    fn a_block_that_shows_in_full_is_fitted_as_without_its_visibility(
        texels in blocks(),
        choice in choices(),
        rows in any::<[[i8; 3]; 3]>(),
    ) {
        let form = form_of(rows, 7);
        let plain = Measure { form, visible: None };
        let seen = Measure { form, visible: Some([255; 16]) };
        let fitted = fit_measured(&texels, choice, &plain, u64::MAX).unwrap_or_else(|| unreachable!());
        let shown = fit_measured(&texels, choice, &seen, u64::MAX).unwrap_or_else(|| unreachable!());
        prop_assert_eq!(shown.block, fitted.block);
        prop_assert_eq!(shown.error, 255 * fitted.error);
    }
}

#[test]
fn the_best_block_under_a_measure_is_no_worse_than_any_choice_fitted_alone() {
    // A cut-out: an opaque corner, the rest clear with colour of its own.
    let mut rgba = [[0u8; 4]; 16];
    for (pixel, texel) in rgba.iter_mut().enumerate() {
        let (x, y) = (pixel % 4, pixel / 4);
        *texel = if x + y < 3 {
            [200 - 10 * x as u8, 40 + 30 * y as u8, 90, 255]
        } else {
            [
                (37 * pixel) as u8,
                (91 * pixel) as u8,
                (13 * pixel) as u8,
                0,
            ]
        };
    }
    let texels = Texels {
        rgba,
        mask: u16::MAX,
    };
    let visible: [u8; 16] =
        core::array::from_fn(|pixel| if pixel % 4 + pixel / 4 < 5 { 255 } else { 0 });
    let measure = Measure {
        form: form_of([[2, 7, 1], [-1, -2, 3], [3, -3, 0]], 50),
        visible: Some(visible),
    };
    let best = crate::bc7::encode::exhaustive::best_measured(&texels, &measure);
    let (_, error) = pack_measured(&texels, &best.block, &measure);
    assert_eq!(best.error, error);
    for mode in [6, 5, 4, 7].into_iter().filter_map(Mode::new) {
        for choice in Choice::of_mode(mode).take(8) {
            let fitted = fit_measured(&texels, choice, &measure, u64::MAX)
                .unwrap_or_else(|| unreachable!("no limit"));
            assert!(best.error <= fitted.error, "{choice:?}");
        }
    }
}
