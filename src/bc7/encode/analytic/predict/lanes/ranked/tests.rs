use super::*;

/// A list in the lanes takes no choice predicted as no number, and
/// keeps the others as though it had not been offered: at every level.
#[test]
fn a_list_takes_no_prediction_of_no_number() {
    for level in crate::level::every_level() {
        fearless_simd::dispatch!(level, simd => no_number_offered(simd));
    }
}

/// [`a_list_takes_no_prediction_of_no_number`] with `simd`'s vectors.
fn no_number_offered<S: Simd>(simd: S) {
    let mut list = Ranked::<S, 2>::new(simd);
    let offers = [
        (1, f32::NAN),
        (2, 5.0),
        (3, f32::NAN),
        (4, 3.0),
        (5, 5.0),
        (6, f32::NAN),
    ];
    for (bits, cost) in offers {
        list.offer(U::splat(simd, bits), F::splat(simd, cost));
    }
    let choices: [[u32; LANES]; 2] = [list.choice[0].into(), list.choice[1].into()];
    let costs: [[f32; LANES]; 2] = [list.cost[0].into(), list.cost[1].into()];
    // The least first, and of two alike the first offered.
    assert_eq!(choices, [[4; LANES], [2; LANES]]);
    assert_eq!(costs, [[3.0; LANES], [5.0; LANES]]);
}
