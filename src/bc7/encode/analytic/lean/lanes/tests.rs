use super::*;
use fearless_simd::dispatch;

/// The greatest error a plane's channels can have, weighed by weights
/// that sum to the limit, is the same in 32-bit lanes as in 64 bits,
/// at every level.
#[test]
fn the_greatest_errors_at_the_weights_limit_fit_the_lanes() {
    for level in crate::decode::every_level() {
        dispatch!(level, simd => greatest(simd));
    }
}

fn greatest<S: Simd>(simd: S) {
    let most = F::splat(simd, (16 * 255 * 255) as f32);
    let errors = [most; 4];
    let mut w = [F::splat(simd, 1.0); 4];
    w[0] = F::splat(simd, (NARROW_WEIGHT - 3) as f32);
    let some = M::from_bitmask(simd, 0xFFFF);
    let narrow = by_weight::<S, 4>(&errors, (&w, false, true), some);
    let wide = by_weight::<S, 4>(&errors, (&w, false, false), some);
    assert_eq!(narrow, wide);
    assert_eq!(narrow, [u64::from(NARROW_WEIGHT) * 16 * 255 * 255; LANES]);
}
