//! A channel read in vectors against each pixel's byte.

use fearless_simd::dispatch;

use super::of_fours;
use crate::level::every_level;

#[test]
fn each_byte_of_a_pixel_is_read_from_its_place() {
    // No byte is there twice.
    let row: [u8; 256] = core::array::from_fn(|n| (n * 167) as u8);
    for level in every_level() {
        for at in 0..4 {
            let found: [u8; 64] = dispatch!(level, simd => {
                let mut found = [0; 64];
                fearless_simd::prelude::SimdBase::store_array(of_fours(simd, &row, at), &mut found);
                found
            });
            let expected = core::array::from_fn(|pixel| row[4 * pixel + usize::from(at)]);
            assert_eq!(found, expected, "{level:?}, byte {at}");
        }
    }
}
