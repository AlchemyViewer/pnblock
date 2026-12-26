//! When an encode asks rayon for its global pool, in a program of its own:
//! to ask starts it, once for a process.

use pnblock::rayon::ThreadPoolBuilder;
use pnblock::{Effort, PixelFormat, Pixels, bc6h, bc7, rgtc, s3tc};

/// An image too small to share, and one that is refused, start no threads.
#[test]
fn an_encode_that_stays_on_its_thread_starts_no_pool() {
    let rgba = [90u8, 160, 220, 255].repeat(8 * 8);
    let pixels = Pixels::packed(&rgba, 8, 8, PixelFormat::Rgba8);
    let halves = Pixels::packed(&[60; 8 * 8 * 8], 8, 8, PixelFormat::Rgba16f);
    let bc7 = bc7::Encoder::new(bc7::Settings::new(Effort::Default));
    let bc1 = s3tc::Encoder::new(s3tc::Settings::bc1(Effort::Default));
    let bc4 = rgtc::Encoder::new(rgtc::Settings::bc4(Effort::Default));
    let bc6h = bc6h::Encoder::new(bc6h::Settings::bc6h(Effort::Default));
    // The right length, and one that no image takes.
    for (extra, taken) in [(0, true), (1, false)] {
        let mut blocks = [0; 4 * 16 + 1];
        let wide = &mut blocks[..4 * 16 + extra];
        assert_eq!(bc7.job(pixels, wide).parallel().encode().is_ok(), taken);
        assert_eq!(bc6h.job(halves, wide).parallel().encode().is_ok(), taken);
        let narrow = &mut blocks[..4 * 8 + extra];
        assert_eq!(bc1.job(pixels, narrow).parallel().encode().is_ok(), taken);
        assert_eq!(bc4.job(pixels, narrow).parallel().encode().is_ok(), taken);
    }
    // Which fails where the global pool has started.
    let built = ThreadPoolBuilder::new().num_threads(1).build_global();
    assert!(built.is_ok(), "{built:?}");
}
