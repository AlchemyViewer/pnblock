//! The cut: a block of the image as the planes every batch fits, and the
//! rules that code a block without a fit, as every batch takes them: one
//! colour, one grey channel, two greys, and a grey near enough where the
//! effort takes it.

use fearless_simd::prelude::*;
use fearless_simd::u8x16;

use crate::bc7::block::Mode;
use crate::bc7::encode::Report;
use crate::bc7::encode::grey::{self, Grey};
use crate::encode::color::source::Order;
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;
use crate::pixels::Pixels;

use super::stats::tied;

/// A block as cut: which pixels the image has, a bit each; its one colour
/// where it has one; and otherwise its channels as planes, the pixels the
/// image lacks at nothing.
pub(super) struct Cut<S: Simd> {
    pub(super) mask: u16,
    /// The pixels whose alpha is 0, a bit each, where the planes have it at
    /// 255 as it doesn't count; none where it does.
    pub(super) clear: u16,
    pub(super) solid: Option<[u8; 4]>,
    pub(super) planes: [u8x16<S>; 4],
}

/// Cuts the block whose top left pixel is `left` across and `top` down in
/// `pixels`, as [`Texels::cut`] cuts it, and where `alpha` doesn't count, as
/// [`Texels::weighed`] has it then. A block not of one colour has its planes
/// stored in `x` too; one of one colour may leave `x` as it was.
///
/// A whole block is read as four rows of the image and parted into its
/// channels in vectors: a block's bytes that went through memory again
/// would be read back across the stores that put them there, which waits.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn block<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    left: usize,
    top: usize,
    alpha: bool,
    x: &mut [[u8; 16]; 4],
) -> Cut<S> {
    let mut cut = with_alpha(simd, pixels, left, top, x);
    if !alpha && cut.solid.is_none() {
        // An opaque block, as most are that are encoded so, has nothing to
        // leave out.
        let opaque = cut.planes[3].simd_eq(u8x16::splat(simd, 255));
        if opaque.to_bitmask() as u16 | !cut.mask != u16::MAX {
            (cut.clear, cut.solid) = without_alpha(x, cut.mask);
            cut.planes[3] = u8x16::from_slice(simd, &x[3]);
        }
    }
    cut
}

/// Puts the alpha of a block not of one colour, whose planes are `x` and whose
/// pixels the image has are `mask`, at 255 on every one of those. The pixels
/// whose alpha was 0, and the block's one colour where only its alpha varied.
///
/// Out of line, as few encodes give alpha no weight, and given none of the
/// planes in vectors: an address taken of them would put every encode's
/// through memory.
#[inline(never)]
fn without_alpha(x: &mut [[u8; 16]; 4], mask: u16) -> (u16, Option<[u8; 4]>) {
    let [red, green, blue, alpha] = x;
    // A block's first pixel is always the image's.
    let first = [red[0], green[0], blue[0]];
    let (mut clear, mut one) = (0, true);
    for pixel in 0..16 {
        if mask >> pixel & 1 == 0 {
            continue;
        }
        clear |= u16::from(alpha[pixel] == 0) << pixel;
        alpha[pixel] = 255;
        one &= [red[pixel], green[pixel], blue[pixel]] == first;
    }
    let [red, green, blue] = first;
    (clear, one.then_some([red, green, blue, 255]))
}

/// [`block`] with its alpha as the image has it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn with_alpha<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    left: usize,
    top: usize,
    x: &mut [[u8; 16]; 4],
) -> Cut<S> {
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let order = Order::of(pixels);
    // A whole block of RGBA, as most are: four rows of sixteen bytes.
    if order == Order::Rgba && left + 4 <= width && top + 4 <= height {
        let mut rows = [u8x16::splat(simd, 0); 4];
        for (y, row) in rows.iter_mut().enumerate() {
            let from = (top + y) * pixels.stride + 4 * left;
            *row = u8x16::from_slice(simd, &pixels.data[from..from + 16]);
        }
        return whole_rows(simd, &rows, x);
    }
    // A whole block of RGB: its rows spread to RGBA, and then as RGBA's.
    if order == Order::Rgb && left + 4 <= width && top + 4 <= height {
        let rows = crate::encode::color::texels::rgb_rows(simd, pixels, left, top);
        return whole_rows(simd, &rows, x);
    }
    let texels = Texels::cut(pixels, left, top);
    let mask = texels.mask;
    if let Some(color) = texels.solid() {
        return Cut {
            mask,
            clear: 0,
            solid: Some(color),
            planes: [u8x16::splat(simd, 0); 4],
        };
    }
    let Ok(rgba) = <&[u8; 64]>::try_from(texels.rgba.as_flattened()) else {
        unreachable!("sixteen pixels of four bytes");
    };
    let planes = u8x16::load_four_interleaved(simd, rgba);
    for (plane, x) in planes.iter().zip(x.iter_mut()) {
        plane.store_slice(x);
    }
    Cut {
        mask,
        clear: 0,
        solid: None,
        planes,
    }
}

/// A whole block's four rows of RGBA `rows`, as [`block`] cuts a whole
/// block: its one colour where it has one, and otherwise its channels as
/// planes, stored in `x` too.
#[cfg_attr(not(debug_assertions), inline(always))]
fn whole_rows<S: Simd>(simd: S, rows: &[u8x16<S>; 4], x: &mut [[u8; 16]; 4]) -> Cut<S> {
    // The first pixel in every lane, from the row already read: a read of
    // the image's bytes again would check each one's place in it.
    const FIRST: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
    let every = simd.swizzle_dyn_u8x16(rows[0], u8x16::from_slice(simd, &FIRST));
    let mut solid = true;
    for &row in rows {
        solid &= row.simd_eq(every).all_true();
    }
    if solid {
        let top: [u8; 16] = rows[0].into();
        return Cut {
            mask: u16::MAX,
            clear: 0,
            solid: Some([top[0], top[1], top[2], top[3]]),
            planes: [u8x16::splat(simd, 0); 4],
        };
    }
    // The channels apart: the even bytes of each two rows and the odd,
    // twice over.
    let red_blue = [
        simd.unzip_low_u8x16(rows[0], rows[1]),
        simd.unzip_low_u8x16(rows[2], rows[3]),
    ];
    let green_alpha = [
        simd.unzip_high_u8x16(rows[0], rows[1]),
        simd.unzip_high_u8x16(rows[2], rows[3]),
    ];
    let planes = [
        simd.unzip_low_u8x16(red_blue[0], red_blue[1]),
        simd.unzip_low_u8x16(green_alpha[0], green_alpha[1]),
        simd.unzip_high_u8x16(red_blue[0], red_blue[1]),
        simd.unzip_high_u8x16(green_alpha[0], green_alpha[1]),
    ];
    for (plane, x) in planes.iter().zip(x.iter_mut()) {
        plane.store_slice(x);
    }
    Cut {
        mask: u16::MAX,
        clear: 0,
        solid: None,
        planes,
    }
}

/// The planes `x` of a block of the one colour `color` whose pixels the
/// image has are `mask`, which [`block`] may leave unwritten: the colour, and
/// nothing where the image lacks the pixel. For a block told a choice that
/// is fitted.
pub(super) fn of_one_color(x: &mut [[u8; 16]; 4], mask: u16, color: [u8; 4]) {
    for (channel, x) in x.iter_mut().enumerate() {
        for (pixel, x) in x.iter_mut().enumerate() {
            *x = if mask >> pixel & 1 != 0 {
                color[channel]
            } else {
                0
            };
        }
    }
}

/// The pixels of a block whose planes are `x` and whose pixels the image
/// has are `mask`, as [`Texels::cut`] cuts them: the planes turned back.
pub(super) fn texels_of(x: &[[u8; 16]; 4], mask: u16) -> Texels {
    let mut texels = Texels {
        rgba: [[0; 4]; 16],
        mask,
    };
    for (pixel, rgba) in texels.rgba.iter_mut().enumerate() {
        for (channel, value) in rgba.iter_mut().enumerate() {
            *value = x[channel][pixel];
        }
    }
    texels
}

/// What the rules leave of a block they do not code, of the pixels the
/// image has: whether its alpha is 255 on every one, whether it is 0 on
/// every one, and its error as one grey channel, `u64::MAX` where it is not
/// grey.
pub(super) struct Open {
    pub(super) opaque: bool,
    pub(super) nothing: bool,
    pub(super) grey: u64,
}

/// The rules on a block not of one colour whose planes are `planes` and
/// whose pixels the image has are `mask`, under `weigh`: one grey channel
/// of no error as mode 6, two greys as mode 3, and where `near` takes it, a
/// grey near enough as mode 6; each coded into `bytes` and counted in
/// `report`. A grey block's bytes as one channel are written whatever the
/// rules take, for a fit of more error to leave. What the rules leave
/// open, or nothing where they code the block.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn rules<S: Simd>(
    simd: S,
    (planes, mask): (&[u8x16<S>; 4], u16),
    (weigh, near): (&Weigh, bool),
    bytes: &mut [u8; 16],
    report: &mut Report,
) -> Option<Open> {
    let alpha = planes[3];
    let opaque = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16 | !mask == u16::MAX;
    let nothing = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16 | !mask == u16::MAX;
    let mut open = Open {
        opaque,
        nothing,
        grey: u64::MAX,
    };
    if let Some(grey) = Grey::of_planes(simd, planes, mask) {
        let coded = grey::code(simd, &grey, &weigh.at(opaque).weights);
        *bytes = coded.bytes;
        if coded.error == 0 {
            report.count(Mode::ALL[6], mask.count_ones(), 0);
            return None;
        }
        if let Some(block) = grey::two(&grey) {
            *bytes = block.bytes();
            report.count(Mode::ALL[3], mask.count_ones(), 0);
            return None;
        }
        if coded.near && near {
            report.count(Mode::ALL[6], mask.count_ones(), coded.error);
            return None;
        }
        open.grey = coded.error;
    }
    Some(open)
}

/// The colours of the block whose planes are `planes` equal to another on
/// every pixel of `mask` ([`Moments::tied`](super::stats::Moments::tied)).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn tied_of<S: Simd>(planes: &[u8x16<S>; 4], mask: u16) -> u8 {
    // No closure over vectors: it would be built without the caller's
    // instruction set.
    let lacking = !mask;
    let red_green = planes[0].simd_eq(planes[1]).to_bitmask() as u16 | lacking == u16::MAX;
    let red_blue = planes[0].simd_eq(planes[2]).to_bitmask() as u16 | lacking == u16::MAX;
    let green_blue = planes[1].simd_eq(planes[2]).to_bitmask() as u16 | lacking == u16::MAX;
    tied(red_green, red_blue, green_blue)
}

/// Whether the pixels of a block that the image has, `mask`, take at most
/// two colours, their alpha apart: those like the first, and those like the
/// first of the rest. The block's planes are `planes`, stored as `x`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn two_colors<S: Simd>(
    simd: S,
    x: &[[u8; 16]; 4],
    planes: &[u8x16<S>; 4],
    mask: u16,
) -> bool {
    let rest = mask & !like(simd, x, planes, mask.trailing_zeros() as usize % 16);
    rest == 0 || rest & !like(simd, x, planes, rest.trailing_zeros() as usize % 16) == 0
}

/// The pixels of a block whose planes are `planes`, stored as `x`, of the
/// colour of its pixel `pixel`, alpha apart, a bit each.
#[cfg_attr(not(debug_assertions), inline(always))]
fn like<S: Simd>(simd: S, x: &[[u8; 16]; 4], planes: &[u8x16<S>; 4], pixel: usize) -> u16 {
    let mut like = u16::MAX;
    for (plane, x) in planes[..3].iter().zip(x) {
        like &= plane.simd_eq(u8x16::splat(simd, x[pixel])).to_bitmask() as u16;
    }
    like
}
