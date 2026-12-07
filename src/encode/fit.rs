//! The fitter: a block's pixels and a [`Choice`] in, the block's fields
//! and their exact error out.
//!
//! [`fit`] obeys the choice. It lays the pixels out as the choice's mode
//! stores them (a rotation swaps alpha with a colour before anything is
//! fitted, as the decoder swaps them back after), divides them into the
//! partition's subsets, and fits each subset's planes with
//! [`Plane::fit`]: one plane where the mode has one set of indices, and
//! the colours apart from the lone channel in modes 4 and 5. The planes
//! share nothing, so the block's error is their sum.
//!
//! [`pack`] then makes the sixteen bytes and measures them: it decodes
//! them with the crate's own decoder and sums the squared error against
//! the pixels. That number, and not the fit's own account, is what the
//! encoder reports and compares.
//!
//! # Opaque blocks stay opaque
//!
//! Where every pixel the image has in the block is opaque, the block
//! decodes to an alpha of 255 at every pixel, whatever that costs the
//! colours. The alpha's endpoints are held at the greatest value the mode
//! stores, with the P-bits over them set in modes 6 and 7, where 255 is
//! reached only so; under a rotation it is the colour slot holding the
//! alpha that is held. The fit of the other channels works within that.
//!
//! What it costs is the P-bits: an opaque block's colours in modes 6 and
//! 7 have half the values the mode stores. A metric that gives alpha no
//! weight says alpha is not looked at, and then nothing is held: the
//! colours have both P-bits to choose, and alpha decodes to 255 or to
//! 254. On nine opaque textures that was worth 0.12 dB of colour PSNR in
//! the mean, and 0.46 dB where mode 6 took nearly every block.
//!
//! # Pixels the image lacks
//!
//! A block at the image's right or bottom edge may reach past it. Its
//! pixels there are fitted to nothing and counted in no error. Each takes
//! the index that decodes nearest the mean of its subset's real pixels, so
//! that it is never far from them; a subset with no real pixel at all is
//! fitted to the mean of the block's.

use core::ops::Range;

use crate::block::{Block, PBits};
use crate::choice::Choice;
use crate::encode::plane::{Fit, Plane};
use crate::encode::texels::Texels;
use crate::{reference, tables};

/// A block as fitted to a choice.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fitted {
    /// The block's fields, its anchors ordered: ready to pack.
    pub(crate) block: Block,
    /// The squared error of the pixels the image has, each channel's by
    /// its weight, as the fit accounts for it.
    pub(crate) error: u64,
}

/// One set of indices and the channels it interpolates, as a mode lays
/// them out.
struct Layer {
    /// The channels, as the block stores them: under a rotation alpha's
    /// slot holds a colour.
    slots: Range<usize>,
    /// The bits stored of each of those channels of an endpoint.
    bits: u8,
    /// The bits of an index.
    index_bits: u8,
    /// Whether the indices are the block's secondary ones.
    secondary: bool,
}

/// The mean of `pixels`, each channel rounded to the nearest whole number.
fn mean(pixels: &[[u8; 4]]) -> [u8; 4] {
    let count = pixels.len().max(1) as u32;
    core::array::from_fn(|channel| {
        let sum: u32 = pixels.iter().map(|pixel| u32::from(pixel[channel])).sum();
        ((2 * sum + count) / (2 * count)) as u8
    })
}

/// Fits `texels` as `choice` says, counting a unit of squared error in
/// each channel as `weights`.
///
/// Gives nothing where the error reaches `limit`: a search that already
/// has a block that good has no use for this one, and the fit stops at
/// the first subset that shows it.
pub(crate) fn fit(
    texels: &Texels,
    choice: Choice,
    weights: &[u32; 4],
    limit: u64,
) -> Option<Fitted> {
    let mode = choice.mode();
    let m = mode.info();
    let mut block = Block::new(mode);
    block.partition = choice.partition();
    block.rotation = choice.rotation();
    block.index_selector = choice.index_selector();

    // The pixels and the weights as the block stores them: under a
    // rotation, alpha and one colour have changed places.
    let rotation = usize::from(choice.rotation());
    let alpha = if rotation == 0 { 3 } else { rotation - 1 };
    let mut rgba = texels.rgba;
    let mut weights = *weights;
    if rotation != 0 {
        for texel in &mut rgba {
            texel.swap(3, alpha);
        }
        weights.swap(3, alpha);
    }
    // Alpha is held only where it counts.
    let opaque = texels.opaque() && weights[alpha] != 0;

    let mut error = 0;
    if m.alpha_bits == 0 {
        // A mode that stores no alpha decodes to 255.
        for texel in texels.present() {
            let difference = u64::from(255 - texel[3]);
            error += u64::from(weights[3]) * difference * difference;
        }
        if error >= limit {
            return None;
        }
    }

    let colors = Layer {
        slots: 0..3,
        bits: m.color_bits,
        index_bits: m.index_bits,
        secondary: false,
    };
    let layers = if m.index_bits2 == 0 {
        let slots = 0..if m.alpha_bits == 0 { 3 } else { 4 };
        [
            Layer { slots, ..colors },
            Layer {
                slots: 0..0,
                ..colors
            },
        ]
    } else {
        // Two sets of indices: the primary take the colours and the
        // secondary the lone channel, or the other way about under the
        // index selector.
        let (wide, narrow) = (m.index_bits2, m.index_bits);
        let swapped = choice.index_selector();
        [
            Layer {
                index_bits: if swapped { wide } else { narrow },
                secondary: swapped,
                ..colors
            },
            Layer {
                slots: 3..4,
                bits: m.alpha_bits,
                index_bits: if swapped { narrow } else { wide },
                secondary: !swapped,
            },
        ]
    };

    let mut real = [[0; 4]; 16];
    let mut count = 0;
    for (pixel, texel) in rgba.iter().enumerate() {
        if texels.has(pixel) {
            real[count] = *texel;
            count += 1;
        }
    }
    let whole = mean(&real[..count]);
    let subset_of = tables::partition(m.subsets, choice.partition());

    for subset in 0..m.subsets {
        // The subset's pixels that the image has, and where they are.
        let mut members = [0; 16];
        let mut source = [[0; 4]; 16];
        let mut count = 0;
        for pixel in 0..16 {
            if subset_of[pixel] == subset && texels.has(pixel) {
                members[count] = pixel;
                source[count] = rgba[pixel];
                count += 1;
            }
        }
        // A subset with none is fitted to the block's mean, and that fit's
        // error is nobody's.
        let counted = count != 0;
        let n = if counted {
            count
        } else {
            source[0] = whole;
            1
        };
        let target = mean(&source[..n]);

        for layer in &layers {
            if layer.slots.is_empty() {
                continue;
            }
            // An opaque block's alpha is held at 255 and not fitted.
            let held = opaque && layer.slots.contains(&alpha);
            let mut plane = Plane {
                n,
                x: [[0; 4]; 16],
                channels: 0,
                weight: [0; 4],
                bits: layer.bits,
                p: mode.p_bits(),
                p_one: held,
                index_bits: layer.index_bits,
            };
            let mut slots = [0; 4];
            let mut toward = [0; 4];
            for slot in layer.slots.clone() {
                if held && slot == alpha {
                    continue;
                }
                let channel = plane.channels;
                slots[channel] = slot;
                plane.weight[channel] = weights[slot];
                toward[channel] = target[slot];
                for (x, from) in plane.x.iter_mut().zip(&source[..n]) {
                    x[channel] = from[slot];
                }
                plane.channels += 1;
            }
            // A plane of nothing but the held alpha has nothing to fit.
            let (fit, free) = if plane.channels == 0 {
                (Fit::default(), 0)
            } else {
                let fit = plane.fit();
                (fit, plane.nearest(&fit.ends, toward))
            };

            let ends = &mut block.endpoints[usize::from(subset)];
            for (end, stored) in ends.iter_mut().zip(&fit.ends.stored) {
                for (slot, value) in slots[..plane.channels].iter().zip(stored) {
                    end[*slot] = *value;
                }
                if held {
                    end[alpha] = ((1u16 << layer.bits) - 1) as u8;
                }
            }
            if mode.p_bits() != PBits::None {
                block.p_bits[usize::from(subset)] = fit.ends.p;
            }
            let indices = if layer.secondary {
                &mut block.indices2
            } else {
                &mut block.indices
            };
            for pixel in 0..16 {
                if subset_of[pixel] == subset {
                    indices[pixel] = free;
                }
            }
            if counted {
                for (pixel, index) in members[..count].iter().zip(&fit.indices) {
                    indices[*pixel] = *index;
                }
                error += fit.error;
                if error >= limit {
                    return None;
                }
            }
        }
    }
    block.order_anchors();
    Some(Fitted { block, error })
}

/// The sixteen bytes of a fitted block, and the squared error of the
/// pixels the image has against what those bytes decode to, each channel's
/// by its weight.
pub(crate) fn pack(texels: &Texels, block: &Block, weights: &[u32; 4]) -> ([u8; 16], u64) {
    let Ok(bytes) = block.pack() else {
        unreachable!("a fitted block's fields fit its mode");
    };
    (bytes, texels.error(&reference::texels(&bytes), weights))
}
