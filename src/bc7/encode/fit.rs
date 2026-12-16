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

#[cfg(test)]
mod tests;

use core::ops::Range;

use crate::bc7::block::{Block, PBits};
use crate::bc7::choice::Choice;
use crate::bc7::encode::Report;
#[cfg(any(feature = "unstable-measure", test))]
use crate::bc7::encode::plane::weighed::Weighed;
use crate::bc7::encode::plane::{Fit, Keep, Plane};
use crate::bc7::encode::texels::Texels;
use crate::bc7::encode::weigh::Weigh;
use crate::bc7::reference;
use crate::bptc;
use crate::pixels::Pixels;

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
/// each channel as `weights`; with `exact`, every pixel whose alpha is 0
/// or 255 decoding to exactly that, where alpha counts and the choice
/// stores it.
///
/// Gives nothing where the error reaches `limit`: a search that already
/// has a block that good has no use for this one, and the fit stops at
/// the first subset that shows it.
pub(crate) fn fit(
    texels: &Texels,
    choice: Choice,
    (weights, exact): (&[u32; 4], bool),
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
    let subset_of = bptc::partition(m.subsets, choice.partition());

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
                keep: Keep::NONE,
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
            // Under exact extremes, the subset's alphas of 0 and 255 are
            // kept where alpha counts and the plane fits it.
            if exact
                && counted
                && weights[alpha] != 0
                && let Some(at) = slots[..plane.channels]
                    .iter()
                    .position(|&slot| slot == alpha)
            {
                plane.keep = Keep::of(&plane.x[..n], at);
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

/// Encodes the image `pixels` into `blocks`, `across` a row, a block at a
/// time: each block's pixels cut and fitted by `fit`, which is given the
/// block's number, and counted in the report by `weigh`'s weights for the
/// block. A fit's error is its own account, which a build with debug
/// assertions holds to a decode's; where `measured`, it is a decode's.
pub(crate) fn blockwise(
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    (across, weigh, measured): (usize, &Weigh, bool),
    mut fit: impl FnMut(usize, &Texels) -> Fitted,
) -> Report {
    let mut report = Report::default();
    for (n, bytes) in blocks.iter_mut().enumerate() {
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let fitted = fit(n, &texels);
        let weights = &weigh.at(texels.opaque()).weights;
        let (packed, error) = if measured {
            pack(&texels, &fitted.block, weights)
        } else {
            (fitted.block.bytes(), fitted.error)
        };
        debug_assert_eq!(
            pack(&texels, &fitted.block, weights),
            (packed, error),
            "the fit's account against the decoder's"
        );
        *bytes = packed;
        report.count(fitted.block.mode, texels.mask.count_ones(), error);
    }
    report
}

/// How a block's error is counted where it is not a weight a channel: a
/// form across the colours, alpha's weight, and, where colour counts by
/// what shows, how much of each pixel shows.
///
/// A pixel whose decode less its value is `d` in red, green, blue and
/// alpha has the error `v * (d^T F d over the colours) + 255 * a * d_A^2`,
/// with `F` the form, `a` alpha's weight and `v` how much of the pixel
/// shows, of 255; or `d^T F d + a * d_A^2` where colour is not counted by
/// what shows. A form with nothing off its diagonal and colour counted
/// alike everywhere is [`fit`]'s weights, and a block is then fitted by
/// [`fit`] itself; so is a block every pixel of which shows in full, its
/// error 255 times.
#[cfg(any(feature = "unstable-measure", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Measure {
    /// The form over red, green, blue and alpha: symmetric, never
    /// negative, and nothing between alpha and a colour.
    pub(crate) form: [[i64; 4]; 4],
    /// How much of each pixel's colour shows, of 255, where colour is
    /// counted by that.
    pub(crate) visible: Option<[u8; 16]>,
}

#[cfg(any(feature = "unstable-measure", test))]
impl Measure {
    /// The weights of a form with nothing off its diagonal, where each fits.
    fn diagonal(&self) -> Option<[u32; 4]> {
        let mut weights = [0; 4];
        for (c, weight) in weights.iter_mut().enumerate() {
            if (0..4).any(|d| d != c && self.form[c][d] != 0) {
                return None;
            }
            *weight = u32::try_from(self.form[c][c]).ok()?;
        }
        Some(weights)
    }

    /// The error of `decoded` against the pixels `texels` has, by the
    /// definition.
    pub(crate) fn error(&self, texels: &Texels, decoded: &[[u8; 4]; 16]) -> u64 {
        let mut error = 0;
        for pixel in (0..16).filter(|&pixel| texels.has(pixel)) {
            let d: [i64; 4] = core::array::from_fn(|c| {
                i64::from(decoded[pixel][c]) - i64::from(texels.rgba[pixel][c])
            });
            let mut colour = 0;
            for c in 0..3 {
                for e in 0..3 {
                    colour += self.form[c][e] * d[c] * d[e];
                }
            }
            let alpha = self.form[3][3] * d[3] * d[3];
            let (shows, whole) = self
                .visible
                .map_or((1, 1), |visible| (i64::from(visible[pixel]), 255));
            error += (shows * colour + whole * alpha) as u64;
        }
        error
    }
}

/// The mean of `pixels`, each channel rounded to the nearest whole number:
/// a channel marked in `colour` with each pixel taken as many times as
/// `shows` says, where any shows.
#[cfg(any(feature = "unstable-measure", test))]
fn seen_mean(pixels: &[[u8; 4]], shows: &[u32], colour: &[bool; 4]) -> [u8; 4] {
    let seen: u64 = shows.iter().map(|&s| u64::from(s)).sum();
    let count = pixels.len().max(1) as u64;
    core::array::from_fn(|channel| {
        let weigh = colour[channel] && seen != 0;
        let (sum, total) = pixels
            .iter()
            .zip(shows)
            .fold((0, 0), |(sum, total), (pixel, &s)| {
                let s = if weigh { u64::from(s) } else { 1 };
                (sum + s * u64::from(pixel[channel]), total + s)
            });
        let total = if weigh { total } else { count };
        ((2 * sum + total) / (2 * total)) as u8
    })
}

/// How many times the planes of a block that the form couples are each
/// fitted again to what the other lends it, at most.
#[cfg(any(feature = "unstable-measure", test))]
const COUPLED_ROUNDS: usize = 3;

/// Fits `texels` as `choice` says, counting the error by `measure`, as
/// [`fit`] fits by weights; nothing where the error reaches `limit`.
#[cfg(any(feature = "unstable-measure", test))]
pub(crate) fn fit_measured(
    texels: &Texels,
    choice: Choice,
    measure: &Measure,
    limit: u64,
) -> Option<Fitted> {
    // A block every pixel of which shows in full is counted as without
    // the visibility, 255 times.
    let (visible, times) = match measure.visible {
        Some(visible) if (0..16).all(|pixel| !texels.has(pixel) || visible[pixel] == 255) => {
            (None, 255)
        }
        visible => (visible, 1),
    };
    let limit = limit.div_ceil(times);
    let fitted = match (measure.diagonal(), visible) {
        (Some(weights), None) => fit(texels, choice, (&weights, false), limit),
        _ => formed(texels, choice, &measure.form, visible, limit),
    }?;
    Some(Fitted {
        error: fitted.error * times,
        ..fitted
    })
}

/// The sixteen bytes of a fitted block, and their error by `measure` as
/// they decode.
#[cfg(any(feature = "unstable-measure", test))]
pub(crate) fn pack_measured(texels: &Texels, block: &Block, measure: &Measure) -> ([u8; 16], u64) {
    let Ok(bytes) = block.pack() else {
        unreachable!("a fitted block's fields fit its mode");
    };
    (bytes, measure.error(texels, &reference::texels(&bytes)))
}

/// A plane of a subset as [`formed`] lays it out: the plane, the slots its
/// channels are, and whether it holds an opaque block's alpha.
#[cfg(any(feature = "unstable-measure", test))]
#[derive(Clone, Copy, Debug)]
struct Laid {
    weighed: Weighed,
    slots: [usize; 4],
    held: bool,
}

/// Fits `texels` as `choice` says under the form `form` and, where given,
/// the pixels' visibility, as [`fit`] fits under weights: see [`Measure`].
///
/// Planes are fitted apart, as in [`fit`], but where the form couples a
/// colour of one plane with a colour of the other, which is modes 4 and 5
/// under a rotation that gives a colour its own indices. Those two are
/// fitted in turn, each to what the other lends it ([`Weighed`]), until
/// neither lowers the block's error.
#[cfg(any(feature = "unstable-measure", test))]
fn formed(
    texels: &Texels,
    choice: Choice,
    form: &[[i64; 4]; 4],
    visible: Option<[u8; 16]>,
    limit: u64,
) -> Option<Fitted> {
    let mode = choice.mode();
    let m = mode.info();
    let mut block = Block::new(mode);
    block.partition = choice.partition();
    block.rotation = choice.rotation();
    block.index_selector = choice.index_selector();

    // The pixels and the form as the block stores them: under a rotation,
    // alpha and one colour have changed places. Alpha's weight is taken 255
    // times where colour counts by what shows.
    let rotation = usize::from(choice.rotation());
    let alpha = if rotation == 0 { 3 } else { rotation - 1 };
    let mut rgba = texels.rgba;
    let mut holds = [0, 1, 2, 3];
    if rotation != 0 {
        for texel in &mut rgba {
            texel.swap(3, alpha);
        }
        holds.swap(3, alpha);
    }
    let alpha_weight = form[3][3] * if visible.is_some() { 255 } else { 1 };
    let slot_form: [[i64; 4]; 4] = core::array::from_fn(|s| {
        core::array::from_fn(|t| {
            if holds[s] == 3 && holds[t] == 3 {
                alpha_weight
            } else {
                form[holds[s]][holds[t]]
            }
        })
    });
    let colour = holds.map(|channel| channel < 3);
    let shows: [u32; 16] = visible.map_or([1; 16], |visible| visible.map(u32::from));
    // Alpha is held only where it counts.
    let opaque = texels.opaque() && form[3][3] != 0;

    let mut error = 0;
    if m.alpha_bits == 0 {
        // A mode that stores no alpha decodes to 255.
        for texel in texels.present() {
            let difference = u64::from(255 - texel[3]);
            error += alpha_weight as u64 * difference * difference;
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
    // The lone channel is a colour the form couples with the others.
    let coupled = m.index_bits2 != 0 && (0..3).any(|slot| slot_form[slot][3] != 0);

    let mut real = [[0; 4]; 16];
    let mut seen = [0; 16];
    let mut count = 0;
    for (pixel, texel) in rgba.iter().enumerate() {
        if texels.has(pixel) {
            real[count] = *texel;
            seen[count] = shows[pixel];
            count += 1;
        }
    }
    let whole = seen_mean(&real[..count], &seen[..count], &colour);
    let subset_of = bptc::partition(m.subsets, choice.partition());

    for subset in 0..m.subsets {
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
        let counted = count != 0;
        let n = if counted {
            count
        } else {
            source[0] = whole;
            1
        };
        // Where a pixel that never shows is drawn, and a pixel the image
        // lacks: the mean of the colours as much as each shows.
        let seen: [u32; 16] =
            core::array::from_fn(|at| if counted { shows[members[at]] } else { 1 });
        let toward = seen_mean(&source[..n], &seen[..n], &colour);

        let mut laid: [Option<Laid>; 2] = [None, None];
        for (layer, laid) in layers.iter().zip(&mut laid) {
            if layer.slots.is_empty() {
                continue;
            }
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
                keep: Keep::NONE,
            };
            let mut slots = [0; 4];
            for slot in layer.slots.clone() {
                if held && slot == alpha {
                    continue;
                }
                let channel = plane.channels;
                slots[channel] = slot;
                for (x, from) in plane.x.iter_mut().zip(&source[..n]) {
                    x[channel] = from[slot];
                }
                plane.channels += 1;
            }
            let channels = plane.channels;
            let plane_form = core::array::from_fn(|c| {
                core::array::from_fn(|d| {
                    if c < channels && d < channels {
                        slot_form[slots[c]][slots[d]]
                    } else {
                        0
                    }
                })
            });
            let scaled = core::array::from_fn(|c| c < channels && colour[slots[c]]);
            let mut weighed = Weighed::new(plane, plane_form, scaled);
            for (scale, &pixel) in weighed.scale.iter_mut().zip(&members[..count]) {
                *scale = shows[pixel];
            }
            weighed.toward = core::array::from_fn(|c| toward[slots[c]]);
            *laid = Some(Laid {
                weighed,
                slots,
                held,
            });
        }

        let mut fits = [Fit::default(); 2];
        if coupled && let [Some(first), Some(second)] = &laid {
            let (one, two, total) = coupled_fits(first, second, n, &slot_form, &shows, &members);
            fits = [one, two];
            if counted {
                error += total;
            }
        } else {
            for (fit, laid) in fits.iter_mut().zip(&laid) {
                if let Some(laid) = laid
                    && laid.weighed.plane.channels != 0
                {
                    *fit = laid.weighed.fit();
                    if counted {
                        error += fit.error;
                    }
                }
            }
        }
        if error >= limit {
            return None;
        }

        for ((layer, laid), fit) in layers.iter().zip(&laid).zip(&fits) {
            let Some(laid) = laid else {
                continue;
            };
            let channels = laid.weighed.plane.channels;
            let free = if channels == 0 {
                0
            } else {
                let toward = core::array::from_fn(|c| toward[laid.slots[c]]);
                laid.weighed.nearest(&fit.ends, toward)
            };
            let ends = &mut block.endpoints[usize::from(subset)];
            for (end, stored) in ends.iter_mut().zip(&fit.ends.stored) {
                for (slot, value) in laid.slots[..channels].iter().zip(stored) {
                    end[*slot] = *value;
                }
                if laid.held {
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
            }
        }
    }
    block.order_anchors();
    Some(Fitted { block, error })
}

/// Fits the two planes of a subset whose colours the form couples, `one`
/// and `two`, each in turn to what the other lends it: gives their fits and
/// the subset's error. `slot_form` is the form as the block's slots hold
/// the channels, `shows` how much of each pixel shows, and `members` the
/// pixels the planes' `n` are.
#[cfg(any(feature = "unstable-measure", test))]
fn coupled_fits(
    one: &Laid,
    two: &Laid,
    n: usize,
    slot_form: &[[i64; 4]; 4],
    shows: &[u32; 16],
    members: &[usize; 16],
) -> (Fit, Fit, u64) {
    // `to` with what `from`, as `fitted`, lends it at each pixel: `from`'s
    // own error there, and the coupling of `from`'s differences with each
    // of `to`'s channels.
    let lend = |from: &Laid, fitted: &Fit, to: &Laid| -> Weighed {
        let mut lent = to.weighed;
        let (from_channels, to_channels) = (from.weighed.plane.channels, to.weighed.plane.channels);
        for pixel in 0..n {
            let decoded = from.weighed.decode(fitted, pixel);
            let x = from.weighed.plane.x[pixel];
            let d: [i64; 4] = core::array::from_fn(|c| {
                if c < from_channels {
                    i64::from(decoded[c]) - i64::from(x[c])
                } else {
                    0
                }
            });
            lent.constant[pixel] = from.weighed.pixel_error(pixel, &d) as u64;
            let s = i64::from(shows[members[pixel]]);
            for t in 0..to_channels {
                let mut o = 0;
                for c in 0..from_channels {
                    let (a, b) = (to.slots[t], from.slots[c]);
                    if slot_form[a][b] != 0 {
                        o += s * slot_form[a][b] * d[c];
                    }
                }
                lent.linear[pixel][t] = o;
            }
        }
        lent
    };
    let mut first = one.weighed.fit();
    let mut second = lend(one, &first, two).fit();
    let mut total = second.error;
    for _ in 0..COUPLED_ROUNDS {
        let again = lend(two, &second, one).fit();
        if again.error >= total {
            break;
        }
        (first, total) = (again, again.error);
        let again = lend(one, &first, two).fit();
        if again.error >= total {
            break;
        }
        (second, total) = (again, again.error);
    }
    (first, second, total)
}
