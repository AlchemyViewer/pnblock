//! The fitter: a block's pixels and a [`Choice`] in, the block's fields
//! and their exact error out.
//!
//! [`fit`] obeys the choice. It takes the choice's [planes](planes), a
//! subset each where the mode has one set of indices, and the colours apart
//! from the lone channel in modes 4 and 5, and fits each with
//! [`Plane::fit`]. The planes share nothing, so the block's error is their
//! sum.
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

pub(crate) mod planes;
#[cfg(test)]
mod tests;

use crate::bc7::block::Block;
use crate::bc7::choice::Choice;
use crate::bc7::encode::Report;
#[cfg(any(feature = "unstable-measure", test))]
use crate::bc7::encode::plane::weighed::Weighed;
use crate::bc7::encode::plane::{Fit, Keep, Plane};
use crate::bc7::reference;
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;
use crate::pixels::Pixels;

use planes::{Plan, Spec};

/// A block as fitted to a choice.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fitted {
    /// The block's fields, its anchors ordered: ready to pack.
    pub(crate) block: Block,
    /// The squared error of the pixels the image has, each channel's by
    /// its weight, as the fit accounts for it.
    pub(crate) error: u64,
}

/// Every pixel's colour counted as it is.
pub(super) const PLAIN: [u32; 16] = [1; 16];

/// A subset's pixels as the fit of its planes takes them.
pub(super) struct Subset {
    /// The pixels that the image has: how many, and where in the block.
    count: usize,
    at: [usize; 16],
    /// The values fitted, `n` of them, and how much each one's colour shows:
    /// those pixels', and where there are none, the mean of the block's
    /// alone, whose error is nobody's.
    n: usize,
    x: [[u8; 4]; 16],
    shows: [u32; 16],
    /// What a pixel the image lacks is drawn to: the mean of the values.
    toward: [u8; 4],
}

impl Subset {
    /// The pixels of `mask`, a bit each, of the block `texels`, of whose
    /// colours `shows` says how much shows.
    pub(super) fn of(texels: &Texels, mask: u16, shows: &[u32; 16]) -> Self {
        let mut subset = Self {
            count: 0,
            at: [0; 16],
            n: 0,
            x: [[0; 4]; 16],
            shows: PLAIN,
            toward: [0; 4],
        };
        for pixel in (0..16).filter(|&pixel| mask >> pixel & 1 != 0 && texels.has(pixel)) {
            subset.at[subset.count] = pixel;
            subset.x[subset.count] = texels.rgba[pixel];
            subset.shows[subset.count] = shows[pixel];
            subset.count += 1;
        }
        subset.n = subset.count;
        if subset.count == 0 && mask != u16::MAX {
            subset.x[0] = Self::of(texels, u16::MAX, shows).toward;
            subset.n = 1;
        }
        subset.toward = mean(&subset.x[..subset.n], &subset.shows[..subset.n]);
        subset
    }

    /// These pixels in the channels of the plane `spec`, each channel's
    /// error counted by its weight in `weights`.
    pub(super) fn plane(&self, spec: &Spec, weights: &[u32; 4]) -> Plane {
        let mut plane = Plane {
            n: self.n,
            x: [[0; 4]; 16],
            channels: usize::from(spec.count),
            weight: [0; 4],
            bits: spec.shape.bits,
            p: spec.shape.p,
            p_one: spec.shape.held,
            index_bits: spec.shape.index_bits,
            keep: Keep::NONE,
        };
        for (k, &channel) in spec.channels[..plane.channels].iter().enumerate() {
            let channel = usize::from(channel);
            plane.weight[k] = weights[channel];
            for (to, from) in plane.x.iter_mut().zip(&self.x[..self.n]) {
                to[k] = from[channel];
            }
        }
        plane
    }

    /// What pixels the image lacks are drawn to in the channels of `spec`.
    fn toward(&self, spec: &Spec) -> [u8; 4] {
        spec.channels
            .map(|channel| self.toward[usize::from(channel)])
    }

    /// Puts the plane `spec` as `fit` has it into `block`, the subset's
    /// pixels that the image lacks at the index `free`.
    fn put(&self, block: &mut Block, spec: &Spec, fit: &Fit, free: u8) {
        let mut indices = [free; 16];
        for (&pixel, &index) in self.at[..self.count].iter().zip(&fit.indices) {
            indices[pixel] = index;
        }
        spec.put(block, (&fit.ends.stored, fit.ends.p), &indices);
    }
}

/// The mean of `pixels`, each channel rounded to the nearest whole number: a
/// colour with each pixel taken as many times as `shows` says, where any
/// shows.
fn mean(pixels: &[[u8; 4]], shows: &[u32]) -> [u8; 4] {
    let seen = shows.iter().any(|&shows| shows != 0);
    core::array::from_fn(|channel| {
        let (mut sum, mut total) = (0u64, 0u64);
        for (pixel, &shows) in pixels.iter().zip(shows) {
            let times = if seen && channel < 3 {
                u64::from(shows)
            } else {
                1
            };
            sum += times * u64::from(pixel[channel]);
            total += times;
        }
        let total = total.max(1);
        ((2 * sum + total) / (2 * total)) as u8
    })
}

/// The squared error of the pixels the image has where alpha decodes to
/// 255, as it does in a mode that stores none, by the weight 1.
fn below_opaque(texels: &Texels) -> u64 {
    texels
        .present()
        .map(|texel| u64::from(255 - texel[3]).pow(2))
        .sum()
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
    // Alpha is held only where it counts.
    let plan = Plan::of(choice, texels.opaque() && weights[3] != 0);
    let mut block = plan.block(choice, false);
    let mut error = 0;
    if choice.mode().alpha_bits() == 0 {
        error = u64::from(weights[3]) * below_opaque(texels);
        if error >= limit {
            return None;
        }
    }
    for spec in plan.specs() {
        let subset = Subset::of(texels, spec.mask, &PLAIN);
        let mut plane = subset.plane(spec, weights);
        // Under exact extremes, the subset's alphas of 0 and 255 are kept
        // where alpha counts and the plane fits it.
        if exact
            && subset.count != 0
            && weights[3] != 0
            && let Some(at) = spec.channels[..plane.channels]
                .iter()
                .position(|&channel| channel == 3)
        {
            plane.keep = Keep::of(&plane.x[..plane.n], at);
        }
        let fit = plane.fit();
        let free = plane.nearest(&fit.ends, subset.toward(spec));
        subset.put(&mut block, spec, &fit, free);
        if subset.count != 0 {
            error += fit.error;
            if error >= limit {
                return None;
            }
        }
    }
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
            let mut color = 0;
            for c in 0..3 {
                for e in 0..3 {
                    color += self.form[c][e] * d[c] * d[e];
                }
            }
            let alpha = self.form[3][3] * d[3] * d[3];
            let (shows, whole) = self
                .visible
                .map_or((1, 1), |visible| (i64::from(visible[pixel]), 255));
            error += (shows * color + whole * alpha) as u64;
        }
        error
    }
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
    // Alpha is held only where it counts.
    let plan = Plan::of(choice, texels.opaque() && form[3][3] != 0);
    let mut block = plan.block(choice, false);
    // Alpha's weight is taken 255 times where colour counts by what shows.
    let mut form = *form;
    if visible.is_some() {
        form[3][3] *= 255;
    }
    let shows = visible.map_or(PLAIN, |visible| visible.map(u32::from));
    let mut error = 0;
    if choice.mode().alpha_bits() == 0 {
        error = form[3][3] as u64 * below_opaque(texels);
        if error >= limit {
            return None;
        }
    }
    if let [one, two] = plan.specs()
        && couples(one, two, &form)
    {
        let subset = Subset::of(texels, one.mask, &shows);
        let planes = [one, two].map(|spec| weighed(&subset, spec, &form));
        let (first, second, total) = coupled_fits((one, &planes[0]), (two, &planes[1]), &form);
        error += total;
        if error >= limit {
            return None;
        }
        for ((spec, plane), fit) in [one, two].into_iter().zip(&planes).zip([first, second]) {
            let free = plane.nearest(&fit.ends, plane.toward);
            subset.put(&mut block, spec, &fit, free);
        }
    } else {
        for spec in plan.specs() {
            let subset = Subset::of(texels, spec.mask, &shows);
            let plane = weighed(&subset, spec, &form);
            let fit = plane.fit();
            let free = plane.nearest(&fit.ends, plane.toward);
            subset.put(&mut block, spec, &fit, free);
            if subset.count != 0 {
                error += fit.error;
                if error >= limit {
                    return None;
                }
            }
        }
    }
    Some(Fitted { block, error })
}

/// Whether the planes `one` and `two` are over the same pixels and `form`
/// couples a channel of each.
#[cfg(any(feature = "unstable-measure", test))]
fn couples(one: &Spec, two: &Spec, form: &[[i64; 4]; 4]) -> bool {
    let channels = |spec: &Spec| {
        spec.channels
            .map(usize::from)
            .into_iter()
            .take(usize::from(spec.count))
    };
    one.subset == two.subset && channels(one).any(|a| channels(two).any(|b| form[a][b] != 0))
}

/// The plane `spec` of `subset` under `form`, the colours scaled by how much
/// of each pixel shows.
#[cfg(any(feature = "unstable-measure", test))]
fn weighed(subset: &Subset, spec: &Spec, form: &[[i64; 4]; 4]) -> Weighed {
    let count = usize::from(spec.count);
    let channels = spec.channels.map(usize::from);
    let own = core::array::from_fn(|c| {
        core::array::from_fn(|d| {
            if c < count && d < count {
                form[channels[c]][channels[d]]
            } else {
                0
            }
        })
    });
    let scaled = core::array::from_fn(|c| c < count && channels[c] < 3);
    let mut weighed = Weighed::new(subset.plane(spec, &[0; 4]), own, scaled);
    weighed.scale = subset.shows;
    weighed.toward = subset.toward(spec);
    weighed
}

/// Fits the two planes of a subset whose colours the form `form` couples,
/// `one` and `two`, each in turn to what the other lends it: gives their
/// fits and the subset's error.
#[cfg(any(feature = "unstable-measure", test))]
fn coupled_fits(
    one: (&Spec, &Weighed),
    two: (&Spec, &Weighed),
    form: &[[i64; 4]; 4],
) -> (Fit, Fit, u64) {
    // `to` with what `from`, as `fitted`, lends it at each pixel: `from`'s
    // own error there, and the coupling of `from`'s differences with each
    // of `to`'s channels.
    let lend = |(from_spec, from): (&Spec, &Weighed),
                fitted: &Fit,
                (to_spec, to): (&Spec, &Weighed)|
     -> Weighed {
        let mut lent = *to;
        for pixel in 0..from.plane.n {
            let decoded = from.decode(fitted, pixel);
            let x = from.plane.x[pixel];
            let d: [i64; 4] = core::array::from_fn(|c| {
                if c < from.plane.channels {
                    i64::from(decoded[c]) - i64::from(x[c])
                } else {
                    0
                }
            });
            lent.constant[pixel] = from.pixel_error(pixel, &d) as u64;
            let s = i64::from(from.scale[pixel]);
            for t in 0..to.plane.channels {
                let mut o = 0;
                for (c, &d) in d.iter().enumerate().take(from.plane.channels) {
                    let (a, b) = (to_spec.channels[t], from_spec.channels[c]);
                    o += s * form[usize::from(a)][usize::from(b)] * d;
                }
                lent.linear[pixel][t] = o;
            }
        }
        lent
    };
    let mut first = one.1.fit();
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
