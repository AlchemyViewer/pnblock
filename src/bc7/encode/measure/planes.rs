//! Planes, one at a time, as a choice lays them out for a block or of
//! pixels given outright: for measuring the ordered cluster fit of planes
//! with two-bit indices, and searches of the stored values after a fit,
//! against the reference fit and the quick fit, plane by plane, and all of
//! them against brute force.

use crate::Level;
use crate::bc7::block::{Mode, PBits};
use crate::bc7::choice::Choice;
use crate::bc7::encode::Metric;
use crate::bc7::encode::analytic::Tuning;
use crate::bc7::encode::analytic::quick;
use crate::bc7::encode::analytic::stats::Stats;
use crate::bc7::encode::plane::cluster::polish;
use crate::bc7::encode::plane::{Ends, Keep, Plane, cluster};
use crate::bptc;
use crate::encode::color::texels::Texels;

/// The most cuts [`Cluster::kept`] can be.
pub const MOST_KEPT: usize = cluster::MOST_KEPT;

/// How a fit's stored values are searched once it is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polish {
    /// Not at all.
    None,
    /// In each channel in turn, of the stored values under and over each
    /// least-squares endpoint of the fit's indices, the pair with the least
    /// error, each pixel at its nearest index; again for the indices that
    /// gives, while the error falls, as many rounds as given at most.
    Rounding(u8),
    /// The rounding, and in each round, under each other setting of the
    /// P-bits, the least-squares endpoints quantised again and the stored
    /// values moved to it, each kept where its error is less.
    RoundingAndBits(u8),
    /// In each channel in turn, a step of one stored value at either end or
    /// at both, while the error falls; again while any channel's does.
    Walk,
    /// The walk in the given count of channels only: those rounded the
    /// furthest from their least-squares endpoints.
    Channels(u8),
    /// The reference fit's own walk of the stored values.
    Reference,
}

impl Polish {
    fn told(self) -> polish::Polish {
        match self {
            Self::None => polish::Polish::None,
            Self::Rounding(rounds) => polish::Polish::Rounding(rounds),
            Self::RoundingAndBits(rounds) => polish::Polish::RoundingAndBits(rounds),
            Self::Walk => polish::Polish::Walk,
            Self::Channels(count) => polish::Polish::Channels(count),
            Self::Reference => polish::Polish::Reference,
        }
    }
}

/// How the cluster fit runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cluster {
    /// How many cuts are kept by their unrounded error and fitted: 1 to
    /// [`MOST_KEPT`].
    pub kept: usize,
    /// How many times the axis is multiplied by the scatter matrix.
    pub turns: u8,
    /// Whether the best fit's endpoints are solved again for its indices
    /// while the error falls.
    pub refine: bool,
    /// For planes of up to 4 pixels, 5 to 8, 9 to 12 and 13 to 16: where
    /// not 0, how many cuts are kept by their unrounded error and ranked
    /// again by the error of their endpoints rounded to the nearest stored
    /// values, the best [`Cluster::kept`] of those then fitted, 1 to
    /// [`MOST_KEPT`].
    pub ranked: [u8; 4],
    /// Where not 0, how many settings of the P-bits a cut is fitted under:
    /// those whose quantised endpoints leave the least error with the cut's
    /// own indices. 0 for every setting.
    pub settings: u8,
    /// Whether the cuts are only those between runs of pixels alike.
    pub runs: bool,
    /// How the best fit's stored values are searched.
    pub polish: Polish,
    /// The instruction set whose lanes scan the cuts, or none for one cut
    /// at a time: the same fit either way.
    pub level: Option<Level>,
}

impl Cluster {
    /// Sixteen cuts kept by their unrounded error, the best of them by
    /// their rounded endpoints fitted; two turns of the axis, no refit.
    pub const DEFAULT: Self = Self {
        kept: 1,
        turns: 2,
        refine: false,
        ranked: [MOST_KEPT as u8; 4],
        settings: 0,
        runs: false,
        polish: Polish::None,
        level: None,
    };
}

/// How a mode stores a plane, for [`SubsetPlane::of`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// The mode.
    pub mode: Mode,
    /// Whether the plane is the lone channel's of mode 4 or 5, and not
    /// the colours'.
    pub lone: bool,
    /// Whether alpha is held at 255, as an opaque block's is, where the
    /// mode interpolates it with the colours, in modes 6 and 7: the plane
    /// is then of the colours alone, over P-bits held at 1.
    pub opaque: bool,
    /// The bits of each index: the mode's own, of which mode 4 has two or
    /// three.
    pub index_bits: u8,
}

/// One plane of a block coded as some choice: a subset's pixels in the
/// channels one set of indices interpolates, laid out once for each of the
/// three fits.
#[derive(Clone, Debug)]
pub struct SubsetPlane {
    /// As the reference fit takes it.
    plane: Plane,
    /// The block, as the quick fit takes it.
    stats: Stats,
    /// The subset, a bit a pixel.
    mask: u16,
    /// The block's channels the plane interpolates, in the order the
    /// block stores them.
    channels: [usize; 4],
    /// The weights, by the block's channels.
    weights: [u32; 4],
    /// Whether the P-bits are held at 1, under an opaque block's alpha.
    p_one: bool,
    /// The mode.
    pub mode: u8,
    /// Whether the plane is the lone channel's of mode 4 or 5, and not
    /// the colours'.
    pub lone: bool,
}

impl SubsetPlane {
    /// The plane of `pixels` alone, 1 to 16 of them, stored as `shape`
    /// says, every channel's error counted alike.
    ///
    /// Each pixel's values are the plane's channels in their order, the
    /// lone channel's first; those past the plane's channels are not read.
    ///
    /// # Panics
    ///
    /// Where there are no pixels or more than sixteen, or the mode has no
    /// lone channel or no indices of so many bits for it.
    #[must_use]
    pub fn of(shape: Shape, pixels: &[[u8; 4]]) -> Self {
        assert!(
            (1..=16).contains(&pixels.len()),
            "a plane of 1 to 16 pixels"
        );
        let m = shape.mode.info();
        let two = m.index_bits2 != 0;
        assert!(two || !shape.lone, "a mode with a lone channel");
        assert!(
            shape.index_bits == m.index_bits || two && shape.index_bits == m.index_bits2,
            "indices of the mode's bits"
        );
        // Whether alpha is one of the mode's channels here, held or not.
        let alpha = m.alpha_bits != 0 && !two;
        let p_one = alpha && shape.opaque;
        let (channels, bits) = if shape.lone {
            (1, m.alpha_bits)
        } else {
            (if alpha && !p_one { 4 } else { 3 }, m.color_bits)
        };
        let p = shape.mode.p_bits();
        let mut texels = Texels {
            rgba: [[0; 4]; 16],
            mask: u16::MAX >> (16 - pixels.len()),
        };
        for (texel, pixel) in texels.rgba.iter_mut().zip(pixels) {
            texel[..channels].copy_from_slice(&pixel[..channels]);
        }
        Self {
            plane: Plane {
                n: pixels.len(),
                x: texels.rgba,
                channels,
                weight: [1; 4],
                bits,
                p,
                p_one,
                index_bits: shape.index_bits,
                keep: Keep::NONE,
            },
            stats: Stats::of(&texels),
            mask: texels.mask,
            channels: [0, 1, 2, 3],
            weights: [1; 4],
            p_one: p_one && p != PBits::None,
            mode: shape.mode.number(),
            lone: shape.lone,
        }
    }

    /// The pixels the plane fits.
    #[must_use]
    pub fn pixels(&self) -> usize {
        self.plane.n
    }

    /// The channels the plane interpolates, alpha held at 255 left out.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.plane.channels
    }

    /// The squared error of the reference fit, each channel's by its
    /// weight.
    #[must_use]
    pub fn reference(&self) -> u64 {
        self.plane.fit().error
    }

    /// The squared error with the least-squares endpoints of `indices`,
    /// one a pixel, each channel's by its weight.
    ///
    /// They are quantised as the reference fit quantises them, under each
    /// setting of the P-bits, and each pixel is then at its nearest index:
    /// the least error of those settings.
    ///
    /// # Panics
    ///
    /// Where a pixel's index is past those of the plane's bits.
    #[must_use]
    pub fn with_indices(&self, indices: &[u8; 16]) -> u64 {
        assert!(
            indices[..self.plane.n]
                .iter()
                .all(|index| index >> self.plane.index_bits == 0),
            "indices of the plane's bits"
        );
        self.plane.solve(indices).error
    }

    /// The squared error with the endpoints whose stored values are
    /// `stored` and whose P-bits are `p`, 0 in a mode without them, each
    /// pixel at its nearest index and each channel's error by its weight.
    ///
    /// # Panics
    ///
    /// Where a value is more than the mode stores, or the P-bits are not a
    /// setting the plane can take.
    #[must_use]
    pub fn with_ends(&self, stored: [[u8; 4]; 2], p: [u8; 2]) -> u64 {
        let held = stored.iter().all(|end| {
            let mut values = end[..self.plane.channels].iter();
            values.all(|&value| u16::from(value) >> self.plane.bits == 0)
        });
        assert!(
            held && self.plane.settings().contains(&p),
            "endpoints the plane can store"
        );
        self.plane.assign(&Ends { stored, p }).error
    }

    /// Whether `other` has the same pixels, channels and weights, which
    /// are all the cluster fit's sort, scan and choice of the best cuts
    /// take: those could be done once for both.
    #[must_use]
    pub fn sorts_as(&self, other: &Self) -> bool {
        let (a, b) = (&self.plane, &other.plane);
        a.n == b.n
            && a.channels == b.channels
            && a.weight[..a.channels] == b.weight[..b.channels]
            && a.x[..a.n]
                .iter()
                .zip(&b.x[..b.n])
                .all(|(a_x, b_x)| a_x[..a.channels] == b_x[..b.channels])
    }

    /// The bits of each index.
    #[must_use]
    pub fn index_bits(&self) -> u8 {
        self.plane.index_bits
    }

    /// The squared error of the quick fit under `tuning`.
    #[must_use]
    pub fn quick(&self, tuning: &Tuning) -> u64 {
        self.quick_fit(tuning).error
    }

    /// The squared error of the quick fit under `tuning`, each pixel then
    /// at its nearest index and the stored values searched as `polish`
    /// says.
    ///
    /// # Panics
    ///
    /// Where the plane's indices are of four bits, as mode 6's are: the
    /// searches hold two or three.
    #[must_use]
    pub fn quick_polished(&self, tuning: &Tuning, polish: Polish) -> u64 {
        assert!(
            self.plane.index_bits <= 3,
            "a plane with two- or three-bit indices"
        );
        let fitted = self.quick_fit(tuning);
        let ends = Ends {
            stored: fitted.stored,
            p: fitted.p,
        };
        self.plane.polish_ends(&ends, polish.told()).error
    }

    fn quick_fit(&self, tuning: &Tuning) -> quick::Fitted {
        let plane = quick::Plane {
            stats: &self.stats,
            mask: self.mask,
            channels: self.channels,
            count: self.plane.channels,
            weight: self.weights,
            // The weights as they are, each a unit of the uniform metric's
            // error, as the other hooks on a block read them.
            shift: 0,
            bits: self.plane.bits,
            p: self.plane.p,
            p_one: self.p_one,
            index_bits: self.plane.index_bits,
            keep: quick::Keep::NONE,
        };
        plane.fit_along(tuning, None)
    }

    /// The squared error of the cluster fit run as `how` says.
    ///
    /// # Panics
    ///
    /// Where the plane's indices are not of two bits, or `how` names a
    /// level this machine does not have.
    #[must_use]
    pub fn cluster(&self, how: &Cluster) -> u64 {
        let told = cluster::How {
            kept: how.kept.clamp(1, MOST_KEPT),
            turns: how.turns,
            refine: how.refine,
            ranked: how.ranked.map(|ranked| ranked.min(MOST_KEPT as u8)),
            settings: how.settings,
            runs: how.runs,
            polish: how.polish.told(),
        };
        assert_eq!(self.plane.index_bits, 2, "a plane with two-bit indices");
        match how.level {
            None => self.plane.cluster(&told).error,
            Some(level) => {
                let Some(token) = level.within(crate::level::best()) else {
                    panic!("{level:?} is not a level this machine has");
                };
                self.plane.cluster_at(token, &told).error
            }
        }
    }
}

/// The planes with `index_bits` bits an index of the block `rgba` coded as
/// `choice` under `metric`, every pixel of the block the image's.
///
/// With two bits, they are a subset each in modes 2, 3 and 7; the colours,
/// the lone channel or both in modes 4 and 5, as the index selector says;
/// none in the other modes. With three, a subset each in modes 0 and 1,
/// and one of mode 4's two. An opaque block's alpha is held at 255, as an
/// encode holds it, and a plane of nothing else is none.
#[must_use]
pub fn subset_planes(
    rgba: &[[u8; 4]; 16],
    metric: Metric,
    choice: Choice,
    index_bits: u8,
) -> [Option<SubsetPlane>; 3] {
    let texels = Texels {
        rgba: *rgba,
        mask: u16::MAX,
    };
    let weights = super::weights_of(metric, &texels);
    let mode = choice.mode();
    let m = mode.info();
    // The channel each slot of an endpoint holds: under a rotation, alpha
    // and a colour change places.
    let rotation = usize::from(choice.rotation());
    let mut source = [0usize, 1, 2, 3];
    if rotation != 0 {
        source.swap(3, rotation - 1);
    }
    let alpha = if rotation == 0 { 3 } else { rotation - 1 };
    let held = m.alpha_bits != 0 && texels.opaque() && weights[3] != 0;
    // Each set of indices: its slots, their bits, its index bits, and
    // whether it is the lone channel's.
    let layers = if m.index_bits2 == 0 {
        let slots = if m.alpha_bits == 0 { 0..3 } else { 0..4 };
        [
            (slots, m.color_bits, m.index_bits, false),
            (0..0, 0, 0, false),
        ]
    } else {
        let swapped = choice.index_selector();
        let (narrow, wide) = (m.index_bits, m.index_bits2);
        [
            (
                0..3,
                m.color_bits,
                if swapped { wide } else { narrow },
                false,
            ),
            (
                3..4,
                m.alpha_bits,
                if swapped { narrow } else { wide },
                true,
            ),
        ]
    };
    let subset_of = bptc::partition(m.subsets, choice.partition());
    let mut planes = [None, None, None];
    let mut count = 0;
    let mut stats = None;
    for subset in 0..m.subsets {
        let mut mask = 0u16;
        for (pixel, &of) in subset_of.iter().enumerate() {
            mask |= u16::from(of == subset) << pixel;
        }
        for (slots, bits, layer_bits, lone) in layers.iter().cloned() {
            if slots.is_empty() || layer_bits != index_bits {
                continue;
            }
            let holds = held && slots.contains(&alpha);
            let mut plane = Plane {
                n: 0,
                x: [[0; 4]; 16],
                channels: 0,
                weight: [0; 4],
                bits,
                p: mode.p_bits(),
                p_one: holds,
                index_bits,
                keep: Keep::NONE,
            };
            let mut channels = [0; 4];
            for slot in slots {
                if holds && slot == alpha {
                    continue;
                }
                channels[plane.channels] = source[slot];
                plane.weight[plane.channels] = weights[source[slot]];
                plane.channels += 1;
            }
            if plane.channels == 0 {
                continue;
            }
            for (pixel, texel) in rgba.iter().enumerate() {
                if mask >> pixel & 1 != 0 {
                    let values = plane.x[plane.n].iter_mut().zip(&channels);
                    for (value, &channel) in values.take(plane.channels) {
                        *value = texel[channel];
                    }
                    plane.n += 1;
                }
            }
            let stats = stats.get_or_insert_with(|| Stats::of(&texels)).clone();
            planes[count] = Some(SubsetPlane {
                plane,
                stats,
                mask,
                channels,
                weights,
                p_one: holds && mode.p_bits() != PBits::None,
                mode: mode.number(),
                lone,
            });
            count += 1;
        }
    }
    planes
}
