//! Planes with two-bit indices, one at a time, as a choice lays them out
//! for a block: for measuring the ordered cluster fit against the
//! reference fit and the quick fit, plane by plane.

use crate::Level;
use crate::block::PBits;
use crate::choice::Choice;
use crate::encode::Metric;
use crate::encode::analytic::Tuning;
use crate::encode::analytic::quick;
use crate::encode::analytic::stats::Stats;
use crate::encode::plane::{Keep, Plane, cluster};
use crate::encode::texels::Texels;
use crate::tables;

/// The most cuts [`Cluster::kept`] can be.
pub const MOST_KEPT: usize = cluster::MOST_KEPT;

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
    /// Where not 0, how many cuts are kept by their unrounded error and
    /// ranked again by the error of their endpoints rounded to the nearest
    /// stored values, the best [`Cluster::kept`] of those then fitted: 0
    /// to [`MOST_KEPT`].
    pub ranked: usize,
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
        ranked: MOST_KEPT,
        level: None,
    };
}

/// One plane with two-bit indices of a block coded as some choice: a
/// subset's pixels in the channels one set of indices interpolates, laid
/// out once for each of the three fits.
#[derive(Clone, Debug)]
pub struct TwoBit {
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

impl TwoBit {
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

    /// The squared error of the quick fit under `tuning`.
    #[must_use]
    pub fn quick(&self, tuning: &Tuning) -> u64 {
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
            index_bits: 2,
            keep: quick::Keep::NONE,
        };
        plane.fit_along(tuning, None).error
    }

    /// The squared error of the cluster fit run as `how` says.
    ///
    /// # Panics
    ///
    /// Where `how` names a level this machine does not have.
    #[must_use]
    pub fn cluster(&self, how: &Cluster) -> u64 {
        let told = cluster::How {
            kept: how.kept.clamp(1, MOST_KEPT),
            turns: how.turns,
            refine: how.refine,
            ranked: how.ranked.min(MOST_KEPT),
        };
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

/// The planes with two-bit indices of the block `rgba` coded as `choice`
/// under `metric`, every pixel of the block the image's.
///
/// They are a subset each in modes 2, 3 and 7; the colours, the lone
/// channel or both in modes 4 and 5, as the index selector says; none in
/// the other modes. An opaque block's alpha is held at 255, as an encode
/// holds it, and a plane of nothing else is none.
#[must_use]
pub fn two_bit_planes(rgba: &[[u8; 4]; 16], metric: Metric, choice: Choice) -> [Option<TwoBit>; 3] {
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
    let subset_of = tables::partition(m.subsets, choice.partition());
    let mut planes = [None, None, None];
    let mut count = 0;
    let mut stats = None;
    for subset in 0..m.subsets {
        let mut mask = 0u16;
        for (pixel, &of) in subset_of.iter().enumerate() {
            mask |= u16::from(of == subset) << pixel;
        }
        for (slots, bits, index_bits, lone) in layers.iter().cloned() {
            if slots.is_empty() || index_bits != 2 {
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
            planes[count] = Some(TwoBit {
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
