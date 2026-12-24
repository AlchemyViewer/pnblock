//! Encoding an image: [`Encoder`] cuts a caller's pixels into blocks,
//! decides how each is coded and fits it.
//!
//! The deciding and the fitting are apart. Whatever decides makes a
//! [`Choice`] a block, and one fitter obeys it, so [`Encoder::encode`],
//! which decides for itself, and an encode told its choices
//! ([`Job::choices`]) differ in nothing else. The [`Report`] holds the
//! error of every block written as it decodes: the reference effort
//! decodes each block again with the crate's own decoder, and the others
//! take the error their fit has already found by the decoder's own
//! arithmetic, which a build with debug assertions checks against a
//! decode, as the tests do.
//!
//! Five efforts exist so far. [`Effort::Fastest`] and [`Effort::Faster`]
//! estimate each block's choice from a few closed forms of its statistics
//! and fit it once, in vector code.
//! [`Effort::Fast`] and [`Effort::Default`] predict each block's choice
//! from its statistics and fit it in closed form: the better of one or
//! two choices, or the best of a few. [`Effort::Reference`] fits every choice a block allows as
//! well as scalar code can: the oracle the others are held to, and many
//! thousands of times too slow for anything else.

mod analytic;
mod check;
mod escalate;
mod exhaustive;
mod fit;
mod grey;
mod job;
#[cfg(feature = "unstable-measure")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub mod measure;
#[cfg(any(feature = "unstable-measure", test))]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub mod metrics;
#[cfg(feature = "parallel")]
mod parallel;
mod perceptual;
mod plane;
#[cfg(feature = "unstable-rdo")]
mod rdo;
mod scalar;
mod solid;
#[cfg(test)]
mod tests;
mod told;
#[cfg(any(feature = "unstable-measure", test))]
mod visible;

use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::encode::color::check::{Checks, Limit};
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;
use crate::encode::color::{AlphaCounts, sum};
use crate::encode::size::{Size, counted, readable};
use crate::encode::{Effort, Metric, REFERENCE, no_reference};
use crate::error::Error;
use crate::format::Format;
use crate::level::Level;
use crate::pixels::Pixels;
use fit::Fitted;
pub use job::Job;

/// How RDO trades error for a smaller size once the blocks are compressed
/// ([`Settings::with_rdo`]).
///
/// Needs the `unstable-rdo` feature. RDO is still being tuned, so it isn't
/// covered by semantic versioning: it may change, or go, in any release.
// `Eq` and `Hash` are promises once published: every variant, now and
// later, carries integer or fixed-point values, never floats.
#[cfg(feature = "unstable-rdo")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-rdo")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Rdo {
    /// The trade for any texture but a normal map.
    ///
    /// Each effort has its own trade, tuned on colour, normal and material
    /// textures so that the quality it gives up stays small, under
    /// [`Metric::Uniform`] and [`Metric::Perceptual`] alike. The
    /// [guide](crate#a-disk-cache) gives figures. [`Effort::Reference`] has
    /// none: it writes the same blocks with RDO as without.
    Standard,
    /// The trade for normal maps: [`Effort::Fastest`]'s, at every effort.
    ///
    /// At the efforts above [`Effort::Fastest`], it keeps more of a normal
    /// map's angles than [`Rdo::Standard`] does, for about half the saving. The
    /// [guide](crate#a-disk-cache) gives figures. At [`Effort::Fastest`] it is
    /// the same as [`Rdo::Standard`], and [`Effort::Reference`] has none.
    NormalMap,
}

/// How an [`Encoder`] encodes.
///
/// Start from [`Settings::new`] with an [`Effort`], and add what you need with
/// the `with_*` methods. The `without_*` methods clear an option again:
///
/// ```
/// use pnblock::bc7::{Encoder, Settings};
/// use pnblock::{Effort, Metric};
///
/// let settings = Settings::new(Effort::Default)
///     .with_metric(Metric::Perceptual)
///     .with_threshold(16);
/// let encoder = Encoder::new(settings);
/// assert_eq!(encoder.settings().threshold(), Some(16));
/// ```
///
/// The default settings are those of [`Effort::Default`].
// `Eq` and `Hash` are promises once published: every option, now and
// later, holds integer or fixed-point values, never floats. So are `Copy`
// and `Settings::new` being a `const fn`: settings hold nothing that is not
// `Copy`, and every effort and metric must set up in `const`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Settings {
    /// How much work an encode does for its quality.
    effort: Effort,
    /// What an encode counts as error.
    metric: Metric,
    /// Where set, an encode counts the blocks that decode further than
    /// this from the pixels ([`Report::over`]).
    threshold: Option<u8>,
    /// Where set, with a threshold, an encode encodes the blocks over the
    /// threshold again with this effort ([`Settings::with_escalation`]).
    escalation: Option<Effort>,
    /// Whether the threshold leaves out the colour of pixels whose alpha
    /// is 0 ([`Settings::with_clear_color_ignored`]).
    clear_color_ignored: bool,
    /// Whether an encode counts the pixels' alpha by class
    /// ([`Report::alpha`]).
    alpha_counts: bool,
    /// Where set, an encode chooses its blocks again for their size after
    /// a compressor ([`Settings::with_rdo`]).
    #[cfg(feature = "unstable-rdo")]
    rdo: Option<Rdo>,
    /// Whether every pixel whose alpha is 0 or 255 decodes to exactly that
    /// ([`Settings::with_exact_extremes`]).
    exact_extremes: bool,
}

impl Settings {
    /// Creates the settings of `effort`, with [`Metric::Uniform`] and nothing
    /// counted besides the error.
    #[must_use]
    pub const fn new(effort: Effort) -> Self {
        Self {
            effort,
            metric: Metric::Uniform,
            threshold: None,
            escalation: None,
            clear_color_ignored: false,
            alpha_counts: false,
            #[cfg(feature = "unstable-rdo")]
            rdo: None,
            exact_extremes: false,
        }
    }

    /// Returns these settings with `effort`, and the rest as they are.
    #[must_use]
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Returns these settings with `metric`.
    #[must_use]
    pub const fn with_metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }

    /// Returns these settings with the blocks over `threshold` counted.
    ///
    /// After each encode, its blocks are decoded and compared with the pixels.
    /// [`Report::over`] counts the blocks where any pixel of the image differs
    /// from its decode by more than `threshold`, in a channel the metric
    /// counts. Pixels of a block that lie past the image's edge aren't looked
    /// at.
    ///
    /// It doesn't change any block itself. An escalation
    /// ([`Settings::with_escalation`]) encodes the blocks over it again, and
    /// RDO (`Settings::with_rdo`, with the `unstable-rdo` feature) is held to
    /// it.
    ///
    /// Every channel the metric counts is compared, alpha too. Under
    /// [`Metric::Uniform`], an RGB image is taken as having alpha 255, so an
    /// alpha that decodes to anything else counts.
    #[must_use]
    pub const fn with_threshold(mut self, threshold: u8) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Returns these settings without a threshold, as
    /// [`Settings::with_threshold`] sets it: no block is counted over.
    ///
    /// An escalation ([`Settings::with_escalation`]) then changes nothing, and
    /// RDO (`Settings::with_rdo`) is held to no threshold.
    #[must_use]
    pub const fn without_threshold(mut self) -> Self {
        self.threshold = None;
        self
    }

    /// Returns these settings with the blocks over the threshold encoded again
    /// at `effort`.
    ///
    /// After each encode, each block that decodes further than the threshold
    /// from the pixels ([`Settings::with_threshold`]) is encoded again at
    /// `effort`. The new block is kept if it is within the threshold, or if
    /// its error is lower. The report's error is that of the blocks kept, and
    /// [`Report::over`] counts the blocks still over.
    ///
    /// [`Effort::Fast`] and [`Effort::Default`] fit each block several ways,
    /// and normally keep the one with the least error. Here, if that one is
    /// over the threshold and another isn't, they keep the best of those that
    /// aren't. A block brought within it this way can have more squared error
    /// than before, so the image's PSNR can fall a little.
    ///
    /// This suits a viewer that keeps a texture's pixels when too many of its
    /// blocks are over: the [guide](crate#re-encoding-the-worst-blocks) shows
    /// how. On its 44 textures, with a threshold of 16, [`Effort::Fastest`]
    /// escalating to [`Effort::Default`] left fewer blocks over than
    /// [`Effort::Default`] alone, in under a third of its time: only the
    /// blocks over are encoded again, about 1.5% of all the blocks there.
    ///
    /// Some details:
    ///
    /// - Without a threshold, it changes nothing.
    /// - [`Effort::Fast`] and [`Effort::Default`] can escalate to themselves,
    ///   to look for blocks within the threshold. Otherwise, an effort no
    ///   higher than the encoder's own seldom finds a better block.
    /// - An encode given its choices ([`Job::choices`]) follows them, and
    ///   encodes no block again.
    /// - A block at the image's edge is encoded again with the pixels it lacks
    ///   copied from those it has. Its error counts only the pixels it has, as
    ///   always.
    #[must_use]
    pub const fn with_escalation(mut self, effort: Effort) -> Self {
        self.escalation = Some(effort);
        self
    }

    /// Returns these settings without an escalation, as
    /// [`Settings::with_escalation`] sets it: the blocks over the threshold
    /// are counted, and not encoded again.
    #[must_use]
    pub const fn without_escalation(mut self) -> Self {
        self.escalation = None;
        self
    }

    /// Returns these settings with the threshold ignoring clear pixels'
    /// colour, or not.
    ///
    /// It ignores the colour if `ignored` is true, and counts it if false.
    ///
    /// A pixel whose alpha is 0 is then held to the threshold
    /// ([`Settings::with_threshold`]) in alpha alone. Its red, green and blue
    /// may decode to anything without putting its block over, both in
    /// [`Report::over`] and for an escalation ([`Settings::with_escalation`]).
    ///
    /// The error the report sums still counts every channel. The only blocks
    /// that change are those an escalation encodes again, and those RDO
    /// (`Settings::with_rdo`) changes: the threshold holds RDO in the same
    /// way, with the colour of clear pixels left out.
    ///
    /// It suits a viewer that premultiplies alpha, or that doesn't filter
    /// across pixels whose alpha is 0, so their colour never shows. A viewer
    /// that filters straight alpha shows that colour at the edges of what it
    /// draws. On a texture whose clear pixels hold colour unrelated to their
    /// neighbours', most blocks can be over without this setting. An RGB image
    /// has no clear pixels.
    ///
    /// It is off by default.
    #[must_use]
    pub const fn with_clear_color_ignored(mut self, ignored: bool) -> Self {
        self.clear_color_ignored = ignored;
        self
    }

    /// Returns these settings with the image's pixels counted by their alpha
    /// if `counted` is true: clear, opaque and in between ([`Report::alpha`]).
    /// It doesn't change any block.
    ///
    /// It is off by default.
    #[must_use]
    pub const fn with_alpha_counts(mut self, counted: bool) -> Self {
        self.alpha_counts = counted;
        self
    }

    /// Returns these settings with exact extremes if `exact` is true: every
    /// pixel whose alpha is 0 or 255 decodes to exactly that, at every effort.
    ///
    /// It holds whatever that costs the rest of the block. Use it when your
    /// renderer treats those pixels specially: for alpha testing, for sorting
    /// clear pixels from opaque ones, or for premultiplied edges.
    ///
    /// Without it, an effort may let such a pixel decode a little off where
    /// that serves the block better. An opaque block's alpha is kept at 255
    /// either way.
    ///
    /// Each effort pins alpha's endpoints to the 0 and 255 a subset holds, and
    /// gives each such pixel only the indices that keep it. Every effort but
    /// [`Effort::Reference`], which tries every choice anyway, also tries such
    /// a block in modes 4 and 5, whose alpha has indices of its own, so that
    /// the colours lose little. On a set of textures with alpha:
    ///
    /// - colour PSNR fell by at most 0.03 dB at the median, by effort, and by
    ///   4.6 dB at most on any one texture;
    /// - alpha PSNR fell by 0.6 dB at most on any one texture, and rose by up
    ///   to 17.6 dB.
    ///
    /// Some details:
    ///
    /// - Where the metric gives alpha no weight ([`Metric::Weights`] with alpha
    ///   0), alpha isn't looked at, and the setting does nothing.
    /// - An encode given choices ([`Job::choices`]) follows them. A choice
    ///   of a mode that stores no alpha decodes every pixel's alpha to 255,
    ///   which an encode's own choices never do for a block with alpha.
    /// - An escalation ([`Settings::with_escalation`]) and RDO
    ///   (`Settings::with_rdo`) keep every such pixel exact.
    /// - Every [`Level`] writes the same blocks.
    ///
    /// It is off by default.
    #[must_use]
    pub const fn with_exact_extremes(mut self, exact: bool) -> Self {
        self.exact_extremes = exact;
        self
    }

    /// Returns these settings with RDO (rate-distortion optimisation): each
    /// block, once encoded, is chosen again for its size after a general
    /// compressor (Zstandard, Deflate, LZ4) as well as for its error.
    ///
    /// Use it for blocks kept in a cache that compresses them. Blocks that go
    /// straight to the GPU gain nothing from it.
    ///
    /// # How it works
    ///
    /// RDO goes through the blocks in rows from the top. It chooses each block
    /// from among itself and blocks made from the blocks before it and above
    /// it, which are already final. The choice weighs the block's error plus a
    /// price on its size, in a model of such a compressor. Each row starts
    /// afresh, with no block before its first.
    ///
    /// # What it protects
    ///
    /// - A block's error grows at most to the largest of: twice its own, the
    ///   mean error of its row's blocks, or 4 in [`Metric::Uniform`]'s units
    ///   (about 60 dB over a block). So a texture or map the encode made nearly
    ///   lossless can fall towards 60 dB per block.
    /// - An alpha of 0 or 255 that decoded exactly stays exact.
    /// - With a threshold ([`Settings::with_threshold`]), no block within it
    ///   goes past it, and no block past it goes further past it, in the
    ///   channels the threshold counts.
    /// - A row of blocks the encode made exact, every block of it, is left as
    ///   it is, so an image the encode made exact stays exact.
    /// - A block of one colour is left as it is, so it decodes to its colour
    ///   exactly, as the same bytes wherever it lies.
    /// - A block with alpha is never coded in a mode that stores none.
    ///
    /// The report is of the blocks written, and [`Report::rewritten`] counts
    /// the blocks RDO changed.
    ///
    /// # What it saves
    ///
    /// On the textures the [guide](crate#a-disk-cache) gives figures for, with
    /// each texture's blocks packed as one frame at Zstandard's level 3, the
    /// blocks came to 0.86 to 0.96 of their size without RDO, by set, effort
    /// and metric. [`Effort::Fastest`], which trades least, saves least. A few
    /// textures packed up to 17% larger instead; the guide shows how a cache
    /// can keep the smaller.
    ///
    /// Every metric uses its effort's trade, and the scores held under
    /// [`Metric::Uniform`] and [`Metric::Perceptual`] alike. [`Rdo::NormalMap`]
    /// trades less at the efforts above [`Effort::Fastest`], keeping more of a
    /// normal map's angles. RDO takes about 1.8 to 2.1 µs per block on one
    /// core, some 25 to 30 times [`Effort::Fastest`]'s encode.
    ///
    /// # Bands and exceptions
    ///
    /// - A band encoded below the row of blocks above it ([`Job::below`]) is
    ///   chosen as the whole image's encode chooses it. Bands encoded this
    ///   way, in order from the top, write the whole image's blocks, as long
    ///   as every band but the last is a whole number of rows of blocks: a
    ///   multiple of 4 rows of pixels.
    /// - A band encoded without the row above it is chosen as if no row lay
    ///   above. So bands encoded apart, on separate threads for example, write
    ///   other blocks than the whole image's, depending on where it is split.
    /// - An encode given its choices ([`Job::choices`]) follows them, and
    ///   changes no block afterwards.
    /// - [`Effort::Reference`] has no RDO: it writes the same blocks with this
    ///   setting as without.
    /// - Under [`Metric::Weights`], weights that sum past 255 after dividing by
    ///   their greatest common divisor leave the blocks as the effort made
    ///   them, and [`Report::rewritten`] gives `Some(0)`.
    /// - Every [`Level`] writes the same blocks.
    ///
    /// To use RDO with heavy weights, scale them down until they sum to 255 or
    /// less. The blocks change a little, since the ratios round:
    ///
    /// ```
    /// use pnblock::bc7::{Encoder, Rdo, Settings};
    /// use pnblock::{Effort, Format, Metric, Pixels};
    ///
    /// // A 16×16 gradient, to give RDO something to do.
    /// let rgba: Vec<u8> = (0..16 * 16u32)
    ///     .flat_map(|i| [i as u8, 128, 255 - i as u8, 255])
    ///     .collect();
    /// let pixels = Pixels::rgba8(&rgba, 16, 16, 16 * 4);
    /// let mut blocks = vec![0u8; Format::Bc7.blocks_len(16, 16).unwrap()];
    /// let rdo = Settings::new(Effort::Fast).with_rdo(Rdo::Standard);
    ///
    /// // These sum to 2,000, so RDO leaves every block as it is.
    /// let heavy = rdo.with_metric(Metric::Weights([299, 587, 114, 1000]));
    /// let report = Encoder::new(heavy).encode(pixels, &mut blocks)?;
    /// assert_eq!(report.rewritten(), Some(0));
    ///
    /// // About the same ratios, summing to 200.
    /// let light = rdo.with_metric(Metric::Weights([30, 59, 11, 100]));
    /// let report = Encoder::new(light).encode(pixels, &mut blocks)?;
    /// assert!(report.rewritten().unwrap() > 0);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    ///
    /// # Stability
    ///
    /// Needs the `unstable-rdo` feature. RDO is still being tuned, so it
    /// isn't covered by semantic versioning: the blocks it writes, its
    /// trade at each effort, and its API may change, or go, in any release.
    #[cfg(feature = "unstable-rdo")]
    #[cfg_attr(docsrs, doc(cfg(feature = "unstable-rdo")))]
    #[must_use]
    pub const fn with_rdo(mut self, rdo: Rdo) -> Self {
        self.rdo = Some(rdo);
        self
    }

    /// Returns these settings without RDO, as [`Settings::with_rdo`] sets it:
    /// the blocks are written as the effort makes them.
    ///
    /// Needs the `unstable-rdo` feature, as [`Settings::with_rdo`] does.
    #[cfg(feature = "unstable-rdo")]
    #[cfg_attr(docsrs, doc(cfg(feature = "unstable-rdo")))]
    #[must_use]
    pub const fn without_rdo(mut self) -> Self {
        self.rdo = None;
        self
    }

    /// Returns the [`Effort`]: how much work an encode does for its quality.
    #[must_use]
    pub const fn effort(&self) -> Effort {
        self.effort
    }

    /// Returns the [`Metric`]: what an encode counts as error.
    #[must_use]
    pub const fn metric(&self) -> Metric {
        self.metric
    }

    /// Returns the threshold an encode counts the blocks over.
    ///
    /// `None` means it counts none ([`Settings::with_threshold`]).
    #[must_use]
    pub const fn threshold(&self) -> Option<u8> {
        self.threshold
    }

    /// Returns the effort that blocks over the threshold are encoded again at.
    ///
    /// `None` means they aren't encoded again ([`Settings::with_escalation`]).
    #[must_use]
    pub const fn escalation(&self) -> Option<Effort> {
        self.escalation
    }

    /// Returns whether the threshold ignores the colour of pixels whose alpha
    /// is 0 ([`Settings::with_clear_color_ignored`]).
    #[must_use]
    pub const fn clear_color_ignored(&self) -> bool {
        self.clear_color_ignored
    }

    /// Returns whether an encode counts the pixels by their alpha
    /// ([`Settings::with_alpha_counts`]).
    #[must_use]
    pub const fn alpha_counts(&self) -> bool {
        self.alpha_counts
    }

    /// Returns how RDO trades error for size ([`Settings::with_rdo`]), or
    /// `None` without RDO.
    ///
    /// Needs the `unstable-rdo` feature, as [`Settings::with_rdo`] does.
    #[cfg(feature = "unstable-rdo")]
    #[cfg_attr(docsrs, doc(cfg(feature = "unstable-rdo")))]
    #[must_use]
    pub const fn rdo(&self) -> Option<Rdo> {
        self.rdo
    }

    /// Returns whether every pixel whose alpha is 0 or 255 decodes to exactly
    /// that ([`Settings::with_exact_extremes`]).
    #[must_use]
    pub const fn exact_extremes(&self) -> bool {
        self.exact_extremes
    }
}

impl Default for Settings {
    /// The settings of [`Effort::Default`], as [`Settings::new`] makes them.
    fn default() -> Self {
        Self::new(Effort::Default)
    }
}

// As derived, but for RDO, printed only where it is set: so turning the
// `unstable-rdo` feature on, which Cargo does for every crate in a build,
// changes nothing printed.
impl core::fmt::Debug for Settings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut settings = f.debug_struct("Settings");
        settings
            .field("effort", &self.effort)
            .field("metric", &self.metric)
            .field("threshold", &self.threshold)
            .field("escalation", &self.escalation)
            .field("clear_color_ignored", &self.clear_color_ignored)
            .field("alpha_counts", &self.alpha_counts);
        #[cfg(feature = "unstable-rdo")]
        if self.rdo.is_some() {
            settings.field("rdo", &self.rdo);
        }
        settings
            .field("exact_extremes", &self.exact_extremes)
            .finish()
    }
}

/// What an encode did: the error of its blocks as they decode, how many it
/// coded in each mode, and anything else the settings asked it to count.
///
/// # The error
///
/// The error is the squared error of every block as it decodes, against the
/// image's pixels, with each channel counted by the encoder's [`Metric`].
/// Pixels of a block at the image's edge that lie beyond the image aren't
/// counted.
///
/// The error's unit is the metric's:
///
/// - under [`Metric::Uniform`], a unit of a channel's 8-bit value, squared;
/// - under [`Metric::Weights`], that times each channel's weight;
/// - under [`Metric::Perceptual`], 32nds of it, by the effort's own weights.
///
/// A report doesn't record which. Reports made under different metrics,
/// different weights or, under [`Metric::Perceptual`], different efforts are in
/// different units: their errors can't be compared or added up.
/// [`Report::psnr`] is on one scale for all.
///
/// # Merging
///
/// Reports of separate bands of an image add up with [`Report::merge`]. The
/// default report is that of no blocks: it counts nothing, and merges into any
/// other as nothing.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Report {
    error: u64,
    worst: u64,
    pixels: u64,
    /// The pixels, each by the sum of its channels' weights.
    weight: u64,
    modes: [u64; 8],
    /// The blocks over the settings' threshold; none without one.
    over: Option<u64>,
    /// The pixels with alpha 0, 255 and between; none where the settings
    /// do not ask for them.
    alpha: Option<AlphaCounts>,
    /// The blocks the settings' pass for size changed; none without one.
    #[cfg(feature = "unstable-rdo")]
    rewritten: Option<u64>,
}

impl Report {
    /// Returns the squared error of every block, summed, in the metric's unit
    /// (see [`Report`]).
    #[must_use]
    pub const fn error(&self) -> u64 {
        self.error
    }

    /// Returns the squared error of the block with the most error.
    ///
    /// It is in the metric's unit (see [`Report`]).
    #[must_use]
    pub const fn worst(&self) -> u64 {
        self.worst
    }

    /// Returns the peak signal-to-noise ratio of the encode, in decibels:
    /// higher is closer.
    ///
    /// It is that of the four channels together, each counted by its weight in
    /// the metric. It is infinite where every pixel decodes exactly.
    ///
    /// Alpha counts under [`Metric::Uniform`], in an opaque image too, whose
    /// alpha decodes exactly: such an image scores 1.2 dB higher than its
    /// colours alone. To measure those, give alpha no weight, as in
    /// `Metric::Weights([1, 1, 1, 0])`.
    ///
    /// ```
    /// use pnblock::bc7::{Encoder, Settings};
    /// use pnblock::{Effort, Pixels};
    ///
    /// let rgba: Vec<u8> = (0..=255).flat_map(|i| [i, 128, 255 - i, 255]).collect();
    /// let encoder = Encoder::new(Settings::new(Effort::Default));
    /// let mut blocks = [0; 16 * 16];
    /// let report = encoder.encode(Pixels::rgba8(&rgba, 16, 16, 16 * 4), &mut blocks)?;
    /// assert!(report.psnr() > 40.0);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    #[must_use]
    pub fn psnr(&self) -> f64 {
        if self.error == 0 {
            return f64::INFINITY;
        }
        10.0 * libm::log10(255.0 * 255.0 * self.weight as f64 / self.error as f64)
    }

    /// Returns the number of pixels encoded: the image's own, which the error
    /// is summed over.
    #[must_use]
    pub const fn pixels(&self) -> u64 {
        self.pixels
    }

    /// Returns the number of blocks encoded.
    #[must_use]
    pub fn blocks(&self) -> u64 {
        self.modes.iter().sum()
    }

    /// Returns the number of blocks that are over the threshold.
    ///
    /// Those are the blocks that decode further than it from their pixels.
    /// `None` means no threshold was set ([`Settings::with_threshold`]).
    ///
    /// The blocks are counted after any are encoded again
    /// ([`Settings::with_escalation`]), with the colour of clear pixels left
    /// out if the settings say so ([`Settings::with_clear_color_ignored`]).
    /// `Some(0)` means a threshold was set and no block is over it.
    #[must_use]
    pub const fn over(&self) -> Option<u64> {
        self.over
    }

    /// Returns how many of the image's pixels are clear, opaque and in
    /// between.
    ///
    /// `None` means the settings didn't ask ([`Settings::with_alpha_counts`]).
    ///
    /// An image of three bytes per pixel has every pixel opaque.
    #[must_use]
    pub const fn alpha(&self) -> Option<AlphaCounts> {
        self.alpha
    }

    /// Returns the number of blocks RDO changed ([`Settings::with_rdo`]): those
    /// written differently from how the effort made them. `None` if the
    /// settings don't ask for RDO.
    ///
    /// `Some(0)` means RDO was asked for and no block changed. It is always
    /// `Some(0)`:
    ///
    /// - at [`Effort::Reference`], which has no RDO;
    /// - in an encode given its choices ([`Job::choices`]), which changes no
    ///   block for size;
    /// - under [`Metric::Weights`] that sum past 255 after dividing by their
    ///   greatest common divisor, where RDO leaves every block as it is
    ///   ([`Settings::with_rdo`] shows how to scale them down).
    ///
    /// Needs the `unstable-rdo` feature, as [`Settings::with_rdo`] does.
    #[cfg(feature = "unstable-rdo")]
    #[cfg_attr(docsrs, doc(cfg(feature = "unstable-rdo")))]
    #[must_use]
    pub const fn rewritten(&self) -> Option<u64> {
        self.rewritten
    }

    /// Returns the number of blocks coded in `mode`.
    #[must_use]
    pub const fn blocks_of(&self, mode: Mode) -> u64 {
        self.modes[mode.number() as usize]
    }

    /// Adds `other` to this report, as if the blocks of both encodes were one
    /// encode's.
    ///
    /// The errors add up only when both reports are in the same unit: made
    /// under the same metric and weights and, under [`Metric::Perceptual`], at
    /// the same effort (see [`Report`]). Nothing checks that they are.
    ///
    /// A count ([`Report::over`], [`Report::alpha`] or, with RDO,
    /// `Report::rewritten`) is the sum of the two reports' where both made it.
    /// It is `None` where either report has blocks it didn't count, because
    /// the count for those blocks isn't known. A report of no blocks, like the
    /// default one, has no uncounted blocks, so reports merged one by one into
    /// a default one count just what they would together.
    pub fn merge(&mut self, other: &Self) {
        let empty = [self.blocks() == 0, other.blocks() == 0];
        self.error = self.error.saturating_add(other.error);
        self.worst = self.worst.max(other.worst);
        self.pixels += other.pixels;
        self.weight = self.weight.saturating_add(other.weight);
        for (count, other) in self.modes.iter_mut().zip(other.modes) {
            *count += other;
        }
        *self = Self {
            over: sum([self.over, other.over], empty, |a, b| a + b),
            alpha: sum([self.alpha, other.alpha], empty, AlphaCounts::plus),
            #[cfg(feature = "unstable-rdo")]
            rewritten: sum([self.rewritten, other.rewritten], empty, |a, b| a + b),
            ..*self
        };
    }

    /// Counts one block of `mode` with `pixels` of the image's pixels and
    /// the squared error `error`.
    fn count(&mut self, mode: Mode, pixels: u32, error: u64) {
        self.error = self.error.saturating_add(error);
        self.worst = self.worst.max(error);
        self.pixels += u64::from(pixels);
        // A mode's number is under 8: the mask changes none, and spares a
        // check of each block's.
        self.modes[usize::from(mode.number()) & 7] += 1;
    }

    /// This report, set to count what `settings` ask counted, each from 0,
    /// and nothing else.
    fn counting(self, settings: &Settings) -> Self {
        Self {
            over: settings.threshold.map(|_| 0),
            alpha: settings.alpha_counts.then_some(AlphaCounts::NONE),
            #[cfg(feature = "unstable-rdo")]
            rewritten: settings.rdo.map(|_| 0),
            ..self
        }
    }
}

// As derived, but for the blocks RDO changed, printed only where they were
// counted: so turning the `unstable-rdo` feature on, which Cargo does for
// every crate in a build, changes nothing printed.
impl core::fmt::Debug for Report {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut report = f.debug_struct("Report");
        report
            .field("error", &self.error)
            .field("worst", &self.worst)
            .field("pixels", &self.pixels)
            .field("weight", &self.weight)
            .field("modes", &self.modes)
            .field("over", &self.over)
            .field("alpha", &self.alpha);
        #[cfg(feature = "unstable-rdo")]
        if self.rewritten.is_some() {
            report.field("rewritten", &self.rewritten);
        }
        report.finish()
    }
}

/// Working memory for the encoder's SIMD code, kept from one encode to the next
/// ([`Job::scratch`]).
///
/// It helps when you encode many small images, or an image a band at a time, or
/// encode on a thread with a small stack.
///
/// An encode without one, at every effort but [`Effort::Reference`], sets up
/// its working memory on the stack on every call. That takes a few hundred
/// nanoseconds, whatever the image's size, and a good deal of stack.
///
/// # Stack
///
/// These are the most stack an encode takes itself, beyond its caller's, in
/// an optimised x86-64 build, at AVX-512, AVX2 or SSE4.2. A threshold and RDO
/// add nothing to them, and neither does the image's size.
///
/// | Effort | Without a scratch | With a scratch | Given choices ([`Job::choices`]) |
/// |---|---|---|---|
/// | [`Effort::Fastest`], [`Effort::Faster`] | 120 KB | 35 KB | 120 KB |
/// | [`Effort::Fast`], [`Effort::Default`] | 220 KB | 40 KB | 190 KB |
/// | Any, escalating to [`Effort::Default`] | 230 KB | 50 KB | As its effort |
/// | [`Effort::Reference`] | 25 KB | 25 KB | 25 KB |
///
/// With a scratch, the first encode at an instruction set also sets the
/// scratch up for it, within these figures.
///
/// A thread needs more than this: room for your own frames and, on Windows,
/// about 33 KB for the guard page and Rust's handler for stack overflows.
/// Windows also reserves a thread's stack in steps of 64 KB. So in a release
/// build on Windows:
///
/// - an encode with a scratch runs on a 128 KB thread, with about 45 KB to
///   spare for your own frames;
/// - one without needs 192 KB at [`Effort::Fastest`] and [`Effort::Faster`],
///   256 KB at [`Effort::Fast`] and [`Effort::Default`], and 320 KB with an
///   escalation;
/// - one given choices needs 192 KB at [`Effort::Fastest`] and
///   [`Effort::Faster`], and 256 KB at [`Effort::Fast`] and
///   [`Effort::Default`];
/// - [`Effort::Reference`] needs 64 KB, unless it escalates.
///
/// On a job system's fiber or thread, which keeps no such room for Rust's
/// handler, an encode with a scratch needs about 40 KB beside your own
/// frames, or 50 KB with an escalation.
///
/// A debug build needs much more, and more again at SSE4.2. In a debug build
/// on Windows, allow these thread sizes, or build pnblock optimised in your
/// debug builds as [`Encoder`] shows. An escalation needs no more:
///
/// | Debug build | With a scratch | Without a scratch |
/// |---|---|---|
/// | AVX-512, AVX2 | 256 KB | 384 KB |
/// | SSE4.2 | 320 KB | 448 KB |
///
/// # Reuse
///
/// One encode after another with the same scratch sets it up once. It holds
/// nothing an encode reads before writing, so the blocks are the same with it
/// and without.
///
/// A scratch is about 260 KB, so keep it on the heap. [`Scratch::boxed`] makes
/// one there:
///
/// ```
/// use pnblock::bc7::Scratch;
///
/// # #[cfg(feature = "std")]
/// let scratch = Scratch::boxed();
/// ```
///
/// Without `std`, box one from a constant, which writes it in place, as
/// `boxed` does:
///
/// ```
/// use pnblock::bc7::Scratch;
///
/// const NEW: Scratch = Scratch::new();
/// let scratch = Box::new(NEW);
/// ```
///
/// `Box::new(Scratch::new())` makes it on the stack before moving it, and an
/// optimised build may hold two copies there, over 500 KB.
pub struct Scratch {
    lean: analytic::lean::Work,
    predict: analytic::predict::Work,
    /// The groups' arrays of lanes, kept at the instruction set of the
    /// encode that last set them up.
    rooms: analytic::predict::KeptRooms,
}

impl Scratch {
    /// Creates a scratch for any encode.
    ///
    /// It is about 260 KB, so keep it on the heap ([`Scratch`] says how).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lean: analytic::lean::Work::new(),
            predict: analytic::predict::Work::new(),
            rooms: analytic::predict::KeptRooms::None,
        }
    }

    /// Creates a scratch on the heap.
    ///
    /// It is boxed from a constant, so that it is written in place rather than
    /// on the stack first.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    #[must_use]
    pub fn boxed() -> std::boxed::Box<Self> {
        const NEW: Scratch = Scratch::new();
        std::boxed::Box::new(NEW)
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for Scratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Scratch").finish_non_exhaustive()
    }
}

/// A BC7 encoder: its settings chosen once, and used for any number of images.
///
/// The same pixels and settings make the same blocks on every machine, on every
/// instruction set, with the same version of pnblock; a later release may write
/// different, better blocks. An encode starts no threads, and allocates nothing
/// unless it is spread over a thread pool.
///
/// # Threads and bands
///
/// With the `parallel` feature, `Job::parallel` and `Job::parallel_in` spread
/// an encode over a rayon thread pool, RDO included, and write the same blocks
/// and report as on one thread.
///
/// You can also encode an image a band of rows at a time, and
/// [merge](Report::merge) the bands' reports. Every band but the last must be
/// a whole number of rows of blocks: a multiple of 4 rows of pixels
/// ([`Format::block_size`](crate::Format::block_size)). A band of another
/// height is accepted, but its blocks differ from the whole image's.
///
/// - **Without RDO,** bands are independent: encode them in any order, on as
///   many threads as you like, and they write the whole image's blocks.
/// - **With RDO** (`Settings::with_rdo`), each row of blocks is chosen with
///   the row above it in view. Encode the bands in order from the top, giving
///   each the last row of blocks of the band above ([`Job::below`]). Bands
///   encoded apart write other blocks, depending on where the image is split.
///
/// # Debug builds
///
/// In a debug build, the encoder is much slower than in an optimised one:
/// its SIMD kernels aren't inlined, and every block they make is checked
/// against the same block fitted one at a time. It also needs more stack
/// ([`Scratch`] gives figures). To build pnblock optimised in your debug
/// builds, add this to your `Cargo.toml`:
///
/// ```toml
/// [profile.dev.package.pnblock]
/// opt-level = 3
/// debug-assertions = false
/// ```
///
/// # Example
///
/// ```
/// use pnblock::bc7::{Encoder, Settings};
/// use pnblock::{Effort, Pixels};
///
/// // An 8×8 image is 2×2 blocks, of 16 bytes each.
/// let pixels = [90u8, 160, 220, 255].repeat(8 * 8);
/// let mut blocks = [0u8; 4 * 16];
/// let encoder = Encoder::new(Settings::new(Effort::Default));
/// let image = Pixels::rgba8(&pixels, 8, 8, 8 * 4);
/// let report = encoder.encode(image, &mut blocks)?;
/// assert_eq!(report.blocks(), 4);
/// # Ok::<(), pnblock::Error>(())
/// ```
// `Copy` and `Encoder::new` being a `const fn` are promises once published:
// an encoder holds nothing that is not `Copy`, such as a level cached in an
// atomic, and every effort and metric must set up in `const`. So an
// executor that spreads an encode over threads goes on `Job`, not here or
// on `Settings`.
#[derive(Clone, Copy)]
pub struct Encoder {
    settings: Settings,
    /// How the efforts count error.
    weigh: Weigh,
    /// How the error reported and the checks are counted: the efforts' in
    /// the metric's own units.
    counted: Weigh,
    /// How its blocks are encoded, as its effort and exactness say.
    path: Path,
    /// The instruction set the vector code runs on where the encoder is
    /// held to one; otherwise the machine's best, found at each encode.
    level: Option<fearless_simd::Level>,
    /// What `Fast` and `Default` look for blocks within, where the block they
    /// would keep is over it ([`analytic::Holds::limit`]): an escalation's
    /// encoder alone has one.
    limit: Option<Limit>,
}

impl Encoder {
    /// Creates an encoder with `settings`.
    #[must_use]
    pub const fn new(settings: Settings) -> Self {
        Self {
            settings,
            weigh: perceptual::weigh(settings.metric, settings.effort),
            counted: perceptual::weigh(settings.metric, settings.effort).counted(),
            path: Path::of(&settings),
            level: None,
            limit: None,
        }
    }

    /// Creates an encoder with `settings`, pinned to `level`.
    ///
    /// Returns `None` if the CPU doesn't support `level`.
    ///
    /// [`Level::available`] lists the levels the CPU supports. The level
    /// changes how fast an encode runs, but never what it writes: every level
    /// makes the same blocks.
    ///
    /// A build whose target already enables a level (one built for x86-64-v3
    /// has [`Level::Avx2`], for example) contains no code for lower levels, so
    /// an encoder pinned to a lower level runs the target's code instead.
    #[must_use]
    pub fn at(settings: Settings, level: Level) -> Option<Self> {
        let mut encoder = Self::new(settings);
        encoder.level = Some(level.within(crate::level::best())?);
        Some(encoder)
    }

    /// Returns the instruction set the encoder's SIMD code runs on.
    ///
    /// It is the level the encoder is pinned to ([`Encoder::at`]), or the
    /// machine's best, and `None` where that is none of [`Level`]'s.
    ///
    /// Every effort but [`Effort::Reference`] runs SIMD code at this level.
    /// The reference effort fits its blocks in scalar code, but its count of
    /// the blocks over the threshold ([`Settings::with_threshold`]), its alpha
    /// counts ([`Settings::with_alpha_counts`]) and an escalation
    /// ([`Settings::with_escalation`]) run SIMD code at this level too.
    ///
    /// Where it is `None`, the encoder runs what the build's target has: SSE2
    /// vector code on an x86 or x86-64 processor without SSE4.2, and scalar
    /// code on a target with no SIMD, such as WebAssembly without `simd128`.
    /// A build without `std` can't ask the processor, so it runs the target's
    /// instruction sets wherever it runs: an x86-64 build for the default
    /// target runs SSE2 code. The blocks are the same either way.
    #[must_use]
    pub fn level(&self) -> Option<Level> {
        crate::level::named(self.level.unwrap_or_else(crate::level::best))
    }

    /// Returns the settings the encoder was made with.
    #[must_use]
    pub const fn settings(&self) -> Settings {
        self.settings
    }

    /// Encodes the image `pixels` into `blocks`.
    ///
    /// `blocks` takes the image's blocks in rows from the top, 16 bytes each:
    /// one block for every 4×4 pixels, with the width and height rounded up to
    /// a multiple of 4. [`Format::Bc7.blocks_len(width, height)`](crate::Format::blocks_len)
    /// gives its length. A block that reaches past the right or bottom edge is
    /// fitted to the pixels the image has there, and to nothing else.
    ///
    /// Every encode promises that:
    ///
    /// - no block is the reserved one, whose first byte is 0;
    /// - a block whose pixels are all opaque decodes opaque at every pixel the
    ///   image has, unless the [`Metric`] gives alpha no weight, and only such
    ///   a block is coded in modes 0 to 3, which store no alpha, unless alpha
    ///   has no weight;
    /// - a block of one colour decodes to exactly that colour, and one colour
    ///   always makes the same bytes.
    ///
    /// Every effort but [`Effort::Reference`] sets up its working memory on the
    /// stack. In an optimised x86-64 build, that takes an encode to about
    /// 120 KB of stack at [`Effort::Fastest`] and [`Effort::Faster`], about
    /// 220 KB at [`Effort::Fast`] and [`Effort::Default`], and 230 KB with an
    /// escalation; a debug build takes much more. On a thread with a small
    /// stack, give the encode a scratch on the heap instead ([`Job::scratch`]),
    /// which brings it to about 40 KB, or 50 KB with an escalation.
    /// [`Scratch`] gives the figures, and the thread sizes to allow.
    ///
    /// # Errors
    ///
    /// Nothing is written when an error is returned. The error is:
    ///
    /// - [`Error::Source`] if the pixels aren't RGBA8, BGRA8 or RGB8;
    /// - [`Error::Weights`] if the settings' weights are all 0
    ///   ([`Metric::Weights`]);
    /// - [`Error::Blocks`] if `blocks` isn't the image's size;
    /// - [`Error::Stride`] if the image's stride is less than a row of its
    ///   pixels;
    /// - [`Error::Pixels`] if the image's buffer is too short for its rows;
    /// - [`Error::TooLarge`] if the image is larger than this platform can
    ///   address.
    pub fn encode(&self, pixels: Pixels<'_>, blocks: &mut [u8]) -> Result<Report, Error> {
        self.run(&pixels, None, blocks, None, &[])
    }

    /// Encodes the image `pixels` into a new buffer.
    ///
    /// Returns the blocks, and a report of them.
    ///
    /// It writes what [`Encoder::encode`] writes, and sizes the buffer for
    /// you. Needs the `std` feature, which is on by default.
    ///
    /// ```
    /// use pnblock::bc7::{Encoder, Settings};
    /// use pnblock::{Effort, PixelFormat, Pixels};
    ///
    /// let rgba = [90u8, 160, 220, 255].repeat(8 * 8);
    /// let pixels = Pixels::packed(&rgba, 8, 8, PixelFormat::Rgba8);
    /// let encoder = Encoder::new(Settings::new(Effort::Fast));
    /// let (blocks, report) = encoder.encode_to_vec(pixels)?;
    /// assert_eq!(blocks.len(), 4 * 16);
    /// assert_eq!(report.error(), 0);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::encode`], but for [`Error::Blocks`].
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn encode_to_vec(&self, pixels: Pixels<'_>) -> Result<(std::vec::Vec<u8>, Report), Error> {
        let mut blocks = crate::encode::size::buffer(Format::Bc7, &pixels)?;
        let report = self.encode(pixels, &mut blocks)?;
        Ok((blocks, report))
    }

    /// Starts an encode of the image `pixels` into `blocks`, with options.
    ///
    /// The [`Job`] it returns takes a [`Scratch`] to work in
    /// ([`Job::scratch`]), the row of blocks above a band ([`Job::below`]),
    /// and the choices to code each block as ([`Job::choices`]), in any mix.
    /// [`Job::encode`] runs it. With no options, it encodes just as
    /// [`Encoder::encode`] does.
    ///
    /// ```
    /// use pnblock::bc7::{Encoder, Scratch, Settings};
    /// use pnblock::{Effort, Pixels};
    ///
    /// let pixels = [90u8, 160, 220, 255].repeat(8 * 8);
    /// let mut blocks = [0u8; 4 * 16];
    /// let encoder = Encoder::new(Settings::new(Effort::Default));
    /// # #[cfg(feature = "std")]
    /// let mut scratch = Scratch::boxed();
    /// # #[cfg(not(feature = "std"))]
    /// # let mut scratch = {
    /// #     const NEW: Scratch = Scratch::new();
    /// #     Box::new(NEW)
    /// # };
    /// let report = encoder
    ///     .job(Pixels::rgba8(&pixels, 8, 8, 8 * 4), &mut blocks)
    ///     .scratch(&mut scratch)
    ///     .encode()?;
    /// assert_eq!(report.blocks(), 4);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    #[inline]
    pub fn job<'a>(&'a self, pixels: Pixels<'a>, blocks: &'a mut [u8]) -> Job<'a> {
        Job::new(self, pixels, blocks)
    }

    /// Encodes as [`Encoder::encode`] does or, given `choices`, codes each
    /// block as they say, in `scratch` where it is given, below the row of
    /// blocks `above` where it is not empty, and counts what the settings
    /// ask beside the error ([`check`]): the encode of a [`Job`].
    fn run(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        mut scratch: Option<&mut Scratch>,
        #[cfg_attr(
            not(feature = "unstable-rdo"),
            expect(unused_variables, reason = "only RDO reads the row above")
        )]
        above: &[[u8; 16]],
    ) -> Result<Report, Error> {
        let mut report = self
            .encode_blocks(pixels, choices, blocks, scratch.as_deref_mut())?
            .counting(&self.settings);
        // An image of no pixels has no blocks to encode again, choose
        // again or count: the passes below read its rows, and it has none.
        if blocks.is_empty() {
            return Ok(report);
        }
        // Encoding the blocks over again holds each to the pixels, and
        // counts those still over.
        let again = choices.is_none() && self.settings.escalation.is_some();
        let limit = self.settings.threshold.map(|threshold| Limit {
            threshold,
            clear_color_ignored: self.settings.clear_color_ignored,
            error_of_shown: false,
            cutoff: 0,
        });
        if let (true, Some(limit)) = (again, limit) {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.escalate(pixels, blocks, limit, scratch, &mut report);
        }
        // The blocks kept, chosen again for their size; those over are
        // counted again after.
        #[cfg(feature = "unstable-rdo")]
        let rewrite = choices.is_none()
            && self.settings.rdo.is_some()
            && self.settings.effort != Effort::Reference;
        #[cfg(feature = "unstable-rdo")]
        if rewrite {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.rewrite(pixels, blocks, above, &mut report);
            report.over = report.over.map(|_| 0);
        }
        #[cfg(not(feature = "unstable-rdo"))]
        let rewrite = false;
        let checks = Checks {
            limit: limit.filter(|_| !again || rewrite),
            alpha: self.settings.alpha_counts,
        };
        if checks.limit.is_some() || checks.alpha {
            let level = self.level.unwrap_or_else(crate::level::best);
            let across = (pixels.width as usize).div_ceil(4);
            let (blocks, _) = blocks.as_chunks::<16>();
            self.check(level, pixels, blocks, across, checks, &mut report);
        }
        Ok(report)
    }

    /// Chooses `blocks`, an encode of `pixels` below the row of blocks
    /// `above`, again for their size after a compressor as the settings'
    /// [`Rdo`] says, and makes `report` of the blocks written but for those
    /// over the threshold.
    #[cfg(feature = "unstable-rdo")]
    fn rewrite(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        above: &[[u8; 16]],
        report: &mut Report,
    ) {
        let Some(pass) = self.pass() else {
            return;
        };
        let level = self.level.unwrap_or_else(crate::level::best);
        let tally = rdo::rewrite_below(level, pixels, blocks, above, &self.weigh, &pass);
        report.error = tally.error_after;
        report.worst = tally.worst_after;
        report.rewritten = Some(tally.rewritten);
        report.modes = [0; 8];
        for block in blocks.iter() {
            report.modes[block[0].trailing_zeros() as usize] += 1;
        }
    }

    /// The pass for size the settings' [`Rdo`] asks for, or none where
    /// they ask for none or the effort has none.
    #[cfg(feature = "unstable-rdo")]
    fn pass(&self) -> Option<rdo::Rdo> {
        let rdo = self.settings.rdo?;
        // Each effort's lambda: the higher of 0.15 and 0.25 at which its
        // scores on a set of textures held; for normal maps the lower at
        // every effort, which held more of their angles. The reference
        // effort has none.
        let lambda = match (rdo, self.settings.effort) {
            (_, Effort::Reference) => return None,
            (Rdo::NormalMap, _) | (Rdo::Standard, Effort::Fastest) => 0.15,
            (Rdo::Standard, Effort::Faster | Effort::Fast | Effort::Default) => 0.25,
        };
        // Each row starts afresh and its guard reads its own blocks, so a
        // band below the row above writes what the whole image does.
        Some(rdo::Rdo {
            cap: self.settings.threshold,
            clear_color_ignored: self.settings.clear_color_ignored,
            guard: Some(rdo::Guard {
                growth: 1.0,
                floor: 4,
                mean: 1.0,
            }),
            #[cfg(any(feature = "unstable-measure", test))]
            afresh: true,
            #[cfg(any(feature = "unstable-measure", test))]
            mean_of: rdo::MeanOf::Row,
            ..rdo::Rdo::new(lambda)
        })
    }

    /// Encodes as [`run`](Self::run) does, but for the checks.
    fn encode_blocks(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        scratch: Option<&mut Scratch>,
    ) -> Result<Report, Error> {
        let Some(across) = self.sized(pixels, choices, blocks)? else {
            return Ok(Report::default());
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        let report = self.encode_weighed(pixels, choices, blocks, across, scratch);
        Ok(self.in_metric_units(report))
    }

    /// `report`, counted in the weights over their common divisor as the
    /// efforts count, in the metric's own units, with what its pixels weigh.
    fn in_metric_units(&self, mut report: Report) -> Report {
        let factor = u64::from(self.weigh.factor);
        report.error = report.error.saturating_mul(factor);
        report.worst = report.worst.saturating_mul(factor);
        // A block's channels weigh as much together whether it is opaque or
        // not.
        let weight = u64::from(self.weigh.sum()).saturating_mul(factor);
        report.weight = report.pixels.saturating_mul(weight);
        report
    }

    /// The blocks across the image `pixels`, where its pixels are of a
    /// format the encoder reads, the metric counts something, `blocks` and
    /// `choices` are of its size and its buffer holds it; none where it has
    /// no blocks. An [`Error`] otherwise.
    fn sized(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &[u8],
    ) -> Result<Option<usize>, Error> {
        readable(Format::Bc7, pixels)?;
        counted(Format::Bc7, self.settings.metric)?;
        let size = Size::of(Format::Bc7, pixels, blocks)?;
        if let Some(choices) = choices
            && choices.len() != size.count
        {
            return Err(Error::Choices {
                expected: size.count,
                found: choices.len(),
            });
        }
        size.across(pixels)
    }

    /// [`encode_blocks`](Self::encode_blocks) of an image of `across`
    /// blocks a row, whose sizes are checked, its error counted as the
    /// efforts count it: by the encoder's path.
    fn encode_weighed(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [[u8; 16]],
        across: usize,
        scratch: Option<&mut Scratch>,
    ) -> Report {
        let level = self.level.unwrap_or_else(crate::level::best);
        let weigh = &self.weigh;
        let holds = |exact| analytic::Holds {
            exact,
            limit: self.limit,
        };
        match (self.path, choices) {
            // The lean efforts' vector code, its blocks told their choices
            // or not.
            (Path::Lean(lean), None) => match scratch {
                Some(s) => analytic::lean::encode_image_in(
                    level,
                    (&mut s.lean, &mut s.rooms),
                    pixels,
                    blocks,
                    across,
                    weigh,
                    lean,
                ),
                None => analytic::lean::encode_image(level, pixels, blocks, across, weigh, lean),
            },
            (Path::Lean(lean), Some(choices)) => {
                analytic::lean::encode_told(level, pixels, (choices, blocks), across, weigh, lean)
            }
            // Fast's predictor and fit, with blocks and planes in vector
            // lanes.
            (Path::Fast { exact }, None) => match scratch {
                Some(s) => analytic::predict::encode_image_in(
                    level,
                    (&mut s.predict, &mut s.rooms),
                    pixels,
                    blocks,
                    across,
                    weigh,
                    holds(exact),
                ),
                None => analytic::predict::encode_image(
                    level,
                    pixels,
                    blocks,
                    across,
                    weigh,
                    holds(exact),
                ),
            },
            // Default's fit, with the planes of the choices it checks in
            // vector lanes.
            (Path::Default { exact }, None) => match scratch {
                Some(s) => analytic::predict::encode_listed_in(
                    level,
                    (&mut s.predict, &mut s.rooms),
                    pixels,
                    blocks,
                    across,
                    weigh,
                    holds(exact),
                ),
                None => analytic::predict::encode_listed(
                    level,
                    pixels,
                    blocks,
                    across,
                    weigh,
                    holds(exact),
                ),
            },
            // A quick effort's blocks told their choices, likewise, where
            // the lanes hold the weights.
            (Path::Fast { .. } | Path::Default { .. }, Some(choices))
                if analytic::predict::tells_in_lanes(weigh) =>
            {
                let tuning = self.path.tuning();
                analytic::predict::encode_told(
                    level,
                    pixels,
                    (choices, blocks),
                    across,
                    weigh,
                    tuning,
                )
            }
            // The reference effort's search, and a quick effort's blocks
            // told their choices under weights the lanes do not hold, a
            // block at a time. The reference effort's error is measured;
            // the quick fit's is the decoder's own arithmetic, and needs
            // no decode to know.
            (path, choices) => {
                let reference = matches!(path, Path::Reference);
                fit::blockwise(pixels, blocks, (across, weigh, reference), |n, texels| {
                    if let Some(choices) = choices {
                        return self.fit_as(level, texels, choices[n]);
                    }
                    debug_assert!(reference, "only the reference effort's own choices");
                    if !REFERENCE {
                        no_reference();
                    }
                    // What the block counts by: under a metric that
                    // weighs opaque blocks apart, by whether its pixels
                    // are.
                    let weights = &weigh.at(texels.opaque()).weights;
                    exhaustive::best(texels, (weights, self.settings.exact_extremes))
                })
            }
        }
    }

    /// Encodes the image `pixels` into `blocks` as the analytical encoder
    /// does a block at a time under `tuning`, each block counted as the
    /// encoder's effort counts it: the measuring hooks' encode under
    /// constants other than an effort's, which no encoder holds.
    ///
    /// # Errors
    ///
    /// As [`Encoder::encode`].
    #[cfg(feature = "unstable-measure")]
    pub(crate) fn encode_tuned(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
        tuning: &analytic::Tuning,
    ) -> Result<Report, Error> {
        let Some(across) = self.sized(pixels, None, blocks)? else {
            return Ok(Report::default());
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        // Each block's statistics are made in the one place, and the
        // tuning's curves laid out once.
        let mut stats = analytic::stats::Stats::EMPTY;
        let families = analytic::model::Families::of(&tuning.model);
        let (level, weigh) = (self.level.unwrap_or_else(crate::level::best), &self.weigh);
        let report = fit::blockwise(pixels, blocks, (across, weigh, false), |_, texels| {
            analytic::encode_by(level, &mut stats, texels, weigh, tuning, &families)
        });
        Ok(self.in_metric_units(report))
    }

    /// The block for `texels` coded as `choice` says, by the effort's
    /// fitter, its vector code at `level`, the encoder's.
    fn fit_as(&self, level: fearless_simd::Level, texels: &Texels, choice: Choice) -> Fitted {
        let texels = &texels.weighed(&self.weigh.weights);
        // A rule's choice is the rule's block, the grey rules at every
        // effort but the reference, which codes by none.
        let reference = matches!(self.path, Path::Reference);
        if let Some(fitted) = told::ruled(level, texels, choice, &self.weigh, !reference) {
            return fitted;
        }
        let weigh = &self.weigh.at(texels.opaque());
        match self.path {
            Path::Fast { .. } | Path::Default { .. } => {
                let stats = analytic::stats::Stats::of(texels);
                let tuning = self.path.tuning();
                analytic::fit_chosen_by(texels, &stats, choice, weigh, tuning)
            }
            Path::Reference if !REFERENCE => no_reference(),
            Path::Reference => {
                let exact = self.settings.exact_extremes;
                let Some(fitted) = fit::fit(texels, choice, (&weigh.weights, exact), u64::MAX)
                else {
                    unreachable!("no error reaches a limit of the greatest number");
                };
                fitted
            }
            // The lean efforts' blocks told their choices never come here:
            // their vector code fits them.
            Path::Lean(_) => unreachable!("a lean effort's told blocks are fitted in its lanes"),
        }
    }
}

/// How an encoder's blocks are encoded, chosen once from its settings.
#[derive(Clone, Copy)]
enum Path {
    /// Fastest's or Faster's estimates and fit in vector lanes, under the
    /// effort's constants with exact extremes or without.
    Lean(&'static analytic::lean::Lean),
    /// Fast's predictor and fit in vector lanes, with exact extremes or
    /// without.
    Fast { exact: bool },
    /// Default's, likewise.
    Default { exact: bool },
    /// The reference effort's search, a block at a time.
    Reference,
}

impl Path {
    /// The path of an encoder with `settings`.
    const fn of(settings: &Settings) -> Self {
        let exact = settings.exact_extremes;
        match settings.effort {
            Effort::Fastest if exact => Self::Lean(&analytic::lean::FASTEST_EXACT),
            Effort::Fastest => Self::Lean(&analytic::lean::FASTEST),
            Effort::Faster if exact => Self::Lean(&analytic::lean::FASTER_EXACT),
            Effort::Faster => Self::Lean(&analytic::lean::FASTER),
            Effort::Fast => Self::Fast { exact },
            Effort::Default => Self::Default { exact },
            Effort::Reference => Self::Reference,
        }
    }

    /// The analytical encoder's constants of Fast's or Default's path,
    /// with exact extremes or without.
    const fn tuning(self) -> &'static analytic::Tuning {
        match self {
            Self::Fast { exact: false } => &analytic::FAST,
            Self::Fast { exact: true } => &analytic::FAST_EXACT,
            Self::Default { exact: false } => &analytic::DEFAULT,
            Self::Default { exact: true } => &analytic::DEFAULT_EXACT,
            // Only Fast's and Default's paths read constants of their own.
            Self::Lean(_) | Self::Reference => unreachable!(),
        }
    }
}

// The settings and the level, and not what follows from the settings: the
// constants of an effort run to thousands of characters.
impl core::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.settings)
            .field("level", &self.level())
            .finish_non_exhaustive()
    }
}
