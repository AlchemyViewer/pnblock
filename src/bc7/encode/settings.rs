//! How an encode is made: [`Settings`] and, for RDO, its trade (`Rdo`).

use super::{Effort, Metric};
#[cfg(doc)]
use super::{Encoder, Job, Report};
#[cfg(doc)]
use crate::level::Level;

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
