//! Encoding an image: [`Encoder`] cuts a caller's pixels into blocks,
//! decides how each is coded and fits it.
//!
//! The deciding and the fitting are apart. Whatever decides makes a
//! [`Choice`] a block, and one fitter obeys it, so [`Encoder::encode`],
//! which decides for itself, and [`Encoder::encode_as`], which is told,
//! differ in nothing else. The [`Report`] holds the error of every block
//! written as it decodes: the reference effort decodes each block again
//! with the crate's own decoder, and the others take the error their fit
//! has already found by the decoder's own arithmetic, which a build with
//! debug assertions checks against a decode, as the tests do.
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
#[cfg(feature = "unstable-measure")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub mod measure;
#[cfg(any(feature = "unstable-measure", test))]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub mod metrics;
mod plane;
mod rdo;
mod scalar;
mod solid;
#[cfg(test)]
mod tests;
mod texels;
mod told;
#[cfg(any(feature = "unstable-measure", test))]
mod visible;
mod weigh;

use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::decode::Level;
use crate::error::Error;
use crate::pixels::Pixels;
use fit::Fitted;
use texels::Texels;

/// How much work an encode does for its quality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Effort {
    /// One choice a block, estimated from a few closed forms of the
    /// block's statistics and fitted once.
    ///
    /// An opaque block is estimated as mode 6, as modes 5 and 4 with each
    /// rotation, mode 4 with both index selections, and, where mode 6 is
    /// not estimated low, as modes 1 and 3 with one partition, the one
    /// nearest the split of the pixels by the side of the block's mean
    /// each lies on along its axis. A block with
    /// alpha is estimated as mode 6, as modes 5 and 4 with alpha alone, and
    /// as mode 7 with such a partition; the two it estimates best are both
    /// fitted, and the one whose error is the less kept.
    ///
    /// The fit spreads a plane's pixels over the levels along its axis,
    /// solves once for the endpoints by least squares, rounds each to the
    /// nearest value stored, and takes each index by one multiplication
    /// and a rounding. The error of each block is measured once, at the
    /// end, for the [`Report`]. It all runs as vector code, sixteen blocks
    /// at a time, at the machine's best instruction set or the one the
    /// encoder is held to ([`Encoder::at`]), and makes the same bytes at
    /// every one.
    Fastest,
    /// [`Effort::Fastest`] with more estimates: partitions wherever mode 6
    /// is estimated over a quarter of the error [`Effort::Fastest`] settles
    /// for, and modes 0 and 2 with one partition each, found by splitting
    /// the block twice, where nothing before them is estimated low. A block with
    /// alpha fits the three it estimates best; an opaque block fits its
    /// second as well where that is estimated near its first. In modes 6
    /// and 1, a pixel's index, its nearest along the line, is then the next
    /// level wherever that decodes nearer.
    Faster,
    /// The choice a block's statistics predict best, with one partition a
    /// mode, and the next where it is predicted near the first, each fitted
    /// in closed form, and the one whose block decodes nearest the pixels
    /// kept. A block with alpha whose pixels take two colours at most is
    /// fitted in mode 4 as well, which often holds such a block exactly.
    ///
    /// The prediction and the fit run as vector code, sixteen blocks or
    /// sixteen planes of them at a time, at the machine's best instruction
    /// set or the one the encoder is held to, and make the same blocks at
    /// every one. Weights that the vector code does not hold
    /// ([`Metric::Weights`]) are fitted, or fitted and predicted, a block
    /// at a time instead: the same blocks, more slowly.
    Fast,
    /// The few choices a block's statistics predict best, of every
    /// partition, each fitted in closed form as [`Effort::Fast`] fits one,
    /// and the one whose block decodes nearest the pixels kept.
    ///
    /// The prediction and the fit run as vector code, sixteen blocks or
    /// planes of the blocks' choices at a time, at the machine's best
    /// instruction set or the one the encoder is held to, and make the same
    /// blocks at every one. Weights that the vector code does not hold
    /// ([`Metric::Weights`]) are predicted and fitted a block at a time
    /// instead: the same blocks, more slowly.
    Default,
    /// Everything: every mode a block's alpha allows, every partition,
    /// every rotation and index selection, each fitted by least squares,
    /// by every ordered grouping of the pixels where those are few, and by
    /// a search of the stored endpoints until no step lowers the error,
    /// always judged by the error of the block as it decodes.
    ///
    /// It is scalar and takes milliseconds a block. It is there to say
    /// what the format can do for a block, which the faster efforts are
    /// measured against.
    Reference,
}

/// What an encode counts as error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Metric {
    /// Squared error, every channel alike. It is right for data (normal
    /// maps, masks) and it is what PSNR scores.
    Uniform,
    /// Squared error with a unit in each channel counted as its weight:
    /// red, green, blue, alpha. A channel of weight 0 is not fitted at
    /// all.
    ///
    /// The weights are relative: the efforts read them as many units of
    /// the uniform metric's error, so that weights all alike encode as
    /// [`Metric::Uniform`] does, the same blocks in the same time, and an
    /// encode's work follows the weights' ratios and not their size. The
    /// unit is the power of two nearest the mean weight of the colours
    /// that count (or of alpha, where none does), once the weights are
    /// taken over their greatest common divisor. The error an encode
    /// reports is in the weights' own units.
    ///
    /// A weight of 0 on alpha says the alpha is not looked at, as that of
    /// an image without any is not. An opaque block is then no longer
    /// held opaque: its alpha may decode to 254, and its colours gain the
    /// low bit that holding it costs them in modes 6 and 7.
    ///
    /// [`Effort::Fast`] and [`Effort::Default`] hold weights in their
    /// vector code where none is 0 and they sum to 255 or less over their
    /// greatest common divisor. Any other weights, `[1, 1, 1, 0]` or
    /// `[299, 587, 114, 1000]` say, take them to code that encodes a block
    /// at a time: the same blocks, more slowly.
    Weights([u16; 4]),
    /// Squared error weighed for colour as it is seen: in a block whose
    /// pixels are all opaque, red, green and blue each by a weight of its
    /// own, green most and blue least; in a block with any alpha under
    /// 255, every channel alike, as [`Metric::Uniform`] counts it. It is
    /// for colour textures (base colour, albedo, diffuse, emission). Data
    /// (normal maps, packed occlusion, roughness and metal, grey masks and
    /// heights) wants [`Metric::Uniform`].
    ///
    /// The weights are tuned for each effort on whole colour textures,
    /// against the error in each channel, in luma, across the blocks'
    /// edges and as SSIMULACRA 2 scores it, so the efforts do not count
    /// error alike; [`Effort::Reference`] weighs as [`Effort::Default`]
    /// does. A grey error, alike in red, green and blue, counts as under
    /// the uniform metric. The error an encode reports is in 32nds of the
    /// uniform metric's unit, by its effort's weights: it compares encodes
    /// of one effort, not of two.
    ///
    /// Alpha counts as under the uniform metric, and colour counts where
    /// alpha hides it: alpha here is data, as a mask's is. Colour counted
    /// by how much of it shows is a measure of its own, for alpha that is
    /// opacity, and not this metric.
    Perceptual,
}

/// How an encode trades error for a smaller size after a compressor
/// ([`Settings::with_rdo`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Rdo {
    /// The trade for any blocks but a normal map's: each effort's own, as
    /// much error for size as left its scores on a set of textures at or
    /// above those of the encoders it is measured against, under
    /// [`Metric::Uniform`] and [`Metric::Perceptual`] alike.
    /// [`Effort::Reference`] has none: it writes the same blocks with it as
    /// without.
    Standard,
    /// For normal maps: [`Effort::Fastest`]'s trade at every effort, which
    /// holds more of a normal map's angles than [`Rdo::Standard`] does at
    /// the other efforts, for about half its saving (the
    /// [guide](crate#a-disk-cache) gives figures). At [`Effort::Fastest`]
    /// it is [`Rdo::Standard`], and [`Effort::Reference`] has none.
    NormalMap,
}

/// How an [`Encoder`] encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
    rdo: Option<Rdo>,
    /// Whether every pixel whose alpha is 0 or 255 decodes to exactly that
    /// ([`Settings::with_exact_extremes`]).
    exact_extremes: bool,
}

impl Settings {
    /// The settings of `effort`, with [`Metric::Uniform`], and nothing
    /// counted beside the error.
    #[must_use]
    pub const fn new(effort: Effort) -> Self {
        Self {
            effort,
            metric: Metric::Uniform,
            threshold: None,
            escalation: None,
            clear_color_ignored: false,
            alpha_counts: false,
            rdo: None,
            exact_extremes: false,
        }
    }

    /// These settings with `metric`.
    #[must_use]
    pub const fn with_metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }

    /// These settings with the blocks over `threshold` counted: after each
    /// encode its blocks are decoded and held to the pixels, and
    /// [`Report::over`] counts those where a pixel the image has differs
    /// from its decode by more than `threshold` in a channel the metric
    /// weighs. A block's pixels past the image's edge are not looked at.
    /// It changes no block itself: an escalation
    /// ([`Settings::with_escalation`]) encodes those over it again, and
    /// the pass for size ([`Settings::with_rdo`]) is held by it.
    ///
    /// Every channel the metric weighs counts, alpha too: under the uniform
    /// metric an image of RGB, taken as alpha 255, counts an alpha that
    /// decodes to anything else.
    #[must_use]
    pub const fn with_threshold(mut self, threshold: u8) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// These settings with the blocks over the threshold encoded again
    /// with `effort`: after each encode, each block that decodes further
    /// than the threshold from the pixels ([`Settings::with_threshold`]) is
    /// encoded again with `effort`, and the new block is kept where its
    /// error is less. No block's error grows. The report's error is of the
    /// blocks kept, and [`Report::over`] counts the blocks still over.
    ///
    /// For a viewer that keeps a texture's pixels where too many of its
    /// blocks are over, [`Effort::Fastest`] with [`Effort::Default`] here
    /// leaves as few over as [`Effort::Default`] alone in a fraction of its
    /// time, as only the blocks over are encoded again. On a set of
    /// textures with a threshold of 16, 1.5% of the blocks were over after
    /// [`Effort::Fastest`]; encoding them again took the encode from 82 to
    /// 110 ns a block held to AVX2, a fifth of [`Effort::Default`]'s 499,
    /// and left fewer over than it.
    ///
    /// Without a threshold it changes nothing, and an effort no higher
    /// than the encoder's own seldom finds a better block.
    /// [`Encoder::encode_as`] obeys the choices it is given and encodes no
    /// block again. A block at the image's edge is encoded again with the
    /// pixels it lacks repeated from those it has, and its error is of
    /// those it has, as always.
    #[must_use]
    pub const fn with_escalation(mut self, effort: Effort) -> Self {
        self.escalation = Some(effort);
        self
    }

    /// These settings with the threshold ([`Settings::with_threshold`])
    /// holding a pixel whose alpha is 0 in alpha alone: its red, green and
    /// blue may decode to anything without putting its block over, in
    /// [`Report::over`] and for an escalation
    /// ([`Settings::with_escalation`]). The error the report sums still
    /// counts every channel, and no block changes but those an escalation
    /// encodes again or the pass for size ([`Settings::with_rdo`]),
    /// which the threshold holds as it holds the blocks over it, chooses
    /// again.
    ///
    /// It suits a viewer that premultiplies alpha, or that does not filter
    /// across pixels whose alpha is 0, where their colour never shows; one
    /// that filters straight alpha shows that colour at the edges of what
    /// it draws. On a texture whose clear pixels hold colour unrelated to
    /// their neighbours', most blocks can be over without it. An image of
    /// RGB has no such pixel.
    #[must_use]
    pub const fn with_clear_color_ignored(mut self) -> Self {
        self.clear_color_ignored = true;
        self
    }

    /// These settings with the pixels' alpha counted by class
    /// ([`Report::alpha`]). It changes no block.
    #[must_use]
    pub const fn with_alpha_counts(mut self) -> Self {
        self.alpha_counts = true;
        self
    }

    /// These settings with exact extremes: every pixel whose alpha is 0 or
    /// 255 decodes to exactly that, at every effort, whatever it costs the
    /// rest of its block. For a renderer that treats them apart: alpha
    /// testing, sorting by what is clear or opaque, or premultiplied edges.
    ///
    /// Without it, an effort may let such a pixel decode a little off where
    /// that serves the block better; an opaque block's alpha is held at 255
    /// either way. Each effort pins alpha's ends to the 0 and 255 a subset
    /// holds and takes for each such pixel only the levels that keep it;
    /// every effort but [`Effort::Reference`], which tries every choice,
    /// also tries such a block in modes 4 and 5, whose alpha has indices of
    /// its own, so that the colours lose little. On a set of textures with
    /// alpha, colour PSNR fell by at most 0.03 dB at the median by effort,
    /// and by 4.6 dB at most on any one texture; alpha PSNR fell by 0.6 dB
    /// at most on any one, and rose by up to 17.6.
    ///
    /// Where the metric gives alpha no weight ([`Metric::Weights`] with
    /// alpha 0) alpha is not looked at, and the setting does nothing.
    /// [`Encoder::encode_as`] obeys its choices: a choice of a mode that
    /// stores no alpha decodes every pixel's alpha to 255, as an encode's
    /// own choices never are for a block with alpha. An escalation
    /// ([`Settings::with_escalation`]) and the pass for size
    /// ([`Settings::with_rdo`]) keep every such pixel. Every level writes
    /// the same blocks.
    #[must_use]
    pub const fn with_exact_extremes(mut self) -> Self {
        self.exact_extremes = true;
        self
    }

    /// These settings with each block, once encoded, chosen again for its
    /// size after a general compressor (Zstandard, Deflate, LZ4) as well as
    /// its error: for blocks kept in a cache that compresses them. Blocks
    /// that go straight to the GPU gain nothing by it.
    ///
    /// In rows from the top, each block is chosen among itself and blocks
    /// made from the blocks before and above it, already final, for its
    /// error plus a price on its size in a model of such a compressor; each
    /// row starts afresh, with no block before its first. What the encode
    /// made is guarded: a block's error grows at most to twice its own, to
    /// the mean error of its row's blocks or to 4 in [`Metric::Uniform`]'s
    /// units (about 60 dB over a block), whichever is the most, so a
    /// texture or map the encode made nearly lossless can fall towards
    /// 60 dB a block; an alpha of 0 or 255 decoded exactly stays so; and
    /// with a threshold ([`Settings::with_threshold`]) no block goes past
    /// it that was within it, nor further past it than it was, in the
    /// channels it counts. A row of blocks the encode made exact, every
    /// block of it, is left as it is, so an image it made exact stays
    /// exact. A block of one colour is left as it is, so it decodes to its
    /// colour exactly, as the same bytes wherever it lies; and a block
    /// with alpha is never coded in a mode that stores none. The report is
    /// of the blocks written, and counts those the pass changed
    /// ([`Report::rewritten`]).
    ///
    /// On the textures the [guide](crate#a-disk-cache) gives figures for,
    /// each texture's blocks packed as one frame at Zstandard's level 3,
    /// the blocks came to 0.86 to 0.96 of their size without it, by set,
    /// effort and metric; [`Effort::Fastest`], which trades least, saves
    /// least. A few textures packed up to 17% larger instead; the guide
    /// shows how a cache can keep the smaller. Every metric takes its
    /// effort's trade, and the scores held under [`Metric::Uniform`] and
    /// [`Metric::Perceptual`] alike. [`Rdo::NormalMap`] trades less at the
    /// efforts after [`Effort::Fastest`], holding more of a normal map's
    /// angles. It takes about 1.3 to 2.2 µs a block on one core, some 20
    /// times [`Effort::Fastest`]'s encode.
    ///
    /// [`Encoder::encode_below`] encodes a band of rows below the row of
    /// blocks above it, as the whole image's encode does; bands encoded so,
    /// one below another, write the whole image's blocks.
    /// [`Encoder::encode_with`] on a band reads no row above it.
    /// [`Encoder::encode_as`] obeys its choices and changes no block after,
    /// and [`Effort::Reference`] has no pass: it writes the same blocks with
    /// the setting as without. Weights that sum past 255
    /// ([`Metric::Weights`]) leave the blocks as the effort made them. Every
    /// level writes the same blocks.
    #[must_use]
    pub const fn with_rdo(mut self, rdo: Rdo) -> Self {
        self.rdo = Some(rdo);
        self
    }

    /// How much work an encode does for its quality.
    #[must_use]
    pub const fn effort(&self) -> Effort {
        self.effort
    }

    /// What an encode counts as error.
    #[must_use]
    pub const fn metric(&self) -> Metric {
        self.metric
    }

    /// The threshold an encode counts the blocks over
    /// ([`Settings::with_threshold`]); none where it counts none.
    #[must_use]
    pub const fn threshold(&self) -> Option<u8> {
        self.threshold
    }

    /// The effort the blocks over the threshold are encoded again with
    /// ([`Settings::with_escalation`]); none where they are not.
    #[must_use]
    pub const fn escalation(&self) -> Option<Effort> {
        self.escalation
    }

    /// Whether the threshold leaves out the colour of pixels whose alpha
    /// is 0 ([`Settings::with_clear_color_ignored`]).
    #[must_use]
    pub const fn clear_color_ignored(&self) -> bool {
        self.clear_color_ignored
    }

    /// Whether an encode counts the pixels' alpha by class
    /// ([`Settings::with_alpha_counts`]).
    #[must_use]
    pub const fn alpha_counts(&self) -> bool {
        self.alpha_counts
    }

    /// How an encode chooses its blocks again for their size after a
    /// compressor ([`Settings::with_rdo`]); none where it does not.
    #[must_use]
    pub const fn rdo(&self) -> Option<Rdo> {
        self.rdo
    }

    /// Whether every pixel whose alpha is 0 or 255 decodes to exactly that
    /// ([`Settings::with_exact_extremes`]).
    #[must_use]
    pub const fn exact_extremes(&self) -> bool {
        self.exact_extremes
    }
}

/// What an encode did: the error of its blocks as they decode, how many it
/// coded in each mode, and what else its settings ask counted.
///
/// The error is squared error against the image's pixels, each channel's
/// counted by the encoder's [`Metric`], of every block as it decodes.
/// Pixels a block at the image's edge has beyond the image are
/// not counted. Its unit is the metric's: a unit of a channel's 8-bit
/// value squared under [`Metric::Uniform`], that times each channel's
/// weight under [`Metric::Weights`], and 32nds of it by the effort's own
/// weights under [`Metric::Perceptual`]. A report does not say which: the
/// errors of reports made under two metrics, two sets of weights or, under
/// [`Metric::Perceptual`], two efforts are in units of their own, and
/// neither compare nor add up.
///
/// Reports of separate bands of an image add up with [`Report::merge`].
/// The default report is that of no blocks, which counts nothing and
/// merges into any other as nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    error: u64,
    worst: u64,
    pixels: u64,
    modes: [u64; 8],
    /// The blocks over the settings' threshold; none without one.
    over: Option<u64>,
    /// The pixels with alpha 0, 255 and between; none where the settings
    /// do not ask for them.
    alpha: Option<[u64; 3]>,
    /// The blocks the settings' pass for size changed; none without one.
    rewritten: Option<u64>,
}

impl Report {
    /// The squared error of every block, summed, in the metric's unit
    /// ([`Report`] says which).
    #[must_use]
    pub const fn error(&self) -> u64 {
        self.error
    }

    /// The squared error of the block that has most, in the metric's unit
    /// ([`Report`] says which).
    #[must_use]
    pub const fn worst(&self) -> u64 {
        self.worst
    }

    /// The pixels encoded: the image's own, which is what the error is
    /// over.
    #[must_use]
    pub const fn pixels(&self) -> u64 {
        self.pixels
    }

    /// The blocks encoded.
    #[must_use]
    pub fn blocks(&self) -> u64 {
        self.modes.iter().sum()
    }

    /// The blocks that decode further than the settings' threshold from
    /// the pixels ([`Settings::with_threshold`]), the colour of clear
    /// pixels left out where the settings say so
    /// ([`Settings::with_clear_color_ignored`]), after any are encoded
    /// again ([`Settings::with_escalation`]); none where no threshold was
    /// set, and `Some(0)` where one was and no block is over it.
    #[must_use]
    pub const fn over(&self) -> Option<u64> {
        self.over
    }

    /// The pixels the image has with alpha 0, with alpha 255 and with
    /// alpha between, in that order ([`Settings::with_alpha_counts`]); an
    /// image of three bytes a pixel has every one at 255. None where the
    /// settings do not ask for them.
    #[must_use]
    pub const fn alpha(&self) -> Option<[u64; 3]> {
        self.alpha
    }

    /// The blocks that choosing them again for their size changed
    /// ([`Settings::with_rdo`]): those written other than the effort made
    /// them. None where the settings do not ask for it, and `Some(0)` where
    /// they do and no block changed, as at [`Effort::Reference`] or in
    /// [`Encoder::encode_as`], which choose none again.
    #[must_use]
    pub const fn rewritten(&self) -> Option<u64> {
        self.rewritten
    }

    /// The blocks coded in `mode`.
    #[must_use]
    pub const fn blocks_of(&self, mode: Mode) -> u64 {
        self.modes[mode.number() as usize]
    }

    /// Adds what `other` reports to this: the blocks of two encodes as
    /// those of one.
    ///
    /// The errors add up where both reports are in one unit: made under
    /// one metric, its weights and, under [`Metric::Perceptual`], one
    /// effort ([`Report`]). Nothing checks that they are.
    ///
    /// A count ([`Report::over`], [`Report::alpha`], [`Report::rewritten`])
    /// of the two is their sum where both counted it, and none where either
    /// has blocks it did not count: of those blocks it is not known. A
    /// report of no blocks, as the default one, leaves none uncounted, so
    /// reports merged one by one into a default one count what they would
    /// together.
    pub fn merge(&mut self, other: &Self) {
        let empty = [self.blocks() == 0, other.blocks() == 0];
        self.error = self.error.saturating_add(other.error);
        self.worst = self.worst.max(other.worst);
        self.pixels += other.pixels;
        for (count, other) in self.modes.iter_mut().zip(other.modes) {
            *count += other;
        }
        self.over = sum([self.over, other.over], empty, |a, b| a + b);
        self.alpha = sum([self.alpha, other.alpha], empty, |a, b| {
            [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
        });
        self.rewritten = sum([self.rewritten, other.rewritten], empty, |a, b| a + b);
    }

    /// Counts one block of `mode` with `pixels` of the image's pixels and
    /// the squared error `error`.
    fn count(&mut self, mode: Mode, pixels: u32, error: u64) {
        self.error = self.error.saturating_add(error);
        self.worst = self.worst.max(error);
        self.pixels += u64::from(pixels);
        self.modes[usize::from(mode.number())] += 1;
    }

    /// This report, set to count what `settings` ask counted, each from 0,
    /// and nothing else.
    fn counting(mut self, settings: &Settings) -> Self {
        self.over = settings.threshold.map(|_| 0);
        self.alpha = settings.alpha_counts.then_some([0; 3]);
        self.rewritten = settings.rdo.map(|_| 0);
        self
    }
}

/// The count of two reports' blocks together, given `counts`, each
/// report's, and `empty`, whether each has no blocks: their sum where both
/// counted it, the one's where the other has no blocks, and none otherwise.
fn sum<T>(counts: [Option<T>; 2], empty: [bool; 2], add: impl FnOnce(T, T) -> T) -> Option<T> {
    match (counts, empty) {
        ([Some(a), Some(b)], _) => Some(add(a, b)),
        ([a, None], [_, true]) => a,
        ([None, b], [true, _]) => b,
        _ => None,
    }
}

/// Working memory the vector code of an encode reuses, kept by a caller
/// that encodes many small images or bands of one, or that encodes on a
/// thread whose stack is small ([`Encoder::encode_with`]).
///
/// An encode without one, at every effort but [`Effort::Reference`], sets
/// it up on the stack, on every call, which takes a few hundred nanoseconds
/// whatever the image's size. In an optimised x86-64 build such an encode
/// takes about 140 KB of stack at its peak at [`Effort::Fastest`] and
/// [`Effort::Faster`], 210 KB at [`Effort::Fast`], and 240 KB at
/// [`Effort::Default`] or with an escalation. With a scratch an encode
/// takes about 90 KB at most: what a thread whose stack is small, as a job
/// system's often are at 64 to 256 KB, must have to spare. An unoptimised
/// build takes much more. One encode after another with the same scratch
/// sets it up once. It holds nothing an encode reads before writing, so the
/// blocks are the same with it and without. It is about 190 KB: hold it on
/// the heap.
///
/// [`Scratch::boxed`] makes one there. A caller without `std` boxes one
/// from a constant, which writes it in place, as that does:
/// `Box::new(Scratch::new())` makes it on the stack before moving it, and
/// an optimised build may hold two copies there, over 300 KB.
///
/// ```
/// use pnblock::bc7::Scratch;
///
/// let scratch = Scratch::boxed();
/// # drop(scratch);
/// ```
pub struct Scratch {
    lean: analytic::lean::Work,
    predict: analytic::predict::Work,
}

impl Scratch {
    /// Scratch for any encode.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lean: analytic::lean::Work::new(),
            predict: analytic::predict::Work::new(),
        }
    }

    /// Scratch for any encode, on the heap, boxed from a constant, which
    /// writes it in place rather than on the stack first.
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

/// A BC7 encoder: how it encodes, chosen once and used for any number of
/// images.
///
/// The same pixels and settings make the same blocks on every machine, at
/// every instruction set. An encode starts no threads and allocates
/// nothing, and encodes of separate rows of blocks are independent, so a
/// caller that wants threads can give each a band of the image and
/// [merge](Report::merge) the reports.
#[derive(Clone, Copy)]
pub struct Encoder {
    settings: Settings,
    /// How the efforts count error.
    weigh: weigh::Weigh,
    /// How the error reported and the checks are counted: the efforts' in
    /// the metric's own units.
    counted: weigh::Weigh,
    /// How its blocks are encoded, as its effort and exactness say.
    path: Path,
    /// The instruction set the vector code runs on where the encoder is
    /// held to one; otherwise the machine's best, found at each encode.
    level: Option<fearless_simd::Level>,
}

impl Encoder {
    /// An encoder with `settings`.
    #[must_use]
    pub const fn new(settings: Settings) -> Self {
        Self {
            settings,
            weigh: weigh::Weigh::of(settings.metric, settings.effort),
            counted: weigh::Weigh::of(settings.metric, settings.effort).counted(),
            path: Path::of(&settings),
            level: None,
        }
    }

    /// An encoder with `settings` held to `level`; none where the machine
    /// lacks it. [`Level::available`] gives the levels it has.
    ///
    /// The level changes how fast an encode runs and nothing it writes:
    /// every level makes the same blocks. A build whose target has a level
    /// already (one built for x86-64-v3 has [`Level::Avx2`]) holds no code
    /// for a lesser one, and an encoder held to a lesser one there runs the
    /// target's.
    #[must_use]
    pub fn at(settings: Settings, level: Level) -> Option<Self> {
        let mut encoder = Self::new(settings);
        encoder.level = Some(level.within(crate::decode::best())?);
        Some(encoder)
    }

    /// The instruction set the encoder's vector code runs on: the one it
    /// is held to, or the machine's best. None on a machine with none of
    /// [`Level`]'s, where it runs scalar code. Every effort but
    /// [`Effort::Reference`] runs as vector code; the reference effort is
    /// scalar code, what the build's target makes it.
    #[must_use]
    pub fn level(&self) -> Option<Level> {
        crate::decode::named(self.level.unwrap_or_else(crate::decode::best))
    }

    /// The settings the encoder was made with.
    #[must_use]
    pub const fn settings(&self) -> Settings {
        self.settings
    }

    /// Encodes the image `pixels` into `blocks`.
    ///
    /// `blocks` takes the image's blocks in rows from the top, sixteen
    /// bytes each: one for every four pixels across and every four down,
    /// both rounded up. A block that reaches past the right or the bottom
    /// edge is fitted to the pixels the image has there and to nothing
    /// else.
    ///
    /// No block is the reserved one, whose first byte is 0. A block whose
    /// pixels are all opaque decodes opaque at every pixel the image has,
    /// unless the [`Metric`] gives alpha no weight, and only such a block
    /// is coded in modes 0 to 3, which store no alpha. A block of one
    /// colour decodes to it exactly, and one colour always makes the same
    /// bytes.
    ///
    /// Every effort but [`Effort::Reference`] sets up its working memory on
    /// the stack, which takes an encode to about 240 KB of stack at its peak
    /// in an optimised x86-64 build, and to much more in an unoptimised one
    /// ([`Scratch`] gives each effort's figure). On a thread whose stack is
    /// small, encode with a scratch on the heap instead
    /// ([`Encoder::encode_with`]), which takes about 90 KB at most.
    ///
    /// # Errors
    ///
    /// [`Error::Source`] where the pixels are not RGBA8, BGRA8 or RGB8,
    /// and another [`Error`] where `blocks` is not the image's size, the
    /// image's stride is less than a row of its pixels, or its buffer is
    /// too short; nothing has been written then.
    pub fn encode(&self, pixels: Pixels<'_>, blocks: &mut [u8]) -> Result<Report, Error> {
        self.run(&pixels, None, blocks, None, &[])
    }

    /// Encodes the image `pixels` into `blocks` as [`Encoder::encode`]
    /// does, in `scratch`'s working memory, which the next encode with it
    /// takes as this one leaves it: for one encode after another of small
    /// images, or of a band of rows at a time. With its working memory on
    /// the heap, an encode takes about 90 KB of stack at most in an
    /// optimised x86-64 build, against up to 240 KB without
    /// ([`Scratch`]): for a thread whose stack is small.
    ///
    /// # Errors
    ///
    /// As [`Encoder::encode`].
    pub fn encode_with(
        &self,
        scratch: &mut Scratch,
        pixels: Pixels<'_>,
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        self.run(&pixels, None, blocks, Some(scratch), &[])
    }

    /// Encodes the band of rows `pixels` into `blocks` as
    /// [`Encoder::encode_with`] does, the band lying just below `above`:
    /// the last row of blocks an earlier call wrote, or nothing at an
    /// image's top. With [`Settings::with_rdo`] the band's first row is
    /// chosen beside the row above as an encode of the whole image chooses
    /// it, so bands encoded one after another, each below the last, write
    /// the blocks and, [merged](Report::merge), the report of the whole
    /// image; without it, `above` is not read.
    ///
    /// # Errors
    ///
    /// As [`Encoder::encode`], and [`Error::Above`] where `above` is
    /// neither empty nor a row of the band's blocks.
    pub fn encode_below(
        &self,
        scratch: &mut Scratch,
        pixels: Pixels<'_>,
        above: &[u8],
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        let width = pixels.width;
        let row = usize::try_from(width.div_ceil(4))
            .ok()
            .and_then(|across| across.checked_mul(16))
            .ok_or(Error::TooLarge {
                width,
                height: pixels.height,
            })?;
        if !above.is_empty() && above.len() != row {
            return Err(Error::Above {
                width,
                expected: row,
                found: above.len(),
            });
        }
        let (above, _) = above.as_chunks::<16>();
        self.run(&pixels, None, blocks, Some(scratch), above)
    }

    /// Encodes the image `pixels` into `blocks` as [`Encoder::encode`]
    /// does, with each block coded as `choices` says: one choice a block,
    /// in the order of the blocks.
    ///
    /// Each block is fitted to its choice as the encoder's effort fits:
    /// once, along each plane's axis, for [`Effort::Fastest`] and
    /// [`Effort::Faster`]; in closed form for [`Effort::Fast`] and
    /// [`Effort::Default`]; by a search for [`Effort::Reference`]. A choice
    /// is obeyed, whatever it costs. A block with alpha that is told a mode
    /// without any decodes opaque, and the report counts the error. No
    /// block is encoded again ([`Settings::with_escalation`]) or chosen
    /// again for its size ([`Settings::with_rdo`]). The choices of the
    /// blocks an encode made (each is [`Choice::of`] the block) make the
    /// same blocks again with the same settings, but for blocks that an
    /// escalation or the pass for size changed: those are fitted to their
    /// choice as the effort fits any. Its working memory is on the stack,
    /// as an encode's without a [`Scratch`] is: in an optimised x86-64
    /// build it takes about 200 KB of stack at its peak, and about 520 KB
    /// at [`Effort::Fastest`] and [`Effort::Faster`] at [`Level::Sse4_2`].
    ///
    /// # Errors
    ///
    /// As [`Encoder::encode`], and where `choices` is not one for each
    /// block.
    pub fn encode_as(
        &self,
        pixels: Pixels<'_>,
        choices: &[Choice],
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        self.run(&pixels, Some(choices), blocks, None, &[])
    }

    /// Encodes as [`Encoder::encode`] or, given `choices`,
    /// [`Encoder::encode_as`] do, in `scratch` where it is given, below the
    /// row of blocks `above` where it is not empty, and counts what the
    /// settings ask beside the error ([`check`]).
    fn run(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        mut scratch: Option<&mut Scratch>,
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
        let limit = self.settings.threshold.map(|threshold| check::Limit {
            threshold,
            clear_colour_ignored: self.settings.clear_color_ignored,
        });
        if let (true, Some(limit)) = (again, limit) {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.escalate(pixels, blocks, limit, scratch, &mut report);
        }
        // The blocks kept, chosen again for their size; those over are
        // counted again after.
        let rewrite = choices.is_none()
            && self.settings.rdo.is_some()
            && self.settings.effort != Effort::Reference;
        if rewrite {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.rewrite(pixels, blocks, above, &mut report);
            report.over = report.over.map(|_| 0);
        }
        let checks = check::Checks {
            limit: limit.filter(|_| !again || rewrite),
            alpha: self.settings.alpha_counts,
        };
        if checks.limit.is_some() || checks.alpha {
            let level = self.level.unwrap_or_else(crate::decode::best);
            let across = (pixels.width as usize).div_ceil(4);
            let (blocks, _) = blocks.as_chunks::<16>();
            check::check(
                level,
                pixels,
                blocks,
                across,
                &self.counted,
                checks,
                &mut report,
            );
        }
        Ok(report)
    }

    /// Chooses `blocks`, an encode of `pixels` below the row of blocks
    /// `above`, again for their size after a compressor as the settings'
    /// [`Rdo`] says, and makes `report` of the blocks written but for those
    /// over the threshold.
    fn rewrite(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        above: &[[u8; 16]],
        report: &mut Report,
    ) {
        let Some(rdo) = self.settings.rdo else {
            return;
        };
        // Each effort's lambda: the higher of 0.15 and 0.25 at which its
        // scores on a set of textures held; for normal maps the lower at
        // every effort, which held more of their angles. The reference
        // effort has none.
        let lambda = match (rdo, self.settings.effort) {
            (_, Effort::Reference) => return,
            (Rdo::NormalMap, _) | (Rdo::Standard, Effort::Fastest) => 0.15,
            (Rdo::Standard, Effort::Faster | Effort::Fast | Effort::Default) => 0.25,
        };
        // Each row starts afresh and its guard reads its own blocks, so a
        // band below the row above writes what the whole image does.
        let pass = rdo::Rdo {
            cap: self.settings.threshold,
            clear_colour_ignored: self.settings.clear_color_ignored,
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
        };
        let level = self.level.unwrap_or_else(crate::decode::best);
        let tally = rdo::rewrite_below(level, pixels, blocks, above, &self.weigh, &pass);
        report.error = tally.error_after;
        report.worst = tally.worst_after;
        report.rewritten = Some(tally.rewritten);
        report.modes = [0; 8];
        for block in blocks.iter() {
            report.modes[block[0].trailing_zeros() as usize] += 1;
        }
    }

    /// Encodes as [`run`](Self::run) does, but for the checks.
    fn encode_blocks(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        scratch: Option<&mut Scratch>,
    ) -> Result<Report, Error> {
        let Some(across) = Self::sized(pixels, choices, blocks)? else {
            return Ok(Report::default());
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        let report = self.encode_weighed(pixels, choices, blocks, across, scratch);
        Ok(self.in_metric_units(report))
    }

    /// `report`, counted in the weights over their common divisor as the
    /// efforts count, in the metric's own units.
    fn in_metric_units(&self, mut report: Report) -> Report {
        let factor = u64::from(self.weigh.factor);
        report.error = report.error.saturating_mul(factor);
        report.worst = report.worst.saturating_mul(factor);
        report
    }

    /// The blocks across the image `pixels`, where its pixels are of a
    /// format the encoder reads, `blocks` and `choices` are of its size and
    /// its buffer holds it; none where it has no blocks. An [`Error`]
    /// otherwise.
    fn sized(
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &[u8],
    ) -> Result<Option<usize>, Error> {
        pixels.read_by_bc7()?;
        let (width, height) = (pixels.width, pixels.height);
        let too_large = Error::TooLarge { width, height };
        let (w, h) = (
            usize::try_from(width).map_err(|_| too_large)?,
            usize::try_from(height).map_err(|_| too_large)?,
        );
        let across = w.div_ceil(4);
        let count = across.checked_mul(h.div_ceil(4)).ok_or(too_large)?;
        let expected = count.checked_mul(16).ok_or(too_large)?;
        if blocks.len() != expected {
            return Err(Error::Blocks {
                width,
                height,
                expected,
                found: blocks.len(),
            });
        }
        if let Some(choices) = choices
            && choices.len() != count
        {
            return Err(Error::Choices {
                expected: count,
                found: choices.len(),
            });
        }
        if count == 0 {
            return Ok(None);
        }
        let row = w.checked_mul(pixels.order.bytes()).ok_or(too_large)?;
        if pixels.stride < row {
            return Err(Error::Stride {
                width,
                stride: pixels.stride,
            });
        }
        let expected = pixels
            .stride
            .checked_mul(h - 1)
            .and_then(|above| above.checked_add(row))
            .ok_or(too_large)?;
        if pixels.data.len() < expected {
            return Err(Error::Pixels {
                expected,
                found: pixels.data.len(),
            });
        }
        Ok(Some(across))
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
        let level = self.level.unwrap_or_else(crate::decode::best);
        let weigh = &self.weigh;
        match (self.path, choices) {
            // The lean efforts' vector code, its blocks told their choices
            // or not.
            (Path::Lean(lean), None) => match scratch {
                Some(s) => analytic::lean::encode_image_in(
                    level,
                    &mut s.lean,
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
                    &mut s.predict,
                    pixels,
                    blocks,
                    across,
                    weigh,
                    exact,
                ),
                None => {
                    analytic::predict::encode_image(level, pixels, blocks, across, weigh, exact)
                }
            },
            // Default's fit, with the planes of the choices it checks in
            // vector lanes.
            (Path::Default { exact }, None) => match scratch {
                Some(s) => analytic::predict::encode_listed_in(
                    level,
                    &mut s.predict,
                    pixels,
                    blocks,
                    across,
                    weigh,
                    exact,
                ),
                None => {
                    analytic::predict::encode_listed(level, pixels, blocks, across, weigh, exact)
                }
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
                        return self.fit_as(texels, choices[n]);
                    }
                    debug_assert!(reference, "only the reference effort's own choices");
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
        let Some(across) = Self::sized(pixels, None, blocks)? else {
            return Ok(Report::default());
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        // Each block's statistics are made in the one place, and the
        // tuning's curves laid out once.
        let mut stats = analytic::stats::Stats::EMPTY;
        let families = analytic::model::Families::of(&tuning.model);
        let weigh = &self.weigh;
        let report = fit::blockwise(pixels, blocks, (across, weigh, false), |_, texels| {
            analytic::encode_by(&mut stats, texels, weigh, tuning, &families)
        });
        Ok(self.in_metric_units(report))
    }

    /// The block for `texels` coded as `choice` says, by the effort's
    /// fitter.
    fn fit_as(&self, texels: &Texels, choice: Choice) -> Fitted {
        // A rule's choice is the rule's block, the grey rules at every
        // effort but the reference, which codes by none.
        let reference = matches!(self.path, Path::Reference);
        if let Some(fitted) = told::ruled(texels, choice, &self.weigh, !reference) {
            return fitted;
        }
        let weigh = &self.weigh.at(texels.opaque());
        match self.path {
            Path::Fast { .. } | Path::Default { .. } => {
                let stats = analytic::stats::Stats::of(texels);
                let tuning = self.path.tuning();
                analytic::fit_chosen_by(texels, &stats, choice, weigh, tuning)
            }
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
