//! How an encode of BC1, BC2 or BC3 is made: [`Settings`].

use super::colors::Palettes;
use crate::encode::{Effort, Metric};
use crate::format::Format;

/// The alpha under which a pixel becomes transparent, unless the settings say
/// otherwise.
const CUTOFF: u8 = 128;

/// How an [`Encoder`](super::Encoder) encodes, and to which format.
///
/// Start from the format you want, with an [`Effort`], and add what you need
/// with the `with_*` methods. The `without_*` methods clear an option again:
///
/// ```
/// use pnblock::s3tc::Settings;
/// use pnblock::{Effort, Format, Metric};
///
/// // A colour texture.
/// let settings = Settings::bc1(Effort::Default).with_metric(Metric::Perceptual);
/// assert_eq!(settings.format(), Format::Bc1Rgb);
/// ```
// `Eq` and `Hash` are promises once published: every option, now and later,
// carries integers, never floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// One of the four [`Settings::for_format`] takes.
    format: Format,
    effort: Effort,
    metric: Metric,
    alpha_cutoff: u8,
    black: bool,
    exact_extremes: bool,
    clear_color_ignored: bool,
    threshold: Option<u8>,
    escalation: Option<Effort>,
}

/// The pixels whose colour a fit leaves out, by their alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LeftOut {
    /// Those whose alpha is under this, which the block makes transparent:
    /// BC1 with alpha.
    Transparent(u8),
    /// Those whose alpha is 0, which their format keeps apart: BC2 and BC3.
    Clear,
}

impl Settings {
    /// The settings of `effort` for `format`, one of this module's.
    const fn new(format: Format, effort: Effort) -> Self {
        Self {
            format,
            effort,
            metric: Metric::Uniform,
            alpha_cutoff: CUTOFF,
            black: false,
            exact_extremes: false,
            clear_color_ignored: false,
            threshold: None,
            escalation: None,
        }
    }

    /// Creates settings for BC1 without alpha ([`Format::Bc1Rgb`]): colour, at
    /// 4 bits a pixel.
    ///
    /// It suits an opaque colour texture. The image's alpha, if it has any, is
    /// not looked at.
    #[must_use]
    pub const fn bc1(effort: Effort) -> Self {
        Self::new(Format::Bc1Rgb, effort)
    }

    /// Creates settings for BC1 with alpha ([`Format::Bc1Rgba`]): colour, and
    /// pixels that are either opaque or fully transparent.
    ///
    /// It suits a cut-out, such as leaves or a fence. A pixel whose alpha is
    /// under 128 becomes transparent, and any other opaque;
    /// [`Settings::with_alpha_cutoff`] sets another limit.
    ///
    /// **A transparent pixel is black.** The format has no room for its colour.
    /// So where a texture is filtered, black bleeds into the edges of what it
    /// shows, unless your shader takes colours premultiplied by alpha, or
    /// draws only where the filtered alpha is high.
    ///
    /// A block with a transparent pixel has three colours for the rest, where
    /// others may have four.
    #[must_use]
    pub const fn bc1_alpha(effort: Effort) -> Self {
        Self::new(Format::Bc1Rgba, effort)
    }

    /// Creates settings for BC2 ([`Format::Bc2`]): colour, and alpha in 16
    /// steps, at 8 bits a pixel.
    ///
    /// Each pixel's alpha becomes the nearest of the 16, at every effort, so a
    /// smooth fade shows bands. BC3 suits nearly every texture better, and BC2
    /// is for files and programs that need it.
    #[must_use]
    pub const fn bc2(effort: Effort) -> Self {
        Self::new(Format::Bc2, effort)
    }

    /// Creates settings for BC3 ([`Format::Bc3`]): colour and smooth alpha, at
    /// 8 bits a pixel.
    ///
    /// It suits a texture with soft transparency where BC7 can't be used. BC7
    /// takes the same room, and is closer to nearly every texture.
    ///
    /// The colours are encoded as BC1's are, but never with fewer than four to
    /// a block, and the alpha as [`rgtc`](crate::rgtc) encodes a channel to
    /// BC4.
    #[must_use]
    pub const fn bc3(effort: Effort) -> Self {
        Self::new(Format::Bc3, effort)
    }

    /// Creates settings for `format`, or returns `None` if it isn't BC1, BC2
    /// or BC3.
    #[must_use]
    pub const fn for_format(format: Format, effort: Effort) -> Option<Self> {
        match format {
            Format::Bc1Rgb | Format::Bc1Rgba | Format::Bc2 | Format::Bc3 => {
                Some(Self::new(format, effort))
            }
            _ => None,
        }
    }

    /// Returns these settings with `effort`, and the rest as they are.
    #[must_use]
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Returns these settings with `metric`. The default is
    /// [`Metric::Uniform`], and [`Metric::Perceptual`] suits colour textures.
    ///
    /// Alpha's weight is not looked at in BC1, where a pixel is transparent or
    /// opaque by its own alpha alone. BC2 and BC3 hold alpha apart from the
    /// colours, so its weight changes no fit of theirs. It counts in the error
    /// they report, by which an escalation chooses between two blocks, and with
    /// a weight of 0 alpha puts no block over the threshold.
    /// [`Metric::Perceptual`] weighs the colours of every block alike,
    /// those with transparent pixels too.
    ///
    /// Any [`Metric::Weights`] are fitted exactly as you give them.
    #[must_use]
    pub const fn with_metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }

    /// Returns these settings with pixels whose alpha is under `cutoff`
    /// transparent.
    ///
    /// Every other pixel is opaque. The default is 128.
    ///
    /// It works as a material's alpha cutoff does, in 255ths: for a glTF
    /// material's `alphaCutoff`, give 255 times it, rounded up. With 0, no pixel
    /// is transparent.
    ///
    /// It applies to BC1 with alpha ([`Settings::bc1_alpha`]), and has no
    /// effect on the other formats.
    #[doc(alias = "alpha threshold")]
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, cutoff: u8) -> Self {
        self.alpha_cutoff = cutoff;
        self
    }

    /// Returns these settings with dark pixels free to take the format's
    /// black, or not.
    ///
    /// They are free to take it if `black` is true, and kept from it if false,
    /// as they are by default.
    ///
    /// A block of BC1 can hold three colours and black. The three are then left
    /// to its brighter pixels, which helps where a block mixes black with other
    /// colours: text, outlines, or the dark background of an atlas. On
    /// textures of that kind PSNR rose by up to 5 dB, and most textures gain
    /// nothing. Most take a few percent longer to encode. One that is dark all
    /// over can take up to seven times as long at [`Effort::Fastest`], and
    /// about two and a half times as long at [`Effort::Default`].
    ///
    /// **Use it only where nothing reads the texture's alpha.** In BC1 with
    /// alpha the same black is transparent. Vulkan can sample a texture as BC1
    /// without alpha, where it is opaque. Direct3D has only BC1 with alpha: a
    /// shader there gets the right colour, with an alpha of 0.
    ///
    /// It applies to BC1 without alpha ([`Settings::bc1`]), and has no effect
    /// on the other formats.
    #[doc(alias = "three-color black")]
    #[must_use]
    pub const fn with_black(mut self, black: bool) -> Self {
        self.black = black;
        self
    }

    /// Returns these settings with exact extremes if `exact` is true: every
    /// pixel whose alpha is 0 or 255 decodes to exactly that, at every effort.
    ///
    /// Use it when your renderer treats those pixels specially: for alpha
    /// testing, for sorting clear pixels from opaque ones, or for premultiplied
    /// edges. Without it, an effort may let such a pixel decode a little off
    /// where that serves the block better. A block whose alpha is all one value
    /// is exact either way.
    ///
    /// It applies to BC3 ([`Settings::bc3`]), and has no effect on the other
    /// formats, whose 0 and 255 are always exact. It is off by default.
    #[must_use]
    pub const fn with_exact_extremes(mut self, exact: bool) -> Self {
        self.exact_extremes = exact;
        self
    }

    /// Returns these settings with clear pixels' colour left out of the
    /// encode, or not.
    ///
    /// The colour of every pixel whose alpha is 0 is left out if `ignored` is
    /// true.
    ///
    /// The blocks' colours are then fitted to the pixels that show, which come
    /// out closer. A clear pixel decodes to one of its block's colours. What it
    /// held counts nowhere: not towards [`Settings::with_threshold`], nor in the
    /// report's error and PSNR.
    ///
    /// It suits a texture whose clear pixels hold colours that mean nothing, as
    /// many image editors leave them. **Don't use it for a texture whose colour
    /// is premultiplied by its alpha**: there a clear pixel must stay black, or
    /// its colour is added to what lies behind it.
    ///
    /// BC7's setting of the same name leaves the colour out of its threshold
    /// alone.
    ///
    /// It applies to BC2 and BC3, and has no effect on BC1, whose transparent
    /// pixels have no colour. It is off by default.
    #[must_use]
    pub const fn with_clear_color_ignored(mut self, ignored: bool) -> Self {
        self.clear_color_ignored = ignored;
        self
    }

    /// Returns these settings with the blocks over `threshold` counted.
    ///
    /// After each encode, its blocks are decoded and compared with the pixels.
    /// [`Report::over`](super::Report::over) counts the blocks where any pixel
    /// of the image differs from its decode by more than `threshold`, in a
    /// channel the metric counts. In BC1, pixels that became transparent aren't
    /// looked at, and neither is alpha.
    ///
    /// It doesn't change any block itself. An escalation
    /// ([`Settings::with_escalation`]) encodes the blocks over it again.
    #[must_use]
    pub const fn with_threshold(mut self, threshold: u8) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Returns these settings without a threshold, as
    /// [`Settings::with_threshold`] sets it: no block is counted over, and an
    /// escalation ([`Settings::with_escalation`]) changes nothing.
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
    /// `effort`. The new block is kept if its error is lower, so no block's
    /// error grows. The report is of the blocks kept, and
    /// [`Report::over`](super::Report::over) counts those still over.
    ///
    /// Without a threshold, it changes nothing. An effort no higher than the
    /// encoder's own seldom finds a better block.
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

    /// Returns the format the blocks are in.
    ///
    /// [`Format::blocks_len`] gives the length of their buffer.
    #[must_use]
    pub const fn format(&self) -> Format {
        self.format
    }

    /// Returns the effort.
    #[must_use]
    pub const fn effort(&self) -> Effort {
        self.effort
    }

    /// Returns the metric: what an encode counts as error.
    #[must_use]
    pub const fn metric(&self) -> Metric {
        self.metric
    }

    /// Returns the alpha under which a pixel becomes transparent
    /// ([`Settings::with_alpha_cutoff`]).
    #[must_use]
    pub const fn alpha_cutoff(&self) -> u8 {
        self.alpha_cutoff
    }

    /// Returns whether dark pixels may take the format's black
    /// ([`Settings::with_black`]).
    #[must_use]
    pub const fn black(&self) -> bool {
        self.black
    }

    /// Returns whether BC3's alpha keeps every 0 and 255 exact
    /// ([`Settings::with_exact_extremes`]).
    #[must_use]
    pub const fn exact_extremes(&self) -> bool {
        self.exact_extremes
    }

    /// Returns whether the colour of pixels whose alpha is 0 is left out
    /// ([`Settings::with_clear_color_ignored`]).
    #[must_use]
    pub const fn clear_color_ignored(&self) -> bool {
        self.clear_color_ignored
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

    /// The alpha under which a pixel becomes transparent, where the format has
    /// such pixels.
    pub(super) const fn cutoff(&self) -> Option<u8> {
        match self.format {
            Format::Bc1Rgba => Some(self.alpha_cutoff),
            _ => None,
        }
    }

    /// The pixels whose colour the fits leave out, if any.
    pub(super) const fn left_out(&self) -> Option<LeftOut> {
        match self.format {
            Format::Bc1Rgba => Some(LeftOut::Transparent(self.alpha_cutoff)),
            Format::Bc2 | Format::Bc3 if self.clear_color_ignored => Some(LeftOut::Clear),
            _ => None,
        }
    }

    /// Whether the format's blocks hold alpha apart from their colours.
    pub(super) const fn alpha_apart(&self) -> bool {
        matches!(self.format, Format::Bc2 | Format::Bc3)
    }

    /// The palettes the format's blocks may have.
    pub(super) const fn palettes(&self) -> Palettes {
        match self.format {
            Format::Bc2 | Format::Bc3 => Palettes::Four,
            Format::Bc1Rgb if self.black => Palettes::Black,
            _ => Palettes::Either,
        }
    }
}
