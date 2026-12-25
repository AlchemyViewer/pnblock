//! How an encode of BC4 or BC5 is made: [`Settings`].

use crate::encode::Effort;
use crate::format::Format;

/// A channel of an image's pixels ([`Settings::with_channel`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Channel {
    /// Red, the first channel of an RGBA8 pixel.
    #[default]
    Red,
    /// Green.
    Green,
    /// Blue.
    Blue,
    /// Alpha. It is 255 at every pixel of an RGB8 image.
    Alpha,
}

/// How an [`Encoder`](super::Encoder) encodes, and to which format.
///
/// Start from the format you want, with an [`Effort`], and add what you need
/// with the `with_*` methods:
///
/// ```
/// use pnblock::rgtc::{Channel, Settings};
/// use pnblock::{Effort, Format};
///
/// // The roughness of a glTF material, which is the green channel of its
/// // packed map.
/// let settings = Settings::bc4(Effort::Default).with_channel(Channel::Green);
/// assert_eq!(settings.format(), Format::Bc4Unorm);
/// ```
// `Eq` and `Hash` are promises once published: every option, now and later,
// carries integers, never floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// One of the four [`Settings::for_format`] takes.
    format: Format,
    effort: Effort,
    channel: Channel,
    exact_extremes: bool,
}

impl Settings {
    /// The settings of `effort` for `format`, one of this module's.
    const fn new(format: Format, effort: Effort) -> Self {
        Self {
            format,
            effort,
            channel: Channel::Red,
            exact_extremes: false,
        }
    }

    /// Creates settings for BC4: one channel, from 0 to 1
    /// ([`Format::Bc4Unorm`]).
    ///
    /// It holds roughness, metalness, occlusion, a mask or a height map.
    #[must_use]
    pub const fn bc4(effort: Effort) -> Self {
        Self::new(Format::Bc4Unorm, effort)
    }

    /// Creates settings for signed BC4: one channel, from -1 to 1
    /// ([`Format::Bc4Snorm`]).
    #[must_use]
    pub const fn bc4_snorm(effort: Effort) -> Self {
        Self::new(Format::Bc4Snorm, effort)
    }

    /// Creates settings for BC5: two channels, each from 0 to 1
    /// ([`Format::Bc5Unorm`]).
    ///
    /// It holds a normal map's X and Y, and the shader works out Z.
    #[must_use]
    pub const fn bc5(effort: Effort) -> Self {
        Self::new(Format::Bc5Unorm, effort)
    }

    /// Creates settings for signed BC5: two channels, each from -1 to 1
    /// ([`Format::Bc5Snorm`]).
    #[must_use]
    pub const fn bc5_snorm(effort: Effort) -> Self {
        Self::new(Format::Bc5Snorm, effort)
    }

    /// Creates settings for `format`, or returns `None` if it isn't BC4 or
    /// BC5.
    #[must_use]
    pub const fn for_format(format: Format, effort: Effort) -> Option<Self> {
        match format {
            Format::Bc4Unorm | Format::Bc4Snorm | Format::Bc5Unorm | Format::Bc5Snorm => {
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

    /// Returns these settings with BC4 encoding `channel` of the pixels. The
    /// default is [`Channel::Red`].
    ///
    /// It applies to pixels with colours: [`Rgba8`](crate::PixelFormat::Rgba8),
    /// [`Bgra8`](crate::PixelFormat::Bgra8) and
    /// [`Rgb8`](crate::PixelFormat::Rgb8). An image of one channel is read as
    /// it is. It has no effect on BC5, which always holds red and green.
    #[must_use]
    pub const fn with_channel(mut self, channel: Channel) -> Self {
        self.channel = channel;
        self
    }

    /// Returns these settings with the format's extreme values kept exact, or
    /// not.
    ///
    /// The least and greatest values are kept exact if `exact` is true, and
    /// fitted like any other if false, as they are by default.
    ///
    /// Every value at 0 or 1 then decodes to exactly that (or, for a signed
    /// format, every value at -1 or 1). It suits a mask or a cut-out, where
    /// "not quite 0" shows. Other values in the same blocks may be a little
    /// further off, and an encode takes up to a fifth longer.
    #[must_use]
    pub const fn with_exact_extremes(mut self, exact: bool) -> Self {
        self.exact_extremes = exact;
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

    /// Returns the channel BC4 encodes ([`Settings::with_channel`]).
    #[must_use]
    pub const fn channel(&self) -> Channel {
        self.channel
    }

    /// Returns whether the least and greatest values are kept exact
    /// ([`Settings::with_exact_extremes`]).
    #[must_use]
    pub const fn exact_extremes(&self) -> bool {
        self.exact_extremes
    }

    /// Whether the format has two channels.
    pub(super) const fn two(&self) -> bool {
        matches!(self.format, Format::Bc5Unorm | Format::Bc5Snorm)
    }
}
