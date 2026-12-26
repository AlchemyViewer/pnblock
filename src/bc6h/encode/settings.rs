//! How an encode of BC6H is made: [`Settings`].

use crate::encode::Effort;
use crate::format::Format;

/// How an [`Encoder`](super::Encoder) encodes, and to which of BC6H's two
/// formats.
///
/// ```
/// use pnblock::bc6h::Settings;
/// use pnblock::{Effort, Format};
///
/// // A sky, which has no numbers under 0.
/// let settings = Settings::bc6h(Effort::Default);
/// assert_eq!(settings.format(), Format::Bc6hUfloat);
/// ```
// `Eq` and `Hash` are promises once published: every option, now and later,
// carries integers, never floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// One of the two [`Settings::for_format`] takes.
    format: Format,
    effort: Effort,
}

impl Settings {
    /// Creates settings for unsigned BC6H ([`Format::Bc6hUfloat`]).
    ///
    /// It holds numbers from 0 to 65,504, with a bit more precision than the
    /// signed format has. Use it for light: skies, reflection probes,
    /// lightmaps and emissive colour.
    #[must_use]
    pub const fn bc6h(effort: Effort) -> Self {
        let format = Format::Bc6hUfloat;
        Self { format, effort }
    }

    /// Creates settings for signed BC6H ([`Format::Bc6hSfloat`]).
    ///
    /// It holds numbers from -65,504 to 65,504. A block whose values cross 0
    /// is coded poorly, since most of the format's steps lie close to it. Where
    /// the data has known bounds, it does better moved to begin at 0, in the
    /// unsigned format.
    #[must_use]
    pub const fn bc6h_sfloat(effort: Effort) -> Self {
        let format = Format::Bc6hSfloat;
        Self { format, effort }
    }

    /// Creates settings for `format`, or returns `None` if it isn't BC6H.
    #[must_use]
    pub const fn for_format(format: Format, effort: Effort) -> Option<Self> {
        match format {
            Format::Bc6hUfloat | Format::Bc6hSfloat => Some(Self { format, effort }),
            _ => None,
        }
    }

    /// Returns these settings with `effort`, and the rest as they are.
    #[must_use]
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Returns the format encoded to.
    #[must_use]
    pub const fn format(&self) -> Format {
        self.format
    }

    /// Returns how much work an encode does.
    #[must_use]
    pub const fn effort(&self) -> Effort {
        self.effort
    }
}
