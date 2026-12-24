//! What a report counts of an image's alpha ([`AlphaCounts`]), and how two
//! reports' counts add up.

/// How many of an image's pixels are clear, opaque and in between.
///
/// A clear pixel's alpha is 0, and an opaque one's is 255.
/// [`bc7::Report::alpha`](crate::bc7::Report::alpha) returns the counts.
///
/// A texture with no pixels in between is a cutout, and one with none clear
/// or in between is opaque.
///
/// ```
/// use pnblock::bc7::{Encoder, Settings};
/// use pnblock::{Effort, Pixels};
///
/// // A block of white pixels: two clear, one half clear, and 13 opaque.
/// let mut pixels = [255u8; 4 * 4 * 4];
/// pixels[3] = 0;
/// pixels[7] = 0;
/// pixels[11] = 128;
/// let settings = Settings::new(Effort::Fastest).with_alpha_counts(true);
/// let mut block = [0u8; 16];
/// let report = Encoder::new(settings).encode(Pixels::rgba8(&pixels, 4, 4, 16), &mut block)?;
///
/// let alpha = report.alpha().expect("counted");
/// assert_eq!((alpha.clear(), alpha.opaque(), alpha.partial()), (2, 13, 1));
/// # Ok::<(), pnblock::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AlphaCounts {
    /// The pixels with alpha 0.
    clear: u64,
    /// The pixels with alpha 255.
    opaque: u64,
    /// The pixels with alpha 1 to 254.
    partial: u64,
}

impl AlphaCounts {
    /// The counts of no pixels.
    pub(crate) const NONE: Self = Self {
        clear: 0,
        opaque: 0,
        partial: 0,
    };

    /// Returns the number of clear pixels: those whose alpha is 0.
    #[must_use]
    pub const fn clear(&self) -> u64 {
        self.clear
    }

    /// Returns the number of opaque pixels: those whose alpha is 255.
    #[must_use]
    pub const fn opaque(&self) -> u64 {
        self.opaque
    }

    /// Returns the number of pixels whose alpha is in between: 1 to 254.
    #[must_use]
    pub const fn partial(&self) -> u64 {
        self.partial
    }

    /// The counts of `self`'s pixels and `other`'s together.
    pub(crate) const fn plus(self, other: Self) -> Self {
        Self {
            clear: self.clear + other.clear,
            opaque: self.opaque + other.opaque,
            partial: self.partial + other.partial,
        }
    }

    /// These counts with more pixels added: clear, opaque and in between, in
    /// that order.
    pub(crate) const fn with(self, [clear, opaque, partial]: [u64; 3]) -> Self {
        self.plus(Self {
            clear,
            opaque,
            partial,
        })
    }
}

/// The count of two reports' blocks together, given `counts`, each
/// report's, and `empty`, whether each has no blocks: their sum where both
/// counted it, the one's where the other has no blocks, and none otherwise.
pub(crate) fn sum<T>(
    counts: [Option<T>; 2],
    empty: [bool; 2],
    add: impl FnOnce(T, T) -> T,
) -> Option<T> {
    match (counts, empty) {
        ([Some(a), Some(b)], _) => Some(add(a, b)),
        ([a, None], [_, true]) => a,
        ([None, b], [true, _]) => b,
        _ => None,
    }
}
