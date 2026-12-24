//! What an encode counts as error: [`Metric`].

use crate::format::Format;

/// What an encode counts as error.
// `Eq` and `Hash` are promises once published: every variant, now and
// later, carries integer or fixed-point values, never floats, as
// `Weights([u16; 4])` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Metric {
    /// Squared error, with every channel counted alike.
    ///
    /// It suits data, such as normal maps and masks, and it is what PSNR
    /// measures.
    Uniform,
    /// Squared error, with each channel counted by its weight: red, green, blue
    /// and alpha. A channel of weight 0 isn't fitted at all.
    ///
    /// Only the weights' ratios matter. Weights that are all alike encode just
    /// as [`Metric::Uniform`] does, in the same time, and `[2, 2, 2, 2]` makes
    /// the same blocks as `[1, 1, 1, 1]`. The error an encode reports is in the
    /// weights' own units.
    ///
    /// A weight of 0 on alpha means alpha isn't looked at, as with an image
    /// that has none. BC7's blocks then don't hold the image's alpha
    /// ([`bc7`](crate::bc7#weights-and-the-error-reported)). BC2's and BC3's
    /// always do.
    ///
    /// At least one channel that the format holds needs a weight above 0, or
    /// there would be nothing to fit: an encode returns
    /// [`Error::Weights`](crate::Error::Weights) otherwise. BC1's blocks are
    /// fitted to red, green and blue alone, so for BC1 it is one of those.
    ///
    /// Some weights cost BC7's encoder speed or a feature:
    /// [`bc7`](crate::bc7#heavy-weights) says which.
    Weights([u16; 4]),
    /// Squared error weighted for colour as the eye sees it. Use it for colour
    /// textures: base colour, albedo, diffuse and emission.
    ///
    /// Red, green and blue each have a weight of their own: green the most and
    /// blue the least. In a block of BC7 with any alpha under 255, every channel
    /// counts alike, as under [`Metric::Uniform`]. The other formats weigh the
    /// colours of every block so. Data (normal maps, packed occlusion, roughness and
    /// metal, grey masks and heights) wants [`Metric::Uniform`] instead.
    ///
    /// The weights are tuned for each format on whole colour textures, against
    /// SSIMULACRA 2 scores (a measure of how alike two images look to people)
    /// and the error in luma and in all the channels together, and BC7's
    /// against the error across the blocks' edges too. BC7's efforts each have
    /// their own, so the error an encode reports compares encodes made at one
    /// effort, not at two. A grey error, the same in red, green and blue, counts
    /// as it does under [`Metric::Uniform`]. [`bc7`](crate::bc7#weights-and-the-error-reported)
    /// gives the unit of the error for BC7.
    ///
    /// Alpha counts as under [`Metric::Uniform`], and colour counts even where
    /// alpha hides it: alpha is treated as data here, as a mask's is. Weighting
    /// colour by how much of it shows, for alpha that means opacity, would be a
    /// different measure from this one.
    Perceptual,
}

impl Metric {
    /// Whether this counts any channel of blocks of `format`.
    pub(crate) const fn counts(self, format: Format) -> bool {
        let Self::Weights([red, green, blue, alpha]) = self else {
            return true;
        };
        // BC1's fit looks at no weight on alpha.
        let alpha = match format {
            Format::Bc1Rgb | Format::Bc1Rgba => 0,
            _ => alpha,
        };
        red | green | blue | alpha != 0
    }
}
