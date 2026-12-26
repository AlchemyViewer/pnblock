//! What an encode of BC6H comes to: [`Report`].

/// How closely an encode's blocks match its pixels.
///
/// The error is exact: every value is compared with what its block decodes
/// to. It covers the image's own red, green and blue, and nothing past its
/// edges.
///
/// It is counted in steps of a half float, the unit of
/// [`Report::error`]: from one half float to the next is one step, near 0 and
/// at 65,504 alike. A step is about a thousandth of a value, so an error counts
/// by how large it is beside the value it is in. Only under 0.00006 are the
/// steps all of one size, and larger beside the value the nearer it is to 0.
///
/// # Merging
///
/// Reports of separate bands of an image add up with [`Report::merge`]. The
/// default report is that of no blocks: it counts nothing, and merges into
/// any other as nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    error: u128,
    worst: u64,
    pixels: u64,
    blocks: u64,
}

impl Report {
    /// Returns the squared error of every value, summed, in steps of a half
    /// float.
    ///
    /// A value the format can't hold, such as infinity, is compared as the
    /// nearest that it can.
    #[must_use]
    pub fn error(&self) -> f64 {
        self.error as f64
    }

    /// Returns the squared error of the block with the most error, in the
    /// units of [`Report::error`].
    #[must_use]
    pub fn worst(&self) -> f64 {
        self.worst as f64
    }

    /// Returns the peak signal-to-noise ratio of the encode, in decibels:
    /// higher is closer.
    ///
    /// The peak is 65,535 steps of a half float, the usual one for comparing
    /// encodes of half floats. It is not a real image's, so the number is only
    /// good beside others like it. It is infinite where every value decodes
    /// exactly.
    #[must_use]
    pub fn psnr(&self) -> f64 {
        if self.error == 0 {
            return f64::INFINITY;
        }
        let values = 3.0 * self.pixels as f64;
        10.0 * libm::log10(65_535.0 * 65_535.0 * values / self.error as f64)
    }

    /// Returns the number of pixels encoded: the image's own.
    #[must_use]
    pub const fn pixels(&self) -> u64 {
        self.pixels
    }

    /// Returns the number of blocks encoded.
    #[must_use]
    pub const fn blocks(&self) -> u64 {
        self.blocks
    }

    /// Adds `other` to this report, as if the blocks of both encodes were
    /// one encode's.
    pub fn merge(&mut self, other: &Self) {
        self.error = self.error.saturating_add(other.error);
        self.worst = self.worst.max(other.worst);
        self.pixels += other.pixels;
        self.blocks += other.blocks;
    }

    /// Counts a block of the error `error`.
    #[inline(always)]
    pub(super) fn count(&mut self, error: u64) {
        self.error += u128::from(error);
        self.worst = self.worst.max(error);
        self.blocks += 1;
    }

    /// This report, of an image of `pixels`.
    pub(super) fn of_image(self, pixels: u64) -> Self {
        Self { pixels, ..self }
    }
}

#[cfg(feature = "parallel")]
impl crate::encode::threads::Merge for Report {
    fn merge(&mut self, other: &Self) {
        Self::merge(self, other);
    }
}
