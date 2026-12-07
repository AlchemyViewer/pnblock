//! Where decoded pixels go: [`PixelsMut`], a caller's bytes with a stride
//! and a [`PixelFormat`].

/// The order of a pixel's four bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// Red, green, blue, alpha.
    Rgba8,
    /// Blue, green, red, alpha.
    Bgra8,
}

/// A caller's buffer for an image's pixels, four bytes each, in rows from
/// the top.
///
/// Each row begins `stride` bytes after the one before, which is at least
/// four bytes for each pixel of the image's width. A decode writes the
/// image's pixels and nothing else: the bytes between the end of a row's
/// pixels and the next row are left as they were, and the last row need
/// not run on to a whole stride.
#[derive(Debug)]
pub struct PixelsMut<'a> {
    pub(crate) data: &'a mut [u8],
    pub(crate) stride: usize,
    pub(crate) format: PixelFormat,
}

impl<'a> PixelsMut<'a> {
    /// The buffer `data` with rows `stride` bytes apart, to hold pixels in
    /// `format`'s order. A decode checks its size against the image.
    #[must_use]
    pub fn new(data: &'a mut [u8], stride: usize, format: PixelFormat) -> Self {
        Self {
            data,
            stride,
            format,
        }
    }
}
