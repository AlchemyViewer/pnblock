//! Sizes of the input's own for a decode, which need not agree with each
//! other or with the blocks: a decode refuses exactly where they do not,
//! writing nothing, and otherwise writes inside the image alone.

use pnblock::{Decoder, Format, PixelFormat, PixelsMut};

/// A decode's sizes as the input gives them.
#[derive(Debug)]
pub(crate) struct Sizes {
    width: u32,
    height: u32,
    /// The bytes from a row's start to the next's.
    stride: usize,
    /// The bytes of the buffer the pixels go to.
    len: usize,
}

impl Sizes {
    /// The sizes from the front of `input`, and the blocks after them: the
    /// width and the height, four bytes each, the stride, eight, the
    /// buffer's length, two, all little-endian, and a byte whose bit 0
    /// cuts the blocks to as many as the image takes, where there are
    /// that many. None where `input` is too short.
    pub(crate) fn read(input: &[u8], format: Format) -> Option<(Self, &[u8])> {
        let (head, blocks) = input.split_first_chunk::<19>()?;
        let word =
            |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
        let stride = u64::from_le_bytes(head[8..16].try_into().expect("eight bytes"));
        let sizes = Self {
            width: word(0),
            height: word(4),
            stride: usize::try_from(stride).unwrap_or(usize::MAX),
            len: usize::from(u16::from_le_bytes([head[16], head[17]])),
        };
        let blocks = match format.blocks_len(sizes.width, sizes.height) {
            Some(len) if head[18] & 1 == 1 && len <= blocks.len() => &blocks[..len],
            _ => blocks,
        };
        Some((sizes, blocks))
    }

    /// Whether a decode of `blocks` of `format` to `pixels` at these sizes
    /// is one the docs promise: the pixel format one the format decodes
    /// to, the blocks the image's, and, where the image has pixels, a
    /// stride of at least a row and a buffer that holds every row.
    fn agree(&self, format: Format, pixels: PixelFormat, blocks: &[u8]) -> bool {
        let (width, height) = (self.width, self.height);
        format.pixel_formats().contains(&pixels)
            && format.blocks_len(width, height) == Some(blocks.len())
            && (width == 0
                || height == 0
                || pixels
                    .row_bytes(width)
                    .is_some_and(|row| self.stride >= row)
                    && pixels
                        .len(width, height, self.stride)
                        .is_some_and(|len| len <= self.len))
    }

    /// Decodes `blocks` of `format` to `pixels` at these sizes, by
    /// `reference` and by each of `fast`, and holds them to one result and
    /// the same bytes: refused exactly where the sizes do not agree, with
    /// none written, and otherwise written inside the image alone.
    pub(crate) fn check(
        &self,
        reference: Decoder,
        fast: &[Decoder],
        format: Format,
        pixels: PixelFormat,
        blocks: &[u8],
    ) {
        let decode = |decoder: Decoder| {
            let mut out = vec![0xD2u8; self.len];
            let to = PixelsMut::new(&mut out, self.width, self.height, self.stride, pixels);
            (decoder.decode(format, blocks, to), out)
        };
        let (result, out) = decode(reference);
        let agree = self.agree(format, pixels, blocks);
        assert_eq!(result.is_ok(), agree, "{result:?}, {self:?}");
        if result.is_ok() && self.width > 0 && self.height > 0 {
            let row = pixels.row_bytes(self.width).expect("a decoded row's bytes");
            let height = usize::try_from(self.height).expect("a decoded image's height");
            for (n, &byte) in out.iter().enumerate() {
                let inside = n / self.stride < height && n % self.stride < row;
                assert!(
                    inside || byte == 0xD2,
                    "byte {n} outside the image, {self:?}"
                );
            }
        } else {
            // A refusal, or an image with no pixels to write.
            let written = out.iter().position(|&byte| byte != 0xD2);
            assert_eq!(written, None, "{result:?}, {self:?}");
        }
        for &decoder in fast {
            let (theirs, bytes) = decode(decoder);
            assert_eq!(theirs, result, "{decoder:?}, {self:?}");
            assert!(bytes == out, "{decoder:?} gives other pixels, {self:?}");
        }
    }
}
