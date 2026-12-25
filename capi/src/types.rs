//! The statuses, and the enumerations and structs that more than one
//! function takes.

/// What a call gives: `PNBLOCK_OK`, or what was wrong.
///
/// Every failure but `PNBLOCK_INTERNAL` is found before anything is written.
pub type pnblock_status = u32;

/// Success.
pub const PNBLOCK_OK: pnblock_status = 0;
/// An argument no call takes.
///
/// It is a NULL pointer, a value no enumeration or flag names, a
/// `struct_size` or a `reserved` field that is wrong, or a buffer to write
/// that overlaps one to read.
pub const PNBLOCK_INVALID_ARGUMENT: pnblock_status = 1;
/// The blocks' size is not the image's, which `pnblock_blocks_size` gives.
pub const PNBLOCK_BAD_BLOCKS_SIZE: pnblock_status = 2;
/// The stride is shorter than a row of pixels.
pub const PNBLOCK_BAD_STRIDE: pnblock_status = 3;
/// The pixels' buffer is smaller than the image takes, which
/// `pnblock_pixels_size` gives.
pub const PNBLOCK_BAD_PIXELS_SIZE: pnblock_status = 4;
/// The blocks do not decode to the pixel format, which `pnblock_decodes_to`
/// tells, or are not encoded from it, which `pnblock_encodes_from` does.
pub const PNBLOCK_BAD_PIXEL_FORMAT: pnblock_status = 5;
/// The row of blocks above is neither empty nor one row of the image's.
pub const PNBLOCK_BAD_ABOVE_SIZE: pnblock_status = 6;
/// The image is larger than memory can address, or than the system gives.
pub const PNBLOCK_TOO_LARGE: pnblock_status = 7;
/// A bug in the library. Nothing the call wrote is to be used.
pub const PNBLOCK_INTERNAL: pnblock_status = 8;
/// The library was built without what the call asks for: RDO
/// (`pnblock_rdo`) needs its `unstable-rdo` feature.
pub const PNBLOCK_UNSUPPORTED: pnblock_status = 9;
/// The function called does not encode to the blocks' format.
///
/// `pnblock_s3tc_encode` encodes to BC1, BC2 and BC3, `pnblock_rgtc_encode`
/// to BC4 and BC5, and `pnblock_bc6h_encode` to BC6H. `pnblock_encode` encodes
/// to every format, and never gives this.
pub const PNBLOCK_NO_ENCODER: pnblock_status = 10;

/// A block format.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum pnblock_format {
    /// None: what a container's code the library does not know gives.
    PNBLOCK_FORMAT_NONE = 0,
    /// BC1 without alpha, 8 bytes a block: the black of a block of three
    /// colours is opaque.
    PNBLOCK_FORMAT_BC1_RGB = 1,
    /// BC1 with 1-bit alpha: that black is transparent.
    PNBLOCK_FORMAT_BC1_RGBA = 2,
    /// BC2: BC1's colours and 4 bits of alpha a pixel, 16 bytes a block.
    PNBLOCK_FORMAT_BC2 = 3,
    /// BC3: BC1's colours and alpha coded as BC4, 16 bytes a block.
    PNBLOCK_FORMAT_BC3 = 4,
    /// BC4, unsigned: one channel, 8 bytes a block.
    PNBLOCK_FORMAT_BC4_UNORM = 5,
    /// BC4, signed.
    PNBLOCK_FORMAT_BC4_SNORM = 6,
    /// BC5, unsigned: two channels, 16 bytes a block.
    PNBLOCK_FORMAT_BC5_UNORM = 7,
    /// BC5, signed.
    PNBLOCK_FORMAT_BC5_SNORM = 8,
    /// BC6H, unsigned: RGB as half floats, 16 bytes a block.
    PNBLOCK_FORMAT_BC6H_UFLOAT = 9,
    /// BC6H, signed.
    PNBLOCK_FORMAT_BC6H_SFLOAT = 10,
    /// BC7: RGBA, 16 bytes a block.
    PNBLOCK_FORMAT_BC7 = 11,
}

/// How pixels are laid out.
///
/// Channels are in the order the name gives them. Values wider than a byte
/// are little-endian, and need no alignment.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum pnblock_pixel_format {
    /// None, which no call takes.
    PNBLOCK_PIXELS_NONE = 0,
    /// One channel of 8 bits.
    PNBLOCK_PIXELS_R8 = 1,
    /// Two channels of 8 bits.
    PNBLOCK_PIXELS_RG8 = 2,
    /// Red, green and blue of 8 bits. Encodes read it, and no format decodes
    /// to it.
    PNBLOCK_PIXELS_RGB8 = 3,
    /// Red, green, blue and alpha of 8 bits.
    PNBLOCK_PIXELS_RGBA8 = 4,
    /// Blue, green, red and alpha of 8 bits.
    PNBLOCK_PIXELS_BGRA8 = 5,
    /// One channel of 16 bits.
    PNBLOCK_PIXELS_R16 = 6,
    /// Two channels of 16 bits.
    PNBLOCK_PIXELS_RG16 = 7,
    /// Four half floats.
    PNBLOCK_PIXELS_RGBA16F = 8,
    /// Four floats.
    PNBLOCK_PIXELS_RGBA32F = 9,
    /// One float.
    PNBLOCK_PIXELS_R32F = 10,
    /// Two floats.
    PNBLOCK_PIXELS_RG32F = 11,
}

/// `flags` of a decode and of an encode: the first row of pixels in memory
/// is the image's last, as OpenGL stores an image.
pub const PNBLOCK_FLIP_ROWS: u32 = 1 << 0;

/// An image's pixels, to read.
///
/// Rows start `stride` bytes apart. The last row needs only its own pixels,
/// and no row's bytes past its pixels are read.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_pixels {
    /// `sizeof(pnblock_pixels)`.
    pub struct_size: usize,
    /// The first pixel of the first row in memory.
    pub data: *const u8,
    /// The bytes at `data`: at least what `pnblock_pixels_size` gives.
    pub size: usize,
    /// Bytes from one row to the next; 0 for rows packed together.
    pub stride: usize,
    /// The image's width in pixels.
    pub width: u32,
    /// The image's height in pixels.
    pub height: u32,
    /// A `pnblock_pixel_format`.
    pub format: u32,
    /// Zero.
    pub reserved: u32,
}

/// An image's pixels, to write: the fields of `pnblock_pixels`.
///
/// Only the pixels are written. Bytes between the end of one row and the
/// start of the next are left as they were.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_pixels_mut {
    /// `sizeof(pnblock_pixels_mut)`.
    pub struct_size: usize,
    /// The first pixel of the first row in memory.
    pub data: *mut u8,
    /// The bytes at `data`: at least what `pnblock_pixels_size` gives.
    pub size: usize,
    /// Bytes from one row to the next; 0 for rows packed together.
    pub stride: usize,
    /// The image's width in pixels.
    pub width: u32,
    /// The image's height in pixels.
    pub height: u32,
    /// A `pnblock_pixel_format`.
    pub format: u32,
    /// Zero.
    pub reserved: u32,
}
