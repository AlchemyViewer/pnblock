//! What formats hold, the sizes of buffers, and the codes that containers
//! name formats by.

use pnblock::{Format, PixelFormat, Transfer};

use crate::ffi::{Out, Result, guard, put, versioned};
use crate::types::{
    PNBLOCK_BAD_STRIDE, PNBLOCK_INVALID_ARGUMENT, PNBLOCK_TOO_LARGE, pnblock_format,
    pnblock_pixel_format, pnblock_status,
};

/// Whether a container's code for a format marks its values as sRGB.
///
/// A decode gives the values as stored either way.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum pnblock_transfer {
    /// The values as stored.
    PNBLOCK_TRANSFER_LINEAR = 0,
    /// sRGB-encoded colour: an `_SRGB` format.
    PNBLOCK_TRANSFER_SRGB = 1,
}

/// What a block format holds.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_format_info {
    /// `sizeof(pnblock_format_info)`.
    pub struct_size: usize,
    /// The bytes of a block: 8 or 16.
    pub block_bytes: u32,
    /// A block's width in pixels: 4 for every format so far.
    pub block_width: u32,
    /// A block's height in pixels: 4 for every format so far.
    pub block_height: u32,
    /// The channels a block holds: 1 to 4.
    pub channels: u32,
    /// The `pnblock_pixel_format` that keeps all the detail the blocks have.
    /// For BC4 and BC5 it rounds each value to 16 bits.
    pub full_pixel_format: u32,
    /// Whether a block holds alpha.
    pub has_alpha: bool,
    /// Whether its values are signed.
    pub is_signed: bool,
    /// Whether its values are floats.
    pub is_float: bool,
    /// Written zero; reserved for a later field.
    pub reserved: u8,
}

versioned!(pnblock_format_info => 32);

/// Every format, with its value in C.
const FORMATS: [(pnblock_format, Format); 11] = [
    (pnblock_format::PNBLOCK_FORMAT_BC1_RGB, Format::Bc1Rgb),
    (pnblock_format::PNBLOCK_FORMAT_BC1_RGBA, Format::Bc1Rgba),
    (pnblock_format::PNBLOCK_FORMAT_BC2, Format::Bc2),
    (pnblock_format::PNBLOCK_FORMAT_BC3, Format::Bc3),
    (pnblock_format::PNBLOCK_FORMAT_BC4_UNORM, Format::Bc4Unorm),
    (pnblock_format::PNBLOCK_FORMAT_BC4_SNORM, Format::Bc4Snorm),
    (pnblock_format::PNBLOCK_FORMAT_BC5_UNORM, Format::Bc5Unorm),
    (pnblock_format::PNBLOCK_FORMAT_BC5_SNORM, Format::Bc5Snorm),
    (
        pnblock_format::PNBLOCK_FORMAT_BC6H_UFLOAT,
        Format::Bc6hUfloat,
    ),
    (
        pnblock_format::PNBLOCK_FORMAT_BC6H_SFLOAT,
        Format::Bc6hSfloat,
    ),
    (pnblock_format::PNBLOCK_FORMAT_BC7, Format::Bc7),
];

/// Every pixel format, with its value in C.
const PIXEL_FORMATS: [(pnblock_pixel_format, PixelFormat); 11] = [
    (pnblock_pixel_format::PNBLOCK_PIXELS_R8, PixelFormat::R8),
    (pnblock_pixel_format::PNBLOCK_PIXELS_RG8, PixelFormat::Rg8),
    (pnblock_pixel_format::PNBLOCK_PIXELS_RGB8, PixelFormat::Rgb8),
    (
        pnblock_pixel_format::PNBLOCK_PIXELS_RGBA8,
        PixelFormat::Rgba8,
    ),
    (
        pnblock_pixel_format::PNBLOCK_PIXELS_BGRA8,
        PixelFormat::Bgra8,
    ),
    (pnblock_pixel_format::PNBLOCK_PIXELS_R16, PixelFormat::R16),
    (pnblock_pixel_format::PNBLOCK_PIXELS_RG16, PixelFormat::Rg16),
    (
        pnblock_pixel_format::PNBLOCK_PIXELS_RGBA16F,
        PixelFormat::Rgba16f,
    ),
    (
        pnblock_pixel_format::PNBLOCK_PIXELS_RGBA32F,
        PixelFormat::Rgba32f,
    ),
    (pnblock_pixel_format::PNBLOCK_PIXELS_R32F, PixelFormat::R32f),
    (
        pnblock_pixel_format::PNBLOCK_PIXELS_RG32F,
        PixelFormat::Rg32f,
    ),
];

/// The format a `pnblock_format` names.
pub(crate) fn read_format(value: u32) -> Result<Format> {
    let found = FORMATS.iter().find(|(c, _)| *c as u32 == value);
    found.map(|&(_, f)| f).ok_or(PNBLOCK_INVALID_ARGUMENT)
}

/// The pixel format a `pnblock_pixel_format` names.
pub(crate) fn read_pixel_format(value: u32) -> Result<PixelFormat> {
    let found = PIXEL_FORMATS.iter().find(|(c, _)| *c as u32 == value);
    found.map(|&(_, f)| f).ok_or(PNBLOCK_INVALID_ARGUMENT)
}

/// `format`'s value in C: none for one this version of the API does not
/// name.
fn format_value(format: Format) -> u32 {
    let found = FORMATS.iter().find(|&&(_, f)| f == format);
    found.map_or(pnblock_format::PNBLOCK_FORMAT_NONE, |&(c, _)| c) as u32
}

/// `format`'s value in C: none for one this version of the API does not
/// name.
fn pixel_format_value(format: PixelFormat) -> u32 {
    let found = PIXEL_FORMATS.iter().find(|&&(_, f)| f == format);
    found.map_or(pnblock_pixel_format::PNBLOCK_PIXELS_NONE, |&(c, _)| c) as u32
}

/// The bytes of a row of `width` pixels, and from one row to the next where
/// a caller gives `stride`: 0 for rows packed together.
pub(crate) fn rows(format: PixelFormat, width: u32, stride: usize) -> Result<(usize, usize)> {
    let row = format.row_bytes(width).ok_or(PNBLOCK_TOO_LARGE)?;
    Ok((row, if stride == 0 { row } else { stride }))
}

/// Writes what `format`, a `pnblock_format`, holds into `info`.
///
/// # Safety
///
/// `info` is NULL, or points to a `pnblock_format_info` whose `struct_size`
/// is set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_describe_format(
    format: u32,
    info: *mut pnblock_format_info,
) -> pnblock_status {
    guard(|| {
        // SAFETY: as this function's contract.
        let out = unsafe { Out::new(info) }?;
        let format = read_format(format)?;
        let (block_width, block_height) = format.block_size();
        out.write(&pnblock_format_info {
            struct_size: size_of::<pnblock_format_info>(),
            block_bytes: format.block_bytes() as u32,
            block_width,
            block_height,
            channels: format.channels().into(),
            full_pixel_format: pixel_format_value(format.full_pixel_format()),
            has_alpha: format.has_alpha(),
            is_signed: format.is_signed(),
            is_float: format.is_float(),
            reserved: 0,
        });
        Ok(())
    })
}

/// Returns whether blocks of `format`, a `pnblock_format`, decode to
/// `pixel_format`, a `pnblock_pixel_format`.
///
/// False where either is a value that names none.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_decodes_to(format: u32, pixel_format: u32) -> bool {
    match (read_format(format), read_pixel_format(pixel_format)) {
        (Ok(format), Ok(pixels)) => format.decodes_to(pixels),
        _ => false,
    }
}

/// Returns whether blocks of `format`, a `pnblock_format`, are encoded from
/// `pixel_format`, a `pnblock_pixel_format`.
///
/// False for every pixel format where the library has no encoder for
/// `format`, and where either is a value that names none.
#[cfg(feature = "encode")]
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_encodes_from(format: u32, pixel_format: u32) -> bool {
    match (read_format(format), read_pixel_format(pixel_format)) {
        (Ok(format), Ok(pixels)) => format.encodes_from(pixels),
        _ => false,
    }
}

/// Writes into `size` the bytes that a `width` by `height` image takes in
/// blocks of `format`, a `pnblock_format`.
///
/// It takes a block for every four pixels across and four down, both
/// rounded up.
///
/// # Safety
///
/// `size` is NULL, or points to a writable `size_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_blocks_size(
    format: u32,
    width: u32,
    height: u32,
    size: *mut usize,
) -> pnblock_status {
    guard(|| {
        let bytes = read_format(format)?.blocks_len(width, height);
        // SAFETY: as this function's contract.
        unsafe { put(size, bytes.ok_or(PNBLOCK_TOO_LARGE)?) }
    })
}

/// Writes into `size` the bytes that a `width` by `height` image takes in
/// pixels of `pixel_format`, a `pnblock_pixel_format`.
///
/// Its rows are `stride` bytes apart, or packed together where that is 0.
/// The last row takes its own pixels alone.
///
/// # Safety
///
/// `size` is NULL, or points to a writable `size_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_pixels_size(
    pixel_format: u32,
    width: u32,
    height: u32,
    stride: usize,
    size: *mut usize,
) -> pnblock_status {
    guard(|| {
        let format = read_pixel_format(pixel_format)?;
        let (row, stride) = rows(format, width, stride)?;
        if stride < row {
            return Err(PNBLOCK_BAD_STRIDE);
        }
        let bytes = format.len(width, height, stride);
        // SAFETY: as this function's contract.
        unsafe { put(size, bytes.ok_or(PNBLOCK_TOO_LARGE)?) }
    })
}

/// Returns the `pnblock_format` that a `VkFormat` names, as a KTX2 file
/// gives one, or `PNBLOCK_FORMAT_NONE`.
///
/// Where it names one and `transfer` is not NULL, its `pnblock_transfer` is
/// written there.
///
/// # Safety
///
/// `transfer` is NULL, or points to a writable `uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_format_from_vk(vk_format: u32, transfer: *mut u32) -> u32 {
    // SAFETY: as this function's contract.
    unsafe { found(Format::from_vk_format(vk_format), transfer) }
}

/// Returns the `pnblock_format` that a `DXGI_FORMAT` names, as a DDS file
/// gives one, or `PNBLOCK_FORMAT_NONE`.
///
/// Where it names one and `transfer` is not NULL, its `pnblock_transfer` is
/// written there.
///
/// # Safety
///
/// `transfer` is NULL, or points to a writable `uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_format_from_dxgi(dxgi_format: u32, transfer: *mut u32) -> u32 {
    // SAFETY: as this function's contract.
    unsafe { found(Format::from_dxgi_format(dxgi_format), transfer) }
}

/// Returns the `pnblock_format` that the FourCC of an older DDS file names,
/// or `PNBLOCK_FORMAT_NONE`.
///
/// The FourCC's four bytes are read as a little-endian `uint32_t`.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_format_from_four_cc(four_cc: u32) -> u32 {
    let format = Format::from_dds_four_cc(four_cc.to_le_bytes());
    format.map_or(pnblock_format::PNBLOCK_FORMAT_NONE as u32, format_value)
}

/// What a container's code gives: the format's value in C, its transfer
/// written to `to`.
///
/// # Safety
///
/// `to` is NULL, or points to a writable `u32`.
unsafe fn found(code: Option<(Format, Transfer)>, to: *mut u32) -> u32 {
    let Some((format, transfer)) = code else {
        return pnblock_format::PNBLOCK_FORMAT_NONE as u32;
    };
    if !to.is_null() && to.is_aligned() {
        let transfer = if transfer == Transfer::Srgb {
            pnblock_transfer::PNBLOCK_TRANSFER_SRGB
        } else {
            pnblock_transfer::PNBLOCK_TRANSFER_LINEAR
        };
        // SAFETY: as this function's contract; aligned, as checked.
        unsafe { to.write(transfer as u32) };
    }
    format_value(format)
}

/// Returns the `VkFormat` of `format`, a `pnblock_format`, with `transfer`, a
/// `pnblock_transfer`, or 0 where there is none.
///
/// 0 is `VK_FORMAT_UNDEFINED`.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_format_to_vk(format: u32, transfer: u32) -> u32 {
    code(format, transfer, Format::to_vk_format)
}

/// Returns the `DXGI_FORMAT` of `format`, a `pnblock_format`, with
/// `transfer`, a `pnblock_transfer`, or 0 where there is none.
///
/// 0 is `DXGI_FORMAT_UNKNOWN`.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_format_to_dxgi(format: u32, transfer: u32) -> u32 {
    code(format, transfer, Format::to_dxgi_format)
}

/// The code `to` gives for a format and a transfer, or 0.
fn code(format: u32, transfer: u32, to: fn(Format, Transfer) -> Option<u32>) -> u32 {
    const LINEAR: u32 = pnblock_transfer::PNBLOCK_TRANSFER_LINEAR as u32;
    const SRGB: u32 = pnblock_transfer::PNBLOCK_TRANSFER_SRGB as u32;
    let transfer = match transfer {
        LINEAR => Transfer::Linear,
        SRGB => Transfer::Srgb,
        _ => return 0,
    };
    let format = read_format(format).ok();
    format.and_then(|f| to(f, transfer)).unwrap_or(0)
}

/// Returns the FourCC by which an older DDS file names `format`, a
/// `pnblock_format`, or 0 where it has none.
///
/// Its four bytes are those of a little-endian `uint32_t`.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_format_to_four_cc(format: u32) -> u32 {
    let code = read_format(format).ok().and_then(Format::to_dds_four_cc);
    code.map_or(0, u32::from_le_bytes)
}
