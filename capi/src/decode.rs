//! Blocks to pixels.

use pnblock::{Decoder, PixelsMut, Profile};

use crate::ffi::{
    Plain, Result, apart, bytes, bytes_mut, guard, read_in, read_optional, status, versioned,
};
use crate::format::{read_format, read_pixel_format, rows};
use crate::types::{
    PNBLOCK_FLIP_ROWS, PNBLOCK_INVALID_ARGUMENT, pnblock_pixels_mut, pnblock_status,
};

/// Whose rounding BC1 to BC5 decode by.
///
/// Their specifications leave it to the decoder. BC6H and BC7 are exact, and
/// decode the same under each, except that a BC7 block in the reserved mode
/// has an alpha of 255 as Apple's GPUs and of 0 as the others.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum pnblock_profile {
    /// Each exact value, rounded once to the output.
    PNBLOCK_PROFILE_EXACT = 0,
    /// As Intel's GPUs.
    PNBLOCK_PROFILE_INTEL = 1,
    /// As AMD's GPUs.
    PNBLOCK_PROFILE_AMD = 2,
    /// As NVIDIA's GPUs.
    PNBLOCK_PROFILE_NVIDIA = 3,
    /// As Apple's GPUs.
    PNBLOCK_PROFILE_APPLE = 4,
}

/// How to decode. Zeros are the defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_decode_params {
    /// `sizeof(pnblock_decode_params)`.
    pub struct_size: usize,
    /// A `pnblock_profile`.
    pub profile: u32,
    /// `PNBLOCK_FLIP_ROWS`, or 0.
    pub flags: u32,
}

versioned!(pnblock_decode_params => 16);

// SAFETY: integers alone.
unsafe impl Plain for pnblock_decode_params {}

/// The profile a `pnblock_profile` names.
fn read_profile(value: u32) -> Result<Profile> {
    const ALL: [(pnblock_profile, Profile); 5] = [
        (pnblock_profile::PNBLOCK_PROFILE_EXACT, Profile::Exact),
        (pnblock_profile::PNBLOCK_PROFILE_INTEL, Profile::Intel),
        (pnblock_profile::PNBLOCK_PROFILE_AMD, Profile::Amd),
        (pnblock_profile::PNBLOCK_PROFILE_NVIDIA, Profile::Nvidia),
        (pnblock_profile::PNBLOCK_PROFILE_APPLE, Profile::Apple),
    ];
    let found = ALL.iter().find(|(c, _)| *c as u32 == value);
    found.map(|&(_, p)| p).ok_or(PNBLOCK_INVALID_ARGUMENT)
}

/// Decodes `blocks` of `format`, a `pnblock_format`, into the pixels that
/// `out` describes.
///
/// `blocks_size` is exactly what `pnblock_blocks_size` gives for the image's
/// width and height. Blocks at the right and bottom edges are cropped to the
/// image. `pnblock_decodes_to` says which pixel formats a format decodes to.
///
/// `params` may be NULL for the defaults. With `PNBLOCK_FLIP_ROWS` the
/// image's last row is the first in memory.
///
/// # Safety
///
/// `blocks` is NULL or `blocks_size` readable bytes. `out` is NULL, or
/// points to a `pnblock_pixels_mut` whose `struct_size` is set and whose
/// `data` is NULL or `size` writable bytes that nothing else uses during the
/// call, which need not be initialised. `params` is NULL, or points to a
/// `pnblock_decode_params` whose `struct_size` is set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_decode(
    format: u32,
    blocks: *const u8,
    blocks_size: usize,
    out: *const pnblock_pixels_mut,
    params: *const pnblock_decode_params,
) -> pnblock_status {
    guard(|| {
        let format = read_format(format)?;
        // SAFETY: as this function's contract.
        let out = unsafe { read_in(out) }?;
        // SAFETY: as this function's contract.
        let params = unsafe { read_optional(params) }?;
        let (profile, flags) = params.map_or((0, 0), |p| (p.profile, p.flags));
        if flags & !PNBLOCK_FLIP_ROWS != 0 {
            return Err(PNBLOCK_INVALID_ARGUMENT);
        }
        let decoder = Decoder::new().with_profile(read_profile(profile)?);
        let pixel_format = read_pixel_format(out.format)?;
        let (row, stride) = rows(pixel_format, out.width, out.stride)?;
        apart((blocks, blocks_size), (out.data, out.size))?;
        // SAFETY: as this function's contract.
        let blocks = unsafe { bytes(blocks, blocks_size) }?;
        // SAFETY: as this function's contract; apart from the blocks, as
        // checked.
        let data = unsafe { bytes_mut(out.data, out.size) }?;
        let pixels = PixelsMut::new(data, out.width, out.height, stride, pixel_format);
        decoder.decode(format, blocks, pixels).map_err(status)?;
        if flags & PNBLOCK_FLIP_ROWS != 0 && row != 0 {
            flip(data, out.height as usize, row, stride);
        }
        Ok(())
    })
}

/// Swaps `height` rows of `row` bytes, `stride` apart, top for bottom.
fn flip(data: &mut [u8], height: usize, row: usize, stride: usize) {
    for top in 0..height / 2 {
        let (above, below) = data.split_at_mut((height - 1 - top) * stride);
        above[top * stride..][..row].swap_with_slice(&mut below[..row]);
    }
}
