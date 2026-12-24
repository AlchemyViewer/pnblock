//! The names of formats, the size of an image's blocks, and the codes that
//! containers name formats by.

use pnblock::{Format, PixelFormat, Transfer};
use wasm_bindgen::prelude::*;

use crate::js;
use crate::types::{BlockFormat, JsNumber};

/// Every block format's name: WebGPU's `GPUTextureFormat`, and BC1 without
/// alpha, which WebGPU lacks, named as WebGPU would name it. The name of an
/// sRGB format follows its linear one's.
pub(crate) const BLOCK_FORMATS: [(&str, (Format, Transfer)); 16] = [
    ("bc1-rgb-unorm", (Format::Bc1Rgb, Transfer::Linear)),
    ("bc1-rgb-unorm-srgb", (Format::Bc1Rgb, Transfer::Srgb)),
    ("bc1-rgba-unorm", (Format::Bc1Rgba, Transfer::Linear)),
    ("bc1-rgba-unorm-srgb", (Format::Bc1Rgba, Transfer::Srgb)),
    ("bc2-rgba-unorm", (Format::Bc2, Transfer::Linear)),
    ("bc2-rgba-unorm-srgb", (Format::Bc2, Transfer::Srgb)),
    ("bc3-rgba-unorm", (Format::Bc3, Transfer::Linear)),
    ("bc3-rgba-unorm-srgb", (Format::Bc3, Transfer::Srgb)),
    ("bc4-r-unorm", (Format::Bc4Unorm, Transfer::Linear)),
    ("bc4-r-snorm", (Format::Bc4Snorm, Transfer::Linear)),
    ("bc5-rg-unorm", (Format::Bc5Unorm, Transfer::Linear)),
    ("bc5-rg-snorm", (Format::Bc5Snorm, Transfer::Linear)),
    ("bc6h-rgb-ufloat", (Format::Bc6hUfloat, Transfer::Linear)),
    ("bc6h-rgb-float", (Format::Bc6hSfloat, Transfer::Linear)),
    ("bc7-rgba-unorm", (Format::Bc7, Transfer::Linear)),
    ("bc7-rgba-unorm-srgb", (Format::Bc7, Transfer::Srgb)),
];

/// Every pixel format that blocks decode to, with its name.
pub(crate) const PIXEL_FORMATS: [(&str, PixelFormat); 10] = [
    ("r8", PixelFormat::R8),
    ("rg8", PixelFormat::Rg8),
    ("rgba8", PixelFormat::Rgba8),
    ("bgra8", PixelFormat::Bgra8),
    ("r16", PixelFormat::R16),
    ("rg16", PixelFormat::Rg16),
    ("rgba16f", PixelFormat::Rgba16f),
    ("rgba32f", PixelFormat::Rgba32f),
    ("r32f", PixelFormat::R32f),
    ("rg32f", PixelFormat::Rg32f),
];

/// The block format that the argument `format` names. Whether it is named
/// as sRGB changes nothing here: values decode as stored.
pub(crate) fn block_format(format: &BlockFormat) -> Result<Format, JsValue> {
    js::choice(format.as_ref(), "format", &BLOCK_FORMATS).map(|(format, _)| format)
}

/// The name of what a container's code stands for: none for a format the
/// package has no name for.
fn named(found: Option<(Format, Transfer)>) -> Option<BlockFormat> {
    let found = found?;
    let (name, _) = BLOCK_FORMATS.iter().find(|(_, format)| *format == found)?;
    Some(JsValue::from_str(name).unchecked_into())
}

/// The length in bytes of the blocks of a `width` by `height` image in
/// `format`: a block for every 4 pixels across and 4 down, both rounded up.
///
/// # Errors
///
/// Throws a `PnblockError` with code `"tooLarge"` for an image the module
/// could not address, and a `TypeError` or a `RangeError` for an argument
/// of the wrong type or out of range.
#[wasm_bindgen(js_name = blocksLength)]
pub fn blocks_length(
    format: &BlockFormat,
    width: &JsNumber,
    height: &JsNumber,
) -> Result<usize, JsValue> {
    let format = block_format(format)?;
    let (width, height) = js::size(width, height)?;
    format
        .blocks_len(width, height)
        .ok_or_else(|| js::too_large(width, height))
}

/// The block format that a `VkFormat` names, as a KTX2 file's `vkFormat`
/// gives one, or `undefined` where it names none that this package decodes.
///
/// # Errors
///
/// Throws a `RangeError` for a code that is not an unsigned 32-bit integer.
#[wasm_bindgen(js_name = blockFormatFromVk)]
pub fn block_format_from_vk(code: &JsNumber) -> Result<Option<BlockFormat>, JsValue> {
    let code = js::integer(code, "code", u32::MAX)?;
    Ok(named(Format::from_vk_format(code)))
}

/// The block format that a `DXGI_FORMAT` names, as a DDS file's header
/// gives one, or `undefined` where it names none that this package decodes.
///
/// DXGI has one BC1, which reads as `"bc1-rgba-unorm"`.
///
/// # Errors
///
/// Throws a `RangeError` for a code that is not an unsigned 32-bit integer.
#[wasm_bindgen(js_name = blockFormatFromDxgi)]
pub fn block_format_from_dxgi(code: &JsNumber) -> Result<Option<BlockFormat>, JsValue> {
    let code = js::integer(code, "code", u32::MAX)?;
    Ok(named(Format::from_dxgi_format(code)))
}
