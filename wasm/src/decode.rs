//! Blocks to pixels.

use js_sys::{Float32Array, Int8Array, Int16Array, Object, Uint8Array, Uint8ClampedArray};
use js_sys::{JsString, Uint16Array};
use pnblock::{Decoder, Format, PixelFormat, PixelsMut, Profile};
use wasm_bindgen::prelude::*;

use crate::format::{PIXEL_FORMATS, block_format};
use crate::js::{self, Options};
use crate::types::{BlockBytes, BlockDecodeOptions, BlockFormat, DecodedBlocks};

/// The keys of `BlockDecodeOptions`.
const KEYS: &[&str] = &["pixelFormat", "profile", "flipRows"];

/// The names of `BlockProfile`.
const PROFILES: &[(&str, Profile)] = &[
    ("exact", Profile::Exact),
    ("amd", Profile::Amd),
    ("intel", Profile::Intel),
    ("nvidia", Profile::Nvidia),
    ("apple", Profile::Apple),
];

/// The pixel format blocks of `format` decode to where the caller names
/// none: the one that a GPU without BC formats takes in their place, in
/// WebGPU and in WebGL 2 alike.
const fn usual(format: Format) -> PixelFormat {
    match format.channels() {
        1 => PixelFormat::R8,
        2 => PixelFormat::Rg8,
        _ if format.is_float() => PixelFormat::Rgba16f,
        _ => PixelFormat::Rgba8,
    }
}

/// Decodes the blocks of a `width` by `height` image into pixels, in rows
/// from the top with no padding between them.
///
/// `blocks` is as long as `blocksLength` gives for the image. Blocks at the
/// right and bottom edges are cropped to it. An sRGB format's values are
/// decoded as stored, as its linear format's are.
///
/// # Errors
///
/// Throws a `PnblockError` with code `"badBlocksSize"` where `blocks` is
/// not the image's size, `"badPixelFormat"` where `format` does not decode
/// to `options.pixelFormat`, and `"tooLarge"` where the module's memory has
/// no room for the image; and a `TypeError` or a `RangeError` for an
/// argument or an option of the wrong type or out of range.
#[wasm_bindgen(js_name = decodeBlocks)]
pub fn decode_blocks(
    format: &BlockFormat,
    blocks: &BlockBytes,
    width: f64,
    height: f64,
    options: Option<BlockDecodeOptions>,
) -> Result<DecodedBlocks, JsValue> {
    let options = Options::new(options, KEYS)?;
    let from = block_format(format)?;
    let blocks = js::bytes(blocks, "blocks")?;
    let (width, height) = js::size(width, height)?;
    let to = options
        .choice("pixelFormat", &PIXEL_FORMATS)?
        .unwrap_or(usual(from));
    let profile = options.choice("profile", PROFILES)?.unwrap_or_default();
    let flip = options.bool("flipRows")?;
    if !from.decodes_to(to) {
        return Err(refused(format, from, to));
    }

    // Checked before anything is allocated: the blocks, which the caller
    // already holds, then bound what their pixels can take.
    let expected = from
        .blocks_len(width, height)
        .ok_or_else(|| js::too_large(width, height))?;
    if blocks.length() as usize != expected {
        let found = blocks.length() as usize;
        return Err(js::blocks_size(width, height, expected, found));
    }
    let row = to.row_bytes(width);
    let (row, len) = row
        .and_then(|row| Some((row, to.len(width, height, row)?)))
        .ok_or_else(|| js::too_large(width, height))?;
    let blocks = js::copied(&blocks)?;
    let mut pixels = js::zeros(len)?;
    let out = PixelsMut::new(&mut pixels, width, height, row, to);
    Decoder::new()
        .with_profile(profile)
        .decode(from, &blocks, out)
        .map_err(js::thrown)?;
    if flip && !pixels.is_empty() {
        js::flip(&mut pixels, height, row, row);
    }

    let decoded = Object::new();
    js::set(&decoded, "width", width);
    js::set(&decoded, "height", height);
    js::set(&decoded, "pixelFormat", name(to));
    js::set(&decoded, "channels", to.channels());
    js::set(&decoded, "data", array(&pixels, to, from.is_signed()));
    Ok(decoded.unchecked_into())
}

/// The name of `format`.
fn name(format: PixelFormat) -> &'static str {
    let found = PIXEL_FORMATS.iter().find(|&&(_, known)| known == format);
    found.map_or("", |&(name, _)| name)
}

/// The refusal to decode blocks of `from`, which the caller named `given`,
/// to `to`.
fn refused(given: &BlockFormat, from: Format, to: PixelFormat) -> JsValue {
    let given: &JsString = given.unchecked_ref();
    let takes: Vec<&str> = from.pixel_formats().iter().map(|&f| name(f)).collect();
    js::error(
        "badPixelFormat",
        &format!(
            "{} blocks do not decode to {} pixels, but to {}",
            String::from(given),
            name(to),
            takes.join(", ")
        ),
    )
}

/// `pixels` of `format` in the typed array that holds their values, in
/// memory of its own, outside the module's.
fn array(pixels: &[u8], format: PixelFormat, signed: bool) -> JsValue {
    let buffer = Uint8Array::from(pixels).buffer();
    match (format, signed) {
        (PixelFormat::R8 | PixelFormat::Rg8, true) => Int8Array::new(&buffer).into(),
        (PixelFormat::R16 | PixelFormat::Rg16, true) => Int16Array::new(&buffer).into(),
        // Half floats as their bits, as WebGL takes them: not every engine
        // has a `Float16Array` yet.
        (PixelFormat::R16 | PixelFormat::Rg16 | PixelFormat::Rgba16f, _) => {
            Uint16Array::new(&buffer).into()
        }
        (PixelFormat::R32f | PixelFormat::Rg32f | PixelFormat::Rgba32f, _) => {
            Float32Array::new(&buffer).into()
        }
        _ => Uint8ClampedArray::new(&buffer).into(),
    }
}
