//! Pixels to blocks: `encodeBlocks`, which encodes to every format that
//! pnblock has an encoder for, and what it shares with `encodeBc7`.

mod bc7;
mod rgtc;
mod s3tc;

use js_sys::{Array, Int8Array, Int16Array, JsString, Uint8Array, Uint8ClampedArray, Uint16Array};
use pnblock::{Effort, Format, Metric, PixelFormat, Pixels};
use wasm_bindgen::prelude::*;

pub use bc7::{Bc7Encoder, encode_bc7};

use crate::format::{BLOCK_FORMATS, block_format};
use crate::js::{self, Options};
use crate::types::{BlockEncodeFormat, BlockEncodeOptions, BlockPixels, EncodedBlocks};

/// The names of `BlockEffort`. `Effort::Reference` is left out: it is a
/// yardstick for tools that measure the encoders, at up to milliseconds a
/// block.
const EFFORTS: &[(&str, Effort)] = &[
    ("fastest", Effort::Fastest),
    ("faster", Effort::Faster),
    ("fast", Effort::Fast),
    ("default", Effort::Default),
];

/// The names of every pixel format that some block format is encoded from:
/// those of colours, which are `Bc7PixelFormat`'s, and then those of one or
/// two channels.
const SOURCES: &[(&str, PixelFormat)] = &[
    ("rgba8", PixelFormat::Rgba8),
    ("bgra8", PixelFormat::Bgra8),
    ("rgb8", PixelFormat::Rgb8),
    ("r8", PixelFormat::R8),
    ("rg8", PixelFormat::Rg8),
    ("r16", PixelFormat::R16),
    ("rg16", PixelFormat::Rg16),
];

/// The name of `format`, one of [`SOURCES`].
fn name(format: PixelFormat) -> &'static str {
    let found = SOURCES.iter().find(|&&(_, known)| known == format);
    found.map_or("", |&(name, _)| name)
}

/// The options that an encode to `format` takes; none where pnblock has no
/// encoder for it.
fn takes(format: Format) -> Option<Vec<&'static str>> {
    match format {
        Format::Bc7 => Some(bc7::keys()),
        Format::Bc1Rgb => Some([&s3tc::KEYS[..], &[s3tc::BLACK]].concat()),
        Format::Bc1Rgba => Some([&s3tc::KEYS[..], &[s3tc::ALPHA_CUTOFF]].concat()),
        Format::Bc2 => Some([&s3tc::KEYS[..], &[s3tc::CLEAR_COLOR]].concat()),
        Format::Bc3 => {
            let own = [s3tc::CLEAR_COLOR, s3tc::EXACT_EXTREMES];
            Some([&s3tc::KEYS[..], &own].concat())
        }
        Format::Bc4Unorm => Some([&rgtc::KEYS[..], &[rgtc::CHANNEL]].concat()),
        Format::Bc4Snorm | Format::Bc5Unorm | Format::Bc5Snorm => Some(rgtc::KEYS.to_vec()),
        _ => None,
    }
}

// Its TypeScript declaration, which is generic over the format, is written
// out in `types.rs`: wasm-bindgen would have it take any format's options.
/// Encodes `pixels`, a `width` by `height` image, into blocks of `format`,
/// in rows from the top.
///
/// Bytes are read as RGBA, as `ImageData` holds them, or as `options` says.
/// The same pixels and options make the same blocks on every machine, with
/// one version of the package, and the blocks of the native library.
///
/// # Errors
///
/// Throws a `PnblockError` with code `"unsupported"` where pnblock has no
/// encoder for `format`, `"badOption"` where `format` does not take an
/// option, `"badPixelFormat"` where it is not encoded from such pixels,
/// `"badPixelsSize"` where `pixels` is not the image's size, `"badStride"`
/// where `options.stride` is less than a row of it, `"badAboveSize"` where
/// `options.above` is not a row of its blocks, and `"tooLarge"` where the
/// module's memory has no room for it; and a `TypeError` or a `RangeError`
/// for an argument or an option of the wrong type or out of range.
#[wasm_bindgen(js_name = encodeBlocks, skip_typescript)]
pub fn encode_blocks(
    format: &BlockEncodeFormat,
    pixels: &BlockPixels,
    width: f64,
    height: f64,
    options: Option<BlockEncodeOptions>,
) -> Result<EncodedBlocks, JsValue> {
    // Any format's options, so that one of another format's is told from a
    // misspelt one.
    let mut known = bc7::keys();
    known.extend([rgtc::CHANNEL, s3tc::ALPHA_CUTOFF, s3tc::BLACK]);
    let options = Options::new(options, &known)?;
    let to = block_format(format.unchecked_ref())?;
    let given = String::from(format.unchecked_ref::<JsString>());
    let takes = takes(to).ok_or_else(|| no_encoder(&given))?;
    for key in known {
        if !takes.contains(&key) && options.value(key)?.is_some() {
            return Err(js::error(
                "badOption",
                &format!(
                    "{given} blocks are encoded without {}: they take {}",
                    js::name(key),
                    takes.join(", ")
                ),
            ));
        }
    }

    let pixels = Values::new(pixels)?;
    let size = js::size(width, height)?;
    let from = source(&pixels, to, &given, &options)?;
    let image = || Image::new(&pixels.bytes, size, from, &options, true);
    if let Some(settings) = rgtc::settings(to, from, &options)? {
        rgtc::encode(settings, &image()?)
    } else if let Some(settings) = s3tc::settings(to, &options)? {
        s3tc::encode(settings, &image()?)
    } else {
        let encoder = bc7::encoder(&options)?;
        let above = bc7::above(&options)?;
        let encoded = bc7::encode(&encoder, &image()?, &above, None)?;
        Ok(encoded.unchecked_into())
    }
}

/// `options.metric`: a name, or the weights of red, green, blue and alpha.
fn metric(options: &Options) -> Result<Metric, JsValue> {
    const KEY: &str = "metric";
    let Some(value) = options.value(KEY)? else {
        return Ok(Metric::Uniform);
    };
    let name = js::name(KEY);
    if let Some(weights) = value.dyn_ref::<Array>() {
        if weights.length() != 4 {
            return Err(js::range_error(&format!(
                "{name} holds {} weights, not one for each of red, green, blue and alpha",
                weights.length()
            )));
        }
        let mut read = [0u16; 4];
        for (i, weight) in (0u32..).zip(&mut read) {
            let value = weights.get(i);
            *weight = js::integer(&value, &format!("{name}[{i}]"), u16::MAX.into())? as u16;
        }
        return Ok(Metric::Weights(read));
    }
    if !value.is_string() {
        return Err(js::type_error(&format!(
            "{name} must be a string or an array of 4 weights"
        )));
    }
    let names = [
        ("uniform", Metric::Uniform),
        ("perceptual", Metric::Perceptual),
    ];
    js::choice(&value, &name, &names)
}

/// The refusal to encode to the block format named `given`, which has no
/// encoder.
fn no_encoder(given: &str) -> JsValue {
    let encoded: Vec<&str> = BLOCK_FORMATS
        .iter()
        .filter(|&&(_, (format, _))| takes(format).is_some())
        .map(|&(name, _)| name)
        .collect();
    js::error(
        "unsupported",
        &format!(
            "pnblock has no encoder for {given} blocks, but for {}",
            encoded.join(", ")
        ),
    )
}

/// The typed array that a caller's pixels are in.
struct Values {
    /// Its bytes, where they are: none is copied.
    bytes: Uint8Array,
    /// What it is, in an error's message.
    array: &'static str,
    /// Whether its values are of 16 bits, and not 8.
    wide: bool,
    signed: bool,
}

impl Values {
    fn new(pixels: &JsValue) -> Result<Self, JsValue> {
        macro_rules! read {
            ($($array:ident, $name:literal, $wide:literal, $signed:literal;)*) => {$(
                if let Some(array) = pixels.dyn_ref::<$array>() {
                    return Ok(Self {
                        bytes: Uint8Array::new_with_byte_offset_and_length(
                            &array.buffer(),
                            array.byte_offset(),
                            array.byte_length(),
                        ),
                        array: $name,
                        wide: $wide,
                        signed: $signed,
                    });
                }
            )*};
        }
        read! {
            Uint8Array, "a Uint8Array", false, false;
            Uint8ClampedArray, "a Uint8ClampedArray", false, false;
            Int8Array, "an Int8Array", false, true;
            Uint16Array, "a Uint16Array", true, false;
            Int16Array, "an Int16Array", true, true;
        }
        Err(js::type_error(
            "pixels must be a Uint8Array, a Uint8ClampedArray, an Int8Array, a Uint16Array or an Int16Array",
        ))
    }
}

/// The pixel format of `pixels`, to encode to blocks of `to`, which the
/// caller named `given`: the one that `options` name, or else RGBA for bytes
/// and the block format's own channels for any other values.
fn source(
    pixels: &Values,
    to: Format,
    given: &str,
    options: &Options,
) -> Result<PixelFormat, JsValue> {
    let refused = |message: String| Err(js::error("badPixelFormat", &message));
    let named = options.choice("pixelFormat", SOURCES)?;
    let colors = to.channels() > 2;
    if pixels.signed != to.is_signed() || (pixels.wide && colors) {
        let arrays = if to.is_signed() {
            "an Int8Array or an Int16Array"
        } else if colors {
            "a Uint8Array or a Uint8ClampedArray"
        } else {
            "a Uint8Array, a Uint8ClampedArray or a Uint16Array"
        };
        return refused(format!(
            "{given} blocks are encoded from {arrays}, not from {}",
            pixels.array
        ));
    }
    let from = named.unwrap_or(match (pixels.wide, pixels.signed, to.channels()) {
        (true, _, 1) => PixelFormat::R16,
        (true, ..) => PixelFormat::Rg16,
        (_, true, 1) => PixelFormat::R8,
        (_, true, _) => PixelFormat::Rg8,
        _ => PixelFormat::Rgba8,
    });
    if !to.encodes_from(from) {
        let known = SOURCES.iter().filter(|&&(_, from)| to.encodes_from(from));
        let known: Vec<&str> = known.map(|&(name, _)| name).collect();
        return refused(format!(
            "{given} blocks are not encoded from {} pixels, but from {}",
            name(from),
            known.join(", ")
        ));
    }
    let wide = matches!(from, PixelFormat::R16 | PixelFormat::Rg16);
    if wide != pixels.wide {
        let array = match (wide, pixels.signed) {
            (false, false) => "a Uint8Array",
            (false, true) => "an Int8Array",
            (true, false) => "a Uint16Array",
            (true, true) => "an Int16Array",
        };
        return refused(format!(
            "{} pixels are read from {array}, not from {}",
            name(from),
            pixels.array
        ));
    }
    Ok(from)
}

/// The pixels of one encode, copied into the module, its rows in the order
/// they are encoded.
struct Image {
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
}

impl Image {
    /// Reads the image of `format` in `bytes`, laid out as `options`'
    /// `stride` and `flipRows` say. Where it is `exact` and no stride is
    /// given, `bytes` must be its length and no longer.
    fn new(
        bytes: &Uint8Array,
        (width, height): (u32, u32),
        format: PixelFormat,
        options: &Options,
        exact: bool,
    ) -> Result<Self, JsValue> {
        let given = options.integer("stride", u32::MAX)?;
        let flip = options.bool("flipRows")?;

        // Checked before anything is allocated: the pixels, which the
        // caller already holds, then bound what their blocks can take.
        let too_large = || js::too_large(width, height);
        let row = format.row_bytes(width).ok_or_else(too_large)?;
        let stride = given.map_or(row, |stride| stride as usize);
        if stride < row {
            return Err(js::error(
                "badStride",
                &format!(
                    "a stride of {stride} bytes is less than a row of {width} pixels, which takes {row}"
                ),
            ));
        }
        let needed = format.len(width, height, stride).ok_or_else(too_large)?;
        let found = bytes.length() as usize;
        if found < needed || (exact && given.is_none() && found > needed) {
            let message = if exact {
                format!(
                    "an image of {width} by {height} takes {needed} bytes of {} pixels, not {found}",
                    name(format)
                )
            } else {
                format!("the pixels take {needed} bytes, and {found} were given")
            };
            return Err(js::error("badPixelsSize", &message));
        }
        let mut data = js::copied(&bytes.subarray(0, needed as u32))?;
        if flip && !data.is_empty() {
            js::flip(&mut data, height, row, stride);
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
            format,
        })
    }

    fn pixels(&self) -> Pixels<'_> {
        Pixels::new(
            &self.data,
            self.width,
            self.height,
            self.stride,
            self.format,
        )
    }

    /// Zeros of the length of the image's blocks in `format`.
    fn blocks(&self, format: Format) -> Result<Vec<u8>, JsValue> {
        let len = format.blocks_len(self.width, self.height);
        js::zeros(len.ok_or_else(|| js::too_large(self.width, self.height))?)
    }
}
