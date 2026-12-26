//! Pixels to blocks: `encodeBlocks`, which encodes to every format, and what
//! it shares with `encodeBc7`.

mod bc6h;
mod bc7;
mod rgtc;
mod s3tc;

use js_sys::{
    Array, Float32Array, Int8Array, Int16Array, JsString, Uint8Array, Uint8ClampedArray,
    Uint16Array,
};
use pnblock::{Effort, Format, Metric, PixelFormat, Pixels};
use wasm_bindgen::prelude::*;

pub use bc7::{Bc7Encoder, encode_bc7};

use crate::format::block_format;
use crate::js::{self, Bytes, Options};
use crate::types::{BlockEncodeFormat, BlockEncodeOptions, BlockPixels, EncodedBlocks, JsNumber};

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
/// those of colours, which are `Bc7PixelFormat`'s, then those of one or two
/// channels, and then BC6H's floats.
const SOURCES: &[(&str, PixelFormat)] = &[
    ("rgba8", PixelFormat::Rgba8),
    ("bgra8", PixelFormat::Bgra8),
    ("rgb8", PixelFormat::Rgb8),
    ("r8", PixelFormat::R8),
    ("rg8", PixelFormat::Rg8),
    ("r16", PixelFormat::R16),
    ("rg16", PixelFormat::Rg16),
    ("rgba16f", PixelFormat::Rgba16f),
    ("rgba32f", PixelFormat::Rgba32f),
];

/// The name of `format`, one of [`SOURCES`].
fn name(format: PixelFormat) -> &'static str {
    let found = SOURCES.iter().find(|&&(_, known)| known == format);
    found.map_or("", |&(name, _)| name)
}

/// The options that an encode to `format` takes.
fn takes(format: Format) -> Vec<&'static str> {
    match format {
        Format::Bc1Rgb => [&s3tc::KEYS[..], &[s3tc::BLACK]].concat(),
        Format::Bc1Rgba => [&s3tc::KEYS[..], &[s3tc::ALPHA_CUTOFF]].concat(),
        Format::Bc2 => [&s3tc::KEYS[..], &[s3tc::CLEAR_COLOR]].concat(),
        Format::Bc3 => {
            let own = [s3tc::CLEAR_COLOR, s3tc::EXACT_EXTREMES];
            [&s3tc::KEYS[..], &own].concat()
        }
        Format::Bc4Unorm => [&rgtc::KEYS[..], &[rgtc::CHANNEL]].concat(),
        Format::Bc4Snorm | Format::Bc5Unorm | Format::Bc5Snorm => rgtc::KEYS.to_vec(),
        Format::Bc6hUfloat | Format::Bc6hSfloat => bc6h::KEYS.to_vec(),
        // BC7, the one format left that the package has a name for.
        _ => bc7::keys(),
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
/// Throws a `PnblockError` with code `"badOption"` where `format` does not
/// take an option, `"badPixelFormat"` where it is not encoded from such
/// pixels, `"badPixelsSize"` where `pixels` is not the image's size,
/// `"badStride"` where `options.stride` is less than a row of it,
/// `"badAboveSize"` where `options.above` is not a row of its blocks,
/// `"unsupported"` for `options.rdo` in a package built without it, and
/// `"tooLarge"` where the module's memory has no room for the image; and a
/// `TypeError` or a `RangeError` for an argument or an option of the wrong
/// type or out of range.
#[wasm_bindgen(js_name = encodeBlocks, skip_typescript)]
pub fn encode_blocks(
    format: &BlockEncodeFormat,
    pixels: &BlockPixels,
    width: &JsNumber,
    height: &JsNumber,
    options: Option<BlockEncodeOptions>,
) -> Result<EncodedBlocks, JsValue> {
    // Any format's options, so that one of another format's is told from a
    // misspelt one.
    let mut known = bc7::keys();
    known.extend([rgtc::CHANNEL, s3tc::ALPHA_CUTOFF, s3tc::BLACK]);
    let options = Options::new(options, &known)?;
    let to = block_format(format.unchecked_ref())?;
    let given = String::from(format.unchecked_ref::<JsString>());
    let takes = takes(to);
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
    } else if let Some(settings) = bc6h::settings(to, &options)? {
        bc6h::encode(settings, &image()?)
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

#[wasm_bindgen]
extern "C" {
    /// `Float16Array`, which `js_sys` lacks, as some engines do. The check
    /// for one needs no such global: without it, no value is one.
    type Float16Array;
}

/// What the values of a typed array are.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Unsigned8,
    Signed8,
    /// Integers, or half floats as their bits: `decodeBlocks` gives BC6H's
    /// so.
    Unsigned16,
    Signed16,
    Float16,
    Float32,
}

/// The typed array that a caller's pixels are in.
struct Values {
    bytes: Bytes,
    /// What it is, in an error's message.
    array: &'static str,
    kind: Kind,
}

impl Values {
    fn new(pixels: &JsValue) -> Result<Self, JsValue> {
        macro_rules! read {
            ($($array:ident, $name:literal, $kind:ident;)*) => {$(
                if let Some(array) = pixels.dyn_ref::<$array>() {
                    return Ok(Self {
                        bytes: Bytes::of(array),
                        array: $name,
                        kind: Kind::$kind,
                    });
                }
            )*};
        }
        read! {
            Uint8Array, "a Uint8Array", Unsigned8;
            Uint8ClampedArray, "a Uint8ClampedArray", Unsigned8;
            Int8Array, "an Int8Array", Signed8;
            Uint16Array, "a Uint16Array", Unsigned16;
            Int16Array, "an Int16Array", Signed16;
            Float16Array, "a Float16Array", Float16;
            Float32Array, "a Float32Array", Float32;
        }
        Err(js::type_error(
            "pixels must be a Uint8Array, a Uint8ClampedArray, an Int8Array, a Uint16Array, an Int16Array, a Float16Array or a Float32Array",
        ))
    }
}

/// The kinds of value that blocks of `format` are encoded from, and the typed
/// arrays that hold them, in an error's message.
fn kinds(format: Format) -> (&'static [Kind], &'static str) {
    use Kind::{Float16, Float32, Signed8, Signed16, Unsigned8, Unsigned16};
    if format.is_float() {
        let arrays = "a Uint16Array, a Float16Array or a Float32Array";
        (&[Unsigned16, Float16, Float32], arrays)
    } else if format.is_signed() {
        (&[Signed8, Signed16], "an Int8Array or an Int16Array")
    } else if format.channels() > 2 {
        (&[Unsigned8], "a Uint8Array or a Uint8ClampedArray")
    } else {
        let arrays = "a Uint8Array, a Uint8ClampedArray or a Uint16Array";
        (&[Unsigned8, Unsigned16], arrays)
    }
}

/// The pixel format of `pixels`, to encode to blocks of `to`, which the
/// caller named `given`: the one that `options` name, or else RGBA for bytes
/// and for floats, and the block format's own channels for any other values.
fn source(
    pixels: &Values,
    to: Format,
    given: &str,
    options: &Options,
) -> Result<PixelFormat, JsValue> {
    let refused = |message: String| Err(js::error("badPixelFormat", &message));
    let named = options.choice("pixelFormat", SOURCES)?;
    let (kinds, arrays) = kinds(to);
    if !kinds.contains(&pixels.kind) {
        return refused(format!(
            "{given} blocks are encoded from {arrays}, not from {}",
            pixels.array
        ));
    }
    let from = named.unwrap_or(match (pixels.kind, to.channels()) {
        (Kind::Unsigned8, _) => PixelFormat::Rgba8,
        (Kind::Signed8, 1) => PixelFormat::R8,
        (Kind::Signed8, _) => PixelFormat::Rg8,
        (Kind::Float32, _) => PixelFormat::Rgba32f,
        (_, 1) => PixelFormat::R16,
        (_, 2) => PixelFormat::Rg16,
        // BC6H's, as numbers or as their bits.
        _ => PixelFormat::Rgba16f,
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
    let (kinds, array): (&[Kind], _) = match (from, to.is_signed()) {
        (PixelFormat::Rgba32f, _) => (&[Kind::Float32], "a Float32Array"),
        (PixelFormat::Rgba16f, _) => {
            let arrays = "a Uint16Array or a Float16Array";
            (&[Kind::Unsigned16, Kind::Float16], arrays)
        }
        (PixelFormat::R16 | PixelFormat::Rg16, false) => (&[Kind::Unsigned16], "a Uint16Array"),
        (PixelFormat::R16 | PixelFormat::Rg16, true) => (&[Kind::Signed16], "an Int16Array"),
        (_, false) => (&[Kind::Unsigned8], "a Uint8Array"),
        (_, true) => (&[Kind::Signed8], "an Int8Array"),
    };
    if !kinds.contains(&pixels.kind) {
        return refused(format!(
            "{} pixels are read from {array}, not from {}",
            name(from),
            pixels.array
        ));
    }
    Ok(from)
}

/// The pixels of one encode, copied into the module.
struct Image {
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
    /// Whether the last row is the first in `data`.
    flip: bool,
}

impl Image {
    /// Reads the image of `format` in `bytes`, laid out as `options`'
    /// `stride` and `flipRows` say. Where it is `exact` and no stride is
    /// given, `bytes` must be its length and no longer.
    fn new(
        bytes: &Bytes,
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
        let found = bytes.len()?;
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
        Ok(Self {
            data: bytes.copied(needed)?,
            width,
            height,
            stride,
            format,
            flip,
        })
    }

    fn pixels(&self) -> Pixels<'_> {
        let (width, height) = (self.width, self.height);
        let pixels = Pixels::new(&self.data, width, height, self.stride, self.format);
        if self.flip { pixels.flipped() } else { pixels }
    }

    /// Zeros of the length of the image's blocks in `format`.
    fn blocks(&self, format: Format) -> Result<Vec<u8>, JsValue> {
        let len = format.blocks_len(self.width, self.height);
        js::zeros(len.ok_or_else(|| js::too_large(self.width, self.height))?)
    }
}
