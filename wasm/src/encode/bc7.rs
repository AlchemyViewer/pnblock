//! Pixels to BC7 blocks.

use js_sys::{Array, Object, Uint8Array};
#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{Encoder, Mode, Report, Scratch, Settings};
use pnblock::{Format, Metric, PixelFormat};
use wasm_bindgen::prelude::*;

use super::{EFFORTS, Image, SOURCES};
use crate::js::{self, Options};
use crate::types::{Bc7EncodeOptions, Bc7ImageOptions, Bc7Options, EncodedBc7, PixelBytes};

/// The keys of `Bc7Options`.
const SETTINGS_KEYS: [&str; 8] = [
    "effort",
    "metric",
    "rdo",
    "threshold",
    "escalation",
    "ignoreClearColor",
    "alphaCounts",
    "exactExtremes",
];

/// The keys of `Bc7ImageOptions`.
const IMAGE_KEYS: [&str; 4] = ["pixelFormat", "stride", "flipRows", "above"];

/// The names of `Bc7Rdo`.
#[cfg(feature = "unstable-rdo")]
const RDOS: &[(&str, Rdo)] = &[("standard", Rdo::Standard), ("normalMap", Rdo::NormalMap)];

/// The keys of `Bc7EncodeOptions`.
pub(super) fn keys() -> Vec<&'static str> {
    [&SETTINGS_KEYS[..], &IMAGE_KEYS].concat()
}

/// An encoder with the settings that `options`' `Bc7Options` ask for.
pub(super) fn encoder(options: &Options) -> Result<Encoder, JsValue> {
    let effort = options.choice("effort", EFFORTS)?.unwrap_or_default();
    let mut settings = Settings::new(effort)
        .with_metric(metric(options)?)
        .with_clear_color_ignored(options.bool("ignoreClearColor")?)
        .with_alpha_counts(options.bool("alphaCounts")?)
        .with_exact_extremes(options.bool("exactExtremes")?);
    #[cfg(feature = "unstable-rdo")]
    if let Some(rdo) = options.choice("rdo", RDOS)? {
        settings = settings.with_rdo(rdo);
    }
    #[cfg(not(feature = "unstable-rdo"))]
    if options.value("rdo")?.is_some() {
        return Err(js::error(
            "unsupported",
            "options.rdo needs a package built with the unstable-rdo feature",
        ));
    }
    if let Some(most) = options.integer("threshold", u8::MAX.into())? {
        settings = settings.with_threshold(most as u8);
    }
    if let Some(effort) = options.choice("escalation", EFFORTS)? {
        settings = settings.with_escalation(effort);
    }
    Ok(Encoder::new(settings))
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

/// The row of blocks above the image, `options.above`: empty where it is not
/// given, as at the top of an image.
pub(super) fn above(options: &Options) -> Result<Vec<u8>, JsValue> {
    const KEY: &str = "above";
    let Some(above) = options.value(KEY)? else {
        return Ok(Vec::new());
    };
    js::copied(&js::bytes(&above, &js::name(KEY))?)
}

/// Encodes `pixels`, laid out as `options`' `Bc7ImageOptions` say, with
/// `encoder`, in `scratch` where it is given.
fn encode_pixels(
    encoder: &Encoder,
    pixels: &PixelBytes,
    (width, height): (f64, f64),
    options: &Options,
    scratch: Option<&mut Scratch>,
) -> Result<EncodedBc7, JsValue> {
    let pixels = js::bytes(pixels, "pixels")?;
    let size = js::size(width, height)?;
    // The colours come first among the pixel formats.
    let format = options.choice("pixelFormat", &SOURCES[..3])?;
    let format = format.unwrap_or(PixelFormat::Rgba8);
    let above = above(options)?;
    let image = Image::new(&pixels, size, format, options, false)?;
    encode(encoder, &image, &above, scratch)
}

/// Encodes `image`, whose row of blocks above is `above`, with `encoder`, in
/// `scratch` where it is given.
pub(super) fn encode(
    encoder: &Encoder,
    image: &Image,
    above: &[u8],
    scratch: Option<&mut Scratch>,
) -> Result<EncodedBc7, JsValue> {
    let mut blocks = image.blocks(Format::Bc7)?;
    let mut job = encoder.job(image.pixels(), &mut blocks).below(above);
    if let Some(scratch) = scratch {
        job = job.scratch(scratch);
    }
    let done = job.encode().map_err(js::thrown)?;
    let encoded = Object::new();
    js::set(&encoded, "blocks", Uint8Array::from(blocks.as_slice()));
    js::set(&encoded, "report", report(&done));
    Ok(encoded.unchecked_into())
}

/// `report` as a `Bc7Report` object.
fn report(report: &Report) -> Object {
    let o = Object::new();
    js::set(&o, "error", report.error() as f64);
    js::set(&o, "worst", report.worst() as f64);
    js::set(&o, "pixels", report.pixels() as f64);
    js::set(&o, "blocks", report.blocks() as f64);
    let modes: Array = (0..8)
        .filter_map(Mode::new)
        .map(|mode| JsValue::from_f64(report.blocks_of(mode) as f64))
        .collect();
    js::set(&o, "modes", modes);
    // A count that was not asked for is left out, and so is told from a
    // count of 0.
    if let Some(over) = report.over() {
        js::set(&o, "over", over as f64);
    }
    if let Some(counts) = report.alpha() {
        let alpha = Object::new();
        js::set(&alpha, "clear", counts.clear() as f64);
        js::set(&alpha, "opaque", counts.opaque() as f64);
        js::set(&alpha, "partial", counts.partial() as f64);
        js::set(&o, "alpha", alpha);
    }
    #[cfg(feature = "unstable-rdo")]
    if let Some(rewritten) = report.rewritten() {
        js::set(&o, "rewritten", rewritten as f64);
    }
    o
}

/// A BC7 encoder, which keeps its options and its working memory, about 260
/// KB, from one encode to the next.
///
/// It suits many small images encoded one after another, and an image
/// encoded a band of rows at a time. `encodeBc7` sets the memory up for each
/// call, which takes a few microseconds. The blocks are the same either way.
#[wasm_bindgen]
#[derive(Debug)]
pub struct Bc7Encoder {
    encoder: Encoder,
    scratch: Box<Scratch>,
}

#[wasm_bindgen]
impl Bc7Encoder {
    /// An encoder with `options`.
    ///
    /// # Errors
    ///
    /// Throws a `TypeError` or a `RangeError` for an option of the wrong
    /// type or out of range.
    #[wasm_bindgen(constructor)]
    pub fn new(options: Option<Bc7Options>) -> Result<Bc7Encoder, JsValue> {
        let options = Options::new(options, &SETTINGS_KEYS)?;
        Ok(Self {
            encoder: encoder(&options)?,
            scratch: Scratch::boxed(),
        })
    }

    /// Encodes `pixels`, a `width` by `height` image, into BC7 blocks, as
    /// `encodeBc7` does. `options` says how the pixels are laid out.
    ///
    /// # Errors
    ///
    /// As `encodeBc7`.
    pub fn encode(
        &mut self,
        pixels: &PixelBytes,
        width: f64,
        height: f64,
        options: Option<Bc7ImageOptions>,
    ) -> Result<EncodedBc7, JsValue> {
        let options = Options::new(options, &IMAGE_KEYS)?;
        let scratch = Some(&mut *self.scratch);
        encode_pixels(&self.encoder, pixels, (width, height), &options, scratch)
    }
}

/// Encodes `pixels`, a `width` by `height` image, into BC7 blocks: 16 bytes
/// for every 4 pixels across and 4 down, both rounded up, in rows from the
/// top.
///
/// The pixels are RGBA, a byte each, in rows from the top with no padding,
/// as `ImageData` holds them, or as `options` says. The same pixels and
/// options make the same blocks on every machine, with one version of the
/// package, and the blocks of the native library.
///
/// # Errors
///
/// Throws a `PnblockError` with code `"badPixelsSize"` where `pixels` is
/// shorter than the image, `"badStride"` where `options.stride` is less
/// than a row of it, `"badAboveSize"` where `options.above` is not a row of
/// its blocks, and `"tooLarge"` where the module's memory has no room for
/// it; and a `TypeError` or a `RangeError` for an argument or an option of
/// the wrong type or out of range.
#[wasm_bindgen(js_name = encodeBc7)]
pub fn encode_bc7(
    pixels: &PixelBytes,
    width: f64,
    height: f64,
    options: Option<Bc7EncodeOptions>,
) -> Result<EncodedBc7, JsValue> {
    let options = Options::new(options, &keys())?;
    encode_pixels(&encoder(&options)?, pixels, (width, height), &options, None)
}
