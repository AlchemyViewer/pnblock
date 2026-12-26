//! Pixels to BC6H blocks.

use js_sys::Object;
use pnblock::Format;
use pnblock::bc6h::{Encoder, Report, Settings};
use wasm_bindgen::prelude::*;

use super::{EFFORTS, Image};
use crate::js::{self, Options};
use crate::types::EncodedBlocks;

/// The keys of `Bc6hEncodeOptions`.
pub(super) const KEYS: [&str; 4] = ["effort", "pixelFormat", "stride", "flipRows"];

/// The settings that `options` ask for, to encode to `to`; none where that
/// is not BC6H.
pub(super) fn settings(to: Format, options: &Options) -> Result<Option<Settings>, JsValue> {
    let effort = options.choice("effort", EFFORTS)?.unwrap_or_default();
    Ok(Settings::for_format(to, effort))
}

/// Encodes `image` as `settings` say.
pub(super) fn encode(settings: Settings, image: &Image) -> Result<EncodedBlocks, JsValue> {
    let mut blocks = image.blocks(settings.format())?;
    let done = Encoder::new(settings)
        .encode(image.pixels(), &mut blocks)
        .map_err(js::thrown)?;
    let encoded = Object::new();
    js::set(&encoded, "blocks", js::copied_out(&blocks)?);
    js::set(&encoded, "report", report(&done));
    Ok(encoded.unchecked_into())
}

/// `report` as a `Bc6hReport` object.
fn report(report: &Report) -> Object {
    let o = Object::new();
    js::set(&o, "error", report.error());
    js::set(&o, "worst", report.worst());
    js::set(&o, "psnr", report.psnr());
    js::set(&o, "pixels", report.pixels() as f64);
    js::set(&o, "blocks", report.blocks() as f64);
    o
}
