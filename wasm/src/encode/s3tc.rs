//! Pixels to BC1 blocks.

use js_sys::{Object, Uint8Array};
use pnblock::Format;
use pnblock::s3tc::{Encoder, Mode, Report, Settings};
use wasm_bindgen::prelude::*;

use super::{EFFORTS, Image, metric};
use crate::js::{self, Options};
use crate::types::EncodedBlocks;

/// The keys of the options that BC1 takes with alpha and without.
pub(super) const KEYS: [&str; 7] = [
    "effort",
    "metric",
    "threshold",
    "escalation",
    "pixelFormat",
    "stride",
    "flipRows",
];

/// The key that `Bc1RgbEncodeOptions` adds: with alpha, the same black is
/// transparent.
pub(super) const BLACK: &str = "black";

/// The key that `Bc1RgbaEncodeOptions` adds: without alpha, no pixel is
/// transparent.
pub(super) const ALPHA_CUTOFF: &str = "alphaCutoff";

/// The settings that `options` ask for, to encode to `to`; none where that
/// is not BC1.
pub(super) fn settings(to: Format, options: &Options) -> Result<Option<Settings>, JsValue> {
    let effort = options.choice("effort", EFFORTS)?.unwrap_or_default();
    let Some(settings) = Settings::for_format(to, effort) else {
        return Ok(None);
    };
    let mut settings = settings
        .with_metric(metric(options)?)
        .with_black(options.bool(BLACK)?);
    if let Some(cutoff) = options.integer(ALPHA_CUTOFF, u8::MAX.into())? {
        settings = settings.with_alpha_cutoff(cutoff as u8);
    }
    if let Some(most) = options.integer("threshold", u8::MAX.into())? {
        settings = settings.with_threshold(most as u8);
    }
    if let Some(effort) = options.choice("escalation", EFFORTS)? {
        settings = settings.with_escalation(effort);
    }
    Ok(Some(settings))
}

/// Encodes `image` as `settings` say.
pub(super) fn encode(settings: Settings, image: &Image) -> Result<EncodedBlocks, JsValue> {
    let mut blocks = image.blocks(settings.format())?;
    let done = Encoder::new(settings)
        .encode(image.pixels(), &mut blocks)
        .map_err(js::thrown)?;
    let encoded = Object::new();
    js::set(&encoded, "blocks", Uint8Array::from(blocks.as_slice()));
    js::set(&encoded, "report", report(&done));
    Ok(encoded.unchecked_into())
}

/// `report` as a `Bc1Report` object.
fn report(report: &Report) -> Object {
    let o = Object::new();
    js::set(&o, "error", report.error() as f64);
    js::set(&o, "worst", report.worst() as f64);
    js::set(&o, "psnr", report.psnr());
    js::set(&o, "pixels", report.pixels() as f64);
    js::set(&o, "transparent", report.transparent() as f64);
    js::set(&o, "blocks", report.blocks() as f64);
    let modes = Object::new();
    js::set(&modes, "four", report.blocks_of(Mode::Four) as f64);
    js::set(&modes, "three", report.blocks_of(Mode::Three) as f64);
    js::set(&o, "modes", modes);
    // Left out where it was not asked for, and so told from a count of 0.
    if let Some(over) = report.over() {
        js::set(&o, "over", over as f64);
    }
    o
}
