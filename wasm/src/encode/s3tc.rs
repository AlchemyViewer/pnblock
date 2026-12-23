//! Pixels to BC1, BC2 and BC3 blocks.

use js_sys::{Object, Uint8Array};
use pnblock::s3tc::{Encoder, Mode, Report, Settings};
use pnblock::{Format, rgtc};
use wasm_bindgen::prelude::*;

use super::{EFFORTS, Image, metric};
use crate::js::{self, Options};
use crate::types::EncodedBlocks;

/// The keys of the options that the three share.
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

/// The key that `Bc2EncodeOptions` adds, and `Bc3EncodeOptions` has from it:
/// a transparent pixel of BC1 has no colour. BC7's option of the name
/// affects its threshold alone.
pub(super) const CLEAR_COLOR: &str = "ignoreClearColor";

/// The key that `Bc3EncodeOptions` adds: the extremes of the others' alpha
/// are always exact.
pub(super) const EXACT_EXTREMES: &str = "exactExtremes";

/// The settings that `options` ask for, to encode to `to`; none where that
/// is not BC1, BC2 or BC3.
pub(super) fn settings(to: Format, options: &Options) -> Result<Option<Settings>, JsValue> {
    let effort = options.choice("effort", EFFORTS)?.unwrap_or_default();
    let Some(settings) = Settings::for_format(to, effort) else {
        return Ok(None);
    };
    let mut settings = settings
        .with_metric(metric(options)?)
        .with_black(options.bool(BLACK)?)
        .with_clear_color_ignored(options.bool(CLEAR_COLOR)?)
        .with_exact_extremes(options.bool(EXACT_EXTREMES)?);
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
    js::set(&encoded, "report", report(settings.format(), &done));
    Ok(encoded.unchecked_into())
}

/// The `report` of an encode to `format` as a `Bc1Report`, a `Bc2Report` or
/// a `Bc3Report` object.
fn report(format: Format, report: &Report) -> Object {
    let bc1 = matches!(format, Format::Bc1Rgb | Format::Bc1Rgba);
    let o = Object::new();
    js::set(&o, "error", report.error() as f64);
    js::set(&o, "worst", report.worst() as f64);
    js::set(&o, "psnr", report.psnr());
    js::set(&o, "pixels", report.pixels() as f64);
    js::set(&o, "blocks", report.blocks() as f64);
    // Of the others no pixel is made transparent, and every block has four
    // colours.
    if bc1 {
        js::set(&o, "transparent", report.transparent() as f64);
        let modes = Object::new();
        js::set(&modes, "four", report.blocks_of(Mode::Four) as f64);
        js::set(&modes, "three", report.blocks_of(Mode::Three) as f64);
        js::set(&o, "modes", modes);
    }
    if format == Format::Bc3 {
        let modes = Object::new();
        let of = |mode| report.alpha_blocks_of(mode) as f64;
        js::set(&modes, "eight", of(rgtc::Mode::Eight));
        js::set(&modes, "six", of(rgtc::Mode::Six));
        js::set(&o, "alphaModes", modes);
    }
    // Left out where it was not asked for, and so told from a count of 0.
    if let Some(over) = report.over() {
        js::set(&o, "over", over as f64);
    }
    o
}
