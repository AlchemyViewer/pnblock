//! Pixels to BC4 and BC5 blocks.

use js_sys::{Object, Uint8Array};
use pnblock::rgtc::{Channel, Encoder, Mode, Report, Settings};
use pnblock::{Format, PixelFormat};
use wasm_bindgen::prelude::*;

use super::{EFFORTS, Image, name};
use crate::js::{self, Options};
use crate::types::EncodedBlocks;

/// The keys of the options that BC4 and BC5 share, signed or not.
pub(super) const KEYS: [&str; 5] = [
    "effort",
    "exactExtremes",
    "pixelFormat",
    "stride",
    "flipRows",
];

/// The key that `Bc4EncodeOptions` adds: signed pixels have no colours to
/// choose from, and BC5 always holds red and green.
pub(super) const CHANNEL: &str = "channel";

/// The names of `Bc4EncodeOptions`' channels.
const CHANNELS: &[(&str, Channel)] = &[
    ("red", Channel::Red),
    ("green", Channel::Green),
    ("blue", Channel::Blue),
    ("alpha", Channel::Alpha),
];

/// The settings that `options` ask for, to encode `from` to `to`; none where
/// `to` is not BC4 or BC5.
pub(super) fn settings(
    to: Format,
    from: PixelFormat,
    options: &Options,
) -> Result<Option<Settings>, JsValue> {
    let effort = options.choice("effort", EFFORTS)?.unwrap_or_default();
    let Some(settings) = Settings::for_format(to, effort) else {
        return Ok(None);
    };
    let channel = options.choice(CHANNEL, CHANNELS)?.unwrap_or_default();
    // The encoder would read the one channel there is.
    if channel != Channel::Red && from.channels() == 1 {
        return Err(js::error(
            "badOption",
            &format!(
                "{} must be \"red\" for {} pixels, which have no other channel",
                js::name(CHANNEL),
                name(from)
            ),
        ));
    }
    let settings = settings
        .with_channel(channel)
        .with_exact_extremes(options.bool("exactExtremes")?);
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

/// `report` as a `ChannelsReport` object.
fn report(report: &Report) -> Object {
    let o = Object::new();
    js::set(&o, "error", report.error());
    js::set(&o, "worst", report.worst());
    js::set(&o, "psnr", report.psnr());
    js::set(&o, "pixels", report.pixels() as f64);
    js::set(&o, "blocks", report.blocks() as f64);
    let modes = Object::new();
    js::set(&modes, "eight", report.blocks_of(Mode::Eight) as f64);
    js::set(&modes, "six", report.blocks_of(Mode::Six) as f64);
    js::set(&o, "modes", modes);
    o
}
