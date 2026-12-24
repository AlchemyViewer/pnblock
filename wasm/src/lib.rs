//! JavaScript bindings of pnblock, built for WebAssembly with
//! wasm-bindgen: decoders for BC1 to BC7, and encoders for each of them but
//! BC6H.
//!
//! `cargo xtask wasm` builds them into a JavaScript package, and the README
//! says how to use it. The crate is not for Rust programs, which use
//! `pnblock` itself.
//!
//! The `encode` feature, on by default, binds the encoders. Without it the
//! module decodes alone: the package's `decode` module is built so. pnblock
//! is then built without its encoders too, unless another crate in the same
//! build turns on its `encode` feature.
//!
//! No name the crate exports to JavaScript, types included, may be one of
//! pnj2k's package's (`decode`, `Encoder`, `version`, `PixelFormat`).
//! wasm-bindgen refuses to build one module of two crates that export the
//! same name, and an application may want one module of both.

mod decode;
#[cfg(feature = "encode")]
mod encode;
mod format;
mod js;
mod types;

use wasm_bindgen::prelude::*;

pub use decode::decode_blocks;
#[cfg(feature = "encode")]
pub use encode::{Bc7Encoder, encode_bc7, encode_blocks};
pub use format::{block_format_from_dxgi, block_format_from_vk, blocks_length};
#[cfg(feature = "encode")]
pub use types::{
    Bc7EncodeOptions, Bc7ImageOptions, Bc7Options, BlockEncodeFormat, BlockEncodeOptions,
    BlockPixels, EncodedBc7, EncodedBlocks, PixelBytes,
};
pub use types::{BlockBytes, BlockDecodeOptions, BlockFormat, DecodedBlocks};

/// The version of pnblock this module was built from.
///
/// The same pixels and options make the same blocks with the same version,
/// and a later one may make other, better blocks. So a cache of encoded
/// blocks holds it in its keys.
#[wasm_bindgen(js_name = pnblockVersion)]
#[must_use]
pub fn pnblock_version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(message: &str);
}

/// Sends a panic's message to the console before the module traps, where
/// it would otherwise be lost: a call that panics throws a
/// `WebAssembly.RuntimeError` alone. A module that has trapped may hold
/// broken state, and is best loaded again.
#[wasm_bindgen(start, skip_typescript)]
fn pnblock_start() {
    std::panic::set_hook(Box::new(|info| console_error(&format!("pnblock: {info}"))));
}
