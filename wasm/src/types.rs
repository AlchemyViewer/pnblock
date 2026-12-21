//! The TypeScript types of what the bindings take and return, and the Rust
//! types that stand for them.
//!
//! The typed arrays they return say that an `ArrayBuffer` is behind them,
//! never a `SharedArrayBuffer`, as `ImageData` and `fetch` ask of what they
//! are given. That takes TypeScript 5.7 or later.

use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
/**
 * A block format, by the name WebGPU has for it, so that one string serves
 * `decodeBlocks` and `GPUDevice.createTexture`.
 *
 * `"bc1-rgb-unorm"` and its `-srgb` form, BC1 without alpha, are this
 * package's own: WebGPU lacks them. They differ from `"bc1-rgba-unorm"`
 * only in blocks of three colours and black, whose black is opaque here and
 * transparent there.
 *
 * An `-srgb` format decodes as its linear one does, to the values as
 * stored. The sRGB curve is left to whoever reads the pixels.
 */
export type BlockFormat =
  | "bc1-rgb-unorm" | "bc1-rgb-unorm-srgb"
  | "bc1-rgba-unorm" | "bc1-rgba-unorm-srgb"
  | "bc2-rgba-unorm" | "bc2-rgba-unorm-srgb"
  | "bc3-rgba-unorm" | "bc3-rgba-unorm-srgb"
  | "bc4-r-unorm" | "bc4-r-snorm"
  | "bc5-rg-unorm" | "bc5-rg-snorm"
  | "bc6h-rgb-ufloat" | "bc6h-rgb-float"
  | "bc7-rgba-unorm" | "bc7-rgba-unorm-srgb";

/**
 * How decoded pixels are laid out: the channels in order, then the bits of
 * each, with `f` for floats. Each block format decodes to these:
 *
 * - BC1, BC2, BC3 and BC7: `"rgba8"`, `"bgra8"`;
 * - BC4: `"r8"`, `"r16"`, `"r32f"`, and where unsigned `"rgba8"` and
 *   `"bgra8"`, as red with alpha 255;
 * - BC5: `"rg8"`, `"rg16"`, `"rg32f"`, and where unsigned `"rgba8"` and
 *   `"bgra8"`, as red and green with alpha 255;
 * - BC6H: `"rgba16f"`, `"rgba32f"`, with alpha 1.
 */
export type BlockPixelFormat =
  | "r8" | "rg8" | "rgba8" | "bgra8"
  | "r16" | "rg16"
  | "rgba16f" | "rgba32f" | "r32f" | "rg32f";

/**
 * Whose rounding BC1 to BC5 decode by: their specifications leave it to the
 * decoder. `"exact"` rounds each exact value once, and the others give what
 * that vendor's GPUs give, bit for bit. BC6H and BC7 decode the same under
 * each, except that a BC7 block in the reserved mode has an alpha of 255
 * under `"apple"` and of 0 under the others.
 */
export type BlockProfile = "exact" | "amd" | "intel" | "nvidia" | "apple";

/** How to decode blocks. */
export interface BlockDecodeOptions {
  /**
   * The pixels to decode to. The default is `"rgba8"` for BC1, BC2, BC3 and
   * BC7, `"r8"` for BC4, `"rg8"` for BC5 and `"rgba16f"` for BC6H. BC4 and
   * BC5 hold more than 8 bits a channel, which `"r16"` and `"rg16"` keep.
   */
  pixelFormat?: BlockPixelFormat;
  /** Whose rounding BC1 to BC5 decode by. Default `"exact"`. */
  profile?: BlockProfile;
  /** Give the image's last row first, as OpenGL has it. Default `false`. */
  flipRows?: boolean;
}

/** What every decoded image has, whatever its pixels. */
export interface DecodedBlocksSize {
  /** The width in pixels. */
  width: number;
  /** The height in pixels. */
  height: number;
  /** Channels a pixel: 1 to 4. */
  channels: number;
}

/** Decoded pixels of 8 bits a channel, which `ImageData` takes as `"rgba8"`. */
export interface DecodedBlocks8 extends DecodedBlocksSize {
  pixelFormat: "rgba8" | "bgra8";
  data: Uint8ClampedArray<ArrayBuffer>;
}

/** Decoded BC4 or BC5 of 8 bits a channel. */
export interface DecodedChannels8 extends DecodedBlocksSize {
  pixelFormat: "r8" | "rg8";
  /**
   * An `Int8Array` for a signed format, from -127 to 127 for -1 to 1, and a
   * `Uint8ClampedArray` for an unsigned one.
   */
  data: Uint8ClampedArray<ArrayBuffer> | Int8Array<ArrayBuffer>;
}

/** Decoded BC4 or BC5 of 16 bits a channel. */
export interface DecodedChannels16 extends DecodedBlocksSize {
  pixelFormat: "r16" | "rg16";
  /**
   * An `Int16Array` for a signed format, from -32767 to 32767 for -1 to 1,
   * and a `Uint16Array` for an unsigned one.
   */
  data: Uint16Array<ArrayBuffer> | Int16Array<ArrayBuffer>;
}

/** Decoded BC6H, as half floats. */
export interface DecodedHalfFloats extends DecodedBlocksSize {
  pixelFormat: "rgba16f";
  /**
   * The half floats' bits, as WebGPU's `"rgba16float"` and WebGL's
   * `HALF_FLOAT` take them. `new Float16Array(data.buffer)` reads them as
   * numbers, where the engine has it.
   */
  data: Uint16Array<ArrayBuffer>;
}

/** Pixels decoded to floats. */
export interface DecodedFloats extends DecodedBlocksSize {
  pixelFormat: "rgba32f" | "r32f" | "rg32f";
  data: Float32Array<ArrayBuffer>;
}

/**
 * A decoded image. Its pixels are in `data`, channels in the order
 * `pixelFormat` gives, in rows from the top with no padding. Checking
 * `pixelFormat` tells TypeScript which array `data` is.
 */
export type DecodedBlocks =
  | DecodedBlocks8 | DecodedChannels8 | DecodedChannels16
  | DecodedHalfFloats | DecodedFloats;

/** What a `PnblockError`'s `code` says was wrong. */
export type PnblockErrorCode =
  /** The blocks are not as long as the image's, which `blocksLength` gives. */
  | "badBlocksSize"
  /** The stride is less than a row of pixels. */
  | "badStride"
  /** The pixels are shorter than the image. */
  | "badPixelsSize"
  /** The blocks do not decode to the pixel format. */
  | "badPixelFormat"
  /** The row of blocks above is neither empty nor one row of the image's. */
  | "badAboveSize"
  /** The image is larger than the module can address, or has room for. */
  | "tooLarge"
  /**
   * The package was built without what the options ask for: `rdo` needs
   * the `unstable-rdo` feature.
   */
  | "unsupported"
  /** None of these: a later version of pnblock's own. */
  | "other";

/**
 * The `Error` thrown where an image's sizes or formats do not go together.
 * An argument or an option that is wrong by itself throws a `TypeError` or
 * a `RangeError` instead.
 */
export interface PnblockError extends Error {
  name: "PnblockError";
  code: PnblockErrorCode;
}
"#;

#[cfg(feature = "encode")]
#[wasm_bindgen(typescript_custom_section)]
const ENCODE_TYPES: &str = r#"
/**
 * How much work an encode does for its quality, the least first. Each takes
 * longer than the one before.
 *
 * - `"fastest"`: for textures as they load.
 * - `"faster"`: a little slower and a little better.
 * - `"fast"`: for blocks written once and read many times, as in a cache.
 * - `"default"`: for tools, where an image is encoded once for everyone.
 */
export type Bc7Effort = "fastest" | "faster" | "fast" | "default";

/**
 * What an encode counts as error.
 *
 * - `"uniform"`: squared error, every channel alike, for data such as
 *   normal maps and masks.
 * - `"perceptual"`: squared error weighted as colour is seen, for colour
 *   textures.
 * - Four weights, integers from 0 to 65535: squared error, with red, green,
 *   blue and alpha counted by each. Only their ratios matter. Weights that
 *   add up to 255 or less are encoded faster, and `rdo` needs them to.
 */
export type Bc7Metric =
  | "uniform" | "perceptual"
  | readonly [red: number, green: number, blue: number, alpha: number];

/**
 * How `rdo` trades error for size: `"standard"` for any texture but a
 * normal map, and `"normalMap"`, which keeps more of a normal map's angles.
 */
export type Bc7Rdo = "standard" | "normalMap";

/** The pixels an encode reads, a byte a channel. `"rgb8"` is opaque. */
export type Bc7PixelFormat = "rgba8" | "bgra8" | "rgb8";

/** How to encode BC7: a `Bc7Encoder`'s options. */
export interface Bc7Options {
  /** How much work to do for the quality. Default `"default"`. */
  effort?: Bc7Effort;
  /** What to count as error. Default `"uniform"`. */
  metric?: Bc7Metric;
  /**
   * Choose the blocks again for their size once a general compressor, such
   * as Zstandard or gzip, has packed them: for blocks kept in a compressed
   * cache. Blocks that go straight to the GPU gain nothing from it. Not
   * done by default.
   *
   * RDO is still being tuned, and needs a package built with the
   * `unstable-rdo` feature: without it, an encode given `rdo` throws a
   * `PnblockError` of code `"unsupported"`. The blocks it writes may change
   * in any release.
   */
  rdo?: Bc7Rdo;
  /**
   * Count the blocks where any channel of any pixel decodes further than
   * this from what it was, 0 to 255, in the report's `over`. Not counted by
   * default.
   */
  threshold?: number;
  /**
   * Encode the blocks over `threshold` again at this effort, and keep each
   * new block that has less error. Without `threshold` it changes nothing.
   */
  escalation?: Bc7Effort;
  /**
   * Hold a pixel whose alpha is 0 to `threshold` in alpha alone, for images
   * drawn so that its colour never shows. Default `false`.
   */
  ignoreClearColor?: boolean;
  /**
   * Count the pixels whose alpha is 0, 255 and between, in the report's
   * `alpha`. Default `false`.
   */
  alphaCounts?: boolean;
  /**
   * Decode every alpha of 0 or 255 to exactly that, whatever it costs the
   * rest of the block: for alpha testing, and for premultiplied edges.
   * Default `false`.
   */
  exactExtremes?: boolean;
}

/** How the pixels of one encode are laid out. */
export interface Bc7ImageOptions {
  /** The channels of a pixel. Default `"rgba8"`. */
  pixelFormat?: Bc7PixelFormat;
  /**
   * The bytes from one row to the next, such as a WebGPU buffer's
   * `bytesPerRow`. Default: a row of pixels, with no padding.
   */
  stride?: number;
  /**
   * Encode the last row first, as a texture read back from WebGL has it.
   * Default `false`.
   */
  flipRows?: boolean;
  /**
   * Where the pixels are a band of rows of a larger image, the last row of
   * blocks of the band above. With `rdo`, bands encoded from the top, each
   * given the row above it, make the whole image's blocks; without it they
   * do so either way. Every band but the last is a multiple of 4 rows.
   */
  above?: Uint8Array;
}

/** Options of `encodeBc7`, which takes a `Bc7Encoder`'s and an image's. */
export type Bc7EncodeOptions = Bc7Options & Bc7ImageOptions;

/** An image's pixels by their alpha. */
export interface Bc7AlphaCounts {
  /** The pixels whose alpha is 0. */
  clear: number;
  /** The pixels whose alpha is 255. */
  opaque: number;
  /** The pixels whose alpha is between. */
  partial: number;
}

/**
 * What an encode did.
 *
 * Errors are in the metric's own unit. Those of different metrics, or of
 * `"perceptual"` at different efforts, do not compare.
 */
export interface Bc7Report {
  /** The squared error of the blocks as they decode, summed. */
  error: number;
  /** The same of the block with the most. */
  worst: number;
  /** The pixels encoded, which `error` is over. */
  pixels: number;
  /** The blocks encoded. */
  blocks: number;
  /** The blocks in each of BC7's eight modes. */
  modes: number[];
  /** With `threshold`, the blocks that decode further than it. */
  over?: number;
  /** With `alphaCounts`, the pixels by their alpha. */
  alpha?: Bc7AlphaCounts;
  /** With `rdo`, the blocks that it changed. */
  rewritten?: number;
}

/** BC7 blocks, and what making them did. */
export interface EncodedBc7 {
  /** The blocks, 16 bytes each, in rows from the top. */
  blocks: Uint8Array<ArrayBuffer>;
  report: Bc7Report;
}
"#;

#[wasm_bindgen]
extern "C" {
    /// The name of a block format.
    #[wasm_bindgen(typescript_type = "BlockFormat")]
    pub type BlockFormat;

    /// The bytes of an image's blocks.
    #[wasm_bindgen(typescript_type = "Uint8Array | Uint8ClampedArray")]
    pub type BlockBytes;

    /// A `BlockDecodeOptions` object, or `undefined`.
    #[wasm_bindgen(typescript_type = "BlockDecodeOptions")]
    pub type BlockDecodeOptions;

    /// A `DecodedBlocks` object.
    #[wasm_bindgen(typescript_type = "DecodedBlocks")]
    pub type DecodedBlocks;
}

#[cfg(feature = "encode")]
#[wasm_bindgen]
extern "C" {
    /// The bytes of an image's pixels.
    #[wasm_bindgen(typescript_type = "Uint8Array | Uint8ClampedArray")]
    pub type PixelBytes;

    /// A `Bc7Options` object, or `undefined`.
    #[wasm_bindgen(typescript_type = "Bc7Options")]
    pub type Bc7Options;

    /// A `Bc7ImageOptions` object, or `undefined`.
    #[wasm_bindgen(typescript_type = "Bc7ImageOptions")]
    pub type Bc7ImageOptions;

    /// A `Bc7EncodeOptions` object, or `undefined`.
    #[wasm_bindgen(typescript_type = "Bc7EncodeOptions")]
    pub type Bc7EncodeOptions;

    /// An `EncodedBc7` object.
    #[wasm_bindgen(typescript_type = "EncodedBc7")]
    pub type EncodedBc7;
}
