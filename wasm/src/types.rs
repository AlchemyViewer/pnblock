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
  /**
   * The pixels are shorter than the image. `encodeBlocks` also refuses
   * longer ones, where no `stride` is given.
   */
  | "badPixelsSize"
  /**
   * The blocks do not decode to the pixel format, or are not encoded from
   * it, or from the typed array given.
   */
  | "badPixelFormat"
  /** The row of blocks above is neither empty nor one row of the image's. */
  | "badAboveSize"
  /** The image is larger than the module can address, or has room for. */
  | "tooLarge"
  /**
   * The block format does not take an option it was given, or its pixels
   * lack the `channel` asked for.
   */
  | "badOption"
  /**
   * The package was built without what the options ask for: `rdo` needs the
   * `unstable-rdo` feature.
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
export type BlockEffort = "fastest" | "faster" | "fast" | "default";

/** How much work a BC7 encode does: any `BlockEffort`. */
export type Bc7Effort = BlockEffort;

/**
 * What an encode of colours counts as error.
 *
 * - `"uniform"`: squared error, every channel alike, for data such as
 *   normal maps and masks.
 * - `"perceptual"`: squared error weighted as colour is seen, for colour
 *   textures.
 * - Four weights, integers from 0 to 65535: squared error, with red, green,
 *   blue and alpha counted by each. Only their ratios matter. BC7 encodes
 *   weights that add up to 255 or less faster, and its `rdo` needs them to.
 *   BC1 does not look at alpha's. BC2 and BC3 code alpha apart from the
 *   colours, so its weight changes no fit of theirs, and counts in the error
 *   alone.
 */
export type BlockMetric =
  | "uniform" | "perceptual"
  | readonly [red: number, green: number, blue: number, alpha: number];

/** What a BC7 encode counts as error: any `BlockMetric`. */
export type Bc7Metric = BlockMetric;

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
   * new block that is within the threshold, or has less error. Without
   * `threshold` it changes nothing.
   */
  escalation?: Bc7Effort;
  /**
   * Hold a pixel whose alpha is 0 to `threshold` in alpha alone, for images
   * drawn so that its colour never shows. Default `false`.
   *
   * Its colour still counts in the fit, and in the error. BC2 and BC3 have
   * an option of this name that leaves it out of the fit too.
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
 * `"perceptual"` at different efforts, do not compare, but `psnr` does.
 */
export interface Bc7Report {
  /** The squared error of the blocks as they decode, summed. */
  error: number;
  /** The same of the block with the most. */
  worst: number;
  /**
   * The peak signal-to-noise ratio in decibels, of the four channels
   * together, each counted as the metric counts it: higher is closer. An
   * opaque image's alpha counts too, unless its weight is 0. `Infinity`
   * where every pixel is exact, which JSON writes as `null`.
   */
  psnr: number;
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

/** The options that BC1 takes with alpha and without. */
export interface Bc1EncodeOptions {
  /** How much work to do for the quality. Default `"default"`. */
  effort?: BlockEffort;
  /** What to count as error. Default `"uniform"`. */
  metric?: BlockMetric;
  /**
   * Count the blocks where red, green or blue of any pixel decodes further
   * than this from what it was, 0 to 255, in the report's `over`. A pixel
   * that became transparent is not looked at, nor a channel of weight 0. Not
   * counted by default.
   */
  threshold?: number;
  /**
   * Encode the blocks over `threshold` again at this effort, and keep each
   * new block that has less error. Without `threshold` it changes nothing.
   */
  escalation?: BlockEffort;
  /** The channels of a pixel. Default `"rgba8"`. */
  pixelFormat?: "rgba8" | "bgra8" | "rgb8";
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
}

/**
 * How to encode `"bc1-rgb-unorm"` and its `-srgb` form: BC1 without alpha,
 * which does not look at the pixels' own.
 */
export interface Bc1RgbEncodeOptions extends Bc1EncodeOptions {
  /**
   * Let dark pixels take the black that a block of three colours has, which
   * leaves the three to its brighter pixels. It helps where blocks mix black
   * with other colours, as in text, outlines and the dark background of an
   * atlas. Most images take a few percent longer, and one that is dark all
   * over up to seven times as long at `"fastest"`. Default `false`.
   *
   * Use it only where nothing reads the texture's alpha: a texture of
   * `"bc1-rgba-unorm"`, the only BC1 that WebGPU has, gives that black an
   * alpha of 0.
   */
  black?: boolean;
}

/**
 * How to encode `"bc1-rgba-unorm"` and its `-srgb` form: BC1 with alpha,
 * whose pixels are either opaque or transparent. A transparent pixel is
 * black, as the format has no room for its colour.
 */
export interface Bc1RgbaEncodeOptions extends Bc1EncodeOptions {
  /**
   * Make each pixel whose alpha is under this transparent, and every other
   * opaque: 0 to 255, such as 255 times a glTF material's `alphaCutoff`,
   * rounded up. With 0 none is transparent. Default 128.
   */
  alphaCutoff?: number;
}

/** How closely BC1 blocks match their pixels. */
export interface Bc1Report {
  /**
   * The squared error of red, green and blue as the blocks decode, summed
   * over every pixel but the transparent ones, in the metric's own unit.
   * Errors of different metrics do not compare, but `psnr` does.
   */
  error: number;
  /** The same of the block with the most. */
  worst: number;
  /**
   * The peak signal-to-noise ratio in decibels, with each channel counted
   * as the metric counts it: higher is closer. `Infinity` where every pixel
   * is exact, which JSON writes as `null`.
   */
  psnr: number;
  /** The pixels encoded. */
  pixels: number;
  /** Those that became transparent: 0 for BC1 without alpha. */
  transparent: number;
  /** The blocks encoded. */
  blocks: number;
  /** The blocks in each of the format's two modes. */
  modes: {
    /** Those of four colours: two endpoints, and two colours between them. */
    four: number;
    /**
     * Those of three colours, two endpoints and the one halfway, and black.
     * With alpha the black is transparent, and every block with a
     * transparent pixel is one of these.
     */
    three: number;
  };
  /** With `threshold`, the blocks that decode further than it. */
  over?: number;
}

/** BC1 blocks, and how closely they match the pixels. */
export interface EncodedBc1 {
  /** The blocks, 8 bytes each, in rows from the top. */
  blocks: Uint8Array<ArrayBuffer>;
  report: Bc1Report;
}

/**
 * How to encode `"bc2-rgba-unorm"` and its `-srgb` form: colours, and an
 * alpha of 16 steps. Each pixel's alpha becomes the nearest of them, at
 * every effort. The format is for programs that need it.
 */
export interface Bc2EncodeOptions {
  /** How much work to do for the quality. Default `"default"`. */
  effort?: BlockEffort;
  /** What to count as error. Default `"uniform"`. */
  metric?: BlockMetric;
  /**
   * Count the blocks where any channel of any pixel decodes further than
   * this from what it was, 0 to 255, in the report's `over`. A channel of
   * weight 0 is not looked at. BC2's alpha is up to 8 off by itself, at
   * every effort. Not counted by default.
   */
  threshold?: number;
  /**
   * Encode the blocks over `threshold` again at this effort, and keep each
   * new block that has less error. Without `threshold` it changes nothing.
   */
  escalation?: BlockEffort;
  /**
   * Leave out the colour of every pixel whose alpha is 0: out of the fit, of
   * `threshold` and of the report's errors. The colours that show come out
   * closer, and a clear pixel decodes to one of its block's colours. It suits
   * images whose clear pixels hold colours that mean nothing. Don't use it
   * where colours are premultiplied by alpha, as a clear pixel must stay
   * black there. Default `false`.
   *
   * BC7's option of this name affects its `threshold` alone.
   */
  ignoreClearColor?: boolean;
  /** The channels of a pixel. `"rgb8"` is opaque. Default `"rgba8"`. */
  pixelFormat?: "rgba8" | "bgra8" | "rgb8";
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
}

/**
 * How to encode `"bc3-rgba-unorm"` and its `-srgb` form: colours, and a
 * smooth alpha. BC7 takes as many bytes and comes out closer, so BC3 is for
 * where BC7 can't be used.
 */
export interface Bc3EncodeOptions extends Bc2EncodeOptions {
  /**
   * Decode every alpha of 0 or 255 to exactly that: for alpha testing, and
   * for premultiplied edges. Other alphas in the same blocks may be a little
   * further off. Default `false`.
   */
  exactExtremes?: boolean;
}

/** How closely BC2 blocks match their pixels. */
export interface Bc2Report {
  /**
   * The squared error of every channel as the blocks decode, alpha too,
   * summed over every pixel, in the metric's own unit. Errors of different
   * metrics do not compare, but `psnr` does.
   */
  error: number;
  /** The same of the block with the most. */
  worst: number;
  /**
   * The peak signal-to-noise ratio in decibels, with each channel counted
   * as the metric counts it: higher is closer. `Infinity` where every pixel
   * is exact, which JSON writes as `null`.
   */
  psnr: number;
  /** The pixels encoded. */
  pixels: number;
  /** The blocks encoded. */
  blocks: number;
  /** With `threshold`, the blocks that decode further than it. */
  over?: number;
}

/** How closely BC3 blocks match their pixels. */
export interface Bc3Report extends Bc2Report {
  /** The blocks whose alpha is in each of the two modes it has, BC4's. */
  alphaModes: {
    /** Those with six alphas between their two endpoints. */
    eight: number;
    /** Those with four alphas between their endpoints, and 0 and 255. */
    six: number;
  };
}

/** BC2 blocks, and how closely they match the pixels. */
export interface EncodedBc2 {
  /** The blocks, 16 bytes each, in rows from the top. */
  blocks: Uint8Array<ArrayBuffer>;
  report: Bc2Report;
}

/** BC3 blocks, and how closely they match the pixels. */
export interface EncodedBc3 {
  /** The blocks, 16 bytes each, in rows from the top. */
  blocks: Uint8Array<ArrayBuffer>;
  report: Bc3Report;
}

/** The options that BC4 and BC5 share. */
export interface ChannelsEncodeOptions {
  /** How much work to do for the quality. Default `"default"`. */
  effort?: BlockEffort;
  /**
   * Decode every value at the least or the greatest the format has, 0 or 1,
   * or -1 or 1 where it is signed, to exactly that: for masks and cut-outs,
   * where "not quite 0" shows. Other values in the same blocks may be a
   * little further off. Default `false`.
   */
  exactExtremes?: boolean;
  /**
   * The bytes from one row to the next, such as a WebGPU buffer's
   * `bytesPerRow`. It counts bytes for 16-bit pixels too. Default: a row of
   * pixels, with no padding.
   */
  stride?: number;
  /**
   * Encode the last row first, as a texture read back from WebGL has it.
   * Default `false`.
   */
  flipRows?: boolean;
}

/** How to encode `"bc4-r-unorm"`. */
export interface Bc4EncodeOptions extends ChannelsEncodeOptions {
  /**
   * How the pixels are laid out. The default is `"rgba8"` for bytes, and
   * `"r16"` for a `Uint16Array`.
   */
  pixelFormat?: "rgba8" | "bgra8" | "rgb8" | "r8" | "r16";
  /**
   * The channel to encode, for pixels with colours. The alpha of `"rgb8"`
   * pixels is 255. Default `"red"`.
   */
  channel?: "red" | "green" | "blue" | "alpha";
}

/** How to encode `"bc4-r-snorm"`. */
export interface Bc4SnormEncodeOptions extends ChannelsEncodeOptions {
  /** `"r8"` for an `Int8Array`, and `"r16"` for an `Int16Array`: the default. */
  pixelFormat?: "r8" | "r16";
}

/** How to encode `"bc5-rg-unorm"`. */
export interface Bc5EncodeOptions extends ChannelsEncodeOptions {
  /**
   * How the pixels are laid out. Red and green are encoded, whatever other
   * channels there are. The default is `"rgba8"` for bytes, and `"rg16"`
   * for a `Uint16Array`.
   */
  pixelFormat?: "rgba8" | "bgra8" | "rgb8" | "rg8" | "rg16";
}

/** How to encode `"bc5-rg-snorm"`. */
export interface Bc5SnormEncodeOptions extends ChannelsEncodeOptions {
  /** `"rg8"` for an `Int8Array`, and `"rg16"` for an `Int16Array`: the default. */
  pixelFormat?: "rg8" | "rg16";
}

/** How closely BC4 or BC5 blocks match their pixels. */
export interface ChannelsReport {
  /**
   * The squared error of every value, summed, in the pixels' own units:
   * steps of 1/255 for bytes, and of 1/65535 for 16 bits, or of 1/127 and
   * 1/32767 where they are signed. It is measured before a decode rounds.
   */
  error: number;
  /** The same of the block with the most. */
  worst: number;
  /**
   * The peak signal-to-noise ratio in decibels: higher is closer. At 48,
   * bytes are off by about one step. `Infinity` where every value is exact,
   * which JSON writes as `null`.
   */
  psnr: number;
  /** The pixels encoded. */
  pixels: number;
  /** The blocks encoded. */
  blocks: number;
  /**
   * The blocks in each of the format's two modes. BC5 codes its two
   * channels apart, so it counts each half of a block, and the two add up
   * to twice `blocks`.
   */
  modes: {
    /** Those with six values between their two endpoints. */
    eight: number;
    /**
     * Those with four values between their endpoints, and the least and the
     * greatest value the format has.
     */
    six: number;
  };
}

/** BC4 or BC5 blocks, and how closely they match the pixels. */
export interface EncodedChannels {
  /** The blocks, 8 bytes each for BC4 and 16 for BC5, in rows from the top. */
  blocks: Uint8Array<ArrayBuffer>;
  report: ChannelsReport;
}

/**
 * A `Float16Array`, by a name of this package's own: the `lib` that a program
 * is compiled with may have none for it.
 */
export interface HalfFloatArray extends ArrayBufferView {
  readonly length: number;
  readonly [Symbol.toStringTag]: "Float16Array";
}

/**
 * How to encode `"bc6h-rgb-ufloat"` or `"bc6h-rgb-float"`: the red, green
 * and blue of an HDR image, as half floats. Alpha is not looked at, as BC6H
 * has none.
 *
 * What a half float can't hold is changed first: NaN becomes 0, and infinity
 * or anything past 65504 becomes 65504, or -65504 below 0. The unsigned
 * format, `"bc6h-rgb-ufloat"`, makes 0 of anything below 0.
 */
export interface Bc6hEncodeOptions {
  /** How much work to do for the quality. Default `"default"`. */
  effort?: BlockEffort;
  /**
   * Half or single floats, four to a pixel: `"rgba16f"` for a
   * `Float16Array`, or a `Uint16Array` of half floats' bits, and `"rgba32f"`
   * for a `Float32Array`: the default.
   */
  pixelFormat?: "rgba16f" | "rgba32f";
  /**
   * The bytes from one row to the next, such as a WebGPU buffer's
   * `bytesPerRow`. It counts bytes for floats too. Default: a row of pixels,
   * with no padding.
   */
  stride?: number;
  /**
   * Encode the last row first, as a texture read back from WebGL has it.
   * Default `false`.
   */
  flipRows?: boolean;
}

/** How closely BC6H blocks match their pixels. */
export interface Bc6hReport {
  /**
   * The squared error of every red, green and blue, summed, in steps of a
   * half float: from one half float to the next is one step. A step is about
   * a thousandth of a value, so an error counts by how large it is beside
   * the value it is in.
   */
  error: number;
  /** The same of the block with the most. */
  worst: number;
  /**
   * The peak signal-to-noise ratio in decibels: higher is closer. Its peak
   * is 65535 steps, which no real image reaches, so it compares only with
   * others like it. `Infinity` where every value is exact, which JSON writes
   * as `null`.
   */
  psnr: number;
  /** The pixels encoded. */
  pixels: number;
  /** The blocks encoded. */
  blocks: number;
}

/** BC6H blocks, and how closely they match the pixels. */
export interface EncodedBc6h {
  /** The blocks, 16 bytes each, in rows from the top. */
  blocks: Uint8Array<ArrayBuffer>;
  report: Bc6hReport;
}

/**
 * What `encodeBlocks` takes and returns for each block format: the typed
 * arrays that its pixels come in, its options, and what an encode gives.
 */
export interface BlockEncodes {
  "bc1-rgb-unorm": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc1RgbEncodeOptions;
    encoded: EncodedBc1;
  };
  "bc1-rgb-unorm-srgb": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc1RgbEncodeOptions;
    encoded: EncodedBc1;
  };
  "bc1-rgba-unorm": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc1RgbaEncodeOptions;
    encoded: EncodedBc1;
  };
  "bc1-rgba-unorm-srgb": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc1RgbaEncodeOptions;
    encoded: EncodedBc1;
  };
  "bc2-rgba-unorm": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc2EncodeOptions;
    encoded: EncodedBc2;
  };
  "bc2-rgba-unorm-srgb": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc2EncodeOptions;
    encoded: EncodedBc2;
  };
  "bc3-rgba-unorm": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc3EncodeOptions;
    encoded: EncodedBc3;
  };
  "bc3-rgba-unorm-srgb": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc3EncodeOptions;
    encoded: EncodedBc3;
  };
  "bc4-r-unorm": {
    pixels: Uint8Array | Uint8ClampedArray | Uint16Array;
    options: Bc4EncodeOptions;
    encoded: EncodedChannels;
  };
  "bc4-r-snorm": {
    pixels: Int8Array | Int16Array;
    options: Bc4SnormEncodeOptions;
    encoded: EncodedChannels;
  };
  "bc5-rg-unorm": {
    pixels: Uint8Array | Uint8ClampedArray | Uint16Array;
    options: Bc5EncodeOptions;
    encoded: EncodedChannels;
  };
  "bc5-rg-snorm": {
    pixels: Int8Array | Int16Array;
    options: Bc5SnormEncodeOptions;
    encoded: EncodedChannels;
  };
  "bc6h-rgb-ufloat": {
    pixels: Uint16Array | HalfFloatArray | Float32Array;
    options: Bc6hEncodeOptions;
    encoded: EncodedBc6h;
  };
  "bc6h-rgb-float": {
    pixels: Uint16Array | HalfFloatArray | Float32Array;
    options: Bc6hEncodeOptions;
    encoded: EncodedBc6h;
  };
  "bc7-rgba-unorm": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc7EncodeOptions;
    encoded: EncodedBc7;
  };
  "bc7-rgba-unorm-srgb": {
    pixels: Uint8Array | Uint8ClampedArray;
    options: Bc7EncodeOptions;
    encoded: EncodedBc7;
  };
}

/** A block format that `encodeBlocks` encodes to: any `BlockFormat`. */
export type BlockEncodeFormat = keyof BlockEncodes;

/**
 * Encodes `pixels`, a `width` by `height` image, into blocks of `format`: a
 * block for every 4 pixels across and 4 down, both rounded up, in rows from
 * the top.
 *
 * Bytes are read as RGBA, as `ImageData` holds them, unless
 * `options.pixelFormat` says otherwise. BC4 encodes red, or the channel
 * that `options.channel` names, and BC5 red and green. BC6H encodes half or
 * single floats, four to a pixel. Values are encoded as they are, so an
 * `-srgb` format gives the blocks of its linear one.
 *
 * `pixels` is exactly as long as the image, with no padding between rows,
 * or is laid out as `options.stride` says. The same pixels and options make
 * the same blocks on every machine, with one version of the package, and
 * the blocks of the native library.
 *
 * Throws a `PnblockError` where the image's sizes or formats do not go
 * together, whose `code` says why, and a `TypeError` or a `RangeError` for
 * an argument or an option of the wrong type or out of range.
 */
export function encodeBlocks<F extends BlockEncodeFormat>(
  format: F,
  pixels: BlockEncodes[F]["pixels"],
  width: number,
  height: number,
  options?: BlockEncodes[F]["options"] | null,
): BlockEncodes[F]["encoded"];
"#;

#[wasm_bindgen]
extern "C" {
    /// The name of a block format.
    #[wasm_bindgen(typescript_type = "BlockFormat")]
    pub type BlockFormat;

    /// An argument that must be a number.
    #[wasm_bindgen(typescript_type = "number")]
    pub type JsNumber;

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
    /// The name of a block format, to encode to.
    #[wasm_bindgen(typescript_type = "BlockEncodeFormat")]
    pub type BlockEncodeFormat;

    /// An image's pixels, for any block format.
    #[wasm_bindgen(typescript_type = "BlockEncodes[BlockEncodeFormat][\"pixels\"]")]
    pub type BlockPixels;

    /// The options of an encode to any block format, or `undefined`.
    #[wasm_bindgen(typescript_type = "BlockEncodes[BlockEncodeFormat][\"options\"]")]
    pub type BlockEncodeOptions;

    /// What the block format's entry in `BlockEncodes` has as `encoded`.
    #[wasm_bindgen(typescript_type = "BlockEncodes[BlockEncodeFormat][\"encoded\"]")]
    pub type EncodedBlocks;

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
