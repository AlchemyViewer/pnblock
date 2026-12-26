// What the package refuses, and what it throws for each.

import assert from "node:assert/strict";
import { test } from "node:test";

import { RDO, load } from "./common.mjs";

const pnblock = await load("pnblock");
const {
  Bc7Encoder,
  blockFormatFromDxgi,
  blockFormatFromVk,
  blocksLength,
  decodeBlocks,
  encodeBc7,
  encodeBlocks,
} = pnblock;

const BC1 = "bc1-rgba-unorm";
const BC2 = "bc2-rgba-unorm";
const BC3 = "bc3-rgba-unorm";
const BC6H = "bc6h-rgb-ufloat";
const BC7 = "bc7-rgba-unorm";
const block = new Uint8Array(16);
const pixels = new Uint8Array(4 * 4 * 4);

/** Checks that `call` throws a `PnblockError` of `code`. */
function refuses(code, message, call) {
  assert.throws(call, (error) => {
    assert.ok(error instanceof Error);
    assert.equal(error.name, "PnblockError");
    assert.equal(error.code, code);
    assert.match(error.message, message);
    return true;
  });
}

/** Checks that `call` throws an error of `type`, whose message matches. */
function throws(type, message, call) {
  assert.throws(call, (error) => {
    assert.equal(error.constructor, type, error);
    assert.match(error.message, message);
    return true;
  });
}

test("blocks of the wrong length", () => {
  const message = /^an image of 4 by 4 takes 16 bytes of blocks, not \d+$/;
  for (const length of [0, 15, 17, 32]) {
    const blocks = new Uint8Array(length);
    refuses("badBlocksSize", message, () => decodeBlocks(BC7, blocks, 4, 4));
  }
  refuses("badBlocksSize", /takes 32/, () => decodeBlocks(BC7, block, 5, 4));
  refuses("badBlocksSize", /takes 0/, () => decodeBlocks(BC7, block, 0, 4));
});

test("pixels a block format does not decode to", () => {
  const half = new Uint8Array(8);
  for (const [format, blocks, pixelFormat, message] of [
    [BC7, block, "r8", /^bc7-rgba-unorm blocks do not decode to r8 pixels, but to rgba8, bgra8$/],
    ["bc7-rgba-unorm-srgb", block, "rgba16f", /^bc7-rgba-unorm-srgb blocks/],
    ["bc4-r-snorm", half, "rgba8", /but to r8, r16, r32f$/],
    ["bc4-r-unorm", half, "rg8", /rg8/],
    ["bc5-rg-snorm", block, "bgra8", /but to rg8, rg16, rg32f$/],
    ["bc6h-rgb-ufloat", block, "rgba8", /but to rgba16f, rgba32f$/],
  ]) {
    const decode = () => decodeBlocks(format, blocks, 4, 4, { pixelFormat });
    refuses("badPixelFormat", message, decode);
  }
});

test("options that a block format does not take", () => {
  const every = {
    effort: "fast",
    metric: "uniform",
    rdo: "standard",
    threshold: 8,
    escalation: "default",
    ignoreClearColor: false,
    alphaCounts: true,
    exactExtremes: false,
    pixelFormat: undefined,
    stride: undefined,
    flipRows: false,
    above: new Uint8Array(0),
    channel: "red",
    alphaCutoff: 128,
    black: false,
  };
  const colors = [
    "effort",
    "metric",
    "threshold",
    "escalation",
    "pixelFormat",
    "stride",
    "flipRows",
  ];
  const channels = ["effort", "exactExtremes", "pixelFormat", "stride", "flipRows"];
  const floats = ["effort", "pixelFormat", "stride", "flipRows"];
  const others = ["channel", "alphaCutoff", "black"];
  const bc7 = Object.keys(every).filter((key) => !others.includes(key));
  for (const [format, given, known] of [
    ["bc1-rgb-unorm", pixels, [...colors, "black"]],
    ["bc1-rgb-unorm-srgb", pixels, [...colors, "black"]],
    ["bc1-rgba-unorm", pixels, [...colors, "alphaCutoff"]],
    ["bc1-rgba-unorm-srgb", pixels, [...colors, "alphaCutoff"]],
    ["bc2-rgba-unorm", pixels, [...colors, "ignoreClearColor"]],
    ["bc2-rgba-unorm-srgb", pixels, [...colors, "ignoreClearColor"]],
    ["bc3-rgba-unorm", pixels, [...colors, "ignoreClearColor", "exactExtremes"]],
    ["bc3-rgba-unorm-srgb", pixels, [...colors, "ignoreClearColor", "exactExtremes"]],
    ["bc4-r-unorm", pixels, [...channels, "channel"]],
    ["bc4-r-snorm", new Int8Array(16), channels],
    ["bc5-rg-unorm", pixels, channels],
    ["bc5-rg-snorm", new Int8Array(32), channels],
    ["bc6h-rgb-ufloat", new Uint16Array(64), floats],
    ["bc6h-rgb-float", new Float32Array(64), floats],
    ["bc7-rgba-unorm", pixels, bc7],
    ["bc7-rgba-unorm-srgb", pixels, bc7],
  ]) {
    const encode = (options) => encodeBlocks(format, given, 4, 4, options);
    for (const [key, value] of Object.entries(every)) {
      if (known.includes(key)) {
        if (key !== "rdo" || RDO) encode({ [key]: value });
        continue;
      }
      const message = new RegExp(
        `^${format} blocks are encoded without options.${key}: they take ${known.join(", ")}$`,
      );
      refuses("badOption", message, () => encode({ [key]: value }));
      // As good as not given.
      encode({ [key]: undefined });
      encode({ [key]: null });
    }
    throws(TypeError, /^options has no "format": it takes effort, metric, .*, black$/, () =>
      encode({ format }),
    );
  }
});

test("a channel that the pixels do not have", () => {
  for (const [array, pixelFormat] of [
    [new Uint8Array(16), "r8"],
    [new Uint16Array(16), "r16"],
  ]) {
    const encode = (channel) =>
      encodeBlocks("bc4-r-unorm", array, 4, 4, { pixelFormat, channel });
    encode("red");
    for (const channel of ["green", "blue", "alpha"]) {
      const message = `^options.channel must be "red" for ${pixelFormat} pixels`;
      refuses("badOption", new RegExp(message), () => encode(channel));
    }
  }
});

test("pixels a block format is not encoded from", () => {
  const bytes = new Uint8Array(64);
  const clamped = new Uint8ClampedArray(64);
  const signed = new Int8Array(64);
  const words = new Uint16Array(64);
  const signedWords = new Int16Array(64);
  const floats = new Float32Array(64);
  const refusesFrom = (format, array, pixelFormat, message) =>
    refuses("badPixelFormat", new RegExp(message), () =>
      encodeBlocks(format, array, 4, 4, { pixelFormat }),
    );

  // The typed array is of the wrong sign, too wide or too narrow, or of
  // floats or none.
  const [one, two] = ["bc4-r-unorm", "bc5-rg-unorm"];
  const [signedOne, signedTwo] = ["bc4-r-snorm", "bc5-rg-snorm"];
  const signedFloats = "bc6h-rgb-float";
  const arrays = {
    [one]: "a Uint8Array, a Uint8ClampedArray or a Uint16Array",
    [two]: "a Uint8Array, a Uint8ClampedArray or a Uint16Array",
    [signedOne]: "an Int8Array or an Int16Array",
    [signedTwo]: "an Int8Array or an Int16Array",
    [BC1]: "a Uint8Array or a Uint8ClampedArray",
    [BC2]: "a Uint8Array or a Uint8ClampedArray",
    [BC3]: "a Uint8Array or a Uint8ClampedArray",
    [BC6H]: "a Uint16Array, a Float16Array or a Float32Array",
    [signedFloats]: "a Uint16Array, a Float16Array or a Float32Array",
    [BC7]: "a Uint8Array or a Uint8ClampedArray",
  };
  for (const [format, array, pixelFormat, found] of [
    [one, signed, undefined, "an Int8Array"],
    [two, signedWords, "rg16", "an Int16Array"],
    [signedOne, bytes, "r8", "a Uint8Array"],
    [signedTwo, clamped, undefined, "a Uint8ClampedArray"],
    [signedTwo, words, undefined, "a Uint16Array"],
    [BC1, words, undefined, "a Uint16Array"],
    [BC1, signed, undefined, "an Int8Array"],
    [BC2, signed, "rgba8", "an Int8Array"],
    [BC3, words, undefined, "a Uint16Array"],
    [BC7, words, undefined, "a Uint16Array"],
    [BC7, signed, "rgba8", "an Int8Array"],
    [one, floats, undefined, "a Float32Array"],
    [signedTwo, floats, "rg16", "a Float32Array"],
    [BC1, floats, "rgba32f", "a Float32Array"],
    [BC7, floats, undefined, "a Float32Array"],
    [BC6H, bytes, undefined, "a Uint8Array"],
    [BC6H, clamped, "rgba8", "a Uint8ClampedArray"],
    [BC6H, signedWords, "rgba16f", "an Int16Array"],
    [signedFloats, signed, undefined, "an Int8Array"],
    [signedFloats, signedWords, undefined, "an Int16Array"],
    ...(typeof Float16Array === "undefined"
      ? []
      : [one, signedTwo, BC3, BC7].map((format) => [
          format,
          new Float16Array(64),
          undefined,
          "a Float16Array",
        ])),
  ]) {
    const message = `^${format} blocks are encoded from ${arrays[format]}, not from ${found}$`;
    refusesFrom(format, array, pixelFormat, message);
  }

  // The format has other channels.
  for (const [format, array, pixelFormat, known] of [
    [one, bytes, "rg8", "rgba8, bgra8, rgb8, r8, r16"],
    [two, bytes, "r8", "rgba8, bgra8, rgb8, rg8, rg16"],
    [signedOne, signed, "rgba8", "r8, r16"],
    [signedTwo, signed, "bgra8", "rg8, rg16"],
    [BC1, bytes, "rg8", "rgba8, bgra8, rgb8"],
    [BC2, bytes, "r8", "rgba8, bgra8, rgb8"],
    [BC3, bytes, "rg8", "rgba8, bgra8, rgb8"],
    [BC7, bytes, "r8", "rgba8, bgra8, rgb8"],
    [one, words, "rgba16f", "rgba8, bgra8, rgb8, r8, r16"],
    [BC7, bytes, "rgba32f", "rgba8, bgra8, rgb8"],
    [BC6H, words, "rg16", "rgba16f, rgba32f"],
    [signedFloats, floats, "rgba8", "rgba16f, rgba32f"],
  ]) {
    const message = `^${format} blocks are not encoded from ${pixelFormat} pixels, but from ${known}$`;
    refusesFrom(format, array, pixelFormat, message);
  }

  // The array holds values of another size.
  for (const [format, array, pixelFormat, holds] of [
    [one, bytes, "r16", "a Uint16Array, not from a Uint8Array"],
    [one, clamped, "r16", "a Uint16Array, not from a Uint8ClampedArray"],
    [one, words, "r8", "a Uint8Array, not from a Uint16Array"],
    [two, words, "rgba8", "a Uint8Array, not from a Uint16Array"],
    [signedOne, signed, "r16", "an Int16Array, not from an Int8Array"],
    [signedTwo, signedWords, "rg8", "an Int8Array, not from an Int16Array"],
    [BC6H, words, "rgba32f", "a Float32Array, not from a Uint16Array"],
    [signedFloats, floats, "rgba16f", "a Uint16Array or a Float16Array, not from a Float32Array"],
  ]) {
    refusesFrom(format, array, pixelFormat, `^${pixelFormat} pixels are read from ${holds}$`);
  }
});

test("pixels to encode that are not the image's length", () => {
  for (const [format, array, needed] of [
    ["bc4-r-unorm", new Uint8Array(16), "64 bytes of rgba8 pixels, not 16"],
    ["bc4-r-unorm", new Uint8Array(65), "64 bytes of rgba8 pixels, not 65"],
    ["bc4-r-unorm", new Uint16Array(15), "32 bytes of r16 pixels, not 30"],
    ["bc5-rg-unorm", new Uint16Array(64), "64 bytes of rg16 pixels, not 128"],
    ["bc5-rg-snorm", new Int8Array(16), "32 bytes of rg8 pixels, not 16"],
    [BC1, new Uint8Array(60), "64 bytes of rgba8 pixels, not 60"],
    [BC2, new Uint8Array(48), "64 bytes of rgba8 pixels, not 48"],
    [BC3, new Uint8Array(65), "64 bytes of rgba8 pixels, not 65"],
    [BC6H, new Uint16Array(48), "128 bytes of rgba16f pixels, not 96"],
    [BC6H, new Uint16Array(65), "128 bytes of rgba16f pixels, not 130"],
    [BC6H, new Float32Array(48), "256 bytes of rgba32f pixels, not 192"],
    [BC7, new Uint8Array(63), "64 bytes of rgba8 pixels, not 63"],
    [BC7, new Uint8Array(80), "64 bytes of rgba8 pixels, not 80"],
  ]) {
    const message = new RegExp(`^an image of 4 by 4 takes ${needed}$`);
    refuses("badPixelsSize", message, () => encodeBlocks(format, array, 4, 4));
  }
  // Colours said to be of one channel.
  refuses("badPixelsSize", /takes 16 bytes of r8 pixels, not 64$/, () =>
    encodeBlocks("bc4-r-unorm", pixels, 4, 4, { pixelFormat: "r8" }),
  );
  // With a stride, the pixels may run on past the last row.
  const words = new Uint16Array(4 * 6);
  encodeBlocks("bc4-r-unorm", words, 4, 4, { stride: 12 });
  refuses("badPixelsSize", /takes 50 bytes of r16 pixels, not 48$/, () =>
    encodeBlocks("bc4-r-unorm", words, 4, 4, { stride: 14 }),
  );
  refuses("badStride", /^a stride of 7 bytes is less than a row of 4 pixels, which takes 8$/, () =>
    encodeBlocks("bc4-r-unorm", words, 4, 4, { stride: 7 }),
  );
  const floats = new Float32Array(16 * 5);
  encodeBlocks(BC6H, floats, 4, 4, { stride: 80 });
  refuses("badStride", /^a stride of 63 bytes is less than a row of 4 pixels, which takes 64$/, () =>
    encodeBlocks(BC6H, floats, 4, 4, { stride: 63 }),
  );
  refuses("badAboveSize", /takes 16 bytes/, () =>
    encodeBlocks(BC7, pixels, 4, 4, { above: new Uint8Array(8) }),
  );
});

test("images the module cannot address", () => {
  const most = 2 ** 32 - 1;
  const message = /^an image of 4294967295 by 4294967295 is more than/;
  refuses("tooLarge", message, () => blocksLength(BC7, most, most));
  refuses("tooLarge", message, () => decodeBlocks(BC7, block, most, most));
  refuses("tooLarge", message, () => encodeBc7(pixels, most, most));
  refuses("tooLarge", message, () => encodeBlocks("bc4-r-unorm", pixels, most, most));
  refuses("tooLarge", message, () => encodeBlocks(BC6H, new Float32Array(4), most, most));
});

test("pixels too short, and a stride too small", () => {
  const encoder = new Bc7Encoder();
  for (const encode of [
    (...args) => encodeBc7(...args),
    (...args) => encoder.encode(...args),
  ]) {
    const short = pixels.subarray(1);
    refuses("badPixelsSize", /^the pixels take 64 bytes, and 63 were given$/, () =>
      encode(short, 4, 4),
    );
    refuses("badPixelsSize", /take 76 bytes/, () => encode(pixels, 4, 4, { stride: 20 }));
    refuses("badPixelsSize", /take 80 bytes/, () => encode(pixels, 5, 4));
    refuses(
      "badStride",
      /^a stride of 15 bytes is less than a row of 4 pixels, which takes 16$/,
      () => encode(pixels, 4, 4, { stride: 15 }),
    );
    refuses("badStride", /takes 12/, () =>
      encode(pixels, 4, 4, { stride: 11, pixelFormat: "rgb8" }),
    );
  }
});

test("a row of blocks above that is not a row of the image's", () => {
  for (const length of [1, 15, 32]) {
    const above = new Uint8Array(length);
    refuses("badAboveSize", /takes 16 bytes/, () => encodeBc7(pixels, 4, 4, { above }));
  }
  encodeBc7(pixels, 4, 4, { above: new Uint8Array(0) });
  encodeBc7(pixels, 4, 4, { above: block });
});

test("a block format the package does not have", () => {
  for (const call of [
    (format) => decodeBlocks(format, block, 4, 4),
    (format) => blocksLength(format, 4, 4),
    (format) => encodeBlocks(format, pixels, 4, 4),
  ]) {
    throws(RangeError, /^format is "bc7", not one of bc1-rgb-unorm, /, () => call("bc7"));
    throws(RangeError, /^format is ""/, () => call(""));
    throws(RangeError, /^format is "BC7-RGBA-UNORM"/, () => call("BC7-RGBA-UNORM"));
    throws(RangeError, /^format is "bc4-r-unorm-srgb"/, () => call("bc4-r-unorm-srgb"));
    throws(TypeError, /^format must be a string$/, () => call(98));
    throws(TypeError, /^format must be a string$/, () => call(undefined));
    throws(TypeError, /^format must be a string$/, () => call(null));
  }
});

test("bytes that are not in an array of bytes", () => {
  const { buffer } = block;
  for (const wrong of [undefined, null, buffer, [...block], "0000", new DataView(buffer)]) {
    const message = (name) => new RegExp(`^${name} must be a Uint8Array or a Uint8Clamped`);
    throws(TypeError, message("blocks"), () => decodeBlocks(BC7, wrong, 4, 4));
    throws(TypeError, message("pixels"), () => encodeBc7(wrong, 4, 4));
    throws(TypeError, message("pixels"), () => new Bc7Encoder().encode(wrong, 4, 4));
    if (wrong !== undefined && wrong !== null) {
      throws(TypeError, message("options.above"), () =>
        encodeBc7(pixels, 4, 4, { above: wrong }),
      );
    }
  }
  throws(TypeError, /^blocks/, () => decodeBlocks(BC7, new Uint16Array(8), 4, 4));
  throws(TypeError, /^pixels/, () => encodeBc7(new Uint16Array(64), 4, 4));
  for (const wrong of [
    undefined,
    null,
    buffer,
    [...block],
    "0000",
    new DataView(buffer),
    new Uint32Array(16),
    new Float64Array(16),
  ]) {
    for (const format of [BC1, BC3, "bc4-r-unorm", "bc5-rg-snorm", BC6H, BC7]) {
      throws(TypeError, /^pixels must be a Uint8Array, .*, a Float16Array or a Float32Array$/, () =>
        encodeBlocks(format, wrong, 4, 4),
      );
    }
  }
});

test("sizes that are not whole numbers of pixels", () => {
  for (const wrong of [-1, 1.5, NaN, Infinity, 2 ** 32]) {
    for (const [name, size] of [["width", [wrong, 4]], ["height", [4, wrong]]]) {
      const message = new RegExp(`^${name} is .*, not an integer from 0 to 4294967295$`);
      throws(RangeError, message, () => blocksLength(BC7, ...size));
      throws(RangeError, message, () => decodeBlocks(BC7, block, ...size));
      throws(RangeError, message, () => encodeBc7(pixels, ...size));
      throws(RangeError, message, () => encodeBlocks("bc4-r-unorm", pixels, ...size));
    }
  }
});

test("sizes that are not numbers", () => {
  // JavaScript would make a number of most of these.
  for (const wrong of [undefined, null, "4", true, [4], {}, 4n]) {
    for (const [name, size] of [["width", [wrong, 4]], ["height", [4, wrong]]]) {
      const message = new RegExp(`^${name} must be a number$`);
      throws(TypeError, message, () => blocksLength(BC7, ...size));
      throws(TypeError, message, () => decodeBlocks(BC7, block, ...size));
      throws(TypeError, message, () => encodeBc7(pixels, ...size));
      throws(TypeError, message, () => encodeBlocks("bc4-r-unorm", pixels, ...size));
      throws(TypeError, message, () => new Bc7Encoder().encode(pixels, ...size));
    }
  }
});

test("weights that count nothing", () => {
  const message = /^options\.metric: weights of 0 on every channel/;
  const nothing = { metric: [0, 0, 0, 0] };
  throws(RangeError, message, () => encodeBc7(pixels, 4, 4, nothing));
  throws(RangeError, message, () => encodeBlocks(BC1, pixels, 4, 4, nothing));
  throws(RangeError, message, () => encodeBlocks(BC3, pixels, 4, 4, nothing));
  const encoder = new Bc7Encoder(nothing);
  throws(RangeError, message, () => encoder.encode(pixels, 4, 4));
  // BC1 has no alpha for a weight to count, and BC3 has.
  const alpha = { metric: [0, 0, 0, 1] };
  throws(RangeError, message, () => encodeBlocks(BC1, pixels, 4, 4, alpha));
  assert.equal(encodeBlocks(BC3, pixels, 4, 4, alpha).blocks.length, 16);
});

test("container codes that are not codes", () => {
  for (const from of [blockFormatFromVk, blockFormatFromDxgi]) {
    for (const wrong of [undefined, null, "98", true]) {
      throws(TypeError, /^code must be a number$/, () => from(wrong));
    }
    for (const wrong of [-1, 0.5, NaN, 2 ** 32]) {
      throws(RangeError, /^code is .*, not an integer/, () => from(wrong));
    }
  }
});

// Each call that takes options.
const decode = (options) => decodeBlocks(BC7, block, 4, 4, options);
const encodeOnce = (options) => encodeBc7(pixels, 4, 4, options);
const construct = (options) => new Bc7Encoder(options);
const encodeKept = (options) => new Bc7Encoder().encode(pixels, 4, 4, options);
const encodeColors = (options) => encodeBlocks("bc1-rgb-unorm", pixels, 4, 4, options);
const encodeCutOut = (options) => encodeBlocks(BC1, pixels, 4, 4, options);
const encodeStepped = (options) => encodeBlocks(BC2, pixels, 4, 4, options);
const encodeSmooth = (options) => encodeBlocks(BC3, pixels, 4, 4, options);
const encodeOne = (options) => encodeBlocks("bc4-r-unorm", pixels, 4, 4, options);
const encodeTwo = (options) => encodeBlocks("bc5-rg-unorm", pixels, 4, 4, options);
const encodeFloats = (options) => encodeBlocks(BC6H, new Float32Array(64), 4, 4, options);
const encodeAny = (options) => encodeBlocks(BC7, pixels, 4, 4, options);

test("options the package does not have", () => {
  throws(TypeError, /^options has no "format": it takes pixelFormat, profile, flipRows$/, () =>
    decode({ format: "rgba8" }),
  );
  for (const call of [
    decode,
    encodeOnce,
    construct,
    encodeKept,
    encodeColors,
    encodeCutOut,
    encodeStepped,
    encodeSmooth,
    encodeOne,
    encodeTwo,
    encodeFloats,
    encodeAny,
  ]) {
    throws(TypeError, /^options has no "flipRow"/, () => call({ flipRow: true }));
    // Refused whatever its value.
    throws(TypeError, /^options has no "x"/, () => call({ x: undefined }));
  }
  // An encoder's options and an image's are each refused in the other's
  // place.
  throws(TypeError, /^options has no "stride"/, () => construct({ stride: 16 }));
  throws(TypeError, /^options has no "effort"/, () => encodeKept({ effort: "fast" }));
});

test("rdo in a package built without it", { skip: RDO }, () => {
  const message = /^options.rdo needs a package built with the unstable-rdo feature$/;
  for (const rdo of ["standard", "normalMap", "none", 1]) {
    refuses("unsupported", message, () => construct({ rdo }));
    refuses("unsupported", message, () => encodeBc7(pixels, 4, 4, { rdo }));
    refuses("unsupported", message, () => encodeAny({ rdo }));
  }
});

test("options that are not an object", () => {
  for (const call of [
    decode,
    encodeOnce,
    construct,
    encodeKept,
    encodeColors,
    encodeStepped,
    encodeSmooth,
    encodeOne,
    encodeTwo,
    encodeFloats,
  ]) {
    for (const wrong of ["fast", 1, true, [], () => {}]) {
      throws(TypeError, /^options must be an object$/, () => call(wrong));
    }
    call(undefined);
    call(null);
    call({});
  }
});

test("options of the wrong type", () => {
  for (const [call, key] of [
    [decode, "flipRows"],
    [encodeOnce, "flipRows"],
    [encodeColors, "black"],
    [encodeCutOut, "flipRows"],
    [encodeStepped, "ignoreClearColor"],
    [encodeSmooth, "ignoreClearColor"],
    [encodeSmooth, "exactExtremes"],
    [encodeOne, "flipRows"],
    [encodeTwo, "exactExtremes"],
    [encodeFloats, "flipRows"],
    [construct, "ignoreClearColor"],
    [construct, "alphaCounts"],
    [construct, "exactExtremes"],
  ]) {
    const message = new RegExp(`^options.${key} must be a boolean$`);
    for (const wrong of [0, "true", {}]) {
      throws(TypeError, message, () => call({ [key]: wrong }));
    }
  }
  for (const [call, key] of [
    [decode, "pixelFormat"],
    [decode, "profile"],
    [encodeOnce, "pixelFormat"],
    [encodeColors, "effort"],
    [encodeCutOut, "escalation"],
    [encodeStepped, "effort"],
    [encodeSmooth, "escalation"],
    [encodeOne, "pixelFormat"],
    [encodeOne, "channel"],
    [encodeTwo, "effort"],
    [encodeFloats, "effort"],
    [encodeFloats, "pixelFormat"],
    [construct, "effort"],
    [construct, "escalation"],
    ...(RDO ? [[construct, "rdo"]] : []),
  ]) {
    const message = new RegExp(`^options.${key} must be a string$`);
    throws(TypeError, message, () => call({ [key]: 1 }));
  }
  for (const call of [construct, encodeColors, encodeStepped, encodeSmooth]) {
    throws(TypeError, /^options.metric must be a string or an array of 4 weights$/, () =>
      call({ metric: 1 }),
    );
    throws(TypeError, /^options.metric\[2\] must be a number$/, () =>
      call({ metric: [1, 1, "1", 1] }),
    );
    throws(TypeError, /^options.threshold must be a number$/, () => call({ threshold: "8" }));
  }
  throws(TypeError, /^options.alphaCutoff must be a number$/, () =>
    encodeCutOut({ alphaCutoff: "128" }),
  );
  throws(TypeError, /^options.stride must be a number$/, () => encodeKept({ stride: "16" }));
  throws(TypeError, /^options.stride must be a number$/, () => encodeOne({ stride: "16" }));
  throws(TypeError, /^options.stride must be a number$/, () => encodeFloats({ stride: "64" }));
});

test("options out of their range", () => {
  for (const [call, key, wrong, message] of [
    [decode, "pixelFormat", "rgb8", /"rgb8", not one of r8, rg8, rgba8/],
    [decode, "profile", "arm", /"arm", not one of exact, amd, intel, nvidia, apple$/],
    [encodeOnce, "pixelFormat", "r8", /"r8", not one of rgba8, bgra8, rgb8$/],
    [encodeOne, "pixelFormat", "r32f", /"r32f", not one of rgba8, .*, rg16, rgba16f, rgba32f$/],
    [encodeColors, "metric", [1, 1, 1], /holds 3 weights/],
    [encodeColors, "metric", "weights", /not one of uniform, perceptual$/],
    [encodeColors, "threshold", 256, /is 256, not an integer from 0 to 255$/],
    [encodeColors, "escalation", "reference", /not one of fastest, faster, fast, default$/],
    [encodeCutOut, "alphaCutoff", 256, /is 256, not an integer from 0 to 255$/],
    [encodeCutOut, "alphaCutoff", 0.5, /is 0.5/],
    [encodeStepped, "metric", [1, 1, 1, 65536], /\[3\] is 65536, not an integer/],
    [encodeStepped, "threshold", 256, /is 256, not an integer from 0 to 255$/],
    [encodeSmooth, "effort", "reference", /not one of fastest, faster, fast, default$/],
    [encodeSmooth, "threshold", -1, /is -1/],
    [encodeOne, "channel", "r", /"r", not one of red, green, blue, alpha$/],
    [encodeOne, "effort", "reference", /not one of fastest, faster, fast, default$/],
    [encodeTwo, "stride", 16.5, /is 16.5/],
    [encodeFloats, "effort", "reference", /not one of fastest, faster, fast, default$/],
    [encodeFloats, "pixelFormat", "rgb16f", /"rgb16f", not one of rgba8, .*, rgba32f$/],
    [encodeFloats, "stride", -64, /is -64/],
    [construct, "effort", "reference", /not one of fastest, faster, fast, default$/],
    [construct, "escalation", "best", /not one of fastest, faster, fast, default$/],
    ...(RDO ? [[construct, "rdo", "none", /not one of standard, normalMap$/]] : []),
    [construct, "metric", "weights", /not one of uniform, perceptual$/],
    [construct, "metric", [1, 1, 1], /holds 3 weights/],
    [construct, "metric", [1, 1, 1, 65536], /\[3\] is 65536, not an integer from 0 to 65535$/],
    [construct, "metric", [0.5, 1, 1, 1], /\[0\] is 0.5/],
    [construct, "threshold", 256, /is 256, not an integer from 0 to 255$/],
    [construct, "threshold", -1, /is -1/],
    [encodeKept, "stride", -16, /is -16/],
    [encodeKept, "stride", 16.5, /is 16.5/],
  ]) {
    throws(RangeError, message, () => call({ [key]: wrong }));
  }
});

test("a getter's own error is passed on, and leaves the encoder working", () => {
  const encoder = new Bc7Encoder();
  const options = {
    get stride() {
      throw new SyntaxError("the caller's");
    },
  };
  throws(SyntaxError, /^the caller's$/, () => encoder.encode(pixels, 4, 4, options));
  assert.equal(encoder.encode(pixels, 4, 4).blocks.length, 16);
});

/** An array of `Type` whose buffer was transferred, as `postMessage` does. */
function transferred(Type) {
  const array = new Type(64);
  structuredClone(array.buffer, { transfer: [array.buffer] });
  return array;
}

test("pixels transferred away are refused, and leave the encoder working", () => {
  const encoder = new Bc7Encoder();
  for (const Type of [Uint8Array, Uint8ClampedArray]) {
    const gone = transferred(Type);
    refuses("badPixelsSize", / and 0 were given$/, () => encoder.encode(gone, 4, 4));
    // An image of no pixels takes none, and reads none.
    assert.equal(encoder.encode(gone, 0, 0).blocks.length, 0);
    assert.equal(encoder.encode(pixels, 4, 4).blocks.length, 16);
    refuses("badPixelsSize", /, not 0$/, () => encodeBlocks(BC1, gone, 4, 4));
    refuses("badBlocksSize", /, not 0$/, () => decodeBlocks(BC7, gone, 4, 4));
  }
  const wide = transferred(Uint16Array);
  refuses("badPixelsSize", /, not 0$/, () => encodeBlocks("bc4-r-unorm", wide, 4, 4));
  refuses("badPixelsSize", /, not 0$/, () => encodeBlocks(BC6H, wide, 4, 4));
  const floats = transferred(Float32Array);
  refuses("badPixelsSize", /, not 0$/, () => encodeBlocks(BC6H, floats, 4, 4));
  encoder.free();
});

test("an encoder that has been freed throws, and harms no other", () => {
  const [freed, other] = [new Bc7Encoder(), new Bc7Encoder()];
  freed.free();
  assert.throws(() => freed.encode(pixels, 4, 4));
  assert.throws(() => freed.free());
  assert.equal(other.encode(pixels, 4, 4).blocks.length, 16);
  other.free();
});

test("a proxy's own errors are passed on, and leave the encoder working", () => {
  const encoder = new Bc7Encoder();
  const trapped = new Proxy({}, {
    ownKeys() {
      throw new SyntaxError("the caller's");
    },
  });
  throws(SyntaxError, /^the caller's$/, () => encoder.encode(pixels, 4, 4, trapped));
  const { proxy, revoke } = Proxy.revocable({}, {});
  revoke();
  throws(TypeError, /revoked/, () => encoder.encode(pixels, 4, 4, proxy));
  assert.equal(encoder.encode(pixels, 4, 4).blocks.length, 16);
  encoder.free();
});

test("sizes of an array's own making are refused, and leave the encoder working", () => {
  const encoder = new Bc7Encoder();
  const thrower = {
    valueOf() {
      throw new SyntaxError("the caller's");
    },
  };
  for (const key of ["byteLength", "byteOffset"]) {
    const odd = new Uint8Array(64);
    Object.defineProperty(odd, key, { value: thrower });
    throws(TypeError, /own size must be a number$/, () => encoder.encode(odd, 4, 4));
    const own = new Uint8Array(64);
    Object.defineProperty(own, key, {
      get() {
        throw new SyntaxError("the caller's");
      },
    });
    throws(SyntaxError, /^the caller's$/, () => encoder.encode(own, 4, 4));
  }
  // A width is never made a number.
  throws(TypeError, /^width must be a number$/, () => encoder.encode(pixels, thrower, 4));
  assert.equal(encoder.encode(pixels, 4, 4).blocks.length, 16);
  encoder.free();
});

test("a buffer of an array's own making is refused, and leaves the encoder working", () => {
  const encoder = new Bc7Encoder();
  // What isn't a buffer makes an array of a length of its own.
  for (const value of [{}, null, 16, 65, "text", new Array(63), new Uint8Array(65)]) {
    const odd = new Uint8Array(64);
    Object.defineProperty(odd, "buffer", { value });
    throws(TypeError, /own buffer must hold its bytes$/, () => encoder.encode(odd, 4, 4));
    throws(TypeError, /own buffer must hold its bytes$/, () => encodeBlocks(BC1, odd, 4, 4));
    const blocks = new Uint8Array(16);
    Object.defineProperty(blocks, "buffer", { value: {} });
    throws(TypeError, /own buffer must hold its bytes$/, () => decodeBlocks(BC7, blocks, 4, 4));
  }
  const own = new Uint8Array(64);
  Object.defineProperty(own, "buffer", {
    get() {
      throw new SyntaxError("the caller's");
    },
  });
  throws(SyntaxError, /^the caller's$/, () => encoder.encode(own, 4, 4));
  // A buffer too short for the sizes the array gives.
  const short = new Uint8Array(64);
  Object.defineProperty(short, "buffer", { value: new ArrayBuffer(16) });
  assert.throws(() => encoder.encode(short, 4, 4), RangeError);
  assert.equal(encoder.encode(pixels, 4, 4).blocks.length, 16);
  encoder.free();
});

test("a result JavaScript has no room for is refused, and nothing is kept", () => {
  const encoder = new Bc7Encoder();
  const [width, height] = [512, 512];
  const large = new Uint8Array(4 * width * height);
  const floats = new Uint16Array(4 * width * height);
  const blocks = encoder.encode(large, width, height).blocks;
  const Bytes = globalThis.Uint8Array;
  // What it was set up with, which setting it up again gives.
  const { memory } = pnblock.initSync();
  const before = memory.buffer.byteLength;
  // As an engine that is out of memory: no array of a length of its own.
  globalThis.Uint8Array = new Proxy(Bytes, {
    construct(target, args) {
      if (typeof args[0] === "number") {
        throw new RangeError("Array buffer allocation failed");
      }
      return Reflect.construct(target, args);
    },
  });
  try {
    for (let i = 0; i < 20; i++) {
      refuses("tooLarge", /no room/, () => encoder.encode(large, width, height));
      refuses("tooLarge", /no room/, () => encodeBlocks(BC1, large, width, height));
      refuses("tooLarge", /no room/, () => encodeBlocks(BC3, large, width, height));
      refuses("tooLarge", /no room/, () => encodeBlocks(BC6H, floats, width, height));
      refuses("tooLarge", /no room/, () => decodeBlocks(BC7, blocks, width, height));
    }
  } finally {
    globalThis.Uint8Array = Bytes;
  }
  // Room for one call's at a time, and not for twenty's.
  assert.ok(memory.buffer.byteLength - before < 8 * 2 ** 20);
  assert.deepEqual(encoder.encode(large, width, height).blocks, blocks);
  encoder.free();
});
