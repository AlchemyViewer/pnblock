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
} = pnblock;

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

test("images the module cannot address", () => {
  const most = 2 ** 32 - 1;
  const message = /^an image of 4294967295 by 4294967295 is more than/;
  refuses("tooLarge", message, () => blocksLength(BC7, most, most));
  refuses("tooLarge", message, () => decodeBlocks(BC7, block, most, most));
  refuses("tooLarge", message, () => encodeBc7(pixels, most, most));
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
});

test("sizes that are not whole numbers of pixels", () => {
  for (const wrong of [-1, 1.5, NaN, Infinity, 2 ** 32, undefined]) {
    for (const [name, size] of [["width", [wrong, 4]], ["height", [4, wrong]]]) {
      const message = new RegExp(`^${name} is .*, not an integer from 0 to 4294967295$`);
      throws(RangeError, message, () => blocksLength(BC7, ...size));
      throws(RangeError, message, () => decodeBlocks(BC7, block, ...size));
      throws(RangeError, message, () => encodeBc7(pixels, ...size));
    }
  }
});

test("container codes that are not codes", () => {
  for (const from of [blockFormatFromVk, blockFormatFromDxgi]) {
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

test("options the package does not have", () => {
  throws(TypeError, /^options has no "format": it takes pixelFormat, profile, flipRows$/, () =>
    decode({ format: "rgba8" }),
  );
  for (const call of [decode, encodeOnce, construct, encodeKept]) {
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
  }
});

test("options that are not an object", () => {
  for (const call of [decode, encodeOnce, construct, encodeKept]) {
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
    [construct, "effort"],
    [construct, "escalation"],
    ...(RDO ? [[construct, "rdo"]] : []),
  ]) {
    const message = new RegExp(`^options.${key} must be a string$`);
    throws(TypeError, message, () => call({ [key]: 1 }));
  }
  throws(TypeError, /^options.metric must be a string or an array of 4 weights$/, () =>
    construct({ metric: 1 }),
  );
  throws(TypeError, /^options.metric\[2\] must be a number$/, () =>
    construct({ metric: [1, 1, "1", 1] }),
  );
  throws(TypeError, /^options.threshold must be a number$/, () => construct({ threshold: "8" }));
  throws(TypeError, /^options.stride must be a number$/, () => encodeKept({ stride: "16" }));
});

test("options out of their range", () => {
  for (const [call, key, wrong, message] of [
    [decode, "pixelFormat", "rgb8", /"rgb8", not one of r8, rg8, rgba8/],
    [decode, "profile", "arm", /"arm", not one of exact, amd, intel, nvidia, apple$/],
    [encodeOnce, "pixelFormat", "r8", /"r8", not one of rgba8, bgra8, rgb8$/],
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
