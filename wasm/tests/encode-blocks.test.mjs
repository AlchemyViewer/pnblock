// `encodeBlocks`: BC1 to BC6H encodes, held to the Rust API's, and BC7 ones,
// held to `encodeBc7`'s. What only BC1 has is in encode-bc1.test.mjs, what
// BC2 and BC3 have in encode-bc2-bc3.test.mjs, and what BC6H has in
// encode-bc6h.test.mjs.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  EFFORTS,
  FORMATS,
  HEIGHT,
  OPTIONS,
  SOURCES,
  WIDTH,
  blockOptions,
  bytesOf,
  converted,
  digest,
  digests,
  encodedBlocksBytes,
  flipped,
  image,
  isSigned,
  load,
} from "./common.mjs";

const { blocksLength, decodeBlocks, encodeBc7, encodeBlocks } = await load("pnblock");

const rgba = image();
const pixelsOf = (format, pixelFormat) => converted(rgba, pixelFormat, isSigned(format));

/** The formats of one or two channels. */
const CHANNELS = Object.keys(SOURCES).filter((format) => /^bc[45]-/.test(format));

/** Every pair of a format, but for BC7, and what it encodes from. */
const PAIRS = Object.entries(SOURCES).flatMap(([format, sources]) =>
  sources.map((pixelFormat) => [format, pixelFormat]),
);

test("every format is among the cases", () => {
  assert.deepEqual([...Object.keys(SOURCES), "bc7-rgba-unorm"], Object.keys(FORMATS));
});

test("every BC1 to BC6H encode makes the Rust API's blocks and report", () => {
  let cases = 0;
  for (const [format, pixelFormat] of PAIRS) {
    const pixels = pixelsOf(format, pixelFormat);
    for (const effort of EFFORTS) {
      for (const [name, options] of Object.entries(blockOptions(format, pixelFormat))) {
        const label = `encode ${format} from ${pixelFormat}, ${effort}, ${name}`;
        const given = { effort, pixelFormat, ...options };
        const encoded = encodeBlocks(format, pixels, WIDTH, HEIGHT, given);
        assert.equal(digest(encodedBlocksBytes(format, encoded)), digests.get(label), label);
        cases++;
      }
    }
  }
  assert.equal(cases, [...digests.keys()].filter((key) => key.startsWith("encode bc")).length);
});

test("a BC7 encode is encodeBc7's, by either of BC7's names", () => {
  for (const [name, options] of Object.entries(OPTIONS)) {
    const given = { effort: "faster", ...options };
    const expected = encodeBc7(rgba, WIDTH, HEIGHT, given);
    for (const format of ["bc7-rgba-unorm", "bc7-rgba-unorm-srgb"]) {
      assert.deepEqual(encodeBlocks(format, rgba, WIDTH, HEIGHT, given), expected, name);
    }
  }
  const above = encodeBc7(rgba, WIDTH, 4).blocks;
  const laidOut = { pixelFormat: "bgra8", stride: 4 * WIDTH, flipRows: true, above };
  assert.deepEqual(
    encodeBlocks("bc7-rgba-unorm", rgba, WIDTH, HEIGHT, laidOut),
    encodeBc7(rgba, WIDTH, HEIGHT, laidOut),
  );
});

test("the defaults are the default effort, and the pixels an array usually holds", () => {
  for (const format of CHANNELS) {
    // Colours for bytes, and the format's own channels for the rest.
    const own = SOURCES[format].filter((pixelFormat) => /^rg?(8|16)$/.test(pixelFormat));
    const usual = isSigned(format) ? own : ["rgba8", own[1]];
    for (const pixelFormat of usual) {
      const pixels = pixelsOf(format, pixelFormat);
      const named = { effort: "default", exactExtremes: false, pixelFormat };
      const expected = encodeBlocks(format, pixels, WIDTH, HEIGHT, named);
      for (const none of [undefined, null, {}, { effort: undefined, pixelFormat: null }]) {
        assert.deepEqual(encodeBlocks(format, pixels, WIDTH, HEIGHT, none), expected);
      }
    }
  }
  assert.deepEqual(
    encodeBlocks("bc4-r-unorm", rgba, WIDTH, HEIGHT, { channel: "red" }),
    encodeBlocks("bc4-r-unorm", rgba, WIDTH, HEIGHT),
  );
  assert.deepEqual(
    encodeBlocks("bc7-rgba-unorm", rgba, WIDTH, HEIGHT),
    encodeBc7(rgba, WIDTH, HEIGHT),
  );
});

test("the blocks decode to what the report says", () => {
  for (const [format, pixelFormat] of PAIRS) {
    if (!/^rg?(8|16)$/.test(pixelFormat)) continue;
    const pixels = pixelsOf(format, pixelFormat);
    const options = { effort: "fast", pixelFormat };
    const { blocks, report } = encodeBlocks(format, pixels, WIDTH, HEIGHT, options);
    const channels = format.startsWith("bc4") ? 1 : 2;
    assert.equal(blocks.constructor, Uint8Array);
    assert.equal(blocks.length, blocksLength(format, WIDTH, HEIGHT));
    assert.equal(blocks.buffer.byteLength, blocks.length);
    assert.equal(report.pixels, WIDTH * HEIGHT);
    assert.equal(report.blocks, blocks.length / (8 * channels));
    assert.equal(report.modes.eight + report.modes.six, channels * report.blocks);
    assert.ok(report.modes.eight > 0 && report.modes.six > 0);

    // As floats, which no rounding to the pixels' own steps comes before.
    const { data } = decodeBlocks(format, blocks, WIDTH, HEIGHT, {
      pixelFormat: channels === 1 ? "r32f" : "rg32f",
    });
    const top = (pixelFormat.endsWith("16") ? 65535 : 255) >> (isSigned(format) ? 1 : 0);
    let error = 0;
    for (let i = 0; i < data.length; i++) {
      // The least two values of a signed format both mean -1.
      error += (data[i] * top - Math.max(pixels[i], -top)) ** 2;
    }
    assert.ok(Math.abs(report.error / error - 1) < 1e-4, `${report.error}, not ${error}`);
    assert.ok(report.worst > 0 && report.worst < report.error);
    const range = isSigned(format) ? 2 * top : top;
    const psnr = 10 * Math.log10((range ** 2 * data.length) / error);
    assert.ok(Math.abs(report.psnr - psnr) < 1e-3, `${report.psnr}, not ${psnr}`);
    // JSON, as a worker's message or a log would have it.
    assert.deepEqual(JSON.parse(JSON.stringify(report)), report);
  }
});

test("more effort leaves less error", () => {
  for (const [format, pixelFormat] of PAIRS) {
    const pixels = pixelsOf(format, pixelFormat);
    const errors = EFFORTS.map(
      (effort) => encodeBlocks(format, pixels, WIDTH, HEIGHT, { effort, pixelFormat }).report.error,
    );
    assert.deepEqual(errors, errors.toSorted((a, b) => b - a), `${format} from ${pixelFormat}`);
  }
});

test("a channel is encoded as an image of it alone is", () => {
  for (const [at, channel] of ["red", "green", "blue", "alpha"].entries()) {
    const alone = rgba.filter((_, i) => i % 4 === at);
    const one = encodeBlocks("bc4-r-unorm", alone, WIDTH, HEIGHT, { pixelFormat: "r8" });
    assert.deepEqual(encodeBlocks("bc4-r-unorm", rgba, WIDTH, HEIGHT, { channel }), one);
    const bgra = converted(rgba, "bgra8");
    const swapped = { channel, pixelFormat: "bgra8" };
    assert.deepEqual(encodeBlocks("bc4-r-unorm", bgra, WIDTH, HEIGHT, swapped), one);
  }
  // RGB has no alpha: it is 255 throughout.
  const { report } = encodeBlocks("bc4-r-unorm", converted(rgba, "rgb8"), WIDTH, HEIGHT, {
    channel: "alpha",
    pixelFormat: "rgb8",
  });
  assert.equal(report.error, 0);
  assert.equal(report.psnr, Infinity);
});

test("BC5 is a BC4 block of red and one of green", () => {
  const { blocks } = encodeBlocks("bc5-rg-unorm", rgba, WIDTH, HEIGHT);
  const halves = ["red", "green"].map(
    (channel) => encodeBlocks("bc4-r-unorm", rgba, WIDTH, HEIGHT, { channel }).blocks,
  );
  for (let at = 0; at < blocks.length; at += 16) {
    assert.deepEqual(blocks.subarray(at, at + 8), halves[0].subarray(at / 2, at / 2 + 8));
    assert.deepEqual(blocks.subarray(at + 8, at + 16), halves[1].subarray(at / 2, at / 2 + 8));
  }
});

test("exact extremes keep every 0 and 255", () => {
  const options = { channel: "alpha", effort: "fast" };
  const wrong = (exactExtremes) => {
    const given = { ...options, exactExtremes };
    const { blocks } = encodeBlocks("bc4-r-unorm", rgba, WIDTH, HEIGHT, given);
    const { data } = decodeBlocks("bc4-r-unorm", blocks, WIDTH, HEIGHT);
    return data.filter((value, i) => {
      const alpha = rgba[4 * i + 3];
      return (alpha === 0 || alpha === 255) && value !== alpha;
    }).length;
  };
  assert.equal(wrong(true), 0);
  assert.ok(wrong(false) > 0);
});

test("pixels that decodeBlocks gave are encoded as they are", () => {
  for (const format of CHANNELS) {
    const channels = format.startsWith("bc4") ? 1 : 2;
    for (const bits of [8, 16]) {
      const pixelFormat = `${"rg".slice(0, channels)}${bits}`;
      const first = encodeBlocks(format, pixelsOf(format, pixelFormat), WIDTH, HEIGHT, {
        pixelFormat,
      });
      const decoded = decodeBlocks(format, first.blocks, WIDTH, HEIGHT, { pixelFormat });
      const again = encodeBlocks(format, decoded.data, decoded.width, decoded.height, {
        pixelFormat: decoded.pixelFormat,
      });
      assert.ok(again.report.psnr > first.report.psnr, `${format} from ${pixelFormat}`);
    }
  }
});

test("pixels are read at an offset, at a stride and from the last row", () => {
  for (const [format, pixelFormat] of PAIRS) {
    const pixels = pixelsOf(format, pixelFormat);
    const options = { effort: "fastest", pixelFormat };
    const whole = encodeBlocks(format, pixels, WIDTH, HEIGHT, options);
    const upended = encodeBlocks(format, flipped(pixels, HEIGHT), WIDTH, HEIGHT, options);
    assert.deepEqual(
      encodeBlocks(format, pixels, WIDTH, HEIGHT, { ...options, flipRows: true }),
      upended,
    );

    // As WebGPU pads the rows of a buffer it copies a texture to: the
    // stride is in bytes, whatever the array holds.
    const row = pixels.length / HEIGHT;
    const step = 512;
    const padded = new pixels.constructor(3 + step * HEIGHT).fill(77);
    for (let y = 0; y < HEIGHT; y++) {
      padded.set(pixels.subarray(y * row, (y + 1) * row), 3 + y * step);
    }
    const stride = step * pixels.BYTES_PER_ELEMENT;
    for (const end of [undefined, 3 + step * (HEIGHT - 1) + row]) {
      const given = padded.subarray(3, end);
      assert.deepEqual(encodeBlocks(format, given, WIDTH, HEIGHT, { ...options, stride }), whole);
      const turned = { ...options, stride, flipRows: true };
      assert.deepEqual(encodeBlocks(format, given, WIDTH, HEIGHT, turned), upended);
    }
    assert.deepEqual(pixels, pixelsOf(format, pixelFormat));
  }
  const clamped = new Uint8ClampedArray(rgba);
  for (const format of [
    "bc1-rgba-unorm",
    "bc2-rgba-unorm",
    "bc3-rgba-unorm",
    "bc4-r-unorm",
    "bc5-rg-unorm",
    "bc7-rgba-unorm",
  ]) {
    const options = { effort: "fastest" };
    const whole = encodeBlocks(format, rgba, WIDTH, HEIGHT, options);
    assert.deepEqual(encodeBlocks(format, clamped, WIDTH, HEIGHT, options), whole);
    assert.deepEqual(encodeBlocks(format, Buffer.from(rgba), WIDTH, HEIGHT, options), whole);
  }
});

test("bands of four rows make the whole image's blocks", () => {
  for (const [format, sources] of Object.entries(SOURCES)) {
    const pixelFormat = sources.at(-1);
    const pixels = pixelsOf(format, pixelFormat);
    const row = pixels.length / HEIGHT;
    const whole = encodeBlocks(format, pixels, WIDTH, HEIGHT, { pixelFormat });
    const bands = [];
    let blocks = 0;
    for (let top = 0; top < HEIGHT; top += 20) {
      const rows = Math.min(20, HEIGHT - top);
      const band = pixels.subarray(top * row, (top + rows) * row);
      const encoded = encodeBlocks(format, band, WIDTH, rows, { pixelFormat });
      bands.push(...encoded.blocks);
      blocks += encoded.report.blocks;
    }
    assert.deepEqual(Uint8Array.from(bands), whole.blocks);
    assert.equal(blocks, whole.report.blocks);
  }
});

test("an image of no pixels encodes to no blocks", () => {
  for (const [width, height] of [[0, 0], [0, 9], [9, 0]]) {
    for (const format of ["bc4-r-unorm", "bc5-rg-unorm"]) {
      const { blocks, report } = encodeBlocks(format, new Uint8Array(0), width, height, {
        flipRows: true,
      });
      assert.equal(blocks.length, 0);
      assert.deepEqual(report, {
        error: 0,
        worst: 0,
        psnr: Infinity,
        pixels: 0,
        blocks: 0,
        modes: { eight: 0, six: 0 },
      });
    }
    const none = encodeBlocks("bc7-rgba-unorm", new Uint8Array(0), width, height);
    assert.equal(none.blocks.length, 0);
  }
});

test("the blocks are the caller's own, outside the module's memory", () => {
  const { blocks } = encodeBlocks("bc5-rg-unorm", rgba, WIDTH, HEIGHT);
  const copy = blocks.slice();
  encodeBlocks("bc5-rg-unorm", rgba.map((value) => 255 - value), WIDTH, HEIGHT);
  assert.deepEqual(bytesOf(blocks), copy);
});
