// BC7 encodes, held to the Rust API's.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  EFFORTS,
  HEIGHT,
  OPTIONS,
  RDO,
  WIDTH,
  digest,
  digests,
  encodedBytes,
  flipped,
  image,
  load,
} from "./common.mjs";

const { Bc7Encoder, blocksLength, decodeBlocks, encodeBc7 } = await load("pnblock");

const pixels = image();
const ROW = 4 * WIDTH;

test("the image is the Rust API's", () => {
  assert.equal(digest(pixels), digests.get("the image"));
});

test("every effort and option makes the Rust API's blocks and report", () => {
  let cases = 0;
  for (const effort of EFFORTS) {
    for (const [name, options] of Object.entries(OPTIONS)) {
      const label = `encode ${effort}, ${name}`;
      const given = { effort, ...options };
      const once = encodeBc7(pixels, WIDTH, HEIGHT, given);
      assert.equal(digest(encodedBytes(once)), digests.get(label), label);
      // An encoder's memory, kept from one encode to the next, changes
      // nothing.
      const encoder = new Bc7Encoder(given);
      encoder.encode(pixels.subarray(ROW * 8), WIDTH - 9, 30, { stride: ROW });
      assert.deepEqual(encoder.encode(pixels, WIDTH, HEIGHT), once, label);
      encoder.free();
      cases++;
    }
  }
  // Every case the file holds, but those of options the package lacks.
  const held = [...digests.keys()].filter(
    (key) => key.startsWith("encode") && key.slice(key.indexOf(", ") + 2) in OPTIONS,
  );
  assert.equal(cases, held.length);
});

test("the defaults are the default effort and the uniform metric", () => {
  const plain = encodeBc7(pixels, WIDTH, HEIGHT);
  const named = { effort: "default", metric: "uniform" };
  assert.deepEqual(encodeBc7(pixels, WIDTH, HEIGHT, named), plain);
  assert.deepEqual(new Bc7Encoder().encode(pixels, WIDTH, HEIGHT), plain);
  for (const none of [{}, null, undefined, { effort: undefined, rdo: null }]) {
    assert.deepEqual(encodeBc7(pixels, WIDTH, HEIGHT, none), plain);
  }
});

test("the blocks decode to what the report says", () => {
  const { blocks, report } = encodeBc7(pixels, WIDTH, HEIGHT, { effort: "fast" });
  assert.equal(blocks.constructor, Uint8Array);
  assert.equal(blocks.length, blocksLength("bc7-rgba-unorm", WIDTH, HEIGHT));
  assert.equal(blocks.buffer.byteLength, blocks.length);
  const { data } = decodeBlocks("bc7-rgba-unorm", blocks, WIDTH, HEIGHT);
  let error = 0;
  for (let i = 0; i < data.length; i++) error += (data[i] - pixels[i]) ** 2;
  assert.equal(report.error, error);
  assert.equal(report.pixels, WIDTH * HEIGHT);
  assert.equal(report.blocks, blocks.length / 16);
  assert.equal(report.modes.length, 8);
  assert.equal(report.modes.reduce((a, b) => a + b), report.blocks);
  assert.ok(report.worst > 0 && report.worst < report.error);
  // JSON, as a worker's message or a log would have it.
  assert.deepEqual(JSON.parse(JSON.stringify(report)), report);
});

test("a count is there only where it was asked for", () => {
  const counts = (options) => {
    const { report } = encodeBc7(pixels, WIDTH, HEIGHT, { effort: "fastest", ...options });
    return ["over", "alpha", "rewritten"].filter((key) => key in report);
  };
  assert.deepEqual(counts({}), []);
  assert.deepEqual(counts({ escalation: "default" }), []);
  assert.deepEqual(counts({ threshold: 255 }), ["over"]);
  assert.deepEqual(counts({ alphaCounts: true }), ["alpha"]);
  if (RDO) {
    assert.deepEqual(counts({ rdo: "standard" }), ["rewritten"]);
  }
  const { alpha } = encodeBc7(pixels, WIDTH, HEIGHT, { alphaCounts: true }).report;
  assert.equal(alpha.clear + alpha.opaque + alpha.partial, WIDTH * HEIGHT);
  let clear = 0;
  for (let i = 3; i < pixels.length; i += 4) clear += pixels[i] === 0;
  assert.equal(alpha.clear, clear);
});

test("BGRA and RGB pixels make the blocks of the same colours in RGBA", () => {
  const opaque = pixels.map((value, i) => (i % 4 === 3 ? 255 : value));
  const bgra = pixels.map((_, i) => pixels[i % 4 === 0 ? i + 2 : i % 4 === 2 ? i - 2 : i]);
  const rgb = opaque.filter((_, i) => i % 4 !== 3);
  const encoder = new Bc7Encoder({ effort: "faster" });
  assert.deepEqual(
    encoder.encode(bgra, WIDTH, HEIGHT, { pixelFormat: "bgra8" }),
    encoder.encode(pixels, WIDTH, HEIGHT),
  );
  assert.deepEqual(
    encoder.encode(rgb, WIDTH, HEIGHT, { pixelFormat: "rgb8" }),
    encoder.encode(opaque, WIDTH, HEIGHT, { pixelFormat: "rgba8" }),
  );
});

test("pixels are read from ImageData's array, at an offset and at a stride", () => {
  const options = { effort: "fastest" };
  const whole = encodeBc7(pixels, WIDTH, HEIGHT, options);
  assert.deepEqual(encodeBc7(new Uint8ClampedArray(pixels), WIDTH, HEIGHT, options), whole);
  assert.deepEqual(encodeBc7(Buffer.from(pixels), WIDTH, HEIGHT, options), whole);
  // As WebGPU pads the rows of a buffer it copies a texture to.
  const stride = Math.ceil(ROW / 256) * 256;
  const padded = new Uint8Array(7 + stride * HEIGHT).fill(0xa5);
  for (let y = 0; y < HEIGHT; y++) {
    padded.set(pixels.subarray(y * ROW, (y + 1) * ROW), 7 + y * stride);
  }
  for (const given of [padded.subarray(7), padded.subarray(7, 7 + stride * (HEIGHT - 1) + ROW)]) {
    assert.deepEqual(encodeBc7(given, WIDTH, HEIGHT, { ...options, stride }), whole);
    const turned = { ...options, stride, flipRows: true };
    assert.deepEqual(
      encodeBc7(given, WIDTH, HEIGHT, turned),
      encodeBc7(flipped(pixels, HEIGHT), WIDTH, HEIGHT, options),
    );
  }
});

test("an encode leaves the caller's pixels as they were", () => {
  const given = pixels.slice();
  encodeBc7(given, WIDTH, HEIGHT, { effort: "fastest", flipRows: true });
  assert.deepEqual(given, pixels);
});

test("bands below one another make the whole image's blocks", () => {
  const options = { effort: "fast", ...(RDO && { rdo: "standard" }) };
  const whole = encodeBc7(pixels, WIDTH, HEIGHT, options);
  const row = blocksLength("bc7-rgba-unorm", WIDTH, 1);
  const encoder = new Bc7Encoder(options);
  for (const flipRows of [false, true]) {
    const expected = flipRows
      ? encodeBc7(pixels, WIDTH, HEIGHT, { ...options, flipRows })
      : whole;
    const bands = [];
    let error = 0;
    let above;
    for (let top = 0; top < HEIGHT; top += 16) {
      const rows = Math.min(16, HEIGHT - top);
      const first = flipRows ? HEIGHT - top - rows : top;
      const band = pixels.subarray(first * ROW, (first + rows) * ROW);
      const { blocks, report } = encoder.encode(band, WIDTH, rows, { above, flipRows });
      bands.push(...blocks);
      error += report.error;
      above = blocks.subarray(blocks.length - row);
    }
    assert.deepEqual(Uint8Array.from(bands), expected.blocks);
    assert.equal(error, expected.report.error);
  }
});

test("an image of no pixels encodes to no blocks", () => {
  for (const [width, height] of [[0, 0], [0, 9], [9, 0]]) {
    const { blocks, report } = encodeBc7(new Uint8Array(0), width, height, {
      flipRows: true,
      ...(RDO && { rdo: "standard" }),
      threshold: 1,
    });
    assert.equal(blocks.length, 0);
    assert.equal(report.blocks, 0);
    assert.equal(report.error, 0);
    assert.equal(report.over, 0);
  }
});

test("the PSNR is of the channels as they are weighed", () => {
  for (const metric of [[1, 1, 1, 1], [1, 1, 1, 0], [30, 59, 11, 100]]) {
    const { report } = encodeBc7(pixels, WIDTH, HEIGHT, { effort: "fastest", metric });
    const weight = report.pixels * metric.reduce((a, b) => a + b);
    const psnr = 10 * Math.log10((255 ** 2 * weight) / report.error);
    assert.ok(report.error > 0 && Math.abs(report.psnr - psnr) < 1e-9, `${report.psnr} dB`);
  }
  const flat = new Uint8Array(64).fill(255);
  assert.equal(encodeBc7(flat, 4, 4).report.psnr, Infinity);
});
