// `encodeBlocks` to BC1: its options, and the pixels it makes transparent.
// encode-blocks.test.mjs holds its blocks to the Rust API's.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  COLORS,
  EFFORTS,
  HEIGHT,
  WIDTH,
  blockOptions,
  converted,
  image,
  load,
} from "./common.mjs";

const { blocksLength, decodeBlocks, encodeBlocks } = await load("pnblock");

const RGB = "bc1-rgb-unorm";
const RGBA = "bc1-rgba-unorm";

const rgba = image();
const encode = (format, options) => encodeBlocks(format, rgba, WIDTH, HEIGHT, options);
const decode = (format, blocks) => decodeBlocks(format, blocks, WIDTH, HEIGHT).data;

/** How many pixels of the image have an alpha under `cutoff`. */
const under = (cutoff) => rgba.filter((value, i) => i % 4 === 3 && value < cutoff).length;

/**
 * How far `blocks` of `format` decode from the image, but for its
 * transparent pixels: the squared error of red, green and blue, and how many
 * blocks have a channel further off than `threshold`.
 */
function measure(format, blocks, threshold = 255) {
  const data = decode(format, blocks);
  const errors = [0, 0, 0];
  const over = new Set();
  for (let at = 0; at < data.length; at += 4) {
    if (data[at + 3] === 0) continue;
    const [x, y] = [(at / 4) % WIDTH, Math.floor(at / 4 / WIDTH)];
    for (let channel = 0; channel < 3; channel++) {
      const off = Math.abs(data[at + channel] - rgba[at + channel]);
      errors[channel] += off ** 2;
      if (off > threshold) over.add(`${x >> 2}, ${y >> 2}`);
    }
  }
  return { errors, over: over.size };
}

test("the defaults are the default effort, the uniform metric and a cutoff of 128", () => {
  const named = { effort: "default", metric: "uniform", pixelFormat: "rgba8", flipRows: false };
  for (const [format, own] of [
    [RGB, { black: false }],
    [RGBA, { alphaCutoff: 128 }],
  ]) {
    const expected = encode(format, { ...named, ...own });
    for (const none of [undefined, null, {}, { effort: undefined, metric: null }]) {
      assert.deepEqual(encode(format, none), expected);
      assert.deepEqual(encode(`${format}-srgb`, none), expected);
    }
  }
});

test("the blocks decode to what the report says", () => {
  for (const format of [RGB, RGBA]) {
    for (const weights of [[1, 1, 1], [30, 59, 11], [299, 587, 114]]) {
      const metric = [...weights, 7];
      const { blocks, report } = encode(format, { effort: "fast", metric });
      assert.equal(blocks.constructor, Uint8Array);
      assert.equal(blocks.length, blocksLength(format, WIDTH, HEIGHT));
      assert.equal(blocks.buffer.byteLength, blocks.length);
      assert.equal(report.pixels, WIDTH * HEIGHT);
      assert.equal(report.transparent, format === RGBA ? under(128) : 0);
      assert.equal(report.blocks, blocks.length / 8);
      assert.equal(report.modes.four + report.modes.three, report.blocks);
      assert.ok(report.modes.four > 0 && report.modes.three > 0);

      const sum = (values) => values.reduce((a, b) => a + b);
      const { errors } = measure(format, blocks);
      const error = sum(errors.map((error, channel) => error * weights[channel]));
      assert.equal(report.error, error);
      assert.ok(report.worst > 0 && report.worst < report.error);
      const counted = report.pixels - report.transparent;
      const psnr = 10 * Math.log10((255 ** 2 * sum(weights) * counted) / error);
      assert.ok(Math.abs(report.psnr - psnr) < 1e-9, `${report.psnr}, not ${psnr}`);
      // JSON, as a worker's message or a log would have it.
      assert.deepEqual(JSON.parse(JSON.stringify(report)), report);
    }
  }
});

test("the perceptual metric keeps more of green", () => {
  for (const effort of EFFORTS) {
    const [uniform, perceptual] = ["uniform", "perceptual"].map((metric) => {
      const { blocks, report } = encode(RGB, { effort, metric });
      assert.ok(report.psnr > 15 && report.psnr < 30, `${report.psnr} dB`);
      return measure(RGB, blocks).errors;
    });
    assert.ok(perceptual[1] < uniform[1], effort);
  }
});

test("a pixel is transparent where its alpha is under the cutoff", () => {
  for (const alphaCutoff of [0, 1, 128, 200, 255]) {
    for (const effort of EFFORTS) {
      const { blocks, report } = encode(RGBA, { effort, alphaCutoff });
      assert.equal(report.transparent, under(alphaCutoff));
      const data = decode(RGBA, blocks);
      for (let at = 0; at < data.length; at += 4) {
        const clear = rgba[at + 3] < alphaCutoff;
        assert.equal(data[at + 3], clear ? 0 : 255);
        // Its colour is black: the format has no other for it.
        if (clear) assert.equal(data[at] + data[at + 1] + data[at + 2], 0);
      }
    }
  }
  assert.ok(under(1) > 0 && under(1) < under(128) && under(128) < under(200));
});

test("BC1 without alpha does not look at the pixels'", () => {
  const opaque = rgba.map((value, i) => (i % 4 === 3 ? 255 : value));
  for (const [name, options] of Object.entries(blockOptions(RGB, "rgba8"))) {
    const given = { effort: "faster", ...options };
    const expected = encode(RGB, given);
    assert.deepEqual(encodeBlocks(RGB, opaque, WIDTH, HEIGHT, given), expected, name);
    for (const pixelFormat of COLORS) {
      const pixels = converted(rgba, pixelFormat);
      const same = encodeBlocks(RGB, pixels, WIDTH, HEIGHT, { ...given, pixelFormat });
      assert.deepEqual(same, expected, `${name} from ${pixelFormat}`);
    }
  }
});

test("BC1 without alpha is opaque as BC1 with alpha too, unless it has black", () => {
  for (const effort of EFFORTS) {
    const { blocks } = encode(RGB, { effort });
    assert.deepEqual(decode(RGBA, blocks), decode(RGB, blocks));
  }

  // Text, as it were: black on two colours.
  const colors = [[0, 0, 0, 255], [250, 60, 20, 255], [240, 200, 30, 255]];
  const text = Uint8Array.from(Array.from({ length: 16 }, (_, i) => colors[i % 3]).flat());
  const encodeText = (options) => encodeBlocks(RGB, text, 4, 4, options);
  const without = encodeText({ black: false });
  const { blocks, report } = encodeText({ black: true });
  assert.ok(report.error < without.report.error);
  assert.deepEqual(report.modes, { four: 0, three: 1 });
  const alphas = (format) => decodeBlocks(format, blocks, 4, 4).data.filter((_, i) => i % 4 === 3);
  assert.ok(alphas(RGB).every((alpha) => alpha === 255));
  assert.deepEqual(
    [...alphas(RGBA)],
    Array.from({ length: 16 }, (_, i) => (i % 3 ? 255 : 0)),
  );
});

test("the blocks over a threshold are counted, and encoded again", () => {
  for (const format of [RGB, RGBA]) {
    const once = encode(format, { effort: "fastest" });
    assert.ok(!("over" in once.report));
    // Without a threshold nothing is over it.
    assert.deepEqual(encode(format, { effort: "fastest", escalation: "default" }), once);

    const counted = encode(format, { effort: "fastest", threshold: 8 });
    assert.deepEqual(counted.blocks, once.blocks);
    assert.equal(counted.report.over, measure(format, counted.blocks, 8).over);
    assert.equal(encode(format, { threshold: 255 }).report.over, 0);

    const again = encode(format, { effort: "fastest", threshold: 8, escalation: "default" });
    assert.equal(again.report.over, measure(format, again.blocks, 8).over);
    assert.ok(again.report.over < counted.report.over);
    assert.ok(again.report.error < counted.report.error);
  }
});

test("an image of no pixels encodes to no blocks", () => {
  const report = {
    error: 0,
    worst: 0,
    psnr: Infinity,
    pixels: 0,
    transparent: 0,
    blocks: 0,
    modes: { four: 0, three: 0 },
  };
  for (const [width, height] of [[0, 0], [0, 9], [9, 0]]) {
    for (const format of [RGB, RGBA]) {
      const none = (options) => encodeBlocks(format, new Uint8Array(0), width, height, options);
      assert.deepEqual(none({ flipRows: true }), { blocks: new Uint8Array(0), report });
      const counted = { ...report, over: 0 };
      assert.deepEqual(none({ threshold: 1 }), { blocks: new Uint8Array(0), report: counted });
    }
  }
});
