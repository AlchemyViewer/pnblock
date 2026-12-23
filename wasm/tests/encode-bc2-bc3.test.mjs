// `encodeBlocks` to BC2 and BC3: their alpha, their colours and their
// options. encode-blocks.test.mjs holds their blocks to the Rust API's.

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

const BC2 = "bc2-rgba-unorm";
const BC3 = "bc3-rgba-unorm";
const BOTH = [BC2, BC3];

const rgba = image();
const encode = (format, options) => encodeBlocks(format, rgba, WIDTH, HEIGHT, options);
const decode = (format, blocks) => decodeBlocks(format, blocks, WIDTH, HEIGHT).data;

/** The first half of each block, its alpha, or the second, its colours. */
const half = (blocks, second) => blocks.filter((_, i) => (i % 16 >= 8) === second);
const alphas = (blocks) => half(blocks, false);
const colors = (blocks) => half(blocks, true);

/**
 * How far `blocks` of `format` decode from the image: the squared error of
 * each channel, and how many blocks have a channel further off than
 * `threshold`. The colour of clear pixels counts in neither where it is
 * `ignored`.
 */
function measure(format, blocks, { threshold = 255, ignored = false } = {}) {
  const data = decode(format, blocks);
  const errors = [0, 0, 0, 0];
  const over = new Set();
  for (let at = 0; at < data.length; at += 4) {
    const [x, y] = [(at / 4) % WIDTH, Math.floor(at / 4 / WIDTH)];
    for (let channel = 0; channel < 4; channel++) {
      if (ignored && channel < 3 && rgba[at + 3] === 0) continue;
      const off = Math.abs(data[at + channel] - rgba[at + channel]);
      errors[channel] += off ** 2;
      if (off > threshold) over.add(`${x >> 2}, ${y >> 2}`);
    }
  }
  return { errors, over: over.size };
}

const sum = (values) => values.reduce((a, b) => a + b);

test("the defaults are the default effort and the uniform metric", () => {
  const named = {
    effort: "default",
    metric: "uniform",
    pixelFormat: "rgba8",
    flipRows: false,
    ignoreClearColor: false,
  };
  for (const [format, own] of [
    [BC2, {}],
    [BC3, { exactExtremes: false }],
  ]) {
    const expected = encode(format, { ...named, ...own });
    for (const none of [undefined, null, {}, { effort: undefined, metric: null }]) {
      assert.deepEqual(encode(format, none), expected);
      assert.deepEqual(encode(`${format}-srgb`, none), expected);
    }
  }
});

test("the blocks decode to what the report says", () => {
  for (const format of BOTH) {
    for (const metric of [[1, 1, 1, 1], [30, 59, 11, 100], [299, 587, 114, 0]]) {
      const { blocks, report } = encode(format, { effort: "fast", metric });
      assert.equal(blocks.constructor, Uint8Array);
      assert.equal(blocks.length, blocksLength(format, WIDTH, HEIGHT));
      assert.equal(blocks.buffer.byteLength, blocks.length);
      const fields = ["error", "worst", "psnr", "pixels", "blocks"];
      if (format === BC3) fields.push("alphaModes");
      assert.deepEqual(Object.keys(report).sort(), fields.sort());
      assert.equal(report.pixels, WIDTH * HEIGHT);
      assert.equal(report.blocks, blocks.length / 16);

      const { errors } = measure(format, blocks);
      const error = sum(errors.map((error, channel) => error * metric[channel]));
      assert.equal(report.error, error);
      assert.ok(report.worst > 0 && report.worst < report.error);
      const psnr = 10 * Math.log10((255 ** 2 * sum(metric) * report.pixels) / error);
      assert.ok(Math.abs(report.psnr - psnr) < 1e-9, `${report.psnr}, not ${psnr}`);
      // JSON, as a worker's message or a log would have it.
      assert.deepEqual(JSON.parse(JSON.stringify(report)), report);
    }
  }
});

test("BC3's alpha is a BC4 block of the alpha channel", () => {
  for (const pixelFormat of COLORS) {
    const pixels = converted(rgba, pixelFormat);
    for (const effort of EFFORTS) {
      for (const exactExtremes of [false, true]) {
        const options = { effort, pixelFormat, exactExtremes };
        const both = encodeBlocks(BC3, pixels, WIDTH, HEIGHT, options);
        const alone = encodeBlocks("bc4-r-unorm", pixels, WIDTH, HEIGHT, {
          ...options,
          channel: "alpha",
        });
        assert.deepEqual(alphas(both.blocks), alone.blocks);
        assert.deepEqual(both.report.alphaModes, alone.report.modes);
      }
    }
  }
  const { eight, six } = encode(BC3).report.alphaModes;
  assert.ok(eight > 0 && six > 0);
});

test("BC2's alpha is the nearest of sixteen", () => {
  for (const effort of EFFORTS) {
    const data = decode(BC2, encode(BC2, { effort }).blocks);
    for (let at = 3; at < data.length; at += 4) {
      assert.equal(data[at], 17 * Math.round(rgba[at] / 17));
    }
  }
});

test("alpha does not change the colours, nor the format", () => {
  const opaque = rgba.map((value, i) => (i % 4 === 3 ? 255 : value));
  for (const effort of EFFORTS) {
    const expected = colors(encode(BC3, { effort }).blocks);
    for (const format of BOTH) {
      assert.deepEqual(colors(encode(format, { effort }).blocks), expected);
      const { blocks } = encodeBlocks(format, opaque, WIDTH, HEIGHT, { effort });
      assert.deepEqual(colors(blocks), expected);
    }
  }
});

test("the pixels are read as their format says, and rgb8 is opaque", () => {
  const opaque = rgba.map((value, i) => (i % 4 === 3 ? 255 : value));
  for (const format of BOTH) {
    // The image's own pixels: what the blocks at its edges hold past them is
    // the encoder's to choose.
    const decoded = (pixels, options) => {
      const { blocks, report } = encodeBlocks(format, pixels, WIDTH, HEIGHT, options);
      return { data: decode(format, blocks), report };
    };
    for (const [name, options] of Object.entries(blockOptions(format, "rgba8"))) {
      const given = { effort: "faster", ...options };
      for (const [pixelFormat, same] of [["bgra8", rgba], ["rgb8", opaque]]) {
        assert.deepEqual(
          decoded(converted(rgba, pixelFormat), { ...given, pixelFormat }),
          decoded(same, given),
          `${format}, ${name} from ${pixelFormat}`,
        );
      }
    }
    const { data } = decoded(converted(rgba, "rgb8"), { pixelFormat: "rgb8" });
    assert.ok(data.every((value, i) => i % 4 !== 3 || value === 255));
  }
});

test("the perceptual metric keeps more of green", () => {
  for (const format of BOTH) {
    for (const effort of EFFORTS) {
      const [uniform, perceptual] = ["uniform", "perceptual"].map((metric) => {
        const { blocks, report } = encode(format, { effort, metric });
        assert.ok(report.psnr > 15 && report.psnr < 30, `${report.psnr} dB`);
        return measure(format, blocks).errors;
      });
      assert.ok(perceptual[1] < uniform[1], `${format}, ${effort}`);
      assert.equal(perceptual[3], uniform[3]);
    }
  }
});

test("the colour of clear pixels is left out where it is ignored", () => {
  // The same image, with other colours where it is clear.
  const other = rgba.slice();
  for (let at = 0; at < other.length; at += 4) {
    if (other[at + 3] !== 0) continue;
    for (let channel = 0; channel < 3; channel++) other[at + channel] ^= 0xa5;
  }
  for (const format of BOTH) {
    for (const effort of EFFORTS) {
      const plain = encode(format, { effort, threshold: 32 });
      const options = { effort, threshold: 32, ignoreClearColor: true };
      const { blocks, report } = encode(format, options);
      assert.deepEqual(encodeBlocks(format, other, WIDTH, HEIGHT, options).blocks, blocks);
      assert.deepEqual(alphas(blocks), alphas(plain.blocks));

      // What shows comes out closer, and is all that the threshold and the
      // report look at.
      const ignored = true;
      const [shown, before] = [blocks, plain.blocks].map((blocks) =>
        sum(measure(format, blocks, { ignored }).errors),
      );
      assert.ok(shown < before, `${format}, ${effort}: ${shown}, not under ${before}`);
      assert.equal(report.over, measure(format, blocks, { threshold: 32, ignored }).over);
      assert.ok(report.over < plain.report.over);
      assert.equal(report.error, sum(measure(format, blocks, { ignored }).errors));
    }
  }
});

test("exact extremes keep every alpha of 0 and 255", () => {
  const wrong = (format, options) => {
    const data = decode(format, encode(format, options).blocks);
    return data.filter((value, i) => {
      const alpha = rgba[i];
      return i % 4 === 3 && (alpha === 0 || alpha === 255) && value !== alpha;
    }).length;
  };
  for (const effort of EFFORTS) {
    assert.equal(wrong(BC3, { effort, exactExtremes: true }), 0);
    // BC2's are exact as it is.
    assert.equal(wrong(BC2, { effort }), 0);
  }
  assert.ok(wrong(BC3, { effort: "fast" }) > 0);
});

test("the blocks over a threshold are counted, and encoded again", () => {
  for (const format of BOTH) {
    const once = encode(format, { effort: "fastest" });
    assert.ok(!("over" in once.report));
    // Without a threshold nothing is over it.
    assert.deepEqual(encode(format, { effort: "fastest", escalation: "default" }), once);

    const threshold = 8;
    const counted = encode(format, { effort: "fastest", threshold });
    assert.deepEqual(counted.blocks, once.blocks);
    assert.equal(counted.report.over, measure(format, counted.blocks, { threshold }).over);
    assert.equal(encode(format, { threshold: 255 }).report.over, 0);

    const again = encode(format, { effort: "fastest", threshold, escalation: "default" });
    assert.equal(again.report.over, measure(format, again.blocks, { threshold }).over);
    assert.ok(again.report.over < counted.report.over);
    assert.ok(again.report.error < counted.report.error);
    if (format === BC3) {
      // The modes are of the blocks that were kept.
      const alpha = alphas(again.blocks);
      const eight = alpha.filter((value, i) => i % 8 === 0 && value > alpha[i + 1]).length;
      assert.deepEqual(again.report.alphaModes, { eight, six: again.report.blocks - eight });
    }
  }
});

test("an image of no pixels encodes to no blocks", () => {
  const report = { error: 0, worst: 0, psnr: Infinity, pixels: 0, blocks: 0 };
  for (const [width, height] of [[0, 0], [0, 9], [9, 0]]) {
    for (const [format, own] of [
      [BC2, {}],
      [BC3, { alphaModes: { eight: 0, six: 0 } }],
    ]) {
      const none = (options) => encodeBlocks(format, new Uint8Array(0), width, height, options);
      const expected = { ...report, ...own };
      assert.deepEqual(none({ flipRows: true }), {
        blocks: new Uint8Array(0),
        report: expected,
      });
      assert.deepEqual(none({ threshold: 1 }), {
        blocks: new Uint8Array(0),
        report: { ...expected, over: 0 },
      });
    }
  }
});
