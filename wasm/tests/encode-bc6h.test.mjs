// `encodeBlocks` to BC6H: half floats and single ones, and the numbers that
// the format can't hold. encode-blocks.test.mjs holds its blocks to the Rust
// API's.

import assert from "node:assert/strict";
import { test } from "node:test";

import { EFFORTS, HEIGHT, WIDTH, converted, flipped, image, isSigned, load } from "./common.mjs";

const { blocksLength, decodeBlocks, encodeBlocks } = await load("pnblock");

const UFLOAT = "bc6h-rgb-ufloat";
const FLOAT = "bc6h-rgb-float";
const FORMATS = [UFLOAT, FLOAT];

const rgba = image();
/** The test image as half floats' bits, with infinity and NaN among them. */
const halves = (format) => converted(rgba, "rgba16f", isSigned(format));

/** A 4×4 image of `pixel` alone, in an array of `Type`. */
const flat = (Type, pixel) => Type.from({ length: 64 }, (_, i) => pixel[i % 4]);

/** The half float of the bits `bits`, as a number. */
function number(bits) {
  const exponent = (bits >> 10) & 31;
  const fraction = (bits & 0x3ff) / 1024;
  const sign = bits & 0x8000 ? -1 : 1;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * (exponent === 0 ? 2 ** -14 * fraction : 2 ** (exponent - 15) * (1 + fraction));
}

/** The bits that `format` holds in place of the half float `bits`. */
function held(format, bits) {
  if ((bits & 0x7fff) > 0x7c00) return 0;
  if (bits & 0x8000 && !isSigned(format)) return 0;
  return (bits & 0x8000) | Math.min(bits & 0x7fff, 0x7bff);
}

/** How many half floats the one of the bits `bits` is from 0. */
const steps = (bits) => (bits & 0x8000 ? -(bits & 0x7fff) : bits);

test("the defaults are the default effort, and the floats that the array holds", () => {
  for (const format of FORMATS) {
    const singles = converted(rgba, "rgba32f", isSigned(format));
    for (const [pixels, pixelFormat] of [
      [halves(format), "rgba16f"],
      [singles, "rgba32f"],
    ]) {
      const named = { effort: "default", pixelFormat, stride: undefined, flipRows: false };
      const expected = encodeBlocks(format, pixels, WIDTH, HEIGHT, named);
      for (const none of [undefined, null, {}, { effort: undefined, pixelFormat: null }]) {
        assert.deepEqual(encodeBlocks(format, pixels, WIDTH, HEIGHT, none), expected);
      }
    }
  }
});

test("the blocks decode to what the report says", () => {
  for (const format of FORMATS) {
    const pixels = halves(format);
    for (const effort of EFFORTS) {
      const { blocks, report } = encodeBlocks(format, pixels, WIDTH, HEIGHT, { effort });
      assert.equal(blocks.constructor, Uint8Array);
      assert.equal(blocks.length, blocksLength(format, WIDTH, HEIGHT));
      assert.equal(blocks.buffer.byteLength, blocks.length);
      const { data } = decodeBlocks(format, blocks, WIDTH, HEIGHT);
      let error = 0;
      for (let i = 0; i < data.length; i++) {
        if (i % 4 === 3) continue;
        error += (steps(data[i]) - steps(held(format, pixels[i]))) ** 2;
      }
      assert.equal(report.error, error);
      assert.ok(report.worst > 0 && report.worst < report.error);
      assert.equal(report.pixels, WIDTH * HEIGHT);
      assert.equal(report.blocks, blocks.length / 16);
      const psnr = 10 * Math.log10((65535 ** 2 * 3 * report.pixels) / error);
      assert.ok(Math.abs(report.psnr - psnr) < 1e-9, `${report.psnr}, not ${psnr}`);
      // JSON, as a worker's message or a log would have it.
      assert.deepEqual(JSON.parse(JSON.stringify(report)), report);
    }
  }
});

test("a block of one colour is exact at every effort", () => {
  for (const format of FORMATS) {
    for (let n = 0; n < 48; n++) {
      // From all the numbers there are, and as often below 0 where the format
      // goes there.
      const color = [0, 1, 2].map((channel) => {
        const bits = (n * 40503 + channel * 7919 + 1) % 0x7c00;
        return isSigned(format) && (n + channel) % 2 ? bits | 0x8000 : bits;
      });
      for (const effort of EFFORTS) {
        for (const pixels of [
          flat(Uint16Array, [...color, 0]),
          flat(Float32Array, [...color.map(number), 0]),
        ]) {
          const { blocks, report } = encodeBlocks(format, pixels, 4, 4, { effort });
          const { data } = decodeBlocks(format, blocks, 4, 4);
          assert.deepEqual(data, flat(Uint16Array, [...color, 0x3c00]));
          assert.deepEqual(report, { error: 0, worst: 0, psnr: Infinity, pixels: 16, blocks: 1 });
        }
      }
    }
  }
});

test("a number the format can't hold becomes the nearest it can, and NaN 0", () => {
  for (const [given, bits, unsigned, signed] of [
    [NaN, 0x7e00, 0, 0],
    [NaN, 0xfc01, 0, 0],
    [Infinity, 0x7c00, 65504, 65504],
    [-Infinity, 0xfc00, 0, -65504],
    [65504, 0x7bff, 65504, 65504],
    [-65504, 0xfbff, 0, -65504],
    [-1.5, 0xbe00, 0, -1.5],
    // Single floats alone.
    [1e9, undefined, 65504, 65504],
    [-1e9, undefined, 0, -65504],
  ]) {
    for (const effort of EFFORTS) {
      for (const [format, expected] of [
        [UFLOAT, unsigned],
        [FLOAT, signed],
      ]) {
        const images = [flat(Float32Array, [given, 1, 0.25, 1])];
        if (bits !== undefined) images.push(flat(Uint16Array, [bits, 0x3c00, 0x3400, 0x3c00]));
        for (const pixels of images) {
          const { blocks, report } = encodeBlocks(format, pixels, 4, 4, { effort });
          const { data } = decodeBlocks(format, blocks, 4, 4, { pixelFormat: "rgba32f" });
          const label = `${given} in ${pixels.constructor.name}, ${format}, ${effort}`;
          assert.deepEqual(data, flat(Float32Array, [expected, 1, 0.25, 1]), label);
          assert.equal(report.error, 0);
        }
      }
    }
  }

  // Beside others in a block, too.
  for (const format of FORMATS) {
    const pixels = halves(format);
    const { length } = pixels.filter((bits) => (bits & 0x7fff) >= 0x7c00);
    assert.ok(length > 100, `${length}`);
    const options = { effort: "faster" };
    assert.deepEqual(
      encodeBlocks(format, pixels, WIDTH, HEIGHT, options),
      encodeBlocks(format, pixels.map((bits) => held(format, bits)), WIDTH, HEIGHT, options),
    );
  }
});

test("a single float is encoded as the half float nearest to it", () => {
  // Half floats are 2 ** -10 apart from 1 on.
  for (const [over, bits] of [[0.4, 0x3c00], [0.6, 0x3c01], [1.4, 0x3c01], [1.6, 0x3c02]]) {
    const pixels = flat(Float32Array, [1 + over * 2 ** -10, 2, 3, 1]);
    for (const format of FORMATS) {
      const { data } = decodeBlocks(format, encodeBlocks(format, pixels, 4, 4).blocks, 4, 4);
      assert.deepEqual(data, flat(Uint16Array, [bits, 0x4000, 0x4200, 0x3c00]));
    }
  }
  for (const format of FORMATS) {
    const bits = halves(format).map((bits) => held(format, bits));
    const singles = Float32Array.from(bits, number);
    assert.deepEqual(
      encodeBlocks(format, singles, WIDTH, HEIGHT, { effort: "fast" }),
      encodeBlocks(format, bits, WIDTH, HEIGHT, { effort: "fast" }),
    );
  }
});

test("alpha is not looked at", () => {
  for (const format of FORMATS) {
    for (const pixelFormat of ["rgba16f", "rgba32f"]) {
      const pixels = converted(rgba, pixelFormat, isSigned(format));
      const others = pixels.map((value, i) => (i % 4 === 3 ? 7 * i : value));
      assert.notDeepEqual(others, pixels);
      assert.deepEqual(
        encodeBlocks(format, others, WIDTH, HEIGHT, { effort: "faster" }),
        encodeBlocks(format, pixels, WIDTH, HEIGHT, { effort: "faster" }),
      );
    }
  }
});

test("pixels that decodeBlocks gave are encoded as they are", () => {
  for (const format of FORMATS) {
    const first = encodeBlocks(format, halves(format), WIDTH, HEIGHT, { effort: "fast" });
    const [half, single] = ["rgba16f", "rgba32f"].map((pixelFormat) => {
      const decoded = decodeBlocks(format, first.blocks, WIDTH, HEIGHT, { pixelFormat });
      const { data, width, height } = decoded;
      const again = encodeBlocks(format, data, width, height, { effort: "fast" });
      const named = { effort: "fast", pixelFormat: decoded.pixelFormat };
      assert.deepEqual(encodeBlocks(format, data, width, height, named), again);
      return again;
    });
    assert.ok(half.report.psnr > first.report.psnr);
    // The same numbers either way.
    assert.deepEqual(single, half);
  }
});

test("a Float16Array is read as the half floats it holds", (t) => {
  if (typeof Float16Array === "undefined") {
    t.skip("this engine has no Float16Array");
    return;
  }
  for (const format of FORMATS) {
    const bits = halves(format);
    const encode = (pixels, options) =>
      encodeBlocks(format, pixels, WIDTH, HEIGHT, { effort: "fastest", ...options });
    const expected = encode(bits);
    const numbers = new Float16Array(bits.buffer);
    assert.deepEqual(encode(numbers), expected);
    assert.deepEqual(encode(numbers, { pixelFormat: "rgba16f" }), expected);

    // At an offset, with padding after each row, and from the last row.
    const [row, step] = [4 * WIDTH, 512];
    const padded = new Float16Array(3 + step * HEIGHT).fill(7);
    for (let y = 0; y < HEIGHT; y++) {
      padded.set(numbers.subarray(y * row, (y + 1) * row), 3 + y * step);
    }
    const stride = 2 * step;
    assert.deepEqual(encode(padded.subarray(3), { stride }), expected);
    assert.deepEqual(
      encode(padded.subarray(3), { stride, flipRows: true }),
      encode(flipped(bits, HEIGHT)),
    );
  }
});

test("an engine without Float16Array encodes the other arrays", () => {
  const given = Object.getOwnPropertyDescriptor(globalThis, "Float16Array");
  delete globalThis.Float16Array;
  try {
    assert.equal(typeof Float16Array, "undefined");
    for (const pixels of [new Uint16Array(64), new Float32Array(64)]) {
      assert.equal(encodeBlocks(UFLOAT, pixels, 4, 4).report.error, 0);
    }
    assert.throws(() => encodeBlocks(UFLOAT, new Float64Array(64), 4, 4), TypeError);
  } finally {
    if (given) Object.defineProperty(globalThis, "Float16Array", given);
  }
});

test("a sky keeps its light and its shade", () => {
  // From a dark horizon to a sun a thousand times as bright.
  const [width, height] = [64, 64];
  const sky = new Float32Array(4 * width * height);
  for (let i = 0; i < width * height; i++) {
    const [x, y] = [i % width, Math.floor(i / width)];
    const sun = 200 * Math.exp(-((x - 40) ** 2 + (y - 20) ** 2) / 200);
    sky.set([0.2 + 0.01 * y + sun, 0.3 + 0.01 * y + 0.9 * sun, 0.9 + 0.7 * sun, 1], 4 * i);
  }
  for (const format of FORMATS) {
    for (const effort of EFFORTS) {
      const { blocks } = encodeBlocks(format, sky, width, height, { effort });
      const { data } = decodeBlocks(format, blocks, width, height, { pixelFormat: "rgba32f" });
      const off = Math.max(...data.map((value, i) => Math.abs(value / sky[i] - 1)));
      assert.ok(off < 0.08, `${format}, ${effort}: ${off}`);
    }
  }
});

test("an image of no pixels encodes to no blocks", () => {
  const report = { error: 0, worst: 0, psnr: Infinity, pixels: 0, blocks: 0 };
  for (const [width, height] of [[0, 0], [0, 9], [9, 0]]) {
    for (const format of FORMATS) {
      for (const none of [new Uint16Array(0), new Float32Array(0)]) {
        const encoded = encodeBlocks(format, none, width, height, { flipRows: true });
        assert.deepEqual(encoded, { blocks: new Uint8Array(0), report });
      }
    }
  }
});
