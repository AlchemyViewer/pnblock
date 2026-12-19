// Decodes, held to the Rust API's, by the whole module and by the one that
// decodes alone.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  FORMATS,
  HEIGHT,
  PROFILES,
  WIDTH,
  blocks,
  bytesOf,
  digest,
  digests,
  flipped,
  load,
} from "./common.mjs";

const modules = { pnblock: await load("pnblock"), decode: await load("decode") };

/** The typed array each pixel format's pixels come in, and its channels. */
const ARRAYS = {
  r8: [Uint8ClampedArray, 1, Int8Array],
  rg8: [Uint8ClampedArray, 2, Int8Array],
  rgba8: [Uint8ClampedArray, 4],
  bgra8: [Uint8ClampedArray, 4],
  r16: [Uint16Array, 1, Int16Array],
  rg16: [Uint16Array, 2, Int16Array],
  rgba16f: [Uint16Array, 4],
  rgba32f: [Float32Array, 4],
  r32f: [Float32Array, 1],
  rg32f: [Float32Array, 2],
};

for (const [name, { blocksLength, decodeBlocks }] of Object.entries(modules)) {
  test(`${name}: every format decodes as the Rust API's`, () => {
    let cases = 0;
    for (const [format, decodesTo] of Object.entries(FORMATS)) {
      const from = blocks(format);
      assert.equal(blocksLength(format, WIDTH, HEIGHT), from.length);
      for (const pixelFormat of decodesTo) {
        const [unsigned, channels, signed] = ARRAYS[pixelFormat];
        for (const profile of PROFILES) {
          const label = `decode ${format} to ${pixelFormat}, ${profile}`;
          const options = { pixelFormat, profile };
          const image = decodeBlocks(format, from, WIDTH, HEIGHT, options);
          assert.equal(image.width, WIDTH);
          assert.equal(image.height, HEIGHT);
          assert.equal(image.pixelFormat, pixelFormat);
          assert.equal(image.channels, channels);
          const array = format.endsWith("snorm") && signed ? signed : unsigned;
          assert.equal(image.data.constructor, array, label);
          assert.equal(image.data.length, WIDTH * HEIGHT * channels);
          assert.equal(digest(bytesOf(image.data)), digests.get(label), label);
          cases++;
        }
      }
    }
    const held = [...digests.keys()].filter((key) => key.startsWith("decode"));
    assert.equal(cases, held.length);
  });

  test(`${name}: the default is the pixels a texture without BC takes`, () => {
    for (const [format, decodesTo] of Object.entries(FORMATS)) {
      const from = blocks(format);
      const image = decodeBlocks(format, from, WIDTH, HEIGHT);
      assert.equal(image.pixelFormat, decodesTo[0]);
      const named = { pixelFormat: decodesTo[0], profile: "exact" };
      const same = decodeBlocks(format, from, WIDTH, HEIGHT, named);
      assert.deepEqual(image, same);
    }
  });

  test(`${name}: an sRGB format decodes as its linear one`, () => {
    for (const linear of ["bc1-rgb", "bc1-rgba", "bc2-rgba", "bc3-rgba", "bc7-rgba"]) {
      const from = blocks(`${linear}-unorm`);
      assert.deepEqual(
        decodeBlocks(`${linear}-unorm-srgb`, from, WIDTH, HEIGHT),
        decodeBlocks(`${linear}-unorm`, from, WIDTH, HEIGHT),
      );
    }
  });

  test(`${name}: flipped rows are the last first`, () => {
    for (const [format, decodesTo] of Object.entries(FORMATS)) {
      const from = blocks(format);
      for (const pixelFormat of decodesTo) {
        const upright = decodeBlocks(format, from, WIDTH, HEIGHT, { pixelFormat });
        const turned = decodeBlocks(format, from, WIDTH, HEIGHT, {
          pixelFormat,
          flipRows: true,
        });
        assert.deepEqual(turned.data, flipped(upright.data, HEIGHT));
      }
    }
  });
}

const { blocksLength, decodeBlocks } = modules.pnblock;

test("blocks are read from any array of bytes, and at an offset", () => {
  const from = blocks("bc7-rgba-unorm");
  const { data } = decodeBlocks("bc7-rgba-unorm", from, WIDTH, HEIGHT);
  const file = new Uint8Array(from.length + 33);
  file.set(from, 20);
  for (const given of [
    file.subarray(20, 20 + from.length),
    new Uint8ClampedArray(file.buffer, 20, from.length),
    Buffer.from(from),
  ]) {
    assert.deepEqual(decodeBlocks("bc7-rgba-unorm", given, WIDTH, HEIGHT).data, data);
  }
});

test("the pixels are the caller's own, outside the module's memory", () => {
  const from = blocks("bc7-rgba-unorm");
  const first = decodeBlocks("bc7-rgba-unorm", from, WIDTH, HEIGHT);
  const copy = first.data.slice();
  assert.equal(first.data.buffer.byteLength, first.data.byteLength);
  decodeBlocks("bc7-rgba-unorm", from.map((byte) => ~byte), WIDTH, HEIGHT);
  assert.deepEqual(first.data, copy);
});

test("half floats are read as numbers", (t) => {
  if (typeof Float16Array === "undefined") {
    t.skip("this engine has no Float16Array");
    return;
  }
  const from = blocks("bc6h-rgb-float");
  const half = decodeBlocks("bc6h-rgb-float", from, WIDTH, HEIGHT);
  const full = decodeBlocks("bc6h-rgb-float", from, WIDTH, HEIGHT, {
    pixelFormat: "rgba32f",
  });
  assert.deepEqual(Float32Array.from(new Float16Array(half.data.buffer)), full.data);
});

test("BC1's three-colour black is opaque without alpha and clear with it", () => {
  // Both endpoints 0 leave three colours and black; every pixel is black.
  const black = Uint8Array.of(0, 0, 0, 0, 255, 255, 255, 255);
  const pixel = (format) => [...decodeBlocks(format, black, 1, 1).data];
  assert.deepEqual(pixel("bc1-rgb-unorm"), [0, 0, 0, 255]);
  assert.deepEqual(pixel("bc1-rgba-unorm"), [0, 0, 0, 0]);
});

test("an image of no pixels decodes to none", () => {
  for (const [width, height] of [[0, 0], [0, 9], [9, 0]]) {
    assert.equal(blocksLength("bc7-rgba-unorm", width, height), 0);
    for (const flipRows of [false, true]) {
      const none = new Uint8Array(0);
      const image = decodeBlocks("bc7-rgba-unorm", none, width, height, { flipRows });
      assert.equal(image.width, width);
      assert.equal(image.height, height);
      assert.equal(image.data.length, 0);
    }
  }
});
