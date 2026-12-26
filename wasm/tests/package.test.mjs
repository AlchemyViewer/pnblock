// What the package holds: its files, its modules' exports and their sizes,
// and the names of formats.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { brotliCompressSync } from "node:zlib";

import { FORMATS, load, pkg } from "./common.mjs";

const pnblock = await load("pnblock");
const decode = await load("decode");
const json = JSON.parse(readFileSync(join(pkg, "package.json"), "utf8"));

test("the package holds what it names", () => {
  for (const file of json.files) assert.ok(existsSync(join(pkg, file)), file);
  for (const entry of Object.values(json.exports)) {
    for (const file of typeof entry === "string" ? [entry] : Object.values(entry)) {
      assert.ok(existsSync(join(pkg, file)), file);
    }
  }
  assert.equal(pnblock.pnblockVersion(), json.version);
  assert.equal(decode.pnblockVersion(), json.version);
});

// Written out so that a new export is a choice: none may have the name of
// one of pnj2k's package's, or no application can build one module of both.
// `pnblock_start` is what the module runs as it loads, which the types leave
// out.
test("each module exports what it should, and nothing else", () => {
  const decoders = [
    "blockFormatFromDxgi",
    "blockFormatFromVk",
    "blocksLength",
    "decodeBlocks",
    "default",
    "initSync",
    "pnblockVersion",
    "pnblock_start",
  ];
  const encoder = ["Bc7Encoder", "encodeBc7", "encodeBlocks"];
  assert.deepEqual(Object.keys(decode).sort(), decoders);
  assert.deepEqual(Object.keys(pnblock).sort(), [...encoder, ...decoders].sort());
  const types = readFileSync(join(pkg, "decode.d.ts"), "utf8");
  assert.ok(types.includes("DecodedBlocks"));
  assert.ok(!/Bc\d|BlockEncode|EncodedChannels|HalfFloatArray|function encodeBlocks/.test(types));
  assert.ok(!types.includes("function pnblock_start"));
});

test("the module that decodes alone is far the smaller", (t) => {
  const sizes = ["decode", "pnblock"].map((name) => {
    const wasm = readFileSync(join(pkg, `${name}_bg.wasm`));
    const packed = brotliCompressSync(wasm).length;
    const kib = (bytes) => `${(bytes / 1024).toFixed(0)} KiB`;
    t.diagnostic(`${name}_bg.wasm: ${kib(wasm.length)}, ${kib(packed)} over brotli`);
    return packed;
  });
  assert.ok(sizes[0] * 5 < sizes[1], "the encoder is left out");
});

test("container codes name formats", () => {
  // VkFormat's and DXGI_FORMAT's own numbers, from their headers.
  const vk = {
    131: "bc1-rgb-unorm",
    132: "bc1-rgb-unorm-srgb",
    133: "bc1-rgba-unorm",
    134: "bc1-rgba-unorm-srgb",
    135: "bc2-rgba-unorm",
    136: "bc2-rgba-unorm-srgb",
    137: "bc3-rgba-unorm",
    138: "bc3-rgba-unorm-srgb",
    139: "bc4-r-unorm",
    140: "bc4-r-snorm",
    141: "bc5-rg-unorm",
    142: "bc5-rg-snorm",
    143: "bc6h-rgb-ufloat",
    144: "bc6h-rgb-float",
    145: "bc7-rgba-unorm",
    146: "bc7-rgba-unorm-srgb",
  };
  const dxgi = {
    71: "bc1-rgba-unorm",
    72: "bc1-rgba-unorm-srgb",
    74: "bc2-rgba-unorm",
    75: "bc2-rgba-unorm-srgb",
    77: "bc3-rgba-unorm",
    78: "bc3-rgba-unorm-srgb",
    80: "bc4-r-unorm",
    81: "bc4-r-snorm",
    83: "bc5-rg-unorm",
    84: "bc5-rg-snorm",
    95: "bc6h-rgb-ufloat",
    96: "bc6h-rgb-float",
    98: "bc7-rgba-unorm",
    99: "bc7-rgba-unorm-srgb",
  };
  for (const { blockFormatFromDxgi, blockFormatFromVk, blocksLength } of [pnblock, decode]) {
    for (let code = 0; code < 400; code++) {
      assert.equal(blockFormatFromVk(code), vk[code], `VkFormat ${code}`);
      assert.equal(blockFormatFromDxgi(code), dxgi[code], `DXGI_FORMAT ${code}`);
    }
    assert.equal(blockFormatFromVk(2 ** 32 - 1), undefined);
    // Each name is one the functions take.
    for (const name of Object.values(vk)) blocksLength(name, 4, 4);
  }
  const linear = Object.values(vk).filter((name) => !name.endsWith("-srgb"));
  assert.deepEqual(linear.sort(), Object.keys(FORMATS).sort());
});

test("blocksLength rounds up to whole blocks", () => {
  const { blocksLength } = pnblock;
  for (const format of Object.keys(FORMATS)) {
    const block = /^bc[14]-/.test(format) ? 8 : 16;
    assert.equal(blocksLength(format, 1, 1), block);
    assert.equal(blocksLength(format, 4, 4), block);
    assert.equal(blocksLength(format, 10, 6), 3 * 2 * block);
    assert.equal(blocksLength(format, 16384, 16384), 4096 * 4096 * block);
  }
});
