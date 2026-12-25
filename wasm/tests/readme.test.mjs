// The README's examples: each runs as a module of its own, beside the package
// installed as `pnblock`, with stand-ins for what the text around it has at
// hand and for what a browser has and Node has not. An example that names
// anything else fails, so a new one may need its own here.

import assert from "node:assert/strict";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { pathToFileURL } from "node:url";

import { load, pkg } from "./common.mjs";

const readme = readFileSync(new URL("../README.md", import.meta.url), "utf8");
const examples = [...readme.matchAll(/^```js\r?\n(.*?)^```\r?$/gms)].map((match) => ({
  code: match[1],
  line: readme.slice(0, match.index).split("\n").length,
}));

const folder = mkdtempSync(join(tmpdir(), "pnblock-readme-"));
after(() => rmSync(folder, { recursive: true, force: true }));
cpSync(pkg, join(folder, "node_modules", "pnblock"), { recursive: true });
writeFileSync(join(folder, "package.json"), '{ "type": "module" }');
// An example whose first line names its file is written under that name, for
// the others to find.
for (const example of examples) {
  const name = example.code.match(/^\/\/ (\S+\.js)\r?\n/)?.[1] ?? `line-${example.line}.js`;
  example.url = pathToFileURL(join(folder, name)).href;
  writeFileSync(new URL(example.url), example.code);
}

const { blockFormatFromVk, decodeBlocks, encodeBlocks } = await load("pnblock");

/** The size of every image here, whose last blocks reach past both edges. */
const [WIDTH, HEIGHT] = [30, 18];

/** Numbers from 0 to 255, as many as an image of `channels` channels has. */
const ramp = (channels) =>
  Array.from({ length: WIDTH * HEIGHT * channels }, (_, n) => (n * 37) % 256);

/** Node's `fetch` reads no file, and `init()` loads the module by one. */
async function fetchFile(url) {
  const headers = { "content-type": "application/wasm" };
  return new Response(readFileSync(new URL(url)), { headers });
}

/** A worker on this thread: its module's `self` is the one global here. */
class Worker {
  constructor(url, { type }) {
    assert.equal(type, "module");
    this.loaded = import(url);
  }

  async postMessage(message, transfer) {
    const data = structuredClone(message, { transfer });
    await this.loaded;
    globalThis.self.postMessage = (answer, moved) =>
      this.onmessage({ data: structuredClone(answer, { transfer: moved }) });
    await globalThis.self.onmessage({ data });
  }
}

/** Puts every stand-in in place anew, and gives what the examples hand back. */
function standIns() {
  const data = new Uint8ClampedArray(ramp(4));
  const { blocks } = encodeBlocks("bc7-rgba-unorm", data, WIDTH, HEIGHT, { effort: "fastest" });
  const got = {};
  got.uploaded = new Promise((resolve) => {
    got.upload = (...given) => resolve(given);
  });
  Object.assign(globalThis, {
    fetch: fetchFile,
    // The module's functions, which most examples use without importing them
    // again.
    blockFormatFromVk,
    decodeBlocks,
    encodeBlocks,
    // An image and its blocks.
    width: WIDTH,
    height: HEIGHT,
    data,
    pixels: new Uint8Array(data),
    blocks,
    heights: new Uint16Array(ramp(1)),
    mask: new Uint8Array(ramp(1)),
    normals: new Int8Array(ramp(2)),
    // A KTX2 file's header and level, for a GPU without BC.
    vkFormat: 145,
    level: blocks,
    device: { features: new Set() },
    // A canvas.
    canvas: { width: WIDTH, height: HEIGHT },
    context: {
      getImageData: () => ({ data, width: WIDTH, height: HEIGHT }),
      putImageData: (image) => (got.shown = image),
    },
    ImageData: class {
      constructor(pixels, width, height) {
        assert.equal(pixels.length, 4 * width * height);
        assert.ok(pixels instanceof Uint8ClampedArray);
      }
    },
    // A worker, and what it does with its answer.
    self: globalThis.self ?? {},
    Worker,
    id: 7,
    upload: got.upload,
  });
  return got;
}

test("the README has its examples", () => {
  assert.equal(examples.length, readme.match(/^```js\r?$/gm).length);
  assert.ok(examples.length > 0);
});

for (const { code, line, url } of examples) {
  test(`the example at line ${line} of the README runs`, async (t) => {
    const got = standIns();
    const lines = [];
    t.mock.method(console, "log", (text) => lines.push(text));
    await import(url);
    assert.equal(lines.length, code.match(/console\.log/g)?.length ?? 0);
    for (const text of lines) assert.match(text, /^\d+\.\d dB(, \d+ pixels transparent)?$/);
    if (code.includes("putImageData")) assert.ok(got.shown);
    if (code.includes("new Worker")) {
      const [id, blocks] = await got.uploaded;
      assert.equal(id, 7);
      assert.equal(blocks.length, 16 * Math.ceil(WIDTH / 4) * Math.ceil(HEIGHT / 4));
    }
  });
}
