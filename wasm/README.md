# pnblock for JavaScript

**[pnblock]'s BC texture decoders and its BC7 encoder, compiled to
WebAssembly.** It decodes every BC format, BC1 to BC7, and encodes BC7,
with typed options and results.

- **Textures on any device.** Decode BC textures where the GPU can't read
  them, as on many phones, or to show what a DDS or KTX2 file holds.
- **Textures from a page.** Encode a canvas, a photo or a render to BC7,
  at a quarter of its memory, in a worker.
- **WebGPU's names.** A block format is the string `createTexture` takes,
  such as `"bc7-rgba-unorm"`.
- **Same results.** It gives the native library's pixels and blocks, byte
  for byte.

## Contents

- [The two modules](#the-two-modules)
- [Building](#building)
- [Loading](#loading)
- [Decoding](#decoding)
- [Encoding](#encoding)
- [Errors](#errors)
- [Memory](#memory)
- [One module with other crates](#one-module-with-other-crates)
- [Beside the C API](#beside-the-c-api)
- [Licence](#licence)

## The two modules

| Module | What it holds | WebAssembly | Over brotli |
|---|---|---|---|
| `pnblock` | Everything: the decoders and the BC7 encoder. | 4.0 MiB | 592 KiB |
| `pnblock/decode` | The decoders alone, with the same API. | 519 KiB | 56 KiB |

A page that only shows textures wants `pnblock/decode`, which leaves the
encoder out of what it fetches.

Both use WebAssembly's 128-bit SIMD, which every current browser and
every supported version of Node has.

## Building

The package is built from the repository, not published:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <the version Cargo.lock holds> --locked
cargo xtask wasm            # writes target/wasm/pkg
cargo xtask wasm --test     # and runs its Node tests
```

`--unstable-rdo` builds the encoder with its `rdo` option, which is still
being tuned: the blocks it writes may change, or the option may go, in any
release.

`--out <dir>` writes the package somewhere else. Either way it is an npm
package of ES modules, which `npm install path/to/pkg` installs:

| Module | JavaScript | Types | WebAssembly |
|---|---|---|---|
| `pnblock` | `pnblock.js` | `pnblock.d.ts` | `pnblock_bg.wasm` |
| `pnblock/decode` | `decode.js` | `decode.d.ts` | `decode_bg.wasm` |

The types need TypeScript 5.7 or later. They document every function,
option and field.

## Loading

In a browser or a worker, or through a bundler, call the default export
once before anything else. It fetches the WebAssembly beside the
JavaScript:

```js
import init, { decodeBlocks } from "pnblock/decode";

await init();
```

`init` also takes `{ module_or_path }`, where that is a URL, a `Response`
or the module's bytes. Node reads the bytes from the package:

```js
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { initSync, decodeBlocks } from "pnblock/decode";

const wasm = createRequire(import.meta.url).resolve("pnblock/decode_bg.wasm");
initSync({ module: readFileSync(wasm) });
```

## Decoding

`decodeBlocks` takes a format, an image's blocks, and its width and height
in pixels:

```js
const image = decodeBlocks("bc7-rgba-unorm", blocks, width, height);
context.putImageData(new ImageData(image.data, width, height), 0, 0);
```

Any width and height will do: blocks at the right and bottom edges are
cropped to the image. A 1024×1024 BC7 texture takes about 1.5 ms, on the
machine the encodes [below](#which-effort) were timed on.

`blocksLength(format, width, height)` gives the number of bytes an image's
blocks take. `blocks` must be exactly that long, so cut a mip level out of
a file with `subarray`.

### Formats

Block formats go by WebGPU's names. Each decodes by default to the pixels
that a GPU without BC textures takes in their place:

| Block format | Decodes to | As a WebGPU texture | Also to |
|---|---|---|---|
| `bc1-rgba-unorm`, `bc2-rgba-unorm`, `bc3-rgba-unorm`, `bc7-rgba-unorm` | `rgba8` | `rgba8unorm` | `bgra8` |
| The same with `-srgb` | `rgba8` | `rgba8unorm-srgb` | `bgra8` |
| `bc4-r-unorm` | `r8` | `r8unorm` | `r16`, `r32f`, `rgba8`, `bgra8` |
| `bc4-r-snorm` | `r8` | `r8snorm` | `r16`, `r32f` |
| `bc5-rg-unorm` | `rg8` | `rg8unorm` | `rg16`, `rg32f`, `rgba8`, `bgra8` |
| `bc5-rg-snorm` | `rg8` | `rg8snorm` | `rg16`, `rg32f` |
| `bc6h-rgb-ufloat`, `bc6h-rgb-float` | `rgba16f` | `rgba16float` | `rgba32f` |

- **BC1 without alpha** is `bc1-rgb-unorm`, or `bc1-rgb-unorm-srgb`. WebGPU
  has no such format, so these two names are this package's own, and
  `createTexture` wants the `bc1-rgba-unorm` ones in their place. The two
  differ in blocks of three colours and black, whose black is opaque
  without alpha and transparent with it.
- **sRGB values are given as stored.** An `-srgb` format decodes to the
  same bytes as its linear one, and the curve is left to the GPU or the
  canvas.
- **BC4 and BC5 hold more than 8 bits a channel.** Ask for `r16` or `rg16`
  to keep them.

Files name formats by number. `blockFormatFromVk` reads a KTX2 file's
`vkFormat`, and `blockFormatFromDxgi` a DDS file's `DXGI_FORMAT`. Each
gives `undefined` for a code that names no BC format.

```js
const format = blockFormatFromVk(vkFormat); // from the KTX2 file's header
if (format === undefined) throw new Error(`not a BC texture: ${vkFormat}`);

if (device.features.has("texture-compression-bc")) {
  // The GPU reads the blocks as they are.
} else {
  const { data, pixelFormat, channels } = decodeBlocks(format, level, width, height);
}
```

A DDS file holds a `DXGI_FORMAT` where its FourCC is `DX10`. An older one's
FourCC is the format itself: `DXT1` is `"bc1-rgba-unorm"`, `DXT3`
`"bc2-rgba-unorm"`, `DXT5` `"bc3-rgba-unorm"`, `ATI1` or `BC4U`
`"bc4-r-unorm"`, and `ATI2` or `BC5U` `"bc5-rg-unorm"`.

### Options and results

| Option | What it does |
|---|---|
| `pixelFormat` | The pixels to decode to, from the table above. |
| `profile` | Whose rounding BC1 to BC5 decode by: `"exact"`, the default, or `"amd"`, `"intel"`, `"nvidia"` or `"apple"`, to show the values that vendor's GPUs give. |
| `flipRows` | Gives the last row first, as OpenGL and WebGL have it. |

The result has the image's `width`, `height`, `pixelFormat` and
`channels`, and its pixels in `data`, in rows with no padding. The pixel
format says which typed array `data` is, and TypeScript knows it once
`pixelFormat` is checked:

| Pixel format | `data` |
|---|---|
| `rgba8`, `bgra8` | `Uint8ClampedArray`, which `ImageData` takes for `rgba8` |
| `r8`, `rg8` | `Uint8ClampedArray`, or `Int8Array` for a signed block format |
| `r16`, `rg16` | `Uint16Array`, or `Int16Array` for a signed block format |
| `rgba16f` | `Uint16Array` of half floats' bits, as WebGPU and WebGL take them |
| `r32f`, `rg32f`, `rgba32f` | `Float32Array` |

## Encoding

`encodeBc7` takes RGBA pixels, as `ImageData` holds them, with their width
and height:

```js
import init, { encodeBc7 } from "pnblock";

await init();
const { data, width, height } = context.getImageData(0, 0, canvas.width, canvas.height);
const { blocks, report } = encodeBc7(data, width, height, {
  effort: "fast",
  metric: "perceptual",
});
```

`blocks` are ready for a `"bc7-rgba-unorm"` texture, or for a
`"bc7-rgba-unorm-srgb"` one where the pixels are sRGB colour, as a canvas's
usually are. They take 16 bytes for every 4×4 pixels. WebGPU wants a BC
texture's width and height to be multiples of 4.

### Which effort

An encode runs to its end before anything else on its thread does, so the
effort decides whether a page can wait for it:

| `effort` | 1024×1024 texture | Good for |
|---|---|---|
| `"fastest"` | 15 to 20 ms | Textures as they load, in a worker |
| `"faster"` | 20 to 35 ms | The same, with a little time to spare |
| `"fast"` | 25 to 45 ms | Blocks encoded once and kept, as in a cache |
| `"default"` | 65 to 140 ms | Tools, where someone asked for the encode and waits for it |

Each is the least of 40 runs on one thread, from a colour texture to a
normal map, in Node 24 on a Ryzen 9 9950X3D. A phone takes several times as
long. If you name no effort you get `"default"`, as in the native library.

### In a worker

A `Bc7Encoder` keeps its options and its working memory from one encode to
the next, which suits a worker that encodes many textures. It makes the
blocks `encodeBc7` does, and saves each encode a few microseconds, which
only the smallest images notice:

```js
// encoder.js
import init, { Bc7Encoder } from "pnblock";

const ready = init().then(() => new Bc7Encoder({ effort: "fastest", metric: "perceptual" }));

self.onmessage = async ({ data: { id, pixels, width, height } }) => {
  const encoder = await ready;
  const { blocks, report } = encoder.encode(pixels, width, height);
  self.postMessage({ id, blocks, report }, [blocks.buffer]);
};
```

```js
const worker = new Worker(new URL("./encoder.js", import.meta.url), { type: "module" });
worker.onmessage = ({ data: { id, blocks } }) => upload(id, blocks);
worker.postMessage({ id, pixels, width, height }, [pixels.buffer]);
```

The module runs on one thread. To encode several textures at once, start
several workers.

### Options

These say how to encode. `encodeBc7` takes them, and so does `new
Bc7Encoder`:

| Option | What it does |
|---|---|
| `effort` | How much work to do: the [table above](#which-effort). |
| `metric` | What counts as error. `"uniform"`, the default, treats every channel alike, for normal maps, masks and other data. `"perceptual"` weighs colour as people see it, for colour textures. `[r, g, b, a]` weighs the channels as you say, with integers from 0 to 65535. |
| `threshold` | Counts the blocks where any channel decodes further than this from what it was, 0 to 255, in `report.over`. |
| `escalation` | An effort to encode those blocks again at. `"fastest"` that escalates to `"default"` leaves about as few blocks over as `"default"` does, in under a third of its time. |
| `ignoreClearColor` | Holds a pixel whose alpha is 0 to the threshold in alpha alone. |
| `exactExtremes` | Keeps every alpha of 0 and 255 exact, for alpha testing. |
| `alphaCounts` | Counts the clear, opaque and partly clear pixels, in `report.alpha`. |
| `rdo` | Chooses blocks that pack smaller, for blocks you keep in a compressed cache: `"standard"`, or `"normalMap"` for normal maps. It needs a package built with `--unstable-rdo`; without that, it throws a `PnblockError` of code `"unsupported"`. |

These say how an image's pixels are laid out. `encodeBc7` takes them
beside the others, and `encoder.encode` after the height:

| Option | What it does |
|---|---|
| `pixelFormat` | `"rgba8"`, the default, `"bgra8"` or `"rgb8"`. |
| `stride` | The bytes from one row to the next, where rows are padded: the `bytesPerRow` of a buffer that WebGPU copied a texture to. |
| `flipRows` | Encodes the last row first, for pixels that WebGL's `readPixels` gave. |
| `above` | The last row of blocks of the band above, where an image is encoded a band of rows at a time. |

**The report** says what the encode did: the squared `error` of the blocks
as they decode, the `worst` block's, how many `pixels` and `blocks` there
were, and how many blocks took each of BC7's eight `modes`. The other
counts are there only where an option asked for them.

**Caches.** One version of the package makes the same blocks from the same
pixels and options, on every machine. A later version may make better
ones, so put `pnblockVersion()` in a cache's keys.

## Errors

Where an image's sizes or formats don't go together, the call throws an
`Error` named `PnblockError`, whose `code` says what was wrong:

| `code` | What was wrong |
|---|---|
| `"badBlocksSize"` | The blocks are not as long as `blocksLength` gives. |
| `"badPixelFormat"` | The block format does not decode to that pixel format. |
| `"badPixelsSize"` | The pixels are shorter than the image. |
| `"badStride"` | The stride is less than a row of pixels. |
| `"badAboveSize"` | `above` is not one row of the image's blocks. |
| `"tooLarge"` | The module has no room for the image. |
| `"unsupported"` | The package was built without `rdo`, which an option asks for. |

An argument or an option that is wrong by itself throws a `TypeError`
where its type is wrong, or a `RangeError` where its value is. An unknown
option is a `TypeError` too, so a misspelt one never goes unnoticed.

The blocks themselves are never at fault: any bytes decode to something.

A panic in the module, a bug in pnblock, throws a
`WebAssembly.RuntimeError` and logs its message to the console. The module
may be left in a broken state, so load it again after one.

## Memory

Every result is an ordinary JavaScript object with memory of its own, so
its arrays can be kept, or moved to another thread.

A `Bc7Encoder` holds about 260 KB inside the module. `free()` releases it,
as does leaving a `using` declaration's scope. Otherwise the garbage
collector does, some time after the encoder becomes unreachable.

The module's own memory grows to hold the largest image it is given, with
its blocks, and WebAssembly never gives memory back while the module
lives. Run it in a worker, and end the worker, to give it back after a
very large image.

## One module with other crates

An application that uses several Rust libraries' bindings can build them
into one module, from a crate of its own that depends on each and
re-exports them:

```rust
pub use pnblock_wasm::*;
```

wasm-bindgen refuses two crates that export the same name, so this
package's names keep clear of those of pnj2k's, whose textures it often
encodes.

## Beside the C API

The package does what pnblock's C API does, except for what has no meaning
in JavaScript:

- **Errors are thrown**, rather than returned as statuses. The codes are
  the same.
- **Results are allocated for you**, with no padding between rows.
- **There is no merging of reports.** Where you encode an image in bands,
  each band's report is its own.
- **The FourCCs of older DDS files** are not read for you. The [list
  above](#formats) has them.

## Licence

MIT OR Apache-2.0.

[pnblock]: https://github.com/AlchemyViewer/pnblock
