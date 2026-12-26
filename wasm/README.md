# pnblock for JavaScript

**[pnblock]'s BC texture decoders and encoders, compiled to WebAssembly.**
It decodes and encodes every BC format, BC1 to BC7, with typed options and
results.

- **Textures on any device.** Decode BC textures where the GPU can't read
  them, as on many phones, or to show what a DDS or KTX2 file holds.
- **Textures from a page.** In a worker, encode a canvas, a photo or a
  render to BC7, or a normal map to BC5, at a quarter of its memory, or
  colours to BC1 and an HDR sky to BC6H at an eighth.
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
| `pnblock` | Everything: the decoders and the encoders. | 4.6 MiB | 701 KiB |
| `pnblock/decode` | The decoders alone, with the same API. | 574 KiB | 63 KiB |

A page that only shows textures wants `pnblock/decode`, which leaves the
encoders out of what it fetches.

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

`--unstable-rdo` builds the BC7 encoder with its `rdo` option, which is still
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

`encodeBlocks` takes a format, an image's pixels, and its width and height:

```js
import init, { encodeBlocks } from "pnblock";

await init();
const { data, width, height } = context.getImageData(0, 0, canvas.width, canvas.height);
const { blocks } = encodeBlocks("bc7-rgba-unorm-srgb", data, width, height);
```

`blocks` are ready for a texture of that format. WebGPU wants a BC
texture's width and height to be multiples of 4. An image of any other size
encodes too, with the blocks at its edges fitted to the pixels there are.

Choose the format by what the image holds:

| Block format | Good for | Bytes for 4×4 pixels |
|---|---|---|
| `bc7-rgba-unorm-srgb` | Colour, with alpha or without | 16 |
| `bc7-rgba-unorm` | Linear data in three or four channels | 16 |
| `bc1-rgb-unorm-srgb` | Opaque colour, where size matters more than the last of the quality | 8 |
| `bc1-rgba-unorm-srgb` | The same with cut-outs, such as leaves or a fence | 8 |
| `bc3-rgba-unorm-srgb` | Colour with soft transparency, where BC7 can't be used | 16 |
| `bc2-rgba-unorm-srgb` | Programs that need it: its alpha has 16 steps | 16 |
| `bc5-rg-unorm`, `bc5-rg-snorm` | The X and Y of a normal map; the shader works out Z | 16 |
| `bc4-r-unorm`, `bc4-r-snorm` | One channel: roughness, occlusion, a mask, a height map | 8 |
| `bc6h-rgb-ufloat` | HDR light: a sky, a reflection probe, a lightmap | 16 |
| `bc6h-rgb-float` | HDR data that goes below 0 | 16 |

Pixels are read as RGBA, a byte for each channel, as `ImageData` holds them.
BC5 takes red and green from them, and BC4 takes red. BC6H is encoded from
[floats](#bc6h) instead. Values are encoded as they are, so a name with
`-srgb` gives the same blocks as the one without: use the one the texture
has.

A fifth argument holds the options. Every format takes `effort`:

```js
const { blocks, report } = encodeBlocks("bc5-rg-unorm", data, width, height, {
  effort: "fast",
});
```

### Which effort

An encode runs to its end before anything else on its thread does, so the
effort decides whether a page can wait for it:

| `effort` | BC7 | BC1 | BC5 | BC4 | BC6H | Good for |
|---|---|---|---|---|---|---|
| `"fastest"` | 15 to 20 ms | 2 to 3 ms | 4 to 5 ms | 2 to 3 ms | 15 to 20 ms | Textures as they load, in a worker |
| `"faster"` | 20 to 35 ms | 3 to 5 ms | 6 to 10 ms | 3 to 5 ms | 65 to 75 ms | The same, with a little time to spare |
| `"fast"` | 25 to 45 ms | 9 to 11 ms | 8 to 16 ms | 5 to 8 ms | 135 to 165 ms | Blocks encoded once and kept, as in a cache |
| `"default"` | 65 to 140 ms | 14 to 20 ms | 13 to 34 ms | 9 to 17 ms | 550 to 570 ms | Tools, where someone asked for the encode and waits for it |

These are for a 1024×1024 texture, on one thread, in Node 24 on a Ryzen 9
9950X3D. Each is the least of 40 runs: for BC7 from a colour texture to a
normal map, for BC1 over colour textures and a cut-out, for BC5 and BC4 from
a smooth map to a mask with sharp edges, and for BC6H from a smooth sky to
noise. A phone takes several times as long. If you name no effort you get
`"default"`, as in the native library.

BC3 takes about as long as BC1 and BC4 together, and BC2 about as long as
BC1. At the two lowest efforts each takes a millisecond or so more.

### BC1

BC1 holds colours in half the memory of BC7, and less closely. Which of its
names to use depends on the image's alpha:

- **`bc1-rgb-unorm-srgb`** is for an opaque image. The pixels' alpha is not
  looked at. WebGPU has no texture of this format, so create a
  `bc1-rgba-unorm-srgb` one for its blocks: they are opaque there too, unless
  they were encoded with `black`.
- **`bc1-rgba-unorm-srgb`** is for a cut-out, such as leaves or a fence. Each
  pixel becomes either opaque or transparent, by its alpha.

```js
const { blocks, report } = encodeBlocks("bc1-rgba-unorm-srgb", data, width, height, {
  metric: "perceptual",
  alphaCutoff: 64, // pixels with less alpha than this become transparent
});
console.log(`${report.psnr.toFixed(1)} dB, ${report.transparent} pixels transparent`);
```

**A transparent pixel is black**, as the format has no room for its colour.
Where the texture is filtered, that black darkens the edges of what it
shows. To avoid it, have the shader take the colours as premultiplied by
alpha, or draw only where the filtered alpha is high.

| Option | What it does |
|---|---|
| `effort` | How much work to do: the [table above](#which-effort). |
| `metric` | What counts as error, as for [BC7](#bc7): `"uniform"`, the default, `"perceptual"` for colour textures, or four weights, of which alpha's is not looked at. |
| `alphaCutoff` | For `bc1-rgba-unorm` alone: the alpha under which a pixel becomes transparent, 0 to 255. The default is 128. For a glTF material's `alphaCutoff`, give 255 times it, rounded up. |
| `black` | For `bc1-rgb-unorm` alone: lets dark pixels take the black that a block of three colours has. It helps text, outlines and other images that mix black with colours. Most images take a few percent longer, and one that is dark all over up to seven times as long at `"fastest"`. Use it only where nothing reads the texture's alpha, which is 0 at that black in a `bc1-rgba-unorm` texture. |
| `threshold` | Counts the blocks where red, green or blue decodes further than this from what it was, 0 to 255, in `report.over`. |
| `escalation` | An effort to encode those blocks again at. |
| `pixelFormat` | `"rgba8"`, the default, `"bgra8"` or `"rgb8"`. |
| `stride` | The bytes from one row to the next, where rows are padded: the `bytesPerRow` of a buffer that WebGPU copied a texture to. |
| `flipRows` | Encodes the last row first, for pixels that WebGL's `readPixels` gave. |

**The report** says how closely the blocks match the pixels:

| Field | What it is |
|---|---|
| `psnr` | The peak signal-to-noise ratio of the colours, in decibels. Higher is closer, and `Infinity` is exact. |
| `error`, `worst` | The squared error of the image, and of its worst block, as the metric counts it. |
| `pixels`, `blocks` | How many of each there were. |
| `transparent` | How many pixels became transparent. The errors leave them out. |
| `modes` | How many blocks have `four` colours, and how many `three` and black. |
| `over` | How many blocks are over the `threshold`, where one was given. |

A large image can be encoded a band of rows at a time, as [BC4 and
BC5](#bc4-and-bc5) can.

### BC2 and BC3

Both hold colours as BC1 does, with an alpha of its own for every pixel, in
as much memory as BC7. **BC7 is closer, so use it where you can.** These two
are for where you can't:

- **`bc3-rgba-unorm-srgb`** has a smooth alpha. It suits soft transparency on
  a device or in a program that doesn't read BC7, such as WebGL without the
  `EXT_texture_compression_bptc` extension.
- **`bc2-rgba-unorm-srgb`** has an alpha of 16 steps, so a smooth fade shows
  bands. It is for programs that need it.

An image with no transparency wants BC1 instead, whose colours are as close
in half the memory.

```js
const { blocks, report } = encodeBlocks("bc3-rgba-unorm-srgb", data, width, height, {
  metric: "perceptual",
  exactExtremes: true, // an alpha of 0 or 255 stays exactly that
});
console.log(`${report.psnr.toFixed(1)} dB`);
```

Colour and alpha are coded apart, so an image's alpha takes nothing from its
colours. `effort`, `escalation`, `pixelFormat`, `stride` and `flipRows` are
as for [BC1](#bc1), and these are the other options:

| Option | What it does |
|---|---|
| `metric` | What counts as error, as for [BC7](#bc7). Alpha's weight changes no fit, and counts in the report's errors. |
| `threshold` | Counts the blocks where any channel decodes further than this from what it was, 0 to 255, in `report.over`. BC2's alpha is up to 8 off by itself. |
| `ignoreClearColor` | Leaves out the colour of pixels whose alpha is 0: out of the fit, the threshold, and the report's errors. The colours that show come out closer, and a clear pixel decodes to one of its block's colours. Use it for images whose clear pixels hold colours that mean nothing. Don't use it where colours are premultiplied by alpha, as a clear pixel must stay black there. |
| `exactExtremes` | For `bc3-rgba-unorm` alone: keeps every alpha of 0 and 255 exact, for alpha testing. BC2's always are. |

BC7 has an `ignoreClearColor` too, which does less: it affects the threshold,
and leaves the fit as it is.

**The report** is [BC1's](#bc1) without `transparent` and `modes`, and its
errors and `psnr` count alpha too. BC3's also has `alphaModes`: how many
blocks' alpha took each of BC4's two modes, `eight` and `six`.

### BC4 and BC5

BC4 holds one channel. For an image with colours, `channel` says which:

```js
// The roughness of a glTF material is the green of its packed map.
const { blocks, report } = encodeBlocks("bc4-r-unorm", data, width, height, {
  channel: "green",
});
console.log(`${report.psnr.toFixed(1)} dB`);
```

Images of one or two channels are encoded too, of 8 or 16 bits. A typed
array of 16-bit or signed values says what it holds. A `Uint8Array` is read
as RGBA, so name its `pixelFormat` if it isn't:

```js
encodeBlocks("bc4-r-unorm", heights, width, height); // a Uint16Array
encodeBlocks("bc4-r-unorm", mask, width, height, { pixelFormat: "r8" }); // a Uint8Array
encodeBlocks("bc5-rg-snorm", normals, width, height); // an Int8Array of X and Y
```

| Block format | From a `Uint8Array` or `Uint8ClampedArray` | From a `Uint16Array` | From an `Int8Array` | From an `Int16Array` |
|---|---|---|---|---|
| `bc4-r-unorm` | `rgba8`, `bgra8`, `rgb8`, `r8` | `r16` | | |
| `bc4-r-snorm` | | | `r8` | `r16` |
| `bc5-rg-unorm` | `rgba8`, `bgra8`, `rgb8`, `rg8` | `rg16` | | |
| `bc5-rg-snorm` | | | `rg8` | `rg16` |

Those are the arrays that `decodeBlocks` gives. Signed values run from -127
to 127, or from -32767 to 32767, for -1 to 1.

| Option | What it does |
|---|---|
| `effort` | How much work to do: the [table above](#which-effort). |
| `channel` | The channel that `bc4-r-unorm` holds: `"red"`, the default, `"green"`, `"blue"` or `"alpha"`. |
| `exactExtremes` | Keeps every value of 0 and 1 exact, or of -1 and 1 in a signed format, for a mask or a cut-out. |
| `pixelFormat` | How the pixels are laid out: the table above. |
| `stride` | The bytes from one row to the next, where rows are padded: the `bytesPerRow` of a buffer that WebGPU copied a texture to. |
| `flipRows` | Encodes the last row first, for pixels that WebGL's `readPixels` gave. |

**The report** says how closely the blocks match the pixels:

| Field | What it is |
|---|---|
| `psnr` | The peak signal-to-noise ratio, in decibels. Higher is closer, and `Infinity` is exact. |
| `error`, `worst` | The squared error of the image, and of its worst block, in the pixels' own steps. |
| `pixels`, `blocks` | How many of each there were. |
| `modes` | How many blocks took each of the format's two modes, `eight` and `six`. A BC5 block has a mode for each channel, so BC5's add up to twice `blocks`. |

A large image can be encoded a band of rows at a time, where each band but
the last is a multiple of 4 rows. The bands' blocks, one after another, are
the whole image's.

### BC6H

BC6H holds red, green and blue as half floats, so its colours can be far
brighter than white. It has no alpha.

- **`bc6h-rgb-ufloat`** holds numbers from 0 to 65504. It is the one for
  light, which is never below 0: skies, reflection probes, lightmaps and
  glowing materials.
- **`bc6h-rgb-float`** holds numbers from -65504 to 65504, a little less
  closely. A block with numbers on both sides of 0 comes out poorly. If you
  know the least your data can be, take that away from all of it, use
  `bc6h-rgb-ufloat`, and add it again in the shader.

In WebGL both come with the `EXT_texture_compression_bptc` extension, as BC7
does.

The pixels are floats, four to a pixel, of which alpha is not looked at:

```js
// Light as linear RGBA: here a canvas's, made four times as bright.
const light = Float32Array.from(data, (value) => 4 * (value / 255) ** 2.2);
const { blocks, report } = encodeBlocks("bc6h-rgb-ufloat", light, width, height, {
  effort: "fast",
});
console.log(`${report.psnr.toFixed(1)} dB`);
```

The typed array says which floats they are, so there is no need to name
their `pixelFormat`:

| From a | It holds | `pixelFormat` |
|---|---|---|
| `Uint16Array` | Half floats as their bits, as `decodeBlocks` gives them, and WebGL's `readPixels` as `HALF_FLOAT` | `rgba16f` |
| `Float16Array`, in an engine that has it | Half floats | `rgba16f` |
| `Float32Array` | Single floats, each encoded as the half float nearest to it | `rgba32f` |

**Numbers that BC6H can't hold are changed first.** NaN becomes 0. Infinity,
and anything past 65504, becomes 65504, or -65504 below 0. In
`bc6h-rgb-ufloat` anything below 0 becomes 0.

| Option | What it does |
|---|---|
| `effort` | How much work to do: the [table above](#which-effort). |
| `pixelFormat` | `"rgba16f"` or `"rgba32f"`: the table above. |
| `stride` | The bytes from one row to the next, where rows are padded: the `bytesPerRow` of a buffer that WebGPU copied a texture to. |
| `flipRows` | Encodes the last row first, for pixels that WebGL's `readPixels` gave. |

**The report** says how closely the blocks match the pixels:

| Field | What it is |
|---|---|
| `psnr` | The peak signal-to-noise ratio, in decibels. Higher is closer, and `Infinity` is exact. Its peak is higher than any real image's, so compare it only with other encodes to BC6H. |
| `error`, `worst` | The squared error of the image, and of its worst block, in steps from one half float to the next. A step is about a thousandth of a value, so errors count alike in the dark and in the light. |
| `pixels`, `blocks` | How many of each there were. |

A large image can be encoded a band of rows at a time, as [BC4 and
BC5](#bc4-and-bc5) can.

### BC7

BC7 has options of its own. Colour textures want `metric: "perceptual"`,
which weighs error as people see it:

```js
const { blocks, report } = encodeBlocks("bc7-rgba-unorm-srgb", data, width, height, {
  effort: "fast",
  metric: "perceptual",
});
```

`encodeBc7(data, width, height, options)` is the same encode without the
format's name. It also takes pixels that run on past the image's end, which
`encodeBlocks` refuses unless they have a `stride`.

These options say how to encode:

| Option | What it does |
|---|---|
| `effort` | How much work to do: the [table above](#which-effort). |
| `metric` | What counts as error. `"uniform"`, the default, treats every channel alike, for normal maps, masks and other data. `"perceptual"` weighs colour as people see it, for colour textures. `[r, g, b, a]` weighs the channels as you say, with integers from 0 to 65535. |
| `threshold` | Counts the blocks where any channel decodes further than this from what it was, 0 to 255, in `report.over`. |
| `escalation` | An effort to encode those blocks again at. On the 44 textures measured, with a threshold of 16, `"fastest"` that escalates to `"default"` left fewer blocks over than `"default"` alone, in under a third of its time. |
| `ignoreClearColor` | Holds a pixel whose alpha is 0 to the threshold in alpha alone. Its colour still counts in the fit, unlike with [BC2 and BC3](#bc2-and-bc3)'s option of this name. |
| `exactExtremes` | Keeps every alpha of 0 and 255 exact, for alpha testing. |
| `alphaCounts` | Counts the clear, opaque and partly clear pixels, in `report.alpha`. |
| `rdo` | Chooses blocks that pack smaller, for blocks you keep in a compressed cache: `"standard"`, or `"normalMap"` for normal maps. It needs a package built with `--unstable-rdo`; without that, it throws a `PnblockError` of code `"unsupported"`. |

These say how the pixels are laid out:

| Option | What it does |
|---|---|
| `pixelFormat` | `"rgba8"`, the default, `"bgra8"` or `"rgb8"`. |
| `stride` | The bytes from one row to the next, where rows are padded: the `bytesPerRow` of a buffer that WebGPU copied a texture to. |
| `flipRows` | Encodes the last row first, for pixels that WebGL's `readPixels` gave. |
| `above` | The last row of blocks of the band above, where an image is encoded a band of rows at a time. |

**The report** says what the encode did: the squared `error` of the blocks
as they decode, the `worst` block's, the `psnr` in decibels, how many
`pixels` and `blocks` there were, and how many blocks took each of BC7's
eight `modes`. The PSNR is of all four channels, each counted by its weight,
so an opaque image's alpha counts in it unless its weight is 0. The other
counts are there only where an option asked for them.

### In a worker

The module runs on one thread, and a page can't respond while it encodes. So
encode in a worker, and start several to encode several textures at once.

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

`new Bc7Encoder` takes the options that say how to encode, and
`encoder.encode` those that say how the pixels are laid out, after the
height. The other formats have nothing to keep, so `encodeBlocks` serves a
worker as it is.

### Caches

One version of the package makes the same blocks from the same pixels and
options, on every machine. A later version may make better ones, so put
`pnblockVersion()` in a cache's keys.

## Errors

Where an image's sizes or formats don't go together, the call throws an
`Error` named `PnblockError`, whose `code` says what was wrong:

| `code` | What was wrong |
|---|---|
| `"badBlocksSize"` | The blocks are not as long as `blocksLength` gives. |
| `"badPixelFormat"` | The block format does not decode to that pixel format, or is not encoded from it or from that typed array. |
| `"badPixelsSize"` | The pixels are shorter than the image, or longer, for `encodeBlocks` with no `stride`. |
| `"badStride"` | The stride is less than a row of pixels. |
| `"badAboveSize"` | `above` is not one row of the image's blocks. |
| `"tooLarge"` | The module, or JavaScript, has no room for the image. |
| `"badOption"` | The block format does not take an option it was given, or its pixels lack the `channel` asked for. |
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
collector does, some time after the encoder becomes unreachable. Call
`free()` once, and don't use the encoder after it: it throws then, and so
does a second `free()`.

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
  the same, but for two. `"badOption"` is this package's own, and
  `PNBLOCK_NO_ENCODER` has none, as `encodeBlocks` encodes to every format.
- **Results are allocated for you**, with no padding between rows.
- **There is no merging of reports.** Where you encode an image in bands,
  each band's report is its own.
- **The FourCCs of older DDS files** are not read for you. The [list
  above](#formats) has them.

## Licence

MIT OR Apache-2.0.

[pnblock]: https://github.com/AlchemyViewer/pnblock
