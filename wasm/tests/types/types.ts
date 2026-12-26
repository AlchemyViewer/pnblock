// The package's TypeScript types, checked by `tsc` and never run: calls that
// must compile, and beside `@ts-expect-error` calls that must not.

import init, {
  Bc7Encoder,
  blockFormatFromDxgi,
  blockFormatFromVk,
  blocksLength,
  decodeBlocks,
  encodeBc7,
  encodeBlocks,
  initSync,
  pnblockVersion,
} from "pnblock";
import type {
  Bc1EncodeOptions,
  Bc1Report,
  Bc1RgbEncodeOptions,
  Bc1RgbaEncodeOptions,
  Bc2EncodeOptions,
  Bc2Report,
  Bc3EncodeOptions,
  Bc3Report,
  Bc6hEncodeOptions,
  Bc6hReport,
  Bc7EncodeOptions,
  Bc4EncodeOptions,
  Bc5EncodeOptions,
  Bc7Options,
  Bc7Report,
  BlockEffort,
  BlockEncodeFormat,
  BlockEncodes,
  BlockFormat,
  BlockMetric,
  BlockPixelFormat,
  ChannelsReport,
  DecodedBlocks,
  EncodedBc1,
  EncodedBc2,
  EncodedBc3,
  EncodedBc6h,
  EncodedBc7,
  EncodedChannels,
  HalfFloatArray,
  PnblockError,
  PnblockErrorCode,
} from "pnblock";
import initDecode, { decodeBlocks as decodeAlone } from "pnblock/decode";
import * as decodeModule from "pnblock/decode";

/** Compiles where `A` and `B` are the same type. */
type Same<A, B> =
  (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : never;
const same = <A, B>(_: Same<A, B>): void => {};

declare const bytes: Uint8Array;
declare const clamped: Uint8ClampedArray;

export async function loads(): Promise<void> {
  await init();
  await init({ module_or_path: new URL("pnblock_bg.wasm", "https://example.com") });
  await initDecode();
  initSync({ module: bytes as Uint8Array<ArrayBuffer> });
  const version: string = pnblockVersion();
  void version;
}

// Every block format but BC1 without alpha is one of WebGPU's, so that a
// name read from a file goes to `createTexture` as it is.
type OfWebGpu = Exclude<BlockFormat, `bc1-rgb-${string}`>;
same<OfWebGpu, Extract<GPUTextureFormat, `bc${string}`>>(true);

export function formats(code: number): number {
  const vk = blockFormatFromVk(code);
  same<typeof vk, BlockFormat | undefined>(true);
  // @ts-expect-error: the code may name no format.
  blocksLength(vk, 4, 4);
  // @ts-expect-error: not a format's name.
  blocksLength("bc7", 4, 4);
  const dxgi = blockFormatFromDxgi(code);
  return dxgi === undefined ? 0 : blocksLength(dxgi, 4, 4);
}

// Checking the pixel format says which array holds the pixels, and the
// arrays are ones the web's own types take.
export function shows(image: DecodedBlocks, context: CanvasRenderingContext2D): void {
  const { width, height } = image;
  switch (image.pixelFormat) {
    case "rgba8":
    case "bgra8":
      context.putImageData(new ImageData(image.data, width, height), 0, 0);
      break;
    case "r8":
    case "rg8":
      same<typeof image.data, Uint8ClampedArray<ArrayBuffer> | Int8Array<ArrayBuffer>>(true);
      break;
    case "r16":
    case "rg16":
      same<typeof image.data, Uint16Array<ArrayBuffer> | Int16Array<ArrayBuffer>>(true);
      break;
    case "rgba16f":
      same<typeof image.data, Uint16Array<ArrayBuffer>>(true);
      break;
    default:
      same<typeof image.pixelFormat, "rgba32f" | "r32f" | "rg32f">(true);
      same<typeof image.data, Float32Array<ArrayBuffer>>(true);
  }
  same<DecodedBlocks["pixelFormat"], BlockPixelFormat>(true);
}

export function decodes(device: GPUDevice, texture: GPUTexture): void {
  const image = decodeBlocks("bc7-rgba-unorm", bytes, 4, 4, {
    pixelFormat: "rgba8",
    profile: "amd",
    flipRows: true,
  });
  device.queue.writeTexture({ texture }, image.data, { bytesPerRow: 16 }, [4, 4]);
  decodeBlocks("bc1-rgb-unorm-srgb", clamped, 4, 4);
  decodeBlocks("bc4-r-snorm", bytes, 4, 4, null);
  same<typeof decodeAlone, typeof decodeModule.decodeBlocks>(true);
  // @ts-expect-error: a misspelt option.
  decodeBlocks("bc7-rgba-unorm", bytes, 4, 4, { flipRow: true });
  // @ts-expect-error: the encoder's pixels alone.
  decodeBlocks("bc7-rgba-unorm", bytes, 4, 4, { pixelFormat: "rgb8" });
  // @ts-expect-error: not an array of bytes.
  decodeBlocks("bc7-rgba-unorm", new Uint16Array(8), 4, 4);
  // @ts-expect-error: the module that decodes alone has no encoder.
  void decodeModule.encodeBc7;
  // @ts-expect-error: nor this one.
  void decodeModule.encodeBlocks;
}

export async function encodes(canvas: ImageData): Promise<Response> {
  const all: Required<Bc7EncodeOptions> = {
    effort: "fastest",
    metric: [30, 59, 11, 100],
    rdo: "normalMap",
    threshold: 16,
    escalation: "default",
    ignoreClearColor: true,
    alphaCounts: true,
    exactExtremes: true,
    pixelFormat: "bgra8",
    stride: 1024,
    flipRows: true,
    above: bytes,
  };
  const { blocks, report } = encodeBc7(canvas.data, canvas.width, canvas.height, all);
  same<typeof report, Bc7Report>(true);
  const clear: number | undefined = report.alpha?.clear;
  void clear;

  const options: Bc7Options = { metric: "perceptual", effort: "fast" };
  using encoder = new Bc7Encoder(options);
  const encoded = encoder.encode(bytes, 4, 4, { stride: 16 });
  same<typeof encoded, EncodedBc7>(true);
  encoder.free();

  const weights = [1, 1, 1, 0] as const;
  new Bc7Encoder({ metric: weights });
  // @ts-expect-error: a weight for each of the four channels.
  new Bc7Encoder({ metric: [1, 1, 1] });
  // @ts-expect-error: a yardstick the package leaves out.
  new Bc7Encoder({ effort: "reference" });
  // @ts-expect-error: an image's option, not an encoder's.
  new Bc7Encoder({ stride: 16 });
  // @ts-expect-error: an encoder's option, not an image's.
  encoder.encode(bytes, 4, 4, { effort: "fast" });
  // @ts-expect-error: the count is there only where it was asked for.
  const over: number = report.over;
  void over;

  return new Response(blocks);
}

// The format says which pixels and options an encode takes, and what it
// gives.
export function encodesAny(canvas: ImageData, file: BlockFormat): void {
  const { data, width, height } = canvas;
  const color = encodeBlocks("bc7-rgba-unorm-srgb", data, width, height, {
    metric: "perceptual",
    effort: "fast",
  });
  same<typeof color, EncodedBc7>(true);

  const all: Required<Bc4EncodeOptions> = {
    effort: "fastest",
    pixelFormat: "bgra8",
    channel: "green",
    exactExtremes: true,
    stride: 1024,
    flipRows: true,
  };
  const roughness = encodeBlocks("bc4-r-unorm", data, width, height, all);
  same<typeof roughness, EncodedChannels>(true);
  same<typeof roughness.report, ChannelsReport>(true);
  const { psnr, modes } = roughness.report;
  const counted: number = psnr + modes.eight + modes.six;
  void counted;
  void new Response(roughness.blocks);

  // What both kinds of BC1 take, and what each adds.
  const shared: Required<Bc1EncodeOptions> = {
    effort: "fastest",
    metric: [30, 59, 11, 0],
    threshold: 16,
    escalation: "default",
    pixelFormat: "bgra8",
    stride: 1024,
    flipRows: true,
  };
  const opaque: Required<Bc1RgbEncodeOptions> = { ...shared, black: true };
  const cutOut: Required<Bc1RgbaEncodeOptions> = { ...shared, alphaCutoff: 64 };
  const wall = encodeBlocks("bc1-rgb-unorm-srgb", data, width, height, opaque);
  same<typeof wall, EncodedBc1>(true);
  same<typeof wall.report, Bc1Report>(true);
  const { transparent, modes: colors } = wall.report;
  const inModes: number = transparent + colors.four + colors.three;
  void inModes;
  void new Response(wall.blocks);
  encodeBlocks("bc1-rgb-unorm", bytes, 4, 4, shared);
  encodeBlocks("bc1-rgba-unorm", clamped, 4, 4, cutOut);
  encodeBlocks("bc1-rgba-unorm-srgb", data, width, height, { metric: "perceptual" });
  // @ts-expect-error: the count is there only where it was asked for.
  const over: number = wall.report.over;
  void over;
  // @ts-expect-error: BC1 without alpha makes no pixel transparent.
  encodeBlocks("bc1-rgb-unorm", data, width, height, { alphaCutoff: 64 });
  // @ts-expect-error: with alpha, black is transparent.
  encodeBlocks("bc1-rgba-unorm", data, width, height, { black: true });
  // @ts-expect-error: BC1 is encoded from bytes.
  encodeBlocks("bc1-rgba-unorm", new Uint16Array(64), 4, 4);
  // @ts-expect-error: and from colours.
  encodeBlocks("bc1-rgba-unorm", bytes, 4, 4, { pixelFormat: "r8" });
  // @ts-expect-error: BC7's option.
  encodeBlocks("bc1-rgba-unorm", data, width, height, { exactExtremes: true });
  // @ts-expect-error: a transparent pixel of BC1 has no colour.
  encodeBlocks("bc1-rgba-unorm", data, width, height, { ignoreClearColor: true });

  // BC2, and what BC3 adds.
  const stepped: Required<Bc2EncodeOptions> = { ...shared, ignoreClearColor: true };
  const smooth: Required<Bc3EncodeOptions> = { ...stepped, exactExtremes: true };
  const older = encodeBlocks("bc2-rgba-unorm-srgb", data, width, height, stepped);
  same<typeof older, EncodedBc2>(true);
  same<typeof older.report, Bc2Report>(true);
  void new Response(older.blocks);
  const glass = encodeBlocks("bc3-rgba-unorm-srgb", data, width, height, smooth);
  same<typeof glass, EncodedBc3>(true);
  same<typeof glass.report, Bc3Report>(true);
  const { alphaModes } = glass.report;
  const byAlpha: number = older.report.psnr + alphaModes.eight + alphaModes.six;
  void byAlpha;
  void new Response(glass.blocks);
  encodeBlocks("bc2-rgba-unorm", bytes, 4, 4, { pixelFormat: "rgb8" });
  encodeBlocks("bc3-rgba-unorm", clamped, 4, 4, { metric: "perceptual" });
  // @ts-expect-error: the count is there only where it was asked for.
  const further: number = glass.report.over;
  void further;
  // @ts-expect-error: BC2's alpha of 0 and 255 is always exact.
  encodeBlocks("bc2-rgba-unorm", data, width, height, { exactExtremes: true });
  // @ts-expect-error: and has no modes.
  void older.report.alphaModes;
  // @ts-expect-error: neither makes a pixel transparent by a cutoff.
  encodeBlocks("bc3-rgba-unorm", data, width, height, { alphaCutoff: 64 });
  // @ts-expect-error: nor counts such pixels.
  void glass.report.transparent;
  // @ts-expect-error: nor has black beside three colours.
  encodeBlocks("bc2-rgba-unorm", data, width, height, { black: true });
  // @ts-expect-error: BC3 is encoded from bytes.
  encodeBlocks("bc3-rgba-unorm", new Uint16Array(64), 4, 4);
  // @ts-expect-error: and from colours.
  encodeBlocks("bc3-rgba-unorm", bytes, 4, 4, { pixelFormat: "r8" });
  // @ts-expect-error: BC7's option.
  encodeBlocks("bc3-rgba-unorm", data, width, height, { alphaCounts: true });

  encodeBlocks("bc4-r-unorm", new Uint16Array(16), 4, 4);
  encodeBlocks("bc4-r-snorm", new Int16Array(16), 4, 4, { pixelFormat: "r16" });
  encodeBlocks("bc5-rg-unorm", data, width, height, null);
  encodeBlocks("bc5-rg-snorm", new Int8Array(32), 4, 4, { exactExtremes: true });
  // @ts-expect-error: signed blocks are encoded from signed values.
  encodeBlocks("bc5-rg-snorm", data, width, height);
  // @ts-expect-error: and unsigned ones from unsigned values.
  encodeBlocks("bc4-r-unorm", new Int8Array(16), 4, 4);
  // @ts-expect-error: BC7 is encoded from bytes.
  encodeBlocks("bc7-rgba-unorm", new Uint16Array(64), 4, 4);
  // @ts-expect-error: BC5 always holds red and green.
  encodeBlocks("bc5-rg-unorm", data, width, height, { channel: "green" });
  // @ts-expect-error: signed pixels have no colours to choose from.
  encodeBlocks("bc4-r-snorm", new Int8Array(16), 4, 4, { channel: "green" });
  // @ts-expect-error: BC7's option.
  encodeBlocks("bc4-r-unorm", data, width, height, { metric: "perceptual" });
  // @ts-expect-error: BC4's option.
  encodeBlocks("bc7-rgba-unorm", data, width, height, { channel: "alpha" });
  // @ts-expect-error: BC4 is not encoded from two channels.
  encodeBlocks("bc4-r-unorm", bytes, 4, 4, { pixelFormat: "rg8" });
  // @ts-expect-error: a yardstick the package leaves out.
  encodeBlocks("bc4-r-unorm", data, width, height, { effort: "reference" });

  // BC6H, from half floats or single ones.
  const lit: Required<Bc6hEncodeOptions> = {
    effort: "fastest",
    pixelFormat: "rgba32f",
    stride: 2048,
    flipRows: true,
  };
  const sky = encodeBlocks("bc6h-rgb-ufloat", new Float32Array(64), 4, 4, lit);
  same<typeof sky, EncodedBc6h>(true);
  same<typeof sky.report, Bc6hReport>(true);
  const { error, worst } = sky.report;
  const summed: number = sky.report.psnr + error + worst + sky.report.pixels + sky.report.blocks;
  void summed;
  void new Response(sky.blocks);
  encodeBlocks("bc6h-rgb-float", new Uint16Array(64), 4, 4, { pixelFormat: "rgba16f" });
  encodeBlocks("bc6h-rgb-float", new Float16Array(64), 4, 4, null);
  const half: HalfFloatArray = new Float16Array(64);
  encodeBlocks("bc6h-rgb-ufloat", half, 4, 4);
  // @ts-expect-error: a `Float16Array` alone, not the bits of one.
  const bits: HalfFloatArray = new Uint16Array(64);
  void bits;
  // What a decode gives goes straight back in.
  const decoded = decodeBlocks("bc6h-rgb-float", bytes, 4, 4);
  if (decoded.pixelFormat === "rgba16f" || decoded.pixelFormat === "rgba32f") {
    const { data: floats, pixelFormat } = decoded;
    encodeBlocks("bc6h-rgb-float", floats, 4, 4, { pixelFormat });
  }
  // @ts-expect-error: BC6H is encoded from floats.
  encodeBlocks("bc6h-rgb-ufloat", data, width, height);
  // @ts-expect-error: signed or not.
  encodeBlocks("bc6h-rgb-float", new Int16Array(64), 4, 4);
  // @ts-expect-error: and of four channels.
  encodeBlocks("bc6h-rgb-ufloat", new Uint16Array(32), 4, 4, { pixelFormat: "rg16" });
  // @ts-expect-error: BC7's option.
  encodeBlocks("bc6h-rgb-ufloat", new Uint16Array(64), 4, 4, { metric: "perceptual" });
  // @ts-expect-error: BC4's and BC5's.
  encodeBlocks("bc6h-rgb-ufloat", new Uint16Array(64), 4, 4, { exactExtremes: true });
  // @ts-expect-error: a yardstick the package leaves out.
  encodeBlocks("bc6h-rgb-float", new Uint16Array(64), 4, 4, { effort: "reference" });
  // @ts-expect-error: no block is counted by its mode.
  void sky.report.modes;
  // @ts-expect-error: BC7 is encoded from bytes.
  encodeBlocks("bc7-rgba-unorm", new Float32Array(64), 4, 4);

  // Every format has an encoder, whatever a file is in.
  encodeBlocks(file, data, width, height);
  same<BlockEncodeFormat, BlockFormat>(true);

  // A format chosen as the program runs takes what is common to its choices.
  const effort: BlockEffort = "fast";
  const format = width > 512 ? "bc7-rgba-unorm" : "bc5-rg-unorm";
  const either = encodeBlocks(format, data, width, height, { effort });
  same<typeof either, EncodedBc7 | EncodedChannels>(true);
  same<typeof either.report.psnr, number>(true);
  // @ts-expect-error: only one of the two has it.
  void either.report.over;
  const metric: BlockMetric = "perceptual";
  const small = width > 512 ? "bc1-rgb-unorm" : "bc7-rgba-unorm";
  const colored = encodeBlocks(small, data, width, height, { effort, metric });
  same<typeof colored, EncodedBc1 | EncodedBc7>(true);
  const options: BlockEncodes["bc5-rg-unorm"]["options"] = { flipRows: true };
  same<typeof options, Bc5EncodeOptions>(true);
}

export function refusals(error: unknown): PnblockErrorCode | undefined {
  if (error instanceof Error && error.name === "PnblockError") {
    return (error as PnblockError).code;
  }
  return undefined;
}
