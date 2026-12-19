// The package's TypeScript types, checked by `tsc` and never run: calls that
// must compile, and beside `@ts-expect-error` calls that must not.

import init, {
  Bc7Encoder,
  blockFormatFromDxgi,
  blockFormatFromVk,
  blocksLength,
  decodeBlocks,
  encodeBc7,
  initSync,
  pnblockVersion,
} from "pnblock";
import type {
  Bc7EncodeOptions,
  Bc7Options,
  Bc7Report,
  BlockFormat,
  BlockPixelFormat,
  DecodedBlocks,
  EncodedBc7,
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

export function refusals(error: unknown): PnblockErrorCode | undefined {
  if (error instanceof Error && error.name === "PnblockError") {
    return (error as PnblockError).code;
  }
  return undefined;
}
