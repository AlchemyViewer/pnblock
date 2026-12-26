// What the tests share: the package, loaded from PNBLOCK_WASM_PKG or
// target/wasm/pkg, and the cases that digests.txt holds.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const pkg =
  process.env.PNBLOCK_WASM_PKG ??
  fileURLToPath(new URL("../../target/wasm/pkg", import.meta.url));

/**
 * Whether the package's encoder has RDO, which `cargo xtask wasm
 * --unstable-rdo` builds it with and says in PNBLOCK_WASM_RDO.
 */
export const RDO = process.env.PNBLOCK_WASM_RDO === "1";

/** Loads the package's module `name`: "pnblock" or "decode". */
export async function load(name) {
  const module = await import(pathToFileURL(join(pkg, `${name}.js`)).href);
  module.initSync({ module: readFileSync(join(pkg, `${name}_bg.wasm`)) });
  return module;
}

/**
 * The digests of what the Rust API gives for the cases below, by the name
 * of each. digests.rs, which holds them too, writes them.
 */
export const digests = new Map(
  readFileSync(new URL("digests.txt", import.meta.url), "utf8")
    .trimEnd()
    .split("\n")
    .map((line) => line.split(": ")),
);

/** The test images' size, whose last blocks reach past both edges. */
export const WIDTH = 125;
export const HEIGHT = 67;

/** Every block format but the sRGB ones, with what it decodes to. */
const COLOR = ["rgba8", "bgra8"];
export const FORMATS = {
  "bc1-rgb-unorm": COLOR,
  "bc1-rgba-unorm": COLOR,
  "bc2-rgba-unorm": COLOR,
  "bc3-rgba-unorm": COLOR,
  "bc4-r-unorm": ["r8", ...COLOR, "r16", "r32f"],
  "bc4-r-snorm": ["r8", "r16", "r32f"],
  "bc5-rg-unorm": ["rg8", ...COLOR, "rg16", "rg32f"],
  "bc5-rg-snorm": ["rg8", "rg16", "rg32f"],
  "bc6h-rgb-ufloat": ["rgba16f", "rgba32f"],
  "bc6h-rgb-float": ["rgba16f", "rgba32f"],
  "bc7-rgba-unorm": COLOR,
};

/** What each format, but for BC7, is encoded from. */
export const COLORS = ["rgba8", "bgra8", "rgb8"];
export const SOURCES = {
  "bc1-rgb-unorm": COLORS,
  "bc1-rgba-unorm": COLORS,
  "bc2-rgba-unorm": COLORS,
  "bc3-rgba-unorm": COLORS,
  "bc4-r-unorm": [...COLORS, "r8", "r16"],
  "bc4-r-snorm": ["r8", "r16"],
  "bc5-rg-unorm": [...COLORS, "rg8", "rg16"],
  "bc5-rg-snorm": ["rg8", "rg16"],
  "bc6h-rgb-ufloat": ["rgba16f", "rgba32f"],
  "bc6h-rgb-float": ["rgba16f", "rgba32f"],
};

/** Whether `format` holds numbers below 0. */
export const isSigned = (format) => /-(snorm|float)$/.test(format);

export const PROFILES = ["exact", "amd", "intel", "nvidia", "apple"];
export const EFFORTS = ["fastest", "faster", "fast", "default"];

/**
 * Every option an encode takes, by the name digests.rs gives the case: the
 * cases with `rdo` where the package has it.
 */
const EVERY_OPTION = {
  plain: {},
  perceptual: { metric: "perceptual" },
  "light weights": { metric: [30, 59, 11, 100] },
  "heavy weights": { metric: [299, 587, 114, 1000] },
  "no alpha": { metric: [1, 1, 1, 0] },
  rdo: { rdo: "standard" },
  "rdo of a normal map": { rdo: "normalMap" },
  threshold: { threshold: 16 },
  escalation: { threshold: 16, escalation: "default" },
  "clear colour ignored": { threshold: 16, ignoreClearColor: true },
  "alpha counts": { alphaCounts: true },
  "exact extremes": { exactExtremes: true },
  "every option": {
    metric: "perceptual",
    rdo: "standard",
    threshold: 16,
    escalation: "fast",
    ignoreClearColor: true,
    alphaCounts: true,
    exactExtremes: true,
  },
};
export const OPTIONS = Object.fromEntries(
  Object.entries(EVERY_OPTION).filter(([, options]) => RDO || !("rdo" in options)),
);

/** The options that BC1, BC2 and BC3 do not share, by their cases' names. */
const OWN_OPTIONS = {
  "bc1-rgb-unorm": { black: { black: true } },
  "bc1-rgba-unorm": { "alpha cutoff": { alphaCutoff: 200 } },
  "bc2-rgba-unorm": { "clear colour ignored": { ignoreClearColor: true } },
  "bc3-rgba-unorm": {
    "clear colour ignored": { ignoreClearColor: true },
    "exact extremes": { exactExtremes: true },
  },
};

/**
 * Every option that an encode of `format`, one of `SOURCES`, takes from
 * `pixelFormat`, by the name digests.rs gives the case. It holds none of
 * BC1, BC2 or BC3 by the perceptual metric.
 */
export function blockOptions(format, pixelFormat) {
  const own = OWN_OPTIONS[format];
  if (own) {
    const metric = [30, 59, 11, 100];
    return {
      plain: {},
      "light weights": { metric },
      "heavy weights": { metric: [299, 587, 114, 1000] },
      threshold: { threshold: 8 },
      escalation: { threshold: 8, escalation: "default" },
      ...own,
      "every option": Object.assign(
        { metric, threshold: 8, escalation: "fast" },
        ...Object.values(own),
      ),
    };
  }
  const options = { plain: {} };
  if (format.startsWith("bc6h")) return options;
  options["exact extremes"] = { exactExtremes: true };
  if (format === "bc4-r-unorm" && COLORS.includes(pixelFormat)) {
    for (const channel of ["green", "blue", "alpha"]) options[channel] = { channel };
  }
  return options;
}

/** Marsaglia's xorshift of 32 bits, as an unsigned integer each time. */
function random(seed) {
  let s = seed;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return s >>> 0;
  };
}

/** FNV-1a of `bytes`, 64 bits in hexadecimal. */
export function digest(bytes) {
  // In two halves, as a product of either and the prime, 2^40 + 0x1b3, is
  // exact in a number where the whole one is not.
  let high = 0xcbf29ce4;
  let low = 0x84222325;
  for (const byte of bytes) {
    low = (low ^ byte) >>> 0;
    const product = low * 0x1b3;
    high = (high * 0x1b3 + Math.floor(product / 2 ** 32) + low * 0x100) % 2 ** 32;
    low = product % 2 ** 32;
  }
  return [high, low].map((half) => half.toString(16).padStart(8, "0")).join("");
}

/** The bytes of a typed array, whatever it holds. */
export function bytesOf(array) {
  return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

/** Random blocks for an image of `format`, as digests.rs makes them. */
export function blocks(format) {
  const next = random(0x2545f491);
  const size = /^bc[14]-/.test(format) ? 8 : 16;
  const count = Math.ceil(WIDTH / 4) * Math.ceil(HEIGHT / 4);
  const made = Uint8Array.from({ length: count * size }, () => next() >>> 24);
  for (let n = 0; n < count; n++) {
    const at = n * size;
    if (format.startsWith("bc6h")) {
      made[at] = (made[at] & 0xe0) | n % 32;
    } else if (format.startsWith("bc7")) {
      made[at] = (made[at] << (n % 9 + 1)) | (1 << n % 9);
    }
  }
  return made;
}

/** The image digests.rs encodes: blocks of every kind, in RGBA. */
export function image() {
  const next = random(0x9e3779b9);
  const pixels = new Uint8Array(WIDTH * HEIGHT * 4);
  for (let y = 0, at = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++, at += 4) {
      const n = next();
      const noise = [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, n >>> 24];
      const [column, row] = [x >> 2, y >> 2];
      const r = x * 2 + (noise[0] & 3);
      const g = y * 3 + (noise[1] & 3);
      const b = x + y + (noise[2] & 3);
      let pixel = [r, g, b, 255];
      switch ((column + 3 * row) % 8) {
        case 1:
          pixel[3] = (x + 2 * y) % 3 === 0 ? 0 : 255;
          break;
        case 2:
          pixel[3] = x * 16 + y * 8;
          break;
        case 3:
          pixel = [column * 7, row * 11, 90, [255, 0, 96][column % 3]];
          break;
        case 4:
          pixel = [noise[0], noise[1], noise[2], 255];
          break;
        case 5:
          pixel = [g, g, g, 255];
          break;
        case 6:
          pixel = (x ^ y) & 1 ? [20, 130, 240, 255] : [200, 30, 60, 255];
          break;
        case 7:
          pixel = column % 2 ? noise : [noise[0], noise[1], noise[2], 0];
          break;
      }
      pixels.set(pixel, at);
    }
  }
  return pixels;
}

/**
 * The bits of a half float, from 16 bits that count up from the least to the
 * greatest: from 0, or where it is `signed` from below 0. The furthest from 0
 * are infinity and NaN.
 */
function half(value, signed) {
  if (!signed) return value >> 1;
  return value & 0x8000 ? value & 0x7fff : value ^ 0xffff;
}

/**
 * The bits of a single float with the sign, exponent and mantissa of the half
 * float `bits`, and `low` below its last bit. Where that is infinity or NaN,
 * this is a number too large for a half float.
 */
function single(bits, low) {
  const sign = bits & 0x8000 ? 2 ** 31 : 0;
  return sign + (bits & 0x7fff) * 2 ** 13 + low * 2 ** 5 + 112 * 2 ** 23;
}

/**
 * The RGBA image `rgba` as pixels of `pixelFormat`, for blocks that are
 * `signed` or not, in the typed array that holds them: digests.rs's
 * `converted`. Half floats are their bits, in a `Uint16Array`.
 */
export function converted(rgba, pixelFormat, signed = false) {
  const values = [];
  for (let at = 0; at < rgba.length; at += 4) {
    const [r, g, b, a] = rgba.subarray(at, at + 4);
    switch (pixelFormat) {
      case "rgba8":
        values.push(r, g, b, a);
        break;
      case "bgra8":
        values.push(b, g, r, a);
        break;
      case "rgb8":
        values.push(r, g, b);
        break;
      case "r8":
        values.push(r);
        break;
      case "rg8":
        values.push(r, g);
        break;
      case "r16":
        values.push((r << 8) | b);
        break;
      case "rg16":
        values.push((r << 8) | b, (g << 8) | a);
        break;
      case "rgba16f":
      case "rgba32f": {
        const wide = [(r << 8) | g, (g << 8) | b, (b << 8) | a, (a << 8) | r];
        const bits = wide.map((value) => half(value, signed));
        values.push(...(pixelFormat === "rgba16f" ? bits : bits.map((bits) => single(bits, a))));
        break;
      }
    }
  }
  if (pixelFormat === "rgba16f") return Uint16Array.from(values);
  if (pixelFormat === "rgba32f") return new Float32Array(Uint32Array.from(values).buffer);
  if (pixelFormat.endsWith("16")) {
    return signed ? Int16Array.from(values, (v) => v - 32768) : Uint16Array.from(values);
  }
  return signed ? Int8Array.from(values, (v) => v - 128) : Uint8Array.from(values);
}

/**
 * The blocks of an encode to `format`, one of `SOURCES`, and its report, as
 * digests.rs lays them out.
 */
export function encodedBlocksBytes(format, encoded) {
  return format in OWN_OPTIONS ? encodedColorsBytes(encoded) : encodedValuesBytes(encoded);
}

function encodedColorsBytes({ blocks, report }) {
  const { error, worst, pixels, transparent, modes, alphaModes, over } = report;
  // Those that the format's report has.
  const counts = [
    error,
    worst,
    pixels,
    transparent,
    report.blocks,
    modes?.four,
    modes?.three,
    alphaModes?.eight,
    alphaModes?.six,
  ].filter((count) => count !== undefined);
  const bytes = new Uint8Array(blocks.length + 8 * (counts.length + 2) + 1);
  const view = new DataView(bytes.buffer);
  bytes.set(blocks);
  let at = blocks.length;
  view.setFloat64(at, report.psnr, true);
  at += 8;
  for (const count of counts) {
    view.setBigUint64(at, BigInt(count), true);
    at += 8;
  }
  view.setUint8(at, over === undefined ? 0 : 1);
  view.setBigUint64(at + 1, BigInt(over ?? 0), true);
  return bytes;
}

/** BC4's, BC5's and BC6H's, whose errors are floats. */
function encodedValuesBytes({ blocks, report }) {
  const floats = [report.error, report.worst, report.psnr];
  const counts = [report.pixels, report.blocks];
  // BC6H's report has none.
  if (report.modes) counts.push(report.modes.eight, report.modes.six);
  const bytes = new Uint8Array(blocks.length + 8 * (floats.length + counts.length));
  const view = new DataView(bytes.buffer);
  bytes.set(blocks);
  let at = blocks.length;
  for (const float of floats) {
    view.setFloat64(at, float, true);
    at += 8;
  }
  for (const count of counts) {
    view.setBigUint64(at, BigInt(count), true);
    at += 8;
  }
  return bytes;
}

/** BC7 blocks and the report of their encode, as digests.rs lays them out. */
export function encodedBytes({ blocks, report }) {
  const sums = [report.error, report.worst, report.pixels, ...report.modes];
  const counts = [
    report.over,
    report.alpha?.clear,
    report.alpha?.opaque,
    report.alpha?.partial,
    report.rewritten,
  ];
  const bytes = new Uint8Array(blocks.length + 8 * sums.length + 9 * counts.length);
  const view = new DataView(bytes.buffer);
  bytes.set(blocks);
  let at = blocks.length;
  for (const sum of sums) {
    view.setBigUint64(at, BigInt(sum), true);
    at += 8;
  }
  for (const count of counts) {
    view.setUint8(at, count === undefined ? 0 : 1);
    view.setBigUint64(at + 1, BigInt(count ?? 0), true);
    at += 9;
  }
  return bytes;
}

/** `rows` of `stride` bytes, the last first. */
export function flipped(bytes, rows) {
  const stride = bytes.length / rows;
  const turned = new bytes.constructor(bytes.length);
  for (let y = 0; y < rows; y++) {
    turned.set(bytes.subarray(y * stride, (y + 1) * stride), (rows - 1 - y) * stride);
  }
  return turned;
}
