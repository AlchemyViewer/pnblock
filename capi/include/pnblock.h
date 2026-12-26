/* SPDX-License-Identifier: MIT OR Apache-2.0 */

/*
 * pnblock: decoders and encoders for BC1 to BC7.
 *
 * ABI
 *   Check pnblock_abi_version() == PNBLOCK_ABI_VERSION once, before any
 *   other call. The structs' layouts are those of 64-bit targets.
 *
 * Structs
 *   Every struct opens with struct_size, which the caller sets to sizeof
 *   the struct before passing it, whether the library reads it or fills
 *   it: zero the struct, then set struct_size, and every field has its
 *   default. A struct_size from another header is taken where it is a
 *   multiple of 8, as every sizeof is, from the struct's size in the
 *   first ABI that had it up to 4096. The memory there must be as long as
 *   struct_size says. What lies past the fields this library knows must
 *   be zero in a struct it reads, and is written zero in one it fills.
 *   Fields named reserved must be zero, and the library writes them zero.
 *   Fields that hold an enumeration's value are uint32_t, and so is
 *   pnblock_status, so that a program never holds a value outside an
 *   enumeration's range.
 *
 * Failures
 *   A call that can fail returns a pnblock_status, PNBLOCK_OK being 0,
 *   which names the argument that was wrong: there is no message to fetch
 *   but pnblock_status_message's description of it. Every pointer is
 *   checked for NULL, every struct_size and reserved field, and every size
 *   and stride against the image it describes, before anything is written;
 *   a pointer that is not NULL must be valid. No panic crosses the
 *   boundary: a bug inside the library returns PNBLOCK_INTERNAL. The
 *   library aborts where the system fails to give it working memory, and
 *   on a bug too where an application builds it into a library of its own
 *   with panic = "abort", which leaves nothing to catch.
 *
 * Memory and threads
 *   The library keeps no pointer it is handed past the call, and starts no
 *   threads but a pool's. Its objects are pnblock_bc7_scratch and
 *   pnblock_pool, each freed with its _free function on any thread. One
 *   call uses a scratch at a time, so a program makes one for each thread
 *   that encodes; any number of encodes share a pool. Every other call may
 *   run on any number of threads at once. Memory a call is handed to read
 *   must not be written until it returns. Memory it is handed to write can
 *   be as malloc gives it: the library reads none of what it held.
 *
 * Pools
 *   An encode given a pool spreads over the pool's threads and the calling
 *   thread, and returns once the pool's threads have taken up all of its
 *   work. So it must not be called where the pool's threads are waiting for
 *   the calling thread, on a lock or the like. A library built without its
 *   `parallel` feature has the pool's functions too, but its pools encode
 *   on the calling thread alone.
 *
 * The encoders
 *   A library built without its `encode` feature has the decoders alone. It
 *   has no pnblock_encode and no pnblock_encodes_from, and none of the
 *   functions named pnblock_s3tc_, pnblock_rgtc_, pnblock_bc6h_,
 *   pnblock_bc7_ or pnblock_pool_.
 */

#ifndef PNBLOCK_H
#define PNBLOCK_H

/* Generated from capi/ by `cargo xtask header`; do not edit. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/**
 * The version of the ABI this library implements.
 *
 * The ABI is every struct's layout, and every function's, constant's and
 * status's meaning.
 *
 * It increases with every change that would break a program built against
 * an earlier header. Adding a function, a constant, an enumeration value, a
 * status, or a field in a struct's `reserved` bytes or at its end, which
 * `struct_size` tells apart, does not.
 */
#define PNBLOCK_ABI_VERSION 1

/**
 * `pnblock_bc7_settings.flags`: count the blocks that decode further than
 * `threshold` from the pixels, in `pnblock_bc7_report.over`.
 */
#define PNBLOCK_BC7_THRESHOLD (1 << 0)

/**
 * `pnblock_bc7_settings.flags`: hold a pixel whose alpha is 0 to the
 * threshold in alpha alone.
 *
 * The blocks still hold its colour, and the report counts it. For BC2 and
 * BC3, `PNBLOCK_S3TC_IGNORE_CLEAR_COLOR` leaves it out of those too.
 */
#define PNBLOCK_BC7_IGNORE_CLEAR_COLOR (1 << 1)

/**
 * `pnblock_bc7_settings.flags`: count the pixels by their alpha, in
 * `pnblock_bc7_report`'s `alpha_` fields.
 */
#define PNBLOCK_BC7_ALPHA_COUNTS (1 << 2)

/**
 * `pnblock_bc7_settings.flags`: decode every pixel whose alpha is 0 or 255
 * to exactly that, for alpha testing.
 */
#define PNBLOCK_BC7_EXACT_EXTREMES (1 << 3)

/**
 * `counted` of a `pnblock_bc7_report` and of a `pnblock_s3tc_report`: `over`
 * was counted.
 */
#define PNBLOCK_COUNTED_OVER (1 << 0)

/**
 * `pnblock_bc7_report.counted`: the `alpha_` fields were counted.
 */
#define PNBLOCK_COUNTED_ALPHA (1 << 1)

/**
 * `pnblock_bc7_report.counted`: `rewritten` was counted.
 */
#define PNBLOCK_COUNTED_REWRITTEN (1 << 2)

/**
 * `pnblock_rgtc_settings.flags`: decode every value that is the least or
 * the greatest its format has to exactly that, for masks and cut-outs.
 *
 * Those are 0 and 1, or -1 and 1 for a signed format. Other values in the
 * same blocks may be a little further off.
 */
#define PNBLOCK_RGTC_EXACT_EXTREMES (1 << 0)

/**
 * `pnblock_s3tc_settings.flags`: count the blocks that decode further than
 * `threshold` from the pixels, in `pnblock_s3tc_report.over`.
 */
#define PNBLOCK_S3TC_THRESHOLD (1 << 0)

/**
 * `pnblock_s3tc_settings.flags`: make the pixels whose alpha is under
 * `alpha_cutoff` transparent, in place of those under 128.
 *
 * It applies to `PNBLOCK_FORMAT_BC1_RGBA`, and changes nothing for the other
 * formats.
 */
#define PNBLOCK_S3TC_ALPHA_CUTOFF (1 << 1)

/**
 * `pnblock_s3tc_settings.flags`: let dark pixels take the format's black,
 * which leaves a block's three colours to its brighter pixels.
 *
 * It helps where blocks mix black with other colours: text, outlines, or
 * the dark background of an atlas. Most textures take a few percent longer
 * to encode, and one that is dark all over up to seven times as long at the
 * fastest effort.
 *
 * Use it only where nothing reads the texture's alpha: in BC1 with alpha
 * the same black is transparent, and Direct3D has only BC1 with alpha.
 *
 * It applies to `PNBLOCK_FORMAT_BC1_RGB`, and changes nothing for the other
 * formats.
 */
#define PNBLOCK_S3TC_BLACK (1 << 2)

/**
 * `pnblock_s3tc_settings.flags`: decode every pixel whose alpha is 0 or 255
 * to exactly that, for alpha testing.
 *
 * Without it, such a pixel may decode a little off where that serves its
 * block better. With it, other alphas in the same blocks may be a little
 * further off.
 *
 * It applies to `PNBLOCK_FORMAT_BC3`, and changes nothing for the other
 * formats, which always keep 0 and 255 exact.
 */
#define PNBLOCK_S3TC_EXACT_EXTREMES (1 << 3)

/**
 * `pnblock_s3tc_settings.flags`: leave the colour of every pixel whose alpha
 * is 0 out of the blocks' colours, of the threshold and of the report.
 *
 * The pixels that show come out closer, and a clear pixel decodes to one of
 * its block's colours. It suits a texture whose clear pixels hold colours
 * that mean nothing, as many image editors leave them.
 *
 * Do not use it for a texture whose colours are premultiplied by alpha.
 * There a clear pixel must stay black, or its colour is added to what lies
 * behind it.
 *
 * It does more than `PNBLOCK_BC7_IGNORE_CLEAR_COLOR`, which leaves the
 * colour out of the threshold alone.
 *
 * It applies to `PNBLOCK_FORMAT_BC2` and `PNBLOCK_FORMAT_BC3`, and changes
 * nothing for BC1, whose transparent pixels have no colour.
 */
#define PNBLOCK_S3TC_IGNORE_CLEAR_COLOR (1 << 4)

/**
 * `flags` of a decode and of an encode: the first row of pixels in memory
 * is the image's last, as OpenGL stores an image.
 */
#define PNBLOCK_FLIP_ROWS (1 << 0)

/**
 * A block format.
 */
enum pnblock_format
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * None: what a container's code the library does not know gives.
   */
  PNBLOCK_FORMAT_NONE = 0,
  /**
   * BC1 without alpha, 8 bytes a block: the black of a block of three
   * colours is opaque.
   */
  PNBLOCK_FORMAT_BC1_RGB = 1,
  /**
   * BC1 with 1-bit alpha: that black is transparent.
   */
  PNBLOCK_FORMAT_BC1_RGBA = 2,
  /**
   * BC2: BC1's colours and 4 bits of alpha a pixel, 16 bytes a block.
   */
  PNBLOCK_FORMAT_BC2 = 3,
  /**
   * BC3: BC1's colours and alpha coded as BC4, 16 bytes a block.
   */
  PNBLOCK_FORMAT_BC3 = 4,
  /**
   * BC4, unsigned: one channel, 8 bytes a block.
   */
  PNBLOCK_FORMAT_BC4_UNORM = 5,
  /**
   * BC4, signed.
   */
  PNBLOCK_FORMAT_BC4_SNORM = 6,
  /**
   * BC5, unsigned: two channels, 16 bytes a block.
   */
  PNBLOCK_FORMAT_BC5_UNORM = 7,
  /**
   * BC5, signed.
   */
  PNBLOCK_FORMAT_BC5_SNORM = 8,
  /**
   * BC6H, unsigned: RGB as half floats, 16 bytes a block.
   */
  PNBLOCK_FORMAT_BC6H_UFLOAT = 9,
  /**
   * BC6H, signed.
   */
  PNBLOCK_FORMAT_BC6H_SFLOAT = 10,
  /**
   * BC7: RGBA, 16 bytes a block.
   */
  PNBLOCK_FORMAT_BC7 = 11,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum pnblock_format pnblock_format;
#else
typedef uint32_t pnblock_format;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * How pixels are laid out.
 *
 * Channels are in the order the name gives them. Values wider than a byte
 * are little-endian, and need no alignment.
 */
enum pnblock_pixel_format
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * None, which no call takes.
   */
  PNBLOCK_PIXELS_NONE = 0,
  /**
   * One channel of 8 bits.
   */
  PNBLOCK_PIXELS_R8 = 1,
  /**
   * Two channels of 8 bits.
   */
  PNBLOCK_PIXELS_RG8 = 2,
  /**
   * Red, green and blue of 8 bits. Encodes read it, and no format decodes
   * to it.
   */
  PNBLOCK_PIXELS_RGB8 = 3,
  /**
   * Red, green, blue and alpha of 8 bits.
   */
  PNBLOCK_PIXELS_RGBA8 = 4,
  /**
   * Blue, green, red and alpha of 8 bits.
   */
  PNBLOCK_PIXELS_BGRA8 = 5,
  /**
   * One channel of 16 bits.
   */
  PNBLOCK_PIXELS_R16 = 6,
  /**
   * Two channels of 16 bits.
   */
  PNBLOCK_PIXELS_RG16 = 7,
  /**
   * Four half floats.
   */
  PNBLOCK_PIXELS_RGBA16F = 8,
  /**
   * Four floats.
   */
  PNBLOCK_PIXELS_RGBA32F = 9,
  /**
   * One float.
   */
  PNBLOCK_PIXELS_R32F = 10,
  /**
   * Two floats.
   */
  PNBLOCK_PIXELS_RG32F = 11,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum pnblock_pixel_format pnblock_pixel_format;
#else
typedef uint32_t pnblock_pixel_format;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Whether a container's code for a format marks its values as sRGB.
 *
 * A decode gives the values as stored either way.
 */
enum pnblock_transfer
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * The values as stored.
   */
  PNBLOCK_TRANSFER_LINEAR = 0,
  /**
   * sRGB-encoded colour: an `_SRGB` format.
   */
  PNBLOCK_TRANSFER_SRGB = 1,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum pnblock_transfer pnblock_transfer;
#else
typedef uint32_t pnblock_transfer;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Whose rounding BC1 to BC5 decode by.
 *
 * Their specifications leave it to the decoder. BC6H and BC7 are exact, and
 * decode the same under each, except that a BC7 block in the reserved mode
 * has an alpha of 255 as Apple's GPUs and of 0 as the others.
 */
enum pnblock_profile
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Each exact value, rounded once to the output.
   */
  PNBLOCK_PROFILE_EXACT = 0,
  /**
   * As Intel's GPUs.
   */
  PNBLOCK_PROFILE_INTEL = 1,
  /**
   * As AMD's GPUs.
   */
  PNBLOCK_PROFILE_AMD = 2,
  /**
   * As NVIDIA's GPUs.
   */
  PNBLOCK_PROFILE_NVIDIA = 3,
  /**
   * As Apple's GPUs.
   */
  PNBLOCK_PROFILE_APPLE = 4,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum pnblock_profile pnblock_profile;
#else
typedef uint32_t pnblock_profile;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * How much work an encode does for its quality, the least first.
 *
 * 0, in a call or in a struct's field, is `PNBLOCK_EFFORT_DEFAULT`.
 */
enum pnblock_effort
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * The quickest, for textures as they stream in.
   */
  PNBLOCK_EFFORT_FASTEST = 1,
  /**
   * A little slower and a little better, for a thread with time to spare.
   */
  PNBLOCK_EFFORT_FASTER = 2,
  /**
   * For blocks written once and read many times, as in a disk cache.
   */
  PNBLOCK_EFFORT_FAST = 3,
  /**
   * For a build step, where an image is encoded once for everyone.
   */
  PNBLOCK_EFFORT_DEFAULT = 4,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum pnblock_effort pnblock_effort;
#else
typedef uint32_t pnblock_effort;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * A channel of an image's pixels.
 */
enum pnblock_channel
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Red.
   */
  PNBLOCK_CHANNEL_RED = 0,
  /**
   * Green.
   */
  PNBLOCK_CHANNEL_GREEN = 1,
  /**
   * Blue.
   */
  PNBLOCK_CHANNEL_BLUE = 2,
  /**
   * Alpha. It is 255 at every pixel of `PNBLOCK_PIXELS_RGB8`.
   */
  PNBLOCK_CHANNEL_ALPHA = 3,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum pnblock_channel pnblock_channel;
#else
typedef uint32_t pnblock_channel;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * How an encode counts error.
 */
enum pnblock_metric
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * Squared error, every channel alike.
   */
  PNBLOCK_METRIC_UNIFORM = 0,
  /**
   * Squared error weighted as colour is seen, for colour textures. Data,
   * such as normal maps and masks, wants `PNBLOCK_METRIC_UNIFORM`.
   */
  PNBLOCK_METRIC_PERCEPTUAL = 1,
  /**
   * Squared error, each channel's by the `weights` of the settings.
   */
  PNBLOCK_METRIC_WEIGHTS = 2,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum pnblock_metric pnblock_metric;
#else
typedef uint32_t pnblock_metric;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * Whether an encode chooses its blocks again for their size once a general
 * compressor has packed them, for a disk cache, and at what trade.
 *
 * RDO is still being tuned. It needs a library built with the `unstable-rdo`
 * feature: without it, an encode that asks for it fails with
 * `PNBLOCK_UNSUPPORTED`. The blocks it writes, and whether a library offers
 * it at all, may change in any release.
 */
enum pnblock_rdo
#if defined(__cplusplus) || __STDC_VERSION__ >= 202311L
  : uint32_t
#endif // defined(__cplusplus) || __STDC_VERSION__ >= 202311L
 {
  /**
   * It does not.
   */
  PNBLOCK_RDO_NONE = 0,
  /**
   * The trade for any image but a normal map.
   */
  PNBLOCK_RDO_STANDARD = 1,
  /**
   * The trade for normal maps, which keeps more of their angles.
   */
  PNBLOCK_RDO_NORMAL_MAP = 2,
};
#ifndef __cplusplus
#if __STDC_VERSION__ >= 202311L
typedef enum pnblock_rdo pnblock_rdo;
#else
typedef uint32_t pnblock_rdo;
#endif // __STDC_VERSION__ >= 202311L
#endif // __cplusplus

/**
 * The encoder's working memory, about 260 KB, made by
 * `pnblock_bc7_scratch_new`.
 *
 * Keeping it between encodes saves setting it up for each, and keeps an
 * encode to about 50 KB of stack. One encode uses it at a time.
 */
typedef struct pnblock_bc7_scratch pnblock_bc7_scratch;

/**
 * Threads that encodes spread over, made by `pnblock_pool_new`.
 *
 * Any number of threads may encode on one pool at once, and share its
 * threads. It is freed once, on any thread, with `pnblock_pool_free`.
 */
typedef struct pnblock_pool pnblock_pool;

/**
 * What a call gives: `PNBLOCK_OK`, or what was wrong.
 *
 * Every failure but `PNBLOCK_INTERNAL` is found before anything is written.
 */
typedef uint32_t pnblock_status;

/**
 * An image's pixels, to write: the fields of `pnblock_pixels`.
 *
 * Only the pixels are written. Bytes between the end of one row and the
 * start of the next are left as they were.
 */
typedef struct pnblock_pixels_mut {
  /**
   * `sizeof(pnblock_pixels_mut)`.
   */
  size_t struct_size;
  /**
   * The first pixel of the first row in memory.
   */
  uint8_t *data;
  /**
   * The bytes at `data`: at least what `pnblock_pixels_size` gives.
   */
  size_t size;
  /**
   * Bytes from one row to the next; 0 for rows packed together.
   */
  size_t stride;
  /**
   * The image's width in pixels.
   */
  uint32_t width;
  /**
   * The image's height in pixels.
   */
  uint32_t height;
  /**
   * A `pnblock_pixel_format`.
   */
  uint32_t format;
  /**
   * Zero.
   */
  uint32_t reserved;
} pnblock_pixels_mut;

/**
 * How to decode. Zeros are the defaults.
 */
typedef struct pnblock_decode_params {
  /**
   * `sizeof(pnblock_decode_params)`.
   */
  size_t struct_size;
  /**
   * A `pnblock_profile`.
   */
  uint32_t profile;
  /**
   * `PNBLOCK_FLIP_ROWS`, or 0.
   */
  uint32_t flags;
} pnblock_decode_params;

/**
 * An image's pixels, to read.
 *
 * Rows start `stride` bytes apart. The last row needs only its own pixels,
 * and no row's bytes past its pixels are read.
 */
typedef struct pnblock_pixels {
  /**
   * `sizeof(pnblock_pixels)`.
   */
  size_t struct_size;
  /**
   * The first pixel of the first row in memory.
   */
  const uint8_t *data;
  /**
   * The bytes at `data`: at least what `pnblock_pixels_size` gives.
   */
  size_t size;
  /**
   * Bytes from one row to the next; 0 for rows packed together.
   */
  size_t stride;
  /**
   * The image's width in pixels.
   */
  uint32_t width;
  /**
   * The image's height in pixels.
   */
  uint32_t height;
  /**
   * A `pnblock_pixel_format`.
   */
  uint32_t format;
  /**
   * Zero.
   */
  uint32_t reserved;
} pnblock_pixels;

/**
 * What `pnblock_encode`, `pnblock_s3tc_encode`, `pnblock_rgtc_encode` and
 * `pnblock_bc6h_encode` take beside the image and its settings. Zeros are the
 * defaults.
 */
typedef struct pnblock_encode_params {
  /**
   * `sizeof(pnblock_encode_params)`.
   */
  size_t struct_size;
  /**
   * A pool from `pnblock_pool_new` whose threads the encode spreads
   * over, or NULL to encode on the caller's thread alone.
   *
   * The call returns once the pool's threads have taken up all of its
   * work. So don't give it a pool whose threads are waiting for the
   * calling thread, on a lock or the like, as they can be in a callback
   * of other work on the same threads: neither would go on.
   */
  const struct pnblock_pool *pool;
  /**
   * `PNBLOCK_FLIP_ROWS`, or 0.
   */
  uint32_t flags;
  /**
   * Zero.
   */
  uint32_t reserved;
} pnblock_encode_params;

/**
 * How to encode BC6H.
 *
 * `format` must be set. Zero in `effort` is `PNBLOCK_EFFORT_DEFAULT`.
 */
typedef struct pnblock_bc6h_settings {
  /**
   * `sizeof(pnblock_bc6h_settings)`.
   */
  size_t struct_size;
  /**
   * The blocks' `pnblock_format`: `PNBLOCK_FORMAT_BC6H_UFLOAT`, which
   * holds numbers from 0 to 65,504, or `PNBLOCK_FORMAT_BC6H_SFLOAT`, which
   * holds them from -65,504 to 65,504.
   *
   * Use the unsigned one for light, which it holds a little more precisely.
   */
  uint32_t format;
  /**
   * A `pnblock_effort`, or 0 for the default.
   */
  uint32_t effort;
} pnblock_bc6h_settings;

/**
 * What an encode did.
 *
 * Errors are in steps of a half float: from one half float to the next is
 * one step, near 0 and at 65,504 alike. A step is about a thousandth of the
 * value, so an error counts by how large it is beside the value it is in.
 * Only under 0.00006 are the steps all of one size. Each red, green and blue
 * is compared with what its block decodes to, and one that the format cannot
 * hold as the number that was encoded in its place.
 *
 * No function merges two reports. The library adds the errors up as whole
 * numbers and rounds the sum once, so sums of these fields can differ from
 * the whole image's report in their last digits.
 */
typedef struct pnblock_bc6h_report {
  /**
   * `sizeof(pnblock_bc6h_report)`.
   */
  size_t struct_size;
  /**
   * The squared error of every value, summed: a pixel's red, green and
   * blue.
   */
  double error;
  /**
   * The same of the block with the most.
   */
  double worst;
  /**
   * The peak signal-to-noise ratio in decibels: higher is closer. It is
   * infinite where the error is 0.
   *
   * The peak is 65,535 steps of a half float, the usual one for encodes of
   * half floats. No image reaches it, so the number is only good beside
   * others like it.
   */
  double psnr;
  /**
   * The pixels encoded, which the error is over.
   */
  uint64_t pixels;
  /**
   * The blocks encoded.
   */
  uint64_t blocks;
} pnblock_bc6h_report;

/**
 * How to encode BC7.
 *
 * Zeros are the defaults: `PNBLOCK_EFFORT_DEFAULT`, every channel counted
 * alike, and nothing counted but the error.
 */
typedef struct pnblock_bc7_settings {
  /**
   * `sizeof(pnblock_bc7_settings)`.
   */
  size_t struct_size;
  /**
   * A `pnblock_effort`, or 0 for the default.
   */
  uint32_t effort;
  /**
   * A `pnblock_metric`.
   */
  uint32_t metric;
  /**
   * With `PNBLOCK_METRIC_WEIGHTS`, what a unit of squared error counts for
   * in red, green, blue and alpha. All 0 is refused.
   */
  uint16_t weights[4];
  /**
   * A `pnblock_rdo`.
   */
  uint32_t rdo;
  /**
   * 0, or the `pnblock_effort` that encodes the blocks over the threshold
   * again: each new block is kept where it is within the threshold, or
   * where its error is less. Without `PNBLOCK_BC7_THRESHOLD` it changes
   * nothing.
   */
  uint32_t escalation;
  /**
   * With `PNBLOCK_BC7_THRESHOLD`, the most a channel may differ, 0 to 255.
   */
  uint32_t threshold;
  /**
   * `PNBLOCK_BC7_THRESHOLD`, `PNBLOCK_BC7_IGNORE_CLEAR_COLOR`,
   * `PNBLOCK_BC7_ALPHA_COUNTS` and `PNBLOCK_BC7_EXACT_EXTREMES`, or 0.
   */
  uint32_t flags;
} pnblock_bc7_settings;

/**
 * What one encode takes beside its settings. Zeros are the defaults.
 */
typedef struct pnblock_bc7_encode_params {
  /**
   * `sizeof(pnblock_bc7_encode_params)`.
   */
  size_t struct_size;
  /**
   * Working memory kept from one encode to the next, or NULL to set it up
   * on the stack, which takes up to about 230 KB. With a pool, the calling
   * thread uses it, and the pool's threads set up their own on their
   * stacks.
   */
  struct pnblock_bc7_scratch *scratch;
  /**
   * Where the pixels are a band of a larger image, the last row of blocks
   * of the band above, which `pnblock_rdo` chooses beside; NULL at the
   * image's top.
   */
  const uint8_t *above;
  /**
   * The bytes at `above`: 0, or one row of the image's blocks.
   */
  size_t above_size;
  /**
   * `PNBLOCK_FLIP_ROWS`, or 0.
   */
  uint32_t flags;
  /**
   * Zero.
   */
  uint32_t reserved;
  /**
   * A pool from `pnblock_pool_new` whose threads the encode spreads
   * over, or NULL to encode on the caller's thread alone.
   *
   * The call returns once the pool's threads have taken up all of its
   * work. So don't give it a pool whose threads are waiting for the
   * calling thread, on a lock or the like, as they can be in a callback
   * of other work on the same threads: neither would go on.
   */
  const struct pnblock_pool *pool;
} pnblock_bc7_encode_params;

/**
 * What an encode did.
 *
 * Errors are in the metric's own unit: reports of different metrics, or of
 * `PNBLOCK_METRIC_PERCEPTUAL` at different efforts, do not compare but by
 * their `psnr`.
 */
typedef struct pnblock_bc7_report {
  /**
   * `sizeof(pnblock_bc7_report)`.
   */
  size_t struct_size;
  /**
   * The squared error of the blocks as they decode, summed.
   */
  uint64_t error;
  /**
   * The same of the block with the most.
   */
  uint64_t worst;
  /**
   * The pixels encoded, which the error is over.
   */
  uint64_t pixels;
  /**
   * The blocks in each of BC7's eight modes.
   */
  uint64_t modes[8];
  /**
   * With `PNBLOCK_COUNTED_OVER`, the blocks over the threshold.
   */
  uint64_t over;
  /**
   * With `PNBLOCK_COUNTED_ALPHA`, the pixels whose alpha is 0.
   */
  uint64_t alpha_clear;
  /**
   * The same whose alpha is 255. Pixels without alpha count here.
   */
  uint64_t alpha_opaque;
  /**
   * The same whose alpha is between.
   */
  uint64_t alpha_partial;
  /**
   * With `PNBLOCK_COUNTED_REWRITTEN`, the blocks that `pnblock_rdo`
   * changed.
   */
  uint64_t rewritten;
  /**
   * Which counts were made, `PNBLOCK_COUNTED_` flags. One not made is 0.
   */
  uint32_t counted;
  /**
   * Written zero; reserved for a later field.
   */
  uint32_t reserved;
  /**
   * The peak signal-to-noise ratio in decibels, of the four channels
   * together, each counted by its weight: higher is closer. An opaque
   * image's alpha counts too, unless its weight is 0. It is infinite where
   * the error is 0.
   */
  double psnr;
} pnblock_bc7_report;

/**
 * How to encode BC4 or BC5, which are also known as RGTC.
 *
 * `format` must be set. Zeros in the rest are the defaults:
 * `PNBLOCK_EFFORT_DEFAULT`, and BC4 of the red channel.
 */
typedef struct pnblock_rgtc_settings {
  /**
   * `sizeof(pnblock_rgtc_settings)`.
   */
  size_t struct_size;
  /**
   * The blocks' `pnblock_format`: `PNBLOCK_FORMAT_BC4_UNORM`,
   * `PNBLOCK_FORMAT_BC4_SNORM`, `PNBLOCK_FORMAT_BC5_UNORM` or
   * `PNBLOCK_FORMAT_BC5_SNORM`.
   */
  uint32_t format;
  /**
   * A `pnblock_effort`, or 0 for the default.
   */
  uint32_t effort;
  /**
   * The `pnblock_channel` that BC4 takes from pixels with colours. Pixels
   * of one channel are encoded as they are, and BC5 always takes red and
   * green.
   */
  uint32_t channel;
  /**
   * `PNBLOCK_RGTC_EXACT_EXTREMES`, or 0.
   */
  uint32_t flags;
} pnblock_rgtc_settings;

/**
 * What an encode did.
 *
 * Errors are in steps of the image's own values: one 255th of the range for
 * unsigned pixels of 8 bits and one 65,535th for 16 bits, and 1/127 and
 * 1/32,767 for signed ones. Each value is compared with what its block
 * decodes to by `PNBLOCK_PROFILE_EXACT`, before any rounding.
 *
 * No function merges two reports. The library adds the errors up as whole
 * numbers and rounds the sum once, so sums of these fields can differ from
 * the whole image's report in their last digits.
 */
typedef struct pnblock_rgtc_report {
  /**
   * `sizeof(pnblock_rgtc_report)`.
   */
  size_t struct_size;
  /**
   * The squared error of every value, summed: a pixel's one, or its two
   * for BC5.
   */
  double error;
  /**
   * The same of the block with the most.
   */
  double worst;
  /**
   * The peak signal-to-noise ratio in decibels, over the whole range the
   * format has: higher is closer. It is infinite where the error is 0.
   */
  double psnr;
  /**
   * The pixels encoded, which the error is over.
   */
  uint64_t pixels;
  /**
   * The blocks encoded.
   */
  uint64_t blocks;
  /**
   * The blocks whose pixels pick from their two endpoints and six values
   * between them.
   *
   * Each half of a BC5 block, which holds one channel, counts here or in
   * `blocks_six` by itself. So the two add up to `blocks` for BC4, and to
   * twice that for BC5.
   */
  uint64_t blocks_eight;
  /**
   * The blocks whose pixels pick from their two endpoints, four values
   * between them, and the least and the greatest value of the format.
   */
  uint64_t blocks_six;
} pnblock_rgtc_report;

/**
 * How to encode BC1, BC2 or BC3, which are also known as DXT1, DXT3 and
 * DXT5, and together as S3TC.
 *
 * `format` must be set. Zeros in the rest are the defaults:
 * `PNBLOCK_EFFORT_DEFAULT`, every channel counted alike, pixels transparent
 * where their alpha is under 128, and nothing counted but the error.
 */
typedef struct pnblock_s3tc_settings {
  /**
   * `sizeof(pnblock_s3tc_settings)`.
   */
  size_t struct_size;
  /**
   * The blocks' `pnblock_format`:
   *
   * - `PNBLOCK_FORMAT_BC1_RGB`, which looks at no alpha;
   * - `PNBLOCK_FORMAT_BC1_RGBA`, whose pixels are each opaque or
   *   transparent, and black where they are transparent;
   * - `PNBLOCK_FORMAT_BC2`, whose alpha is each pixel's nearest of 16
   *   steps;
   * - `PNBLOCK_FORMAT_BC3`, whose alpha is smooth.
   */
  uint32_t format;
  /**
   * A `pnblock_effort`, or 0 for the default.
   */
  uint32_t effort;
  /**
   * A `pnblock_metric`.
   */
  uint32_t metric;
  /**
   * With `PNBLOCK_METRIC_WEIGHTS`, what a unit of squared error counts for
   * in red, green, blue and alpha. Alpha's changes no fit. BC1 does not
   * look at it, and for BC2 and BC3 it counts in the error. All 0 is
   * refused, and so for BC1 are red, green and blue all 0.
   */
  uint16_t weights[4];
  /**
   * With `PNBLOCK_S3TC_ALPHA_CUTOFF`, the alpha under which a pixel of
   * `PNBLOCK_FORMAT_BC1_RGBA` becomes transparent, 0 to 255. With 0, none
   * does.
   */
  uint32_t alpha_cutoff;
  /**
   * 0, or the `pnblock_effort` that encodes the blocks over the threshold
   * again: each new block is kept where its error is less. Without
   * `PNBLOCK_S3TC_THRESHOLD` it changes nothing.
   */
  uint32_t escalation;
  /**
   * With `PNBLOCK_S3TC_THRESHOLD`, the most a channel may differ, 0 to 255.
   * A channel the metric weighs 0 is not looked at. BC2's alpha is up to 8
   * off by itself.
   */
  uint32_t threshold;
  /**
   * `PNBLOCK_S3TC_THRESHOLD`, `PNBLOCK_S3TC_ALPHA_CUTOFF`,
   * `PNBLOCK_S3TC_BLACK`, `PNBLOCK_S3TC_EXACT_EXTREMES` and
   * `PNBLOCK_S3TC_IGNORE_CLEAR_COLOR`, or 0. One that does not apply to
   * the format changes nothing.
   */
  uint32_t flags;
  /**
   * Zero.
   */
  uint32_t reserved;
} pnblock_s3tc_settings;

/**
 * What an encode did.
 *
 * Errors are against what the blocks decode to by `PNBLOCK_PROFILE_EXACT`.
 * For BC1 they are of red, green and blue, over the pixels that are not
 * transparent. For BC2 and BC3 they are of alpha too, over every pixel, but
 * for the colours that `PNBLOCK_S3TC_IGNORE_CLEAR_COLOR` leaves out.
 * They are in the metric's own unit: reports of different metrics do not
 * compare but by their `psnr`. Those of different efforts do.
 *
 * No function merges two reports. The error and the counts of an image's
 * bands add up to the whole image's, and its `worst` is the greatest of
 * theirs. `psnr` doesn't add up, and `struct_size` and `counted` stay as they
 * are in each.
 */
typedef struct pnblock_s3tc_report {
  /**
   * `sizeof(pnblock_s3tc_report)`.
   */
  size_t struct_size;
  /**
   * The squared error of the blocks as they decode, summed.
   */
  uint64_t error;
  /**
   * The same of the block with the most.
   */
  uint64_t worst;
  /**
   * The peak signal-to-noise ratio in decibels, of the channels the error
   * is of together, each counted by its weight: higher is closer. It is
   * infinite where the error is 0.
   */
  double psnr;
  /**
   * The pixels encoded.
   */
  uint64_t pixels;
  /**
   * The pixels encoded as transparent, which the error leaves out. It is 0
   * for every format but `PNBLOCK_FORMAT_BC1_RGBA`.
   */
  uint64_t transparent;
  /**
   * The blocks encoded.
   */
  uint64_t blocks;
  /**
   * The blocks whose pixels pick from their two endpoints and two colours
   * between them. Every block of BC2 and BC3 is one of these.
   */
  uint64_t blocks_four;
  /**
   * The blocks whose pixels pick from their two endpoints, the colour
   * halfway between them, and black. In `PNBLOCK_FORMAT_BC1_RGBA` the
   * black is transparent.
   */
  uint64_t blocks_three;
  /**
   * The blocks of `PNBLOCK_FORMAT_BC3` whose alphas pick from their two
   * endpoints and six values between them. This and `alpha_blocks_six`
   * add up to `blocks` for BC3, and are 0 for the other formats.
   */
  uint64_t alpha_blocks_eight;
  /**
   * The blocks of `PNBLOCK_FORMAT_BC3` whose alphas pick from their two
   * endpoints, four values between them, 0 and 255.
   */
  uint64_t alpha_blocks_six;
  /**
   * With `PNBLOCK_COUNTED_OVER`, the blocks over the threshold.
   */
  uint64_t over;
  /**
   * Which counts were made: `PNBLOCK_COUNTED_OVER`, or 0. One not made is
   * 0.
   */
  uint32_t counted;
  /**
   * Written zero; reserved for a later field.
   */
  uint32_t reserved;
} pnblock_s3tc_report;

/**
 * What a block format holds.
 */
typedef struct pnblock_format_info {
  /**
   * `sizeof(pnblock_format_info)`.
   */
  size_t struct_size;
  /**
   * The bytes of a block: 8 or 16.
   */
  uint32_t block_bytes;
  /**
   * A block's width in pixels: 4 for every format so far.
   */
  uint32_t block_width;
  /**
   * A block's height in pixels: 4 for every format so far.
   */
  uint32_t block_height;
  /**
   * The channels a block holds: 1 to 4.
   */
  uint32_t channels;
  /**
   * The `pnblock_pixel_format` that keeps all the detail the blocks have.
   * For BC4 and BC5 it rounds each value to 16 bits.
   */
  uint32_t full_pixel_format;
  /**
   * Whether a block holds alpha.
   */
  bool has_alpha;
  /**
   * Whether its values are signed.
   */
  bool is_signed;
  /**
   * Whether its values are floats.
   */
  bool is_float;
  /**
   * Written zero; reserved for a later field.
   */
  uint8_t reserved;
} pnblock_format_info;

/**
 * Success.
 */
#define PNBLOCK_OK 0

/**
 * An argument no call takes.
 *
 * It is a NULL pointer, a value no enumeration or flag names, a
 * `struct_size` or a `reserved` field that is wrong, or a buffer to write
 * that overlaps one to read.
 */
#define PNBLOCK_INVALID_ARGUMENT 1

/**
 * The blocks' size is not the image's, which `pnblock_blocks_size` gives.
 */
#define PNBLOCK_BAD_BLOCKS_SIZE 2

/**
 * The stride is shorter than a row of pixels.
 */
#define PNBLOCK_BAD_STRIDE 3

/**
 * The pixels' buffer is smaller than the image takes, which
 * `pnblock_pixels_size` gives.
 */
#define PNBLOCK_BAD_PIXELS_SIZE 4

/**
 * The blocks do not decode to the pixel format, which `pnblock_decodes_to`
 * tells, or are not encoded from it, which `pnblock_encodes_from` does.
 */
#define PNBLOCK_BAD_PIXEL_FORMAT 5

/**
 * The row of blocks above is neither empty nor one row of the image's.
 */
#define PNBLOCK_BAD_ABOVE_SIZE 6

/**
 * The image is larger than memory can address, or than the system gives.
 */
#define PNBLOCK_TOO_LARGE 7

/**
 * A bug in the library. Nothing the call wrote is to be used.
 */
#define PNBLOCK_INTERNAL 8

/**
 * The library was built without what the call asks for: RDO
 * (`pnblock_rdo`) needs its `unstable-rdo` feature.
 */
#define PNBLOCK_UNSUPPORTED 9

/**
 * The function called does not encode to the blocks' format.
 *
 * `pnblock_s3tc_encode` encodes to BC1, BC2 and BC3, `pnblock_rgtc_encode`
 * to BC4 and BC5, and `pnblock_bc6h_encode` to BC6H. `pnblock_encode` encodes
 * to every format, and never gives this.
 */
#define PNBLOCK_NO_ENCODER 10

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/**
 * Returns the ABI version this library was built with.
 *
 * A program compares it with the `PNBLOCK_ABI_VERSION` its header defines,
 * and refuses to use a library built for another.
 */
uint32_t pnblock_abi_version(void);

/**
 * Returns the library's version, `major.minor.patch`, as a static string.
 */
const char *pnblock_version(void);

/**
 * Returns a static description of `status`, for a program's log.
 */
const char *pnblock_status_message(pnblock_status status);

/**
 * Returns the best instruction set of this machine that the library has
 * code for, such as `AVX2`, as a static string: for a program's log.
 *
 * It is `baseline` where the machine has none the library names.
 */
const char *pnblock_instruction_set(void);

/**
 * Decodes `blocks` of `format`, a `pnblock_format`, into the pixels that
 * `out` describes.
 *
 * `blocks_size` is exactly what `pnblock_blocks_size` gives for the image's
 * width and height. Blocks at the right and bottom edges are cropped to the
 * image. `pnblock_decodes_to` says which pixel formats a format decodes to.
 *
 * `params` may be NULL for the defaults. With `PNBLOCK_FLIP_ROWS` the
 * image's last row is the first in memory.
 *
 * # Safety
 *
 * `blocks` is NULL or `blocks_size` readable bytes. `out` is NULL, or
 * points to a `pnblock_pixels_mut` whose `struct_size` is set and whose
 * `data` is NULL or `size` writable bytes that nothing else uses during the
 * call, which need not be initialised. `params` is NULL, or points to a
 * `pnblock_decode_params` whose `struct_size` is set.
 */
pnblock_status pnblock_decode(uint32_t format,
                              const uint8_t *blocks,
                              size_t blocks_size,
                              const struct pnblock_pixels_mut *out,
                              const struct pnblock_decode_params *params);

/**
 * Encodes `pixels` into `blocks` of `format`, a `pnblock_format`, at
 * `effort`, a `pnblock_effort` or 0 for the default.
 *
 * It is the counterpart of `pnblock_decode`, and encodes to every format.
 * `pnblock_encodes_from` says which pixel formats a format is encoded from:
 * floats for BC6H, and integers for the others. BC4 takes red from pixels
 * with colours, and BC5 red and green. In BC1 with alpha, a pixel whose alpha
 * is under 128 becomes transparent. `pnblock_bc6h_encode` says what becomes
 * of NaN, and of the other numbers that BC6H cannot hold.
 *
 * The image can be of any width and height. `blocks_size` is exactly what
 * `pnblock_blocks_size` gives for it. The same pixels and effort make the
 * same blocks on every machine, with one version of the library.
 *
 * `params` may be NULL for the defaults. With `PNBLOCK_FLIP_ROWS` the
 * blocks are those of the image whose last row is the first in memory. With
 * a pool, the encode spreads over the pool's threads, and its blocks are
 * the same as on the calling thread alone.
 *
 * The blocks are those that the format's own function, `pnblock_s3tc_encode`,
 * `pnblock_rgtc_encode`, `pnblock_bc6h_encode` or `pnblock_bc7_encode`,
 * writes at the effort with every other setting its default. Use that
 * function for its settings, or for a report.
 *
 * # Safety
 *
 * `pixels` is NULL, or points to a `pnblock_pixels` whose `struct_size` is
 * set and whose `data` is NULL or `size` readable bytes. `blocks` is NULL,
 * or `blocks_size` writable bytes that nothing else uses during the call,
 * which need not be initialised. `params` is NULL, or points to a
 * `pnblock_encode_params` whose `struct_size` is set and whose `pool` is
 * NULL, or a pool from `pnblock_pool_new` not yet freed.
 */
pnblock_status pnblock_encode(uint32_t format,
                              uint32_t effort,
                              const struct pnblock_pixels *pixels,
                              uint8_t *blocks,
                              size_t blocks_size,
                              const struct pnblock_encode_params *params);

/**
 * Encodes `pixels` into BC6H `blocks`, unsigned or signed as `settings`
 * says.
 *
 * BC6H is encoded from RGBA16F and RGBA32F, at any width and height. Alpha
 * is not read, as the format has none. Numbers it cannot hold are changed
 * first:
 *
 * - NaN becomes 0.
 * - Infinity, and anything over 65,504, becomes 65,504. Under -65,504 it
 *   becomes -65,504.
 * - In the unsigned format, anything under 0 becomes 0.
 * - Floats of 32 bits are rounded to the nearest half float.
 *
 * A block of pixels all alike decodes to exactly their half floats.
 *
 * `blocks_size` is exactly what `pnblock_blocks_size` gives for the image.
 * The same pixels and settings make the same blocks on every machine, with
 * one version of the library.
 *
 * `params` and `report` may each be NULL: for none of what it holds, and
 * for no report. `settings` may not, as it names the format.
 *
 * With `PNBLOCK_FLIP_ROWS` the blocks are those of the image whose last row
 * is the first in memory.
 *
 * With a pool in `params->pool`, the encode spreads over the pool's
 * threads, and its blocks and report are the same as on the calling thread
 * alone.
 *
 * No block depends on another. So an image can be encoded in bands of
 * rows, in any order, where each but the last is a multiple of 4 rows.
 *
 * # Safety
 *
 * `settings` is NULL, or points to a `pnblock_bc6h_settings` whose
 * `struct_size` is set, as `pixels`, `params` and `report` each are to
 * theirs. `pixels->data` is NULL or `size` readable bytes, and `blocks` NULL
 * or `blocks_size` writable bytes that nothing else uses during the call,
 * which need not be initialised. `params->pool` is NULL, or a pool from
 * `pnblock_pool_new` not yet freed.
 */
pnblock_status pnblock_bc6h_encode(const struct pnblock_bc6h_settings *settings,
                                   const struct pnblock_pixels *pixels,
                                   uint8_t *blocks,
                                   size_t blocks_size,
                                   const struct pnblock_encode_params *params,
                                   struct pnblock_bc6h_report *report);

/**
 * Returns new working memory for encodes, or NULL where the library fails.
 *
 * `pnblock_bc7_scratch_free` frees it.
 */
struct pnblock_bc7_scratch *pnblock_bc7_scratch_new(void);

/**
 * Frees a scratch. NULL is ignored.
 *
 * # Safety
 *
 * `scratch` is NULL, or from `pnblock_bc7_scratch_new`, used by no call and
 * not used again.
 */
void pnblock_bc7_scratch_free(struct pnblock_bc7_scratch *scratch);

/**
 * Encodes `pixels` into BC7 `blocks`.
 *
 * The pixels are RGBA8, BGRA8 or RGB8, whose alpha counts as 255, at any
 * width and height. `blocks_size` is exactly what `pnblock_blocks_size`
 * gives for them. The same pixels and settings make the same blocks on
 * every machine, with one version of the library.
 *
 * `settings`, `params` and `report` may each be NULL: for the defaults, for
 * none of what it holds, and for no report.
 *
 * With `PNBLOCK_FLIP_ROWS` the blocks are those of the image whose last row
 * is the first in memory.
 *
 * With a pool in `params->pool`, the encode spreads over the pool's
 * threads, and its blocks and report are the same as on the calling thread
 * alone.
 *
 * An image can be encoded a band of rows at a time, from its top: each band
 * but the last is a multiple of 4 rows, and is given the last row of blocks
 * of the band before it as `params->above`. The blocks are then those of
 * the whole image.
 *
 * # Safety
 *
 * `settings` is NULL, or points to a `pnblock_bc7_settings` whose
 * `struct_size` is set, as `pixels`, `params` and `report` each are to
 * theirs. `pixels->data` is NULL or `size` readable bytes, `blocks` NULL or
 * `blocks_size` writable bytes that nothing else uses during the call, which
 * need not be initialised, and `params->above` NULL or `above_size` readable
 * bytes. `params->scratch` is NULL, or from `pnblock_bc7_scratch_new` and
 * used by no other call, and `params->pool` NULL or a pool from
 * `pnblock_pool_new` not yet freed.
 */
pnblock_status pnblock_bc7_encode(const struct pnblock_bc7_settings *settings,
                                  const struct pnblock_pixels *pixels,
                                  uint8_t *blocks,
                                  size_t blocks_size,
                                  const struct pnblock_bc7_encode_params *params,
                                  struct pnblock_bc7_report *report);

/**
 * Adds `band`, the report of another band of the same image, to `into`.
 *
 * A count that either lacks, of a band that has blocks, is lacking in the sum.
 * A report of zeros, its `struct_size` set, is that of no blocks, to start
 * from. The `psnr` is that of the bands together, to a rounding. It is NaN,
 * not a number, where one with an error is of an earlier header, whose
 * report has no `psnr`.
 *
 * # Safety
 *
 * Each is NULL, or points to a `pnblock_bc7_report` whose `struct_size` is
 * set.
 */
pnblock_status pnblock_bc7_report_merge(struct pnblock_bc7_report *into,
                                        const struct pnblock_bc7_report *band);

/**
 * Encodes `pixels` into BC4 or BC5 `blocks`, whichever format `settings`
 * names.
 *
 * BC4 is encoded from R8 and R16, and BC5 from RG8 and RG16, whose values
 * are in two's complement for a signed format. The unsigned formats are
 * encoded from RGBA8, BGRA8 and RGB8 too: BC4 from the channel `settings`
 * names, and BC5 from red and green. The image can be of any width and
 * height. `blocks_size` is exactly what `pnblock_blocks_size` gives for it.
 * The same pixels and settings make the same blocks on every machine, with
 * one version of the library.
 *
 * `params` and `report` may each be NULL: for none of what it holds, and
 * for no report. `settings` may not, as it names the format.
 *
 * With `PNBLOCK_FLIP_ROWS` the blocks are those of the image whose last row
 * is the first in memory.
 *
 * With a pool in `params->pool`, the encode spreads over the pool's
 * threads, and its blocks and report are the same as on the calling thread
 * alone.
 *
 * No block depends on another. So an image can be encoded in bands of
 * rows, in any order, where each but the last is a multiple of 4 rows.
 *
 * # Safety
 *
 * `settings` is NULL, or points to a `pnblock_rgtc_settings` whose
 * `struct_size` is set, as `pixels`, `params` and `report` each are to
 * theirs. `pixels->data` is NULL or `size` readable bytes, and `blocks` NULL
 * or `blocks_size` writable bytes that nothing else uses during the call,
 * which need not be initialised. `params->pool` is NULL, or a pool from
 * `pnblock_pool_new` not yet freed.
 */
pnblock_status pnblock_rgtc_encode(const struct pnblock_rgtc_settings *settings,
                                   const struct pnblock_pixels *pixels,
                                   uint8_t *blocks,
                                   size_t blocks_size,
                                   const struct pnblock_encode_params *params,
                                   struct pnblock_rgtc_report *report);

/**
 * Encodes `pixels` into BC1, BC2 or BC3 `blocks`, whichever format
 * `settings` names.
 *
 * The pixels are RGBA8, BGRA8 or RGB8, whose alpha counts as 255, at any
 * width and height. `blocks_size` is exactly what `pnblock_blocks_size`
 * gives for them. The same pixels and settings make the same blocks on
 * every machine, with one version of the library.
 *
 * `params` and `report` may each be NULL: for none of what it holds, and
 * for no report. `settings` may not, as it names the format.
 *
 * With `PNBLOCK_FLIP_ROWS` the blocks are those of the image whose last row
 * is the first in memory.
 *
 * With a pool in `params->pool`, the encode spreads over the pool's
 * threads, and its blocks and report are the same as on the calling thread
 * alone.
 *
 * No block depends on another. So an image can be encoded in bands of
 * rows, in any order, where each but the last is a multiple of 4 rows.
 *
 * # Safety
 *
 * `settings` is NULL, or points to a `pnblock_s3tc_settings` whose
 * `struct_size` is set, as `pixels`, `params` and `report` each are to
 * theirs. `pixels->data` is NULL or `size` readable bytes, and `blocks` NULL
 * or `blocks_size` writable bytes that nothing else uses during the call,
 * which need not be initialised. `params->pool` is NULL, or a pool from
 * `pnblock_pool_new` not yet freed.
 */
pnblock_status pnblock_s3tc_encode(const struct pnblock_s3tc_settings *settings,
                                   const struct pnblock_pixels *pixels,
                                   uint8_t *blocks,
                                   size_t blocks_size,
                                   const struct pnblock_encode_params *params,
                                   struct pnblock_s3tc_report *report);

/**
 * Writes what `format`, a `pnblock_format`, holds into `info`.
 *
 * # Safety
 *
 * `info` is NULL, or points to a `pnblock_format_info` whose `struct_size`
 * is set.
 */
pnblock_status pnblock_describe_format(uint32_t format, struct pnblock_format_info *info);

/**
 * Returns whether blocks of `format`, a `pnblock_format`, decode to
 * `pixel_format`, a `pnblock_pixel_format`.
 *
 * False where either is a value that names none.
 */
bool pnblock_decodes_to(uint32_t format, uint32_t pixel_format);

/**
 * Returns whether blocks of `format`, a `pnblock_format`, are encoded from
 * `pixel_format`, a `pnblock_pixel_format`.
 *
 * False where either is a value that names none.
 */
bool pnblock_encodes_from(uint32_t format, uint32_t pixel_format);

/**
 * Writes into `size` the bytes that a `width` by `height` image takes in
 * blocks of `format`, a `pnblock_format`.
 *
 * It takes a block for every four pixels across and four down, both
 * rounded up.
 *
 * # Safety
 *
 * `size` is NULL, or points to a writable `size_t`.
 */
pnblock_status pnblock_blocks_size(uint32_t format, uint32_t width, uint32_t height, size_t *size);

/**
 * Writes into `size` the bytes that a `width` by `height` image takes in
 * pixels of `pixel_format`, a `pnblock_pixel_format`.
 *
 * Its rows are `stride` bytes apart, or packed together where that is 0.
 * The last row takes its own pixels alone.
 *
 * # Safety
 *
 * `size` is NULL, or points to a writable `size_t`.
 */
pnblock_status pnblock_pixels_size(uint32_t pixel_format,
                                   uint32_t width,
                                   uint32_t height,
                                   size_t stride,
                                   size_t *size);

/**
 * Returns the `pnblock_format` that a `VkFormat` names, as a KTX2 file
 * gives one, or `PNBLOCK_FORMAT_NONE`.
 *
 * Where it names one and `transfer` is not NULL, its `pnblock_transfer` is
 * written there.
 *
 * # Safety
 *
 * `transfer` is NULL, or points to a writable `uint32_t`.
 */
uint32_t pnblock_format_from_vk(uint32_t vk_format, uint32_t *transfer);

/**
 * Returns the `pnblock_format` that a `DXGI_FORMAT` names, as a DDS file
 * gives one, or `PNBLOCK_FORMAT_NONE`.
 *
 * Where it names one and `transfer` is not NULL, its `pnblock_transfer` is
 * written there.
 *
 * # Safety
 *
 * `transfer` is NULL, or points to a writable `uint32_t`.
 */
uint32_t pnblock_format_from_dxgi(uint32_t dxgi_format, uint32_t *transfer);

/**
 * Returns the `pnblock_format` that the FourCC of an older DDS file names,
 * or `PNBLOCK_FORMAT_NONE`.
 *
 * The FourCC's four bytes are read as a little-endian `uint32_t`.
 */
uint32_t pnblock_format_from_four_cc(uint32_t four_cc);

/**
 * Returns the `VkFormat` of `format`, a `pnblock_format`, with `transfer`, a
 * `pnblock_transfer`, or 0 where there is none.
 *
 * 0 is `VK_FORMAT_UNDEFINED`.
 */
uint32_t pnblock_format_to_vk(uint32_t format, uint32_t transfer);

/**
 * Returns the `DXGI_FORMAT` of `format`, a `pnblock_format`, with
 * `transfer`, a `pnblock_transfer`, or 0 where there is none.
 *
 * 0 is `DXGI_FORMAT_UNKNOWN`.
 */
uint32_t pnblock_format_to_dxgi(uint32_t format, uint32_t transfer);

/**
 * Returns the FourCC by which an older DDS file names `format`, a
 * `pnblock_format`, or 0 where it has none.
 *
 * Its four bytes are those of a little-endian `uint32_t`.
 */
uint32_t pnblock_format_to_four_cc(uint32_t format);

/**
 * Makes a pool of `threads` threads for encodes to share: as many as the
 * machine runs at once for 0, and never more than that.
 *
 * An encode given the pool, as `pnblock_encode_params.pool` or
 * `pnblock_bc7_encode_params.pool`, spreads over at most that many threads,
 * the caller's among them: the caller's thread starts on the image at once,
 * and the pool's threads join as they come free. The blocks and the report
 * are the same as on one thread. Any number of threads may encode on one
 * pool at once.
 *
 * A pool of one thread, a pool whose threads the system would not start,
 * and every pool of a library built without its `parallel` feature encode
 * on the caller's thread alone, and `pnblock_pool_threads` gives 1 for
 * them.
 *
 * NULL only after an internal error. Free it with `pnblock_pool_free`.
 */
struct pnblock_pool *pnblock_pool_new(uint32_t threads);

/**
 * The most threads an encode on `pool` spreads over, the caller's among
 * them: 1 where it encodes on the caller's thread alone, and 0 for NULL.
 *
 * # Safety
 *
 * `pool` is NULL, or a pool from `pnblock_pool_new` not yet freed.
 */
uint32_t pnblock_pool_threads(const struct pnblock_pool *pool);

/**
 * Frees a pool, on any thread, once no encode given it is running. NULL is
 * ignored.
 *
 * The call waits for the pool's threads to end, a fraction of a
 * millisecond, so a program can unload the library straight after it. On
 * Windows, don't call it from a DLL's `DllMain`, or from what runs there,
 * such as the destructor of a DLL's global object: a thread can't end while
 * that runs, so the call can hang.
 *
 * # Safety
 *
 * `pool` is NULL, or from `pnblock_pool_new`, used by no call and not used
 * again.
 */
void pnblock_pool_free(struct pnblock_pool *pool);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  /* PNBLOCK_H */
