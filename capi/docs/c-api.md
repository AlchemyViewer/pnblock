# The C API

This guide is for C and C++ programmers using `pnblock-capi`, pnblock's C
library. It shows how to build and link the library, the rules every call
follows, and how to decode and encode textures. The header,
[`pnblock.h`](../include/pnblock.h), documents each declaration on its
own.

The library can:

- **decode** BC1 to BC7 into 8-bit, 16-bit or floating-point pixels;
- **encode** pixels to any of them, on one thread or several;
- **size buffers**, and translate the codes that KTX2 and DDS files name
  formats by.

## Contents

- [Building and linking](#building-and-linking)
- [The ABI](#the-abi)
- [Conventions](#conventions)
- [Decoding](#decoding)
- [Formats from files](#formats-from-files)
- [Encoding](#encoding)
- [Encoding to BC1, BC2 and BC3](#encoding-to-bc1-bc2-and-bc3)
- [Encoding to BC4 and BC5](#encoding-to-bc4-and-bc5)
- [Encoding to BC6H](#encoding-to-bc6h)
- [Encoding to BC7](#encoding-to-bc7)
- [Threads and stacks](#threads-and-stacks)
- [Statuses](#statuses)
- [Beside another Rust library](#beside-another-rust-library)
- [Not in the C API](#not-in-the-c-api)

## Building and linking

```sh
cargo build --package pnblock-capi --release
```

This writes a static library and a shared library to `target/release`:

| | Static | Shared |
|---|---|---|
| Windows (MSVC) | `pnblock_capi.lib` | `pnblock_capi.dll`, with its import library `pnblock_capi.dll.lib` |
| Linux | `libpnblock_capi.a` | `libpnblock_capi.so` |
| macOS | `libpnblock_capi.a` | `libpnblock_capi.dylib` |

Add `capi/include` to your compiler's include path, and link one of the
two. The library builds for 64-bit little-endian targets only.

A static link also needs the system libraries that Rust's standard
library uses. rustc lists them for your platform:

```sh
cargo rustc --package pnblock-capi --release --lib --crate-type staticlib -- --print=native-static-libs
```

That command builds the static library alone, which also makes it less than
half the size: Cargo can apply link-time optimisation only when it builds
one kind of library at a time.

### Installing it

[cargo-c] installs the library as `pnblock`, with its header and a
pkg-config file that lists the system libraries:

```sh
cargo cinstall --package pnblock-capi --release --prefix /usr/local
cc app.c $(pkg-config --cflags --libs --static pnblock)
```

### The decoders alone

The encoders are most of the library. If you only decode, build without
the `encode` feature. The library then has no `pnblock_encode`, no
`pnblock_encodes_from`, and no functions named `pnblock_s3tc_`,
`pnblock_rgtc_`, `pnblock_bc6h_`, `pnblock_bc7_` or `pnblock_pool_`.
Everything else is the same:

```sh
cargo build --package pnblock-capi --release --no-default-features
```

### RDO

RDO, the BC7 encoder's `rdo` setting, is still being tuned, so it needs the
library's `unstable-rdo` feature. The API's promises don't cover it: the
blocks RDO writes may change, or RDO may go, in any release. To use it,
build with the feature:

```sh
cargo build --package pnblock-capi --release --features unstable-rdo
```

Without it, an encode that asks for RDO returns `PNBLOCK_UNSUPPORTED`.
The header is the same either way.

### Threads for encodes

To spread one encode over several threads, build with the `parallel`
feature, which is off by default. [Threads and stacks](#threads-and-stacks)
shows how to use it:

```sh
cargo build --package pnblock-capi --release --features parallel
```

Without it, the functions named `pnblock_pool_` are still there, but a
pool has no threads, and its encodes run on the calling thread alone.

### Debug builds

The encoders are much slower in an unoptimised build, and need more stack.
Link a release build of the library, even into a debug build of your
program.

## The ABI

Before any other call, check that the library implements the ABI your
header describes:

```c
if (pnblock_abi_version() != PNBLOCK_ABI_VERSION) {
    fprintf(stderr, "pnblock %s has another ABI\n", pnblock_version());
    return 1;
}
```

`PNBLOCK_ABI_VERSION` goes up with every change that would break a program
built against an earlier header. These changes don't raise it:

- a new function, constant, enumeration value or status;
- a new field at the end of a struct, or in its `reserved` bytes.

Two more functions return static strings for your program's log:

- `pnblock_version()` returns the library's own version, such as `0.1.0`;
- `pnblock_instruction_set()` returns the best instruction set the library
  can use on this machine, such as `AVX2`, or `baseline`. The library
  picks it by itself, and the results are the same on every one.

## Conventions

### Every struct starts with `struct_size`

Zero a struct, then set its `struct_size`, before you pass it. Zero is the
default of every other field. This goes for the structs the library fills
as well as for those it reads:

```c
pnblock_pixels_mut out;
memset(&out, 0, sizeof out);
out.struct_size = sizeof out;
```

The size is how programs and libraries of different ages work together.
In a shorter struct, from an older header, the missing fields take their
defaults. In a longer one, from a newer header, any field the library
doesn't know must be zero, so that it never ignores something you asked
for.

Fields named `reserved` must be zero too.

### Enumerations are `uint32_t`

Assign the named constants, such as `out.format = PNBLOCK_PIXELS_RGBA8;`.
A value that no constant names is refused with
`PNBLOCK_INVALID_ARGUMENT`.

### Calls that can fail return a status

`PNBLOCK_OK` is 0. Any other `pnblock_status` says which argument was
wrong, and `pnblock_status_message` describes it. [Statuses](#statuses)
lists them all.

Sizes and strides are checked against the image they describe before
anything is written. So when a call fails, your buffers are as they were.
The one exception is `PNBLOCK_INTERNAL`, which means a bug in the library:
throw away what that call wrote, and please report it.

Pointers are checked for NULL, but the library can't tell whether any
other pointer is valid.

### Your memory stays yours

The library keeps no pointer after a call returns. Buffers it writes to
can come straight from `malloc`, since it never reads what they held. A
buffer it writes to must not overlap one it reads.

## Decoding

`pnblock_decode` takes a format, an image's blocks, and a
`pnblock_pixels_mut` that says where the pixels go and what they look
like. This decodes an image of any BC1, BC2, BC3 or BC7 format to RGBA8:

```c
/* Decodes an image of any size to RGBA8, with its rows packed together.
 * Returns NULL if it can't. The caller frees the pixels. */
static uint8_t *decode_rgba8(uint32_t format, const uint8_t *blocks,
                             size_t blocks_size, uint32_t width,
                             uint32_t height) {
    pnblock_pixels_mut out;
    memset(&out, 0, sizeof out);
    out.struct_size = sizeof out;
    out.width = width;
    out.height = height;
    out.format = PNBLOCK_PIXELS_RGBA8;

    pnblock_status status =
        pnblock_pixels_size(out.format, width, height, out.stride, &out.size);
    if (status == PNBLOCK_OK) {
        out.data = (uint8_t *)malloc(out.size);
        if (out.data == NULL) {
            return NULL;
        }
        status = pnblock_decode(format, blocks, blocks_size, &out, NULL);
    }
    if (status != PNBLOCK_OK) {
        fprintf(stderr, "can't decode: %s\n", pnblock_status_message(status));
        free(out.data);
        return NULL;
    }
    return out.data;
}
```

- **Any width and height will do.** Blocks at the right and bottom edges
  are cropped to the image.
- **`blocks_size` must be exact:** the number of bytes
  `pnblock_blocks_size` gives for the format, width and height. In a file
  with mip levels, pass one level at a time.
- **`size` may be larger than the image needs.** `pnblock_pixels_size`
  gives the least it can be.
- **`stride` is the number of bytes from one row to the next,** or 0 for
  rows packed together. Set it to a mapped texture's row pitch to decode
  straight into that texture. The bytes between rows are left as they
  were.

### Choosing a pixel format

| Format | Decodes to |
|---|---|
| `BC1_RGB`, `BC1_RGBA`, `BC2`, `BC3`, `BC7` | `RGBA8`, `BGRA8` |
| `BC4_UNORM` | `R8`, `R16`, `R32F`, `RGBA8`, `BGRA8` |
| `BC4_SNORM` | `R8`, `R16`, `R32F` |
| `BC5_UNORM` | `RG8`, `RG16`, `RG32F`, `RGBA8`, `BGRA8` |
| `BC5_SNORM` | `RG8`, `RG16`, `RG32F` |
| `BC6H_UFLOAT`, `BC6H_SFLOAT` | `RGBA16F`, `RGBA32F` |

The formats' names start with `PNBLOCK_FORMAT_`, and the pixel formats'
with `PNBLOCK_PIXELS_`. `PNBLOCK_PIXELS_RGB8` is for encoding only.

- The two BC1 formats differ only in blocks of three colours and black.
  That black is opaque in `BC1_RGB` and transparent in `BC1_RGBA`.
- BC4 and BC5 hold more than 8 bits per channel, so `R16` and `RG16` keep
  more than `R8` and `RG8`.
- Signed integers are written in two's complement, and values wider than a
  byte are little-endian.

`pnblock_decodes_to` answers the same question as the table, and
`pnblock_describe_format` fills in a `pnblock_format_info`: the bytes and
pixels of a block, the channels, and the pixel format that keeps all the
detail the blocks have.

```c
/* Returns RGBA8 where the format decodes to it, and otherwise the pixel
 * format that keeps all the detail the blocks have. */
static uint32_t pixels_for(uint32_t format) {
    if (pnblock_decodes_to(format, PNBLOCK_PIXELS_RGBA8)) {
        return PNBLOCK_PIXELS_RGBA8;
    }
    pnblock_format_info info;
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    if (pnblock_describe_format(format, &info) != PNBLOCK_OK) {
        return PNBLOCK_PIXELS_NONE;
    }
    return info.full_pixel_format;
}
```

### Rounding like a GPU, and flipping rows

The last argument of `pnblock_decode` is a `pnblock_decode_params`, or
NULL for the defaults. It holds two choices:

- **`profile`** says how BC1 to BC5 round, which their specifications
  leave to the decoder. `PNBLOCK_PROFILE_EXACT`, the default, rounds each
  exact value once. `PNBLOCK_PROFILE_AMD`, `_APPLE`, `_INTEL` and
  `_NVIDIA` give the values that vendor's GPUs give, bit for bit.
- **`flags`** can be `PNBLOCK_FLIP_ROWS`, which writes the image's last row
  first, as OpenGL stores an image. The buffer is only written, never read,
  so it can be a mapped texture here too.

```c
/* Decodes as an NVIDIA GPU does, with the image's last row first. */
static pnblock_status decode_for_opengl(uint32_t format, const uint8_t *blocks,
                                        size_t blocks_size,
                                        const pnblock_pixels_mut *out) {
    pnblock_decode_params params;
    memset(&params, 0, sizeof params);
    params.struct_size = sizeof params;
    params.profile = PNBLOCK_PROFILE_NVIDIA;
    params.flags = PNBLOCK_FLIP_ROWS;
    return pnblock_decode(format, blocks, blocks_size, out, &params);
}
```

## Formats from files

Blocks don't record their own format, so it has to come from the file
that holds them:

| The file has | Read it with | Write it with |
|---|---|---|
| A `VkFormat`, as KTX2 does | `pnblock_format_from_vk` | `pnblock_format_to_vk` |
| A `DXGI_FORMAT`, as newer DDS files do | `pnblock_format_from_dxgi` | `pnblock_format_to_dxgi` |
| A FourCC, as older DDS files do | `pnblock_format_from_four_cc` | `pnblock_format_to_four_cc` |

Reading a code that names no BC format gives `PNBLOCK_FORMAT_NONE`.
Writing a format that has no such code gives 0. A FourCC is its four bytes
read as a little-endian `uint32_t`, as they are in a DDS header.

```c
/* Returns the format of a DDS file's blocks, or PNBLOCK_FORMAT_NONE.
 * `dxgi_format` is read only where the FourCC is "DX10". */
static uint32_t dds_format(uint32_t four_cc, uint32_t dxgi_format,
                           uint32_t *transfer) {
    if (four_cc == 0x30315844) { /* "DX10" */
        return pnblock_format_from_dxgi(dxgi_format, transfer);
    }
    if (transfer != NULL) {
        *transfer = PNBLOCK_TRANSFER_LINEAR; /* a FourCC doesn't say */
    }
    return pnblock_format_from_four_cc(four_cc);
}
```

`transfer` gets `PNBLOCK_TRANSFER_SRGB` where the file marks its colours as
sRGB. A decode gives the values as they are stored either way, and leaves
the curve to you or the GPU. Pass NULL if you don't need to know.

`pnblock_blocks_size` also finds the mip levels inside a file:

```c
/* Finds where a mip level starts in a DDS file's blocks, which hold the
 * largest level first. */
static pnblock_status level_offset(uint32_t format, uint32_t width,
                                   uint32_t height, uint32_t level,
                                   size_t *offset) {
    *offset = 0;
    for (uint32_t i = 0; i < level; i++) {
        size_t size;
        pnblock_status status = pnblock_blocks_size(format, width, height, &size);
        if (status != PNBLOCK_OK) {
            return status;
        }
        *offset += size;
        width = width > 1 ? width / 2 : 1;
        height = height > 1 ? height / 2 : 1;
    }
    return PNBLOCK_OK;
}
```

## Encoding

`pnblock_encode` is the counterpart of `pnblock_decode`. It takes a format,
an effort, an image's pixels, and a buffer for its blocks, which is exactly
as long as `pnblock_blocks_size` gives:

```c
/* Encodes an RGBA8 image, with its rows packed together, at the default
 * effort. Returns NULL if it can't. The caller frees the blocks. */
static uint8_t *encode_rgba8(uint32_t format, const uint8_t *rgba,
                             uint32_t width, uint32_t height,
                             size_t *blocks_size) {
    pnblock_pixels pixels;
    memset(&pixels, 0, sizeof pixels);
    pixels.struct_size = sizeof pixels;
    pixels.data = rgba;
    pixels.size = (size_t)width * height * 4;
    pixels.width = width;
    pixels.height = height;
    pixels.format = PNBLOCK_PIXELS_RGBA8;

    uint8_t *blocks = NULL;
    pnblock_status status = pnblock_blocks_size(format, width, height, blocks_size);
    if (status == PNBLOCK_OK) {
        blocks = (uint8_t *)malloc(*blocks_size);
        if (blocks == NULL) {
            return NULL;
        }
        status = pnblock_encode(format, PNBLOCK_EFFORT_DEFAULT, &pixels, blocks,
                                *blocks_size, NULL);
    }
    if (status != PNBLOCK_OK) {
        fprintf(stderr, "can't encode: %s\n", pnblock_status_message(status));
        free(blocks);
        return NULL;
    }
    return blocks;
}
```

The last argument, NULL here, can be a `pnblock_encode_params`, to
[flip rows or use several threads](#flipped-rows-and-threads).

A `pnblock_pixels` has the fields of a `pnblock_pixels_mut`, and its
`stride` works the same way. Any width and height will do.

### Choosing a format

| Format | Good for | Encoded from |
|---|---|---|
| `BC7` | Colours, with or without alpha | `RGBA8`, `BGRA8`, `RGB8` |
| `BC1_RGB` | Colours without alpha, in half the size of BC7 and at a lower quality | `RGBA8`, `BGRA8`, `RGB8` |
| `BC1_RGBA` | Cut-outs, whose pixels are each opaque or transparent | `RGBA8`, `BGRA8`, `RGB8` |
| `BC3` | Colours with soft transparency, where BC7 can't be used | `RGBA8`, `BGRA8`, `RGB8` |
| `BC2` | Files and programs that need it | `RGBA8`, `BGRA8`, `RGB8` |
| `BC5_UNORM` | The X and Y of a normal map | `RG8`, `RG16`, or the red and green of `RGBA8`, `BGRA8`, `RGB8` |
| `BC5_SNORM` | The same, signed | `RG8`, `RG16` |
| `BC4_UNORM` | One channel: roughness, occlusion, a mask or a height map | `R8`, `R16`, or the red of `RGBA8`, `BGRA8`, `RGB8` |
| `BC4_SNORM` | The same, signed | `R8`, `R16` |
| `BC6H_UFLOAT` | HDR colours: skies, reflections, lightmaps, emissive colour | `RGBA16F`, `RGBA32F` |
| `BC6H_SFLOAT` | HDR values that go below 0 | `RGBA16F`, `RGBA32F` |

- `pnblock_encodes_from` answers the same question as the table's last
  column.
- Pick BC3 over BC7 only where BC7 can't be used, such as on older
  hardware. The two are the same size, and BC7 is closer to nearly every
  texture.
- BC2 has only 16 steps of alpha, so a smooth fade shows bands. BC3 suits
  nearly every texture better.
- BC6H holds no alpha, so an encode doesn't read it. Some floats don't fit
  the format, such as NaN: [Encoding to BC6H](#encoding-to-bc6h) says what
  becomes of them.
- Signed integers are read in two's complement, and values wider than a
  byte are little-endian.
- BC4 and BC5 hold more than 8 bits per channel, so `R16` and `RG16` pixels
  keep more of their precision than `R8` and `RG8`.

### Choosing an effort

An effort trades time for quality. Every encode takes one, and 0 is the
default. The times are for a 1024×1024 texture:

| Effort | BC7 | BC6H | BC1 | BC5 | BC4 | Good for |
|---|---|---|---|---|---|---|
| `PNBLOCK_EFFORT_FASTEST` | About 5 ms | 4 ms | 0.4 ms | 0.9 ms | 0.5 ms | Textures as they stream in |
| `PNBLOCK_EFFORT_FASTER` | About 8 ms | 19 ms | 1.1 ms | 1.4 ms | 0.9 ms | Re-encoding when there's time to spare |
| `PNBLOCK_EFFORT_FAST` | About 11 ms | 30 ms | 3.0 ms | 1.9 ms | 1.2 ms | Blocks written once and loaded many times |
| `PNBLOCK_EFFORT_DEFAULT`, or 0 | About 30 ms | 69 ms | 4.9 ms | 3.4 ms | 2.4 ms | Build steps, where an asset is encoded once for everyone |

BC2 takes up to half a millisecond more than BC1. BC3 takes up to 0.7 ms more
than BC1 and BC4 together.

These are for one thread of a Ryzen 9 9950X3D with AVX2. The README has
[the full figures][efforts], with each effort's quality. A program that
streams textures should name its effort, since 0 asks for the slowest.

### The same blocks everywhere

The same pixels and settings make the same blocks on every machine, with
one version of the library. A later version may make better ones, so put
`pnblock_version()` in the keys of a cache.

### Flipped rows and threads

A `pnblock_encode_params` holds two choices. Pass NULL if you need
neither:

- **`flags`** can be `PNBLOCK_FLIP_ROWS`, for an image whose last row is
  first in memory, as OpenGL stores one.
- **`pool`** spreads the encode over a pool's threads.
  [Threads and stacks](#threads-and-stacks) has an example.

### Settings and reports

`pnblock_encode` has no settings but the effort. The format's own function
has the rest, and gives a report of how closely the blocks match. That is
`pnblock_s3tc_encode` for [BC1, BC2 and BC3](#encoding-to-bc1-bc2-and-bc3),
`pnblock_rgtc_encode` for [BC4 and BC5](#encoding-to-bc4-and-bc5),
`pnblock_bc6h_encode` for [BC6H](#encoding-to-bc6h), and
`pnblock_bc7_encode` for [BC7](#encoding-to-bc7).

## Encoding to BC1, BC2 and BC3

`pnblock_s3tc_encode` encodes all three, which are also known as DXT1, DXT3
and DXT5. The name is from S3TC, the family they belong to. They hold colour
in the same way, and differ in their alpha:

| Format | A block takes | Alpha |
|---|---|---|
| `BC1_RGB` | 8 bytes, half as many as in BC7 | None |
| `BC1_RGBA` | 8 bytes | Each pixel is opaque or fully transparent |
| `BC2` | 16 bytes, as many as in BC7 | 16 steps |
| `BC3` | 16 bytes | Smooth |

The settings say which of them to encode to, so they can't be NULL:

```c
/* Encodes a cut-out, such as leaves or a fence, to BC1 with alpha. `cutoff`
 * is the material's alpha cutoff: a pixel shows where its alpha is at least
 * that. Sets `*psnr` to how close the colours are, in decibels. */
static pnblock_status encode_cutout(const pnblock_pixels *pixels,
                                    uint8_t cutoff, uint8_t *blocks,
                                    size_t blocks_size, double *psnr) {
    pnblock_s3tc_settings settings;
    memset(&settings, 0, sizeof settings);
    settings.struct_size = sizeof settings;
    settings.format = PNBLOCK_FORMAT_BC1_RGBA;
    settings.metric = PNBLOCK_METRIC_PERCEPTUAL;
    settings.flags = PNBLOCK_S3TC_ALPHA_CUTOFF;
    settings.alpha_cutoff = cutoff;

    pnblock_s3tc_report report;
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;

    pnblock_status status =
        pnblock_s3tc_encode(&settings, pixels, blocks, blocks_size, NULL, &report);
    *psnr = report.psnr;
    return status;
}
```

The pixels can be `RGBA8`, `BGRA8` or `RGB8`, whose alpha counts as 255.
`BC1_RGB` suits an opaque texture, and looks at no alpha.

**A transparent pixel of BC1 is black.** The format has no room for its
colour. So where the texture is filtered, black bleeds into the edges of what
it shows, unless your shader takes colours premultiplied by alpha, or draws
only where the filtered alpha is high.

BC2 and BC3 hold alpha apart from the colours, so neither takes quality from
the other. BC3's alpha is a block of BC4, the same that
[`pnblock_rgtc_encode`](#encoding-to-bc4-and-bc5) writes for the alpha
channel at the same effort. BC2's is each pixel's nearest of the 16 steps, at
every effort.

### Settings for BC1, BC2 and BC3

A `pnblock_s3tc_settings` holds:

- **`format`**, which has no default: `PNBLOCK_FORMAT_BC1_RGB`, `_BC1_RGBA`,
  `_BC2` or `_BC3`.
- **`effort`**, as [above](#choosing-an-effort).
- **`metric`** and **`weights`**, which say what counts as error, as they do
  [for BC7](#settings). Use `PNBLOCK_METRIC_PERCEPTUAL` for colour textures.
  Alpha's weight changes no fit. It counts in the error that the report gives
  for BC2 and BC3.
- **`alpha_cutoff`**, the alpha under which a pixel of `BC1_RGBA` becomes
  transparent. It is read with the flag `PNBLOCK_S3TC_ALPHA_CUTOFF`, and is
  128 without. It works as a material's alpha cutoff does, in 255ths: for a
  glTF material's `alphaCutoff`, give 255 times it, rounded up.
- **`threshold`**, the most a channel may differ. It is read with the flag
  `PNBLOCK_S3TC_THRESHOLD`.
- **`escalation`**, an effort to encode the blocks over the threshold again
  at. Each new block is kept if its error is lower. BC7 also keeps one that
  is within the threshold at a higher error, and these formats don't. It needs
  `PNBLOCK_S3TC_THRESHOLD`.
- **`flags`**, which can be any of these together. One that doesn't apply to
  the format changes nothing:

| Flag | Applies to | What it does |
|---|---|---|
| `PNBLOCK_S3TC_THRESHOLD` | Every format | Counts the blocks with a pixel that decodes more than `threshold` away from the image in some channel. For BC1, that leaves out alpha, and transparent pixels. BC2's alpha is up to 8 off by itself. |
| `PNBLOCK_S3TC_ALPHA_CUTOFF` | `BC1_RGBA` | Takes `alpha_cutoff` in place of 128. |
| `PNBLOCK_S3TC_BLACK` | `BC1_RGB` | Lets dark pixels take the format's black, which leaves a block's three colours to its brighter pixels. |
| `PNBLOCK_S3TC_EXACT_EXTREMES` | `BC3` | Keeps every alpha of 0 and 255 exact, for alpha testing. BC2 always does. |
| `PNBLOCK_S3TC_IGNORE_CLEAR_COLOR` | `BC2`, `BC3` | Leaves the colour of pixels whose alpha is 0 out of the blocks' colours, of the threshold and of the report. |

`PNBLOCK_S3TC_BLACK` helps where a texture mixes black with other colours,
such as text, outlines, or the dark background of an atlas. Most textures
gain nothing from it, and take a few percent longer to encode. One that is
dark all over can take up to seven times as long at
`PNBLOCK_EFFORT_FASTEST`, and about two and a half times as long at the
default. **Use it only where nothing reads the texture's alpha.** In
BC1 with alpha the same black is transparent. Vulkan can sample a texture as
BC1 without alpha, where it is opaque. Direct3D has only BC1 with alpha: a
shader there gets the right colour, with an alpha of 0.

`PNBLOCK_S3TC_IGNORE_CLEAR_COLOR` suits a texture whose clear pixels hold
colours that mean nothing, as many image editors leave them. The pixels that
show come out closer, and a clear pixel decodes to one of its block's colours.
**Don't use it for a texture whose colours are premultiplied by alpha.** There
a clear pixel must stay black, or its colour is added to what lies behind it.
`PNBLOCK_BC7_IGNORE_CLEAR_COLOR` does less: it leaves the colour out of the
threshold alone.

The argument after the blocks, NULL here, is the same
[`pnblock_encode_params`](#flipped-rows-and-threads) that `pnblock_encode`
takes. There is no working memory to keep: the encoder needs none.

### The report for BC1, BC2 and BC3

Pass a `pnblock_s3tc_report` to learn how closely the blocks match. For BC1
its errors are of the colours alone, and for BC2 and BC3 of alpha too.
`PNBLOCK_S3TC_IGNORE_CLEAR_COLOR` leaves the colour of clear pixels out of
them.

- **`psnr`** is the peak signal-to-noise ratio in decibels, and higher is
  closer. It is infinite where every pixel decodes exactly.
- **`error`** is the squared error, summed, and **`worst`** that of the worst
  block. They are in the metric's own unit, so compare them only between
  encodes with the same metric.
- **`pixels`** and **`blocks`** are how many were encoded, and
  **`transparent`** how many of the pixels became transparent. The error
  leaves those out. Only `BC1_RGBA` has any.
- **`blocks_four`** and **`blocks_three`** are how many blocks took each of
  BC1's two modes: four colours, or three and black. Every block of BC2 and
  BC3 has four.
- **`alpha_blocks_eight`** and **`alpha_blocks_six`** are how many blocks of
  BC3 took each of BC4's two modes for their alpha. They are 0 for the other
  formats.
- **`over`** is how many blocks are over the threshold, where `counted` has
  `PNBLOCK_COUNTED_OVER`.

Blocks don't depend on each other. So you can encode an image in bands, in
any order or on threads of your own, where every band but the last is a
multiple of 4 rows high.

No function merges the bands' reports, as one does for BC7. Add up the
error and the counts yourself, and take the greatest `worst`. Leave
`struct_size` and `counted` as they are. For the whole image's PSNR,
add up `(pixels - transparent) * pow(10, -psnr / 10)` over the bands, and
divide that by the sum of `pixels - transparent`. The PSNR is then
`-10 * log10` of the result. Where every pixel is transparent there is
nothing to divide by, and the PSNR is infinite. With
`PNBLOCK_S3TC_IGNORE_CLEAR_COLOR` the result is only near the whole image's,
as a clear pixel then counts by its alpha alone.

## Encoding to BC4 and BC5

`pnblock_rgtc_encode` encodes both formats, which are also known as RGTC.
They share a function because a BC5 block is two BC4 blocks side by side.
Its settings say which of them to encode to, so they can't be NULL:

```c
/* Encodes a glTF material's roughness, the green channel of its packed map,
 * to BC4. Sets `*psnr` to how close the blocks are, in decibels. */
static pnblock_status encode_roughness(const pnblock_pixels *packed,
                                       uint8_t *blocks, size_t blocks_size,
                                       double *psnr) {
    pnblock_rgtc_settings settings;
    memset(&settings, 0, sizeof settings);
    settings.struct_size = sizeof settings;
    settings.format = PNBLOCK_FORMAT_BC4_UNORM;
    settings.channel = PNBLOCK_CHANNEL_GREEN;

    pnblock_rgtc_report report;
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;

    pnblock_status status =
        pnblock_rgtc_encode(&settings, packed, blocks, blocks_size, NULL, &report);
    *psnr = report.psnr;
    return status;
}
```

A `pnblock_rgtc_settings` holds:

- **`format`**, which has no default: `PNBLOCK_FORMAT_BC4_UNORM`,
  `_BC4_SNORM`, `_BC5_UNORM` or `_BC5_SNORM`.
- **`effort`**, as [above](#choosing-an-effort).
- **`channel`**, the channel BC4 takes from `RGBA8`, `BGRA8` or `RGB8`
  pixels: `PNBLOCK_CHANNEL_RED`, which is the default, `_GREEN`, `_BLUE` or
  `_ALPHA`. It changes nothing for other pixels, or for BC5, which always
  takes red and green.
- **`flags`**, which can be `PNBLOCK_RGTC_EXACT_EXTREMES`. Values at either
  end of the range then stay exact: 0 and 255 for `R8` pixels. Use it for a
  mask or a cut-out, where "not quite 0" shows. Other values in the same
  blocks may be a little further off.

The argument after the blocks, NULL here, is the same
[`pnblock_encode_params`](#flipped-rows-and-threads) that `pnblock_encode`
takes. There is no working memory to keep: the encoder needs none.

### The report for BC4 and BC5

Pass a `pnblock_rgtc_report` to learn how closely the blocks match:

- **`psnr`** is the peak signal-to-noise ratio in decibels, and higher is
  closer. It is infinite where every value decodes exactly.
- **`error`** is the squared error of every value, summed, and **`worst`**
  that of the worst block. They count in steps of the image's own values:
  for `R8`, a value that decodes to 101 instead of 100 adds 1.
- **`pixels`** and **`blocks`** are how many were encoded.
- **`blocks_eight`** and **`blocks_six`** are how many blocks took each of
  BC4's two modes. For BC5 they count each channel's half of a block, so
  they add up to twice `blocks`.

Blocks don't depend on each other. So you can encode an image in bands, in
any order or on threads of your own, where every band but the last is a
multiple of 4 rows high.

No function merges the bands' reports, as one does for BC7. The library
adds up the error in whole numbers and rounds it once, to a `double`, so a
sum of rounded errors can't always be the whole image's to the last digit.
If you don't need that, add up the errors and the counts yourself, and
take the greatest `worst`. The whole image's PSNR is then
`10 * log10(range * range * values / error)`. `values` is `pixels`, or twice
that for BC5, and `range` is 255 for 8-bit pixels, 65535 for 16-bit ones,
and 254 and 65534 for signed ones.

## Encoding to BC6H

`pnblock_bc6h_encode` encodes HDR images: skies, reflection probes,
lightmaps and emissive colour. A block holds red, green and blue as half
floats, and takes 16 bytes, as many as in BC7. There are two formats:

| Format | Holds | Use it for |
|---|---|---|
| `BC6H_UFLOAT` | 0 to 65,504 | Light, which is never below 0 |
| `BC6H_SFLOAT` | -65,504 to 65,504 | Values that go below 0 |

The settings say which of them to encode to, so they can't be NULL:

```c
/* Encodes a sky of half floats, RGBA with its rows packed together, to
 * BC6H. Sets `*psnr` to how close the blocks are, in decibels. */
static pnblock_status encode_sky(const uint16_t *rgba, uint32_t width,
                                 uint32_t height, uint8_t *blocks,
                                 size_t blocks_size, double *psnr) {
    pnblock_pixels pixels;
    memset(&pixels, 0, sizeof pixels);
    pixels.struct_size = sizeof pixels;
    pixels.data = (const uint8_t *)rgba;
    pixels.size = (size_t)width * height * 8;
    pixels.width = width;
    pixels.height = height;
    pixels.format = PNBLOCK_PIXELS_RGBA16F;

    pnblock_bc6h_settings settings;
    memset(&settings, 0, sizeof settings);
    settings.struct_size = sizeof settings;
    settings.format = PNBLOCK_FORMAT_BC6H_UFLOAT;

    pnblock_bc6h_report report;
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;

    pnblock_status status =
        pnblock_bc6h_encode(&settings, &pixels, blocks, blocks_size, NULL, &report);
    *psnr = report.psnr;
    return status;
}
```

The pixels can be `RGBA16F` or `RGBA32F`. Alpha isn't read, as BC6H has none.
A decode gives 1 for it.

**Numbers the format can't hold are changed first:**

- NaN becomes 0.
- Infinity, and anything over 65,504, becomes 65,504. Below -65,504 it becomes
  -65,504.
- In `BC6H_UFLOAT`, anything below 0 becomes 0.
- Floats of 32 bits are rounded to the nearest half float.

A block of 4×4 pixels all alike decodes to exactly their half floats, at every
effort.

**Use `BC6H_UFLOAT` where you can.** It's a little more precise. A signed
block whose values lie on both sides of 0 comes out poorly, because most of
the format's steps are close to 0. If you know the lowest value your data has,
subtract it, encode the result as `BC6H_UFLOAT`, and add it again in your
shader.

A `pnblock_bc6h_settings` holds:

- **`format`**, which has no default: `PNBLOCK_FORMAT_BC6H_UFLOAT` or
  `_BC6H_SFLOAT`.
- **`effort`**, as [above](#choosing-an-effort).

The argument after the blocks, NULL here, is the same
[`pnblock_encode_params`](#flipped-rows-and-threads) that `pnblock_encode`
takes. There is no working memory to keep: the encoder needs none.

### The report for BC6H

Pass a `pnblock_bc6h_report` to learn how closely the blocks match. It counts
errors in steps of a half float: a value that decodes to the next half float is
one step off. A step is about a thousandth of the value, so an error of one
percent counts as much in a dark pixel as in a bright one. Only below 0.00006
does it count for less.

- **`psnr`** is the peak signal-to-noise ratio in decibels, and higher is
  closer. It is infinite where every value decodes exactly. Its peak is 65535
  steps, which no image reaches. So compare it only with other encodes of half
  floats, never with the PSNR of an 8-bit image.
- **`error`** is the squared error of every red, green and blue, summed, and
  **`worst`** that of the worst block. A number the format can't hold is
  compared as what it was changed to.
- **`pixels`** and **`blocks`** are how many were encoded.

Blocks don't depend on each other. So you can encode an image in bands, in
any order or on threads of your own, where every band but the last is a
multiple of 4 rows high.

No function merges the bands' reports, as one does for BC7. Add up the errors
and the counts yourself, and take the greatest `worst`. The errors are rounded,
so their sum can differ from the whole image's in its last digits. The whole
image's PSNR is then `10 * log10(65535.0 * 65535.0 * 3 * pixels / error)`.

## Encoding to BC7

`pnblock_bc7_encode` takes settings, an image's pixels, and a buffer for
its blocks:

```c
/* Encodes a colour texture. Returns NULL if it can't. The caller frees the
 * blocks. */
static uint8_t *encode_bc7(const uint8_t *rgba, uint32_t width,
                           uint32_t height, size_t *blocks_size) {
    pnblock_pixels pixels;
    memset(&pixels, 0, sizeof pixels);
    pixels.struct_size = sizeof pixels;
    pixels.data = rgba;
    pixels.size = (size_t)width * height * 4;
    pixels.width = width;
    pixels.height = height;
    pixels.format = PNBLOCK_PIXELS_RGBA8;

    pnblock_bc7_settings settings;
    memset(&settings, 0, sizeof settings);
    settings.struct_size = sizeof settings;
    settings.effort = PNBLOCK_EFFORT_FAST;
    settings.metric = PNBLOCK_METRIC_PERCEPTUAL;

    if (pnblock_blocks_size(PNBLOCK_FORMAT_BC7, width, height, blocks_size) != PNBLOCK_OK) {
        return NULL;
    }
    uint8_t *blocks = (uint8_t *)malloc(*blocks_size);
    if (blocks == NULL) {
        return NULL;
    }
    pnblock_status status =
        pnblock_bc7_encode(&settings, &pixels, blocks, *blocks_size, NULL, NULL);
    if (status != PNBLOCK_OK) {
        fprintf(stderr, "can't encode: %s\n", pnblock_status_message(status));
        free(blocks);
        return NULL;
    }
    return blocks;
}
```

The pixels can be `RGBA8`, `BGRA8` or `RGB8`, whose alpha counts as 255.

### Settings

A `pnblock_bc7_settings` holds everything about how to encode. The
defaults, which NULL also gives, are the default effort and nothing else.

**`effort`** trades time for quality, as [above](#choosing-an-effort).

**`metric`** says what counts as error. `PNBLOCK_METRIC_UNIFORM`, the
default, treats every channel alike, for normal maps, masks and other
data. `PNBLOCK_METRIC_PERCEPTUAL` weighs colour the way people see it, for
colour textures. `PNBLOCK_METRIC_WEIGHTS` takes a weight for each channel
from `weights`.

**`rdo`** picks blocks that pack smaller, for blocks you keep in a
compressed cache: `PNBLOCK_RDO_STANDARD`, or `PNBLOCK_RDO_NORMAL_MAP` for
normal maps. It takes about 2 µs more per block. Blocks that go straight
to the GPU gain nothing from it. It needs the library's
[`unstable-rdo` feature](#rdo).

**`flags`** can be any of these together:

| Flag | What it does |
|---|---|
| `PNBLOCK_BC7_THRESHOLD` | Counts the blocks with a pixel that decodes more than `threshold` away from the image in some channel. |
| `PNBLOCK_BC7_IGNORE_CLEAR_COLOR` | Holds a pixel whose alpha is 0 to that threshold in alpha alone, where nothing shows its colour. The blocks still hold the colour, and the report counts it, unlike with `PNBLOCK_S3TC_IGNORE_CLEAR_COLOR`. |
| `PNBLOCK_BC7_ALPHA_COUNTS` | Counts the clear, opaque and partly clear pixels. |
| `PNBLOCK_BC7_EXACT_EXTREMES` | Keeps every alpha of 0 and 255 exact, for alpha testing. |

**`escalation`** names an effort to encode the blocks over the threshold
again at. Each new block is kept if it is within the threshold, or if its
error is lower. It needs `PNBLOCK_BC7_THRESHOLD`.

### The report

Pass a `pnblock_bc7_report` to learn what an encode did: the squared error
of the blocks as they decode, the worst block's, the `psnr` in decibels, and
how many blocks took each of BC7's eight modes. The PSNR is of all four
channels, each counted by its weight. An opaque image's alpha counts in it
unless its weight is 0. The other counts are made only when a setting asks for
them, and `counted` says which were:

| `counted` has | Asked for by | Fields |
|---|---|---|
| `PNBLOCK_COUNTED_OVER` | `PNBLOCK_BC7_THRESHOLD` | `over` |
| `PNBLOCK_COUNTED_ALPHA` | `PNBLOCK_BC7_ALPHA_COUNTS` | `alpha_clear`, `alpha_opaque`, `alpha_partial` |
| `PNBLOCK_COUNTED_REWRITTEN` | `rdo` | `rewritten` |

A viewer can use a threshold to decide whether a texture is good enough as
BC7, or should stay as RGBA8. Here the quickest effort encodes the
texture, and the slowest encodes the few blocks that came out worst:

```c
/* Encodes a texture as it loads. Sets `*keep` to whether its blocks are
 * close enough to show: at most 1% of them with a pixel more than 16 away
 * from the image in some channel. */
static pnblock_status encode_for_viewer(const pnblock_pixels *pixels,
                                        uint8_t *blocks, size_t blocks_size,
                                        bool *keep) {
    pnblock_bc7_settings settings;
    memset(&settings, 0, sizeof settings);
    settings.struct_size = sizeof settings;
    settings.effort = PNBLOCK_EFFORT_FASTEST;
    settings.flags = PNBLOCK_BC7_THRESHOLD;
    settings.threshold = 16;
    settings.escalation = PNBLOCK_EFFORT_DEFAULT;

    pnblock_bc7_report report;
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;

    pnblock_status status =
        pnblock_bc7_encode(&settings, pixels, blocks, blocks_size, NULL, &report);
    *keep = status == PNBLOCK_OK && report.over * 100 <= blocks_size / 16;
    return status;
}
```

pnblock's [guide for viewers and games][viewers] has more on choosing
these settings, with measurements.

### Flipped rows, working memory and bands

BC7 has more to choose than a `pnblock_encode_params` holds, so
`pnblock_bc7_encode` takes a `pnblock_bc7_encode_params` in its place. Pass
NULL if you need none of it.

- **`flags`** can be `PNBLOCK_FLIP_ROWS`, for an image whose last row is
  first in memory.
- **`scratch`** is working memory you keep between encodes. Make it with
  `pnblock_bc7_scratch_new` and free it with `pnblock_bc7_scratch_free`. It
  takes about 260 KB. It saves stack, and the few hundred nanoseconds it
  takes to set up, which matters when you encode many small images.
- **`pool`** spreads the encode over a pool's threads. See
  [Threads and stacks](#threads-and-stacks).
- **`above`** and **`above_size`** let you encode an image in bands, from
  the top down. Give each band the last row of blocks of the band above,
  and you get the blocks of the whole image. Every band but the last must
  be a multiple of 4 rows high.

`pnblock_bc7_report_merge` adds a band's report to a total, which starts
as a zeroed report with its `struct_size` set. If one of the two comes from
code built with an earlier header, whose reports have no `psnr`, the total's
is NaN unless that one's error is 0.

```c
/* Encodes an RGBA8 image 64 rows at a time. `blocks` holds the whole
 * image's blocks, and `total` gets the whole image's report. */
static pnblock_status encode_in_bands(const pnblock_bc7_settings *settings,
                                      const uint8_t *rgba, uint32_t width,
                                      uint32_t height, uint8_t *blocks,
                                      pnblock_bc7_report *total) {
    const uint32_t band = 64; /* a multiple of 4 */
    const size_t stride = (size_t)width * 4;
    size_t row_of_blocks;
    pnblock_status status =
        pnblock_blocks_size(PNBLOCK_FORMAT_BC7, width, 1, &row_of_blocks);

    pnblock_pixels pixels;
    memset(&pixels, 0, sizeof pixels);
    pixels.struct_size = sizeof pixels;
    pixels.width = width;
    pixels.format = PNBLOCK_PIXELS_RGBA8;

    pnblock_bc7_encode_params params;
    memset(&params, 0, sizeof params);
    params.struct_size = sizeof params;
    params.scratch = pnblock_bc7_scratch_new(); /* for every band */

    memset(total, 0, sizeof *total);
    total->struct_size = sizeof *total;

    for (uint32_t y = 0; y < height && status == PNBLOCK_OK; y += band) {
        pixels.height = height - y < band ? height - y : band;
        pixels.data = rgba + y * stride;
        pixels.size = pixels.height * stride;

        uint8_t *to = blocks + y / 4 * row_of_blocks;
        if (y > 0) {
            params.above = to - row_of_blocks; /* the band above's last row */
            params.above_size = row_of_blocks;
        }

        pnblock_bc7_report report;
        memset(&report, 0, sizeof report);
        report.struct_size = sizeof report;
        status = pnblock_bc7_encode(settings, &pixels, to,
                                    (pixels.height + 3) / 4 * row_of_blocks,
                                    &params, &report);
        if (status == PNBLOCK_OK) {
            status = pnblock_bc7_report_merge(total, &report);
        }
    }
    pnblock_bc7_scratch_free(params.scratch);
    return status;
}
```

Only `rdo` looks at the row above. Without it, bands don't depend on each
other, so you can encode them in any order, or on several threads.

## Threads and stacks

Every function can run on any number of threads at once, with one rule:
one call at a time uses a scratch. So make a scratch for each thread that
encodes. You can free it on any thread.

### One encode on several threads

The library starts no threads unless you ask it to. To spread one encode
over several, build the library with its
[`parallel` feature](#threads-for-encodes), make a pool with
`pnblock_pool_new`, and give it to each encode:

```c
/* Encodes an image on the threads of `pool`, which any number of encodes
 * can share. */
static pnblock_status encode_on_pool(uint32_t format,
                                     const pnblock_pixels *pixels,
                                     uint8_t *blocks, size_t blocks_size,
                                     const pnblock_pool *pool) {
    pnblock_encode_params params;
    memset(&params, 0, sizeof params);
    params.struct_size = sizeof params;
    params.pool = pool;
    return pnblock_encode(format, PNBLOCK_EFFORT_DEFAULT, pixels, blocks,
                          blocks_size, &params);
}
```

- **Every encode takes a pool:** `pnblock_encode`, `pnblock_s3tc_encode`,
  `pnblock_rgtc_encode` and `pnblock_bc6h_encode` in a
  `pnblock_encode_params`, and `pnblock_bc7_encode` in a
  `pnblock_bc7_encode_params`.
- **How many threads?** `pnblock_pool_new(0)` makes as many as the machine
  runs at once, and never more. `pnblock_pool_threads` tells you how many
  it made. Without the `parallel` feature, that is always 1.
- **Make one pool** when your program starts, and share it between every
  encode. Free it with `pnblock_pool_free` once no encode is using it.
  That waits for the pool's threads to end, so you can unload the library
  straight after. On Windows, don't call it from a `DllMain`: threads can't
  end while one runs, so the call can hang.
- **Your thread works too.** It starts on the image at once, and the
  pool's threads join as they come free. The blocks and the report are the
  same as on one thread.
- **Small images** mostly stay on your thread, where sharing them would
  gain little.
- **`PNBLOCK_FLIP_ROWS`** works with a pool too, and an encode takes no
  longer with it.

Don't start an encode on a pool where the pool's threads are waiting for
your thread, such as while you hold a lock that they need, or in a
callback of other work on the same threads. The encode returns only once
the pool's threads have taken up all of its work, so neither would go on.
Give it no pool there, and it runs on your thread.

### Stacks

Encoding needs a fair amount of stack, which matters on a job system's
small threads. These are for an optimised x86-64 build:

| Encode | Stack it uses | Thread size to allow on Windows |
|---|---|---|
| BC1 to BC5 | Up to 50 KB | 128 KB |
| BC6H | Up to 75 KB | 128 KB |
| BC7 with a scratch | Up to 50 KB | 128 KB |
| BC7 without, at `FASTEST` or `FASTER` | 120 KB | 192 KB |
| BC7 without, at `FAST` or `DEFAULT` | 220 KB | 256 KB |
| BC7 without, with an escalation | 230 KB | 320 KB |

`pnblock_encode` takes no scratch, so to BC7 it uses what an encode without
one does. A pool's threads have room to spare, 2 MB each.

## Statuses

| Status | What was wrong |
|---|---|
| `PNBLOCK_OK` | Nothing. |
| `PNBLOCK_INVALID_ARGUMENT` | A pointer is NULL, a value or flag names nothing, a `struct_size` or `reserved` field is wrong, two buffers overlap, or `weights` are all 0. |
| `PNBLOCK_BAD_BLOCKS_SIZE` | `blocks_size` isn't what `pnblock_blocks_size` gives. |
| `PNBLOCK_BAD_STRIDE` | The stride is shorter than a row of pixels. |
| `PNBLOCK_BAD_PIXELS_SIZE` | The pixels' buffer is smaller than `pnblock_pixels_size` gives. |
| `PNBLOCK_BAD_PIXEL_FORMAT` | The blocks don't decode to that pixel format, or aren't encoded from it. |
| `PNBLOCK_BAD_ABOVE_SIZE` | `above` isn't one row of the image's blocks. |
| `PNBLOCK_TOO_LARGE` | The image is larger than memory can hold. |
| `PNBLOCK_INTERNAL` | A bug in the library. |
| `PNBLOCK_UNSUPPORTED` | The library was built without what the call asks for: RDO needs its [`unstable-rdo` feature](#rdo). |
| `PNBLOCK_NO_ENCODER` | The function doesn't encode to that format. `pnblock_s3tc_encode` takes BC1, BC2 and BC3, `pnblock_rgtc_encode` BC4 and BC5, and `pnblock_bc6h_encode` BC6H. `pnblock_encode` takes every format, and never returns this. |

Blocks themselves are never wrong: any bytes decode to something.

The library allocates very little: a scratch, a pool, and the little that
sharing an encode over a pool takes. If the system has no memory for one,
the call ends the program, as Rust programs do.

## Beside another Rust library

Your program may also link another Rust library's C API, such as
[pnj2k]'s. Build the two into one library, from a small crate of your own.

**Why not link two static libraries?** Each holds a copy of Rust's
standard library. If different versions of the compiler built them, the
program may not link: on Windows, we saw `rust_eh_personality` defined
twice. Static libraries built with link-time optimisation can clash in the
same way on macOS and Linux. Two shared libraries do work, at the cost of
a second copy of the standard library.

Make the crate in your program's own repository, and add the libraries to
it:

```sh
cargo new --lib codecs
cd codecs
cargo add pnblock-capi pnj2k-capi
```

For [RDO](#rdo), turn on its feature as you add pnblock's library:
`cargo add pnblock-capi --features unstable-rdo`.

In its `Cargo.toml`, ask for the kind of library you link, `staticlib` or
`cdylib`:

```toml
[lib]
crate-type = ["staticlib"]

[profile.release]
codegen-units = 1
lto = "thin"
```

Its `src/lib.rs` only has to name each library, which puts their C
functions in yours:

```rust
pub use pnblock_capi::*;
pub use pnj2k_capi::*;
```

`cargo build --release` then makes one library with both. Keep a copy of
each header beside the crate, from the version you depend on.

Four things to know:

- **Let panics unwind.** The build profile is now yours. With
  `panic = "abort"`, a bug in either library ends your program instead of
  returning a status such as `PNBLOCK_INTERNAL`.
- **The allocator is shared.** If the crate sets a global allocator, or
  turns on a feature that does, such as `pnj2k-capi`'s `mimalloc`, pnblock
  uses it too.
- **Keep one version of `pnblock-capi`.** Cargo does this by itself while
  everything asks for compatible versions. Two incompatible ones would
  define the same C functions twice, and not link.
- **Optimise debug builds.** Cargo doesn't apply a library's own profile
  to your build, so [debug builds](#debug-builds) need this in the crate's
  `Cargo.toml`:

  ```toml
  [profile.dev.package.pnblock]
  opt-level = 3
  debug-assertions = false
  ```

## Not in the C API

The Rust crate, [pnblock], can do a few things that the C API can't:

- `Effort::Reference` and the reference decoder, which are yardsticks for
  measuring the others;
- choosing an instruction set yourself;
- reading, building and encoding single BC7 blocks by their fields.

Neither makes mip levels: resize the image yourself, and encode each
level.

[cargo-c]: https://github.com/lu-zero/cargo-c
[efforts]: https://github.com/AlchemyViewer/pnblock#choosing-an-effort
[pnblock]: https://docs.rs/pnblock
[pnj2k]: https://github.com/AlchemyViewer/pnj2k
[viewers]: https://docs.rs/pnblock/latest/pnblock/#for-viewers-and-games
