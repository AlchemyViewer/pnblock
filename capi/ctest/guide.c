/* SPDX-License-Identifier: MIT OR Apache-2.0 */

/*
 * The C examples of docs/c-api.md and README.md, compiled and run.
 *
 * `cargo xtask c-test` builds this as C and as C++ against the static
 * library and runs each, and fails where a page has an example that is not
 * here word for word. So change an example in both places. It exits 0 when
 * every check passes.
 */

#include <stdio.h>
#include <stdlib.h>

#include <pnblock.h>
#include <string.h>

/* Decodes a BC7 image into RGBA8 rows packed together. */
static pnblock_status decode_bc7(const uint8_t *blocks, size_t blocks_size,
                                 uint32_t width, uint32_t height,
                                 uint8_t *rgba, size_t rgba_size) {
    pnblock_pixels_mut out;
    memset(&out, 0, sizeof out);
    out.struct_size = sizeof out;
    out.data = rgba;
    out.size = rgba_size;
    out.width = width;
    out.height = height;
    out.format = PNBLOCK_PIXELS_RGBA8;
    return pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, blocks_size, &out, NULL);
}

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

/* What follows is the program's own: it runs each example and checks what
 * it gives. */

static int failures;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__,        \
                    __LINE__, #cond);                                     \
            failures++;                                                   \
        }                                                                 \
    } while (0)

/* An image of several bands, whose blocks are cropped at both edges. */
#define WIDTH 70
#define HEIGHT 150
#define PIXELS (4 * WIDTH * HEIGHT)
#define BLOCKS (((WIDTH + 3) / 4) * ((HEIGHT + 3) / 4) * 16)

static uint8_t image[PIXELS];

/* The most a byte of `a` and of `b` differ. */
static int furthest(const uint8_t *a, const uint8_t *b, size_t size) {
    int most = 0;
    for (size_t i = 0; i < size; i++) {
        int apart = a[i] < b[i] ? b[i] - a[i] : a[i] - b[i];
        most = apart > most ? apart : most;
    }
    return most;
}

static void test_decodes(void) {
    static uint8_t blocks[BLOCKS], upright[PIXELS], flipped[PIXELS];
    pnblock_pixels_mut out;
    uint8_t *pixels;
    uint32_t y;

    /* Any bytes are blocks of something. */
    memcpy(blocks, image, sizeof blocks);

    CHECK(decode_bc7(blocks, sizeof blocks, WIDTH, HEIGHT, upright, sizeof upright) ==
          PNBLOCK_OK);
    pixels = decode_rgba8(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, WIDTH, HEIGHT);
    CHECK(pixels != NULL && memcmp(pixels, upright, sizeof upright) == 0);
    free(pixels);

    /* BC7's pixels are the same under every profile, so only the rows'
     * order tells the two apart. */
    memset(&out, 0, sizeof out);
    out.struct_size = sizeof out;
    out.data = flipped;
    out.size = sizeof flipped;
    out.width = WIDTH;
    out.height = HEIGHT;
    out.format = PNBLOCK_PIXELS_RGBA8;
    CHECK(decode_for_opengl(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, &out) == PNBLOCK_OK);
    for (y = 0; y < HEIGHT; y++) {
        CHECK(memcmp(flipped + y * WIDTH * 4, upright + (HEIGHT - 1 - y) * WIDTH * 4,
                     WIDTH * 4) == 0);
    }
}

static void test_formats(void) {
    uint32_t transfer = 9;
    size_t offset = 1;

    CHECK(pixels_for(PNBLOCK_FORMAT_BC3) == PNBLOCK_PIXELS_RGBA8);
    CHECK(pixels_for(PNBLOCK_FORMAT_BC5_SNORM) == PNBLOCK_PIXELS_RG16);
    CHECK(pixels_for(PNBLOCK_FORMAT_BC6H_UFLOAT) == PNBLOCK_PIXELS_RGBA16F);
    CHECK(pixels_for(PNBLOCK_FORMAT_NONE) == PNBLOCK_PIXELS_NONE);

    /* DXGI_FORMAT_BC7_UNORM_SRGB, then "DXT1", then a code of neither. */
    CHECK(dds_format(0x30315844, 99, &transfer) == PNBLOCK_FORMAT_BC7);
    CHECK(transfer == PNBLOCK_TRANSFER_SRGB);
    CHECK(dds_format(0x31545844, 99, &transfer) == PNBLOCK_FORMAT_BC1_RGBA);
    CHECK(transfer == PNBLOCK_TRANSFER_LINEAR);
    CHECK(dds_format(0, 99, &transfer) == PNBLOCK_FORMAT_NONE);
    CHECK(dds_format(0x30315844, 99, NULL) == PNBLOCK_FORMAT_BC7);
    CHECK(dds_format(0x31545844, 99, NULL) == PNBLOCK_FORMAT_BC1_RGBA);

    /* 16 by 4 takes four blocks, 8 by 2 two, 4 by 1 one and 2 by 1 one. */
    CHECK(level_offset(PNBLOCK_FORMAT_BC1_RGB, 16, 4, 0, &offset) == PNBLOCK_OK);
    CHECK(offset == 0);
    CHECK(level_offset(PNBLOCK_FORMAT_BC1_RGB, 16, 4, 4, &offset) == PNBLOCK_OK);
    CHECK(offset == 8 * 8);
    CHECK(level_offset(PNBLOCK_FORMAT_NONE, 16, 4, 1, &offset) == PNBLOCK_INVALID_ARGUMENT);
}

/* Checks that `blocks` of `format`, `size` bytes, decode to within 8 of the
 * image in the channels named by the first `count` of `channels`. */
static void check_close(uint32_t format, const uint8_t *blocks, size_t size,
                        uint32_t pixels, const int *channels, int count) {
    static uint8_t decoded[PIXELS], own[PIXELS];
    pnblock_pixels_mut out;
    size_t i;
    int c;

    for (i = 0; i < WIDTH * HEIGHT; i++) {
        for (c = 0; c < count; c++) {
            own[i * count + c] = image[4 * i + channels[c]];
        }
    }
    memset(&out, 0, sizeof out);
    out.struct_size = sizeof out;
    out.data = decoded;
    out.size = sizeof decoded;
    out.width = WIDTH;
    out.height = HEIGHT;
    out.format = pixels;
    CHECK(pnblock_decode(format, blocks, size, &out, NULL) == PNBLOCK_OK);
    CHECK(furthest(own, decoded, (size_t)WIDTH * HEIGHT * count) <= 8);
}

/* A cut-out keeps the pixels whose alpha is at least the cutoff. */
static void test_cutout(void) {
    static uint8_t cut[PIXELS], blocks[BLOCKS / 2];
    pnblock_pixels pixels;
    uint8_t *shown;
    double psnr = 0;
    size_t i;

    memcpy(cut, image, sizeof cut);
    for (i = 0; i < WIDTH * HEIGHT; i++) {
        cut[4 * i + 3] = (uint8_t)(2 * (i % WIDTH));
    }
    memset(&pixels, 0, sizeof pixels);
    pixels.struct_size = sizeof pixels;
    pixels.data = cut;
    pixels.size = sizeof cut;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;
    CHECK(encode_cutout(&pixels, 50, blocks, sizeof blocks, &psnr) == PNBLOCK_OK);
    CHECK(psnr > 35);
    shown = decode_rgba8(PNBLOCK_FORMAT_BC1_RGBA, blocks, sizeof blocks, WIDTH, HEIGHT);
    CHECK(shown != NULL);
    for (i = 0; shown != NULL && i < WIDTH * HEIGHT; i++) {
        CHECK(shown[4 * i + 3] == (cut[4 * i + 3] < 50 ? 0 : 255));
    }
    free(shown);
}

/* Every format that is encoded from RGBA8, by the simple call, and BC4 of a
 * channel by its settings. */
static void test_simple_encodes(void) {
    static const int rgba[4] = {0, 1, 2, 3}, green[1] = {1};
    static uint8_t blocks[BLOCKS / 2];
    pnblock_pixels pixels;
    uint8_t *made;
    size_t size = 0;
    double psnr = 0;

    made = encode_rgba8(PNBLOCK_FORMAT_BC7, image, WIDTH, HEIGHT, &size);
    CHECK(made != NULL && size == BLOCKS);
    check_close(PNBLOCK_FORMAT_BC7, made, size, PNBLOCK_PIXELS_RGBA8, rgba, 4);
    free(made);
    made = encode_rgba8(PNBLOCK_FORMAT_BC5_UNORM, image, WIDTH, HEIGHT, &size);
    CHECK(made != NULL && size == BLOCKS);
    check_close(PNBLOCK_FORMAT_BC5_UNORM, made, size, PNBLOCK_PIXELS_RG8, rgba, 2);
    free(made);
    made = encode_rgba8(PNBLOCK_FORMAT_BC1_RGB, image, WIDTH, HEIGHT, &size);
    CHECK(made != NULL && size == BLOCKS / 2);
    check_close(PNBLOCK_FORMAT_BC1_RGB, made, size, PNBLOCK_PIXELS_RGBA8, rgba, 4);
    free(made);
    made = encode_rgba8(PNBLOCK_FORMAT_BC2, image, WIDTH, HEIGHT, &size);
    CHECK(made != NULL && size == BLOCKS);
    check_close(PNBLOCK_FORMAT_BC2, made, size, PNBLOCK_PIXELS_RGBA8, rgba, 4);
    free(made);
    made = encode_rgba8(PNBLOCK_FORMAT_BC3, image, WIDTH, HEIGHT, &size);
    CHECK(made != NULL && size == BLOCKS);
    check_close(PNBLOCK_FORMAT_BC3, made, size, PNBLOCK_PIXELS_RGBA8, rgba, 4);
    free(made);
    made = encode_rgba8(PNBLOCK_FORMAT_BC4_UNORM, image, WIDTH, HEIGHT, &size);
    CHECK(made != NULL && size == BLOCKS / 2);
    check_close(PNBLOCK_FORMAT_BC4_UNORM, made, size, PNBLOCK_PIXELS_R8, rgba, 1);
    free(made);

    memset(&pixels, 0, sizeof pixels);
    pixels.struct_size = sizeof pixels;
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;
    CHECK(encode_roughness(&pixels, blocks, sizeof blocks, &psnr) == PNBLOCK_OK);
    CHECK(psnr > 45);
    check_close(PNBLOCK_FORMAT_BC4_UNORM, blocks, sizeof blocks, PNBLOCK_PIXELS_R8, green, 1);
}

/* A sky's blocks are close to its half floats, and are those of the simple
 * call. */
static void test_sky(void) {
    static uint16_t sky[PIXELS], decoded[PIXELS];
    static uint8_t blocks[BLOCKS], simple[BLOCKS];
    pnblock_pixels pixels;
    pnblock_pixels_mut out;
    double psnr = 0;
    size_t i;

    /* From 0.5 to about 4, but for an alpha of 1. */
    for (i = 0; i < PIXELS; i++) {
        sky[i] = (uint16_t)(i % 4 == 3 ? 0x3c00 : 0x3800 + 12 * image[i]);
    }
    CHECK(encode_sky(sky, WIDTH, HEIGHT, blocks, sizeof blocks, &psnr) == PNBLOCK_OK);
    CHECK(psnr > 60);

    memset(&out, 0, sizeof out);
    out.struct_size = sizeof out;
    out.data = (uint8_t *)decoded;
    out.size = sizeof decoded;
    out.width = WIDTH;
    out.height = HEIGHT;
    out.format = PNBLOCK_PIXELS_RGBA16F;
    CHECK(pnblock_decode(PNBLOCK_FORMAT_BC6H_UFLOAT, blocks, sizeof blocks, &out, NULL) ==
          PNBLOCK_OK);
    for (i = 0; i < PIXELS; i++) {
        /* In steps of a half float, of which 1 has 1,024 to 2. */
        int apart = (int)decoded[i] - (int)sky[i];
        CHECK(apart >= -64 && apart <= 64);
    }

    memset(&pixels, 0, sizeof pixels);
    pixels.struct_size = sizeof pixels;
    pixels.data = (const uint8_t *)sky;
    pixels.size = sizeof sky;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA16F;
    CHECK(pnblock_encode(PNBLOCK_FORMAT_BC6H_UFLOAT, PNBLOCK_EFFORT_DEFAULT, &pixels, simple,
                         sizeof simple, NULL) == PNBLOCK_OK);
    CHECK(memcmp(simple, blocks, sizeof blocks) == 0);
}

static void test_encodes(void) {
    static uint8_t blocks[BLOCKS], bands[BLOCKS], decoded[PIXELS];
    pnblock_pixels pixels;
    pnblock_bc7_settings settings;
    pnblock_bc7_report whole, total;
    pnblock_pool *pool;
    uint8_t *made;
    size_t size = 0;
    bool keep = false;

    made = encode_bc7(image, WIDTH, HEIGHT, &size);
    CHECK(made != NULL && size == sizeof blocks);
    CHECK(decode_bc7(made, size, WIDTH, HEIGHT, decoded, sizeof decoded) == PNBLOCK_OK);
    CHECK(furthest(image, decoded, sizeof image) <= 16);
    free(made);

    memset(&pixels, 0, sizeof pixels);
    pixels.struct_size = sizeof pixels;
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;
    CHECK(encode_for_viewer(&pixels, blocks, sizeof blocks, &keep) == PNBLOCK_OK);
    CHECK(keep);

    /* The bands' blocks and report are the whole image's, with RDO too,
     * which chooses each row of blocks beside the one above. */
    memset(&settings, 0, sizeof settings);
    settings.struct_size = sizeof settings;
    settings.effort = PNBLOCK_EFFORT_FASTEST;
    settings.rdo = PNBLOCK_RDO_STANDARD;
    memset(&whole, 0, sizeof whole);
    whole.struct_size = sizeof whole;
    CHECK(pnblock_bc7_encode(&settings, &pixels, blocks, sizeof blocks, NULL, &whole) ==
          PNBLOCK_OK);
    CHECK(whole.rewritten > 0);
    CHECK(encode_in_bands(&settings, image, WIDTH, HEIGHT, bands, &total) == PNBLOCK_OK);
    CHECK(memcmp(bands, blocks, sizeof blocks) == 0);
    /* The PSNR to a rounding, and everything else exactly. */
    CHECK(total.psnr - whole.psnr < 1e-9 && whole.psnr - total.psnr < 1e-9);
    total.psnr = whole.psnr;
    CHECK(memcmp(&total, &whole, sizeof whole) == 0);

    /* On a pool, the blocks are those of one thread. */
    made = encode_rgba8(PNBLOCK_FORMAT_BC7, image, WIDTH, HEIGHT, &size);
    CHECK(made != NULL && size == sizeof bands);
    pool = pnblock_pool_new(0);
    CHECK(pool != NULL);
    memset(bands, 0, sizeof bands);
    CHECK(encode_on_pool(PNBLOCK_FORMAT_BC7, &pixels, bands, sizeof bands, pool) == PNBLOCK_OK);
    CHECK(made != NULL && memcmp(bands, made, sizeof bands) == 0);
    pnblock_pool_free(pool);
    free(made);
}

int main(void) {
    uint32_t x, y;

    if (pnblock_abi_version() != PNBLOCK_ABI_VERSION) {
        fprintf(stderr, "pnblock %s has another ABI\n", pnblock_version());
        return 1;
    }
    printf("pnblock %s, using %s\n", pnblock_version(), pnblock_instruction_set());

    /* Smooth colour, opaque. */
    for (y = 0; y < HEIGHT; y++) {
        for (x = 0; x < WIDTH; x++) {
            uint8_t *pixel = image + 4 * (y * WIDTH + x);
            pixel[0] = (uint8_t)(x * 3);
            pixel[1] = (uint8_t)(y + x / 2);
            pixel[2] = (uint8_t)(200 - y);
            pixel[3] = 255;
        }
    }
    test_decodes();
    test_formats();
    test_simple_encodes();
    test_cutout();
    test_sky();
    test_encodes();
    if (failures) {
        fprintf(stderr, "%d checks of the guide's examples failed\n", failures);
        return 1;
    }
    return 0;
}
