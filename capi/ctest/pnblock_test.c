/* SPDX-License-Identifier: MIT OR Apache-2.0 */

/*
 * Calls every function in pnblock.h, as a C program linked to the library
 * does, and checks every struct's layout as the compiler sees it. What each
 * function gives is held to the Rust API by the crate's own tests; here the
 * blocks and pixels are held to digests that those tests hold too.
 *
 * `cargo xtask c-test` builds it as C and as C++ against the static library
 * and runs each. It exits 0 when every check passes. With
 * PNBLOCK_TEST_DECODERS defined it leaves out the encoder, for a library
 * built without one. Without PNBLOCK_TEST_PARALLEL it checks that a pool
 * has no threads, as in a library built without `parallel`.
 */

#include <pnblock.h>

#include <stddef.h>
#include <stdio.h>
#include <string.h>

static int failures;

#ifdef __cplusplus
#define LANGUAGE "C++"
#else
#define LANGUAGE "C"
#endif

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__,        \
                    __LINE__, #cond);                                     \
            failures++;                                                   \
        }                                                                 \
    } while (0)

#define CHECK_STATUS(call, want)                                          \
    do {                                                                  \
        pnblock_status got_ = (call);                                     \
        if (got_ != (want)) {                                             \
            fprintf(stderr, "%s:%d: %s gave %u (%s), not %u\n", __FILE__, \
                    __LINE__, #call, (unsigned)got_,                      \
                    pnblock_status_message(got_), (unsigned)(want));      \
            failures++;                                                   \
        }                                                                 \
    } while (0)

#define CHECK_DIGEST(data, len, want)                                     \
    do {                                                                  \
        uint64_t got_ = digest((data), (len));                            \
        if (got_ != (want)) {                                             \
            fprintf(stderr, "%s:%d: the digest of %s is 0x%08lx%08lx\n",  \
                    __FILE__, __LINE__, #data,                            \
                    (unsigned long)(got_ >> 32),                          \
                    (unsigned long)(got_ & 0xffffffffu));                 \
            failures++;                                                   \
        }                                                                 \
    } while (0)

/* Checks that field `f` of `t` lies `off` bytes in, straight after the
 * field before it, which ended `end` bytes in. */
#define LAYOUT_FIELD(t, f, off)                                           \
    do {                                                                  \
        CHECK(offsetof(t, f) == (size_t)(off));                           \
        CHECK(end == (size_t)(off));                                      \
        end = (size_t)(off) + sizeof(((t *)0)->f);                        \
    } while (0)

/* Checks that `t` is `n` bytes, ending where its last field does. */
#define LAYOUT_END(t, n)                                                  \
    do {                                                                  \
        CHECK(end == (size_t)(n));                                        \
        CHECK(sizeof(t) == (size_t)(n));                                  \
        end = 0;                                                          \
    } while (0)

/* Zeroes a struct and sets its struct_size, as the header says to start. */
#define START(s)                                                          \
    do {                                                                  \
        memset(&(s), 0, sizeof(s));                                       \
        (s).struct_size = sizeof(s);                                      \
    } while (0)

/* The test image: 70 by 45 pixels, so that blocks are cropped at both
 * edges. */
#define WIDTH 70
#define HEIGHT 45
#define ROW (4 * WIDTH)
#define PIXELS (ROW * HEIGHT)
#define ACROSS ((WIDTH + 3) / 4 * 16)
#define BLOCKS (ACROSS * ((HEIGHT + 3) / 4))

/* FNV-1a of `len` bytes. */
static uint64_t digest(const uint8_t *data, size_t len) {
    const uint64_t prime = ((uint64_t)1 << 40) | 0x1b3;
    uint64_t hash = ((uint64_t)0xcbf29ce4 << 32) | 0x84222325;
    size_t i;
    for (i = 0; i < len; i++) {
        hash = (hash ^ data[i]) * prime;
    }
    return hash;
}

#define DIGEST(high, low) (((uint64_t)(high) << 32) | (uint64_t)(low))

static int all_equal(const uint8_t *data, size_t len, uint8_t value) {
    size_t i;
    for (i = 0; i < len; i++) {
        if (data[i] != value) {
            return 0;
        }
    }
    return 1;
}

/* Copies an image's rows, of `row` bytes each, from the last to the first. */
static void flip(uint8_t *to, const uint8_t *from, size_t row) {
    size_t y;
    for (y = 0; y < HEIGHT; y++) {
        memcpy(to + y * row, from + (HEIGHT - 1 - y) * row, row);
    }
}

static void test_library(void) {
    uint32_t i, j;
    CHECK(strlen(pnblock_version()) >= 5);
    CHECK(strlen(pnblock_instruction_set()) > 0);
    for (i = PNBLOCK_OK; i <= PNBLOCK_NO_ENCODER; i++) {
        const char *message = pnblock_status_message(i);
        CHECK(strlen(message) > 0);
        for (j = i + 1; j <= PNBLOCK_NO_ENCODER + 1; j++) {
            CHECK(strcmp(message, pnblock_status_message(j)) != 0);
        }
    }
}

static void test_layouts(void) {
    size_t end = 0;

    LAYOUT_FIELD(pnblock_pixels, struct_size, 0);
    LAYOUT_FIELD(pnblock_pixels, data, 8);
    LAYOUT_FIELD(pnblock_pixels, size, 16);
    LAYOUT_FIELD(pnblock_pixels, stride, 24);
    LAYOUT_FIELD(pnblock_pixels, width, 32);
    LAYOUT_FIELD(pnblock_pixels, height, 36);
    LAYOUT_FIELD(pnblock_pixels, format, 40);
    LAYOUT_FIELD(pnblock_pixels, reserved, 44);
    LAYOUT_END(pnblock_pixels, 48);

    LAYOUT_FIELD(pnblock_pixels_mut, struct_size, 0);
    LAYOUT_FIELD(pnblock_pixels_mut, data, 8);
    LAYOUT_FIELD(pnblock_pixels_mut, size, 16);
    LAYOUT_FIELD(pnblock_pixels_mut, stride, 24);
    LAYOUT_FIELD(pnblock_pixels_mut, width, 32);
    LAYOUT_FIELD(pnblock_pixels_mut, height, 36);
    LAYOUT_FIELD(pnblock_pixels_mut, format, 40);
    LAYOUT_FIELD(pnblock_pixels_mut, reserved, 44);
    LAYOUT_END(pnblock_pixels_mut, 48);

    LAYOUT_FIELD(pnblock_decode_params, struct_size, 0);
    LAYOUT_FIELD(pnblock_decode_params, profile, 8);
    LAYOUT_FIELD(pnblock_decode_params, flags, 12);
    LAYOUT_END(pnblock_decode_params, 16);

    LAYOUT_FIELD(pnblock_format_info, struct_size, 0);
    LAYOUT_FIELD(pnblock_format_info, block_bytes, 8);
    LAYOUT_FIELD(pnblock_format_info, block_width, 12);
    LAYOUT_FIELD(pnblock_format_info, block_height, 16);
    LAYOUT_FIELD(pnblock_format_info, channels, 20);
    LAYOUT_FIELD(pnblock_format_info, full_pixel_format, 24);
    LAYOUT_FIELD(pnblock_format_info, has_alpha, 28);
    LAYOUT_FIELD(pnblock_format_info, is_signed, 29);
    LAYOUT_FIELD(pnblock_format_info, is_float, 30);
    LAYOUT_FIELD(pnblock_format_info, reserved, 31);
    LAYOUT_END(pnblock_format_info, 32);

    LAYOUT_FIELD(pnblock_bc7_settings, struct_size, 0);
    LAYOUT_FIELD(pnblock_bc7_settings, effort, 8);
    LAYOUT_FIELD(pnblock_bc7_settings, metric, 12);
    LAYOUT_FIELD(pnblock_bc7_settings, weights, 16);
    LAYOUT_FIELD(pnblock_bc7_settings, rdo, 24);
    LAYOUT_FIELD(pnblock_bc7_settings, escalation, 28);
    LAYOUT_FIELD(pnblock_bc7_settings, threshold, 32);
    LAYOUT_FIELD(pnblock_bc7_settings, flags, 36);
    LAYOUT_END(pnblock_bc7_settings, 40);

    LAYOUT_FIELD(pnblock_bc7_encode_params, struct_size, 0);
    LAYOUT_FIELD(pnblock_bc7_encode_params, scratch, 8);
    LAYOUT_FIELD(pnblock_bc7_encode_params, above, 16);
    LAYOUT_FIELD(pnblock_bc7_encode_params, above_size, 24);
    LAYOUT_FIELD(pnblock_bc7_encode_params, flags, 32);
    LAYOUT_FIELD(pnblock_bc7_encode_params, reserved, 36);
    LAYOUT_FIELD(pnblock_bc7_encode_params, pool, 40);
    LAYOUT_END(pnblock_bc7_encode_params, 48);

    LAYOUT_FIELD(pnblock_bc7_report, struct_size, 0);
    LAYOUT_FIELD(pnblock_bc7_report, error, 8);
    LAYOUT_FIELD(pnblock_bc7_report, worst, 16);
    LAYOUT_FIELD(pnblock_bc7_report, pixels, 24);
    LAYOUT_FIELD(pnblock_bc7_report, modes, 32);
    LAYOUT_FIELD(pnblock_bc7_report, over, 96);
    LAYOUT_FIELD(pnblock_bc7_report, alpha_clear, 104);
    LAYOUT_FIELD(pnblock_bc7_report, alpha_opaque, 112);
    LAYOUT_FIELD(pnblock_bc7_report, alpha_partial, 120);
    LAYOUT_FIELD(pnblock_bc7_report, rewritten, 128);
    LAYOUT_FIELD(pnblock_bc7_report, counted, 136);
    LAYOUT_FIELD(pnblock_bc7_report, reserved, 140);
    LAYOUT_FIELD(pnblock_bc7_report, psnr, 144);
    LAYOUT_END(pnblock_bc7_report, 152);

    LAYOUT_FIELD(pnblock_rgtc_settings, struct_size, 0);
    LAYOUT_FIELD(pnblock_rgtc_settings, format, 8);
    LAYOUT_FIELD(pnblock_rgtc_settings, effort, 12);
    LAYOUT_FIELD(pnblock_rgtc_settings, channel, 16);
    LAYOUT_FIELD(pnblock_rgtc_settings, flags, 20);
    LAYOUT_END(pnblock_rgtc_settings, 24);

    LAYOUT_FIELD(pnblock_encode_params, struct_size, 0);
    LAYOUT_FIELD(pnblock_encode_params, pool, 8);
    LAYOUT_FIELD(pnblock_encode_params, flags, 16);
    LAYOUT_FIELD(pnblock_encode_params, reserved, 20);
    LAYOUT_END(pnblock_encode_params, 24);

    LAYOUT_FIELD(pnblock_rgtc_report, struct_size, 0);
    LAYOUT_FIELD(pnblock_rgtc_report, error, 8);
    LAYOUT_FIELD(pnblock_rgtc_report, worst, 16);
    LAYOUT_FIELD(pnblock_rgtc_report, psnr, 24);
    LAYOUT_FIELD(pnblock_rgtc_report, pixels, 32);
    LAYOUT_FIELD(pnblock_rgtc_report, blocks, 40);
    LAYOUT_FIELD(pnblock_rgtc_report, blocks_eight, 48);
    LAYOUT_FIELD(pnblock_rgtc_report, blocks_six, 56);
    LAYOUT_END(pnblock_rgtc_report, 64);

    LAYOUT_FIELD(pnblock_bc6h_settings, struct_size, 0);
    LAYOUT_FIELD(pnblock_bc6h_settings, format, 8);
    LAYOUT_FIELD(pnblock_bc6h_settings, effort, 12);
    LAYOUT_END(pnblock_bc6h_settings, 16);

    LAYOUT_FIELD(pnblock_bc6h_report, struct_size, 0);
    LAYOUT_FIELD(pnblock_bc6h_report, error, 8);
    LAYOUT_FIELD(pnblock_bc6h_report, worst, 16);
    LAYOUT_FIELD(pnblock_bc6h_report, psnr, 24);
    LAYOUT_FIELD(pnblock_bc6h_report, pixels, 32);
    LAYOUT_FIELD(pnblock_bc6h_report, blocks, 40);
    LAYOUT_END(pnblock_bc6h_report, 48);

    LAYOUT_FIELD(pnblock_s3tc_settings, struct_size, 0);
    LAYOUT_FIELD(pnblock_s3tc_settings, format, 8);
    LAYOUT_FIELD(pnblock_s3tc_settings, effort, 12);
    LAYOUT_FIELD(pnblock_s3tc_settings, metric, 16);
    LAYOUT_FIELD(pnblock_s3tc_settings, weights, 20);
    LAYOUT_FIELD(pnblock_s3tc_settings, alpha_cutoff, 28);
    LAYOUT_FIELD(pnblock_s3tc_settings, escalation, 32);
    LAYOUT_FIELD(pnblock_s3tc_settings, threshold, 36);
    LAYOUT_FIELD(pnblock_s3tc_settings, flags, 40);
    LAYOUT_FIELD(pnblock_s3tc_settings, reserved, 44);
    LAYOUT_END(pnblock_s3tc_settings, 48);

    LAYOUT_FIELD(pnblock_s3tc_report, struct_size, 0);
    LAYOUT_FIELD(pnblock_s3tc_report, error, 8);
    LAYOUT_FIELD(pnblock_s3tc_report, worst, 16);
    LAYOUT_FIELD(pnblock_s3tc_report, psnr, 24);
    LAYOUT_FIELD(pnblock_s3tc_report, pixels, 32);
    LAYOUT_FIELD(pnblock_s3tc_report, transparent, 40);
    LAYOUT_FIELD(pnblock_s3tc_report, blocks, 48);
    LAYOUT_FIELD(pnblock_s3tc_report, blocks_four, 56);
    LAYOUT_FIELD(pnblock_s3tc_report, blocks_three, 64);
    LAYOUT_FIELD(pnblock_s3tc_report, alpha_blocks_eight, 72);
    LAYOUT_FIELD(pnblock_s3tc_report, alpha_blocks_six, 80);
    LAYOUT_FIELD(pnblock_s3tc_report, over, 88);
    LAYOUT_FIELD(pnblock_s3tc_report, counted, 96);
    LAYOUT_FIELD(pnblock_s3tc_report, reserved, 100);
    LAYOUT_END(pnblock_s3tc_report, 104);
}

static void test_formats(void) {
    pnblock_format_info info;
    size_t size = 0;
    uint32_t transfer = 9;
    uint32_t format;

    START(info);
    CHECK_STATUS(pnblock_describe_format(PNBLOCK_FORMAT_BC6H_SFLOAT, &info), PNBLOCK_OK);
    CHECK(info.block_bytes == 16 && info.block_width == 4 && info.block_height == 4);
    CHECK(info.channels == 3 && info.full_pixel_format == PNBLOCK_PIXELS_RGBA16F);
    CHECK(!info.has_alpha && info.is_signed && info.is_float);
    CHECK_STATUS(pnblock_describe_format(PNBLOCK_FORMAT_NONE, &info), PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_describe_format(PNBLOCK_FORMAT_BC7, NULL), PNBLOCK_INVALID_ARGUMENT);

    CHECK(pnblock_decodes_to(PNBLOCK_FORMAT_BC5_SNORM, PNBLOCK_PIXELS_RG32F));
    CHECK(!pnblock_decodes_to(PNBLOCK_FORMAT_BC5_SNORM, PNBLOCK_PIXELS_RGBA8));

    CHECK_STATUS(pnblock_blocks_size(PNBLOCK_FORMAT_BC1_RGB, 10, 6, &size), PNBLOCK_OK);
    CHECK(size == 3 * 2 * 8);
    CHECK_STATUS(pnblock_blocks_size(PNBLOCK_FORMAT_BC7, UINT32_MAX, UINT32_MAX, &size),
                 PNBLOCK_TOO_LARGE);
    CHECK_STATUS(pnblock_pixels_size(PNBLOCK_PIXELS_RGBA8, 10, 6, 0, &size), PNBLOCK_OK);
    CHECK(size == 240);
    CHECK_STATUS(pnblock_pixels_size(PNBLOCK_PIXELS_RGBA8, 10, 6, 64, &size), PNBLOCK_OK);
    CHECK(size == 5 * 64 + 40);
    CHECK_STATUS(pnblock_pixels_size(PNBLOCK_PIXELS_RGBA8, 10, 6, 39, &size), PNBLOCK_BAD_STRIDE);

    /* VK_FORMAT_BC7_SRGB_BLOCK, DXGI_FORMAT_BC1_UNORM, and "DXT5". */
    CHECK(pnblock_format_from_vk(146, &transfer) == PNBLOCK_FORMAT_BC7);
    CHECK(transfer == PNBLOCK_TRANSFER_SRGB);
    CHECK(pnblock_format_from_dxgi(71, &transfer) == PNBLOCK_FORMAT_BC1_RGBA);
    CHECK(transfer == PNBLOCK_TRANSFER_LINEAR);
    CHECK(pnblock_format_from_four_cc(0x35545844) == PNBLOCK_FORMAT_BC3);
    CHECK(pnblock_format_from_vk(0, NULL) == PNBLOCK_FORMAT_NONE);
    CHECK(pnblock_format_to_vk(PNBLOCK_FORMAT_BC7, PNBLOCK_TRANSFER_SRGB) == 146);
    CHECK(pnblock_format_to_dxgi(PNBLOCK_FORMAT_BC7, PNBLOCK_TRANSFER_LINEAR) == 98);
    CHECK(pnblock_format_to_four_cc(PNBLOCK_FORMAT_BC3) == 0x35545844);

    /* A code a format gives names that format again. */
    for (format = PNBLOCK_FORMAT_BC1_RGB; format <= PNBLOCK_FORMAT_BC7; format++) {
        uint32_t code = pnblock_format_to_vk(format, PNBLOCK_TRANSFER_LINEAR);
        CHECK(code != 0 && pnblock_format_from_vk(code, NULL) == format);
    }
}

static void test_decode(void) {
    static uint8_t blocks[BLOCKS], upright[PIXELS], flipped[PIXELS], want[PIXELS];
    /* Two endpoints, white and black, and every pixel the first. */
    static const uint8_t white[8] = {0xff, 0xff, 0, 0, 0, 0, 0, 0};
    uint8_t small[4 * 4 * 4];
    pnblock_pixels_mut out;
    pnblock_decode_params params;
    uint32_t state = 1;
    size_t i;

    START(out);
    out.data = small;
    out.size = sizeof small;
    out.width = 4;
    out.height = 4;
    out.format = PNBLOCK_PIXELS_RGBA8;
    memset(small, 0, sizeof small);
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC1_RGB, white, sizeof white, &out, NULL),
                 PNBLOCK_OK);
    CHECK(all_equal(small, sizeof small, 255));

    /* Blocks that mean nothing in particular decode to something. */
    for (i = 0; i < sizeof blocks; i++) {
        state = (state * 1103515245u + 12345u) & 0x7fffffffu;
        blocks[i] = (uint8_t)(state >> 16);
    }
    out.data = upright;
    out.size = sizeof upright;
    out.width = WIDTH;
    out.height = HEIGHT;
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, &out, NULL),
                 PNBLOCK_OK);
    CHECK_DIGEST(upright, sizeof upright, DIGEST(0xc61a76f4, 0xaa522670));

    START(params);
    params.profile = PNBLOCK_PROFILE_NVIDIA;
    params.flags = PNBLOCK_FLIP_ROWS;
    out.data = flipped;
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, &out, &params),
                 PNBLOCK_OK);
    flip(want, upright, ROW);
    CHECK(memcmp(flipped, want, sizeof want) == 0);

    /* The profile moves BC3's pixels, and none of BC7's. */
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC3, blocks, sizeof blocks, &out, &params),
                 PNBLOCK_OK);
    CHECK_DIGEST(flipped, sizeof flipped, DIGEST(0xe4223ae0, 0x444fa3a9));

    /* Each refusal, with nothing written. */
    memset(flipped, 7, sizeof flipped);
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_NONE, blocks, sizeof blocks, &out, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, NULL, sizeof blocks, &out, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks - 16, &out, NULL),
                 PNBLOCK_BAD_BLOCKS_SIZE);
    params.flags = 2;
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, &out, &params),
                 PNBLOCK_INVALID_ARGUMENT);
    out.stride = ROW - 1;
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, &out, NULL),
                 PNBLOCK_BAD_STRIDE);
    out.stride = 0;
    out.size--;
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, &out, NULL),
                 PNBLOCK_BAD_PIXELS_SIZE);
    out.size++;
    out.format = PNBLOCK_PIXELS_R8;
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, &out, NULL),
                 PNBLOCK_BAD_PIXEL_FORMAT);
    out.format = PNBLOCK_PIXELS_RGBA8;
    out.struct_size = 0;
    CHECK_STATUS(pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, sizeof blocks, &out, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK(all_equal(flipped, sizeof flipped, 7));
}

#ifndef PNBLOCK_TEST_DECODERS
/* The picture the crate's own test encodes to the same digests
 * (`the_c_programs_blocks_are_the_rust_apis`): smooth and busy parts, with
 * clear, partial and opaque alpha. */
static void picture(uint8_t *to) {
    uint32_t x, y;
    for (y = 0; y < HEIGHT; y++) {
        for (x = 0; x < WIDTH; x++) {
            *to++ = (uint8_t)(x * 3 + y);
            *to++ = (uint8_t)(y * 5 + x * y / 9);
            *to++ = (uint8_t)((x ^ y) * 4);
            *to++ = (uint8_t)(x < 20 ? 0 : x > 50 ? 255 : x * 5);
        }
    }
}

/* The picture as half floats, 8 bytes a pixel: a value of 8 bits is 24 steps
 * for each 1 above an eighth. From the 31st row on, blue is under 0. */
static void hdr_picture(uint8_t *to) {
    static uint8_t bytes[PIXELS];
    size_t i;
    picture(bytes);
    for (i = 0; i < sizeof bytes; i++) {
        uint32_t half = 0x3000u + 24u * bytes[i];
        if (i % 4 == 2 && i / ROW >= 30) {
            half |= 0x8000u;
        }
        *to++ = (uint8_t)half;
        *to++ = (uint8_t)(half >> 8);
    }
}

static void test_encode(void) {
    /* By effort, from PNBLOCK_EFFORT_FASTEST. A change to the encoder's
     * blocks moves them, here and in the crate's test. */
    static const uint64_t digests[4] = {
        DIGEST(0xa0e13cc9, 0xcce3a94f),
        DIGEST(0x828a210e, 0x4c758856),
        DIGEST(0x4673b4a7, 0xa874893e),
        DIGEST(0xdbf48f86, 0xecd935e8),
    };
    static uint8_t image[PIXELS], turned[PIXELS];
    static uint8_t blocks[BLOCKS], whole[BLOCKS], bands[BLOCKS];
    pnblock_bc7_scratch *scratch = pnblock_bc7_scratch_new();
    pnblock_bc7_settings settings;
    pnblock_bc7_encode_params params;
    pnblock_bc7_report report, total, band;
    pnblock_pixels pixels;
    uint32_t effort, y;
    uint64_t counted;
    int mode;

    CHECK(scratch != NULL);
    picture(image);
    flip(turned, image, ROW);
    START(settings);
    START(params);
    START(report);
    START(pixels);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;

    /* Each effort, with a scratch and without, and 0 for the default. */
    for (effort = PNBLOCK_EFFORT_FASTEST; effort <= PNBLOCK_EFFORT_DEFAULT; effort++) {
        settings.effort = effort;
        params.scratch = scratch;
        CHECK_STATUS(pnblock_bc7_encode(&settings, &pixels, blocks, sizeof blocks, &params, &report),
                     PNBLOCK_OK);
        CHECK_DIGEST(blocks, sizeof blocks, digests[effort - 1]);
        CHECK(report.pixels == WIDTH * HEIGHT && report.error >= report.worst);
        CHECK(report.worst > 0 && report.counted == 0 && report.over == 0);
        counted = 0;
        for (mode = 0; mode < 8; mode++) {
            counted += report.modes[mode];
        }
        CHECK(counted == BLOCKS / 16);
        params.scratch = NULL;
        CHECK_STATUS(pnblock_bc7_encode(&settings, &pixels, whole, sizeof whole, &params, NULL),
                     PNBLOCK_OK);
        CHECK(memcmp(whole, blocks, sizeof blocks) == 0);
    }
    CHECK_STATUS(pnblock_bc7_encode(NULL, &pixels, whole, sizeof whole, NULL, NULL), PNBLOCK_OK);
    CHECK(memcmp(whole, blocks, sizeof blocks) == 0);

    /* Every option at once, of the image flipped in the call, and of it
     * flipped before. */
    START(settings);
    settings.effort = PNBLOCK_EFFORT_FAST;
    settings.metric = PNBLOCK_METRIC_PERCEPTUAL;
    settings.rdo = PNBLOCK_RDO_STANDARD;
    settings.escalation = PNBLOCK_EFFORT_DEFAULT;
    settings.threshold = 8;
    settings.flags = PNBLOCK_BC7_THRESHOLD | PNBLOCK_BC7_IGNORE_CLEAR_COLOR |
                     PNBLOCK_BC7_ALPHA_COUNTS | PNBLOCK_BC7_EXACT_EXTREMES;
    params.scratch = scratch;
    params.flags = PNBLOCK_FLIP_ROWS;
    CHECK_STATUS(pnblock_bc7_encode(&settings, &pixels, blocks, sizeof blocks, &params, &report),
                 PNBLOCK_OK);
    CHECK(report.counted ==
          (PNBLOCK_COUNTED_OVER | PNBLOCK_COUNTED_ALPHA | PNBLOCK_COUNTED_REWRITTEN));
    CHECK(report.alpha_clear == 20 * HEIGHT && report.alpha_opaque == 19 * HEIGHT);
    CHECK(report.alpha_partial == 31 * HEIGHT && report.rewritten > 0);
    params.flags = 0;
    pixels.data = turned;
    START(total);
    CHECK_STATUS(pnblock_bc7_encode(&settings, &pixels, whole, sizeof whole, &params, &total),
                 PNBLOCK_OK);
    CHECK(memcmp(whole, blocks, sizeof blocks) == 0);
    CHECK(memcmp(&total, &report, sizeof report) == 0);

    /* In bands of 16 rows, each below the last, their reports added up. */
    START(total);
    for (y = 0; y < HEIGHT; y += 16) {
        uint8_t *to = bands + y / 4 * ACROSS;
        pixels.data = turned + y * ROW;
        pixels.height = HEIGHT - y < 16 ? HEIGHT - y : 16;
        pixels.size = (size_t)pixels.height * ROW;
        params.above = y == 0 ? NULL : to - ACROSS;
        params.above_size = y == 0 ? 0 : ACROSS;
        START(band);
        CHECK_STATUS(pnblock_bc7_encode(&settings, &pixels, to,
                                        (size_t)(pixels.height + 3) / 4 * ACROSS, &params, &band),
                     PNBLOCK_OK);
        CHECK_STATUS(pnblock_bc7_report_merge(&total, &band), PNBLOCK_OK);
    }
    CHECK(memcmp(bands, blocks, sizeof blocks) == 0);
    /* The PSNR to a rounding, and everything else exactly. */
    CHECK(total.psnr - report.psnr < 1e-9 && report.psnr - total.psnr < 1e-9);
    total.psnr = report.psnr;
    CHECK(memcmp(&total, &report, sizeof report) == 0);
    CHECK_STATUS(pnblock_bc7_report_merge(&total, NULL), PNBLOCK_INVALID_ARGUMENT);

    /* Each refusal, with nothing written. */
    START(settings);
    START(params);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.height = HEIGHT;
    memset(blocks, 7, sizeof blocks);
    settings.effort = PNBLOCK_EFFORT_DEFAULT + 1;
    CHECK_STATUS(pnblock_bc7_encode(&settings, &pixels, blocks, sizeof blocks, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_bc7_encode(NULL, NULL, blocks, sizeof blocks, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_bc7_encode(NULL, &pixels, NULL, sizeof blocks, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_bc7_encode(NULL, &pixels, blocks, sizeof blocks - 16, NULL, NULL),
                 PNBLOCK_BAD_BLOCKS_SIZE);
    params.above = whole;
    params.above_size = 16;
    CHECK_STATUS(pnblock_bc7_encode(NULL, &pixels, blocks, sizeof blocks, &params, NULL),
                 PNBLOCK_BAD_ABOVE_SIZE);
    pixels.format = PNBLOCK_PIXELS_RG8;
    CHECK_STATUS(pnblock_bc7_encode(NULL, &pixels, blocks, sizeof blocks, NULL, NULL),
                 PNBLOCK_BAD_PIXEL_FORMAT);
    pixels.format = PNBLOCK_PIXELS_RGBA8;
    pixels.stride = 1;
    CHECK_STATUS(pnblock_bc7_encode(NULL, &pixels, blocks, sizeof blocks, NULL, NULL),
                 PNBLOCK_BAD_STRIDE);
    pixels.stride = 0;
    pixels.size--;
    CHECK_STATUS(pnblock_bc7_encode(NULL, &pixels, blocks, sizeof blocks, NULL, NULL),
                 PNBLOCK_BAD_PIXELS_SIZE);
    CHECK(all_equal(blocks, sizeof blocks, 7));

    pnblock_bc7_scratch_free(scratch);
    pnblock_bc7_scratch_free(NULL);
}

/* BC4 of the image's green and BC5 of its red and green, at each effort,
 * flipped and not, with every setting and with each refusal. */
static void test_rgtc(void) {
    /* By effort, from PNBLOCK_EFFORT_FASTEST: BC4's, then BC5's. The crate's
     * test holds them too. */
    static const uint64_t digests[4][2] = {
        {DIGEST(0xe0c0cd19, 0x0a06b425), DIGEST(0x36754e4e, 0x205740d9)},
        {DIGEST(0x4eba9723, 0x38368998), DIGEST(0x53c329d3, 0xc36ef190)},
        {DIGEST(0xa8028e03, 0xb45b919b), DIGEST(0x2ce734ea, 0x0c46d7f6)},
        {DIGEST(0x22f994ac, 0x5271ad29), DIGEST(0x04ed56f2, 0xb8432bb8)},
    };
    static uint8_t image[PIXELS], turned[PIXELS];
    static uint8_t blocks[BLOCKS], other[BLOCKS];
    pnblock_rgtc_settings settings;
    pnblock_encode_params params;
    pnblock_rgtc_report report, flipped;
    pnblock_pixels pixels;
    uint32_t effort, two;
    uint8_t mask[2 * 16], decoded[2 * 16];
    pnblock_pixels_mut out;
    size_t size;

    picture(image);
    flip(turned, image, ROW);
    START(settings);
    settings.channel = PNBLOCK_CHANNEL_GREEN;
    START(params);
    START(report);
    START(pixels);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;

    for (effort = PNBLOCK_EFFORT_FASTEST; effort <= PNBLOCK_EFFORT_DEFAULT; effort++) {
        for (two = 0; two < 2; two++) {
            settings.format = two ? PNBLOCK_FORMAT_BC5_UNORM : PNBLOCK_FORMAT_BC4_UNORM;
            settings.effort = effort;
            size = two ? BLOCKS : BLOCKS / 2;
            pixels.data = image;
            CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, blocks, size, NULL, &report),
                         PNBLOCK_OK);
            CHECK_DIGEST(blocks, size, digests[effort - 1][two]);
            CHECK(report.pixels == WIDTH * HEIGHT && report.blocks == BLOCKS / 16);
            CHECK(report.blocks_eight + report.blocks_six == report.blocks * (two + 1));
            CHECK(report.worst > 0 && report.error >= report.worst);
            CHECK(report.psnr > 20 && report.psnr < 80);

            /* The image flipped before, flipped back in the call. */
            pixels.data = turned;
            params.flags = PNBLOCK_FLIP_ROWS;
            START(flipped);
            CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, other, size, &params, &flipped),
                         PNBLOCK_OK);
            CHECK(memcmp(other, blocks, size) == 0);
            CHECK(memcmp(&flipped, &report, sizeof report) == 0);
        }
    }

    /* A mask of the least and the greatest values, which stay exact, and
     * others between. */
    for (size = 0; size < sizeof mask; size++) {
        mask[size] = (uint8_t)(size % 3 == 0 ? 0 : size % 3 == 1 ? 255 : 40 + 5 * size);
    }
    START(settings);
    settings.format = PNBLOCK_FORMAT_BC4_UNORM;
    settings.flags = PNBLOCK_RGTC_EXACT_EXTREMES;
    START(pixels);
    pixels.data = mask;
    pixels.size = sizeof mask;
    pixels.width = 8;
    pixels.height = 4;
    pixels.format = PNBLOCK_PIXELS_R8;
    CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, blocks, 16, NULL, NULL), PNBLOCK_OK);
    START(out);
    out.data = decoded;
    out.size = sizeof decoded;
    out.width = 8;
    out.height = 4;
    out.format = PNBLOCK_PIXELS_R8;
    CHECK_STATUS(pnblock_decode(settings.format, blocks, 16, &out, NULL), PNBLOCK_OK);
    for (size = 0; size < sizeof mask; size++) {
        CHECK(size % 3 == 2 || decoded[size] == mask[size]);
    }

    /* Each refusal, with nothing written. */
    memset(blocks, 7, sizeof blocks);
    CHECK_STATUS(pnblock_rgtc_encode(NULL, &pixels, blocks, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_rgtc_encode(&settings, NULL, blocks, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, NULL, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, blocks, 32, NULL, NULL),
                 PNBLOCK_BAD_BLOCKS_SIZE);
    settings.format = PNBLOCK_FORMAT_BC5_UNORM;
    CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, blocks, 32, NULL, NULL),
                 PNBLOCK_BAD_PIXEL_FORMAT);
    settings.format = PNBLOCK_FORMAT_BC7;
    CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, blocks, 32, NULL, NULL),
                 PNBLOCK_NO_ENCODER);
    settings.format = PNBLOCK_FORMAT_NONE;
    CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, blocks, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    settings.format = PNBLOCK_FORMAT_BC4_UNORM;
    settings.channel = PNBLOCK_CHANNEL_ALPHA + 1;
    CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, blocks, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK(all_equal(blocks, sizeof blocks, 7));
}

/* BC1 of the image without alpha and with, BC2 and BC3, at each effort,
 * flipped and not, with every setting and with each refusal. */
static void test_s3tc(void) {
    /* By effort, from PNBLOCK_EFFORT_FASTEST, then by format, from
     * PNBLOCK_FORMAT_BC1_RGB. The crate's test holds them too. */
    static const uint64_t digests[4][4] = {
        {DIGEST(0x4ec4dce8, 0x917d3d6c), DIGEST(0x4b10ba12, 0x6456db40),
         DIGEST(0x02e087e6, 0x027251ec), DIGEST(0x5a77a949, 0x8d286632)},
        {DIGEST(0xbde709fb, 0xd6bc6bdf), DIGEST(0x1186639b, 0xbe95d00e),
         DIGEST(0x2f408c91, 0x2866952f), DIGEST(0xc95fb4f8, 0xd2fb0955)},
        {DIGEST(0x754376e9, 0x5696c711), DIGEST(0xe5d6dff3, 0x4d53f401),
         DIGEST(0x867ec6f1, 0x290adb32), DIGEST(0xe7236cb6, 0x627fe3dc)},
        {DIGEST(0x6aa40ecd, 0xdbebe976), DIGEST(0xb7d54937, 0x7de70d4d),
         DIGEST(0xd55c57a2, 0x80792c76), DIGEST(0xa38606b4, 0x3b92ab97)},
    };
    static uint8_t image[PIXELS], turned[PIXELS], decoded[PIXELS];
    static uint8_t blocks[BLOCKS], other[BLOCKS];
    pnblock_s3tc_settings settings;
    pnblock_rgtc_settings channel;
    pnblock_encode_params params;
    pnblock_s3tc_report report, flipped;
    pnblock_pixels pixels;
    pnblock_pixels_mut out;
    uint32_t effort, format;
    size_t size, i;

    picture(image);
    flip(turned, image, ROW);
    START(settings);
    START(params);
    START(report);
    START(pixels);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;

    for (effort = PNBLOCK_EFFORT_FASTEST; effort <= PNBLOCK_EFFORT_DEFAULT; effort++) {
        for (format = PNBLOCK_FORMAT_BC1_RGB; format <= PNBLOCK_FORMAT_BC3; format++) {
            settings.format = format;
            settings.effort = effort;
            size = format < PNBLOCK_FORMAT_BC2 ? BLOCKS / 2 : BLOCKS;
            pixels.data = image;
            CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, size, NULL, &report),
                         PNBLOCK_OK);
            CHECK_DIGEST(blocks, size, digests[effort - 1][format - PNBLOCK_FORMAT_BC1_RGB]);
            CHECK(report.pixels == WIDTH * HEIGHT && report.blocks == BLOCKS / 16);
            CHECK(report.blocks_four + report.blocks_three == report.blocks);
            CHECK(report.blocks_three == 0 || format < PNBLOCK_FORMAT_BC2);
            CHECK(report.alpha_blocks_eight + report.alpha_blocks_six ==
                  (format == PNBLOCK_FORMAT_BC3 ? report.blocks : 0));
            /* The picture's alpha is 125 at x = 25, and 130 at 26. */
            CHECK(report.transparent == (format == PNBLOCK_FORMAT_BC1_RGBA ? 26 * HEIGHT : 0));
            CHECK(report.worst > 0 && report.error >= report.worst);
            CHECK(report.psnr > 20 && report.psnr < 80);
            CHECK(report.counted == 0 && report.over == 0);

            /* The image flipped before, flipped back in the call. */
            pixels.data = turned;
            params.flags = PNBLOCK_FLIP_ROWS;
            START(flipped);
            CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, other, size, &params, &flipped),
                         PNBLOCK_OK);
            CHECK(memcmp(other, blocks, size) == 0);
            CHECK(memcmp(&flipped, &report, sizeof report) == 0);
        }
    }

    /* The first half of each block of BC3, the last of those formats, is the
     * BC4 of the alpha channel. */
    START(channel);
    channel.format = PNBLOCK_FORMAT_BC4_UNORM;
    channel.channel = PNBLOCK_CHANNEL_ALPHA;
    pixels.data = image;
    CHECK_STATUS(pnblock_rgtc_encode(&channel, &pixels, other, BLOCKS / 2, NULL, NULL),
                 PNBLOCK_OK);
    for (i = 0; i < BLOCKS / 16; i++) {
        CHECK(memcmp(blocks + 16 * i, other + 8 * i, 8) == 0);
    }

    /* Every option at once: the pixels whose alpha is under the cutoff, and
     * no others, are transparent. */
    settings.format = PNBLOCK_FORMAT_BC1_RGBA;
    settings.effort = PNBLOCK_EFFORT_FASTEST;
    settings.metric = PNBLOCK_METRIC_WEIGHTS;
    settings.weights[0] = 3;
    settings.weights[1] = 6;
    settings.weights[2] = 1;
    settings.alpha_cutoff = 200;
    settings.threshold = 16;
    settings.escalation = PNBLOCK_EFFORT_DEFAULT;
    settings.flags = PNBLOCK_S3TC_THRESHOLD | PNBLOCK_S3TC_ALPHA_CUTOFF | PNBLOCK_S3TC_BLACK |
                     PNBLOCK_S3TC_EXACT_EXTREMES | PNBLOCK_S3TC_IGNORE_CLEAR_COLOR;
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS / 2, NULL, &report),
                 PNBLOCK_OK);
    CHECK(report.counted == PNBLOCK_COUNTED_OVER && report.over <= report.blocks);
    START(out);
    out.data = decoded;
    out.size = sizeof decoded;
    out.width = WIDTH;
    out.height = HEIGHT;
    out.format = PNBLOCK_PIXELS_RGBA8;
    CHECK_STATUS(pnblock_decode(settings.format, blocks, BLOCKS / 2, &out, NULL), PNBLOCK_OK);
    for (i = 3; i < sizeof decoded; i += 4) {
        CHECK(decoded[i] == (image[i] < 200 ? 0 : 255));
    }

    /* The same options with BC3, where the cutoff changes nothing, and every
     * alpha of 0 or 255 stays exact. */
    settings.format = PNBLOCK_FORMAT_BC3;
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS, NULL, &report),
                 PNBLOCK_OK);
    CHECK(report.counted == PNBLOCK_COUNTED_OVER && report.over <= report.blocks);
    CHECK(report.transparent == 0);
    CHECK_STATUS(pnblock_decode(settings.format, blocks, BLOCKS, &out, NULL), PNBLOCK_OK);
    for (i = 3; i < sizeof decoded; i += 4) {
        CHECK((image[i] != 0 && image[i] != 255) || decoded[i] == image[i]);
    }

    /* Each refusal, with nothing written. */
    memset(blocks, 7, sizeof blocks);
    CHECK_STATUS(pnblock_s3tc_encode(NULL, &pixels, blocks, BLOCKS, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_s3tc_encode(&settings, NULL, blocks, BLOCKS, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, NULL, BLOCKS, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS / 2, NULL, NULL),
                 PNBLOCK_BAD_BLOCKS_SIZE);
    settings.alpha_cutoff = 256;
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    settings.alpha_cutoff = 0;
    settings.metric = PNBLOCK_METRIC_WEIGHTS + 1;
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    settings.metric = PNBLOCK_METRIC_UNIFORM;
    settings.format = PNBLOCK_FORMAT_BC5_UNORM;
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS, NULL, NULL),
                 PNBLOCK_NO_ENCODER);
    settings.format = PNBLOCK_FORMAT_NONE;
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    settings.format = PNBLOCK_FORMAT_BC1_RGB;
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS, NULL, NULL),
                 PNBLOCK_BAD_BLOCKS_SIZE);
    pixels.format = PNBLOCK_PIXELS_RG8;
    CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, blocks, BLOCKS / 2, NULL, NULL),
                 PNBLOCK_BAD_PIXEL_FORMAT);
    CHECK(all_equal(blocks, sizeof blocks, 7));
}

/* The half float at `half`, in steps from 0, as the format that is signed or
 * not holds it. */
static int steps(const uint8_t *half, uint32_t is_signed) {
    const int bits = half[0] | half[1] << 8;
    const int magnitude = bits & 0x7fff;
    return bits < 0x8000 ? magnitude : is_signed ? -magnitude : 0;
}

/* Checks that the error `report` gives is what `blocks` of BC6H decode to,
 * against the image `half`, of as many half floats as the picture has. */
static void check_bc6h_report(const pnblock_bc6h_report *report, const uint8_t *half,
                              const uint8_t *blocks, uint32_t is_signed) {
    static uint8_t decoded[2 * PIXELS];
    double errors[BLOCKS / 16] = {0}, error = 0, worst = 0;
    pnblock_pixels_mut out;
    size_t i;

    START(out);
    out.data = decoded;
    out.size = sizeof decoded;
    out.width = WIDTH;
    out.height = HEIGHT;
    out.format = PNBLOCK_PIXELS_RGBA16F;
    CHECK_STATUS(pnblock_decode(is_signed ? PNBLOCK_FORMAT_BC6H_SFLOAT : PNBLOCK_FORMAT_BC6H_UFLOAT,
                                blocks, BLOCKS, &out, NULL),
                 PNBLOCK_OK);
    for (i = 0; i < PIXELS; i++) {
        /* A pixel is four values, the last of them alpha, which does not count. */
        const size_t x = i % ROW / 4, y = i / ROW;
        const double apart = steps(decoded + 2 * i, is_signed) - steps(half + 2 * i, is_signed);
        if (i % 4 < 3) {
            errors[y / 4 * (ACROSS / 16) + x / 4] += apart * apart;
        }
    }
    for (i = 0; i < BLOCKS / 16; i++) {
        error += errors[i];
        worst = errors[i] > worst ? errors[i] : worst;
    }
    /* Whole numbers, which a double holds exactly. */
    CHECK(report->error == error && report->worst == worst);
}

/* BC6H of the picture as half floats, unsigned and signed, at each effort,
 * flipped and not, and with each refusal. */
static void test_bc6h(void) {
    /* A NaN, infinity and -1, with an alpha that is not read; and what the
     * unsigned format holds in their place: 0, 65,504 and 0, with no alpha. */
    static const uint8_t lacking[8] = {0x00, 0x7e, 0x00, 0x7c, 0x00, 0xbc, 0x00, 0x7e};
    static const uint8_t held[8] = {0x00, 0x00, 0xff, 0x7b, 0x00, 0x00, 0x00, 0x3c};
    static uint8_t image[2 * PIXELS], turned[2 * PIXELS];
    static uint8_t blocks[BLOCKS], other[BLOCKS];
    uint8_t small[4 * 4 * 8], decoded[4 * 4 * 8];
    pnblock_bc6h_settings settings;
    pnblock_encode_params params;
    pnblock_bc6h_report report, flipped;
    pnblock_pixels pixels;
    pnblock_pixels_mut out;
    uint32_t effort, is_signed;
    size_t i;

    hdr_picture(image);
    flip(turned, image, 2 * ROW);
    START(settings);
    START(params);
    START(report);
    START(pixels);
    pixels.size = sizeof image;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA16F;

    for (effort = PNBLOCK_EFFORT_FASTEST; effort <= PNBLOCK_EFFORT_DEFAULT; effort++) {
        for (is_signed = 0; is_signed < 2; is_signed++) {
            settings.format = is_signed ? PNBLOCK_FORMAT_BC6H_SFLOAT : PNBLOCK_FORMAT_BC6H_UFLOAT;
            settings.effort = effort;
            pixels.data = image;
            CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, blocks, sizeof blocks, NULL,
                                             &report),
                         PNBLOCK_OK);
            check_bc6h_report(&report, image, blocks, is_signed);
            CHECK(report.pixels == WIDTH * HEIGHT && report.blocks == BLOCKS / 16);
            CHECK(report.worst > 0 && report.error >= report.worst);
            CHECK(report.psnr > 40 && report.psnr < 80);

            /* The image flipped before, flipped back in the call. */
            pixels.data = turned;
            params.flags = PNBLOCK_FLIP_ROWS;
            START(flipped);
            CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, other, sizeof other, &params,
                                             &flipped),
                         PNBLOCK_OK);
            CHECK(memcmp(other, blocks, sizeof blocks) == 0);
            CHECK(memcmp(&flipped, &report, sizeof report) == 0);
        }
    }

    /* A block of numbers that the format lacks holds what the header says,
     * exactly, and nothing counts as error. */
    for (i = 0; i < sizeof small; i += sizeof lacking) {
        memcpy(small + i, lacking, sizeof lacking);
    }
    START(settings);
    settings.format = PNBLOCK_FORMAT_BC6H_UFLOAT;
    START(pixels);
    pixels.data = small;
    pixels.size = sizeof small;
    pixels.width = 4;
    pixels.height = 4;
    pixels.format = PNBLOCK_PIXELS_RGBA16F;
    CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, blocks, 16, NULL, &report), PNBLOCK_OK);
    CHECK(report.error == 0 && report.worst == 0 && report.psnr > 1e300);
    START(out);
    out.data = decoded;
    out.size = sizeof decoded;
    out.width = 4;
    out.height = 4;
    out.format = PNBLOCK_PIXELS_RGBA16F;
    CHECK_STATUS(pnblock_decode(settings.format, blocks, 16, &out, NULL), PNBLOCK_OK);
    for (i = 0; i < sizeof decoded; i += sizeof held) {
        CHECK(memcmp(decoded + i, held, sizeof held) == 0);
    }

    /* Each refusal, with nothing written. */
    memset(blocks, 7, sizeof blocks);
    CHECK_STATUS(pnblock_bc6h_encode(NULL, &pixels, blocks, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_bc6h_encode(&settings, NULL, blocks, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, NULL, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, blocks, 32, NULL, NULL),
                 PNBLOCK_BAD_BLOCKS_SIZE);
    settings.effort = PNBLOCK_EFFORT_DEFAULT + 1;
    CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, blocks, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    settings.effort = 0;
    settings.format = PNBLOCK_FORMAT_BC7;
    CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, blocks, 16, NULL, NULL),
                 PNBLOCK_NO_ENCODER);
    settings.format = PNBLOCK_FORMAT_NONE;
    CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, blocks, 16, NULL, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    settings.format = PNBLOCK_FORMAT_BC6H_SFLOAT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;
    CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, blocks, 16, NULL, NULL),
                 PNBLOCK_BAD_PIXEL_FORMAT);
    CHECK(all_equal(blocks, sizeof blocks, 7));
}

/* The encode to any format gives the blocks of the format's own, with its
 * defaults, flipped and not. */
static void test_encode_any(void) {
    static uint8_t image[PIXELS], turned[PIXELS], blocks[BLOCKS], want[BLOCKS];
    static uint8_t hdr[2 * PIXELS], hdr_turned[2 * PIXELS];
    pnblock_bc7_settings bc7;
    pnblock_bc6h_settings bc6h;
    pnblock_rgtc_settings rgtc;
    pnblock_s3tc_settings s3tc;
    pnblock_encode_params params;
    pnblock_pixels pixels;
    uint32_t format;
    size_t size;

    CHECK(pnblock_encodes_from(PNBLOCK_FORMAT_BC5_UNORM, PNBLOCK_PIXELS_RGBA8));
    CHECK(!pnblock_encodes_from(PNBLOCK_FORMAT_BC5_SNORM, PNBLOCK_PIXELS_RGBA8));
    CHECK(pnblock_encodes_from(PNBLOCK_FORMAT_BC1_RGB, PNBLOCK_PIXELS_RGB8));
    CHECK(pnblock_encodes_from(PNBLOCK_FORMAT_BC2, PNBLOCK_PIXELS_BGRA8));
    CHECK(pnblock_encodes_from(PNBLOCK_FORMAT_BC3, PNBLOCK_PIXELS_RGBA8));
    CHECK(pnblock_encodes_from(PNBLOCK_FORMAT_BC6H_UFLOAT, PNBLOCK_PIXELS_RGBA16F));
    CHECK(pnblock_encodes_from(PNBLOCK_FORMAT_BC6H_SFLOAT, PNBLOCK_PIXELS_RGBA32F));
    CHECK(!pnblock_encodes_from(PNBLOCK_FORMAT_BC6H_UFLOAT, PNBLOCK_PIXELS_RGBA8));

    picture(image);
    flip(turned, image, ROW);
    START(params);
    params.flags = PNBLOCK_FLIP_ROWS;
    START(pixels);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;

    START(bc7);
    bc7.effort = PNBLOCK_EFFORT_FAST;
    CHECK_STATUS(pnblock_bc7_encode(&bc7, &pixels, want, sizeof want, NULL, NULL), PNBLOCK_OK);
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_BC7, PNBLOCK_EFFORT_FAST, &pixels, blocks,
                                sizeof blocks, NULL),
                 PNBLOCK_OK);
    CHECK(memcmp(blocks, want, sizeof want) == 0);
    pixels.data = turned;
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_BC7, PNBLOCK_EFFORT_FAST, &pixels, blocks,
                                sizeof blocks, &params),
                 PNBLOCK_OK);
    CHECK(memcmp(blocks, want, sizeof want) == 0);
    pixels.data = image;

    /* 0 is the default effort. */
    START(rgtc);
    rgtc.format = PNBLOCK_FORMAT_BC5_UNORM;
    CHECK_STATUS(pnblock_rgtc_encode(&rgtc, &pixels, want, sizeof want, NULL, NULL), PNBLOCK_OK);
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_BC5_UNORM, 0, &pixels, blocks, sizeof blocks, NULL),
                 PNBLOCK_OK);
    CHECK(memcmp(blocks, want, sizeof want) == 0);
    pixels.data = turned;
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_BC5_UNORM, 0, &pixels, blocks, sizeof blocks,
                                &params),
                 PNBLOCK_OK);
    CHECK(memcmp(blocks, want, sizeof want) == 0);
    pixels.data = image;

    START(s3tc);
    for (format = PNBLOCK_FORMAT_BC1_RGB; format <= PNBLOCK_FORMAT_BC3; format++) {
        s3tc.format = format;
        size = format < PNBLOCK_FORMAT_BC2 ? BLOCKS / 2 : BLOCKS;
        CHECK_STATUS(pnblock_s3tc_encode(&s3tc, &pixels, want, size, NULL, NULL), PNBLOCK_OK);
        CHECK_STATUS(pnblock_encode(format, 0, &pixels, blocks, size, NULL), PNBLOCK_OK);
        CHECK(memcmp(blocks, want, size) == 0);
        pixels.data = turned;
        CHECK_STATUS(pnblock_encode(format, 0, &pixels, blocks, size, &params), PNBLOCK_OK);
        CHECK(memcmp(blocks, want, size) == 0);
        pixels.data = image;
    }

    START(bc6h);
    hdr_picture(hdr);
    flip(hdr_turned, hdr, 2 * ROW);
    pixels.data = hdr;
    pixels.size = sizeof hdr;
    pixels.format = PNBLOCK_PIXELS_RGBA16F;
    for (format = PNBLOCK_FORMAT_BC6H_UFLOAT; format <= PNBLOCK_FORMAT_BC6H_SFLOAT; format++) {
        bc6h.format = format;
        CHECK_STATUS(pnblock_bc6h_encode(&bc6h, &pixels, want, sizeof want, NULL, NULL),
                     PNBLOCK_OK);
        CHECK_STATUS(pnblock_encode(format, 0, &pixels, blocks, sizeof blocks, NULL), PNBLOCK_OK);
        CHECK(memcmp(blocks, want, sizeof want) == 0);
        pixels.data = hdr_turned;
        CHECK_STATUS(pnblock_encode(format, 0, &pixels, blocks, sizeof blocks, &params),
                     PNBLOCK_OK);
        CHECK(memcmp(blocks, want, sizeof want) == 0);
        pixels.data = hdr;
    }
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.format = PNBLOCK_PIXELS_RGBA8;

    /* A format that is not encoded from the pixels is refused as that. Every
     * one is encoded from some. */
    memset(blocks, 7, sizeof blocks);
    for (format = PNBLOCK_FORMAT_BC1_RGB; format <= PNBLOCK_FORMAT_BC7; format++) {
        const pnblock_status refusal = pnblock_encodes_from(format, pixels.format)
                                           ? PNBLOCK_BAD_BLOCKS_SIZE
                                           : PNBLOCK_BAD_PIXEL_FORMAT;
        uint32_t from = PNBLOCK_PIXELS_R8;
        while (from <= PNBLOCK_PIXELS_RG32F && !pnblock_encodes_from(format, from)) {
            from++;
        }
        CHECK(from <= PNBLOCK_PIXELS_RG32F);
        CHECK_STATUS(pnblock_encode(format, PNBLOCK_EFFORT_FASTEST, &pixels, blocks, 8, NULL),
                     refusal);
    }
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_BC7, PNBLOCK_EFFORT_DEFAULT + 1, &pixels, blocks,
                                sizeof blocks, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_NONE, 0, &pixels, blocks, sizeof blocks, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_BC7, 0, NULL, blocks, sizeof blocks, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_BC7, 0, &pixels, NULL, sizeof blocks, NULL),
                 PNBLOCK_INVALID_ARGUMENT);
    params.flags = 2;
    CHECK_STATUS(pnblock_encode(PNBLOCK_FORMAT_BC7, 0, &pixels, blocks, sizeof blocks, &params),
                 PNBLOCK_INVALID_ARGUMENT);
    CHECK(all_equal(blocks, sizeof blocks, 7));
}

/* A BC4 encode on `pool`, of an image that its threads share, gives the
 * blocks and the report of the calling thread's alone, flipped and not. So
 * does the encode to any format, which has no report. */
static void test_rgtc_pool(const pnblock_pool *pool) {
    enum { SIDE = 512 };
    static uint8_t image[SIDE * SIDE], alone[SIDE * SIDE / 2], pooled[SIDE * SIDE / 2];
    pnblock_rgtc_settings settings;
    pnblock_encode_params params;
    pnblock_rgtc_report want, got;
    pnblock_pixels pixels;
    uint32_t x, y, flags;

    for (y = 0; y < SIDE; y++) {
        for (x = 0; x < SIDE; x++) {
            image[y * SIDE + x] = (uint8_t)(x / 2 + (x * y) % 23);
        }
    }
    START(settings);
    settings.format = PNBLOCK_FORMAT_BC4_UNORM;
    START(params);
    START(pixels);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = SIDE;
    pixels.height = SIDE;
    pixels.format = PNBLOCK_PIXELS_R8;
    for (flags = 0; flags <= PNBLOCK_FLIP_ROWS; flags += PNBLOCK_FLIP_ROWS) {
        params.flags = flags;
        params.pool = NULL;
        START(want);
        CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, alone, sizeof alone, &params, &want),
                     PNBLOCK_OK);
        params.pool = pool;
        START(got);
        CHECK_STATUS(pnblock_rgtc_encode(&settings, &pixels, pooled, sizeof pooled, &params, &got),
                     PNBLOCK_OK);
        CHECK(memcmp(pooled, alone, sizeof alone) == 0);
        CHECK(memcmp(&got, &want, sizeof want) == 0);
        memset(pooled, 0, sizeof pooled);
        CHECK_STATUS(pnblock_encode(settings.format, settings.effort, &pixels, pooled,
                                    sizeof pooled, &params),
                     PNBLOCK_OK);
        CHECK(memcmp(pooled, alone, sizeof alone) == 0);
    }
}

/* The same of an encode to `format`, BC1 with alpha or BC3. */
static void test_s3tc_pool(const pnblock_pool *pool, uint32_t format) {
    enum { SIDE = 256 };
    static uint8_t image[SIDE * SIDE * 4], alone[SIDE * SIDE], pooled[SIDE * SIDE];
    const size_t size = format == PNBLOCK_FORMAT_BC3 ? SIDE * SIDE : SIDE * SIDE / 2;
    pnblock_s3tc_settings settings;
    pnblock_encode_params params;
    pnblock_s3tc_report want, got;
    pnblock_pixels pixels;
    uint32_t x, y, flags;

    for (y = 0; y < SIDE; y++) {
        for (x = 0; x < SIDE; x++) {
            uint8_t *pixel = image + 4 * (y * SIDE + x);
            pixel[0] = (uint8_t)(x + (x * y) % 23);
            pixel[1] = (uint8_t)y;
            pixel[2] = (uint8_t)(x ^ y);
            pixel[3] = (uint8_t)(x + y);
        }
    }
    START(settings);
    settings.format = format;
    settings.threshold = 16;
    settings.flags = PNBLOCK_S3TC_THRESHOLD;
    START(params);
    START(pixels);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = SIDE;
    pixels.height = SIDE;
    pixels.format = PNBLOCK_PIXELS_RGBA8;
    for (flags = 0; flags <= PNBLOCK_FLIP_ROWS; flags += PNBLOCK_FLIP_ROWS) {
        params.flags = flags;
        params.pool = NULL;
        START(want);
        CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, alone, size, &params, &want),
                     PNBLOCK_OK);
        params.pool = pool;
        START(got);
        CHECK_STATUS(pnblock_s3tc_encode(&settings, &pixels, pooled, size, &params, &got),
                     PNBLOCK_OK);
        CHECK(memcmp(pooled, alone, size) == 0);
        CHECK(memcmp(&got, &want, sizeof want) == 0);
        memset(pooled, 0, sizeof pooled);
        CHECK_STATUS(pnblock_encode(format, settings.effort, &pixels, pooled, size, &params),
                     PNBLOCK_OK);
        CHECK(memcmp(pooled, alone, size) == 0);
    }
}

/* The same of an encode to BC6H. */
static void test_bc6h_pool(const pnblock_pool *pool) {
    enum { SIDE = 256 };
    static uint8_t image[SIDE * SIDE * 8], alone[SIDE * SIDE], pooled[SIDE * SIDE];
    pnblock_bc6h_settings settings;
    pnblock_encode_params params;
    pnblock_bc6h_report want, got;
    pnblock_pixels pixels;
    uint32_t x, y, c, flags;

    for (y = 0; y < SIDE; y++) {
        for (x = 0; x < SIDE; x++) {
            const uint32_t steps[4] = {8 * x + (x * y) % 97, 8 * y, 5 * (x ^ y), 0};
            uint8_t *pixel = image + 8 * (y * SIDE + x);
            for (c = 0; c < 4; c++) {
                const uint32_t half = 0x3800u + steps[c];
                pixel[2 * c] = (uint8_t)half;
                pixel[2 * c + 1] = (uint8_t)(half >> 8);
            }
        }
    }
    START(settings);
    settings.format = PNBLOCK_FORMAT_BC6H_UFLOAT;
    START(params);
    START(pixels);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = SIDE;
    pixels.height = SIDE;
    pixels.format = PNBLOCK_PIXELS_RGBA16F;
    for (flags = 0; flags <= PNBLOCK_FLIP_ROWS; flags += PNBLOCK_FLIP_ROWS) {
        params.flags = flags;
        params.pool = NULL;
        START(want);
        CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, alone, sizeof alone, &params, &want),
                     PNBLOCK_OK);
        params.pool = pool;
        START(got);
        CHECK_STATUS(pnblock_bc6h_encode(&settings, &pixels, pooled, sizeof pooled, &params, &got),
                     PNBLOCK_OK);
        CHECK(memcmp(pooled, alone, sizeof alone) == 0);
        CHECK(memcmp(&got, &want, sizeof want) == 0);
        memset(pooled, 0, sizeof pooled);
        CHECK_STATUS(pnblock_encode(settings.format, settings.effort, &pixels, pooled,
                                    sizeof pooled, &params),
                     PNBLOCK_OK);
        CHECK(memcmp(pooled, alone, sizeof alone) == 0);
    }
}

/* Encodes on a pool, with RDO and without, flipped and not, give the blocks
 * and the report of the calling thread's alone. */
static void test_pool(void) {
    static uint8_t image[PIXELS], alone[BLOCKS], pooled[BLOCKS];
    pnblock_pool *pool = pnblock_pool_new(3);
    pnblock_pool *one = pnblock_pool_new(1);
    pnblock_pool *all = pnblock_pool_new(0);
    pnblock_bc7_settings settings;
    pnblock_bc7_encode_params params;
    pnblock_bc7_report want, got;
    pnblock_pixels pixels;
    uint32_t threads, rdo, flags;

    CHECK(pool != NULL && one != NULL && all != NULL);
    threads = pnblock_pool_threads(pool);
    CHECK(threads >= 1 && threads <= 3 && threads <= pnblock_pool_threads(all));
    CHECK(pnblock_pool_threads(one) == 1);
    CHECK(pnblock_pool_threads(NULL) == 0);
#ifndef PNBLOCK_TEST_PARALLEL
    CHECK(pnblock_pool_threads(all) == 1);
#endif

    picture(image);
    START(settings);
    START(params);
    START(pixels);
    pixels.data = image;
    pixels.size = sizeof image;
    pixels.width = WIDTH;
    pixels.height = HEIGHT;
    pixels.format = PNBLOCK_PIXELS_RGBA8;
    settings.effort = PNBLOCK_EFFORT_FASTEST;
    settings.threshold = 8;
    settings.flags = PNBLOCK_BC7_THRESHOLD | PNBLOCK_BC7_ALPHA_COUNTS;
    for (rdo = PNBLOCK_RDO_NONE; rdo <= PNBLOCK_RDO_STANDARD; rdo++) {
        for (flags = 0; flags <= PNBLOCK_FLIP_ROWS; flags += PNBLOCK_FLIP_ROWS) {
            settings.rdo = rdo;
            params.flags = flags;
            params.pool = NULL;
            START(want);
            CHECK_STATUS(pnblock_bc7_encode(&settings, &pixels, alone, sizeof alone, &params, &want),
                         PNBLOCK_OK);
            params.pool = pool;
            START(got);
            CHECK_STATUS(pnblock_bc7_encode(&settings, &pixels, pooled, sizeof pooled, &params, &got),
                         PNBLOCK_OK);
            CHECK(memcmp(pooled, alone, sizeof alone) == 0);
            CHECK(memcmp(&got, &want, sizeof want) == 0);
        }
    }
    test_rgtc_pool(pool);
    test_s3tc_pool(pool, PNBLOCK_FORMAT_BC1_RGBA);
    test_s3tc_pool(pool, PNBLOCK_FORMAT_BC3);
    test_bc6h_pool(pool);

    pnblock_pool_free(all);
    pnblock_pool_free(one);
    pnblock_pool_free(pool);
    pnblock_pool_free(NULL);
}
#endif

int main(void) {
    /* Before any other call, as the header asks. */
    if (pnblock_abi_version() != PNBLOCK_ABI_VERSION) {
        fprintf(stderr, "the library's ABI is %u, and the header's %u\n",
                (unsigned)pnblock_abi_version(), (unsigned)PNBLOCK_ABI_VERSION);
        return 1;
    }
    test_library();
    test_layouts();
    test_formats();
    test_decode();
#ifndef PNBLOCK_TEST_DECODERS
    test_encode();
    test_rgtc();
    test_s3tc();
    test_bc6h();
    test_encode_any();
    test_pool();
#endif
    if (failures) {
        fprintf(stderr, "%d checks failed, compiled as " LANGUAGE "\n", failures);
        return 1;
    }
    printf("pnblock %s on %s: every C API check passed, compiled as " LANGUAGE "\n",
           pnblock_version(), pnblock_instruction_set());
    return 0;
}
