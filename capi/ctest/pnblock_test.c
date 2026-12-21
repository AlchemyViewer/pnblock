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

/* Copies an image's rows from the last to the first. */
static void flip(uint8_t *to, const uint8_t *from) {
    size_t y;
    for (y = 0; y < HEIGHT; y++) {
        memcpy(to + y * ROW, from + (HEIGHT - 1 - y) * ROW, ROW);
    }
}

static void test_library(void) {
    uint32_t i, j;
    CHECK(strlen(pnblock_version()) >= 5);
    CHECK(strlen(pnblock_instruction_set()) > 0);
    for (i = PNBLOCK_OK; i <= PNBLOCK_UNSUPPORTED; i++) {
        const char *message = pnblock_status_message(i);
        CHECK(strlen(message) > 0);
        for (j = i + 1; j <= PNBLOCK_UNSUPPORTED + 1; j++) {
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
    LAYOUT_END(pnblock_bc7_report, 144);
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
    flip(want, upright);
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
    flip(turned, image);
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
