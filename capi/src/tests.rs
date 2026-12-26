//! The C API held to the Rust one, and each thing it refuses.

use std::mem::offset_of;
use std::ptr::{null, null_mut};

use pnblock::{Decoder, Format, PixelFormat, PixelsMut, Profile, Transfer};

use super::*;
use crate::ffi::guard;

/// Every status, in order.
const STATUSES: [pnblock_status; 11] = [
    PNBLOCK_OK,
    PNBLOCK_INVALID_ARGUMENT,
    PNBLOCK_BAD_BLOCKS_SIZE,
    PNBLOCK_BAD_STRIDE,
    PNBLOCK_BAD_PIXELS_SIZE,
    PNBLOCK_BAD_PIXEL_FORMAT,
    PNBLOCK_BAD_ABOVE_SIZE,
    PNBLOCK_TOO_LARGE,
    PNBLOCK_INTERNAL,
    PNBLOCK_UNSUPPORTED,
    PNBLOCK_NO_ENCODER,
];

/// Every block format by its value in C, less one.
const FORMATS: [Format; 11] = [
    Format::Bc1Rgb,
    Format::Bc1Rgba,
    Format::Bc2,
    Format::Bc3,
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
    Format::Bc6hUfloat,
    Format::Bc6hSfloat,
    Format::Bc7,
];

/// Every pixel format by its value in C, less one.
const PIXELS: [PixelFormat; 11] = [
    PixelFormat::R8,
    PixelFormat::Rg8,
    PixelFormat::Rgb8,
    PixelFormat::Rgba8,
    PixelFormat::Bgra8,
    PixelFormat::R16,
    PixelFormat::Rg16,
    PixelFormat::Rgba16f,
    PixelFormat::Rgba32f,
    PixelFormat::R32f,
    PixelFormat::Rg32f,
];

const RGBA8: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_RGBA8 as u32;
const BC7: u32 = pnblock_format::PNBLOCK_FORMAT_BC7 as u32;

/// `len` bytes that look like nothing in particular, the same each run.
fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u8
    };
    (0..len).map(|_| next()).collect()
}

fn text(ptr: *const std::ffi::c_char) -> &'static str {
    // SAFETY: the library's static strings, each ending in NUL.
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap()
}

/// Pixels to write into `data`.
fn target(
    data: &mut [u8],
    (width, height): (u32, u32),
    stride: usize,
    format: u32,
) -> pnblock_pixels_mut {
    pnblock_pixels_mut {
        struct_size: size_of::<pnblock_pixels_mut>(),
        data: data.as_mut_ptr(),
        size: data.len(),
        stride,
        width,
        height,
        format,
        reserved: 0,
    }
}

fn decode_params(profile: u32, flags: u32) -> pnblock_decode_params {
    pnblock_decode_params {
        struct_size: size_of::<pnblock_decode_params>(),
        profile,
        flags,
    }
}

/// `pnblock_decode`, of a slice of blocks.
fn decode(
    format: u32,
    blocks: &[u8],
    out: &pnblock_pixels_mut,
    params: Option<&pnblock_decode_params>,
) -> pnblock_status {
    // SAFETY: `out` is made by `target` of a live buffer, or changed to a
    // struct the call refuses before it uses the buffer.
    unsafe {
        pnblock_decode(
            format,
            blocks.as_ptr(),
            blocks.len(),
            out,
            params.map_or(null(), |p| p),
        )
    }
}

#[test]
fn versions_and_messages_are_static_strings() {
    assert_eq!(pnblock_abi_version(), PNBLOCK_ABI_VERSION);
    assert_eq!(text(pnblock_version()), env!("CARGO_PKG_VERSION"));
    let best = pnblock::Level::available().next().is_some();
    assert_eq!(text(pnblock_instruction_set()) != "baseline", best);
    let messages: Vec<&str> = STATUSES
        .iter()
        .map(|&s| text(pnblock_status_message(s)))
        .collect();
    let unknown = text(pnblock_status_message(STATUSES.len() as u32));
    for (i, message) in messages.iter().enumerate() {
        assert_eq!(STATUSES[i], i as u32);
        assert!(!message.is_empty() && *message != unknown);
        assert!(!messages[..i].contains(message), "{message}: said twice");
    }
}

/// Every struct's size, and every field's place: what `PNBLOCK_ABI_VERSION`
/// names.
#[test]
fn the_structs_keep_their_layouts() {
    macro_rules! layout {
        ($t:ident, $size:literal, $($field:ident $at:literal),*) => {
            assert_eq!(size_of::<$t>(), $size, stringify!($t));
            $(assert_eq!(offset_of!($t, $field), $at, stringify!($t.$field));)*
        };
    }
    layout!(
        pnblock_pixels, 48, struct_size 0, data 8, size 16, stride 24, width 32, height 36,
        format 40, reserved 44
    );
    layout!(
        pnblock_pixels_mut, 48, struct_size 0, data 8, size 16, stride 24, width 32, height 36,
        format 40, reserved 44
    );
    layout!(pnblock_decode_params, 16, struct_size 0, profile 8, flags 12);
    layout!(
        pnblock_format_info, 32, struct_size 0, block_bytes 8, block_width 12, block_height 16,
        channels 20, full_pixel_format 24, has_alpha 28, is_signed 29, is_float 30, reserved 31
    );
    #[cfg(feature = "encode")]
    {
        layout!(
            pnblock_bc7_settings, 40, struct_size 0, effort 8, metric 12, weights 16, rdo 24,
            escalation 28, threshold 32, flags 36
        );
        layout!(
            pnblock_bc7_encode_params, 48, struct_size 0, scratch 8, above 16, above_size 24,
            flags 32, reserved 36, pool 40
        );
        layout!(
            pnblock_bc7_report, 152, struct_size 0, error 8, worst 16, pixels 24, modes 32,
            over 96, alpha_clear 104, alpha_opaque 112, alpha_partial 120, rewritten 128,
            counted 136, reserved 140, psnr 144
        );
        layout!(
            pnblock_rgtc_settings, 24, struct_size 0, format 8, effort 12, channel 16, flags 20
        );
        layout!(
            pnblock_encode_params, 24, struct_size 0, pool 8, flags 16, reserved 20
        );
        layout!(
            pnblock_rgtc_report, 64, struct_size 0, error 8, worst 16, psnr 24, pixels 32,
            blocks 40, blocks_eight 48, blocks_six 56
        );
        layout!(pnblock_bc6h_settings, 16, struct_size 0, format 8, effort 12);
        layout!(
            pnblock_bc6h_report, 48, struct_size 0, error 8, worst 16, psnr 24, pixels 32,
            blocks 40
        );
        layout!(
            pnblock_s3tc_settings, 48, struct_size 0, format 8, effort 12, metric 16, weights 20,
            alpha_cutoff 28, escalation 32, threshold 36, flags 40, reserved 44
        );
        layout!(
            pnblock_s3tc_report, 104, struct_size 0, error 8, worst 16, psnr 24, pixels 32,
            transparent 40, blocks 48, blocks_four 56, blocks_three 64, alpha_blocks_eight 72,
            alpha_blocks_six 80, over 88, counted 96, reserved 100
        );
    }
}

#[test]
fn a_panic_is_a_status() {
    assert_eq!(guard(|| panic!("a bug")), PNBLOCK_INTERNAL);
    assert_eq!(guard(|| Err(PNBLOCK_BAD_STRIDE)), PNBLOCK_BAD_STRIDE);
    assert_eq!(guard(|| Ok(())), PNBLOCK_OK);
}

#[test]
fn formats_are_described_as_the_rust_api_does() {
    for (value, format) in (1..).zip(FORMATS) {
        let mut info = pnblock_format_info {
            struct_size: size_of::<pnblock_format_info>(),
            block_bytes: 99,
            block_width: 99,
            block_height: 99,
            channels: 99,
            full_pixel_format: 99,
            has_alpha: false,
            is_signed: false,
            is_float: false,
            reserved: 9,
        };
        // SAFETY: a struct of this function's, its size set.
        let status = unsafe { pnblock_describe_format(value, &raw mut info) };
        assert_eq!(status, PNBLOCK_OK);
        assert_eq!(info.struct_size, size_of::<pnblock_format_info>());
        assert_eq!(info.block_bytes as usize, format.block_bytes());
        assert_eq!((info.block_width, info.block_height), format.block_size());
        assert_eq!(info.channels, u32::from(format.channels()));
        assert_eq!(info.has_alpha, format.has_alpha());
        assert_eq!(info.is_signed, format.is_signed());
        assert_eq!(info.is_float, format.is_float());
        assert_eq!(info.reserved, 0);
        let full = PIXELS[info.full_pixel_format as usize - 1];
        assert_eq!(full, format.full_pixel_format());
        for (pixels, pixel_format) in (1..).zip(PIXELS) {
            assert_eq!(
                pnblock_decodes_to(value, pixels),
                format.decodes_to(pixel_format),
                "{format:?} to {pixel_format:?}"
            );
            #[cfg(feature = "encode")]
            assert_eq!(
                pnblock_encodes_from(value, pixels),
                format.encodes_from(pixel_format),
                "{format:?} from {pixel_format:?}"
            );
        }
        assert!(!pnblock_decodes_to(value, 0) && !pnblock_decodes_to(value, 12));
        #[cfg(feature = "encode")]
        assert!(!pnblock_encodes_from(value, 0) && !pnblock_encodes_from(value, 12));
        // SAFETY: NULL is refused.
        let status = unsafe { pnblock_describe_format(value, null_mut()) };
        assert_eq!(status, PNBLOCK_INVALID_ARGUMENT);
    }
    for value in [0, 12, u32::MAX] {
        assert!(!pnblock_decodes_to(value, RGBA8));
        #[cfg(feature = "encode")]
        assert!(!pnblock_encodes_from(value, RGBA8));
        let mut size = 7;
        // SAFETY: a `usize` of this function's.
        let status = unsafe { pnblock_blocks_size(value, 4, 4, &raw mut size) };
        assert_eq!((status, size), (PNBLOCK_INVALID_ARGUMENT, 7));
    }
}

#[test]
fn sizes_are_the_rust_apis() {
    let blocks_size = |format, w, h| {
        let mut size = usize::MAX;
        // SAFETY: a `usize` of this function's.
        (
            unsafe { pnblock_blocks_size(format, w, h, &raw mut size) },
            size,
        )
    };
    let pixels_size = |format, w, h, stride| {
        let mut size = usize::MAX;
        // SAFETY: a `usize` of this function's.
        (
            unsafe { pnblock_pixels_size(format, w, h, stride, &raw mut size) },
            size,
        )
    };
    for (w, h) in [(0, 0), (1, 1), (4, 4), (10, 6), (70, 45), (4096, 2048)] {
        for (value, format) in (1..).zip(FORMATS) {
            let size = format.blocks_len(w, h).unwrap();
            assert_eq!(blocks_size(value, w, h), (PNBLOCK_OK, size));
        }
        for (value, format) in (1..).zip(PIXELS) {
            let row = format.row_bytes(w).unwrap();
            let packed = format.len(w, h, row).unwrap();
            assert_eq!(pixels_size(value, w, h, 0), (PNBLOCK_OK, packed));
            let wide = format.len(w, h, row + 13).unwrap();
            assert_eq!(pixels_size(value, w, h, row + 13), (PNBLOCK_OK, wide));
            if row > 1 {
                let (status, _) = pixels_size(value, w, h, row - 1);
                assert_eq!(status, PNBLOCK_BAD_STRIDE);
            }
        }
    }
    let most = u32::MAX;
    assert_eq!(pixels_size(0, 4, 4, 0).0, PNBLOCK_INVALID_ARGUMENT);
    assert_eq!(blocks_size(BC7, most, most).0, PNBLOCK_TOO_LARGE);
    assert_eq!(pixels_size(RGBA8, most, most, 1 << 62).0, PNBLOCK_TOO_LARGE);
    // SAFETY: NULL is refused.
    let status = unsafe { pnblock_blocks_size(BC7, 4, 4, null_mut()) };
    assert_eq!(status, PNBLOCK_INVALID_ARGUMENT);
    // SAFETY: NULL is refused.
    let status = unsafe { pnblock_pixels_size(RGBA8, 4, 4, 0, null_mut()) };
    assert_eq!(status, PNBLOCK_INVALID_ARGUMENT);
}

/// Every code of each numbering that names a format gives it and its
/// transfer, and is given back.
#[test]
fn container_codes_are_the_rust_apis() {
    let value = |format: Format| FORMATS.iter().position(|&f| f == format).unwrap() as u32 + 1;
    let check = |found: Option<(Format, Transfer)>, got: u32, transfer: u32| match found {
        Some((format, of)) => {
            assert_eq!(got, value(format), "{format:?}");
            assert_eq!(transfer, u32::from(of == Transfer::Srgb));
        }
        None => assert_eq!((got, transfer), (0, 9), "none, and nothing written"),
    };
    let mut named = [0; 2];
    for code in 0..=1000 {
        let mut transfer = 9;
        // SAFETY: a `u32` of this function's.
        let got = unsafe { pnblock_format_from_vk(code, &raw mut transfer) };
        check(Format::from_vk_format(code), got, transfer);
        if got != 0 {
            named[0] += 1;
            assert_eq!(pnblock_format_to_vk(got, transfer), code);
        }
        let mut transfer = 9;
        // SAFETY: a `u32` of this function's.
        let got = unsafe { pnblock_format_from_dxgi(code, &raw mut transfer) };
        check(Format::from_dxgi_format(code), got, transfer);
        if got != 0 {
            named[1] += 1;
        }
        // SAFETY: NULL is a caller that does not want the transfer.
        let unasked = unsafe { pnblock_format_from_dxgi(code, null_mut()) };
        assert_eq!(unasked, got);
    }
    assert!(
        named.iter().all(|&n| n >= FORMATS.len() as u32),
        "{named:?}"
    );
    for (c, format) in (1..).zip(FORMATS) {
        for (t, transfer) in [(0, Transfer::Linear), (1, Transfer::Srgb)] {
            let (vk, dxgi) = (
                format.to_vk_format(transfer),
                format.to_dxgi_format(transfer),
            );
            assert_eq!(pnblock_format_to_vk(c, t), vk.unwrap_or(0));
            assert_eq!(pnblock_format_to_dxgi(c, t), dxgi.unwrap_or(0));
        }
        assert_eq!(pnblock_format_to_vk(c, 2), 0);
        let code = format.to_dds_four_cc().map_or(0, u32::from_le_bytes);
        assert_eq!(pnblock_format_to_four_cc(c), code);
        if code != 0 {
            let back = Format::from_dds_four_cc(code.to_le_bytes()).unwrap();
            assert_eq!(pnblock_format_from_four_cc(code), value(back));
        }
    }
    assert_eq!(pnblock_format_to_vk(0, 0), 0);
    assert_eq!(pnblock_format_to_dxgi(12, 0), 0);
    assert_eq!(pnblock_format_to_four_cc(0), 0);
    assert_eq!(pnblock_format_from_four_cc(0), 0);
}

/// Every format to every pixel format it decodes to, by every profile, gives
/// the Rust API's pixels, flipped and not, packed and not; and a pair that
/// does not decode is refused with nothing written.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn decodes_are_the_rust_apis() {
    let profiles = [
        Profile::Exact,
        Profile::Intel,
        Profile::Amd,
        Profile::Nvidia,
        Profile::Apple,
    ];
    for (w, h) in [(13, 10), (8, 4), (1, 1)] {
        for (value, format) in (1..).zip(FORMATS) {
            let blocks = noise(format.blocks_len(w, h).unwrap(), u64::from(value));
            for (to, pixels) in (1..).zip(PIXELS) {
                let row = pixels.row_bytes(w).unwrap();
                if !format.decodes_to(pixels) {
                    let mut got = vec![7; row * h as usize];
                    let out = target(&mut got, (w, h), 0, to);
                    let status = decode(value, &blocks, &out, None);
                    assert_eq!(status, PNBLOCK_BAD_PIXEL_FORMAT);
                    assert!(got.iter().all(|&b| b == 7), "nothing written");
                    continue;
                }
                for (p, profile) in (0..).zip(profiles) {
                    let mut want = vec![0; row * h as usize];
                    let image = PixelsMut::new(&mut want, w, h, row, pixels);
                    let decoder = Decoder::new().with_profile(profile);
                    decoder.decode(format, &blocks, image).unwrap();
                    for (pad, flags) in [(0, 0), (5, 0), (0, 1), (5, 1)] {
                        let stride = row + pad;
                        let mut got = vec![7; stride * (h as usize - 1) + row];
                        let given = if pad == 0 { 0 } else { stride };
                        let out = target(&mut got, (w, h), given, to);
                        let params = decode_params(p, flags);
                        let status = decode(value, &blocks, &out, Some(&params));
                        assert_eq!(status, PNBLOCK_OK);
                        for (y, line) in got.chunks(stride).enumerate() {
                            let from = if flags == 0 { y } else { h as usize - 1 - y };
                            assert_eq!(line[..row], want[from * row..][..row]);
                            assert!(line[row..].iter().all(|&b| b == 7), "the padding");
                        }
                    }
                }
            }
        }
    }
}

/// FNV-1a, as the C program takes it.
fn digest(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// The C program's image, `ctest/pnblock_test.c`'s: 70 by 45 pixels.
const C_SIZE: (u32, u32) = (70, 45);

/// The picture the C program encodes: its `picture`, RGBA8.
#[cfg(feature = "encode")]
fn c_picture() -> Vec<u8> {
    let (w, h) = C_SIZE;
    let mut picture = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let alpha = match x {
                0..20 => 0,
                51.. => 255,
                _ => x * 5,
            };
            let pixel = [x * 3 + y, y * 5 + x * y / 9, (x ^ y) * 4, alpha];
            picture.extend(pixel.map(|value| value as u8));
        }
    }
    picture
}

/// The digests the C program holds its decodes to, of the Rust API's.
#[test]
fn the_c_programs_pixels_are_the_rust_apis() {
    let (w, h) = C_SIZE;
    let mut state = 1u32;
    let mut next = || {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
        (state >> 16) as u8
    };
    let len = Format::Bc7.blocks_len(w, h).unwrap();
    let blocks: Vec<u8> = (0..len).map(|_| next()).collect();
    let pixels = |format: Format, profile: Profile| {
        let mut pixels = vec![0; (w * h * 4) as usize];
        let image = PixelsMut::new(&mut pixels, w, h, w as usize * 4, PixelFormat::Rgba8);
        let decoder = Decoder::new().with_profile(profile);
        decoder.decode(format, &blocks, image).unwrap();
        pixels
    };
    let upright = digest(&pixels(Format::Bc7, Profile::Exact));
    let bc3 = pixels(Format::Bc3, Profile::Nvidia);
    let flipped: Vec<u8> = bc3
        .rchunks_exact(w as usize * 4)
        .flatten()
        .copied()
        .collect();
    let flipped = digest(&flipped);
    let expected = (0xc61a_76f4_aa52_2670, 0xe422_3ae0_444f_a3a9);
    assert_eq!(
        (upright, flipped),
        expected,
        "{upright:#018x} {flipped:#018x}"
    );
}

/// Memory straight from the allocator, as a C program hands it over.
struct Fresh(std::ptr::NonNull<u8>, std::alloc::Layout);

impl Fresh {
    fn new(len: usize) -> Self {
        assert_ne!(len, 0, "memory of no bytes");
        let layout = std::alloc::Layout::array::<u8>(len).unwrap();
        // SAFETY: `layout` is of some bytes.
        let data = unsafe { std::alloc::alloc(layout) };
        Self(std::ptr::NonNull::new(data).unwrap(), layout)
    }

    /// The `len` bytes from `at`, which Miri stops at if one was never
    /// written.
    fn read(&self, at: usize, len: usize) -> Vec<u8> {
        assert!(at + len <= self.1.size());
        // SAFETY: inside the allocation.
        let byte = |i| unsafe { self.0.as_ptr().add(i).read() };
        (at..at + len).map(byte).collect()
    }
}

impl Drop for Fresh {
    fn drop(&mut self) {
        // SAFETY: allocated by `new` with this layout, and freed once.
        unsafe { std::alloc::dealloc(self.0.as_ptr(), self.1) };
    }
}

/// A decode writes every pixel of an image in memory nobody has written, and
/// reads none of it first: which Miri checks, and any other build that the
/// pixels are those of a cleared buffer.
#[test]
fn fresh_memory_is_written_and_never_read() {
    // Two blocks, cropped on both sides: more takes Miri many minutes.
    let (w, h) = (5, 3);
    for (value, format) in (1..).zip(FORMATS) {
        let blocks = noise(format.blocks_len(w, h).unwrap(), u64::from(value));
        for (to, pixels) in (1..).zip(PIXELS) {
            if !format.decodes_to(pixels) {
                continue;
            }
            let row = pixels.row_bytes(w).unwrap();
            for (pad, flags) in [(0, 0), (5, PNBLOCK_FLIP_ROWS)] {
                let (stride, params) = (row + pad, decode_params(0, flags));
                let len = stride * (h as usize - 1) + row;
                let (fresh, mut cleared) = (Fresh::new(len), vec![0; len]);
                let clear = target(&mut cleared, (w, h), stride, to);
                let out = pnblock_pixels_mut {
                    data: fresh.0.as_ptr(),
                    ..clear
                };
                assert_eq!(decode(value, &blocks, &out, Some(&params)), PNBLOCK_OK);
                let got = (0..h as usize).map(|y| fresh.read(y * stride, row));
                let got: Vec<Vec<u8>> = got.collect();
                if cfg!(miri) {
                    continue;
                }
                assert_eq!(decode(value, &blocks, &clear, Some(&params)), PNBLOCK_OK);
                for (got, want) in got.iter().zip(cleared.chunks(stride)) {
                    assert_eq!(got, &want[..row], "{format:?}");
                }
            }
        }
    }
}

/// An image with no pixels decodes to none, whatever its stride and flags.
#[test]
fn an_empty_image_decodes() {
    for (size, stride) in [((0, 5), 0), ((0, 5), 64), ((5, 0), 0), ((0, 0), 0)] {
        for flags in [0, PNBLOCK_FLIP_ROWS] {
            let out = target(&mut [], size, stride, RGBA8);
            let status = decode(BC7, &[], &out, Some(&decode_params(0, flags)));
            assert_eq!(status, PNBLOCK_OK, "{size:?}, {stride}, {flags}");
        }
    }
}

#[test]
fn a_decode_refuses_what_is_wrong() {
    let blocks = noise(4 * 16, 1);
    let mut data = vec![7; 8 * 8 * 4];
    let good = target(&mut data, (8, 8), 0, RGBA8);
    let refused = |want, format, blocks: &[u8], out, params: Option<pnblock_decode_params>| {
        assert_eq!(decode(format, blocks, &out, params.as_ref()), want);
    };
    let bad = PNBLOCK_INVALID_ARGUMENT;
    refused(bad, 0, &blocks, good, None);
    refused(bad, 12, &blocks, good, None);
    refused(PNBLOCK_BAD_BLOCKS_SIZE, BC7, &blocks[16..], good, None);
    refused(PNBLOCK_BAD_BLOCKS_SIZE, BC7, &[], good, None);
    for (want, out) in [
        (bad, pnblock_pixels_mut { format: 0, ..good }),
        (
            bad,
            pnblock_pixels_mut {
                reserved: 1,
                ..good
            },
        ),
        (
            bad,
            pnblock_pixels_mut {
                data: null_mut(),
                ..good
            },
        ),
        (
            bad,
            pnblock_pixels_mut {
                size: usize::MAX,
                ..good
            },
        ),
        (
            bad,
            pnblock_pixels_mut {
                struct_size: 40,
                ..good
            },
        ),
        (
            PNBLOCK_BAD_STRIDE,
            pnblock_pixels_mut { stride: 31, ..good },
        ),
        (
            PNBLOCK_BAD_PIXELS_SIZE,
            pnblock_pixels_mut { size: 255, ..good },
        ),
        (
            PNBLOCK_TOO_LARGE,
            pnblock_pixels_mut {
                stride: 1 << 62,
                ..good
            },
        ),
    ] {
        refused(want, BC7, &blocks, out, None);
        refused(want, BC7, &blocks, out, Some(decode_params(0, 1)));
    }
    refused(bad, BC7, &blocks, good, Some(decode_params(5, 0)));
    refused(bad, BC7, &blocks, good, Some(decode_params(0, 2)));
    // SAFETY: NULL is refused.
    let status = unsafe { pnblock_decode(BC7, blocks.as_ptr(), blocks.len(), null(), null()) };
    assert_eq!(status, bad);
    // SAFETY: NULL is refused where the blocks have a size.
    let status = unsafe { pnblock_decode(BC7, null(), blocks.len(), &raw const good, null()) };
    assert_eq!(status, bad);
    // SAFETY: blocks that lie in the pixels are refused before either is
    // read or written.
    let status = unsafe { pnblock_decode(BC7, good.data, blocks.len(), &raw const good, null()) };
    assert_eq!(status, bad);
    assert!(data.iter().all(|&b| b == 7), "nothing written");
}

/// A struct of an older or newer header: one shorter than the first ABI's,
/// of no whole number of fields or past any header's is refused; one longer
/// is taken where what it adds is zero, and an output's is zeroed.
#[test]
fn structs_are_read_by_their_size() {
    #[repr(C)]
    struct Longer<T> {
        known: T,
        added: [u64; 2],
    }
    let blocks = noise(16, 3);
    let mut data = vec![0; 64];
    let mut longer = Longer {
        known: target(&mut data, (4, 4), 0, RGBA8),
        added: [0; 2],
    };
    let run = |out: &Longer<pnblock_pixels_mut>| {
        // SAFETY: `struct_size` is at most the size of `Longer`, or refused.
        unsafe {
            pnblock_decode(
                BC7,
                blocks.as_ptr(),
                blocks.len(),
                (&raw const *out).cast(),
                null(),
            )
        }
    };
    for (size, added, want) in [
        (0, 0, PNBLOCK_INVALID_ARGUMENT),
        (40, 0, PNBLOCK_INVALID_ARGUMENT),
        (48, 1, PNBLOCK_OK),
        (52, 0, PNBLOCK_INVALID_ARGUMENT),
        (64, 0, PNBLOCK_OK),
        (64, 1, PNBLOCK_INVALID_ARGUMENT),
        (4104, 0, PNBLOCK_INVALID_ARGUMENT),
    ] {
        longer.known.struct_size = size;
        longer.added[1] = added;
        assert_eq!(run(&longer), want, "{size} with {added}");
    }
    let mut info = Longer {
        known: pnblock_format_info {
            struct_size: 48,
            block_bytes: 0,
            block_width: 0,
            block_height: 0,
            channels: 0,
            full_pixel_format: 0,
            has_alpha: false,
            is_signed: false,
            is_float: false,
            reserved: 0,
        },
        added: [5; 2],
    };
    // SAFETY: `struct_size` is the size of `Longer`.
    let status = unsafe { pnblock_describe_format(BC7, (&raw mut info).cast()) };
    assert_eq!(status, PNBLOCK_OK);
    assert_eq!((info.known.struct_size, info.known.block_bytes), (48, 16));
    assert_eq!(
        info.added, [0; 2],
        "what this library does not know is zeroed"
    );
}

#[cfg(feature = "encode")]
mod bc6h;
#[cfg(feature = "encode")]
mod rgtc;
#[cfg(feature = "encode")]
mod s3tc;

#[cfg(feature = "encode")]
mod encode {
    #[cfg(feature = "unstable-rdo")]
    use pnblock::bc7::Rdo;
    use pnblock::bc7::{Encoder, Report, Settings};
    use pnblock::{Effort, Metric, Pixels};

    use super::*;

    /// `PNBLOCK_RDO_STANDARD` where the library has RDO (`unstable-rdo`),
    /// and `PNBLOCK_RDO_NONE` where it hasn't, for the tests of many options
    /// at once.
    const STANDARD: u32 = if cfg!(feature = "unstable-rdo") { 1 } else { 0 };

    /// `settings` with RDO's standard trade where the library has RDO, as
    /// [`STANDARD`] asks for it.
    const fn standard_rdo(settings: Settings) -> Settings {
        #[cfg(feature = "unstable-rdo")]
        return settings.with_rdo(Rdo::Standard);
        #[cfg(not(feature = "unstable-rdo"))]
        settings
    }

    /// A picture of smooth and busy parts, its alpha clear, between and
    /// opaque, as `format`. Values of 16 bits are two of its bytes. Half
    /// floats are from an eighth to 8, with blue under 0 in the busy parts,
    /// and floats from -10 to 54. Pixels of one or two floats, which no encode
    /// reads, are as RGB8.
    pub(super) fn picture((w, h): (u32, u32), format: PixelFormat) -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let busy = if (x / 8 + y / 8) % 3 == 0 {
                    x * y * 31
                } else {
                    0
                };
                let rgb = [(x * 3 + y) as u8, (y * 5 + busy) as u8, ((x ^ y) * 4) as u8];
                let alpha = match x % 24 {
                    0..8 => 0,
                    8..16 => 255,
                    _ => (x * 10) as u8,
                };
                let [r, g, b] = rgb;
                match format {
                    PixelFormat::Rgba8 => out.extend([r, g, b, alpha]),
                    PixelFormat::Bgra8 => out.extend([b, g, r, alpha]),
                    PixelFormat::R8 => out.push(r),
                    PixelFormat::Rg8 => out.extend([r, g]),
                    PixelFormat::R16 => out.extend([b, r]),
                    PixelFormat::Rg16 => out.extend([b, r, r, g]),
                    PixelFormat::Rgba16f => {
                        let mut halves = [r, g, b, alpha].map(|v| 0x3000 + 24 * u16::from(v));
                        halves[2] |= u16::from(busy != 0) << 15;
                        out.extend(halves.into_iter().flat_map(u16::to_le_bytes));
                    }
                    PixelFormat::Rgba32f => {
                        let floats = [r, g, b, alpha].map(|v| f32::from(v) / 4.0 - 10.0);
                        out.extend(floats.into_iter().flat_map(f32::to_le_bytes));
                    }
                    _ => out.extend(rgb),
                }
            }
        }
        out
    }

    pub(super) fn source(data: &[u8], (width, height): (u32, u32), format: u32) -> pnblock_pixels {
        pnblock_pixels {
            struct_size: size_of::<pnblock_pixels>(),
            data: data.as_ptr(),
            size: data.len(),
            stride: 0,
            width,
            height,
            format,
            reserved: 0,
        }
    }

    const SETTINGS: pnblock_bc7_settings = pnblock_bc7_settings {
        struct_size: size_of::<pnblock_bc7_settings>(),
        effort: 1,
        metric: 0,
        weights: [0; 4],
        rdo: 0,
        escalation: 0,
        threshold: 0,
        flags: 0,
    };

    /// Settings that an encode refuses as wrong.
    const WRONG: [pnblock_bc7_settings; 8] = [
        // Weights that count nothing, as a zeroed struct's are.
        pnblock_bc7_settings {
            metric: 2,
            ..SETTINGS
        },
        pnblock_bc7_settings {
            effort: 5,
            ..SETTINGS
        },
        pnblock_bc7_settings {
            metric: 3,
            ..SETTINGS
        },
        pnblock_bc7_settings { rdo: 3, ..SETTINGS },
        pnblock_bc7_settings {
            escalation: 9,
            ..SETTINGS
        },
        pnblock_bc7_settings {
            flags: 16,
            ..SETTINGS
        },
        pnblock_bc7_settings {
            threshold: 256,
            flags: PNBLOCK_BC7_THRESHOLD,
            ..SETTINGS
        },
        pnblock_bc7_settings {
            struct_size: 32,
            ..SETTINGS
        },
    ];

    const PARAMS: pnblock_bc7_encode_params = pnblock_bc7_encode_params {
        struct_size: size_of::<pnblock_bc7_encode_params>(),
        scratch: null_mut(),
        above: null(),
        above_size: 0,
        flags: 0,
        reserved: 0,
        pool: null(),
    };

    const REPORT: pnblock_bc7_report = pnblock_bc7_report {
        struct_size: size_of::<pnblock_bc7_report>(),
        error: 0,
        worst: 0,
        psnr: 0.0,
        pixels: 0,
        modes: [0; 8],
        over: 0,
        alpha_clear: 0,
        alpha_opaque: 0,
        alpha_partial: 0,
        rewritten: 0,
        counted: 0,
        reserved: 0,
    };

    /// A scratch, freed with the test.
    struct Kept(*mut pnblock_bc7_scratch);

    impl Kept {
        fn new() -> Self {
            let scratch = pnblock_bc7_scratch_new();
            assert!(!scratch.is_null());
            Self(scratch)
        }
    }

    impl Drop for Kept {
        fn drop(&mut self) {
            // SAFETY: from `pnblock_bc7_scratch_new`, and freed once.
            unsafe { pnblock_bc7_scratch_free(self.0) };
        }
    }

    /// `pnblock_bc7_encode`, with a report.
    fn run(
        settings: &pnblock_bc7_settings,
        pixels: &pnblock_pixels,
        blocks: &mut [u8],
        params: &pnblock_bc7_encode_params,
    ) -> (pnblock_status, pnblock_bc7_report) {
        run_over(REPORT, settings, pixels, blocks, params)
    }

    /// `pnblock_bc7_encode`, its report written over `report`.
    fn run_over(
        mut report: pnblock_bc7_report,
        settings: &pnblock_bc7_settings,
        pixels: &pnblock_pixels,
        blocks: &mut [u8],
        params: &pnblock_bc7_encode_params,
    ) -> (pnblock_status, pnblock_bc7_report) {
        // SAFETY: every struct describes live buffers, or is refused before
        // the call uses them; a scratch is used by one test alone.
        let status = unsafe {
            pnblock_bc7_encode(
                settings,
                pixels,
                blocks.as_mut_ptr(),
                blocks.len(),
                params,
                &raw mut report,
            )
        };
        (status, report)
    }

    /// Holds a report to the Rust API's.
    fn same(got: &pnblock_bc7_report, want: &Report) {
        assert_eq!(
            (got.error, got.worst, got.pixels),
            (want.error(), want.worst(), want.pixels())
        );
        // To a rounding, as a merged report's is worked out from two.
        let (psnr, wanted) = (got.psnr, want.psnr());
        let exact = psnr == f64::INFINITY && wanted == f64::INFINITY;
        assert!(
            exact || (psnr - wanted).abs() < 1e-9,
            "{psnr} dB, not {wanted}"
        );
        assert_eq!(got.modes.iter().sum::<u64>(), want.blocks());
        for (m, &blocks) in (0..).zip(&got.modes) {
            let mode = pnblock::bc7::Mode::new(m).unwrap();
            assert_eq!(blocks, want.blocks_of(mode), "mode {m}");
        }
        let made = |flag: u32, value: u64| (got.counted & flag != 0).then_some(value);
        assert_eq!(made(PNBLOCK_COUNTED_OVER, got.over), want.over());
        let rewritten = made(PNBLOCK_COUNTED_REWRITTEN, got.rewritten);
        #[cfg(feature = "unstable-rdo")]
        assert_eq!(rewritten, want.rewritten());
        #[cfg(not(feature = "unstable-rdo"))]
        assert_eq!(rewritten, None);
        let alpha = want.alpha().map(|a| (a.clear(), a.opaque(), a.partial()));
        let counts = (got.alpha_clear, got.alpha_opaque, got.alpha_partial);
        let counted = got.counted & PNBLOCK_COUNTED_ALPHA != 0;
        assert_eq!(counted.then_some(counts), alpha);
        assert_eq!(got.struct_size, size_of::<pnblock_bc7_report>());
        assert_eq!(got.reserved, 0);
    }

    /// Settings in C beside the same in Rust: each effort, and each option
    /// alone and together.
    fn every_setting() -> Vec<(pnblock_bc7_settings, Settings)> {
        let fastest = Settings::new(Effort::Fastest);
        let mut all: Vec<(pnblock_bc7_settings, Settings)> = [
            (0, Effort::Default),
            (1, Effort::Fastest),
            (2, Effort::Faster),
            (3, Effort::Fast),
            (4, Effort::Default),
        ]
        .into_iter()
        .map(|(effort, rust)| {
            (
                pnblock_bc7_settings { effort, ..SETTINGS },
                Settings::new(rust),
            )
        })
        .collect();
        let c = SETTINGS;
        let weights = [1, 4, 2, 9];
        all.extend([
            (
                pnblock_bc7_settings { metric: 1, ..c },
                fastest.with_metric(Metric::Perceptual),
            ),
            (
                pnblock_bc7_settings {
                    metric: 2,
                    weights,
                    ..c
                },
                fastest.with_metric(Metric::Weights(weights)),
            ),
            // Weights that no metric asks for are not read.
            (pnblock_bc7_settings { weights, ..c }, fastest),
            #[cfg(feature = "unstable-rdo")]
            (
                pnblock_bc7_settings { rdo: 1, ..c },
                fastest.with_rdo(Rdo::Standard),
            ),
            #[cfg(feature = "unstable-rdo")]
            (
                pnblock_bc7_settings {
                    rdo: 2,
                    effort: 3,
                    ..c
                },
                Settings::new(Effort::Fast).with_rdo(Rdo::NormalMap),
            ),
            // Nor a threshold that no flag does.
            (
                pnblock_bc7_settings {
                    threshold: 999,
                    ..c
                },
                fastest,
            ),
            (
                pnblock_bc7_settings {
                    threshold: 6,
                    flags: PNBLOCK_BC7_THRESHOLD,
                    ..c
                },
                fastest.with_threshold(6),
            ),
            (
                pnblock_bc7_settings {
                    threshold: 6,
                    flags: PNBLOCK_BC7_THRESHOLD | PNBLOCK_BC7_IGNORE_CLEAR_COLOR,
                    ..c
                },
                fastest.with_threshold(6).with_clear_color_ignored(true),
            ),
            (
                pnblock_bc7_settings {
                    escalation: 4,
                    threshold: 6,
                    flags: PNBLOCK_BC7_THRESHOLD,
                    ..c
                },
                fastest.with_threshold(6).with_escalation(Effort::Default),
            ),
            (
                pnblock_bc7_settings {
                    flags: PNBLOCK_BC7_ALPHA_COUNTS,
                    ..c
                },
                fastest.with_alpha_counts(true),
            ),
            (
                pnblock_bc7_settings {
                    flags: PNBLOCK_BC7_EXACT_EXTREMES,
                    ..c
                },
                fastest.with_exact_extremes(true),
            ),
            (
                pnblock_bc7_settings {
                    effort: 3,
                    metric: 1,
                    rdo: STANDARD,
                    escalation: 4,
                    threshold: 9,
                    flags: 15,
                    ..c
                },
                standard_rdo(Settings::new(Effort::Fast))
                    .with_metric(Metric::Perceptual)
                    .with_escalation(Effort::Default)
                    .with_threshold(9)
                    .with_clear_color_ignored(true)
                    .with_alpha_counts(true)
                    .with_exact_extremes(true),
            ),
        ]);
        all
    }

    /// Settings read for another library's C API are the Rust API's that an
    /// encode takes, none for NULL, and what an encode refuses is refused
    /// with its status.
    #[test]
    fn settings_are_read_as_an_encode_reads_them() {
        for (c, rust) in every_setting() {
            // SAFETY: a struct whose `struct_size` is set.
            let read = unsafe { pnblock_bc7_settings::read(&raw const c) };
            assert_eq!(read, Ok(Some(rust)), "{c:?}");
        }
        // SAFETY: NULL is none.
        assert_eq!(unsafe { pnblock_bc7_settings::read(null()) }, Ok(None));
        for c in WRONG {
            // SAFETY: a struct whose `struct_size` is set, or one too small,
            // which is refused before anything past it is read.
            let read = unsafe { pnblock_bc7_settings::read(&raw const c) };
            assert_eq!(read, Err(PNBLOCK_INVALID_ARGUMENT), "{c:?}");
        }
        #[cfg(not(feature = "unstable-rdo"))]
        for rdo in [1, 2] {
            let c = pnblock_bc7_settings { rdo, ..SETTINGS };
            // SAFETY: a struct whose `struct_size` is set.
            let read = unsafe { pnblock_bc7_settings::read(&raw const c) };
            assert_eq!(read, Err(PNBLOCK_UNSUPPORTED), "{rdo}");
        }
    }

    /// Every setting gives the Rust API's blocks and report, with a scratch
    /// and without.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn encodes_are_the_rust_apis() {
        let size = (46, 21);
        let data = picture(size, PixelFormat::Rgba8);
        let pixels = source(&data, size, RGBA8);
        let kept = Kept::new();
        let len = Format::Bc7.blocks_len(size.0, size.1).unwrap();
        for (c, rust) in every_setting() {
            let mut want = vec![0; len];
            let image = Pixels::rgba8(&data, size.0, size.1, size.0 as usize * 4);
            let report = Encoder::new(rust).encode(image, &mut want).unwrap();
            for scratch in [null_mut(), kept.0] {
                let mut got = vec![0; len];
                let params = pnblock_bc7_encode_params { scratch, ..PARAMS };
                let (status, made) = run(&c, &pixels, &mut got, &params);
                assert_eq!(status, PNBLOCK_OK, "{c:?}");
                assert!(got == want, "{c:?}: the blocks");
                same(&made, &report);
                // As another library's C API reports the Rust API's encode.
                assert_eq!(made, pnblock_bc7_report::of(&report), "{c:?}");
            }
        }
        // All three NULL: the defaults, and no report.
        let mut want = vec![0; len];
        let image = Pixels::rgba8(&data, size.0, size.1, size.0 as usize * 4);
        let defaults = Encoder::new(Settings::default());
        defaults.encode(image, &mut want).unwrap();
        let mut got = vec![0; len];
        // SAFETY: the pixels and the blocks are live, and the rest is NULL.
        let status = unsafe {
            pnblock_bc7_encode(
                null(),
                &raw const pixels,
                got.as_mut_ptr(),
                len,
                null(),
                null_mut(),
            )
        };
        assert_eq!(status, PNBLOCK_OK);
        assert!(got == want, "the defaults' blocks");
    }

    /// `pnblock_encode`, of slices.
    fn simple(
        format: u32,
        effort: u32,
        pixels: &pnblock_pixels,
        blocks: &mut [u8],
        params: Option<&pnblock_encode_params>,
    ) -> pnblock_status {
        // SAFETY: `pixels` describes a live buffer, or is refused before the
        // call uses it, and so are the params.
        unsafe {
            pnblock_encode(
                format,
                effort,
                pixels,
                blocks.as_mut_ptr(),
                blocks.len(),
                params.map_or(null(), |p| p),
            )
        }
    }

    /// The simple encode gives the Rust API's blocks of every format, at
    /// every effort, from each pixel format it is encoded from, flipped and
    /// not. It refuses the other pixel formats.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn an_encode_to_any_format_is_the_rust_apis() {
        let size = (30, 21);
        let flipped = pnblock_encode_params {
            flags: PNBLOCK_FLIP_ROWS,
            ..rgtc::PARAMS
        };
        let all = [None, Some(&rgtc::PARAMS), Some(&flipped)];
        for (value, format) in (1..).zip(FORMATS) {
            let len = format.blocks_len(size.0, size.1).unwrap();
            for (from, pixel_format) in (1..).zip(PIXELS) {
                let data = picture(size, pixel_format);
                let image = source(&data, size, from);
                if !format.encodes_from(pixel_format) {
                    let mut blocks = vec![7; len];
                    for params in all {
                        let status = simple(value, 1, &image, &mut blocks, params);
                        let what = format!("{format:?} from {pixel_format:?}");
                        assert_eq!(status, PNBLOCK_BAD_PIXEL_FORMAT, "{what}");
                        assert!(blocks.iter().all(|&b| b == 7), "no block written");
                    }
                    continue;
                }
                let row = pixel_format.row_bytes(size.0).unwrap();
                let turned: Vec<u8> = data.rchunks_exact(row).flatten().copied().collect();
                for (effort, rust) in [
                    (0, Effort::Default),
                    (1, Effort::Fastest),
                    (2, Effort::Faster),
                    (3, Effort::Fast),
                    (4, Effort::Default),
                ] {
                    let [upright, turned] = [&data, &turned].map(|data| {
                        let pixels = Pixels::packed(data, size.0, size.1, pixel_format);
                        pnblock::encode_to_vec(format, rust, pixels).unwrap()
                    });
                    for (params, want) in all.into_iter().zip([&upright, &upright, &turned]) {
                        let mut got = vec![0; len];
                        let status = simple(value, effort, &image, &mut got, params);
                        assert_eq!(status, PNBLOCK_OK);
                        assert!(got == *want, "{format:?} from {pixel_format:?} at {rust:?}");
                    }
                }
            }
        }
    }

    /// The simple encode on a pool gives every format's blocks as on the
    /// caller's thread alone, flipped and not, of an image that the pool's
    /// threads share.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn a_simple_encode_on_a_pool_is_the_callers_alone() {
        let pool = Pool::new(3);
        // 4,420 blocks, which BC7 shares at its quickest, and the others at
        // their slowest.
        let size = (260, 270);
        for (value, format) in (1..).zip(FORMATS) {
            let at = PIXELS.iter().position(|&p| format.encodes_from(p));
            let at = at.expect("pixels that the format is encoded from");
            let effort = if format == Format::Bc7 { 1 } else { 4 };
            let data = picture(size, PIXELS[at]);
            let image = source(&data, size, at as u32 + 1);
            for flags in [0, PNBLOCK_FLIP_ROWS] {
                let [alone, pooled] = [null(), pool.0.cast_const()].map(|pool| {
                    let params = pnblock_encode_params {
                        pool,
                        flags,
                        ..rgtc::PARAMS
                    };
                    let mut blocks = vec![0; format.blocks_len(size.0, size.1).unwrap()];
                    let status = simple(value, effort, &image, &mut blocks, Some(&params));
                    assert_eq!(status, PNBLOCK_OK);
                    blocks
                });
                assert!(pooled == alone, "{format:?}, flags {flags}");
            }
        }
    }

    /// The simple encode writes every block into memory nobody has written,
    /// and reads none of it first.
    #[test]
    fn a_simple_encode_writes_fresh_memory_and_never_reads_it() {
        let size = (5, 3);
        let bc5 = pnblock_format::PNBLOCK_FORMAT_BC5_UNORM as u32;
        let bc6h = pnblock_format::PNBLOCK_FORMAT_BC6H_UFLOAT as u32;
        let halves = pnblock_pixel_format::PNBLOCK_PIXELS_RGBA16F as u32;
        for (format, from, flags) in [
            (BC7, RGBA8, 0),
            (bc5, RGBA8, 0),
            (bc5, RGBA8, PNBLOCK_FLIP_ROWS),
            (bc6h, halves, 0),
        ] {
            let data = picture(size, PIXELS[from as usize - 1]);
            let image = source(&data, size, from);
            let (fresh, mut cleared) = (Fresh::new(2 * 16), vec![0; 2 * 16]);
            let params = pnblock_encode_params {
                flags,
                ..rgtc::PARAMS
            };
            // SAFETY: the pixels are live, and the blocks 32 writable bytes.
            let status = unsafe {
                pnblock_encode(
                    format,
                    1,
                    &raw const image,
                    fresh.0.as_ptr(),
                    2 * 16,
                    &raw const params,
                )
            };
            assert_eq!(status, PNBLOCK_OK);
            let got = fresh.read(0, 2 * 16);
            if !cfg!(miri) {
                let status = simple(format, 1, &image, &mut cleared, Some(&params));
                assert_eq!(status, PNBLOCK_OK);
                assert_eq!(got, cleared);
            }
        }
    }

    /// Each refusal of the simple encode, flipped and not, with no block
    /// written.
    #[test]
    fn a_simple_encode_refuses_what_is_wrong() {
        let size = (16, 24);
        let data = picture(size, PixelFormat::Rgba8);
        let good = source(&data, size, RGBA8);
        let bad = PNBLOCK_INVALID_ARGUMENT;
        let len = 4 * 6 * 16;
        let refused = |want, format, effort, pixels: pnblock_pixels, len: usize| {
            for flags in [0, PNBLOCK_FLIP_ROWS] {
                let params = pnblock_encode_params {
                    flags,
                    ..rgtc::PARAMS
                };
                let mut blocks = vec![7; len];
                let status = simple(format, effort, &pixels, &mut blocks, Some(&params));
                assert_eq!(status, want, "{format} {effort} {pixels:?} {len} {flags}");
                assert!(blocks.iter().all(|&b| b == 7), "no block written");
            }
        };
        refused(bad, 0, 1, good, len);
        refused(bad, 12, 1, good, len);
        refused(bad, BC7, 5, good, len);
        let bc6h = pnblock_format::PNBLOCK_FORMAT_BC6H_UFLOAT as u32;
        refused(PNBLOCK_BAD_PIXEL_FORMAT, bc6h, 1, good, len);
        for len in [0, len - 16, len + 16] {
            refused(PNBLOCK_BAD_BLOCKS_SIZE, BC7, 1, good, len);
        }
        for (want, pixels) in [
            (bad, pnblock_pixels { format: 0, ..good }),
            (
                bad,
                pnblock_pixels {
                    reserved: 1,
                    ..good
                },
            ),
            (
                bad,
                pnblock_pixels {
                    data: null(),
                    ..good
                },
            ),
            (
                bad,
                pnblock_pixels {
                    struct_size: 8,
                    ..good
                },
            ),
            (PNBLOCK_BAD_STRIDE, pnblock_pixels { stride: 63, ..good }),
            (
                PNBLOCK_BAD_PIXELS_SIZE,
                pnblock_pixels {
                    size: data.len() - 1,
                    ..good
                },
            ),
            (
                PNBLOCK_TOO_LARGE,
                pnblock_pixels {
                    stride: 1 << 62,
                    ..good
                },
            ),
        ] {
            refused(want, BC7, 1, pixels, len);
        }
        for params in [
            pnblock_encode_params {
                flags: 2,
                ..rgtc::PARAMS
            },
            pnblock_encode_params {
                reserved: 1,
                ..rgtc::PARAMS
            },
            pnblock_encode_params {
                struct_size: 16,
                ..rgtc::PARAMS
            },
            pnblock_encode_params {
                pool: std::ptr::without_provenance(3),
                ..rgtc::PARAMS
            },
        ] {
            let mut blocks = vec![7; len];
            let status = simple(BC7, 1, &good, &mut blocks, Some(&params));
            assert_eq!(status, bad, "{params:?}");
            assert!(blocks.iter().all(|&b| b == 7), "no block written");
        }
        let mut shared = data.clone();
        let blocks = shared.as_mut_ptr();
        let pixels = pnblock_pixels {
            data: blocks,
            ..good
        };
        for (pixels, blocks) in [
            (null(), blocks),
            (&raw const pixels, null_mut()),
            // Blocks that lie in the pixels.
            (&raw const pixels, blocks),
        ] {
            // SAFETY: refused before either buffer is read or written.
            let status = unsafe { pnblock_encode(BC7, 1, pixels, blocks, len, null()) };
            assert_eq!(status, bad);
        }
        assert!(shared == data, "nothing written");
        let none = source(&[], (0, 5), RGBA8);
        for flags in [0, PNBLOCK_FLIP_ROWS] {
            let params = pnblock_encode_params {
                flags,
                ..rgtc::PARAMS
            };
            let status = simple(BC7, 1, &none, &mut [], Some(&params));
            assert_eq!(status, PNBLOCK_OK);
        }
    }

    /// The digests the C program holds its encodes to, of the Rust API's.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn the_c_programs_blocks_are_the_rust_apis() {
        let ((w, h), picture) = (C_SIZE, c_picture());
        let image = Pixels::rgba8(&picture, w, h, w as usize * 4);
        let digests = [
            Effort::Fastest,
            Effort::Faster,
            Effort::Fast,
            Effort::Default,
        ]
        .map(|effort| {
            let mut blocks = vec![0; Format::Bc7.blocks_len(w, h).unwrap()];
            let encoder = Encoder::new(Settings::new(effort));
            encoder.encode(image, &mut blocks).unwrap();
            digest(&blocks)
        });
        let expected = [
            0xa0e1_3cc9_cce3_a94f,
            0x828a_210e_4c75_8856,
            0x4673_b4a7_a874_893e,
            0xdbf4_8f86_ecd9_35e8,
        ];
        assert_eq!(digests, expected, "{digests:#018x?}");
    }

    /// An encode writes every block into memory nobody has written, and reads
    /// none of it first, as a decode does. The second band of a flipped
    /// image is encoded beside the blocks just written of the first.
    #[test]
    fn fresh_memory_is_written_and_never_read() {
        let every = pnblock_bc7_settings {
            effort: 3,
            rdo: STANDARD,
            escalation: 4,
            threshold: 4,
            flags: 15,
            ..SETTINGS
        };
        // As few blocks as reach all of it: more takes Miri many minutes.
        for (size, settings, flags) in [((5, 3), SETTINGS, 0), ((4, 17), every, PNBLOCK_FLIP_ROWS)]
        {
            let data = picture(size, PixelFormat::Rgba8);
            let image = source(&data, size, RGBA8);
            let len = Format::Bc7.blocks_len(size.0, size.1).unwrap();
            let params = pnblock_bc7_encode_params { flags, ..PARAMS };
            let (fresh, mut cleared) = (Fresh::new(len), vec![0; len]);
            // SAFETY: the pixels are live, and the blocks `len` writable
            // bytes.
            let status = unsafe {
                pnblock_bc7_encode(
                    &raw const settings,
                    &raw const image,
                    fresh.0.as_ptr(),
                    len,
                    &raw const params,
                    null_mut(),
                )
            };
            assert_eq!(status, PNBLOCK_OK);
            let got = fresh.read(0, len);
            if cfg!(miri) {
                continue;
            }
            let (status, _) = run(&settings, &image, &mut cleared, &params);
            assert_eq!(status, PNBLOCK_OK);
            assert_eq!(got, cleared);
        }
    }

    /// A flipped encode gives the blocks and the report of the flipped image,
    /// at heights that end within a block and within a band, of each format
    /// the encoder reads, packed and not.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn a_flipped_encode_is_the_flipped_images() {
        let kept = Kept::new();
        let settings = pnblock_bc7_settings {
            rdo: STANDARD,
            threshold: 8,
            flags: PNBLOCK_BC7_THRESHOLD | PNBLOCK_BC7_ALPHA_COUNTS,
            ..SETTINGS
        };
        for size in [(9, 1), (8, 4), (13, 16), (30, 17), (21, 50)] {
            for (value, format) in [
                (4, PixelFormat::Rgba8),
                (5, PixelFormat::Bgra8),
                (3, PixelFormat::Rgb8),
            ] {
                let data = picture(size, format);
                let row = format.row_bytes(size.0).unwrap();
                let flipped: Vec<u8> = data.rchunks_exact(row).flatten().copied().collect();
                let len = Format::Bc7.blocks_len(size.0, size.1).unwrap();
                let mut want = vec![0; len];
                let whole = source(&flipped, size, value);
                let (status, report) = run(&settings, &whole, &mut want, &PARAMS);
                assert_eq!(status, PNBLOCK_OK);
                // The same rows a stride apart, the last without its padding.
                let stride = row + 11;
                let mut apart = vec![0xEE; stride * (size.1 as usize - 1) + row];
                for (to, from) in apart.chunks_mut(stride).zip(data.chunks_exact(row)) {
                    to[..row].copy_from_slice(from);
                }
                for (data, stride) in [(&data, 0), (&apart, stride)] {
                    for scratch in [null_mut(), kept.0] {
                        let pixels = pnblock_pixels {
                            stride,
                            ..source(data, size, value)
                        };
                        let params = pnblock_bc7_encode_params {
                            scratch,
                            flags: PNBLOCK_FLIP_ROWS,
                            ..PARAMS
                        };
                        let mut got = vec![0; len];
                        let (status, made) = run(&settings, &pixels, &mut got, &params);
                        assert_eq!(status, PNBLOCK_OK);
                        assert!(got == want, "{size:?} {format:?}: the blocks");
                        assert_eq!(made, report);
                    }
                }
            }
        }
    }

    /// Bands encoded each below the last, flipped or not, give the whole
    /// image's blocks, and their reports merged the whole image's.
    #[test]
    fn bands_make_the_whole_image() {
        // Under Miri, two bands of a block or two at the quickest effort.
        let (size, effort) = if cfg!(miri) {
            ((4, 9), 1)
        } else {
            ((46, 37), 3)
        };
        let data = picture(size, PixelFormat::Rgba8);
        let (row, across) = (size.0 as usize * 4, size.0.div_ceil(4) as usize * 16);
        let settings = pnblock_bc7_settings {
            effort,
            rdo: STANDARD,
            threshold: 8,
            flags: PNBLOCK_BC7_THRESHOLD | PNBLOCK_BC7_ALPHA_COUNTS,
            ..SETTINGS
        };
        for flags in [0, PNBLOCK_FLIP_ROWS] {
            let mut want = vec![0; Format::Bc7.blocks_len(size.0, size.1).unwrap()];
            let params = pnblock_bc7_encode_params { flags, ..PARAMS };
            let image = source(&data, size, RGBA8);
            let (status, whole) = run(&settings, &image, &mut want, &params);
            assert_eq!(status, PNBLOCK_OK);
            let mut got = vec![0; want.len()];
            let mut total = REPORT;
            for top in (0..size.1 as usize).step_by(8) {
                let count = 8.min(size.1 as usize - top);
                let from = if flags == 0 {
                    top
                } else {
                    size.1 as usize - top - count
                };
                let rows = &data[from * row..][..count * row];
                let (before, rest) = got.split_at_mut(top / 4 * across);
                let above = &before[before.len().saturating_sub(across)..];
                let params = pnblock_bc7_encode_params {
                    above: above.as_ptr(),
                    above_size: above.len(),
                    flags,
                    ..PARAMS
                };
                let band = source(rows, (size.0, count as u32), RGBA8);
                let blocks = &mut rest[..count.div_ceil(4) * across];
                let (status, report) = run(&settings, &band, blocks, &params);
                assert_eq!(status, PNBLOCK_OK);
                // SAFETY: two reports of this function's.
                let status = unsafe { pnblock_bc7_report_merge(&raw mut total, &raw const report) };
                assert_eq!(status, PNBLOCK_OK);
            }
            assert!(got == want, "flags {flags}: the blocks");
            // To a rounding, as a merged report's is worked out from two.
            assert!((total.psnr - whole.psnr).abs() < 1e-9, "flags {flags}");
            total.psnr = whole.psnr;
            assert_eq!(total, whole, "flags {flags}");
        }
    }

    /// A pool, freed with the test.
    pub(super) struct Pool(pub(super) *mut pnblock_pool);

    // SAFETY: any number of threads may encode on a pool at once.
    unsafe impl Sync for Pool {}

    impl Pool {
        pub(super) fn new(threads: u32) -> Self {
            let pool = pnblock_pool_new(threads);
            assert!(!pool.is_null());
            Self(pool)
        }
    }

    impl Drop for Pool {
        fn drop(&mut self) {
            // SAFETY: from `pnblock_pool_new`, used by no encode now, and
            // freed once.
            unsafe { pnblock_pool_free(self.0) };
        }
    }

    /// A pool has the threads it is asked for, up to as many as the machine
    /// runs at once, where the library has its `parallel` feature, and the
    /// caller's alone where it hasn't.
    #[test]
    fn a_pool_has_the_threads_asked_for() {
        let most = std::thread::available_parallelism().map_or(1, usize::from) as u32;
        let threads = |asked| {
            let pool = Pool::new(asked);
            // SAFETY: a pool of this test's.
            unsafe { pnblock_pool_threads(pool.0) }
        };
        let kept = |threads: u32| {
            if cfg!(feature = "parallel") {
                threads
            } else {
                1
            }
        };
        assert_eq!(threads(0), kept(most));
        assert_eq!(threads(1), 1);
        assert_eq!(threads(2), kept(most.min(2)));
        assert_eq!(threads(u32::MAX), kept(most));
        // SAFETY: NULL has no threads, and is ignored.
        unsafe {
            assert_eq!(pnblock_pool_threads(null()), 0);
            pnblock_pool_free(null_mut());
        }
    }

    /// `data`, of rows `row` bytes long, with `pad` bytes after each.
    pub(super) fn padded(data: &[u8], row: usize, pad: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for from in data.chunks_exact(row) {
            out.extend_from_slice(from);
            out.resize(out.len() + pad, 0xEE);
        }
        out
    }

    /// An encode on a pool gives the blocks and the report of one on the
    /// caller's thread alone: with each pixel format and padded rows,
    /// flipped and not, with a scratch and without, and through the bands
    /// that a pool's threads share.
    #[test]
    fn an_encode_on_a_pool_is_the_callers_alone() {
        let pool = Pool::new(3);
        let rdo = pnblock_bc7_settings {
            rdo: STANDARD,
            ..SETTINGS
        };
        // Under Miri, an image of a few rows of blocks, which RDO spreads.
        let (sizes, settings): (&[(u32, u32)], &[pnblock_bc7_settings]) = if cfg!(miri) {
            (&[(5, 8)], &[rdo])
        } else {
            (
                // Enough blocks for two threads to share at the quickest
                // effort, and at the slowest; small, and narrow.
                &[(260, 270), (36, 530), (37, 21), (5, 270)],
                &[
                    SETTINGS,
                    pnblock_bc7_settings {
                        effort: 4,
                        ..SETTINGS
                    },
                    pnblock_bc7_settings { effort: 4, ..rdo },
                    pnblock_bc7_settings {
                        effort: 2,
                        escalation: 4,
                        threshold: 20,
                        flags: PNBLOCK_BC7_THRESHOLD | PNBLOCK_BC7_ALPHA_COUNTS,
                        ..rdo
                    },
                ],
            )
        };
        let formats = [
            (RGBA8, PixelFormat::Rgba8, 0),
            (5, PixelFormat::Bgra8, 5),
            (3, PixelFormat::Rgb8, 12),
        ];
        let formats = if cfg!(miri) {
            &formats[..1]
        } else {
            &formats[..]
        };
        let kept = Kept::new();
        let mut case = 0;
        for &size in sizes {
            let len = Format::Bc7.blocks_len(size.0, size.1).unwrap();
            for &(value, format, pad) in formats {
                let row = format.row_bytes(size.0).unwrap();
                let data = padded(&picture(size, format), row, pad);
                let pixels = pnblock_pixels {
                    stride: row + pad,
                    ..source(&data, size, value)
                };
                for settings in settings {
                    for flags in [0, PNBLOCK_FLIP_ROWS] {
                        case += 1;
                        let scratch = if case % 2 == 0 { kept.0 } else { null_mut() };
                        let encode = |pool: *const pnblock_pool| {
                            let params = pnblock_bc7_encode_params {
                                scratch,
                                flags,
                                pool,
                                ..PARAMS
                            };
                            let mut blocks = vec![0; len];
                            let (status, report) = run(settings, &pixels, &mut blocks, &params);
                            assert_eq!(status, PNBLOCK_OK);
                            (blocks, report)
                        };
                        let (want, alone) = encode(null());
                        let (got, pooled) = encode(pool.0);
                        let what = format!("{size:?} {format:?} {settings:?} flags {flags}");
                        assert!(got == want, "{what}: the blocks");
                        assert_eq!(pooled, alone, "{what}");
                    }
                }
            }
        }
    }

    /// A flipped encode with RDO on a pool gives the blocks and the report of
    /// one on the caller's thread alone, where the image is taller than the
    /// bands that are spread over the pool.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn tall_flips_with_rdo_are_the_same_on_a_pool() {
        let pool = Pool::new(3);
        let size = (1028, 1030);
        let data = picture(size, PixelFormat::Rgba8);
        let image = source(&data, size, RGBA8);
        let settings = pnblock_bc7_settings {
            rdo: STANDARD,
            ..SETTINGS
        };
        let encode = |pool: *const pnblock_pool| {
            let params = pnblock_bc7_encode_params {
                flags: PNBLOCK_FLIP_ROWS,
                pool,
                ..PARAMS
            };
            let mut blocks = vec![0; Format::Bc7.blocks_len(size.0, size.1).unwrap()];
            let (status, report) = run(&settings, &image, &mut blocks, &params);
            assert_eq!(status, PNBLOCK_OK);
            (blocks, report)
        };
        let (want, alone) = encode(null());
        let (got, pooled) = encode(pool.0);
        assert!(got == want, "the blocks");
        assert_eq!(pooled, alone);
    }

    /// An image too small to share is encoded without a pool's threads,
    /// flipped or not, so it never waits for them.
    #[test]
    #[cfg(feature = "parallel")]
    #[cfg_attr(miri, ignore = "gives up by the clock, which Miri runs fast")]
    fn a_small_encode_waits_for_no_pool() {
        use std::sync::{Arc, Barrier, mpsc};
        use std::time::Duration;

        let threads = pnblock_pool::new(2);
        let lent = threads.lend();
        // Every thread of the pool waits at the gate until the encodes are
        // done, and none starts before both threads are held there.
        let held = Arc::new(Barrier::new(3));
        let gate = Arc::new(Barrier::new(3));
        threads.occupy({
            let (held, gate) = (Arc::clone(&held), Arc::clone(&gate));
            move || {
                held.wait();
                gate.wait();
            }
        });
        held.wait();
        let (done, wait) = mpsc::channel();
        let size = (13, 9);
        let data = picture(size, PixelFormat::Rgba8);
        let returned = std::thread::scope(|scope| {
            let (lent, data) = (&lent, &data);
            scope.spawn(move || {
                for flags in [0, PNBLOCK_FLIP_ROWS] {
                    let params = pnblock_bc7_encode_params {
                        flags,
                        pool: lent,
                        ..PARAMS
                    };
                    let image = source(data, size, RGBA8);
                    let mut blocks = vec![0; Format::Bc7.blocks_len(size.0, size.1).unwrap()];
                    let status = run(&SETTINGS, &image, &mut blocks, &params).0;
                    done.send(status).unwrap();
                    let params = pnblock_encode_params {
                        flags,
                        pool: lent,
                        ..rgtc::PARAMS
                    };
                    let status = simple(BC7, 1, &image, &mut blocks, Some(&params));
                    done.send(status).unwrap();
                    // BC4's blocks are half the size.
                    let blocks = &mut blocks[..4 * 3 * 8];
                    let status = rgtc::run(&rgtc::SETTINGS, &image, blocks, &params).0;
                    done.send(status).unwrap();
                }
            });
            let returned = [(); 6].map(|()| wait.recv_timeout(Duration::from_secs(20)));
            gate.wait();
            returned
        });
        assert_eq!(returned, [Ok(PNBLOCK_OK); 6]);
    }

    /// Bands each below the last, encoded on a pool, give the whole image's
    /// blocks.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn bands_on_a_pool_make_the_whole_image() {
        let pool = Pool::new(3);
        let size = (132, 300);
        let data = picture(size, PixelFormat::Rgba8);
        let (row, across) = (size.0 as usize * 4, size.0.div_ceil(4) as usize * 16);
        let settings = pnblock_bc7_settings {
            effort: 4,
            rdo: STANDARD,
            ..SETTINGS
        };
        let mut want = vec![0; Format::Bc7.blocks_len(size.0, size.1).unwrap()];
        let image = source(&data, size, RGBA8);
        assert_eq!(run(&settings, &image, &mut want, &PARAMS).0, PNBLOCK_OK);
        let mut got = vec![0; want.len()];
        for top in (0..size.1 as usize).step_by(128) {
            let count = 128.min(size.1 as usize - top);
            let (before, rest) = got.split_at_mut(top / 4 * across);
            let above = &before[before.len().saturating_sub(across)..];
            let params = pnblock_bc7_encode_params {
                above: above.as_ptr(),
                above_size: above.len(),
                pool: pool.0,
                ..PARAMS
            };
            let band = source(
                &data[top * row..][..count * row],
                (size.0, count as u32),
                RGBA8,
            );
            let blocks = &mut rest[..count.div_ceil(4) * across];
            assert_eq!(run(&settings, &band, blocks, &params).0, PNBLOCK_OK);
        }
        assert!(got == want, "the blocks");
    }

    /// Encodes on several threads at once share a pool, each with the blocks
    /// it makes alone.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn encodes_on_several_threads_share_a_pool() {
        let pool = Pool::new(3);
        let size = (132, 140);
        let data = picture(size, PixelFormat::Rgba8);
        let len = Format::Bc7.blocks_len(size.0, size.1).unwrap();
        let settings = pnblock_bc7_settings {
            effort: 4,
            rdo: STANDARD,
            ..SETTINGS
        };
        let encode = |flags: u32, pool: *const pnblock_pool| {
            let params = pnblock_bc7_encode_params {
                flags,
                pool,
                ..PARAMS
            };
            let mut blocks = vec![0; len];
            let image = source(&data, size, RGBA8);
            assert_eq!(run(&settings, &image, &mut blocks, &params).0, PNBLOCK_OK);
            blocks
        };
        let want = [encode(0, null()), encode(PNBLOCK_FLIP_ROWS, null())];
        std::thread::scope(|scope| {
            for caller in 0..4 {
                let (pool, want, encode) = (&pool, &want, &encode);
                scope.spawn(move || {
                    for round in 0..3 {
                        let flipped = (caller + round) % 2;
                        let flags = [0, PNBLOCK_FLIP_ROWS][flipped];
                        let got = encode(flags, pool.0);
                        assert!(got == want[flipped], "caller {caller}, round {round}");
                    }
                });
            }
        });
    }

    /// A params struct of the size it had before `pool` encodes on the
    /// caller's thread: what lies past it is not read. One of today's size
    /// is refused a pool that is misaligned.
    #[test]
    fn params_of_the_first_size_have_no_pool() {
        let size = (8, 8);
        let data = picture(size, PixelFormat::Rgba8);
        let image = source(&data, size, RGBA8);
        let len = Format::Bc7.blocks_len(size.0, size.1).unwrap();
        let (mut want, mut got) = (vec![0; len], vec![0; len]);
        assert_eq!(run(&SETTINGS, &image, &mut want, &PARAMS).0, PNBLOCK_OK);
        let misaligned = pnblock_bc7_encode_params {
            pool: std::ptr::without_provenance(3),
            ..PARAMS
        };
        let first = pnblock_bc7_encode_params {
            struct_size: offset_of!(pnblock_bc7_encode_params, pool),
            ..misaligned
        };
        assert_eq!(run(&SETTINGS, &image, &mut got, &first).0, PNBLOCK_OK);
        assert!(got == want);
        let status = run(&SETTINGS, &image, &mut got, &misaligned).0;
        assert_eq!(status, PNBLOCK_INVALID_ARGUMENT);
    }

    /// A pool made from rayon's, as another library's C API lends its own,
    /// spreads an encode over that pool's threads.
    #[test]
    #[cfg(feature = "parallel")]
    fn a_shared_pool_encodes() {
        let threads = pnblock_pool::new(2);
        let pool = threads.lend();
        // SAFETY: a pool of this test's.
        assert_eq!(unsafe { pnblock_pool_threads(&raw const pool) }, 2);
        let size = if cfg!(miri) { (5, 8) } else { (132, 140) };
        let data = picture(size, PixelFormat::Rgba8);
        let image = source(&data, size, RGBA8);
        let len = Format::Bc7.blocks_len(size.0, size.1).unwrap();
        let settings = pnblock_bc7_settings {
            rdo: STANDARD,
            ..SETTINGS
        };
        let (mut want, mut got) = (vec![0; len], vec![0; len]);
        let params = pnblock_bc7_encode_params {
            pool: &raw const pool,
            ..PARAMS
        };
        let (status, alone) = run(&settings, &image, &mut want, &PARAMS);
        assert_eq!(status, PNBLOCK_OK);
        let (status, shared) = run(&settings, &image, &mut got, &params);
        assert_eq!(status, PNBLOCK_OK);
        assert!(got == want);
        assert_eq!(shared, alone);
    }

    /// `pnblock_bc7_report_merge`, and what it makes of `a`.
    fn merge(mut a: pnblock_bc7_report, b: pnblock_bc7_report) -> (u32, pnblock_bc7_report) {
        // SAFETY: two reports of this function's.
        let status = unsafe { pnblock_bc7_report_merge(&raw mut a, &raw const b) };
        (status, a)
    }

    /// A merge takes the counts both sides made, as the Rust API's does.
    #[test]
    #[cfg_attr(miri, ignore = "minutes under Miri")]
    fn a_merge_is_the_rust_apis() {
        let size = (16, 8);
        let data = picture(size, PixelFormat::Rgba8);
        let (image, mut blocks) = (source(&data, size, RGBA8), vec![0; 8 * 16]);
        let rust = Pixels::rgba8(&data, 16, 8, 64);
        let made: Vec<(pnblock_bc7_report, Report)> = every_setting()
            .into_iter()
            .map(|(c, r)| {
                let (_, report) = run(&c, &image, &mut blocks, &PARAMS);
                let want = Encoder::new(r).encode(rust, &mut blocks).unwrap();
                (report, want)
            })
            // Of no blocks, with each setting's counts made and without.
            .chain(every_setting().into_iter().map(|(c, r)| {
                let (_, report) = run(&c, &source(&[], (0, 0), RGBA8), &mut [], &PARAMS);
                let none = Pixels::rgba8(&[], 0, 0, 0);
                (report, Encoder::new(r).encode(none, &mut []).unwrap())
            }))
            .chain([(REPORT, Report::default())])
            .collect();
        for (a, rust_a) in &made {
            for (b, rust_b) in &made {
                let (status, got) = merge(*a, *b);
                assert_eq!(status, PNBLOCK_OK);
                let mut want = *rust_a;
                want.merge(rust_b);
                same(&got, &want);
            }
        }
    }

    /// A merge saturates rather than wrap, and refuses what it cannot read.
    #[test]
    fn a_merge_saturates_and_refuses() {
        let full = pnblock_bc7_report {
            error: u64::MAX,
            pixels: u64::MAX,
            modes: [u64::MAX; 8],
            over: u64::MAX,
            counted: PNBLOCK_COUNTED_OVER,
            ..REPORT
        };
        assert_eq!(merge(full, full), (PNBLOCK_OK, full));
        let reserved = pnblock_bc7_report {
            reserved: 1,
            ..REPORT
        };
        assert_eq!(merge(REPORT, reserved).0, PNBLOCK_INVALID_ARGUMENT);
        assert_eq!(merge(reserved, REPORT).0, PNBLOCK_INVALID_ARGUMENT);
        // SAFETY: NULL is refused.
        let status = unsafe { pnblock_bc7_report_merge(null_mut(), &raw const full) };
        assert_eq!(status, PNBLOCK_INVALID_ARGUMENT);
    }

    /// An image with no pixels encodes to no blocks.
    #[test]
    fn an_empty_image_encodes() {
        for size in [(0, 5), (5, 0), (0, 0)] {
            for flags in [0, PNBLOCK_FLIP_ROWS] {
                let params = pnblock_bc7_encode_params { flags, ..PARAMS };
                let image = source(&[], size, RGBA8);
                let (status, report) = run(&SETTINGS, &image, &mut [], &params);
                let nothing = pnblock_bc7_report {
                    psnr: f64::INFINITY,
                    ..REPORT
                };
                assert_eq!((status, report), (PNBLOCK_OK, nothing), "{size:?}");
            }
        }
    }

    /// A library without RDO refuses it as such, with neither the blocks nor
    /// the report touched.
    #[cfg(not(feature = "unstable-rdo"))]
    #[test]
    fn an_encode_without_rdo_refuses_it() {
        let size = (8, 8);
        let data = picture(size, PixelFormat::Rgba8);
        let image = source(&data, size, RGBA8);
        let before = pnblock_bc7_report { error: 1, ..REPORT };
        for rdo in [1, 2] {
            let settings = pnblock_bc7_settings { rdo, ..SETTINGS };
            let mut blocks = vec![7; 4 * 16];
            let (status, after) = run_over(before, &settings, &image, &mut blocks, &PARAMS);
            assert_eq!(status, PNBLOCK_UNSUPPORTED, "{rdo}");
            assert!(blocks.iter().all(|&b| b == 7), "no block written");
            assert_eq!(after, before, "no report written");
        }
    }

    /// An image with several things wrong is refused for the same one
    /// whichever way its rows go: the row above first, as it is the encode's
    /// own, and then the image.
    #[test]
    fn a_flipped_image_is_refused_as_an_upright_one() {
        let size = (16, 24);
        let data = picture(size, PixelFormat::Rgba8);
        let short = pnblock_pixels {
            size: 1,
            ..source(&data, size, RGBA8)
        };
        let narrow = pnblock_pixels { stride: 1, ..short };
        let grey = pnblock_pixels {
            format: 1,
            ..narrow
        };
        let (len, row) = (4 * 6 * 16, 4 * 16);
        let above = [0; 4 * 16];
        for (want, pixels, len, above_size) in [
            (PNBLOCK_BAD_ABOVE_SIZE, grey, 16, row - 1),
            (PNBLOCK_BAD_ABOVE_SIZE, short, len, 1),
            (PNBLOCK_BAD_PIXEL_FORMAT, grey, 16, row),
            (PNBLOCK_BAD_BLOCKS_SIZE, narrow, 16, row),
            (PNBLOCK_BAD_STRIDE, narrow, len, row),
            (PNBLOCK_BAD_PIXELS_SIZE, short, len, row),
        ] {
            for flags in [0, PNBLOCK_FLIP_ROWS] {
                let params = pnblock_bc7_encode_params {
                    above: above.as_ptr(),
                    above_size,
                    flags,
                    ..PARAMS
                };
                let mut blocks = vec![7; len];
                let status = run(&SETTINGS, &pixels, &mut blocks, &params).0;
                assert_eq!(status, want, "{pixels:?} {len} {above_size} {flags}");
                assert!(blocks.iter().all(|&b| b == 7), "no block written");
            }
        }
    }

    /// A report of the header before `psnr` is filled in and merged as far as
    /// it goes, and nothing past it is written.
    #[test]
    fn a_report_of_an_earlier_header_has_no_psnr() {
        let size = (16, 8);
        let data = picture(size, PixelFormat::Rgba8);
        let (image, mut blocks) = (source(&data, size, RGBA8), vec![0; 8 * 16]);
        let (_, whole) = run(&SETTINGS, &image, &mut blocks, &PARAMS);
        let earlier = pnblock_bc7_report {
            struct_size: 144,
            psnr: 7.0,
            ..REPORT
        };
        let (status, report) = run_over(earlier, &SETTINGS, &image, &mut blocks, &PARAMS);
        let want = pnblock_bc7_report {
            struct_size: 144,
            psnr: 7.0,
            ..whole
        };
        assert_eq!((status, report), (PNBLOCK_OK, want));
        let (status, sum) = merge(earlier, whole);
        assert_eq!((status, sum), (PNBLOCK_OK, want));
        // Added to a report that has one, it doesn't say what its error is
        // of, and nor does the sum from then on.
        assert_ne!(whole.error, 0);
        for total in [REPORT, whole] {
            let (status, sum) = merge(total, report);
            assert_eq!(status, PNBLOCK_OK);
            assert!(sum.psnr.is_nan(), "{} dB", sum.psnr);
            assert_eq!(sum.error, total.error + report.error);
            assert!(merge(sum, whole).1.psnr.is_nan());
        }
        // With no error, its pixels count as the other's do.
        let exact = pnblock_bc7_report {
            error: 0,
            worst: 0,
            ..report
        };
        let twice = whole.psnr + 10.0 * 2f64.log10();
        assert!((merge(whole, exact).1.psnr - twice).abs() < 1e-9);
        assert_eq!(merge(REPORT, exact).1.psnr, f64::INFINITY);
    }

    /// Each refusal, flipped and not, with neither the blocks nor the report
    /// touched.
    #[test]
    fn an_encode_refuses_what_is_wrong() {
        let size = (16, 24);
        let data = picture(size, PixelFormat::Rgba8);
        let good = source(&data, size, RGBA8);
        let above = [0; 16];
        let bad = PNBLOCK_INVALID_ARGUMENT;
        for flags in [0, PNBLOCK_FLIP_ROWS] {
            let params = pnblock_bc7_encode_params { flags, ..PARAMS };
            let refused = |want, settings, pixels, len: usize, params| {
                let mut blocks = vec![7; len];
                let before = pnblock_bc7_report {
                    error: 1,
                    worst: 2,
                    pixels: 3,
                    modes: [4; 8],
                    over: 5,
                    alpha_clear: 6,
                    alpha_opaque: 7,
                    alpha_partial: 8,
                    rewritten: 9,
                    counted: 7,
                    ..REPORT
                };
                let (status, after) = run_over(before, &settings, &pixels, &mut blocks, &params);
                assert_eq!(status, want, "{settings:?} {pixels:?} {params:?}");
                assert!(blocks.iter().all(|&b| b == 7), "no block written");
                assert_eq!(after, before, "no report written");
            };
            let len = 4 * 6 * 16;
            for settings in WRONG {
                refused(bad, settings, good, len, params);
            }
            for (want, pixels) in [
                (bad, pnblock_pixels { format: 0, ..good }),
                (
                    bad,
                    pnblock_pixels {
                        reserved: 1,
                        ..good
                    },
                ),
                (
                    bad,
                    pnblock_pixels {
                        data: null(),
                        ..good
                    },
                ),
                (
                    bad,
                    pnblock_pixels {
                        struct_size: 8,
                        ..good
                    },
                ),
                (
                    PNBLOCK_BAD_PIXEL_FORMAT,
                    pnblock_pixels { format: 1, ..good },
                ),
                (PNBLOCK_BAD_STRIDE, pnblock_pixels { stride: 63, ..good }),
                (
                    PNBLOCK_BAD_PIXELS_SIZE,
                    pnblock_pixels {
                        size: data.len() - 1,
                        ..good
                    },
                ),
                (
                    PNBLOCK_TOO_LARGE,
                    pnblock_pixels {
                        stride: 1 << 62,
                        ..good
                    },
                ),
            ] {
                refused(want, SETTINGS, pixels, len, params);
            }
            refused(PNBLOCK_BAD_BLOCKS_SIZE, SETTINGS, good, len - 16, params);
            refused(PNBLOCK_BAD_BLOCKS_SIZE, SETTINGS, good, len + 16, params);
            refused(PNBLOCK_BAD_BLOCKS_SIZE, SETTINGS, good, 0, params);
            let one = pnblock_bc7_encode_params {
                above: above.as_ptr(),
                above_size: 16,
                ..params
            };
            refused(PNBLOCK_BAD_ABOVE_SIZE, SETTINGS, good, len, one);
            let missing = pnblock_bc7_encode_params {
                above: null(),
                ..one
            };
            refused(bad, SETTINGS, good, len, missing);
            let unknown = pnblock_bc7_encode_params {
                flags: flags | 2,
                ..params
            };
            refused(bad, SETTINGS, good, len, unknown);
            let reserved = pnblock_bc7_encode_params {
                reserved: 1,
                ..params
            };
            refused(bad, SETTINGS, good, len, reserved);

            // A report that cannot be written fails the call before the
            // encode, not after it.
            let mut blocks = vec![7; len];
            let mut report = pnblock_bc7_report {
                struct_size: 136,
                ..REPORT
            };
            // SAFETY: the pixels and the blocks are live; the report's size
            // is refused.
            let status = unsafe {
                pnblock_bc7_encode(
                    &SETTINGS,
                    &raw const good,
                    blocks.as_mut_ptr(),
                    len,
                    &raw const params,
                    &raw mut report,
                )
            };
            assert_eq!(status, bad);
            assert!(blocks.iter().all(|&b| b == 7), "no block written");
        }
        // Blocks that lie in the pixels, or in the row above.
        let mut shared = picture(size, PixelFormat::Rgba8);
        let pixels = source(&shared, size, RGBA8);
        let copy = shared.clone();
        // SAFETY: refused before either is read or written.
        let status = unsafe {
            pnblock_bc7_encode(
                null(),
                &raw const pixels,
                shared.as_mut_ptr(),
                4 * 6 * 16,
                null(),
                null_mut(),
            )
        };
        assert_eq!(status, bad);
        assert!(shared == copy, "nothing written");
        let mut blocks = vec![7; 4 * 6 * 16];
        let params = pnblock_bc7_encode_params {
            above: blocks.as_ptr(),
            above_size: 64,
            ..PARAMS
        };
        assert_eq!(run(&SETTINGS, &good, &mut blocks, &params).0, bad);
    }

    /// A scratch renewed, as one is after a panic, encodes as a new one.
    #[test]
    fn a_renewed_scratch_encodes() {
        let size = if cfg!(miri) { (8, 4) } else { (20, 12) };
        let data = picture(size, PixelFormat::Rgba8);
        let image = source(&data, size, RGBA8);
        let kept = Kept::new();
        let params = pnblock_bc7_encode_params {
            scratch: kept.0,
            ..PARAMS
        };
        let len = Format::Bc7.blocks_len(size.0, size.1).unwrap();
        let (mut before, mut after) = (vec![0; len], vec![0; len]);
        assert_eq!(run(&SETTINGS, &image, &mut before, &params).0, PNBLOCK_OK);
        // SAFETY: this test's own scratch, between encodes.
        unsafe { crate::encode::renew(kept.0) };
        assert_eq!(run(&SETTINGS, &image, &mut after, &params).0, PNBLOCK_OK);
        assert!(before == after);
        // SAFETY: NULL is ignored.
        unsafe { pnblock_bc7_scratch_free(null_mut()) };
    }
}
