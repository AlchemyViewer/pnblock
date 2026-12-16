//! The container codes: every value as the Vulkan registry and Microsoft's
//! `DXGI_FORMAT` and DDS pages give it, written out again here, read and
//! written both ways, and every other value read as nothing.

use pnblock::{Format, Transfer};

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

const TRANSFERS: [Transfer; 2] = [Transfer::Linear, Transfer::Srgb];

/// `VK_FORMAT_BC*_BLOCK`, 131 to 146.
const VK: [(u32, Format, Transfer); 16] = [
    (131, Format::Bc1Rgb, Transfer::Linear),
    (132, Format::Bc1Rgb, Transfer::Srgb),
    (133, Format::Bc1Rgba, Transfer::Linear),
    (134, Format::Bc1Rgba, Transfer::Srgb),
    (135, Format::Bc2, Transfer::Linear),
    (136, Format::Bc2, Transfer::Srgb),
    (137, Format::Bc3, Transfer::Linear),
    (138, Format::Bc3, Transfer::Srgb),
    (139, Format::Bc4Unorm, Transfer::Linear),
    (140, Format::Bc4Snorm, Transfer::Linear),
    (141, Format::Bc5Unorm, Transfer::Linear),
    (142, Format::Bc5Snorm, Transfer::Linear),
    (143, Format::Bc6hUfloat, Transfer::Linear),
    (144, Format::Bc6hSfloat, Transfer::Linear),
    (145, Format::Bc7, Transfer::Linear),
    (146, Format::Bc7, Transfer::Srgb),
];

/// `DXGI_FORMAT_BC*`, 70 to 84 and 94 to 99, as they read: the typeless
/// values as nothing, and BC1 as BC1 with alpha.
const DXGI: [(u32, Option<(Format, Transfer)>); 21] = [
    (70, None),
    (71, Some((Format::Bc1Rgba, Transfer::Linear))),
    (72, Some((Format::Bc1Rgba, Transfer::Srgb))),
    (73, None),
    (74, Some((Format::Bc2, Transfer::Linear))),
    (75, Some((Format::Bc2, Transfer::Srgb))),
    (76, None),
    (77, Some((Format::Bc3, Transfer::Linear))),
    (78, Some((Format::Bc3, Transfer::Srgb))),
    (79, None),
    (80, Some((Format::Bc4Unorm, Transfer::Linear))),
    (81, Some((Format::Bc4Snorm, Transfer::Linear))),
    (82, None),
    (83, Some((Format::Bc5Unorm, Transfer::Linear))),
    (84, Some((Format::Bc5Snorm, Transfer::Linear))),
    (94, None),
    (95, Some((Format::Bc6hUfloat, Transfer::Linear))),
    (96, Some((Format::Bc6hSfloat, Transfer::Linear))),
    (97, None),
    (98, Some((Format::Bc7, Transfer::Linear))),
    (99, Some((Format::Bc7, Transfer::Srgb))),
];

/// The FourCCs read, and what each reads as.
const FOUR_CCS: [(&[u8; 4], Format); 11] = [
    (b"DXT1", Format::Bc1Rgba),
    (b"DXT2", Format::Bc2),
    (b"DXT3", Format::Bc2),
    (b"DXT4", Format::Bc3),
    (b"DXT5", Format::Bc3),
    (b"ATI1", Format::Bc4Unorm),
    (b"BC4U", Format::Bc4Unorm),
    (b"BC4S", Format::Bc4Snorm),
    (b"ATI2", Format::Bc5Unorm),
    (b"BC5U", Format::Bc5Unorm),
    (b"BC5S", Format::Bc5Snorm),
];

/// The FourCCs read that no format is written with: each reads as a
/// format written with another.
const ALIASES: [&[u8; 4]; 4] = [b"DXT2", b"DXT4", b"ATI1", b"BC5U"];

/// The FourCC each format is written with.
const WRITTEN: [(Format, Option<&[u8; 4]>); 11] = [
    (Format::Bc1Rgb, Some(b"DXT1")),
    (Format::Bc1Rgba, Some(b"DXT1")),
    (Format::Bc2, Some(b"DXT3")),
    (Format::Bc3, Some(b"DXT5")),
    (Format::Bc4Unorm, Some(b"BC4U")),
    (Format::Bc4Snorm, Some(b"BC4S")),
    (Format::Bc5Unorm, Some(b"ATI2")),
    (Format::Bc5Snorm, Some(b"BC5S")),
    (Format::Bc6hUfloat, None),
    (Format::Bc6hSfloat, None),
    (Format::Bc7, None),
];

/// Whether `format` has an sRGB form: all but BC4, BC5 and BC6H.
fn has_srgb(format: Format) -> bool {
    !matches!(
        format,
        Format::Bc4Unorm
            | Format::Bc4Snorm
            | Format::Bc5Unorm
            | Format::Bc5Snorm
            | Format::Bc6hUfloat
            | Format::Bc6hSfloat
    )
}

#[test]
fn each_vulkan_value_reads_and_writes_as_the_registry_gives_it() {
    for (value, format, transfer) in VK {
        assert_eq!(
            Format::from_vk_format(value),
            Some((format, transfer)),
            "{value}"
        );
        assert_eq!(
            format.to_vk_format(transfer),
            Some(value),
            "{format:?} {transfer:?}"
        );
    }
    for value in 0..=1_000 {
        if !VK.iter().any(|&(listed, ..)| listed == value) {
            assert_eq!(Format::from_vk_format(value), None, "{value}");
        }
    }
    assert_eq!(Format::from_vk_format(u32::MAX), None);
}

#[test]
fn each_dxgi_value_reads_and_writes_as_microsoft_gives_it() {
    for (value, read) in DXGI {
        assert_eq!(Format::from_dxgi_format(value), read, "{value}");
        if let Some((format, transfer)) = read {
            assert_eq!(
                format.to_dxgi_format(transfer),
                Some(value),
                "{format:?} {transfer:?}"
            );
        }
    }
    for value in 0..=1_000 {
        if !DXGI.iter().any(|&(listed, _)| listed == value) {
            assert_eq!(Format::from_dxgi_format(value), None, "{value}");
        }
    }
    // BC1 without alpha writes DXGI's one BC1.
    assert_eq!(Format::Bc1Rgb.to_dxgi_format(Transfer::Linear), Some(71));
    assert_eq!(Format::Bc1Rgb.to_dxgi_format(Transfer::Srgb), Some(72));
}

#[test]
fn every_format_round_trips_through_each_numbering_and_only_bc4_to_bc6h_lack_srgb() {
    for format in FORMATS {
        for transfer in TRANSFERS {
            let wanted = transfer == Transfer::Linear || has_srgb(format);
            let vk = format.to_vk_format(transfer);
            let dxgi = format.to_dxgi_format(transfer);
            assert_eq!(vk.is_some(), wanted, "{format:?} {transfer:?}");
            assert_eq!(dxgi.is_some(), wanted, "{format:?} {transfer:?}");
            if let Some(vk) = vk {
                assert_eq!(Format::from_vk_format(vk), Some((format, transfer)));
            }
            if let Some(dxgi) = dxgi {
                // DXGI's one BC1 reads as BC1 with alpha.
                let read = if format == Format::Bc1Rgb {
                    Format::Bc1Rgba
                } else {
                    format
                };
                assert_eq!(Format::from_dxgi_format(dxgi), Some((read, transfer)));
            }
        }
    }
}

#[test]
fn each_dds_four_cc_reads_and_writes_as_listed() {
    for (code, format) in FOUR_CCS {
        assert_eq!(Format::from_dds_four_cc(*code), Some(format), "{code:?}");
        // An alias reads as its format, which writes another FourCC.
        let alias = ALIASES.contains(&code);
        assert_eq!(format.to_dds_four_cc() != Some(*code), alias, "{code:?}");
    }
    for (format, code) in WRITTEN {
        assert_eq!(format.to_dds_four_cc(), code.copied(), "{format:?}");
        // What is written reads back, BC1 as BC1 with alpha.
        if let Some(code) = code {
            let read = if format == Format::Bc1Rgb {
                Format::Bc1Rgba
            } else {
                format
            };
            assert_eq!(Format::from_dds_four_cc(*code), Some(read));
        }
    }
    for code in [
        *b"DX10", *b"dxt1", *b"DXT6", [0; 4], *b"ati1", *b"BC6H", *b"BC7U",
    ] {
        assert_eq!(Format::from_dds_four_cc(code), None, "{code:?}");
    }
}

#[test]
fn transfer_is_linear_by_default() {
    assert_eq!(Transfer::default(), Transfer::Linear);
}
