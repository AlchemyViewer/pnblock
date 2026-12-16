//! The numbers containers give block formats, to and from [`Format`]:
//! Vulkan's `VkFormat`, which KTX2 files hold as `vkFormat`; DXGI's
//! `DXGI_FORMAT`, which DDS files hold after the `DX10` FourCC; and the
//! FourCC codes of older DDS files.
//!
//! Each format's codes are one row of [`CODES`], which every function
//! but [`Format::from_dds_four_cc`] reads, so a value read maps back to
//! itself when written. FourCCs are read from [`FOUR_CCS`], which also
//! holds the ones no format is written with: `DXT2`, `DXT4`, `ATI1` and
//! `BC5U` each read as a format written with another.

use super::Format;

/// Whether a container calls a format's values sRGB-encoded or linear.
///
/// A decode gives the same bytes either way: the values as stored. The
/// sRGB curve is the caller's to apply, or the GPU's on sampling. The
/// Khronos Data Format Specification calls this the transfer function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Transfer {
    /// The values as stored: a UNORM, SNORM or float format.
    #[default]
    Linear,
    /// sRGB-encoded values: an `_SRGB` format.
    Srgb,
}

/// One format's codes.
#[derive(Clone, Copy)]
struct Codes {
    format: Format,
    /// Its `VkFormat`, linear and, where Vulkan has one, sRGB.
    vk: (u32, Option<u32>),
    /// Its `DXGI_FORMAT`, linear and, where DXGI has one, sRGB.
    dxgi: (u32, Option<u32>),
    /// The FourCC a DDS file of it is written with, where there is one.
    four_cc: Option<[u8; 4]>,
}

/// Every format's codes. `Bc1Rgba` comes before `Bc1Rgb`, so that DXGI's
/// one BC1, which both write, reads as `Bc1Rgba`: the first row holding
/// a value is the one it reads as.
const CODES: [Codes; 11] = [
    Codes {
        format: Format::Bc1Rgba,
        vk: (133, Some(134)),
        dxgi: (71, Some(72)),
        four_cc: Some(*b"DXT1"),
    },
    Codes {
        format: Format::Bc1Rgb,
        vk: (131, Some(132)),
        dxgi: (71, Some(72)),
        four_cc: Some(*b"DXT1"),
    },
    Codes {
        format: Format::Bc2,
        vk: (135, Some(136)),
        dxgi: (74, Some(75)),
        four_cc: Some(*b"DXT3"),
    },
    Codes {
        format: Format::Bc3,
        vk: (137, Some(138)),
        dxgi: (77, Some(78)),
        four_cc: Some(*b"DXT5"),
    },
    Codes {
        format: Format::Bc4Unorm,
        vk: (139, None),
        dxgi: (80, None),
        four_cc: Some(*b"BC4U"),
    },
    Codes {
        format: Format::Bc4Snorm,
        vk: (140, None),
        dxgi: (81, None),
        four_cc: Some(*b"BC4S"),
    },
    Codes {
        format: Format::Bc5Unorm,
        vk: (141, None),
        dxgi: (83, None),
        four_cc: Some(*b"ATI2"),
    },
    Codes {
        format: Format::Bc5Snorm,
        vk: (142, None),
        dxgi: (84, None),
        four_cc: Some(*b"BC5S"),
    },
    Codes {
        format: Format::Bc6hUfloat,
        vk: (143, None),
        dxgi: (95, None),
        four_cc: None,
    },
    Codes {
        format: Format::Bc6hSfloat,
        vk: (144, None),
        dxgi: (96, None),
        four_cc: None,
    },
    Codes {
        format: Format::Bc7,
        vk: (145, Some(146)),
        dxgi: (98, Some(99)),
        four_cc: None,
    },
];

/// The FourCCs older DDS files name block formats by. DXT2 and DXT4 are
/// BC2 and BC3 whose colours are premultiplied by alpha; their blocks
/// decode as BC2's and BC3's. ATI1 is BC4's name from Direct3D 9, as
/// ATI2 is BC5's, and BC5U is BC5's beside BC4U; the crate writes BC4U
/// and ATI2.
const FOUR_CCS: [([u8; 4], Format); 11] = [
    (*b"DXT1", Format::Bc1Rgba),
    (*b"DXT2", Format::Bc2),
    (*b"DXT3", Format::Bc2),
    (*b"DXT4", Format::Bc3),
    (*b"DXT5", Format::Bc3),
    (*b"ATI1", Format::Bc4Unorm),
    (*b"BC4U", Format::Bc4Unorm),
    (*b"BC4S", Format::Bc4Snorm),
    (*b"ATI2", Format::Bc5Unorm),
    (*b"BC5U", Format::Bc5Unorm),
    (*b"BC5S", Format::Bc5Snorm),
];

/// Which of a row's numbering a value is read in.
#[derive(Clone, Copy)]
enum Numbering {
    Vk,
    Dxgi,
}

/// The format and transfer of `value` in `numbering`: the first row that
/// holds it.
const fn read(value: u32, numbering: Numbering) -> Option<(Format, Transfer)> {
    let mut i = 0;
    while i < CODES.len() {
        let row = &CODES[i];
        let (linear, srgb) = match numbering {
            Numbering::Vk => row.vk,
            Numbering::Dxgi => row.dxgi,
        };
        if linear == value {
            return Some((row.format, Transfer::Linear));
        }
        if matches!(srgb, Some(srgb) if srgb == value) {
            return Some((row.format, Transfer::Srgb));
        }
        i += 1;
    }
    None
}

impl Format {
    /// This format's row of [`CODES`].
    const fn codes(self) -> Codes {
        let mut i = 0;
        loop {
            if CODES[i].format as u8 == self as u8 {
                return CODES[i];
            }
            i += 1;
        }
    }

    /// The format a Vulkan `VkFormat` value names, as a KTX2 file's
    /// `vkFormat` holds it, and whether the value is the format's sRGB
    /// form. None for a value that names no format the crate decodes:
    /// uncompressed formats, `VK_FORMAT_UNDEFINED` (0), and block formats
    /// the crate does not decode.
    ///
    /// ```
    /// use pnblock::{Format, Transfer};
    ///
    /// // VK_FORMAT_BC7_SRGB_BLOCK
    /// assert_eq!(Format::from_vk_format(146), Some((Format::Bc7, Transfer::Srgb)));
    /// // VK_FORMAT_R8G8B8A8_UNORM
    /// assert_eq!(Format::from_vk_format(37), None);
    /// ```
    #[must_use]
    pub const fn from_vk_format(value: u32) -> Option<(Self, Transfer)> {
        read(value, Numbering::Vk)
    }

    /// The Vulkan `VkFormat` value of this format with `transfer`: its
    /// sRGB form for [`Transfer::Srgb`]. None for an sRGB form Vulkan does
    /// not have: BC4's, BC5's and BC6H's.
    #[must_use]
    pub const fn to_vk_format(self, transfer: Transfer) -> Option<u32> {
        let (linear, srgb) = self.codes().vk;
        match transfer {
            Transfer::Linear => Some(linear),
            Transfer::Srgb => srgb,
        }
    }

    /// The format a `DXGI_FORMAT` value names, as a DDS file's `DX10`
    /// header holds it, and whether the value is the format's sRGB form.
    ///
    /// None for a value that names no format the crate decodes, and for
    /// the typeless values (`DXGI_FORMAT_BC1_TYPELESS` and the like),
    /// which name a family and not a format: BC4's, BC5's and BC6H's do not
    /// say whether the values are signed, which decode differently, and
    /// the others do not say whether they are sRGB. A caller with a
    /// typeless value passes the value of the view it means.
    ///
    /// DXGI has one BC1, which decodes with a bit of alpha: it reads as
    /// [`Format::Bc1Rgba`].
    #[must_use]
    pub const fn from_dxgi_format(value: u32) -> Option<(Self, Transfer)> {
        read(value, Numbering::Dxgi)
    }

    /// The `DXGI_FORMAT` value of this format with `transfer`: its sRGB
    /// form for [`Transfer::Srgb`]. None for an sRGB form DXGI does not
    /// have: BC4's, BC5's and BC6H's.
    ///
    /// DXGI has one BC1, which decodes with a bit of alpha, and both
    /// [`Format::Bc1Rgb`] and [`Format::Bc1Rgba`] write it. A
    /// `Bc1Rgb` block of three colours and black then reads back with the
    /// black transparent.
    #[must_use]
    pub const fn to_dxgi_format(self, transfer: Transfer) -> Option<u32> {
        let (linear, srgb) = self.codes().dxgi;
        match transfer {
            Transfer::Linear => Some(linear),
            Transfer::Srgb => srgb,
        }
    }

    /// The format an older DDS file's FourCC names: `DXT1` to `DXT5`;
    /// `ATI1`, `BC4U` and `BC4S` for BC4; and `ATI2`, `BC5U` and `BC5S`
    /// for BC5. DDS FourCCs say nothing of sRGB.
    ///
    /// - `DXT1` reads as [`Format::Bc1Rgba`], as its blocks decode in
    ///   Direct3D.
    /// - `DXT2` and `DXT4` are BC2 and BC3 with colours premultiplied by
    ///   alpha. Their blocks decode as BC2's and BC3's; a caller that
    ///   treats premultiplied colours apart checks the FourCC.
    /// - `ATI1` and `ATI2` are BC4's and BC5's names from Direct3D 9, and
    ///   `BC5U` is BC5's beside `BC4U`. Each reads as the unsigned format,
    ///   with BC5's red block first and its green second, as Direct3D's
    ///   loaders read them, and the format writes back as `BC4U` or
    ///   `ATI2`.
    /// - `DX10` reads as None: the format is the `DXGI_FORMAT` value in
    ///   the header that follows, for [`Format::from_dxgi_format`].
    ///
    /// ```
    /// use pnblock::Format;
    ///
    /// assert_eq!(Format::from_dds_four_cc(*b"DXT5"), Some(Format::Bc3));
    /// assert_eq!(Format::from_dds_four_cc(*b"DX10"), None);
    /// ```
    #[must_use]
    pub const fn from_dds_four_cc(code: [u8; 4]) -> Option<Self> {
        let code = u32::from_le_bytes(code);
        let mut i = 0;
        while i < FOUR_CCS.len() {
            let (four_cc, format) = FOUR_CCS[i];
            if u32::from_le_bytes(four_cc) == code {
                return Some(format);
            }
            i += 1;
        }
        None
    }

    /// The FourCC a DDS file of this format is written with, without the
    /// `DX10` header: `DXT1` for BC1, `DXT3` for BC2, `DXT5` for BC3, and
    /// `BC4U`, `BC4S`, `ATI2` and `BC5S` for BC4 and BC5. None for BC6H
    /// and BC7, which have none: a file of them names its format with
    /// `DX10` and [`Format::to_dxgi_format`]'s value, as a writer may for
    /// any format, and for any sRGB one.
    #[must_use]
    pub const fn to_dds_four_cc(self) -> Option<[u8; 4]> {
        self.codes().four_cc
    }
}
