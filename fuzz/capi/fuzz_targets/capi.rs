//! Calls of the C API with structs, sizes, strides, flags and pointers of
//! the input's own, right and wrong: each succeeds exactly where the header
//! says it does, and gives what the Rust API gives; each other returns a
//! status that names something wrong with it, and writes nothing.
//!
//! Every struct and buffer is an allocation of exactly the bytes its call is
//! told of, so that AddressSanitizer stops at the first byte read or written
//! past either end; but for a struct or a buffer said to be longer than
//! memory is, which the call must refuse unread, and for two buffers side by
//! side in one allocation, between which it sees no edge. What a call has no
//! business writing is compared with what it held before: the rows' padding,
//! what it only reads, and all of it where the call fails.
//!
//! A struct is now and then NULL, misaligned, of a `struct_size` no header
//! has, or longer than this library's, with zeros past the fields it knows
//! or without, or of an earlier header's, without the fields added since. A
//! buffer is now and then NULL, of more bytes than any holds, or shares bytes
//! with another. A run makes up to four calls, which may share a scratch and
//! a pool.
//!
//! Twice the input's first byte is how many of the bytes after it choose the
//! calls (`arbitrary`'s `Unstructured` reads them); where they run out, a
//! generator seeded with the whole input goes on choosing, so that a short
//! input makes whole calls. Every other call, more or less, has nothing
//! wrong with it. The rest of the input is the blocks or the pixels,
//! repeated to fill them, each copy a little changed.

#![no_main]

#[path = "../../fuzz_targets/held.rs"]
mod held;

use std::alloc::{Layout, alloc, dealloc};
use std::borrow::Cow;
use std::ptr::{self, NonNull, null_mut};
use std::slice;

use libfuzzer_sys::arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use pnblock::bc6h;
#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{Encoder, Mode, Report, Settings};
use pnblock::rgtc::{self, Channel};
use pnblock::s3tc;
use pnblock::{Decoder, Effort, Format, Metric, PixelFormat, Pixels, PixelsMut, Profile, Transfer};
#[expect(
    clippy::wildcard_imports,
    reason = "the crate's root is the C header's one namespace, and the target calls all of it"
)]
use pnblock_capi::*;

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

const PROFILES: [Profile; 5] = [
    Profile::Exact,
    Profile::Intel,
    Profile::Amd,
    Profile::Nvidia,
    Profile::Apple,
];

/// Whether the library has RDO, and does not refuse to encode with it.
const RDO: bool = cfg!(feature = "unstable-rdo");

/// The most bytes of blocks or of pixels a call is given: an image that
/// takes more is given too few, and refused.
const MOST: usize = 1 << 18;

fuzz_target!(|data: &[u8]| {
    held::hold(data);
    let Some((&count, rest)) = data.split_first() else {
        return;
    };
    let (choices, content) = rest.split_at(rest.len().min(2 * usize::from(count)));
    let mut choices = Choices::new(choices, data);
    let mut scratch = Scratch(null_mut());
    let mut pool = Pool(null_mut());
    for _ in 0..=choices.up_to(3) {
        choices.sound = choices.seldom(2);
        match choices.up_to(15) {
            0..=2 => decode(&mut choices, content),
            3..=5 => encode(&mut choices, content, &mut scratch, &mut pool),
            6 => merge(&mut choices),
            7 => ask(&mut choices),
            8 | 9 => encode_any(&mut choices, content, &mut pool),
            10 | 11 => encode_rgtc(&mut choices, content, &mut pool),
            12 | 13 => encode_s3tc(&mut choices, content, &mut pool),
            _ => encode_bc6h(&mut choices, content, &mut pool),
        }
    }
});

/// What the input chooses.
struct Choices<'a> {
    input: Unstructured<'a>,
    /// What goes on choosing once the input runs out.
    beyond: u64,
    /// Nothing may be wrong with the call being made.
    sound: bool,
}

impl<'a> Choices<'a> {
    fn new(input: &'a [u8], seed: &[u8]) -> Self {
        let seed = seed.iter().fold(0xCBF2_9CE4_8422_2325, |hash: u64, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3)
        });
        Self {
            input: Unstructured::new(input),
            beyond: seed | 1,
            sound: false,
        }
    }

    /// Any number at all.
    fn any(&mut self) -> u64 {
        if self.input.len() >= 8 {
            return self.input.arbitrary().expect("eight bytes");
        }
        self.beyond ^= self.beyond << 13;
        self.beyond ^= self.beyond >> 7;
        self.beyond ^= self.beyond << 17;
        self.beyond.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number from 0 to `most`.
    fn up_to(&mut self, most: usize) -> usize {
        if self.input.is_empty() {
            return ((self.any() >> 32) as usize) % (most + 1);
        }
        self.input.int_in_range(0..=most).expect("a byte at least")
    }

    /// Yes, one time in `n`.
    fn seldom(&mut self, n: usize) -> bool {
        self.up_to(n - 1) == n - 1
    }

    /// Yes, one time in `n`, where something may be wrong with the call.
    fn fault(&mut self, n: usize) -> bool {
        !self.sound && self.seldom(n)
    }

    /// One of the numbers from `first` to `last`, or any as a fault.
    fn value(&mut self, first: u32, last: u32) -> u32 {
        if self.fault(16) {
            self.any() as u32
        } else {
            first + self.up_to((last - first) as usize) as u32
        }
    }

    /// The RDO a call asks for: none or either there is; or, of a library
    /// built without it, none, and either as a fault.
    fn rdo(&mut self) -> u32 {
        match self.value(0, 2) {
            1 | 2 if !RDO && !self.fault(8) => 0,
            rdo => rdo,
        }
    }

    /// A reserved field: 0, or any number as a fault.
    fn reserved(&mut self) -> u32 {
        if self.fault(24) { self.any() as u32 } else { 0 }
    }

    /// An image's width or height: 1 to `most`, now and then 0, or any as a
    /// fault.
    fn side(&mut self, most: usize) -> u32 {
        if self.fault(16) {
            self.any() as u32
        } else if self.seldom(24) {
            0
        } else {
            1 + self.up_to(most - 1) as u32
        }
    }

    /// A struct's stride, for rows of `row` bytes: 0, for rows packed
    /// together, or a row or more; less or any as a fault.
    fn stride(&mut self, row: usize) -> usize {
        if self.fault(8) {
            return match self.up_to(1) {
                0 => row.saturating_sub(1 + self.up_to(8)),
                _ => self.any() as usize,
            };
        }
        match self.up_to(1) {
            0 => 0,
            _ => row.saturating_add(self.up_to(9)),
        }
    }

    /// How long to make a buffer that takes `needed` bytes: as long, or
    /// longer or shorter as a fault.
    fn len(&mut self, needed: Option<usize>) -> usize {
        let needed = needed.filter(|&n| n <= MOST).unwrap_or(64);
        if !self.fault(8) {
            return needed;
        }
        match self.up_to(1) {
            0 => needed + 1 + self.up_to(16),
            _ => needed.saturating_sub(1 + self.up_to(16)),
        }
    }
}

/// `len` bytes of `content`, repeated, each copy with a little added.
fn fill(content: &[u8], len: usize) -> Vec<u8> {
    let step = content.len().max(1);
    let byte = |i: usize| content.get(i % step).copied().unwrap_or(i as u8);
    (0..len)
        .map(|i| byte(i).wrapping_add((7 * (i / step)) as u8))
        .collect()
}

/// What `len` bytes the library may write hold before it does: no two
/// neighbours the same, so that bytes moved are told from bytes left.
fn stale(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 167 + i / 256 + 13) as u8).collect()
}

/// What is wrong with a call, as the statuses that say so: each is enough
/// for the call to fail.
#[derive(Debug, Default)]
struct Faults(Vec<pnblock_status>);

impl Faults {
    fn when(&mut self, fault: bool, status: pnblock_status) {
        if fault {
            self.0.push(status);
        }
    }

    /// Adds what is wrong with an image's sizes: its blocks' bytes, its
    /// stride, and its pixels' bytes. An image with no pixels needs the
    /// first alone to be right.
    fn sizes(
        &mut self,
        (width, height): (u32, u32),
        (format, blocks): (Format, usize),
        (pixels, stride, size): (PixelFormat, usize, usize),
    ) {
        let expected = format.blocks_len(width, height);
        self.when(expected.is_none(), PNBLOCK_TOO_LARGE);
        self.when(
            expected.is_some_and(|len| len != blocks),
            PNBLOCK_BAD_BLOCKS_SIZE,
        );
        if width == 0 || height == 0 {
            return;
        }
        let len = pixels.len(width, height, stride);
        self.when(stride < row_bytes(pixels, width), PNBLOCK_BAD_STRIDE);
        self.when(len.is_none(), PNBLOCK_TOO_LARGE);
        self.when(len.is_some_and(|len| len > size), PNBLOCK_BAD_PIXELS_SIZE);
    }

    /// Whether a call succeeded, where `status` is one these faults allow.
    fn settle(&self, status: pnblock_status, call: &str) -> bool {
        // SAFETY: a static string ending in NUL.
        let message = unsafe { std::ffi::CStr::from_ptr(pnblock_status_message(status)) };
        if self.0.is_empty() {
            assert_eq!(status, PNBLOCK_OK, "{call}, nothing wrong: {message:?}");
            return true;
        }
        assert!(
            self.0.contains(&status),
            "{call}: {status}, {message:?}, of {self:?}"
        );
        false
    }
}

/// The bytes of a row: every width has some on a 64-bit target.
fn row_bytes(pixels: PixelFormat, width: u32) -> usize {
    pixels.row_bytes(width).expect("a row's bytes")
}

/// Memory of the caller's, freed with this.
struct Memory {
    start: NonNull<u8>,
    layout: Layout,
    /// What it held at first.
    before: Vec<u8>,
}

impl Memory {
    /// Memory of as many bytes as `bytes`, which it holds, aligned for every
    /// struct of the API.
    fn holding(bytes: Vec<u8>) -> Self {
        let layout = Layout::from_size_align(bytes.len(), 8).expect("a layout");
        let start = if bytes.is_empty() {
            // Not NULL, and not to be read or written.
            NonNull::dangling()
        } else {
            // SAFETY: `layout` is of some bytes.
            let start = NonNull::new(unsafe { alloc(layout) }).expect("memory");
            // SAFETY: as many bytes were allocated, apart from these.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), start.as_ptr(), bytes.len()) };
            start
        };
        Self {
            start,
            layout,
            before: bytes,
        }
    }

    /// What it holds now.
    fn bytes(&self) -> &[u8] {
        // SAFETY: allocated with this size and filled, and no call writes it
        // while the slice lives; or no bytes.
        unsafe { slice::from_raw_parts(self.start.as_ptr(), self.layout.size()) }
    }

    /// The pointer `offset` bytes in.
    fn at(&self, offset: usize) -> *mut u8 {
        assert!(offset <= self.layout.size());
        // SAFETY: inside the allocation, or at its end.
        unsafe { self.start.as_ptr().add(offset) }
    }

    fn untouched(&self) -> bool {
        self.bytes() == self.before
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: allocated by `holding` with this layout.
            unsafe { dealloc(self.start.as_ptr(), self.layout) };
        }
    }
}

/// A struct of the API's.
trait Struct: Copy {
    /// Its size in the first ABI that had it, the least `struct_size` the
    /// library takes.
    const FIRST: usize;
}

macro_rules! structs {
    ($($t:ty => $first:literal),* $(,)?) => {
        $(impl Struct for $t {
            const FIRST: usize = $first;
        })*
    };
}

structs!(
    pnblock_pixels => 48,
    pnblock_pixels_mut => 48,
    pnblock_decode_params => 16,
    pnblock_format_info => 32,
    pnblock_bc7_settings => 40,
    pnblock_bc7_encode_params => 40,
    pnblock_bc7_report => 144,
    pnblock_encode_params => 24,
    pnblock_rgtc_settings => 24,
    pnblock_rgtc_report => 64,
    pnblock_bc6h_settings => 16,
    pnblock_bc6h_report => 48,
    pnblock_s3tc_settings => 48,
    pnblock_s3tc_report => 104,
);

/// A struct as a call is handed it.
struct Given {
    memory: Memory,
    /// Where in the memory it starts.
    offset: usize,
    null: bool,
    /// It is misaligned, or its `struct_size` is none the library takes.
    wrong: bool,
    /// It has a byte past the fields this library knows that is not zero.
    extra: bool,
    /// It is of the first ABI that had it, without the fields added since.
    earlier: bool,
}

impl Given {
    /// `value`, whose `struct_size` is its size, or now and then a struct a
    /// call may have to refuse.
    fn new<T: Struct>(value: &T, choices: &mut Choices<'_>) -> Self {
        let known = size_of::<T>();
        // SAFETY: the API's structs have no padding, as its tests check.
        let bytes = unsafe { slice::from_raw_parts(ptr::from_ref(value).cast::<u8>(), known) };
        let mut given = Self {
            memory: Memory::holding(Vec::new()),
            offset: 0,
            null: false,
            wrong: false,
            extra: false,
            earlier: false,
        };
        let mut bytes = bytes.to_vec();
        let fault = choices.fault(8);
        match choices.up_to(2) {
            0 if fault => given.null = true,
            // Of no header: nothing past its `struct_size` may be read.
            1 if fault => {
                let sizes = [0, 8, T::FIRST - 8, known + 4, 4104, 1 << 63, usize::MAX];
                let size = sizes[choices.up_to(sizes.len() - 1)];
                bytes.truncate(8);
                bytes.copy_from_slice(&size.to_ne_bytes());
                given.wrong = true;
            }
            _ if fault => {
                given.offset = 1 + choices.up_to(6);
                bytes.splice(..0, stale(given.offset));
                given.wrong = true;
            }
            // Of a later header.
            0 if choices.seldom(4) => {
                let words = [1, 2, 9, (4096 - known) / 8][choices.up_to(3)];
                let size = known + 8 * words;
                bytes.resize(size, 0);
                bytes[..8].copy_from_slice(&size.to_ne_bytes());
                given.extra = choices.fault(2);
                if given.extra {
                    bytes[known + choices.up_to(8 * words - 1)] = 1 + choices.up_to(254) as u8;
                }
            }
            // Of an earlier header: nothing past its `struct_size` may be
            // read.
            1 if T::FIRST < known && choices.seldom(4) => {
                bytes.truncate(T::FIRST);
                bytes[..8].copy_from_slice(&T::FIRST.to_ne_bytes());
                given.earlier = true;
            }
            _ => {}
        }
        given.memory = Memory::holding(bytes);
        given
    }

    /// The same for a struct that a call takes NULL in place of, for the
    /// defaults or for none.
    fn optional<T: Struct>(value: &T, choices: &mut Choices<'_>) -> Self {
        let mut given = Self::new(value, choices);
        given.null |= choices.seldom(4);
        given
    }

    fn ptr<T>(&self) -> *mut T {
        if self.null {
            null_mut()
        } else {
            self.memory.at(self.offset).cast()
        }
    }

    /// Whether a call that only writes it must refuse it.
    fn unwritable(&self) -> bool {
        self.null || self.wrong
    }

    /// Whether a call that reads it must refuse it.
    fn unreadable(&self) -> bool {
        self.null || self.unreadable_unless_null()
    }

    /// Whether a call that takes NULL for the defaults must refuse it.
    fn unreadable_unless_null(&self) -> bool {
        !self.null && (self.wrong || self.extra)
    }

    /// What a call wrote to it: its `struct_size` stays, what is past the
    /// fields the library knows is zero, and so here is what an earlier header
    /// lacks.
    fn written<T: Copy>(&self) -> T {
        assert!(!self.unwritable());
        let bytes = self.memory.bytes();
        assert_eq!(bytes[..8], self.memory.before[..8], "the struct_size");
        let known = bytes.len().min(size_of::<T>());
        let past = &bytes[known..];
        assert!(past.iter().all(|&b| b == 0), "past the known fields");
        let mut value = std::mem::MaybeUninit::<T>::zeroed();
        // SAFETY: `known` bytes are readable in one and writable in the other,
        // which are apart; and they are a `T`'s, which the library wrote from a
        // `T` of its own, of numbers alone, that may be zero.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), value.as_mut_ptr().cast::<u8>(), known);
            value.assume_init()
        }
    }
}

/// A buffer as a call is told of it.
#[derive(Clone, Copy)]
struct Told {
    ptr: *mut u8,
    size: usize,
}

impl Told {
    /// `size` bytes at `ptr`; or at NULL, or more than any buffer holds, as a
    /// fault.
    fn new(ptr: *mut u8, size: usize, choices: &mut Choices<'_>) -> Self {
        if !choices.fault(16) {
            return Self { ptr, size };
        }
        match choices.up_to(1) {
            0 => Self {
                ptr: null_mut(),
                size,
            },
            _ => Self {
                ptr,
                size: usize::MAX - (choices.any() >> 1) as usize,
            },
        }
    }

    fn wrong(&self) -> bool {
        self.size != 0 && (self.ptr.is_null() || self.size > isize::MAX as usize)
    }
}

/// A buffer a call reads and one it writes: each in memory of its own, or
/// now and then the second starting in the first, or straight after it.
struct Buffers {
    memory: [Memory; 2],
    read: Told,
    write: Told,
    /// Which memory the second is in, and where.
    place: (usize, usize),
    /// Whether the two share a byte.
    shared: bool,
}

impl Buffers {
    fn new(read: Vec<u8>, write: usize, choices: &mut Choices<'_>) -> Self {
        let len = read.len();
        let (memory, place, shared) = if choices.seldom(16) {
            let most = if choices.sound { 0 } else { 16 };
            let both = choices.up_to(len.min(write).min(most));
            let mut bytes = read;
            bytes.extend(stale(write - both));
            let memory = [Memory::holding(bytes), Memory::holding(Vec::new())];
            (memory, (0, len - both), both != 0)
        } else {
            let memory = [Memory::holding(read), Memory::holding(stale(write))];
            (memory, (1, 0), false)
        };
        let (from, to) = (memory[0].at(0), memory[place.0].at(place.1));
        Self {
            read: Told::new(from, len, choices),
            write: Told::new(to, write, choices),
            memory,
            place,
            shared,
        }
    }

    fn faults(&self, faults: &mut Faults) {
        let wrong = self.read.wrong() || self.write.wrong() || self.shared;
        faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
    }

    /// What the second held at first, of `len` bytes.
    fn stale(&self, len: usize) -> Vec<u8> {
        self.memory[self.place.0].before[self.place.1..][..len].to_vec()
    }

    /// Holds the second to `want`, where the call succeeded, and all else to
    /// what it was.
    fn check(&self, want: Option<&[u8]>, call: &str) {
        for (i, memory) in self.memory.iter().enumerate() {
            let mut expected = memory.before.clone();
            if let Some(want) = want
                && i == self.place.0
            {
                assert_eq!(want.len(), self.write.size);
                expected[self.place.1..][..want.len()].copy_from_slice(want);
            }
            let wrong = memory
                .bytes()
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b);
            assert_eq!(wrong, None, "{call}: the first wrong byte of buffer {i}");
        }
    }
}

/// Which of `all` has `value` in C.
fn named<T: Copy>(all: &[T], value: u32) -> Option<T> {
    all.get(usize::try_from(value).ok()?.checked_sub(1)?)
        .copied()
}

/// A `pnblock_pixel_format`, most often one of `usual`.
fn pixel_value(usual: &[PixelFormat], choices: &mut Choices<'_>) -> u32 {
    if usual.is_empty() || choices.fault(8) {
        return choices.value(1, 11);
    }
    let format = usual[choices.up_to(usual.len() - 1)];
    let at = PIXELS.iter().position(|&p| p == format);
    at.expect("a format of the API") as u32 + 1
}

fn decode(choices: &mut Choices<'_>, content: &[u8]) {
    let format_value = choices.value(1, 11);
    let format = named(&FORMATS, format_value);
    let usual = format.map_or(&[][..], Format::pixel_formats);
    let pixel_value = pixel_value(usual, choices);
    let pixels = named(&PIXELS, pixel_value);
    // What sizes the buffers where the call names no format.
    let (as_format, as_pixels) = (
        format.unwrap_or(Format::Bc7),
        pixels.unwrap_or(PixelFormat::Rgba8),
    );
    let (width, height) = (choices.side(40), choices.side(40));
    let row = row_bytes(as_pixels, width);
    let given_stride = choices.stride(row);
    let stride = if given_stride == 0 { row } else { given_stride };
    let size = choices.len(as_pixels.len(width, height, stride));
    let blocks = fill(content, choices.len(as_format.blocks_len(width, height)));
    let buffers = Buffers::new(blocks.clone(), size, choices);
    let reserved = choices.reserved();
    let out = pnblock_pixels_mut {
        struct_size: size_of::<pnblock_pixels_mut>(),
        data: buffers.write.ptr,
        size: buffers.write.size,
        stride: given_stride,
        width,
        height,
        format: pixel_value,
        reserved,
    };
    let params = pnblock_decode_params {
        struct_size: size_of::<pnblock_decode_params>(),
        profile: choices.value(0, 4),
        flags: choices.value(0, 1),
    };
    let out = Given::new(&out, choices);
    let params_given = Given::optional(&params, choices);
    let (profile, flags) = if params_given.null {
        (0, 0)
    } else {
        (params.profile, params.flags)
    };
    let profile = PROFILES.get(profile as usize).copied();

    let mut faults = Faults::default();
    buffers.faults(&mut faults);
    let wrong = out.unreadable()
        || params_given.unreadable_unless_null()
        || reserved != 0
        || flags > PNBLOCK_FLIP_ROWS
        || profile.is_none()
        || format.is_none()
        || pixels.is_none();
    faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
    if let (Some(format), Some(pixels)) = (format, pixels) {
        faults.when(!format.decodes_to(pixels), PNBLOCK_BAD_PIXEL_FORMAT);
        faults.sizes(
            (width, height),
            (format, buffers.read.size),
            (pixels, stride, buffers.write.size),
        );
    }

    // SAFETY: each struct is memory of its `struct_size`, or has one the
    // call refuses; each buffer is as long as it says, or is refused.
    let status = unsafe {
        pnblock_decode(
            format_value,
            buffers.read.ptr,
            buffers.read.size,
            out.ptr(),
            params_given.ptr(),
        )
    };
    let want = faults.settle(status, "decode").then(|| {
        let mut want = buffers.stale(size);
        let decoder = Decoder::new().with_profile(profile.expect("a profile"));
        let to = PixelsMut::new(&mut want, width, height, stride, as_pixels);
        let done = decoder.decode(as_format, &blocks, to);
        done.expect("what the C API decodes");
        if flags == PNBLOCK_FLIP_ROWS && row != 0 {
            for top in 0..height as usize / 2 {
                let bottom = height as usize - 1 - top;
                for x in 0..row {
                    want.swap(top * stride + x, bottom * stride + x);
                }
            }
        }
        want
    });
    buffers.check(want.as_deref(), "decode");
    assert!(out.memory.untouched() && params_given.memory.untouched());
}

/// A run's scratch, made when a call first takes it, and freed with the run.
struct Scratch(*mut pnblock_bc7_scratch);

impl Drop for Scratch {
    fn drop(&mut self) {
        // SAFETY: NULL, or from `pnblock_bc7_scratch_new` and freed once.
        unsafe { pnblock_bc7_scratch_free(self.0) };
    }
}

/// A run's pool, made when a call first takes it, and freed with the run.
struct Pool(*mut pnblock_pool);

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: NULL, or from `pnblock_pool_new` and freed once.
        unsafe { pnblock_pool_free(self.0) };
    }
}

impl Pool {
    /// What a struct names as its pool: none, or now and then the run's; or
    /// one misaligned, never to be read, where `misaligned`.
    fn named(&mut self, misaligned: bool, choices: &mut Choices<'_>) -> *const pnblock_pool {
        match choices.up_to(2) {
            _ if misaligned => ptr::without_provenance(3),
            0 | 1 => ptr::null(),
            _ => {
                if self.0.is_null() {
                    self.0 = pnblock_pool_new(2);
                    assert!(!self.0.is_null());
                }
                self.0.cast_const()
            }
        }
    }
}

/// The effort a `pnblock_effort` names, 0 the default.
fn effort(value: u32) -> Option<Effort> {
    match value {
        1 => Some(Effort::Fastest),
        2 => Some(Effort::Faster),
        3 => Some(Effort::Fast),
        0 | 4 => Some(Effort::Default),
        _ => None,
    }
}

/// The metric a `pnblock_metric` names, by `weights` where it takes them.
fn metric(value: u32, weights: [u16; 4]) -> Option<Metric> {
    match value {
        0 => Some(Metric::Uniform),
        1 => Some(Metric::Perceptual),
        // Weights that count nothing are refused.
        2 if weights != [0; 4] => Some(Metric::Weights(weights)),
        _ => None,
    }
}

/// The settings a struct asks for: none where a field asks for what the API
/// does not have. Of a library built without RDO, those without it.
fn settings(from: &pnblock_bc7_settings) -> Option<Settings> {
    if from.flags > 15 {
        return None;
    }
    let flag = |flag: u32| from.flags & flag != 0;
    let mut settings = Settings::new(effort(from.effort)?)
        .with_metric(metric(from.metric, from.weights)?)
        .with_clear_color_ignored(flag(PNBLOCK_BC7_IGNORE_CLEAR_COLOR))
        .with_alpha_counts(flag(PNBLOCK_BC7_ALPHA_COUNTS))
        .with_exact_extremes(flag(PNBLOCK_BC7_EXACT_EXTREMES));
    settings = match from.rdo {
        0 => settings,
        #[cfg(feature = "unstable-rdo")]
        1 => settings.with_rdo(Rdo::Standard),
        #[cfg(feature = "unstable-rdo")]
        2 => settings.with_rdo(Rdo::NormalMap),
        #[cfg(not(feature = "unstable-rdo"))]
        1 | 2 => settings,
        _ => return None,
    };
    if from.escalation != 0 {
        settings = settings.with_escalation(effort(from.escalation)?);
    }
    if flag(PNBLOCK_BC7_THRESHOLD) {
        settings = settings.with_threshold(u8::try_from(from.threshold).ok()?);
    }
    Some(settings)
}

/// A report that is none an encode makes, to tell one written.
const STALE: pnblock_bc7_report = pnblock_bc7_report {
    struct_size: size_of::<pnblock_bc7_report>(),
    error: 0x11 << 56,
    worst: 0x22 << 56,
    psnr: -1.0,
    pixels: 0x33 << 56,
    modes: [0x44 << 56; 8],
    over: 0x55 << 56,
    alpha_clear: 0x66 << 56,
    alpha_opaque: 0x77 << 56,
    alpha_partial: 0x88 << 56,
    rewritten: 0x99 << 56,
    counted: 0xAA << 24,
    reserved: 0xBB << 24,
};

/// A report a program might hold, its counts the input's: now and then of no
/// blocks.
fn some_report(choices: &mut Choices<'_>) -> pnblock_bc7_report {
    let empty = choices.seldom(3);
    let mut count = || match choices.up_to(3) {
        0 => 0,
        1 => u64::MAX - choices.up_to(2) as u64,
        _ => choices.up_to(1000) as u64,
    };
    pnblock_bc7_report {
        struct_size: size_of::<pnblock_bc7_report>(),
        error: count(),
        worst: count(),
        psnr: f64::from((count() % 100) as u8),
        pixels: count(),
        modes: std::array::from_fn(|_| if empty { 0 } else { count() }),
        over: count(),
        alpha_clear: count(),
        alpha_opaque: count(),
        alpha_partial: count(),
        rewritten: count(),
        counted: choices.value(0, 7),
        reserved: 0,
    }
}

/// The blocks a report counts as chosen again for their size: none of a
/// library built without RDO, whose reports have no such count.
fn rewritten(report: &Report) -> Option<u64> {
    #[cfg(feature = "unstable-rdo")]
    return report.rewritten();
    #[cfg(not(feature = "unstable-rdo"))]
    {
        let _ = report;
        None
    }
}

/// Holds a report to the Rust API's, but for the PSNR where it is one of an
/// `earlier` header, which had none.
fn same(got: &pnblock_bc7_report, want: &Report, earlier: bool) {
    let sums = (got.error, got.worst, got.pixels, got.reserved);
    assert_eq!(sums, (want.error(), want.worst(), want.pixels(), 0));
    let psnr = if earlier { 0.0 } else { want.psnr() };
    assert_eq!(got.psnr.to_bits(), psnr.to_bits());
    for (m, &blocks) in (0..).zip(&got.modes) {
        let mode = Mode::new(m).expect("one of eight modes");
        assert_eq!(blocks, want.blocks_of(mode), "mode {m}");
    }
    // A count that was not made is 0.
    let (over, alpha, rewritten) = (want.over(), want.alpha(), rewritten(want));
    let mask = [
        (over.is_some(), PNBLOCK_COUNTED_OVER),
        (alpha.is_some(), PNBLOCK_COUNTED_ALPHA),
        (rewritten.is_some(), PNBLOCK_COUNTED_REWRITTEN),
    ];
    let mask = mask.iter().map(|&(made, flag)| if made { flag } else { 0 });
    assert_eq!(got.counted, mask.sum::<u32>(), "which counts were made");
    assert_eq!(got.over, over.unwrap_or(0));
    assert_eq!(got.rewritten, rewritten.unwrap_or(0));
    let counts = (got.alpha_clear, got.alpha_opaque, got.alpha_partial);
    let alpha = alpha.map_or((0, 0, 0), |a| (a.clear(), a.opaque(), a.partial()));
    assert_eq!(counts, alpha);
}

/// The image in `data` of `height` rows, each of `row` bytes and `stride`
/// apart, and its stride: with the rows from the last to the first, packed
/// together, where `flip`.
fn upright(
    data: &[u8],
    (height, row, stride): (u32, usize, usize),
    flip: bool,
) -> (Cow<'_, [u8]>, usize) {
    if !flip {
        return (Cow::Borrowed(data), stride);
    }
    let rows = (0..height as usize).rev();
    let flipped = rows.flat_map(|y| &data[y * stride..][..row]).copied();
    (Cow::Owned(flipped.collect()), row)
}

fn encode(choices: &mut Choices<'_>, content: &[u8], scratch: &mut Scratch, pool: &mut Pool) {
    const READ: [PixelFormat; 3] = [PixelFormat::Rgba8, PixelFormat::Bgra8, PixelFormat::Rgb8];
    let asked = pnblock_bc7_settings {
        struct_size: size_of::<pnblock_bc7_settings>(),
        effort: choices.value(0, 4),
        metric: choices.value(0, 2),
        weights: std::array::from_fn(|_| choices.any() as u16),
        rdo: choices.rdo(),
        escalation: choices.value(0, 4),
        threshold: choices.value(0, 255),
        flags: choices.value(0, 15),
    };
    let pixel_value = pixel_value(&READ, choices);
    let pixels = named(&PIXELS, pixel_value);
    let as_pixels = pixels.unwrap_or(PixelFormat::Rgba8);
    // Blocks enough for a row of them above, and rows enough for two of the
    // bands that a flipped encode copies: more takes a fuzz build long.
    let (width, height) = (choices.side(12), choices.side(20));
    let row = row_bytes(as_pixels, width);
    let given_stride = choices.stride(row);
    let stride = if given_stride == 0 { row } else { given_stride };
    let expected = Format::Bc7.blocks_len(width, height);
    let blocks = choices.len(expected.filter(|&len| len <= 64 * 16));
    let data = fill(content, choices.len(as_pixels.len(width, height, stride)));
    let buffers = Buffers::new(data.clone(), blocks, choices);
    let reserved = choices.reserved();
    let image = pnblock_pixels {
        struct_size: size_of::<pnblock_pixels>(),
        data: buffers.read.ptr,
        size: buffers.read.size,
        stride: given_stride,
        width,
        height,
        format: pixel_value,
        reserved,
    };

    let across = width.div_ceil(4) as usize * 16;
    // None, any bytes, or the blocks of the image's own first rows, which
    // the pass for size may well take again.
    let above_bytes = match choices.up_to(3) {
        0 | 1 => Vec::new(),
        2 => fill(content, choices.len(Some(across))),
        _ => {
            let mut above = vec![0; across.min(MOST)];
            let first = Pixels::new(&data, width, 4, stride, as_pixels);
            let quickest = Encoder::new(Settings::new(Effort::Fastest));
            match quickest.encode(first, &mut above) {
                Ok(_) => above,
                // An image of fewer rows, or sizes that do not agree.
                Err(_) => fill(content, above.len()),
            }
        }
    };
    let above_memory = Memory::holding(above_bytes.clone());
    // Now and then the blocks' own first bytes, which the call must refuse.
    let above_shared = choices.fault(24) && !buffers.write.wrong() && blocks != 0;
    let above = if above_shared {
        Told {
            ptr: buffers.write.ptr,
            size: across.clamp(1, blocks),
        }
    } else {
        Told::new(above_memory.at(0), above_bytes.len(), choices)
    };
    let misaligned = choices.fault(24);
    let scratch = match choices.up_to(1) {
        // Never to be read.
        _ if misaligned => ptr::without_provenance_mut(3),
        0 => null_mut(),
        _ => {
            if scratch.0.is_null() {
                scratch.0 = pnblock_bc7_scratch_new();
                assert!(!scratch.0.is_null());
            }
            scratch.0
        }
    };
    // A fault unless the struct is an earlier header's, without a pool.
    let pool_misaligned = choices.fault(24);
    let pool = pool.named(pool_misaligned, choices);
    let params = pnblock_bc7_encode_params {
        struct_size: size_of::<pnblock_bc7_encode_params>(),
        scratch,
        above: above.ptr,
        above_size: above.size,
        flags: choices.value(0, 1),
        reserved: choices.reserved(),
        pool,
    };

    let settings_given = Given::optional(&asked, choices);
    let image = Given::new(&image, choices);
    let params_given = Given::optional(&params, choices);
    let report = Given::optional(&STALE, choices);

    let settings = if settings_given.null {
        Some(Settings::default())
    } else {
        settings(&asked)
    };
    let mut faults = Faults::default();
    buffers.faults(&mut faults);
    let wrong = settings_given.unreadable_unless_null()
        || settings.is_none()
        || image.unreadable()
        || reserved != 0
        || pixels.is_none()
        || params_given.unreadable_unless_null()
        || (!report.null && report.wrong);
    faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
    let rdo = !settings_given.null && matches!(asked.rdo, 1 | 2);
    faults.when(rdo && !RDO, PNBLOCK_UNSUPPORTED);
    let (flags, above_bytes) = if params_given.null {
        (0, &[][..])
    } else {
        let wrong = misaligned
            || (pool_misaligned && !params_given.earlier)
            || params.flags > PNBLOCK_FLIP_ROWS
            || params.reserved != 0
            || above.wrong()
            || above_shared;
        faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
        faults.when(
            above.size != 0 && above.size != across,
            PNBLOCK_BAD_ABOVE_SIZE,
        );
        (params.flags, &*above_bytes)
    };
    if let Some(pixels) = pixels {
        faults.when(!READ.contains(&pixels), PNBLOCK_BAD_PIXEL_FORMAT);
        faults.sizes(
            (width, height),
            (Format::Bc7, buffers.write.size),
            (pixels, stride, buffers.read.size),
        );
    }

    // SAFETY: as in `decode`; the scratch and the pool are NULL, this run's,
    // or misaligned and refused.
    let status = unsafe {
        pnblock_bc7_encode(
            settings_given.ptr(),
            image.ptr(),
            buffers.write.ptr,
            buffers.write.size,
            params_given.ptr(),
            report.ptr(),
        )
    };
    let want = faults.settle(status, "encode").then(|| {
        let mut want = buffers.stale(blocks);
        let encoder = Encoder::new(settings.expect("settings"));
        let flip = flags == PNBLOCK_FLIP_ROWS && blocks != 0;
        let (from, apart) = upright(&data, (height, row, stride), flip);
        let from = Pixels::new(&from, width, height, apart, as_pixels);
        let job = encoder.job(from, &mut want).below(above_bytes);
        let done = job.encode().expect("what the C API encodes");
        if !report.null {
            same(&report.written(), &done, report.earlier);
        }
        want
    });
    if want.is_none() {
        assert!(report.memory.untouched(), "the report of a refused encode");
    }
    buffers.check(want.as_deref(), "encode");
    let read = [
        &above_memory,
        &settings_given.memory,
        &image.memory,
        &params_given.memory,
    ];
    assert!(read.iter().all(|memory| memory.untouched()));
}

/// What `pnblock_encode`, `pnblock_rgtc_encode`, `pnblock_s3tc_encode` and
/// `pnblock_bc6h_encode` all take: the image and its blocks, and the params.
struct Shared {
    buffers: Buffers,
    /// The image's bytes.
    data: Vec<u8>,
    /// The blocks' bytes.
    blocks: usize,
    image: Given,
    size: (u32, u32),
    /// The image's rows in bytes, and from one to the next.
    row: usize,
    stride: usize,
    /// The pixel format, where the image names one.
    pixels: Option<PixelFormat>,
    params: Given,
    /// Whether the call is to flip rows.
    flip: bool,
    /// Whether something is wrong with the image's struct, or the params,
    /// which `PNBLOCK_INVALID_ARGUMENT` says.
    wrong: bool,
}

impl Shared {
    /// An image of at most `most` pixels, to encode to `format` where the
    /// call names one, and blocks for it.
    fn new(
        format: Option<Format>,
        most: (usize, usize),
        choices: &mut Choices<'_>,
        content: &[u8],
        pool: &mut Pool,
    ) -> Self {
        let as_format = format.unwrap_or(Format::Bc4Unorm);
        let usual: Vec<_> = PIXELS
            .into_iter()
            .filter(|&pixels| as_format.encodes_from(pixels))
            .collect();
        let pixel_value = pixel_value(&usual, choices);
        let pixels = named(&PIXELS, pixel_value);
        let as_pixels = pixels.unwrap_or(PixelFormat::Rgba8);
        let (width, height) = (choices.side(most.0), choices.side(most.1));
        let row = row_bytes(as_pixels, width);
        let given_stride = choices.stride(row);
        let stride = if given_stride == 0 { row } else { given_stride };
        let expected = as_format.blocks_len(width, height);
        // No more than the image asked for takes, as a fuzz build is slow.
        let enough = most.0.div_ceil(4) * most.1.div_ceil(4) * 16;
        let blocks = choices.len(expected.filter(|&len| len <= enough));
        let data = fill(content, choices.len(as_pixels.len(width, height, stride)));
        let buffers = Buffers::new(data.clone(), blocks, choices);
        let reserved = choices.reserved();
        let image = pnblock_pixels {
            struct_size: size_of::<pnblock_pixels>(),
            data: buffers.read.ptr,
            size: buffers.read.size,
            stride: given_stride,
            width,
            height,
            format: pixel_value,
            reserved,
        };
        let image = Given::new(&image, choices);

        let misaligned = choices.fault(24);
        let asked = pnblock_encode_params {
            struct_size: size_of::<pnblock_encode_params>(),
            pool: pool.named(misaligned, choices),
            flags: choices.value(0, 1),
            reserved: choices.reserved(),
        };
        let params = Given::optional(&asked, choices);
        let params_wrong = params.unreadable_unless_null()
            || (!params.null
                && (misaligned || asked.flags > PNBLOCK_FLIP_ROWS || asked.reserved != 0));
        Self {
            wrong: image.unreadable() || reserved != 0 || pixels.is_none() || params_wrong,
            flip: !params.null && asked.flags == PNBLOCK_FLIP_ROWS,
            buffers,
            data,
            blocks,
            image,
            size: (width, height),
            row,
            stride,
            pixels,
            params,
        }
    }

    /// Adds what is wrong with an encode to `format`, which the call does
    /// where `encodes`.
    fn faults(&self, format: Option<Format>, encodes: bool, faults: &mut Faults) {
        self.buffers.faults(faults);
        faults.when(self.wrong || format.is_none(), PNBLOCK_INVALID_ARGUMENT);
        let Some(format) = format else {
            return;
        };
        faults.when(!encodes, PNBLOCK_NO_ENCODER);
        if let Some(pixels) = self.pixels {
            let read = format.encodes_from(pixels);
            faults.when(encodes && !read, PNBLOCK_BAD_PIXEL_FORMAT);
            faults.sizes(
                self.size,
                (format, self.buffers.write.size),
                (pixels, self.stride, self.buffers.read.size),
            );
        }
    }

    /// The blocks of the call that succeeded, by `encode` of the Rust API.
    fn want(&self, encode: impl FnOnce(Pixels<'_>, &mut [u8])) -> Vec<u8> {
        let mut want = self.buffers.stale(self.blocks);
        let (width, height) = self.size;
        let flip = self.flip && self.blocks != 0;
        let (from, apart) = upright(&self.data, (height, self.row, self.stride), flip);
        let pixels = self.pixels.expect("a pixel format");
        encode(Pixels::new(&from, width, height, apart, pixels), &mut want);
        want
    }

    /// Holds the blocks to `want`, where the call succeeded, and all that it
    /// only read to what it was.
    fn check(&self, want: Option<&[u8]>, call: &str) {
        self.buffers.check(want, call);
        assert!(self.image.memory.untouched() && self.params.memory.untouched());
    }
}

/// A call of `pnblock_encode`.
fn encode_any(choices: &mut Choices<'_>, content: &[u8], pool: &mut Pool) {
    let format_value = choices.value(1, 11);
    let format = named(&FORMATS, format_value);
    // As small as in `encode`, where the blocks are BC7's.
    let most = match format {
        Some(Format::Bc7) => (12, 20),
        _ => (80, 20),
    };
    let shared = Shared::new(format, most, choices, content, pool);
    let effort_value = choices.value(0, 4);
    let effort = effort(effort_value);

    let mut faults = Faults::default();
    shared.faults(format, true, &mut faults);
    faults.when(effort.is_none(), PNBLOCK_INVALID_ARGUMENT);
    // SAFETY: as in `encode`.
    let status = unsafe {
        pnblock_encode(
            format_value,
            effort_value,
            shared.image.ptr(),
            shared.buffers.write.ptr,
            shared.buffers.write.size,
            shared.params.ptr(),
        )
    };
    let want = faults.settle(status, "encode any").then(|| {
        shared.want(|pixels, want| {
            let (format, effort) = (format.expect("a format"), effort.expect("an effort"));
            pnblock::encode(format, effort, pixels, want).expect("what the C API encodes");
        })
    });
    shared.check(want.as_deref(), "encode any");
}

/// The settings of `format` that a struct asks for: none where a field asks
/// for what the API does not have, or `format` is not BC4 or BC5.
fn rgtc_settings(from: &pnblock_rgtc_settings, format: Format) -> Option<rgtc::Settings> {
    let channel = match from.channel {
        0 => Channel::Red,
        1 => Channel::Green,
        2 => Channel::Blue,
        3 => Channel::Alpha,
        _ => return None,
    };
    let exact = match from.flags {
        0 => false,
        PNBLOCK_RGTC_EXACT_EXTREMES => true,
        _ => return None,
    };
    let settings = rgtc::Settings::for_format(format, effort(from.effort)?)?;
    Some(settings.with_channel(channel).with_exact_extremes(exact))
}

/// A report that is none an encode makes, to tell one written.
const STALE_RGTC: pnblock_rgtc_report = pnblock_rgtc_report {
    struct_size: size_of::<pnblock_rgtc_report>(),
    error: -1.0,
    worst: -2.0,
    psnr: -3.0,
    pixels: 0x44 << 56,
    blocks: 0x55 << 56,
    blocks_eight: 0x66 << 56,
    blocks_six: 0x77 << 56,
};

/// A call of `pnblock_rgtc_encode`.
fn encode_rgtc(choices: &mut Choices<'_>, content: &[u8], pool: &mut Pool) {
    // BC4 or BC5; or, as a fault, any.
    let format_value = if choices.fault(8) {
        choices.value(1, 11)
    } else {
        choices.value(5, 8)
    };
    let format = named(&FORMATS, format_value);
    let asked = pnblock_rgtc_settings {
        struct_size: size_of::<pnblock_rgtc_settings>(),
        format: format_value,
        effort: choices.value(0, 4),
        channel: choices.value(0, 3),
        flags: choices.value(0, 1),
    };
    // Wide enough for the sixteen blocks that are read at once.
    let shared = Shared::new(format, (80, 20), choices, content, pool);
    let settings_given = Given::new(&asked, choices);
    let report = Given::optional(&STALE_RGTC, choices);
    let encodes = matches!(format_value, 5..=8);
    let settings = format.and_then(|format| rgtc_settings(&asked, format));

    let mut faults = Faults::default();
    shared.faults(format, encodes, &mut faults);
    // With BC4 in place of a format that is not of the two, only another
    // field can be what is wrong.
    let fields_wrong = rgtc_settings(&asked, Format::Bc4Unorm).is_none();
    let wrong = settings_given.unreadable() || fields_wrong || (!report.null && report.wrong);
    faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
    // SAFETY: as in `encode`.
    let status = unsafe {
        pnblock_rgtc_encode(
            settings_given.ptr(),
            shared.image.ptr(),
            shared.buffers.write.ptr,
            shared.buffers.write.size,
            shared.params.ptr(),
            report.ptr(),
        )
    };
    let want = faults.settle(status, "encode BC4 or BC5").then(|| {
        shared.want(|pixels, want| {
            let encoder = rgtc::Encoder::new(settings.expect("settings"));
            let done = encoder.encode(pixels, want);
            let done = done.expect("what the C API encodes");
            if !report.null {
                let got: pnblock_rgtc_report = report.written();
                let errors = [got.error, got.worst, got.psnr];
                assert_eq!(errors, [done.error(), done.worst(), done.psnr()]);
                assert_eq!((got.pixels, got.blocks), (done.pixels(), done.blocks()));
                let modes = [rgtc::Mode::Eight, rgtc::Mode::Six].map(|m| done.blocks_of(m));
                assert_eq!([got.blocks_eight, got.blocks_six], modes);
            }
        })
    });
    if want.is_none() {
        assert!(report.memory.untouched(), "the report of a refused encode");
    }
    shared.check(want.as_deref(), "encode BC4 or BC5");
    assert!(settings_given.memory.untouched());
}

/// The settings of `format` that a struct asks for: none where a field asks
/// for what the API does not have, or `format` is not BC1, BC2 or BC3.
fn s3tc_settings(from: &pnblock_s3tc_settings, format: Format) -> Option<s3tc::Settings> {
    const KNOWN: u32 = PNBLOCK_S3TC_THRESHOLD
        | PNBLOCK_S3TC_ALPHA_CUTOFF
        | PNBLOCK_S3TC_BLACK
        | PNBLOCK_S3TC_EXACT_EXTREMES
        | PNBLOCK_S3TC_IGNORE_CLEAR_COLOR;
    if from.flags & !KNOWN != 0 || from.reserved != 0 {
        return None;
    }
    let flag = |flag: u32| from.flags & flag != 0;
    // BC1 has no alpha for a weight to count.
    let colors = matches!(format, Format::Bc1Rgb | Format::Bc1Rgba);
    if from.metric == 2 && colors && from.weights[..3] == [0; 3] {
        return None;
    }
    let mut settings = s3tc::Settings::for_format(format, effort(from.effort)?)?
        .with_metric(metric(from.metric, from.weights)?)
        .with_black(flag(PNBLOCK_S3TC_BLACK))
        .with_exact_extremes(flag(PNBLOCK_S3TC_EXACT_EXTREMES))
        .with_clear_color_ignored(flag(PNBLOCK_S3TC_IGNORE_CLEAR_COLOR));
    if from.escalation != 0 {
        settings = settings.with_escalation(effort(from.escalation)?);
    }
    if flag(PNBLOCK_S3TC_ALPHA_CUTOFF) {
        settings = settings.with_alpha_cutoff(u8::try_from(from.alpha_cutoff).ok()?);
    }
    if flag(PNBLOCK_S3TC_THRESHOLD) {
        settings = settings.with_threshold(u8::try_from(from.threshold).ok()?);
    }
    Some(settings)
}

/// A report that is none an encode makes, to tell one written.
const STALE_S3TC: pnblock_s3tc_report = pnblock_s3tc_report {
    struct_size: size_of::<pnblock_s3tc_report>(),
    error: 0x11 << 56,
    worst: 0x22 << 56,
    psnr: -3.0,
    pixels: 0x44 << 56,
    transparent: 0x55 << 56,
    blocks: 0x66 << 56,
    blocks_four: 0x77 << 56,
    blocks_three: 0x88 << 56,
    alpha_blocks_eight: 0xCC << 56,
    alpha_blocks_six: 0xDD << 56,
    over: 0x99 << 56,
    counted: 0xAA << 24,
    reserved: 0xBB << 24,
};

/// A call of `pnblock_s3tc_encode`.
fn encode_s3tc(choices: &mut Choices<'_>, content: &[u8], pool: &mut Pool) {
    // BC1, BC2 or BC3; or, as a fault, any.
    let format_value = if choices.fault(8) {
        choices.value(1, 11)
    } else {
        choices.value(1, 4)
    };
    let format = named(&FORMATS, format_value);
    let asked = pnblock_s3tc_settings {
        struct_size: size_of::<pnblock_s3tc_settings>(),
        format: format_value,
        effort: choices.value(0, 4),
        metric: choices.value(0, 2),
        weights: std::array::from_fn(|_| choices.any() as u16),
        alpha_cutoff: choices.value(0, 255),
        escalation: choices.value(0, 4),
        threshold: choices.value(0, 255),
        flags: choices.value(0, 31),
        reserved: choices.reserved(),
    };
    // Wide enough for the sixteen blocks that are fitted at once.
    let shared = Shared::new(format, (80, 20), choices, content, pool);
    let settings_given = Given::new(&asked, choices);
    let report = Given::optional(&STALE_S3TC, choices);
    let encodes = matches!(format_value, 1..=4);
    let settings = format.and_then(|format| s3tc_settings(&asked, format));

    let mut faults = Faults::default();
    shared.faults(format, encodes, &mut faults);
    // With BC1 in place of a format that is not of the family, only another
    // field can be what is wrong.
    let family = format.filter(|_| encodes).unwrap_or(Format::Bc1Rgb);
    let fields_wrong = s3tc_settings(&asked, family).is_none();
    let wrong = settings_given.unreadable() || fields_wrong || (!report.null && report.wrong);
    faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
    // SAFETY: as in `encode`.
    let status = unsafe {
        pnblock_s3tc_encode(
            settings_given.ptr(),
            shared.image.ptr(),
            shared.buffers.write.ptr,
            shared.buffers.write.size,
            shared.params.ptr(),
            report.ptr(),
        )
    };
    let want = faults.settle(status, "encode BC1 to BC3").then(|| {
        shared.want(|pixels, want| {
            let encoder = s3tc::Encoder::new(settings.expect("settings"));
            let done = encoder.encode(pixels, want);
            let done = done.expect("what the C API encodes");
            if !report.null {
                let got: pnblock_s3tc_report = report.written();
                assert_eq!([got.error, got.worst], [done.error(), done.worst()]);
                assert_eq!(got.psnr, done.psnr());
                assert_eq!((got.pixels, got.blocks), (done.pixels(), done.blocks()));
                assert_eq!(got.transparent, done.transparent());
                let modes = [s3tc::Mode::Four, s3tc::Mode::Three].map(|m| done.blocks_of(m));
                assert_eq!([got.blocks_four, got.blocks_three], modes);
                let modes = [rgtc::Mode::Eight, rgtc::Mode::Six].map(|m| done.alpha_blocks_of(m));
                assert_eq!([got.alpha_blocks_eight, got.alpha_blocks_six], modes);
                // A count that was not made is 0.
                let counted = done.over().map_or(0, |_| PNBLOCK_COUNTED_OVER);
                assert_eq!((got.counted, got.reserved), (counted, 0));
                assert_eq!(got.over, done.over().unwrap_or(0));
            }
        })
    });
    if want.is_none() {
        assert!(report.memory.untouched(), "the report of a refused encode");
    }
    shared.check(want.as_deref(), "encode BC1 to BC3");
    assert!(settings_given.memory.untouched());
}

/// A report that is none an encode makes, to tell one written.
const STALE_BC6H: pnblock_bc6h_report = pnblock_bc6h_report {
    struct_size: size_of::<pnblock_bc6h_report>(),
    error: -1.0,
    worst: -2.0,
    psnr: -3.0,
    pixels: 0x44 << 56,
    blocks: 0x55 << 56,
};

/// A call of `pnblock_bc6h_encode`.
fn encode_bc6h(choices: &mut Choices<'_>, content: &[u8], pool: &mut Pool) {
    // BC6H, unsigned or signed; or, as a fault, any.
    let format_value = if choices.fault(8) {
        choices.value(1, 11)
    } else {
        choices.value(9, 10)
    };
    let format = named(&FORMATS, format_value);
    let asked = pnblock_bc6h_settings {
        struct_size: size_of::<pnblock_bc6h_settings>(),
        format: format_value,
        effort: choices.value(0, 4),
    };
    // Wide enough for the sixteen blocks that are fitted at once.
    let shared = Shared::new(format, (80, 20), choices, content, pool);
    let settings_given = Given::new(&asked, choices);
    let report = Given::optional(&STALE_BC6H, choices);
    let encodes = matches!(format_value, 9 | 10);
    let effort = effort(asked.effort);

    let mut faults = Faults::default();
    shared.faults(format, encodes, &mut faults);
    let wrong = settings_given.unreadable() || effort.is_none() || (!report.null && report.wrong);
    faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
    // SAFETY: as in `encode`.
    let status = unsafe {
        pnblock_bc6h_encode(
            settings_given.ptr(),
            shared.image.ptr(),
            shared.buffers.write.ptr,
            shared.buffers.write.size,
            shared.params.ptr(),
            report.ptr(),
        )
    };
    let want = faults.settle(status, "encode BC6H").then(|| {
        shared.want(|pixels, want| {
            let (format, effort) = (format.expect("a format"), effort.expect("an effort"));
            let settings = bc6h::Settings::for_format(format, effort).expect("settings");
            let done = bc6h::Encoder::new(settings).encode(pixels, want);
            let done = done.expect("what the C API encodes");
            if !report.null {
                let got: pnblock_bc6h_report = report.written();
                let errors = [got.error, got.worst, got.psnr];
                assert_eq!(errors, [done.error(), done.worst(), done.psnr()]);
                assert_eq!((got.pixels, got.blocks), (done.pixels(), done.blocks()));
            }
        })
    });
    if want.is_none() {
        assert!(report.memory.untouched(), "the report of a refused encode");
    }
    shared.check(want.as_deref(), "encode BC6H");
    assert!(settings_given.memory.untouched());
}

fn merge(choices: &mut Choices<'_>) {
    let reserved = [choices.reserved(), choices.reserved()];
    let a = pnblock_bc7_report {
        reserved: reserved[0],
        ..some_report(choices)
    };
    let b = pnblock_bc7_report {
        reserved: reserved[1],
        ..some_report(choices)
    };
    let into = Given::new(&a, choices);
    // A report may be added to itself.
    let own = choices.seldom(8);
    let band = Given::new(&b, choices);
    let (from, b, b_wrong, b_earlier) = if own {
        (into.ptr(), a, into.unreadable(), into.earlier)
    } else {
        (band.ptr(), b, band.unreadable(), band.earlier)
    };
    let mut faults = Faults::default();
    let wrong = into.unreadable() || b_wrong || a.reserved != 0 || b.reserved != 0;
    faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
    // SAFETY: each struct is memory of its `struct_size`, or has one the
    // call refuses.
    let status = unsafe { pnblock_bc7_report_merge(into.ptr(), from) };
    if faults.settle(status, "merge") {
        let sum: pnblock_bc7_report = into.written();
        assert_eq!(sum.reserved, 0);
        assert_eq!(sum.error, a.error.saturating_add(b.error));
        assert_eq!(sum.worst, a.worst.max(b.worst));
        assert_eq!(sum.pixels, a.pixels.saturating_add(b.pixels));
        let exact = !into.earlier && a.error == 0 && b.error == 0;
        assert_eq!(sum.psnr == f64::INFINITY, exact, "{} dB", sum.psnr);
        // An error whose report has no PSNR doesn't say what it is of.
        let untold = !into.earlier && b_earlier && b.error != 0;
        assert_eq!(sum.psnr.is_nan(), untold, "{} dB", sum.psnr);
        for (m, &blocks) in sum.modes.iter().enumerate() {
            assert_eq!(blocks, a.modes[m].saturating_add(b.modes[m]));
        }
        let counts = [
            (PNBLOCK_COUNTED_OVER, sum.over, a.over, b.over),
            (
                PNBLOCK_COUNTED_ALPHA,
                sum.alpha_clear,
                a.alpha_clear,
                b.alpha_clear,
            ),
            (
                PNBLOCK_COUNTED_ALPHA,
                sum.alpha_opaque,
                a.alpha_opaque,
                b.alpha_opaque,
            ),
            (
                PNBLOCK_COUNTED_ALPHA,
                sum.alpha_partial,
                a.alpha_partial,
                b.alpha_partial,
            ),
            (
                PNBLOCK_COUNTED_REWRITTEN,
                sum.rewritten,
                a.rewritten,
                b.rewritten,
            ),
        ];
        // A count is in the sum where each side made it or has no blocks, and
        // one of them made it.
        let empty = |report: &pnblock_bc7_report| report.modes == [0; 8];
        for (flag, sum_of, a_of, b_of) in counts {
            let (a_made, b_made) = (a.counted & flag != 0, b.counted & flag != 0);
            let made = (a_made || empty(&a)) && (b_made || empty(&b)) && (a_made || b_made);
            assert_eq!(sum.counted & flag != 0, made, "whether a count was made");
            let want = if made { a_of.saturating_add(b_of) } else { 0 };
            assert_eq!(sum_of, want);
        }
    } else {
        assert!(into.memory.untouched(), "the report of a refused merge");
    }
    assert!(band.memory.untouched());
}

/// A number for a call to write: now and then at NULL, or misaligned.
struct Number {
    memory: Memory,
    ptr: *mut u8,
    wrong: bool,
}

impl Number {
    fn new(choices: &mut Choices<'_>) -> Self {
        let offset = usize::from(choices.fault(16));
        let memory = Memory::holding(stale(8 + offset));
        let null = choices.fault(16);
        let ptr = if null { null_mut() } else { memory.at(offset) };
        Self {
            memory,
            ptr,
            wrong: null || offset != 0,
        }
    }

    /// Holds what a size's call did to the Rust API's `want`.
    fn check(&self, status: pnblock_status, want: Option<usize>, mut faults: Faults) {
        faults.when(self.wrong, PNBLOCK_INVALID_ARGUMENT);
        if faults.settle(status, "a size") {
            let want = want.expect("a size the Rust API gives");
            assert_eq!(self.memory.bytes(), want.to_ne_bytes());
        } else {
            assert!(self.memory.untouched(), "the size of a refused call");
        }
    }
}

/// The calls that tell of formats and sizes.
fn ask(choices: &mut Choices<'_>) {
    let (format_value, pixel_value) = (choices.value(0, 12), choices.value(0, 12));
    let format = named(&FORMATS, format_value);
    let pixels = named(&PIXELS, pixel_value);
    let decodes = format.zip(pixels).is_some_and(|(f, p)| f.decodes_to(p));
    assert_eq!(pnblock_decodes_to(format_value, pixel_value), decodes);
    let encodes = format.zip(pixels).is_some_and(|(f, p)| f.encodes_from(p));
    assert_eq!(pnblock_encodes_from(format_value, pixel_value), encodes);

    let info = pnblock_format_info {
        struct_size: size_of::<pnblock_format_info>(),
        block_bytes: 99,
        block_width: 99,
        block_height: 99,
        channels: 99,
        full_pixel_format: 99,
        has_alpha: true,
        is_signed: true,
        is_float: true,
        reserved: 99,
    };
    let info = Given::new(&info, choices);
    let mut faults = Faults::default();
    let wrong = info.unwritable() || format.is_none();
    faults.when(wrong, PNBLOCK_INVALID_ARGUMENT);
    // SAFETY: as in `merge`.
    let status = unsafe { pnblock_describe_format(format_value, info.ptr()) };
    if faults.settle(status, "describe") {
        let (format, info): (_, pnblock_format_info) = (format.expect("a format"), info.written());
        assert_eq!(info.block_bytes as usize, format.block_bytes());
        assert_eq!((info.block_width, info.block_height), format.block_size());
        assert_eq!(info.channels, u32::from(format.channels()));
        let flags = (info.has_alpha, info.is_signed, info.is_float);
        let want = (format.has_alpha(), format.is_signed(), format.is_float());
        assert_eq!(flags, want);
        let full = named(&PIXELS, info.full_pixel_format);
        assert_eq!(full, Some(format.full_pixel_format()));
        assert_eq!(info.reserved, 0);
    } else {
        assert!(info.memory.untouched(), "what a refused call describes");
    }

    let (width, height) = (choices.side(5000), choices.side(5000));
    let mut faults = Faults::default();
    let want = format.and_then(|f| f.blocks_len(width, height));
    faults.when(format.is_none(), PNBLOCK_INVALID_ARGUMENT);
    faults.when(format.is_some() && want.is_none(), PNBLOCK_TOO_LARGE);
    let size = Number::new(choices);
    // SAFETY: NULL, misaligned and refused, or a `usize`'s bytes.
    let status = unsafe { pnblock_blocks_size(format_value, width, height, size.ptr.cast()) };
    size.check(status, want, faults);

    let mut faults = Faults::default();
    let row = row_bytes(pixels.unwrap_or(PixelFormat::Rgba8), width);
    let given_stride = choices.stride(row);
    let stride = if given_stride == 0 { row } else { given_stride };
    let want = pixels.and_then(|p| p.len(width, height, stride));
    faults.when(pixels.is_none(), PNBLOCK_INVALID_ARGUMENT);
    faults.when(pixels.is_some() && stride < row, PNBLOCK_BAD_STRIDE);
    faults.when(pixels.is_some() && want.is_none(), PNBLOCK_TOO_LARGE);
    let size = Number::new(choices);
    // SAFETY: as above.
    let status =
        unsafe { pnblock_pixels_size(pixel_value, width, height, given_stride, size.ptr.cast()) };
    size.check(status, want, faults);

    let code = choices.value(0, 200);
    for (from, to, rust, back) in [
        (
            pnblock_format_from_vk as unsafe extern "C" fn(u32, *mut u32) -> u32,
            pnblock_format_to_vk as extern "C" fn(u32, u32) -> u32,
            Format::from_vk_format(code),
            Format::to_vk_format as fn(Format, Transfer) -> Option<u32>,
        ),
        (
            pnblock_format_from_dxgi,
            pnblock_format_to_dxgi,
            Format::from_dxgi_format(code),
            Format::to_dxgi_format,
        ),
    ] {
        let transfer = Memory::holding(stale(4));
        // SAFETY: a `u32`'s bytes.
        let got = unsafe { from(code, transfer.at(0).cast()) };
        // SAFETY: NULL is a caller that does not want the transfer.
        assert_eq!(unsafe { from(code, null_mut()) }, got);
        match rust {
            Some((format, of)) => {
                assert_eq!(named(&FORMATS, got), Some(format));
                let want = u32::from(of == Transfer::Srgb);
                assert_eq!(transfer.bytes(), want.to_ne_bytes());
                // Not always `code`: two may name one format.
                assert_eq!(to(got, want), back(format, of).unwrap_or(0));
            }
            None => assert!(got == 0 && transfer.untouched()),
        }
    }
    let four_cc = match format.and_then(Format::to_dds_four_cc) {
        Some(code) if !choices.seldom(4) => u32::from_le_bytes(code),
        _ => choices.any() as u32,
    };
    let rust = Format::from_dds_four_cc(four_cc.to_le_bytes());
    let got = pnblock_format_from_four_cc(four_cc);
    match rust {
        Some(format) => assert_eq!(named(&FORMATS, got), Some(format)),
        None => assert_eq!(got, 0, "a FourCC that names no format"),
    }
}
