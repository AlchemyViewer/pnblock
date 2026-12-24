//! The boundary: the caller's structs read and written by their
//! `struct_size`, slices of its memory, failures as statuses, and panics
//! caught.

use std::ffi::CStr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::{ptr, slice};

use pnblock::Error;

use crate::types::{
    PNBLOCK_BAD_ABOVE_SIZE, PNBLOCK_BAD_BLOCKS_SIZE, PNBLOCK_BAD_PIXEL_FORMAT,
    PNBLOCK_BAD_PIXELS_SIZE, PNBLOCK_BAD_STRIDE, PNBLOCK_INTERNAL, PNBLOCK_INVALID_ARGUMENT,
    PNBLOCK_NO_ENCODER, PNBLOCK_OK, PNBLOCK_TOO_LARGE, PNBLOCK_UNSUPPORTED, pnblock_pixels,
    pnblock_pixels_mut, pnblock_status,
};

/// What a call's body gives: a status other than `PNBLOCK_OK` where it
/// fails.
pub(crate) type Result<T> = std::result::Result<T, pnblock_status>;

/// The status of an error of the library's.
pub(crate) fn status(error: Error) -> pnblock_status {
    match error {
        Error::Blocks { .. } => PNBLOCK_BAD_BLOCKS_SIZE,
        Error::Stride { .. } => PNBLOCK_BAD_STRIDE,
        Error::Pixels { .. } => PNBLOCK_BAD_PIXELS_SIZE,
        Error::Format { .. } | Error::Source { .. } => PNBLOCK_BAD_PIXEL_FORMAT,
        Error::Above { .. } => PNBLOCK_BAD_ABOVE_SIZE,
        Error::NoEncoder { .. } => PNBLOCK_NO_ENCODER,
        Error::TooLarge { .. } => PNBLOCK_TOO_LARGE,
        Error::Weights { .. } => PNBLOCK_INVALID_ARGUMENT,
        // An error this version of the API does not name, or one of a
        // request it never makes.
        _ => PNBLOCK_INTERNAL,
    }
}

/// A static description of `status`.
pub(crate) fn message(status: pnblock_status) -> &'static CStr {
    match status {
        PNBLOCK_OK => c"success",
        PNBLOCK_INVALID_ARGUMENT => {
            c"an argument is NULL, unknown or overlaps another, a struct's size or reserved field is wrong, or no weight is above 0"
        }
        PNBLOCK_BAD_BLOCKS_SIZE => c"the blocks are not the size the image's take",
        PNBLOCK_BAD_STRIDE => c"the stride is shorter than a row of pixels",
        PNBLOCK_BAD_PIXELS_SIZE => c"the pixels' buffer is smaller than the image",
        PNBLOCK_BAD_PIXEL_FORMAT => {
            c"the blocks do not decode to the pixel format, or are not encoded from it"
        }
        PNBLOCK_BAD_ABOVE_SIZE => c"the row above is not one row of the image's blocks",
        PNBLOCK_TOO_LARGE => c"the image is larger than memory can hold",
        PNBLOCK_INTERNAL => c"internal error (please report it)",
        PNBLOCK_UNSUPPORTED => {
            c"the library was built without what the call asks for (RDO needs its unstable-rdo feature)"
        }
        PNBLOCK_NO_ENCODER => c"the function called does not encode to the blocks' format",
        _ => c"unknown status",
    }
}

/// Runs an entry point's body, a panic of which is `PNBLOCK_INTERNAL`.
pub(crate) fn guard(body: impl FnOnce() -> Result<()>) -> pnblock_status {
    // Unwind safe: a body that panics leaves behind only what the caller is
    // told not to use, and a scratch, which the encode replaces.
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => PNBLOCK_OK,
        Ok(Err(status)) => status,
        Err(_) => PNBLOCK_INTERNAL,
    }
}

/// The largest `struct_size` taken: far past any struct a later header
/// could declare, and a bound on what a wrong one makes the library read.
const MAX_STRUCT_SIZE: usize = 4096;

/// A struct that opens with `struct_size`.
pub(crate) trait Versioned: Copy {
    /// The smallest `struct_size` taken: the struct's size in the first ABI
    /// that had it, written out, so that a field added later does not raise
    /// it and refuse the structs of programs built before.
    const MIN_SIZE: usize;
}

/// A versioned struct the caller fills in, read by [`read_in`].
///
/// # Safety
///
/// Every bit pattern of the struct's bytes, all zeros included, is a valid
/// value of it: it holds only numbers and raw pointers.
pub(crate) unsafe trait Plain: Versioned {
    /// Whether the struct's reserved fields, if it has any, are zero.
    fn reserved_zero(&self) -> bool {
        true
    }
}

/// Gives each struct its smallest `struct_size`, and checks what the rest
/// of this module takes for granted of it.
macro_rules! versioned {
    ($($t:ident => $min:literal),* $(,)?) => {
        $(impl $crate::ffi::Versioned for $t {
            const MIN_SIZE: usize = $min;
        }
        const _: () = assert!(
            size_of::<$t>() >= $min
                && $min > 8
                && $min % 8 == 0
                && size_of::<$t>() % 8 == 0
                && align_of::<$t>() == 8
                && std::mem::offset_of!($t, struct_size) == 0
        );)*
    };
}
pub(crate) use versioned;

versioned!(pnblock_pixels => 48, pnblock_pixels_mut => 48);

// SAFETY: integers and a raw pointer.
unsafe impl Plain for pnblock_pixels {
    fn reserved_zero(&self) -> bool {
        self.reserved == 0
    }
}
// SAFETY: integers and a raw pointer.
unsafe impl Plain for pnblock_pixels_mut {
    fn reserved_zero(&self) -> bool {
        self.reserved == 0
    }
}

/// The `struct_size` of the caller's struct at `ptr`, where it is one the
/// library takes.
///
/// # Safety
///
/// `ptr` is NULL, or points to a struct whose `struct_size` is set.
unsafe fn caller_size<T: Versioned>(ptr: *const T) -> Result<usize> {
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(PNBLOCK_INVALID_ARGUMENT);
    }
    // SAFETY: as this function's contract; `struct_size` is the first field
    // of every versioned struct, and `ptr` is aligned for it.
    let size = unsafe { ptr.cast::<usize>().read() };
    if (T::MIN_SIZE..=MAX_STRUCT_SIZE).contains(&size) && size.is_multiple_of(8) {
        Ok(size)
    } else {
        Err(PNBLOCK_INVALID_ARGUMENT)
    }
}

/// Reads the struct the caller filled in at `ptr`: the fields its
/// `struct_size` holds, and zeros for those it does not. Bytes past the
/// fields this library knows must be zero.
///
/// # Safety
///
/// `ptr` is NULL, or points to `struct_size` readable bytes, that field set.
pub(crate) unsafe fn read_in<T: Plain>(ptr: *const T) -> Result<T> {
    // SAFETY: as this function's contract.
    let size = unsafe { caller_size(ptr) }?;
    let known = size.min(size_of::<T>());
    // SAFETY: bytes `known..size` lie inside the caller's struct.
    let unknown = unsafe { slice::from_raw_parts(ptr.cast::<u8>().add(known), size - known) };
    if unknown.iter().any(|&byte| byte != 0) {
        return Err(PNBLOCK_INVALID_ARGUMENT);
    }
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: `known` bytes are readable in the caller's struct and writable
    // in `value`, and the two are apart.
    unsafe { ptr::copy_nonoverlapping(ptr.cast::<u8>(), value.as_mut_ptr().cast::<u8>(), known) };
    // SAFETY: every bit pattern of a `Plain` struct is a value of it.
    let value = unsafe { value.assume_init() };
    if value.reserved_zero() {
        Ok(value)
    } else {
        Err(PNBLOCK_INVALID_ARGUMENT)
    }
}

/// [`read_in`], or none where `ptr` is NULL.
///
/// # Safety
///
/// As [`read_in`].
pub(crate) unsafe fn read_optional<T: Plain>(ptr: *const T) -> Result<Option<T>> {
    if ptr.is_null() {
        Ok(None)
    } else {
        // SAFETY: as this function's contract.
        unsafe { read_in(ptr) }.map(Some)
    }
}

/// A struct of the caller's to fill in, its `struct_size` checked when this
/// is made, so that writing it cannot fail once a call has done its work.
pub(crate) struct Out<T: Versioned> {
    ptr: *mut T,
    size: usize,
}

impl<T: Versioned> Out<T> {
    /// The struct at `ptr`, to write later.
    ///
    /// # Safety
    ///
    /// `ptr` is NULL, or points to `struct_size` writable bytes, that field
    /// set, which stay so until the value returned is written or dropped.
    pub(crate) unsafe fn new(ptr: *mut T) -> Result<Self> {
        // SAFETY: as this function's contract.
        let size = unsafe { caller_size(ptr) }?;
        Ok(Self { ptr, size })
    }

    /// Writes the fields of `value` that the caller's struct has, but for
    /// its `struct_size`, which stays, and zeros into what it has past them.
    pub(crate) fn write(self, value: &T) {
        const HEAD: usize = size_of::<usize>();
        let known = self.size.min(size_of::<T>());
        let (from, to) = ((&raw const *value).cast::<u8>(), self.ptr.cast::<u8>());
        // SAFETY: `self.size` bytes are writable at `to`, as the caller of
        // `new` promised, and `known` are readable in `value`, which is the
        // library's own. `HEAD` is less than either: `MIN_SIZE` is more.
        unsafe {
            ptr::copy_nonoverlapping(from.add(HEAD), to.add(HEAD), known - HEAD);
            ptr::write_bytes(to.add(known), 0, self.size - known);
        }
    }
}

/// Writes `value` to `to`, which may not be NULL.
///
/// # Safety
///
/// `to` is NULL, or points to a writable `T`.
pub(crate) unsafe fn put<T>(to: *mut T, value: T) -> Result<()> {
    if to.is_null() || !to.is_aligned() {
        return Err(PNBLOCK_INVALID_ARGUMENT);
    }
    // SAFETY: as this function's contract; aligned, as checked.
    unsafe { to.write(value) };
    Ok(())
}

/// The `len` bytes at `data`, which may be NULL where `len` is 0.
///
/// # Safety
///
/// `data` is NULL, or `len` readable bytes that nothing writes while the
/// slice lives.
pub(crate) unsafe fn bytes<'a>(data: *const u8, len: usize) -> Result<&'a [u8]> {
    check(data, len)?;
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: as this function's contract; not NULL, and no longer than a
    // slice can be, as checked.
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

/// The `len` bytes at `data`, to write, as [`bytes`] gives those to read.
///
/// # Safety
///
/// `data` is NULL, or `len` writable bytes that nothing else uses while the
/// slice lives.
///
/// The bytes may be uninitialised, as a C program's fresh buffer is, though
/// the standard library asks that a slice's are not. So nothing may read one
/// before it is written, which the tests of `fresh_memory` hold the decoders
/// and the encoders to under Miri.
pub(crate) unsafe fn bytes_mut<'a>(data: *mut u8, len: usize) -> Result<&'a mut [u8]> {
    check(data, len)?;
    if len == 0 {
        return Ok(&mut []);
    }
    // SAFETY: as in `bytes`.
    Ok(unsafe { slice::from_raw_parts_mut(data, len) })
}

/// Refuses a NULL `data` that should hold bytes, and more bytes than any
/// buffer holds.
fn check(data: *const u8, len: usize) -> Result<()> {
    if len != 0 && (data.is_null() || len > isize::MAX as usize) {
        return Err(PNBLOCK_INVALID_ARGUMENT);
    }
    Ok(())
}

/// Refuses a buffer to write that shares a byte with one to read.
pub(crate) fn apart(read: (*const u8, usize), write: (*mut u8, usize)) -> Result<()> {
    let (a, a_len) = (read.0 as usize, read.1);
    let (b, b_len) = (write.0 as usize, write.1);
    let shared =
        a_len != 0 && b_len != 0 && a < b.saturating_add(b_len) && b < a.saturating_add(a_len);
    if shared {
        Err(PNBLOCK_INVALID_ARGUMENT)
    } else {
        Ok(())
    }
}
