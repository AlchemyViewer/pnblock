//! C API of [pnblock]: decoders for BC1 to BC7, and encoders for BC1, BC4,
//! BC5 and BC7.
//!
//! The [guide] shows C and C++ programs how to link the library and use it.
//! Names use the C prefixes `pnblock_` and `PNBLOCK_`.
//!
//! - Structs the caller passes start with `struct_size`. Set it to `sizeof`
//!   the struct, so that later fields can be added without breaking older
//!   callers. Zeros in every other field are every struct's defaults.
//! - Functions that can fail return a `pnblock_status`, which names the
//!   argument that was wrong. There is no message to fetch.
//! - Entry points catch panics, and return `PNBLOCK_INTERNAL`, where panics
//!   unwind. An application that builds this crate into a library of its own
//!   with `panic = "abort"` is ended by one instead.
//! - Pointers are checked for NULL. Sizes and strides use checked
//!   arithmetic, and are checked against the image they describe before
//!   anything is written.
//!
//! The library keeps no pointer it is handed, and starts no threads but a
//! pool's. Its objects are `pnblock_bc7_scratch`, which one call uses at a
//! time, and `pnblock_pool`, whose threads any number of encodes share.
//! Every other call can run on any number of threads at once.
//!
//! [guide]: https://github.com/AlchemyViewer/pnblock/blob/main/capi/docs/c-api.md

#![expect(
    non_camel_case_types,
    reason = "the types carry the names the C header gives them"
)]

// The structs' sizes and offsets are fixed for 64-bit targets, which every
// field's place and every `struct_size` the library takes assume.
#[cfg(not(target_pointer_width = "64"))]
compile_error!("the C API's struct layouts are defined for 64-bit targets only");

mod decode;
#[cfg(feature = "encode")]
mod encode;
mod ffi;
mod format;
#[cfg(feature = "encode")]
mod pool;
mod types;

// The crate's root is the C header's one namespace: every public item of
// these modules is a function or a type the header declares.
#[doc(inline)]
pub use decode::*;
#[cfg(feature = "encode")]
#[doc(inline)]
pub use encode::*;
#[doc(inline)]
pub use format::*;
#[cfg(feature = "encode")]
#[doc(inline)]
pub use pool::*;
#[doc(inline)]
pub use types::*;

#[cfg(test)]
mod tests;

use std::ffi::{CStr, c_char};

/// The version of the ABI this library implements.
///
/// The ABI is every struct's layout, and every function's, constant's and
/// status's meaning.
///
/// It increases with every change that would break a program built against
/// an earlier header. Adding a function, a constant, an enumeration value, a
/// status, or a field in a struct's `reserved` bytes or at its end, which
/// `struct_size` tells apart, does not.
pub const PNBLOCK_ABI_VERSION: u32 = 1;

/// Returns the ABI version this library was built with.
///
/// A program compares it with the `PNBLOCK_ABI_VERSION` its header defines,
/// and refuses to use a library built for another.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_abi_version() -> u32 {
    PNBLOCK_ABI_VERSION
}

const VERSION: &CStr =
    match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(version) => version,
        Err(_) => panic!("the version holds a NUL"),
    };

/// Returns the library's version, `major.minor.patch`, as a static string.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_version() -> *const c_char {
    VERSION.as_ptr()
}

/// Returns a static description of `status`, for a program's log.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_status_message(status: pnblock_status) -> *const c_char {
    ffi::message(status).as_ptr()
}

/// Returns the best instruction set of this machine that the library has
/// code for, such as `AVX2`, as a static string: for a program's log.
///
/// It is `baseline` where the machine has none the library names.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_instruction_set() -> *const c_char {
    use pnblock::Level;
    match Level::available().next() {
        Some(Level::Avx512) => c"AVX-512",
        Some(Level::Avx2) => c"AVX2",
        Some(Level::Sse4_2) => c"SSE4.2",
        Some(Level::Neon) => c"NEON",
        _ => c"baseline",
    }
    .as_ptr()
}
