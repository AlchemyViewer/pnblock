//! The memory an encode works in, kept from one to the next: [`Scratch`].

use super::analytic;
#[cfg(doc)]
use super::{Effort, Encoder, Job};

/// Working memory for the encoder's SIMD code, kept from one encode to the next
/// ([`Job::scratch`]).
///
/// It helps when you encode many small images, or an image a band at a time, or
/// encode on a thread with a small stack.
///
/// An encode without one, at every effort but [`Effort::Reference`], sets up
/// its working memory on the stack on every call. That takes a few hundred
/// nanoseconds, whatever the image's size, and a good deal of stack.
///
/// # Stack
///
/// These are the most stack an encode takes itself, beyond its caller's, in
/// an optimised x86-64 build, at AVX-512, AVX2 or SSE4.2. A threshold and RDO
/// add nothing to them, and neither does the image's size.
///
/// | Effort | Without a scratch | With a scratch | Given choices ([`Job::choices`]) |
/// |---|---|---|---|
/// | [`Effort::Fastest`], [`Effort::Faster`] | 120 KB | 35 KB | 120 KB |
/// | [`Effort::Fast`], [`Effort::Default`] | 220 KB | 40 KB | 190 KB |
/// | Any, escalating to [`Effort::Default`] | 230 KB | 50 KB | As its effort |
/// | [`Effort::Reference`] | 25 KB | 25 KB | 25 KB |
///
/// With a scratch, the first encode at an instruction set also sets the
/// scratch up for it, within these figures.
///
/// A thread needs more than this: room for your own frames and, on Windows,
/// about 33 KB for the guard page and Rust's handler for stack overflows.
/// Windows also reserves a thread's stack in steps of 64 KB. So in a release
/// build on Windows:
///
/// - an encode with a scratch runs on a 128 KB thread, with about 45 KB to
///   spare for your own frames;
/// - one without needs 192 KB at [`Effort::Fastest`] and [`Effort::Faster`],
///   256 KB at [`Effort::Fast`] and [`Effort::Default`], and 320 KB with an
///   escalation;
/// - one given choices needs 192 KB at [`Effort::Fastest`] and
///   [`Effort::Faster`], and 256 KB at [`Effort::Fast`] and
///   [`Effort::Default`];
/// - [`Effort::Reference`] needs 64 KB, unless it escalates.
///
/// On a job system's fiber or thread, which keeps no such room for Rust's
/// handler, an encode with a scratch needs about 40 KB beside your own
/// frames, or 50 KB with an escalation.
///
/// A debug build needs much more, and more again at SSE4.2. In a debug build
/// on Windows, allow these thread sizes, or build pnblock optimised in your
/// debug builds as [`Encoder`] shows. An escalation needs no more:
///
/// | Debug build | With a scratch | Without a scratch |
/// |---|---|---|
/// | AVX-512, AVX2 | 256 KB | 384 KB |
/// | SSE4.2 | 320 KB | 448 KB |
///
/// # Reuse
///
/// One encode after another with the same scratch sets it up once. It holds
/// nothing an encode reads before writing, so the blocks are the same with it
/// and without.
///
/// A scratch is about 260 KB, so keep it on the heap. [`Scratch::boxed`] makes
/// one there:
///
/// ```
/// use pnblock::bc7::Scratch;
///
/// # #[cfg(feature = "std")]
/// let scratch = Scratch::boxed();
/// ```
///
/// Without `std`, box one from a constant, which writes it in place, as
/// `boxed` does:
///
/// ```
/// use pnblock::bc7::Scratch;
///
/// const NEW: Scratch = Scratch::new();
/// let scratch = Box::new(NEW);
/// ```
///
/// `Box::new(Scratch::new())` makes it on the stack before moving it, and an
/// optimised build may hold two copies there, over 500 KB.
pub struct Scratch {
    pub(super) lean: analytic::lean::Work,
    pub(super) predict: analytic::predict::Work,
    /// The groups' arrays of lanes, kept at the instruction set of the
    /// encode that last set them up.
    pub(super) rooms: analytic::predict::KeptRooms,
}

impl Scratch {
    /// Creates a scratch for any encode.
    ///
    /// It is about 260 KB, so keep it on the heap ([`Scratch`] says how).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lean: analytic::lean::Work::new(),
            predict: analytic::predict::Work::new(),
            rooms: analytic::predict::KeptRooms::None,
        }
    }

    /// Creates a scratch on the heap.
    ///
    /// It is boxed from a constant, so that it is written in place rather than
    /// on the stack first.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    #[must_use]
    pub fn boxed() -> std::boxed::Box<Self> {
        const NEW: Scratch = Scratch::new();
        std::boxed::Box::new(NEW)
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for Scratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Scratch").finish_non_exhaustive()
    }
}
