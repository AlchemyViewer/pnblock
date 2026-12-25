//! How much work an encode does: [`Effort`].

/// How much work an encode does for its quality.
///
/// Each effort takes longer than the one before it, and [`Effort::Reference`]
/// far longer than the rest. The [guide](crate#which-effort) compares their
/// speed and quality on BC7. How each one works is in the docs of
/// [`bc7`](crate::bc7#how-each-effort-works),
/// [`bc6h`](crate::bc6h#how-each-effort-works) for BC6H,
/// [`rgtc`](crate::rgtc#how-each-effort-works) for BC4 and BC5, and
/// [`s3tc`](crate::s3tc#how-each-effort-works) for BC1, BC2 and BC3.
///
/// Every effort writes the same bytes on every instruction set. All but
/// [`Effort::Reference`] run as SIMD code, on the machine's best instruction
/// set or the one the encoder is pinned to
/// ([`bc7::Encoder::at`](crate::bc7::Encoder::at)).
///
/// Efforts compare in that order, from [`Effort::Fastest`] up, and the
/// default is [`Effort::Default`].
///
/// Each effort's value as an integer, such as `Effort::Reference as u8`,
/// never changes: [`Fastest`](Effort::Fastest) is 0,
/// [`Faster`](Effort::Faster) 1, [`Fast`](Effort::Fast) 2,
/// [`Default`](Effort::Default) 3 and [`Reference`](Effort::Reference) 8.
/// The gap leaves room for efforts added later.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Effort {
    /// The quickest effort, for textures as they stream in.
    ///
    /// It codes each block the way a quick estimate from its pixels says is
    /// best.
    Fastest = 0,
    /// A little slower than [`Effort::Fastest`], for a little more quality:
    /// for re-encoding textures when there's time to spare.
    ///
    /// It works as [`Effort::Fastest`] does, but tries more for each block.
    Faster = 1,
    /// For blocks written once and read many times, as in a disk cache.
    ///
    /// Where another way to code a block comes close to the first, it tries
    /// that too, and keeps whichever decodes closer to the pixels.
    Fast = 2,
    /// The default: for build steps, where an asset is encoded once for
    /// everyone.
    ///
    /// It tries the few best ways to code each block, and keeps the block
    /// that decodes closest to the pixels.
    #[default]
    Default = 3,
    /// Tries every way to code each block, and is the yardstick the other
    /// efforts are measured against.
    ///
    /// It shows what the format can do for a block. It is scalar code, and
    /// far too slow for anything but measuring.
    Reference = 8,
}

/// Whether this build has the searches of [`Effort::Reference`].
///
/// Every build has, but one with `--cfg pnblock_without_reference`. The
/// JavaScript package is built so (`cargo xtask wasm`): it has no name for the
/// effort, and the searches would be a part of what every page fetches. It is a
/// flag of the whole build and no feature, as a feature that takes something
/// away would take it from every crate that shares the library.
pub(crate) const REFERENCE: bool = !cfg!(pnblock_without_reference);

/// Where [`Effort::Reference`] is asked of a build without it.
#[cold]
pub(crate) fn no_reference() -> ! {
    panic!("this pnblock was built without Effort::Reference (--cfg pnblock_without_reference)")
}
