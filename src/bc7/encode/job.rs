//! An encode with options: [`Job`] gathers what [`Encoder::run`] takes
//! beside the pixels and the blocks.

use super::{Encoder, Report, Scratch};
use crate::bc7::choice::Choice;
use crate::error::Error;
use crate::pixels::Pixels;

/// An encode with options, made by [`Encoder::job`] and run by
/// [`Job::encode`].
///
/// Each option has a method of its own, and they can be given in any mix and
/// in any order:
///
/// - [`Job::scratch`] keeps the encoder's working memory in a [`Scratch`]
///   instead of on the stack;
/// - [`Job::below`] encodes a band of rows below the row of blocks above it;
/// - [`Job::choices`] codes each block as it's told.
///
/// With none of them, a job encodes just as [`Encoder::encode`] does.
///
/// ```
/// use pnblock::bc7::{Encoder, Scratch, Settings};
/// use pnblock::{Effort, Pixels};
///
/// let encoder = Encoder::new(Settings::new(Effort::Default));
/// let mut scratch = Scratch::boxed();
/// // Many small images in a row, all with the one scratch.
/// for color in [[90u8, 160, 220, 255], [20, 40, 60, 255]] {
///     let pixels = color.repeat(8 * 8);
///     let mut blocks = [0u8; 4 * 16];
///     let report = encoder
///         .job(Pixels::rgba8(&pixels, 8, 8, 8 * 4), &mut blocks)
///         .scratch(&mut scratch)
///         .encode()?;
///     assert_eq!(report.blocks(), 4);
/// }
/// # Ok::<(), pnblock::Error>(())
/// ```
#[must_use = "a job encodes nothing until `encode` runs it"]
pub struct Job<'a> {
    encoder: &'a Encoder,
    pixels: Pixels<'a>,
    blocks: &'a mut [u8],
    scratch: Option<&'a mut Scratch>,
    /// The row of blocks above, as given: its length is checked when the
    /// job runs.
    above: Option<&'a [u8]>,
    choices: Option<&'a [Choice]>,
}

impl<'a> Job<'a> {
    /// The job of encoding `pixels` into `blocks` with `encoder`, with no
    /// options yet.
    #[inline]
    pub(super) fn new(encoder: &'a Encoder, pixels: Pixels<'a>, blocks: &'a mut [u8]) -> Self {
        Self {
            encoder,
            pixels,
            blocks,
            scratch: None,
            above: None,
            choices: None,
        }
    }

    /// Keeps the encoder's working memory in `scratch`, instead of on the
    /// stack.
    ///
    /// The next encode with the same scratch reuses it as this one leaves it,
    /// without setting it up again. That suits many small images encoded one
    /// after another, or an image encoded a band of rows at a time. The blocks
    /// are the same with a scratch and without.
    ///
    /// It also suits a thread with a small stack. In an optimised x86-64
    /// build, an encode with a scratch takes about 90 KB of stack at most,
    /// against up to 240 KB without ([`Scratch`] gives each effort's figure).
    /// An encode given its choices ([`Job::choices`]) doesn't use a scratch.
    #[inline]
    pub fn scratch(mut self, scratch: &'a mut Scratch) -> Self {
        self.scratch = Some(scratch);
        self
    }

    /// Encodes the image as a band of rows that lies just below `above`.
    ///
    /// `above` is the last row of blocks an earlier encode wrote, or empty at
    /// the top of the image.
    ///
    /// With RDO ([`Settings::with_rdo`](super::Settings::with_rdo)), the
    /// band's first row is chosen next to the row above, just as an encode of
    /// the whole image chooses it. So bands encoded one after another, each
    /// below the last, write the whole image's blocks, and their reports,
    /// [merged](Report::merge), make the whole image's report. Without RDO,
    /// or given choices ([`Job::choices`]), `above` isn't read, but its length
    /// is still checked.
    ///
    /// ```
    /// use pnblock::bc7::{Encoder, Rdo, Scratch, Settings};
    /// use pnblock::{Effort, Pixels};
    ///
    /// // A 16×16 image is 4 rows of 4 blocks, 16 bytes each. Encode it in
    /// // two bands of 8 rows of pixels, 2 rows of blocks each.
    /// let pixels = [90u8, 160, 220, 255].repeat(16 * 16);
    /// let (top, bottom) = pixels.split_at(16 * 8 * 4);
    /// let mut blocks = vec![0u8; 16 * 16];
    /// let encoder = Encoder::new(Settings::new(Effort::Default).with_rdo(Rdo::Standard));
    /// let mut scratch = Scratch::boxed();
    /// let (upper, lower) = blocks.split_at_mut(8 * 16);
    /// let mut report = encoder
    ///     .job(Pixels::rgba8(top, 16, 8, 16 * 4), upper)
    ///     .scratch(&mut scratch)
    ///     .encode()?;
    /// let band = encoder
    ///     .job(Pixels::rgba8(bottom, 16, 8, 16 * 4), lower)
    ///     .scratch(&mut scratch)
    ///     .below(&upper[4 * 16..])
    ///     .encode()?;
    /// report.merge(&band);
    /// assert_eq!(report.blocks(), 16);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    #[inline]
    pub fn below(mut self, above: &'a [u8]) -> Self {
        self.above = Some(above);
        self
    }

    /// Codes each block as `choices` says: one choice per block, in the order
    /// of the blocks.
    ///
    /// Each block is fitted to its choice the way the encoder's effort fits:
    ///
    /// - once, along each plane's axis, at [`Effort::Fastest`] and
    ///   [`Effort::Faster`];
    /// - in closed form at [`Effort::Fast`] and [`Effort::Default`];
    /// - by a search at [`Effort::Reference`].
    ///
    /// A choice is followed, whatever it costs. A block with alpha that is
    /// given a mode without alpha decodes opaque, and the report counts the
    /// error. No block is encoded again
    /// ([`Settings::with_escalation`](super::Settings::with_escalation)) or
    /// changed by RDO ([`Settings::with_rdo`](super::Settings::with_rdo)).
    ///
    /// The choices of the blocks an encode made ([`Choice::of`] each block)
    /// make the same blocks again with the same settings. The exceptions are
    /// blocks an escalation or RDO changed: those are fitted to their choice as
    /// the effort fits any block.
    ///
    /// Its working memory is on the stack, with a scratch ([`Job::scratch`])
    /// or without. In an optimised x86-64 build it takes about 135 KB of
    /// stack at its peak at [`Effort::Fastest`] and [`Effort::Faster`], and
    /// up to 195 KB at [`Effort::Fast`] and [`Effort::Default`].
    ///
    /// [`Effort::Fastest`]: crate::Effort::Fastest
    /// [`Effort::Faster`]: crate::Effort::Faster
    /// [`Effort::Fast`]: crate::Effort::Fast
    /// [`Effort::Default`]: crate::Effort::Default
    /// [`Effort::Reference`]: crate::Effort::Reference
    #[inline]
    pub fn choices(mut self, choices: &'a [Choice]) -> Self {
        self.choices = Some(choices);
        self
    }

    /// Runs the encode, and returns its report.
    ///
    /// # Errors
    ///
    /// Nothing is written when an error is returned. The error is one of
    /// [`Encoder::encode`]'s, or:
    ///
    /// - [`Error::Above`] if the row above ([`Job::below`]) is neither empty
    ///   nor one row of the band's blocks;
    /// - [`Error::Choices`] if the choices ([`Job::choices`]) aren't one for
    ///   each block.
    pub fn encode(self) -> Result<Report, Error> {
        let above = match self.above {
            Some(above) => rows_above(&self.pixels, above)?,
            None => &[],
        };
        self.encoder
            .run(&self.pixels, self.choices, self.blocks, self.scratch, above)
    }
}

/// `above` as the row of blocks above the band `pixels`, where it is
/// empty or one row of the band's blocks; an [`Error`] otherwise.
fn rows_above<'a>(pixels: &Pixels<'_>, above: &'a [u8]) -> Result<&'a [[u8; 16]], Error> {
    let width = pixels.width;
    let row = usize::try_from(width.div_ceil(4))
        .ok()
        .and_then(|across| across.checked_mul(16))
        .ok_or(Error::TooLarge {
            width,
            height: pixels.height,
        })?;
    if !above.is_empty() && above.len() != row {
        return Err(Error::Above {
            width,
            expected: row,
            found: above.len(),
        });
    }
    let (above, _) = above.as_chunks::<16>();
    Ok(above)
}

// The encoder and the pixels as they print, and the length of each buffer
// rather than its bytes.
impl core::fmt::Debug for Job<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Job")
            .field("encoder", self.encoder)
            .field("pixels", &self.pixels)
            .field("blocks_len", &self.blocks.len())
            .field("scratch", &self.scratch.is_some())
            .field("below_len", &self.above.map(<[u8]>::len))
            .field("choices_len", &self.choices.map(<[Choice]>::len))
            .finish()
    }
}
