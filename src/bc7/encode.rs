//! Encoding an image: [`Encoder`] cuts a caller's pixels into blocks,
//! decides how each is coded and fits it.
//!
//! The deciding and the fitting are apart. Whatever decides makes a
//! [`Choice`] a block, and one fitter obeys it, so [`Encoder::encode`],
//! which decides for itself, and an encode told its choices
//! ([`Job::choices`]) differ in nothing else. The [`Report`] holds the
//! error of every block written as it decodes: the reference effort
//! decodes each block again with the crate's own decoder, and the others
//! take the error their fit has already found by the decoder's own
//! arithmetic, which a build with debug assertions checks against a
//! decode, as the tests do.
//!
//! Five efforts exist so far. [`Effort::Fastest`] and [`Effort::Faster`]
//! estimate each block's choice from a few closed forms of its statistics
//! and fit it once, in vector code.
//! [`Effort::Fast`] and [`Effort::Default`] predict each block's choice
//! from its statistics and fit it in closed form: the better of one or
//! two choices, or the best of a few. [`Effort::Reference`] fits every choice a block allows as
//! well as scalar code can: the oracle the others are held to, and many
//! thousands of times too slow for anything else.

mod analytic;
mod check;
mod escalate;
mod exhaustive;
mod fit;
mod grey;
mod job;
#[cfg(feature = "unstable-measure")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub mod measure;
#[cfg(any(feature = "unstable-measure", test))]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub mod metrics;
#[cfg(feature = "parallel")]
mod parallel;
mod path;
mod perceptual;
mod plane;
#[cfg(feature = "unstable-rdo")]
mod rdo;
mod report;
mod scalar;
mod scratch;
mod settings;
mod solid;
#[cfg(test)]
mod tests;
mod told;
#[cfg(any(feature = "unstable-measure", test))]
mod visible;

use crate::bc7::choice::Choice;
use crate::encode::color::check::{Checks, Limit};
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;
use crate::encode::size::{Size, counted, readable};
use crate::encode::{Effort, Metric, REFERENCE, no_reference};
use crate::error::Error;
use crate::format::Format;
use crate::level::Level;
use crate::pixels::Pixels;
use fit::Fitted;
pub use job::Job;
use path::Path;
pub use report::Report;
pub use scratch::Scratch;
#[cfg(feature = "unstable-rdo")]
pub use settings::Rdo;
pub use settings::Settings;

/// A BC7 encoder: its settings chosen once, and used for any number of images.
///
/// The same pixels and settings make the same blocks on every machine, on every
/// instruction set, with the same version of pnblock; a later release may write
/// different, better blocks. An encode starts no threads, and allocates nothing
/// unless it is spread over a thread pool.
///
/// # Threads and bands
///
/// With the `parallel` feature, `Job::parallel` and `Job::parallel_in` spread
/// an encode over a rayon thread pool, RDO included, and write the same blocks
/// and report as on one thread.
///
/// You can also encode an image a band of rows at a time, and
/// [merge](Report::merge) the bands' reports. Every band but the last must be
/// a whole number of rows of blocks: a multiple of 4 rows of pixels
/// ([`Format::block_size`](crate::Format::block_size)). A band of another
/// height is accepted, but its blocks differ from the whole image's.
///
/// - **Without RDO,** bands are independent: encode them in any order, on as
///   many threads as you like, and they write the whole image's blocks.
/// - **With RDO** (`Settings::with_rdo`), each row of blocks is chosen with
///   the row above it in view. Encode the bands in order from the top, giving
///   each the last row of blocks of the band above ([`Job::below`]). Bands
///   encoded apart write other blocks, depending on where the image is split.
///
/// # Debug builds
///
/// In a debug build, the encoder is much slower than in an optimised one:
/// its SIMD kernels aren't inlined, and every block they make is checked
/// against the same block fitted one at a time. It also needs more stack
/// ([`Scratch`] gives figures). To build pnblock optimised in your debug
/// builds, add this to your `Cargo.toml`:
///
/// ```toml
/// [profile.dev.package.pnblock]
/// opt-level = 3
/// debug-assertions = false
/// ```
///
/// # Example
///
/// ```
/// use pnblock::bc7::{Encoder, Settings};
/// use pnblock::{Effort, Pixels};
///
/// // An 8×8 image is 2×2 blocks, of 16 bytes each.
/// let pixels = [90u8, 160, 220, 255].repeat(8 * 8);
/// let mut blocks = [0u8; 4 * 16];
/// let encoder = Encoder::new(Settings::new(Effort::Default));
/// let image = Pixels::rgba8(&pixels, 8, 8, 8 * 4);
/// let report = encoder.encode(image, &mut blocks)?;
/// assert_eq!(report.blocks(), 4);
/// # Ok::<(), pnblock::Error>(())
/// ```
// `Copy` and `Encoder::new` being a `const fn` are promises once published:
// an encoder holds nothing that is not `Copy`, such as a level cached in an
// atomic, and every effort and metric must set up in `const`. So an
// executor that spreads an encode over threads goes on `Job`, not here or
// on `Settings`.
#[derive(Clone, Copy)]
pub struct Encoder {
    settings: Settings,
    /// How the efforts count error.
    weigh: Weigh,
    /// How the error reported and the checks are counted: the efforts' in
    /// the metric's own units.
    counted: Weigh,
    /// How its blocks are encoded, as its effort and exactness say.
    path: Path,
    /// The instruction set the vector code runs on where the encoder is
    /// held to one; otherwise the machine's best, found at each encode.
    level: Option<fearless_simd::Level>,
    /// What `Fast` and `Default` look for blocks within, where the block they
    /// would keep is over it ([`analytic::Holds::limit`]): an escalation's
    /// encoder alone has one.
    limit: Option<Limit>,
}

impl Encoder {
    /// Creates an encoder with `settings`.
    #[must_use]
    pub const fn new(settings: Settings) -> Self {
        Self {
            settings,
            weigh: perceptual::weigh(settings.metric(), settings.effort()),
            counted: perceptual::weigh(settings.metric(), settings.effort()).counted(),
            path: Path::of(&settings),
            level: None,
            limit: None,
        }
    }

    /// Creates an encoder with `settings`, pinned to `level`.
    ///
    /// Returns `None` if the CPU doesn't support `level`.
    ///
    /// [`Level::available`] lists the levels the CPU supports. The level
    /// changes how fast an encode runs, but never what it writes: every level
    /// makes the same blocks.
    ///
    /// A build whose target already enables a level (one built for x86-64-v3
    /// has [`Level::Avx2`], for example) contains no code for lower levels, so
    /// an encoder pinned to a lower level runs the target's code instead.
    #[must_use]
    pub fn at(settings: Settings, level: Level) -> Option<Self> {
        let mut encoder = Self::new(settings);
        encoder.level = Some(level.within(crate::level::best())?);
        Some(encoder)
    }

    /// Returns the instruction set the encoder's SIMD code runs on.
    ///
    /// It is the level the encoder is pinned to ([`Encoder::at`]), or the
    /// machine's best, and `None` where that is none of [`Level`]'s.
    ///
    /// Every effort but [`Effort::Reference`] runs SIMD code at this level.
    /// The reference effort fits its blocks in scalar code, but its count of
    /// the blocks over the threshold ([`Settings::with_threshold`]), its alpha
    /// counts ([`Settings::with_alpha_counts`]) and an escalation
    /// ([`Settings::with_escalation`]) run SIMD code at this level too.
    ///
    /// Where it is `None`, the encoder runs what the build's target has: SSE2
    /// vector code on an x86 or x86-64 processor without SSE4.2, and scalar
    /// code on a target with no SIMD, such as WebAssembly without `simd128`.
    /// A build without `std` can't ask the processor, so it runs the target's
    /// instruction sets wherever it runs: an x86-64 build for the default
    /// target runs SSE2 code. The blocks are the same either way.
    #[must_use]
    pub fn level(&self) -> Option<Level> {
        crate::level::named(self.level.unwrap_or_else(crate::level::best))
    }

    /// Returns the settings the encoder was made with.
    #[must_use]
    pub const fn settings(&self) -> Settings {
        self.settings
    }

    /// Encodes the image `pixels` into `blocks`.
    ///
    /// `blocks` takes the image's blocks in rows from the top, 16 bytes each:
    /// one block for every 4×4 pixels, with the width and height rounded up to
    /// a multiple of 4. [`Format::Bc7.blocks_len(width, height)`](crate::Format::blocks_len)
    /// gives its length. A block that reaches past the right or bottom edge is
    /// fitted to the pixels the image has there, and to nothing else.
    ///
    /// Every encode promises that:
    ///
    /// - no block is the reserved one, whose first byte is 0;
    /// - a block whose pixels are all opaque decodes opaque at every pixel the
    ///   image has, unless the [`Metric`] gives alpha no weight, and only such
    ///   a block is coded in modes 0 to 3, which store no alpha, unless alpha
    ///   has no weight;
    /// - a block of one colour decodes to exactly that colour, and one colour
    ///   always makes the same bytes.
    ///
    /// Every effort but [`Effort::Reference`] sets up its working memory on the
    /// stack. In an optimised x86-64 build, that takes an encode to about
    /// 120 KB of stack at [`Effort::Fastest`] and [`Effort::Faster`], about
    /// 220 KB at [`Effort::Fast`] and [`Effort::Default`], and 230 KB with an
    /// escalation; a debug build takes much more. On a thread with a small
    /// stack, give the encode a scratch on the heap instead ([`Job::scratch`]),
    /// which brings it to about 40 KB, or 50 KB with an escalation.
    /// [`Scratch`] gives the figures, and the thread sizes to allow.
    ///
    /// # Errors
    ///
    /// Nothing is written when an error is returned. The error is:
    ///
    /// - [`Error::Source`] if the pixels aren't RGBA8, BGRA8 or RGB8;
    /// - [`Error::Weights`] if the settings' weights are all 0
    ///   ([`Metric::Weights`]);
    /// - [`Error::Blocks`] if `blocks` isn't the image's size;
    /// - [`Error::Stride`] if the image's stride is less than a row of its
    ///   pixels;
    /// - [`Error::Pixels`] if the image's buffer is too short for its rows;
    /// - [`Error::TooLarge`] if the image is larger than this platform can
    ///   address.
    pub fn encode(&self, pixels: Pixels<'_>, blocks: &mut [u8]) -> Result<Report, Error> {
        self.run(&pixels, None, blocks, None, &[])
    }

    /// Encodes the image `pixels` into a new buffer.
    ///
    /// Returns the blocks, and a report of them.
    ///
    /// It writes what [`Encoder::encode`] writes, and sizes the buffer for
    /// you. Needs the `std` feature, which is on by default.
    ///
    /// ```
    /// use pnblock::bc7::{Encoder, Settings};
    /// use pnblock::{Effort, PixelFormat, Pixels};
    ///
    /// let rgba = [90u8, 160, 220, 255].repeat(8 * 8);
    /// let pixels = Pixels::packed(&rgba, 8, 8, PixelFormat::Rgba8);
    /// let encoder = Encoder::new(Settings::new(Effort::Fast));
    /// let (blocks, report) = encoder.encode_to_vec(pixels)?;
    /// assert_eq!(blocks.len(), 4 * 16);
    /// assert_eq!(report.error(), 0);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::encode`], but for [`Error::Blocks`].
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn encode_to_vec(&self, pixels: Pixels<'_>) -> Result<(std::vec::Vec<u8>, Report), Error> {
        let mut blocks = crate::encode::size::buffer(Format::Bc7, &pixels)?;
        let report = self.encode(pixels, &mut blocks)?;
        Ok((blocks, report))
    }

    /// Starts an encode of the image `pixels` into `blocks`, with options.
    ///
    /// The [`Job`] it returns takes a [`Scratch`] to work in
    /// ([`Job::scratch`]), the row of blocks above a band ([`Job::below`]),
    /// and the choices to code each block as ([`Job::choices`]), in any mix.
    /// [`Job::encode`] runs it. With no options, it encodes just as
    /// [`Encoder::encode`] does.
    ///
    /// ```
    /// use pnblock::bc7::{Encoder, Scratch, Settings};
    /// use pnblock::{Effort, Pixels};
    ///
    /// let pixels = [90u8, 160, 220, 255].repeat(8 * 8);
    /// let mut blocks = [0u8; 4 * 16];
    /// let encoder = Encoder::new(Settings::new(Effort::Default));
    /// # #[cfg(feature = "std")]
    /// let mut scratch = Scratch::boxed();
    /// # #[cfg(not(feature = "std"))]
    /// # let mut scratch = {
    /// #     const NEW: Scratch = Scratch::new();
    /// #     Box::new(NEW)
    /// # };
    /// let report = encoder
    ///     .job(Pixels::rgba8(&pixels, 8, 8, 8 * 4), &mut blocks)
    ///     .scratch(&mut scratch)
    ///     .encode()?;
    /// assert_eq!(report.blocks(), 4);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    #[inline]
    pub fn job<'a>(&'a self, pixels: Pixels<'a>, blocks: &'a mut [u8]) -> Job<'a> {
        Job::new(self, pixels, blocks)
    }

    /// Encodes as [`Encoder::encode`] does or, given `choices`, codes each
    /// block as they say, in `scratch` where it is given, below the row of
    /// blocks `above` where it is not empty, and counts what the settings
    /// ask beside the error ([`check`]): the encode of a [`Job`].
    fn run(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        mut scratch: Option<&mut Scratch>,
        #[cfg_attr(
            not(feature = "unstable-rdo"),
            expect(unused_variables, reason = "only RDO reads the row above")
        )]
        above: &[[u8; 16]],
    ) -> Result<Report, Error> {
        let mut report = self
            .encode_blocks(pixels, choices, blocks, scratch.as_deref_mut())?
            .counting(&self.settings);
        // An image of no pixels has no blocks to encode again, choose
        // again or count: the passes below read its rows, and it has none.
        if blocks.is_empty() {
            return Ok(report);
        }
        // Encoding the blocks over again holds each to the pixels, and
        // counts those still over.
        let again = choices.is_none() && self.settings.escalation().is_some();
        let limit = self.settings.threshold().map(|threshold| Limit {
            threshold,
            clear_color_ignored: self.settings.clear_color_ignored(),
            error_of_shown: false,
            cutoff: 0,
        });
        if let (true, Some(limit)) = (again, limit) {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.escalate(pixels, blocks, limit, scratch, &mut report);
        }
        // The blocks kept, chosen again for their size; those over are
        // counted again after.
        #[cfg(feature = "unstable-rdo")]
        let rewrite = choices.is_none()
            && self.settings.rdo().is_some()
            && self.settings.effort() != Effort::Reference;
        #[cfg(feature = "unstable-rdo")]
        if rewrite {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.rewrite(pixels, blocks, above, &mut report);
            report.over = report.over.map(|_| 0);
        }
        #[cfg(not(feature = "unstable-rdo"))]
        let rewrite = false;
        let checks = Checks {
            limit: limit.filter(|_| !again || rewrite),
            alpha: self.settings.alpha_counts(),
        };
        if checks.limit.is_some() || checks.alpha {
            let level = self.level.unwrap_or_else(crate::level::best);
            let across = (pixels.width as usize).div_ceil(4);
            let (blocks, _) = blocks.as_chunks::<16>();
            self.check(level, pixels, blocks, across, checks, &mut report);
        }
        Ok(report)
    }

    /// Chooses `blocks`, an encode of `pixels` below the row of blocks
    /// `above`, again for their size after a compressor as the settings'
    /// [`Rdo`] says, and makes `report` of the blocks written but for those
    /// over the threshold.
    #[cfg(feature = "unstable-rdo")]
    fn rewrite(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        above: &[[u8; 16]],
        report: &mut Report,
    ) {
        let Some(pass) = self.pass() else {
            return;
        };
        let level = self.level.unwrap_or_else(crate::level::best);
        let tally = rdo::rewrite_below(level, pixels, blocks, above, &self.weigh, &pass);
        report.error = tally.error_after;
        report.worst = tally.worst_after;
        report.rewritten = Some(tally.rewritten);
        report.modes = [0; 8];
        for block in blocks.iter() {
            report.modes[block[0].trailing_zeros() as usize] += 1;
        }
    }

    /// The pass for size the settings' [`Rdo`] asks for, or none where
    /// they ask for none or the effort has none.
    #[cfg(feature = "unstable-rdo")]
    fn pass(&self) -> Option<rdo::Rdo> {
        let rdo = self.settings.rdo()?;
        // Each effort's lambda: the higher of 0.15 and 0.25 at which its
        // scores on a set of textures held; for normal maps the lower at
        // every effort, which held more of their angles. The reference
        // effort has none.
        let lambda = match (rdo, self.settings.effort()) {
            (_, Effort::Reference) => return None,
            (Rdo::NormalMap, _) | (Rdo::Standard, Effort::Fastest) => 0.15,
            (Rdo::Standard, Effort::Faster | Effort::Fast | Effort::Default) => 0.25,
        };
        // Each row starts afresh and its guard reads its own blocks, so a
        // band below the row above writes what the whole image does.
        Some(rdo::Rdo {
            cap: self.settings.threshold(),
            clear_color_ignored: self.settings.clear_color_ignored(),
            guard: Some(rdo::Guard {
                growth: 1.0,
                floor: 4,
                mean: 1.0,
            }),
            #[cfg(any(feature = "unstable-measure", test))]
            afresh: true,
            #[cfg(any(feature = "unstable-measure", test))]
            mean_of: rdo::MeanOf::Row,
            ..rdo::Rdo::new(lambda)
        })
    }

    /// Encodes as [`run`](Self::run) does, but for the checks.
    fn encode_blocks(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        scratch: Option<&mut Scratch>,
    ) -> Result<Report, Error> {
        let Some(across) = self.sized(pixels, choices, blocks)? else {
            return Ok(Report::default());
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        let report = self.encode_weighed(pixels, choices, blocks, across, scratch);
        Ok(self.in_metric_units(report))
    }

    /// `report`, counted in the weights over their common divisor as the
    /// efforts count, in the metric's own units, with what its pixels weigh.
    fn in_metric_units(&self, mut report: Report) -> Report {
        let factor = u64::from(self.weigh.factor);
        report.error = report.error.saturating_mul(factor);
        report.worst = report.worst.saturating_mul(factor);
        // A block's channels weigh as much together whether it is opaque or
        // not.
        let weight = u64::from(self.weigh.sum()).saturating_mul(factor);
        report.weight = report.pixels.saturating_mul(weight);
        report
    }

    /// The blocks across the image `pixels`, where its pixels are of a
    /// format the encoder reads, the metric counts something, `blocks` and
    /// `choices` are of its size and its buffer holds it; none where it has
    /// no blocks. An [`Error`] otherwise.
    fn sized(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &[u8],
    ) -> Result<Option<usize>, Error> {
        readable(Format::Bc7, pixels)?;
        counted(Format::Bc7, self.settings.metric())?;
        let size = Size::of(Format::Bc7, pixels, blocks)?;
        if let Some(choices) = choices
            && choices.len() != size.count
        {
            return Err(Error::Choices {
                expected: size.count,
                found: choices.len(),
            });
        }
        size.across(pixels)
    }

    /// [`encode_blocks`](Self::encode_blocks) of an image of `across`
    /// blocks a row, whose sizes are checked, its error counted as the
    /// efforts count it: by the encoder's path.
    fn encode_weighed(
        &self,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [[u8; 16]],
        across: usize,
        scratch: Option<&mut Scratch>,
    ) -> Report {
        let level = self.level.unwrap_or_else(crate::level::best);
        let weigh = &self.weigh;
        let holds = |exact| analytic::Holds {
            exact,
            limit: self.limit,
        };
        match (self.path, choices) {
            // The lean efforts' vector code, its blocks told their choices
            // or not.
            (Path::Lean(lean), None) => match scratch {
                Some(s) => analytic::lean::encode_image_in(
                    level,
                    (&mut s.lean, &mut s.rooms),
                    pixels,
                    blocks,
                    across,
                    weigh,
                    lean,
                ),
                None => analytic::lean::encode_image(level, pixels, blocks, across, weigh, lean),
            },
            (Path::Lean(lean), Some(choices)) => {
                analytic::lean::encode_told(level, pixels, (choices, blocks), across, weigh, lean)
            }
            // Fast's predictor and fit, with blocks and planes in vector
            // lanes.
            (Path::Fast { exact }, None) => match scratch {
                Some(s) => analytic::predict::encode_image_in::<false>(
                    level,
                    (&mut s.predict, &mut s.rooms),
                    pixels,
                    blocks,
                    across,
                    weigh,
                    holds(exact),
                ),
                None => analytic::predict::encode_image::<false>(
                    level,
                    pixels,
                    blocks,
                    across,
                    weigh,
                    holds(exact),
                ),
            },
            // Default's fit, with the planes of the choices it checks in
            // vector lanes.
            (Path::Default { exact }, None) => match scratch {
                Some(s) => analytic::predict::encode_image_in::<true>(
                    level,
                    (&mut s.predict, &mut s.rooms),
                    pixels,
                    blocks,
                    across,
                    weigh,
                    holds(exact),
                ),
                None => analytic::predict::encode_image::<true>(
                    level,
                    pixels,
                    blocks,
                    across,
                    weigh,
                    holds(exact),
                ),
            },
            // A quick effort's blocks told their choices, likewise, where
            // the lanes hold the weights.
            (Path::Fast { .. } | Path::Default { .. }, Some(choices))
                if analytic::predict::tells_in_lanes(weigh) =>
            {
                let tuning = self.path.tuning();
                analytic::predict::encode_told(
                    level,
                    pixels,
                    (choices, blocks),
                    across,
                    weigh,
                    tuning,
                )
            }
            // The reference effort's search, and a quick effort's blocks
            // told their choices under weights the lanes do not hold, a
            // block at a time. The reference effort's error is measured;
            // the quick fit's is the decoder's own arithmetic, and needs
            // no decode to know.
            (path, choices) => {
                let reference = matches!(path, Path::Reference);
                fit::blockwise(pixels, blocks, (across, weigh, reference), |n, texels| {
                    if let Some(choices) = choices {
                        return self.fit_as(level, texels, choices[n]);
                    }
                    debug_assert!(reference, "only the reference effort's own choices");
                    if !REFERENCE {
                        no_reference();
                    }
                    // What the block counts by: under a metric that
                    // weighs opaque blocks apart, by whether its pixels
                    // are.
                    let weights = &weigh.at(texels.opaque()).weights;
                    exhaustive::best(texels, (weights, self.settings.exact_extremes()))
                })
            }
        }
    }

    /// Encodes the image `pixels` into `blocks` as the analytical encoder
    /// does a block at a time under `tuning`, each block counted as the
    /// encoder's effort counts it: the measuring hooks' encode under
    /// constants other than an effort's, which no encoder holds.
    ///
    /// # Errors
    ///
    /// As [`Encoder::encode`].
    #[cfg(feature = "unstable-measure")]
    pub(crate) fn encode_tuned(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
        tuning: &analytic::Tuning,
    ) -> Result<Report, Error> {
        let Some(across) = self.sized(pixels, None, blocks)? else {
            return Ok(Report::default());
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        // Each block's statistics are made in the one place.
        let mut stats = analytic::stats::Stats::EMPTY;
        let (level, weigh) = (self.level.unwrap_or_else(crate::level::best), &self.weigh);
        let report = fit::blockwise(pixels, blocks, (across, weigh, false), |_, texels| {
            analytic::encode_by(level, &mut stats, texels, weigh, tuning)
        });
        Ok(self.in_metric_units(report))
    }

    /// The block for `texels` coded as `choice` says, by the effort's
    /// fitter, its vector code at `level`, the encoder's.
    fn fit_as(&self, level: fearless_simd::Level, texels: &Texels, choice: Choice) -> Fitted {
        let texels = &texels.weighed(&self.weigh.weights);
        // A rule's choice is the rule's block, the grey rules at every
        // effort but the reference, which codes by none.
        let reference = matches!(self.path, Path::Reference);
        if let Some(fitted) = told::ruled(level, texels, choice, &self.weigh, !reference) {
            return fitted;
        }
        let weigh = &self.weigh.at(texels.opaque());
        match self.path {
            Path::Fast { .. } | Path::Default { .. } => {
                let stats = analytic::stats::Stats::of(texels);
                let tuning = self.path.tuning();
                analytic::fit_chosen_by(texels, &stats, choice, weigh, tuning)
            }
            Path::Reference if !REFERENCE => no_reference(),
            Path::Reference => {
                let exact = self.settings.exact_extremes();
                let Some(fitted) = fit::fit(texels, choice, (&weigh.weights, exact), u64::MAX)
                else {
                    unreachable!("no error reaches a limit of the greatest number");
                };
                fitted
            }
            // The lean efforts' blocks told their choices never come here:
            // their vector code fits them.
            Path::Lean(_) => unreachable!("a lean effort's told blocks are fitted in its lanes"),
        }
    }
}

// The settings and the level, and not what follows from the settings: the
// constants of an effort run to thousands of characters.
impl core::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.settings)
            .field("level", &self.level())
            .finish_non_exhaustive()
    }
}
