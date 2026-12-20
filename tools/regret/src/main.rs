//! The regret tool: what the analytical encoder's decisions cost, block by
//! block, against the reference encoder as an oracle.
//!
//! ```text
//! RUSTFLAGS='--cfg pnblock_unstable' cargo run --release --manifest-path tools/regret/Cargo.toml -- COMMAND ...
//!
//! regret sample OUT.blocks [--per N] [--seed S] FILE.png...
//! regret oracle IN.blocks OUT.oracle [--threads T] [--first N]
//! regret report IN.blocks IN.oracle [--threads T] [TUNING]
//! regret calibrate IN.blocks [--threads T] [--out CURVES] [TUNING]
//! regret images [--threads T] [TUNING | --effort E] FILE.png...
//! regret exact [--threads T] [TUNING | --effort E] FILE.png...
//! regret show IN.blocks [--per STEP] [--first N] [TUNING]
//! regret planes IN.blocks [--threads T] [--out ROWS.tsv] [CLUSTER]
//! regret planes-time IN.blocks [--count N] [--rounds R] [CLUSTER]
//! ```
//!
//! `sample` draws `--per` blocks (2,048 unless told) from each image, by
//! a generator seeded from `--seed` and the image's place in the list,
//! and keeps their pixels. `oracle` fits every sampled block as every
//! choice its alpha allows with the reference effort, one choice at a
//! time through `Job::choices`, and keeps the 285 errors a block:
//! that is the slow part, tens of milliseconds a block, done once and
//! read from the file ever after. `--first N` does the first N blocks
//! only, to time it before the whole is begun.
//!
//! `report` prints the tables. For each block it fits every choice of the
//! families the tuning predicts with the quick fit, takes the predictor's
//! list, and sets the oracle's errors beside them:
//!
//! - **prediction regret**: the quick fit of the choice predicted best
//!   against the best quick fit of any choice of those families;
//! - **shortlist regret**: the best quick fit of the list against the
//!   same, which is what a shortlist of partitions leaves out;
//! - **fitting regret**: the quick fit against the reference fit, on the
//!   same choice;
//! - **family regret**: the reference fit's best of those families
//!   against its best of every choice;
//! - what checking the first few choices by their error recovers, by
//!   family, summed and by image, since a sum over blocks is mostly its
//!   worst textures.
//!
//! `calibrate` searches for the model's curves that leave the least
//! prediction regret: on half the images, with the regret on the other
//! half beside it, and then on all of them, printed as the encoder's
//! constants and written to `--out`. `images` encodes whole images with the analytical encoder and
//! prints PSNR. `exact` counts, on images with alpha, the pixels whose
//! alpha is 0 or 255 and decodes to anything else, by the mode of their
//! block and by why: no alpha endpoint of their subset decodes to the
//! extreme, or one does and their index is not its. `show` prints blocks whose quick fit of mode 6 is far over
//! the reference's, with both fits.
//!
//! `TUNING` starts from the encoder's `Default` effort and takes any of
//! `--checked N` (choices fitted), `--shortlist every|shape:K|proxy:K`,
//! `--settle E` (no partition scored where mode 6 is predicted under E; 0
//! scores them always, which `calibrate` does), `--modes 0,1,2,3,4,5,6,7`,
//! `--planned` (the plan's curves in place of the fitted ones), `--curves
//! FILE` (those a `calibrate` wrote), `--turns MODEL,FIT`, `--insets
//! LOW:HIGH,...`, `--refits N`, `--along` (last indices along the line,
//! not by nearest decode) and `--no-check` (P-bits and first assignment
//! by the form, not by the error). The `Fast` effort is `--checked 1
//! --shortlist proxy:8 --settle 64`.
//!
//! The switches measured against another encoder's ideas are each off
//! unless given: `--shortlist sign:K` (partitions nearest the split at the
//! mean), `--gates` (variance and line gates before any partition),
//! `--flat V` (mode 6 straight from the extreme pixels under a variance of
//! V a pixel), `--corrected` (with `--along`: each index corrected by one
//! level where that decodes nearer), `--correlation` (modes 4 and 5 only
//! where a channel moves apart), `--packed` (extremes by whole numbers
//! with the pixel's number in their low bits), `--split` (partitions into
//! three by splitting twice), `--spans` (the spans form of the model
//! in place of the curves), `--no-floor` (no block held to the plain
//! mode 6 block), `--free` (nothing kept of alpha at 0 or 255), `--ends`
//! (alpha's ends pinned to the 0 and 255 a subset holds, the efforts'
//! own) and `--extremes` (those and every alpha of 0 or 255 kept exact). `calibrate` takes `--kinds K,...` to search
//! only those kinds' curves, and always prints the plan's curves' and the
//! spans form's regret beside the curves given.
//!
//! `planes` measures the ordered cluster fit of planes with two-bit
//! indices against the reference fit and the quick fit (`Default`'s, with
//! alpha's extremes left free, as the other two leave them), plane by
//! plane. For each sampled block it takes the predictor's best
//! `--per-mode` choices (2 unless told) of each mode with such planes that
//! it predicts for the block, every partition scored, and fits each of
//! their two-bit planes each way. It prints each fit's summed error over
//! the reference fit's in decibels, by kind of plane and class of block by
//! alpha, by size of subset and by texture, and with `--out` a row a
//! plane. With `--bits 3` it takes the planes with three-bit indices of
//! modes 0, 1 and 4 instead, and fits them the reference way, the quick
//! way, and the quick way with each search after it. `planes-time` times
//! the fits on about `--count` such planes (20,000 unless told), the least
//! of `--rounds` (5), each measurement guarded by some fixed arithmetic
//! timed beside it and taken again where that ran slow: pin it to a free
//! core; `--skip-reference` leaves the slowest fit out. `CLUSTER` is any
//! of `--kept K,...` (cuts fitted), `--polish P,...` (the searches of the
//! stored values after a fit: `none`, `roundingN` or `rounding-bitsN` (N
//! rounds at most, 4 unless told), `walk`, `channelsN` or `reference`; a
//! column for each count kept and each search; with `--quick-polish` the
//! quick fit with each search too), `--ranked
//! M` or `--ranked M,M,M,M` (cuts ranked again by their rounded endpoints,
//! 0 for none, or by size of subset: up to 4 pixels, 5 to 8, 9 to 12, 13 to
//! 16), `--settings S` (settings of the P-bits measured, those best by the
//! form; 0 for all), `--runs` (cuts only between runs of pixels alike),
//! `--axis-turns T`, `--refine` and `--level avx512|avx2|sse4.2|neon` (the
//! fit in that instruction set's lanes, which fit the same); it starts
//! from the hook's `Cluster::DEFAULT`, which scans one cut at a time.
//!
//! Threads here are the tool's own: the crate starts none. Nothing here
//! but `planes-time` is timed, so nothing else needs pinning.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

use pnblock::bc7::{Block, Choice, Mode};
use pnblock::bc7::{Encoder, Settings};
use pnblock::measure::{
    self, CHOICES, Cluster, Curve, Extremes, Form, KINDS, KNOTS, MOST_KEPT, Polish, Ranked,
    Shortlist, SubsetPlane, Tuning,
};
use pnblock::{Effort, Level, Metric, Pixels};

/// A block's sixteen pixels as RGBA, in rows from the top left.
type Rgba = [[u8; 4]; 16];

/// The error kept for a choice the oracle did not fit.
const NONE: u32 = u32::MAX;

/// A column of the tables: its heading, and a block's error under it.
type Column = (&'static str, fn(&Row) -> u32);

/// The modes the analytical encoder predicts, in the order the tables
/// give them.
const FAMILIES: [u8; 8] = [6, 5, 4, 1, 3, 7, 0, 2];

/// An image as RGBA, and whether its file had an alpha channel.
struct Image {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

fn load(path: &str) -> Result<Image, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let size = reader.output_buffer_size().ok_or("too large")?;
    let mut data = vec![0; size];
    let frame = reader.next_frame(&mut data).map_err(|e| e.to_string())?;
    let channels = frame.color_type.samples();
    let pixels = frame.width as usize * frame.height as usize;
    let mut rgba = Vec::with_capacity(4 * pixels);
    for pixel in data[..channels * pixels].chunks_exact(channels) {
        rgba.extend_from_slice(&match *pixel {
            [grey] => [grey, grey, grey, 255],
            [grey, alpha] => [grey, grey, grey, alpha],
            [red, green, blue] => [red, green, blue, 255],
            [red, green, blue, alpha] => [red, green, blue, alpha],
            _ => return Err("an unexpected count of channels".to_string()),
        });
    }
    Ok(Image {
        width: frame.width,
        height: frame.height,
        rgba,
    })
}

impl Image {
    /// The whole blocks across and down.
    fn blocks(&self) -> (u32, u32) {
        (self.width / 4, self.height / 4)
    }

    /// The block `x` across and `y` down.
    fn block(&self, x: u32, y: u32) -> Rgba {
        let mut rgba = [[0; 4]; 16];
        for (pixel, texel) in rgba.iter_mut().enumerate() {
            let (px, py) = (4 * x as usize + pixel % 4, 4 * y as usize + pixel / 4);
            let at = 4 * (py * self.width as usize + px);
            texel.copy_from_slice(&self.rgba[at..at + 4]);
        }
        rgba
    }
}

/// The name of a file without its directory.
fn name(path: &str) -> &str {
    std::path::Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(path)
}

/// A sampled block: which image it came from, and its pixels.
#[derive(Clone, Copy)]
struct Sampled {
    texture: u16,
    rgba: Rgba,
}

impl Sampled {
    fn opaque(&self) -> bool {
        self.rgba.iter().all(|texel| texel[3] == 255)
    }

    fn solid(&self) -> bool {
        self.rgba.iter().all(|texel| *texel == self.rgba[0])
    }
}

/// The blocks drawn from some images.
struct Sample {
    textures: Vec<String>,
    blocks: Vec<Sampled>,
}

impl Sample {
    fn write(&self, path: &str) -> std::io::Result<()> {
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(b"PNBSAMP1")?;
        out.write_all(&(self.textures.len() as u32).to_le_bytes())?;
        for texture in &self.textures {
            out.write_all(&(texture.len() as u32).to_le_bytes())?;
            out.write_all(texture.as_bytes())?;
        }
        out.write_all(&(self.blocks.len() as u32).to_le_bytes())?;
        for block in &self.blocks {
            out.write_all(&block.texture.to_le_bytes())?;
            out.write_all(block.rgba.as_flattened())?;
        }
        out.flush()
    }

    fn read(path: &str) -> std::io::Result<Self> {
        let mut file = BufReader::new(File::open(path)?);
        let mut word = [0u8; 4];
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        assert_eq!(&magic, b"PNBSAMP1", "not a sample file");
        let mut count = |file: &mut BufReader<File>| -> std::io::Result<usize> {
            file.read_exact(&mut word)?;
            Ok(u32::from_le_bytes(word) as usize)
        };
        let mut textures = Vec::new();
        for _ in 0..count(&mut file)? {
            let mut name = vec![0; count(&mut file)?];
            file.read_exact(&mut name)?;
            textures.push(String::from_utf8_lossy(&name).into_owned());
        }
        let mut blocks = Vec::new();
        for _ in 0..count(&mut file)? {
            let mut texture = [0u8; 2];
            file.read_exact(&mut texture)?;
            let mut rgba = [[0u8; 4]; 16];
            file.read_exact(rgba.as_flattened_mut())?;
            blocks.push(Sampled {
                texture: u16::from_le_bytes(texture),
                rgba,
            });
        }
        Ok(Self { textures, blocks })
    }
}

/// Every choice, in the order the oracle's file keeps their errors.
fn choices() -> Vec<Choice> {
    let all: Vec<Choice> = Choice::all().collect();
    assert_eq!(all.len(), Choice::COUNT);
    all
}

/// Where a choice's error is in a block's row of the oracle's file.
fn slots(all: &[Choice]) -> Vec<usize> {
    let mut slots = vec![usize::MAX; 512];
    for (slot, choice) in all.iter().enumerate() {
        slots[usize::from(choice.bits())] = slot;
    }
    slots
}

/// The oracle's errors: a row a block, an entry a choice.
struct Oracle {
    errors: Vec<[u32; Choice::COUNT]>,
}

impl Oracle {
    fn write(&self, path: &str) -> std::io::Result<()> {
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(b"PNBORAC1")?;
        out.write_all(&(self.errors.len() as u32).to_le_bytes())?;
        for row in &self.errors {
            for error in row {
                out.write_all(&error.to_le_bytes())?;
            }
        }
        out.flush()
    }

    fn read(path: &str) -> std::io::Result<Self> {
        let mut file = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        assert_eq!(&magic, b"PNBORAC1", "not an oracle file");
        let mut word = [0u8; 4];
        file.read_exact(&mut word)?;
        let mut errors = Vec::new();
        for _ in 0..u32::from_le_bytes(word) {
            let mut row = [0u32; Choice::COUNT];
            for error in &mut row {
                file.read_exact(&mut word)?;
                *error = u32::from_le_bytes(word);
            }
            errors.push(row);
        }
        Ok(Self { errors })
    }
}

/// A generator of numbers that look random: the same from the same seed,
/// on any machine.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

/// Runs `work` on each of `items`, in order, over `threads` threads.
fn spread<T: Sync, R: Send>(items: &[T], threads: usize, work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = threads.clamp(1, items.len().max(1));
    let size = items.len().div_ceil(threads).max(1);
    let mut results = Vec::with_capacity(items.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(size)
            .map(|chunk| scope.spawn(|| chunk.iter().map(&work).collect::<Vec<R>>()))
            .collect();
        for handle in handles {
            results.extend(handle.join().expect("a worker finishes"));
        }
    });
    results
}

/// PSNR in decibels for a sum of squared errors over `samples` samples.
fn psnr(error: f64, samples: f64) -> f64 {
    if error <= 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0 * 255.0 * samples / error).log10()
}

/// What a tool was told on its command line.
struct Args {
    threads: usize,
    per: usize,
    seed: u64,
    first: Option<usize>,
    out: Option<String>,
    tuning: Tuning,
    /// The kinds `calibrate` searches the curves of, a bit each.
    kinds: u32,
    /// What `lists` counts a decibel lost past the tolerance for.
    penalty: f64,
    /// The decibels `lists` lets a texture lose.
    tolerance: f64,
    /// What `lists` counts a decibel lost summed over the textures for.
    quality: f64,
    /// Whether `lists` searches the curves.
    search: bool,
    /// Whether `lists` searches the margin too.
    search_margin: bool,
    /// How many of each block's list, the first by the given curves,
    /// `lists` keeps: all where none is given.
    keep: Option<usize>,
    /// The textures `lists` searches on, by their number's lowest bit,
    /// the others held out; all where none is given.
    half: Option<u16>,
    /// The effort `images` and `exact` encode with through `Encoder`, in
    /// place of the tuning.
    effort: Option<Effort>,
    rest: Vec<String>,
}

/// Encodes `pixels` into `blocks` as `args` says: with its effort through
/// `Encoder` where one is given, and otherwise under its tuning.
fn encode_as_told(args: &Args, pixels: Pixels<'_>, blocks: &mut [u8]) -> pnblock::bc7::Report {
    match args.effort {
        Some(effort) => Encoder::new(Settings::new(effort)).encode(pixels, blocks),
        None => measure::encode(pixels, blocks, Metric::Uniform, &args.tuning),
    }
    .expect("sizes that agree")
}

/// The curves a `calibrate` run wrote to `path`: a line a curve, the
/// factor of its line and then its costs.
fn read_curves(path: &str) -> [Curve; KINDS] {
    let text = std::fs::read_to_string(path).expect("the curves are read");
    let mut curves = Tuning::PLANNED.model;
    for (curve, line) in curves.iter_mut().zip(text.lines()) {
        let numbers: Vec<f32> = line
            .split_whitespace()
            .map(|n| n.parse().expect("a number"))
            .collect();
        assert_eq!(numbers.len(), 1 + KNOTS, "a factor and a cost a knot");
        curve.line = numbers[0];
        curve.cost.copy_from_slice(&numbers[1..]);
    }
    curves
}

fn args(list: impl Iterator<Item = String>) -> Args {
    let mut args = Args {
        threads: 8,
        per: 2048,
        seed: 1,
        first: None,
        out: None,
        tuning: Tuning::DEFAULT,
        kinds: u32::MAX,
        penalty: 1000.0,
        tolerance: 0.01,
        quality: 0.0,
        search: false,
        search_margin: false,
        keep: None,
        half: None,
        effort: None,
        rest: Vec::new(),
    };
    let mut list = list.peekable();
    while let Some(arg) = list.next() {
        let mut value = |what: &str| list.next().unwrap_or_else(|| panic!("{arg} takes {what}"));
        match arg.as_str() {
            "--threads" => args.threads = value("a count").parse().expect("a count"),
            "--per" => args.per = value("a count").parse().expect("a count"),
            "--seed" => args.seed = value("a number").parse().expect("a number"),
            "--first" => args.first = Some(value("a count").parse().expect("a count")),
            "--refits" => args.tuning.refits = value("a count").parse().expect("a count"),
            "--along" => args.tuning.exact_indices = false,
            "--exact" => args.tuning.exact_indices = true,
            "--no-corrected" => args.tuning.corrected = false,
            "--settle" => args.tuning.settle = value("an error").parse().expect("an error"),
            "--gates" => args.tuning.gates = true,
            "--flat" => args.tuning.flat = value("a variance").parse().expect("a variance"),
            "--corrected" => args.tuning.corrected = true,
            "--correlation" => args.tuning.correlation = true,
            "--packed" => args.tuning.packed = true,
            "--split" => args.tuning.split = true,
            "--spans" => args.tuning.form = Form::Spans,
            "--no-floor" => args.tuning.floor = false,
            "--extremes" => args.tuning.extremes = Extremes::Exact,
            "--ends" => args.tuning.extremes = Extremes::Ends,
            "--free" => args.tuning.extremes = Extremes::Free,
            "--closed" => args.tuning.closed = true,
            "--fast" => args.tuning = Tuning::FAST,
            "--effort" => {
                args.effort = Some(match value("an effort").as_str() {
                    "fastest" => Effort::Fastest,
                    "faster" => Effort::Faster,
                    "fast" => Effort::Fast,
                    "default" => Effort::Default,
                    _ => panic!("--effort takes fastest, faster, fast or default"),
                });
            }
            "--narrow" => {
                let given = value("three errors");
                let parts: Vec<f32> = given
                    .split(',')
                    .map(|x| x.parse().expect("an error"))
                    .collect();
                args.tuning.narrow = [parts[0], parts[1], parts[2]];
            }
            "--margin" => args.tuning.margin = value("a factor").parse().expect("a factor"),
            "--margin-alpha" => {
                args.tuning.margin_alpha = value("a factor").parse().expect("a factor");
            }
            "--pin-margin" => {
                args.tuning.pin_margin = value("a factor").parse().expect("a factor");
            }
            "--alpha-weight" => {
                args.tuning.alpha_weight = value("a factor").parse().expect("a factor");
            }
            "--penalty" => args.penalty = value("a penalty").parse().expect("a penalty"),
            "--tolerance" => args.tolerance = value("decibels").parse().expect("decibels"),
            "--quality" => args.quality = value("a weight").parse().expect("a weight"),
            "--search" => args.search = true,
            "--search-margin" => args.search_margin = true,
            "--keep" => args.keep = Some(value("a count").parse().expect("a count")),
            "--half" => args.half = Some(value("0 or 1").parse().expect("0 or 1")),
            "--settle-three" => {
                args.tuning.settle_three = value("an error").parse().expect("an error");
            }
            "--settle-last" => {
                args.tuning.settle_last = value("an error").parse().expect("an error");
            }
            "--kinds" => {
                args.kinds = value("a list of kinds")
                    .split(',')
                    .map(|kind| 1u32 << kind.parse::<u32>().expect("a kind"))
                    .fold(0, |kinds, kind| kinds | kind);
            }
            "--no-check" => args.tuning.check_p = false,
            "--turns" => {
                let given = value("two counts");
                let (model, fit) = given.split_once(',').expect("two counts, as 3,4");
                args.tuning.model_turns = model.parse().expect("a count");
                args.tuning.fit_turns = fit.parse().expect("a count");
            }
            "--insets" => {
                let given = value("pairs of insets");
                let pairs: Vec<[f32; 2]> = given
                    .split(',')
                    .map(|pair| {
                        let (low, high) = pair.split_once(':').expect("a pair, as 0.1:0.1");
                        [low.parse().expect("a part"), high.parse().expect("a part")]
                    })
                    .collect();
                assert!(
                    (1..=4).contains(&pairs.len()),
                    "one to four pairs of insets"
                );
                args.tuning.inset_count = pairs.len() as u8;
                args.tuning.insets[..pairs.len()].copy_from_slice(&pairs);
            }
            "--planned" => args.tuning.model = Tuning::PLANNED.model,
            "--checked" => args.tuning.checked = value("a count").parse().expect("a count"),
            "--checked-alpha" => {
                args.tuning.checked_alpha = value("a count").parse().expect("a count");
            }
            "--modes" => {
                args.tuning.modes = value("a list of modes")
                    .split(',')
                    .map(|mode| 1u8 << mode.parse::<u8>().expect("a mode"))
                    .fold(0, |modes, mode| modes | mode);
            }
            "--shortlist" => {
                let given = value("every, shape:K or proxy:K");
                args.tuning.shortlist = match given.split_once(':') {
                    None if given == "every" => Shortlist::Every,
                    Some(("shape", count)) => Shortlist::Shape(count.parse().expect("a count")),
                    Some(("proxy", count)) => Shortlist::Proxy(count.parse().expect("a count")),
                    Some(("sign", count)) => Shortlist::Sign(count.parse().expect("a count")),
                    _ => panic!("--shortlist takes every, shape:K, proxy:K or sign:K"),
                };
            }
            "--curves" => args.tuning.model = read_curves(&value("a file of curves")),
            "--out" => args.out = Some(value("a file to write")),
            _ => args.rest.push(arg),
        }
    }
    args
}

fn sample(args: &Args) {
    let (out, files) = args.rest.split_first().expect("a file to write");
    let mut sample = Sample {
        textures: Vec::new(),
        blocks: Vec::new(),
    };
    for (index, path) in files.iter().enumerate() {
        let image = load(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        let (across, down) = image.blocks();
        let count = (across * down) as usize;
        // A shuffle of the blocks' numbers, and the first of them.
        let mut order: Vec<u32> = (0..count as u32).collect();
        let mut random = Random(args.seed ^ ((index as u64 + 1) << 32));
        for at in (1..count).rev() {
            order.swap(at, (random.next() % (at as u64 + 1)) as usize);
        }
        order.truncate(args.per.min(count));
        order.sort_unstable();
        for n in order {
            sample.blocks.push(Sampled {
                texture: index as u16,
                rgba: image.block(n % across, n / across),
            });
        }
        sample.textures.push(name(path).to_string());
    }
    sample.write(out).expect("the sample is written");
    let opaque = sample.blocks.iter().filter(|b| b.opaque()).count();
    let solid = sample.blocks.iter().filter(|b| b.solid()).count();
    println!(
        "{} blocks of {} images: {opaque} opaque, {} with alpha, {solid} of one colour",
        sample.blocks.len(),
        sample.textures.len(),
        sample.blocks.len() - opaque,
    );
}

/// The reference fit's error for `rgba` coded as each of `all`: every
/// choice for an opaque block, those of the modes that store alpha for
/// any other, and none for a block of one colour, which the encoder codes
/// by rule.
fn oracle_row(rgba: &Rgba, opaque: bool, solid: bool, all: &[Choice]) -> [u32; Choice::COUNT] {
    let encoder = Encoder::new(Settings::new(Effort::Reference));
    let pixels = Pixels::rgba8(rgba.as_flattened(), 4, 4, 16);
    let mut row = [NONE; Choice::COUNT];
    if solid {
        return row;
    }
    let mut bytes = [0u8; 16];
    for (error, &choice) in row.iter_mut().zip(all) {
        if !opaque && choice.mode().alpha_bits() == 0 {
            continue;
        }
        let report = encoder
            .job(pixels, &mut bytes)
            .choices(&[choice])
            .encode()
            .expect("sizes that agree");
        *error = u32::try_from(report.error()).expect("a block's error fits 32 bits");
    }
    row
}

fn oracle(args: &Args) {
    let [input, output] = &*args.rest else {
        panic!("a sample to read and a file to write");
    };
    let sample = Sample::read(input).expect("the sample is read");
    let all = choices();
    let blocks = &sample.blocks[..args.first.unwrap_or(usize::MAX).min(sample.blocks.len())];
    let began = Instant::now();
    let errors = spread(blocks, args.threads, |block| {
        oracle_row(&block.rgba, block.opaque(), block.solid(), &all)
    });
    let seconds = began.elapsed().as_secs_f64();
    println!(
        "{} blocks in {seconds:.1} s on {} threads: {:.2} ms a block a thread",
        blocks.len(),
        args.threads,
        1e3 * seconds * args.threads as f64 / blocks.len() as f64,
    );
    if args.first.is_none() {
        Oracle { errors }
            .write(output)
            .expect("the oracle is written");
    }
}

/// One choice of a block's list as the report needs it.
#[derive(Clone, Copy)]
struct Entry {
    choice: Choice,
    ranked: Ranked,
    /// The quick fit's error.
    quick: u32,
    /// The reference fit's error.
    reference: u32,
}

impl Entry {
    fn mode(&self) -> u8 {
        self.choice.mode().number()
    }
}

/// A block as the report needs it.
struct Row {
    texture: u16,
    opaque: bool,
    /// The predictor's list, in its order.
    list: Vec<Entry>,
    /// The least error of the quick fit of any choice of the families
    /// predicted, and of each mode's choices.
    best: u32,
    best_mode: [u32; 8],
    /// The plainest encode's error.
    plain: u32,
    /// The oracle's least error of any choice, of each mode's choices, and
    /// of the choices of the families predicted.
    least: u32,
    least_mode: [u32; 8],
    least_families: u32,
}

impl Row {
    /// The least quick-fit error of the first `k` of the list, held to
    /// the floor.
    fn first(&self, k: usize) -> u32 {
        let list = &self.list[..k.min(self.list.len())];
        list.iter()
            .map(|entry| entry.quick)
            .min()
            .unwrap_or(NONE)
            .min(self.plain)
    }

    /// The mode of the oracle's best choice: of choices as good, the one
    /// the reference effort keeps.
    fn oracle_mode(&self) -> u8 {
        [6u8, 5, 4, 1, 3, 7, 0, 2]
            .into_iter()
            .find(|&mode| self.least_mode[usize::from(mode)] == self.least)
            .unwrap_or(8)
    }

    /// The mode of the best quick fit of any choice predicted, in the
    /// order of the families.
    fn best_family(&self) -> u8 {
        FAMILIES
            .into_iter()
            .find(|&mode| self.best_mode[usize::from(mode)] == self.best)
            .unwrap_or(8)
    }
}

/// Whether `mode` is one the tuning predicts for a block that is opaque
/// or not.
fn predicted(tuning: &Tuning, mode: u8, opaque: bool) -> bool {
    let allowed = match mode {
        0..=3 => opaque,
        7 => !opaque,
        4..=6 => true,
        _ => false,
    };
    allowed && tuning.modes >> mode & 1 != 0
}

/// The list, the quick fits and the oracle's errors of each sampled block
/// that is not one colour.
fn rows(sample: &Sample, oracle: Option<&Oracle>, args: &Args) -> Vec<Row> {
    let all = choices();
    let slot = slots(&all);
    let indexed: Vec<(usize, &Sampled)> = sample.blocks.iter().enumerate().collect();
    let rows = spread(&indexed, args.threads, |&(n, block)| {
        if block.solid() {
            return None;
        }
        let opaque = block.opaque();
        // The quick fit of every choice of the families predicted.
        let mut quick = [NONE; Choice::COUNT];
        let mut best_mode = [NONE; 8];
        for (at, &choice) in all.iter().enumerate() {
            let mode = choice.mode().number();
            if predicted(&args.tuning, mode, opaque) {
                let (_, error) = measure::fit(&block.rgba, Metric::Uniform, choice, &args.tuning);
                quick[at] = u32::try_from(error).expect("a block's error fits 32 bits");
                let best = &mut best_mode[usize::from(mode)];
                *best = (*best).min(quick[at]);
            }
        }
        let none = Ranked {
            choice: all[0],
            predicted: 0.0,
            parts: [measure::Part::default(); 3],
        };
        let mut ranked = vec![none; CHOICES];
        let count = measure::rank(&block.rgba, Metric::Uniform, &args.tuning, &mut ranked);
        let errors = oracle.map(|oracle| &oracle.errors[n]);
        let list = ranked[..count]
            .iter()
            .map(|ranked| {
                let at = slot[usize::from(ranked.choice.bits())];
                Entry {
                    choice: ranked.choice,
                    ranked: *ranked,
                    quick: quick[at],
                    reference: errors.map_or(NONE, |errors| errors[at]),
                }
            })
            .collect();
        let mut least_mode = [NONE; 8];
        let mut least_families = NONE;
        if let Some(errors) = errors {
            for (error, choice) in errors.iter().zip(&all) {
                let mode = choice.mode().number();
                let least = &mut least_mode[usize::from(mode)];
                *least = (*least).min(*error);
                if predicted(&args.tuning, mode, opaque) {
                    least_families = least_families.min(*error);
                }
            }
        }
        Some(Row {
            texture: block.texture,
            opaque,
            list,
            best: best_mode.iter().copied().min().unwrap_or(NONE),
            best_mode,
            plain: measure::plain(&block.rgba, Metric::Uniform).1 as u32,
            least: least_mode.iter().copied().min().unwrap_or(NONE),
            least_mode,
            least_families,
        })
    });
    rows.into_iter().flatten().collect()
}

fn sum(rows: &[&Row], of: impl Fn(&Row) -> u32) -> f64 {
    rows.iter().map(|row| f64::from(of(row))).sum()
}

/// A ratio of two summed errors as decibels: how far the first is over
/// the second.
fn decibels(over: f64, under: f64) -> f64 {
    if under <= 0.0 {
        return if over <= 0.0 { 0.0 } else { f64::INFINITY };
    }
    10.0 * (over / under).log10()
}

/// The columns of the tables of what is encoded, the best first.
const COLUMNS: [Column; 10] = [
    ("Quick, first", |row| row.first(1)),
    ("best of 2", |row| row.first(2)),
    ("of 3", |row| row.first(3)),
    ("of 4", |row| row.first(4)),
    ("of 8", |row| row.first(8)),
    ("of list", |row| row.first(usize::MAX)),
    ("of families", |row| row.best.min(row.plain)),
    ("Reference, first", |row| row.list[0].reference),
    ("of families", |row| row.least_families),
    ("Oracle", |row| row.least),
];

/// The tables for one class of blocks.
#[expect(clippy::too_many_lines, reason = "a table after a table")]
fn tables(title: &str, rows: &[&Row], channels: f64) {
    if rows.is_empty() {
        return;
    }
    let samples = channels * 16.0 * rows.len() as f64;
    println!("\n## {title}: {} blocks\n", rows.len());
    let least = sum(rows, |row| row.least);
    println!("| What is encoded | Squared error | PSNR | dB to the oracle |");
    println!("|---|---|---|---|");
    for (label, of) in COLUMNS {
        let error = sum(rows, of);
        println!(
            "| {label} | {error:.0} | {:.2} | {:+.2} |",
            psnr(error, samples),
            -decibels(error, least),
        );
    }

    let first = sum(rows, |row| row.list[0].quick);
    let listed = sum(rows, |row| row.first(usize::MAX));
    let best = sum(rows, |row| row.best);
    let on_first = sum(rows, |row| row.list[0].reference);
    let families = sum(rows, |row| row.least_families);
    println!("\nRegret, as squared error and as decibels of this class's PSNR:\n");
    println!("| Regret | Squared error | dB |");
    println!("|---|---|---|");
    let regret = |label: &str, over: f64, under: f64| {
        println!(
            "| {label} | {:.0} | {:.3} |",
            over - under,
            decibels(over, under)
        );
    };
    regret(
        "Prediction: first choice against the best of the families, quick fit",
        first,
        best,
    );
    regret(
        "Shortlist: best of the list against the best of the families, quick fit",
        listed,
        best,
    );
    regret(
        "Fitting: quick against reference, on the first choice",
        first,
        on_first,
    );
    regret(
        "Families: the families' best against every choice's, reference fit",
        families,
        least,
    );
    regret(
        "All of it: quick fit of the first choice against the oracle",
        first,
        least,
    );

    println!("\nBy family. The first choice's: blocks, its fits and the best there was. The");
    println!("family's: its first choice in the list, by the quick and the reference fit,");
    println!("and the model's prediction against the quick fit:\n");
    println!(
        "| Mode | First in blocks | Quick | Best | Prediction regret, dB | Family's first: quick | reference | Fitting regret, dB | Predicted / quick, median | Oracle's best, blocks | Quick's best, blocks |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for mode in FAMILIES {
        let of: Vec<&Row> = rows
            .iter()
            .copied()
            .filter(|row| row.list[0].mode() == mode)
            .collect();
        let entries: Vec<&Entry> = rows
            .iter()
            .filter_map(|row| row.list.iter().find(|entry| entry.mode() == mode))
            .collect();
        if entries.is_empty() {
            continue;
        }
        let quick = sum(&of, |row| row.list[0].quick);
        let best = sum(&of, |row| row.best);
        let family_quick: f64 = entries.iter().map(|e| f64::from(e.quick)).sum();
        let family_reference: f64 = entries.iter().map(|e| f64::from(e.reference)).sum();
        let mut ratios: Vec<f64> = entries
            .iter()
            .map(|e| (f64::from(e.ranked.predicted) + 1.0) / (f64::from(e.quick) + 1.0))
            .collect();
        ratios.sort_by(f64::total_cmp);
        let oracle = rows.iter().filter(|row| row.oracle_mode() == mode).count();
        let ours = rows.iter().filter(|row| row.best_family() == mode).count();
        println!(
            "| {mode} | {} | {quick:.0} | {best:.0} | {:.3} | {family_quick:.0} | {family_reference:.0} | {:.3} | {:.3} | {oracle} | {ours} |",
            of.len(),
            decibels(quick, best),
            decibels(family_quick, family_reference),
            ratios[ratios.len() / 2],
        );
    }
    let others = rows
        .iter()
        .filter(|row| matches!(row.oracle_mode(), 0 | 2))
        .count();
    println!("\nThe oracle takes modes 0 and 2, which are not predicted, for {others} blocks.");

    println!("\nThe first choice's family against the family of the best quick fit (blocks):\n");
    println!(
        "| First \\ best | {} |",
        FAMILIES.map(|m| m.to_string()).join(" | ")
    );
    println!("|---|{}", "---|".repeat(FAMILIES.len()));
    for first in FAMILIES {
        let cells: Vec<String> = FAMILIES
            .iter()
            .map(|&best| {
                rows.iter()
                    .filter(|row| row.list[0].mode() == first && row.best_family() == best)
                    .count()
                    .to_string()
            })
            .collect();
        if cells.iter().any(|cell| cell != "0") {
            println!("| {first} | {} |", cells.join(" | "));
        }
    }

    let mut places = [0usize; 8];
    let labels = ["1", "2", "3", "4", "5-8", "9-16", "17+", "not listed"];
    for row in rows {
        let place = row.list.iter().position(|entry| entry.quick == row.best);
        let bin = match place {
            Some(place @ 0..=3) => place,
            Some(4..=7) => 4,
            Some(8..=15) => 5,
            Some(_) => 6,
            None => 7,
        };
        places[bin] += 1;
    }
    println!("\nWhere the best quick fit of the families stands in the list:\n");
    println!("| Place | {} |", labels.join(" | "));
    println!("|---|{}", "---|".repeat(labels.len()));
    let cells: Vec<String> = places
        .iter()
        .map(|count| format!("{:.1}%", 100.0 * *count as f64 / rows.len() as f64))
        .collect();
    println!("| Blocks | {} |", cells.join(" | "));

    let floor = rows
        .iter()
        .filter(|row| row.plain < row.list[0].quick)
        .count();
    println!(
        "\nThe plainest mode 6 beats the quick fit of the first choice on {floor} blocks ({:.2}%).",
        100.0 * floor as f64 / rows.len() as f64,
    );
}

/// The table of PSNR an image, over the image's sampled blocks, those of
/// one colour counted as exact; and each column's median, tenth
/// percentile and mean over the images without alpha and those with.
fn textures(sample: &Sample, rows: &[Row]) {
    println!("\n## By image\n");
    println!("PSNR over the image's sampled blocks, in every channel the image has (three");
    println!("without alpha, four with). The quick fits are held to the plainest mode 6.\n");
    let heads: Vec<&str> = COLUMNS.iter().map(|c| c.0).collect();
    println!("| Image | Blocks | Opaque | {} |", heads.join(" | "));
    println!("|---|---|---|{}", "---|".repeat(COLUMNS.len()));
    let mut classes: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
    for (index, name) in sample.textures.iter().enumerate() {
        let all = sample
            .blocks
            .iter()
            .filter(|b| usize::from(b.texture) == index);
        let (count, alpha) = all.fold((0usize, false), |(count, alpha), block| {
            (count + 1, alpha || !block.opaque())
        });
        let of: Vec<&Row> = rows
            .iter()
            .filter(|r| usize::from(r.texture) == index)
            .collect();
        let samples = if alpha { 4.0 } else { 3.0 } * 16.0 * count as f64;
        let scores: Vec<f64> = COLUMNS
            .iter()
            .map(|c| psnr(sum(&of, c.1), samples))
            .collect();
        let cells: Vec<String> = scores.iter().map(|s| format!("{s:.2}")).collect();
        let opaque = of.iter().filter(|row| row.opaque).count();
        println!("| {name} | {count} | {opaque} | {} |", cells.join(" | "));
        classes[usize::from(alpha)].push(scores);
    }
    for (label, class) in ["without alpha", "with alpha"].iter().zip(&classes) {
        if class.is_empty() {
            continue;
        }
        println!("\nImages {label}: {}\n", class.len());
        println!("| | {} |", heads.join(" | "));
        println!("|---|{}", "---|".repeat(COLUMNS.len()));
        let mut lines = [Vec::new(), Vec::new(), Vec::new()];
        for column in 0..COLUMNS.len() {
            let mut all: Vec<f64> = class.iter().map(|scores| scores[column]).collect();
            all.sort_by(f64::total_cmp);
            let tenth = all[((all.len() as f64 * 0.1).ceil() as usize).max(1) - 1];
            let finite: Vec<f64> = all.iter().copied().filter(|s| s.is_finite()).collect();
            let mean = finite.iter().sum::<f64>() / finite.len().max(1) as f64;
            lines[0].push(format!("{:.2}", all[all.len() / 2]));
            lines[1].push(format!("{tenth:.2}"));
            lines[2].push(format!("{mean:.2}"));
        }
        println!("| Median | {} |", lines[0].join(" | "));
        println!("| 10th percentile | {} |", lines[1].join(" | "));
        println!("| Mean | {} |", lines[2].join(" | "));
    }
}

fn report(args: &Args) {
    let [input, oracle] = &*args.rest else {
        panic!("a sample and its oracle to read");
    };
    let sample = Sample::read(input).expect("the sample is read");
    let oracle = Oracle::read(oracle).expect("the oracle is read");
    assert_eq!(
        oracle.errors.len(),
        sample.blocks.len(),
        "an oracle of another sample"
    );
    let rows = rows(&sample, Some(&oracle), args);
    println!(
        "# Regret: {} blocks of {} images, {} of one colour left out\n",
        sample.blocks.len(),
        sample.textures.len(),
        sample.blocks.len() - rows.len(),
    );
    let tuning = &args.tuning;
    println!(
        "Modes {:08b}, shortlist {:?}, settle {}, checked {}, fit: {} insets, {} refits, exact {}, check {}; curves {}",
        tuning.modes,
        tuning.shortlist,
        tuning.settle,
        tuning.checked,
        tuning.inset_count,
        tuning.refits,
        tuning.exact_indices,
        tuning.check_p,
        if tuning.model == Tuning::PLANNED.model {
            "the plan's"
        } else if tuning.model == Tuning::DEFAULT.model {
            "the encoder's"
        } else {
            "given"
        },
    );
    let opaque: Vec<&Row> = rows.iter().filter(|row| row.opaque).collect();
    let other: Vec<&Row> = rows.iter().filter(|row| !row.opaque).collect();
    tables("Opaque blocks (PSNR over three channels)", &opaque, 3.0);
    tables("Blocks with alpha (PSNR over four channels)", &other, 4.0);
    textures(&sample, &rows);
}

/// A part of a choice as the search for the curves reads it.
type Feature = (u8, f32, f32, f32);

/// What the search for the curves needs of a block: each choice's parts
/// and its quick fit, and the best quick fit there was.
struct Case {
    /// For each choice: each part's kind (`u8::MAX` for none), pixels,
    /// what no line reaches and spread; the quick fit's error; and what
    /// the spans form predicts, where the rows were ranked under it.
    choices: Vec<([Feature; 3], u32, f32)>,
    best: u32,
}

fn cases(rows: &[&Row]) -> Vec<Case> {
    rows.iter()
        .map(|row| Case {
            choices: row
                .list
                .iter()
                .map(|entry| {
                    let parts = entry.ranked.parts.map(|part| {
                        if part.n == 0.0 {
                            (u8::MAX, 0.0, 0.0, 0.0)
                        } else {
                            let line = (part.trace - part.l1) / part.n;
                            (part.kind, part.n, line, part.l1 / (part.n * part.n))
                        }
                    });
                    let spans = entry.ranked.parts.iter().map(measure::Part::by_spans).sum();
                    (parts, entry.quick, spans)
                })
                .collect(),
            best: row.best,
        })
        .collect()
}

/// The prediction regret of `cases` under `model`, over `threads`
/// threads: the quick fit's error of the choice the curves put first,
/// less the best quick fit there was, summed.
fn regret_of(cases: &[Case], model: &[Curve; KINDS], threads: usize) -> f64 {
    let size = cases.len().div_ceil(threads.max(1)).max(1);
    let parts: Vec<f64> = std::thread::scope(|scope| {
        let handles: Vec<_> = cases
            .chunks(size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut regret = 0.0;
                    for case in chunk {
                        let mut first = (f32::INFINITY, NONE);
                        for (parts, quick, _) in &case.choices {
                            let mut predicted = 0.0;
                            for &(kind, n, line, spread) in parts {
                                if kind != u8::MAX {
                                    let curve = &model[usize::from(kind)];
                                    predicted += curve.line * line + n * curve.at(spread);
                                }
                            }
                            if predicted < first.0 {
                                first = (predicted, *quick);
                            }
                        }
                        regret += f64::from(first.1) - f64::from(case.best);
                    }
                    regret
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a worker finishes"))
            .collect()
    });
    parts.iter().sum()
}

/// The prediction regret of `cases` under the spans form: as
/// [`regret_of`], the choice first by what the spans form predicts.
fn regret_by_spans(cases: &[Case]) -> f64 {
    let mut regret = 0.0;
    for case in cases {
        let mut first = (f32::INFINITY, NONE);
        for &(_, quick, spans) in &case.choices {
            if spans < first.0 {
                first = (spans, quick);
            }
        }
        regret += f64::from(first.1) - f64::from(case.best);
    }
    regret
}

/// The curves found by a search from `start` for the least prediction
/// regret over `cases`: each kind's curve as a whole, its line's factor
/// and each of its costs in turn, multiplied or divided by a factor that
/// narrows, a change kept where the regret falls. The costs a kind's
/// cases never read are left alone.
fn search(cases: &[Case], start: &[Curve; KINDS], kinds: u32, threads: usize) -> [Curve; KINDS] {
    let mut read = [[false; KNOTS]; KINDS];
    for case in cases {
        for (parts, _, _) in &case.choices {
            for &(kind, _, _, spread) in parts {
                if kind != u8::MAX {
                    let (at, _) = knot(spread);
                    read[usize::from(kind)][at] = true;
                    read[usize::from(kind)][at + 1] = true;
                }
            }
        }
    }
    let mut model = *start;
    let mut least = regret_of(cases, &model, threads);
    for factor in [1.5f32, 1.2, 1.08, 1.03] {
        for _ in 0..3 {
            let mut moved = false;
            for kind in (0..KINDS).filter(|kind| kinds >> kind & 1 != 0) {
                // The whole curve, the line, then each cost.
                for what in 0..KNOTS + 2 {
                    if what >= 2 && !read[kind][what - 2] {
                        continue;
                    }
                    for scale in [factor, 1.0 / factor] {
                        let mut trial = model;
                        let curve = &mut trial[kind];
                        match what {
                            0 => curve.cost.iter_mut().for_each(|cost| *cost *= scale),
                            1 => curve.line *= scale,
                            at => curve.cost[at - 2] *= scale,
                        }
                        let regret = regret_of(cases, &trial, threads);
                        if regret < least {
                            least = regret;
                            model = trial;
                            moved = true;
                            break;
                        }
                    }
                }
            }
            if !moved {
                break;
            }
        }
    }
    model
}

/// Between which two entries of a curve `spread` lies, and how far toward
/// the second: as `Curve::at` reads it.
fn knot(spread: f32) -> (usize, f64) {
    if spread < 0.125 {
        return (0, f64::from(spread * 8.0));
    }
    let bits = spread.to_bits();
    let knot = (bits >> 23) as usize - 124 + 1;
    if knot >= KNOTS - 1 {
        return (KNOTS - 2, 1.0);
    }
    let part = f32::from_bits(bits & 0x007F_FFFF | 0x3F80_0000) - 1.0;
    (knot, f64::from(part))
}

fn calibrate(args: &Args) {
    let [input] = &*args.rest else {
        panic!("a sample to read");
    };
    let sample = Sample::read(input).expect("the sample is read");
    // Every partition is scored, so that every choice has its parts, in
    // every block, and the spans taken, for that form's regret beside the
    // curves'. No gate keeps any choice off.
    let args = Args {
        tuning: Tuning {
            shortlist: Shortlist::Every,
            settle: 0.0,
            gates: false,
            correlation: false,
            settle_last: 0.0,
            split: false,
            form: Form::Spans,
            ..args.tuning
        },
        rest: Vec::new(),
        out: args.out.clone(),
        ..*args
    };
    let rows = rows(&sample, None, &args);
    let all: Vec<&Row> = rows.iter().collect();
    let halves: [Vec<&Row>; 2] = [0, 1].map(|half| {
        all.iter()
            .copied()
            .filter(|r| r.texture % 2 == half)
            .collect()
    });
    let threads = args.threads;
    let whole = cases(&all);
    let half_cases = [cases(&halves[0]), cases(&halves[1])];
    let total = |cases: &[Case]| cases.iter().map(|case| f64::from(case.best)).sum::<f64>();
    let describe = |label: &str, fit: &[Case], test: &[Case], model: Option<&[Curve; KINDS]>| {
        let (a, b) = match model {
            Some(model) => (
                regret_of(fit, model, threads),
                regret_of(test, model, threads),
            ),
            None => (regret_by_spans(fit), regret_by_spans(test)),
        };
        println!(
            "| {label} | {:.0} ({:.3} dB) | {:.0} ({:.3} dB) |",
            a,
            decibels(total(fit) + a, total(fit)),
            b,
            decibels(total(test) + b, total(test)),
        );
    };
    let start = args.tuning.model;
    for (fit, test) in [(0usize, 1usize), (1, 0)] {
        println!(
            "\nSearched on the {} images ({} blocks), tested on the others ({} blocks).\n",
            if fit == 0 {
                "even-numbered"
            } else {
                "odd-numbered"
            },
            halves[fit].len(),
            halves[test].len()
        );
        println!("| Curves | Prediction regret searched on | tested on |");
        println!("|---|---|---|");
        describe(
            "The plan's",
            &half_cases[fit],
            &half_cases[test],
            Some(&Tuning::PLANNED.model),
        );
        describe("Spans form", &half_cases[fit], &half_cases[test], None);
        describe(
            "As given",
            &half_cases[fit],
            &half_cases[test],
            Some(&start),
        );
        let model = search(&half_cases[fit], &start, args.kinds, threads);
        describe(
            "Searched",
            &half_cases[fit],
            &half_cases[test],
            Some(&model),
        );
    }

    let model = search(&whole, &start, args.kinds, threads);
    println!("\nSearched on every image:\n");
    println!("| Curves | Prediction regret | |");
    println!("|---|---|---|");
    describe("The plan's", &whole, &[], Some(&Tuning::PLANNED.model));
    describe("Spans form", &whole, &[], None);
    describe("As given", &whole, &[], Some(&start));
    describe("Searched", &whole, &[], Some(&model));
    println!("\n```rust");
    for curve in &model {
        let costs: Vec<String> = curve.cost.iter().map(|c| format!("{c:.4}")).collect();
        println!(
            "Curve {{ line: {:.4}, cost: [{}] }},",
            curve.line,
            costs.join(", ")
        );
    }
    println!("```");
    if let Some(out) = &args.out {
        let mut text = String::new();
        for curve in &model {
            let costs: Vec<String> = curve.cost.iter().map(f32::to_string).collect();
            text += &curve.line.to_string();
            text.push(' ');
            text += &costs.join(" ");
            text.push('\n');
        }
        std::fs::write(out, text).expect("the curves are written");
    }
}

/// One choice of a block as the search of the lists reads it: its mode,
/// its parts, and its quick fit's error, all of it and alpha's.
#[derive(Clone, Copy)]
struct Listed {
    mode: u8,
    parts: [Feature; 3],
    quick: u32,
    alpha: u32,
}

/// A block as the search of the lists reads it: every choice the
/// predictor lists for it with every partition scored and nothing
/// settled, each fitted.
struct Lists {
    texture: u16,
    opaque: bool,
    choices: Vec<Listed>,
}

/// What decides how many of a list an encode fits, from its tuning.
#[derive(Clone, Copy)]
struct Rules {
    checked: usize,
    checked_alpha: usize,
    narrow: [f32; 3],
    margin: f32,
    margin_alpha: f32,
    settle: f32,
    settle_three: f32,
    settle_last: f32,
}

impl Rules {
    fn of(tuning: &Tuning) -> Self {
        Self {
            checked: usize::from(tuning.checked).clamp(1, Tuning::MOST_CHECKED),
            checked_alpha: if tuning.checked_alpha == 0 {
                usize::from(tuning.checked)
            } else {
                usize::from(tuning.checked_alpha)
            }
            .clamp(1, Tuning::MOST_CHECKED),
            narrow: tuning.narrow,
            margin: tuning.margin,
            margin_alpha: tuning.margin_alpha,
            settle: tuning.settle,
            settle_three: tuning.settle_three,
            settle_last: tuning.settle_last,
        }
    }
}

/// Writes `lists` to `path`.
fn write_lists(path: &str, lists: &[Lists]) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(b"PNBLIST2")?;
    out.write_all(&(lists.len() as u32).to_le_bytes())?;
    for case in lists {
        out.write_all(&case.texture.to_le_bytes())?;
        out.write_all(&[u8::from(case.opaque)])?;
        out.write_all(&(case.choices.len() as u16).to_le_bytes())?;
        for choice in &case.choices {
            out.write_all(&[choice.mode])?;
            out.write_all(&choice.quick.to_le_bytes())?;
            out.write_all(&choice.alpha.to_le_bytes())?;
            for &(kind, n, line, spread) in &choice.parts {
                out.write_all(&[kind, n as u8])?;
                out.write_all(&line.to_le_bytes())?;
                out.write_all(&spread.to_le_bytes())?;
            }
        }
    }
    out.flush()
}

/// Reads what [`write_lists`] wrote.
fn read_lists(path: &str) -> std::io::Result<Vec<Lists>> {
    let mut file = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)?;
    assert_eq!(&magic, b"PNBLIST2", "not a file of lists");
    let mut take = |count: usize| -> std::io::Result<[u8; 4]> {
        let mut bytes = [0u8; 4];
        file.read_exact(&mut bytes[..count])?;
        Ok(bytes)
    };
    let count = u32::from_le_bytes(take(4)?) as usize;
    let mut lists = Vec::with_capacity(count);
    for _ in 0..count {
        let texture = u16::from_le_bytes(take(2)?[..2].try_into().expect("two bytes"));
        let opaque = take(1)?[0] != 0;
        let choices = u16::from_le_bytes(take(2)?[..2].try_into().expect("two bytes"));
        let mut listed = Vec::with_capacity(usize::from(choices));
        for _ in 0..choices {
            let mode = take(1)?[0];
            let quick = u32::from_le_bytes(take(4)?);
            let alpha = u32::from_le_bytes(take(4)?);
            let mut parts = [(u8::MAX, 0.0, 0.0, 0.0); 3];
            for part in &mut parts {
                let head = take(2)?;
                let line = f32::from_le_bytes(take(4)?);
                let spread = f32::from_le_bytes(take(4)?);
                *part = (head[0], f32::from(head[1]), line, spread);
            }
            listed.push(Listed {
                mode,
                parts,
                quick,
                alpha,
            });
        }
        lists.push(Lists {
            texture,
            opaque,
            choices: listed,
        });
    }
    Ok(lists)
}

/// Every choice the predictor lists for each sampled block not of one
/// colour, every partition scored and nothing settled, each with its parts
/// and its quick fit's error, all of it and alpha's.
fn make_lists(sample: &Sample, args: &Args) -> Vec<Lists> {
    let tuning = Tuning {
        shortlist: Shortlist::Every,
        settle: 0.0,
        settle_three: 0.0,
        settle_last: 0.0,
        gates: false,
        correlation: false,
        form: Form::Curves,
        ..args.tuning
    };
    let blocks: Vec<&Sampled> = sample
        .blocks
        .iter()
        .filter(|block| !block.solid())
        .collect();
    spread(&blocks, args.threads, |block| {
        let none = Ranked {
            choice: Choice::all().next().expect("a choice"),
            predicted: 0.0,
            parts: [measure::Part::default(); 3],
        };
        let mut ranked = vec![none; CHOICES];
        let count = measure::rank(&block.rgba, Metric::Uniform, &tuning, &mut ranked);
        let count = count.min(args.keep.unwrap_or(CHOICES));
        let choices = ranked[..count]
            .iter()
            .map(|ranked| {
                let (bytes, quick) =
                    measure::fit(&block.rgba, Metric::Uniform, ranked.choice, &tuning);
                let decoded = Block::parse(&bytes).expect("a block the fit made").decode();
                let alpha: u64 = decoded
                    .iter()
                    .zip(&block.rgba)
                    .map(|(decoded, texel)| u64::from(decoded[3].abs_diff(texel[3])).pow(2))
                    .sum();
                Listed {
                    mode: ranked.choice.mode().number(),
                    parts: ranked.parts.map(|part| {
                        if part.n == 0.0 {
                            (u8::MAX, 0.0, 0.0, 0.0)
                        } else {
                            let line = (part.trace - part.l1) / part.n;
                            (part.kind, part.n, line, part.l1 / (part.n * part.n))
                        }
                    }),
                    quick: u32::try_from(quick).expect("a block's error fits 32 bits"),
                    alpha: u32::try_from(alpha).expect("a block's error fits 32 bits"),
                }
            })
            .collect();
        Lists {
            texture: block.texture,
            opaque: block.opaque(),
            choices,
        }
    })
}

/// What an encode's list leaves of a block or of a texture: the colour's
/// and alpha's error of the choice kept, that over the least of any choice
/// listed, and roughly what fitting the list costs.
#[derive(Clone, Copy, Default)]
struct Left {
    color: f64,
    alpha: f64,
    regret: f64,
    cost: f64,
}

impl Left {
    fn add(&mut self, other: &Self) {
        self.color += other.color;
        self.alpha += other.alpha;
        self.regret += other.regret;
        self.cost += other.cost;
    }
}

/// What a choice's planes cost to fit, roughly, by its mode, in a block
/// with alpha and in an opaque one: a plane of one channel 60, two 90,
/// three 130 and four 200; and 20 a choice.
const COST: [[f32; 2]; 8] = [
    [410.0, 410.0],
    [280.0, 280.0],
    [410.0, 410.0],
    [280.0, 280.0],
    [210.0, 180.0],
    [210.0, 180.0],
    [220.0, 150.0],
    [420.0, 420.0],
];

/// The part of a choice's planes an encode fits before it gives the choice
/// up, by its error over the best so far: measured on the forty textures'
/// sample, in `Default`'s order of planes.
fn fitted_part(ratio: f32) -> f32 {
    match ratio {
        r if r < 1.0 => 1.0,
        r if r < 1.1 => 0.968,
        r if r < 1.25 => 0.921,
        r if r < 1.5 => 0.845,
        r if r < 2.0 => 0.772,
        r if r < 3.0 => 0.715,
        _ => 0.71,
    }
}

/// What `case` leaves under `model` and `rules`. `predicted` is room for
/// the predictions.
fn left_of(
    case: &Lists,
    model: &[Curve; KINDS],
    rules: &Rules,
    predicted: &mut Vec<(f32, usize)>,
) -> Left {
    predicted.clear();
    let mut six = f32::INFINITY;
    let mut least = u32::MAX;
    for (at, choice) in case.choices.iter().enumerate() {
        let mut sum = 0.0;
        for &(kind, n, line, spread) in &choice.parts {
            if kind != u8::MAX {
                let curve = &model[usize::from(kind)];
                sum += curve.line * line + n * curve.at(spread);
            }
        }
        if choice.mode == 6 {
            six = sum;
        }
        least = least.min(choice.quick);
        predicted.push((sum, at));
    }
    let mode = |at: usize| case.choices[at].mode;
    // Partitions are scored only where mode 6 is predicted at or over the
    // settle, and into three only where nothing else is predicted under
    // their own and no list is full of choices predicted under the last's.
    let settled = six < rules.settle;
    predicted.retain(|&(_, at)| !settled || matches!(mode(at), 4..=6));
    let checked = if case.opaque {
        rules.checked
    } else {
        rules.checked_alpha
    };
    let others = predicted
        .iter()
        .filter(|&&(_, at)| mode(at) != 0 && mode(at) != 2)
        .map(|&(sum, _)| sum);
    let lowest = others.clone().fold(f32::INFINITY, f32::min);
    let low = others.filter(|&sum| sum < rules.settle_last).count();
    if lowest < rules.settle_three || low >= checked {
        predicted.retain(|&(_, at)| mode(at) != 0 && mode(at) != 2);
    }
    let size = checked.min(predicted.len());
    if size == 0 {
        return Left::default();
    }
    let order = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    predicted.select_nth_unstable_by(size - 1, order);
    let list = &mut predicted[..size];
    list.sort_by(order);
    let best = list[0].0;
    let mut most = size;
    for (fewer, &under) in rules.narrow.iter().enumerate() {
        if best < under {
            most = most.min(3 - fewer);
        }
    }
    let margin = if case.opaque {
        rules.margin
    } else {
        rules.margin_alpha
    };
    if margin > 0.0 {
        let bar = margin * best;
        let mut within = 1;
        while within < most && list[within].0 <= bar {
            within += 1;
        }
        most = within;
    }
    let mut kept = &case.choices[list[0].1];
    let full = |choice: &Listed| COST[usize::from(choice.mode & 7)][usize::from(case.opaque)];
    let mut cost = full(kept);
    for &(_, at) in &list[1..most] {
        let choice = &case.choices[at];
        let ratio = (choice.quick as f32 + 1.0) / (kept.quick as f32 + 1.0);
        cost += full(choice) * fitted_part(ratio);
        if choice.quick < kept.quick {
            kept = choice;
        }
    }
    Left {
        color: f64::from(kept.quick - kept.alpha),
        alpha: f64::from(kept.alpha),
        regret: f64::from(kept.quick - least),
        cost: f64::from(cost) / 100.0,
    }
}

/// What every case leaves, summed by texture, over `threads` threads.
fn left_by_texture(
    cases: &[Lists],
    model: &[Curve; KINDS],
    rules: &Rules,
    textures: usize,
    threads: usize,
) -> Vec<Left> {
    let size = cases.len().div_ceil(threads.max(1)).max(1);
    let parts: Vec<Vec<Left>> = std::thread::scope(|scope| {
        let handles: Vec<_> = cases
            .chunks(size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut by = vec![Left::default(); textures];
                    let mut predicted = Vec::new();
                    for case in chunk {
                        let left = left_of(case, model, rules, &mut predicted);
                        by[usize::from(case.texture)].add(&left);
                    }
                    by
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a worker finishes"))
            .collect()
    });
    let mut by = vec![Left::default(); textures];
    for part in parts {
        for (by, part) in by.iter_mut().zip(&part) {
            by.add(part);
        }
    }
    by
}

/// How a search of the lists weighs what it finds.
#[derive(Clone, Copy)]
struct Weighing {
    /// What a decibel of any texture's loss past the tolerance counts.
    penalty: f64,
    /// The decibels each texture may lose for free.
    tolerance: f64,
    /// What a decibel of loss summed over every texture counts, for gains.
    quality: f64,
}

/// The lists' tally under `model` and `rules`, against what `base`
/// leaves: the score a search minimises, and a line of figures.
struct Tally {
    score: f64,
    line: String,
}

/// Decibels `now` is over `then`, a texture's errors: 0 where both are
/// nothing.
fn loss(now: f64, then: f64) -> f64 {
    if now <= 0.0 && then <= 0.0 {
        0.0
    } else {
        10.0 * ((now + 1.0) / (then + 1.0)).log10()
    }
}

fn tally(
    cases: &[Lists],
    base: &[Left],
    opaque: &[bool],
    model: &[Curve; KINDS],
    rules: &Rules,
    weighing: &Weighing,
    threads: usize,
) -> Tally {
    let by = left_by_texture(cases, model, rules, base.len(), threads);
    let cost: f64 = by.iter().map(|left| left.cost).sum::<f64>() / cases.len().max(1) as f64;
    let (mut over, mut summed, mut worst, mut past) = (0.0, [0.0; 3], [0f64; 3], 0);
    for (t, (now, then)) in by.iter().zip(base).enumerate() {
        let mut losses = vec![(usize::from(!opaque[t]), loss(now.color, then.color))];
        if !opaque[t] {
            losses.push((2, loss(now.alpha, then.alpha)));
        }
        for (class, loss) in losses {
            summed[class] += loss;
            worst[class] = worst[class].max(loss);
            if loss > weighing.tolerance {
                over += loss - weighing.tolerance;
                past += 1;
            }
        }
    }
    let total = |field: fn(&Left) -> f64, of: &[Left]| of.iter().map(field).sum::<f64>();
    let regret = total(|left| left.regret, &by);
    let score = cost + weighing.penalty * over + weighing.quality * summed.iter().sum::<f64>();
    Tally {
        score,
        line: format!(
            "| {:.3} | {:+.3} / {:+.3} / {:+.3} | {:.3} / {:.3} / {:.3} | {past} | {:.0} |",
            cost, summed[0], summed[1], summed[2], worst[0], worst[1], worst[2], regret,
        ),
    }
}

/// The curves, and the margin where `margin` says, found by a search from
/// `start` for the least score: each kind's curve, its line's factor and
/// each of its costs, multiplied or divided by a factor that narrows, a
/// change kept where the score falls.
#[expect(
    clippy::too_many_arguments,
    reason = "the cases, what they are held to, and how the search goes"
)]
fn search_lists(
    cases: &[Lists],
    base: &[Left],
    opaque: &[bool],
    start: &[Curve; KINDS],
    rules: &Rules,
    weighing: &Weighing,
    kinds: u32,
    margin: bool,
    threads: usize,
) -> ([Curve; KINDS], Rules) {
    let mut read = [[false; KNOTS]; KINDS];
    for case in cases {
        for choice in &case.choices {
            for &(kind, _, _, spread) in &choice.parts {
                if kind != u8::MAX {
                    let (at, _) = knot(spread);
                    read[usize::from(kind)][at] = true;
                    read[usize::from(kind)][at + 1] = true;
                }
            }
        }
    }
    let score = |model: &[Curve; KINDS], rules: &Rules| {
        tally(cases, base, opaque, model, rules, weighing, threads).score
    };
    let (mut model, mut rules) = (*start, *rules);
    let mut least = score(&model, &rules);
    for factor in [1.5f32, 1.2, 1.08, 1.03] {
        for _ in 0..3 {
            let mut moved = false;
            // The margin and each error the list narrows under, as far as
            // each goes each way.
            for which in 0..4 {
                for scale in [factor, 1.0 / factor] {
                    if !margin {
                        break;
                    }
                    loop {
                        let mut trial = rules;
                        match which {
                            0 => trial.margin *= scale,
                            at => trial.narrow[at - 1] *= scale,
                        }
                        let tried = score(&model, &trial);
                        if tried >= least {
                            break;
                        }
                        (least, rules, moved) = (tried, trial, true);
                    }
                }
            }
            for kind in (0..KINDS).filter(|kind| kinds >> kind & 1 != 0) {
                for what in 0..KNOTS + 2 {
                    if what >= 2 && !read[kind][what - 2] {
                        continue;
                    }
                    for scale in [factor, 1.0 / factor] {
                        let mut trial = model;
                        let curve = &mut trial[kind];
                        match what {
                            0 => curve.cost.iter_mut().for_each(|cost| *cost *= scale),
                            1 => curve.line *= scale,
                            at => curve.cost[at - 2] *= scale,
                        }
                        let tried = score(&trial, &rules);
                        if tried < least {
                            (least, model, moved) = (tried, trial, true);
                            break;
                        }
                    }
                }
            }
            eprintln!(
                "factor {factor}: score {least:.4}, margin {}, narrow {:?}",
                rules.margin, rules.narrow
            );
            if !moved {
                break;
            }
        }
    }
    (model, rules)
}

/// `regret lists IN.blocks LISTS [--search] [--search-margin] [--penalty
/// P] [--tolerance DB] [--quality Q] [--kinds K,...] [--out CURVES]
/// [TUNING]`: what the lists an encode fits leave under the tuning's
/// curves and rules against `Default`'s, texture by texture, from every
/// choice's quick fit kept in `LISTS` (made there first if it is not);
/// with `--search` the curves, and the margin with `--search-margin`,
/// searched for the least cost of fitting where no texture loses more
/// than the tolerance.
fn lists(args: &Args) {
    let [input, file] = &*args.rest else {
        panic!("a sample and a file of lists");
    };
    let cases = if let Ok(cases) = read_lists(file) {
        cases
    } else {
        let sample = Sample::read(input).expect("the sample is read");
        let started = Instant::now();
        let cases = make_lists(&sample, args);
        eprintln!(
            "{} blocks' lists made in {:.0} s",
            cases.len(),
            started.elapsed().as_secs_f64()
        );
        write_lists(file, &cases).expect("the lists are written");
        cases
    };
    let textures = cases
        .iter()
        .map(|case| usize::from(case.texture) + 1)
        .max()
        .unwrap_or(0);
    let mut opaque = vec![true; textures];
    for case in &cases {
        opaque[usize::from(case.texture)] &= case.opaque;
    }
    let threads = args.threads;
    let base = left_by_texture(
        &cases,
        &Tuning::DEFAULT.model,
        &Rules::of(&Tuning::DEFAULT),
        textures,
        threads,
    );
    let rules = Rules::of(&args.tuning);
    let weighing = Weighing {
        penalty: args.penalty,
        tolerance: args.tolerance,
        quality: args.quality,
    };
    println!(
        "{} blocks; checked {} ({} with alpha), narrow {:?}, margin {}, settle {}, settle three {}, settle last {}; penalty {}, tolerance {} dB, quality {}\n",
        cases.len(),
        rules.checked,
        rules.checked_alpha,
        rules.narrow,
        rules.margin,
        rules.settle,
        rules.settle_three,
        rules.settle_last,
        weighing.penalty,
        weighing.tolerance,
        weighing.quality,
    );
    println!(
        "| Curves | Cost a block | dB lost summed by texture: opaque colour / alpha images' colour / alpha | worst | textures past | Regret |"
    );
    println!("|---|---|---|---|---|---|");
    let show = |label: &str, model: &[Curve; KINDS], rules: &Rules| {
        let tally = tally(&cases, &base, &opaque, model, rules, &weighing, threads);
        println!("| {label} {}", tally.line);
    };
    let start = args.tuning.model;
    show(
        "Default",
        &Tuning::DEFAULT.model,
        &Rules::of(&Tuning::DEFAULT),
    );
    show("Given", &start, &rules);
    if let Some(out) = &args.out
        && !args.search
    {
        // Each texture's errors under the given curves and rules, and
        // `Default`'s, a line a texture.
        let by = left_by_texture(&cases, &start, &rules, textures, threads);
        let lines: Vec<String> = by
            .iter()
            .zip(&base)
            .enumerate()
            .map(|(t, (now, then))| {
                format!(
                    "{t} {} {} {} {} {} {}\n",
                    u8::from(opaque[t]),
                    then.color,
                    now.color,
                    then.alpha,
                    now.alpha,
                    now.cost,
                )
            })
            .collect();
        std::fs::write(out, lines.concat()).expect("the textures are written");
    }
    if !args.search {
        return;
    }
    // Searched on half the textures where asked, the other half shown
    // beside.
    let (fit, held): (Vec<&Lists>, Vec<&Lists>) = match args.half {
        Some(half) => cases.iter().partition(|case| case.texture % 2 == half),
        None => (cases.iter().collect(), Vec::new()),
    };
    let copy = |of: &[&Lists]| -> Vec<Lists> {
        of.iter()
            .map(|case| Lists {
                texture: case.texture,
                opaque: case.opaque,
                choices: case.choices.clone(),
            })
            .collect()
    };
    let (fit, held) = (copy(&fit), copy(&held));
    let base_of = |cases: &[Lists]| {
        left_by_texture(
            cases,
            &Tuning::DEFAULT.model,
            &Rules::of(&Tuning::DEFAULT),
            textures,
            threads,
        )
    };
    let (fit_base, held_base) = (base_of(&fit), base_of(&held));
    let (model, found) = search_lists(
        &fit,
        &fit_base,
        &opaque,
        &start,
        &rules,
        &weighing,
        args.kinds,
        args.search_margin,
        threads,
    );
    show(
        &format!(
            "Searched, margin {}, narrow {:?}",
            found.margin, found.narrow
        ),
        &model,
        &found,
    );
    if !held.is_empty() {
        for (label, model, rules) in [("Given", &start, &rules), ("Searched", &model, &found)] {
            let tally = tally(&held, &held_base, &opaque, model, rules, &weighing, threads);
            println!("| {label}, held out {}", tally.line);
        }
    }
    if let Some(out) = &args.out {
        let mut text = String::new();
        for curve in &model {
            let costs: Vec<String> = curve.cost.iter().map(f32::to_string).collect();
            text += &curve.line.to_string();
            text.push(' ');
            text += &costs.join(" ");
            text.push('\n');
        }
        std::fs::write(out, text).expect("the curves are written");
    }
}

/// Prints a few opaque blocks whose mode 6 quick fit is far over the
/// reference fit's, each with both fits' endpoints and indices.
fn show(args: &Args) {
    let [input] = &*args.rest else {
        panic!("a sample to read");
    };
    let sample = Sample::read(input).expect("the sample is read");
    let mode6 = Choice::of_mode(Mode::new(6).expect("a mode"))
        .next()
        .expect("a choice");
    let reference = Encoder::new(Settings::new(Effort::Reference));
    let mut shown = 0;
    let wanted = args.first.unwrap_or(8);
    for block in sample.blocks.iter().step_by(args.per.max(1)) {
        if !block.opaque() || block.solid() {
            continue;
        }
        let (quick, error) = measure::fit(&block.rgba, Metric::Uniform, mode6, &args.tuning);
        let mut best = [0u8; 16];
        let report = reference
            .job(
                Pixels::rgba8(block.rgba.as_flattened(), 4, 4, 16),
                &mut best,
            )
            .choices(&[mode6])
            .encode()
            .expect("sizes that agree");
        if error < 6 || error < 2 * report.error() || error > 40 {
            continue;
        }
        println!("\nquick {error}, reference {}", report.error());
        for channel in 0..3 {
            let values: Vec<String> = block
                .rgba
                .iter()
                .map(|t| format!("{:3}", t[channel]))
                .collect();
            println!("  x[{channel}]   {}", values.join(" "));
        }
        for (label, bytes) in [("quick", &quick), ("refer", &best)] {
            let parsed = Block::parse(bytes).expect("a block");
            let (low, high) = (parsed.endpoint(0, 0), parsed.endpoint(0, 1));
            let indices: Vec<String> = parsed.indices.iter().map(|i| format!("{i:3}")).collect();
            println!("  {label} ends {:?} {:?}", &low[..3], &high[..3]);
            println!("  {label} idx  {}", indices.join(" "));
        }
        shown += 1;
        if shown == wanted {
            break;
        }
    }
}

/// FNV-1a over `bytes`, 64 bits.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

/// What encoding an image gave.
struct Scored {
    color: u64,
    alpha: u64,
    pixels: u64,
    opaque: bool,
    modes: [u64; 8],
    digest: u64,
}

fn score(image: &Image, args: &Args) -> Scored {
    let (width, height) = (image.width, image.height);
    let mut blocks = vec![0u8; 16 * (width.div_ceil(4) * height.div_ceil(4)) as usize];
    let pixels = Pixels::rgba8(&image.rgba, width, height, 4 * width as usize);
    let report = encode_as_told(args, pixels, &mut blocks);
    let mut decoded = vec![0u8; image.rgba.len()];
    let out = pnblock::PixelsMut::new(
        &mut decoded,
        width,
        height,
        4 * width as usize,
        pnblock::PixelFormat::Rgba8,
    );
    pnblock::decode(pnblock::Format::Bc7, &blocks, out).expect("sizes that agree");
    let (mut color, mut alpha) = (0, 0);
    for (from, to) in image
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(decoded.as_chunks::<4>().0)
    {
        for channel in 0..4 {
            let d = u64::from(from[channel].abs_diff(to[channel]));
            *(if channel < 3 { &mut color } else { &mut alpha }) += d * d;
        }
    }
    assert_eq!(report.error(), color + alpha, "the report against a decode");
    Scored {
        color,
        alpha,
        pixels: report.pixels(),
        opaque: image.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255),
        modes: Mode::ALL.map(|mode| report.blocks_of(mode)),
        digest: digest(&blocks),
    }
}

/// What `exact` counts on one image: for 255 and then 0, the pixels at
/// that alpha, and those lost by mode and by why (no end reaches it, or
/// the index misses the end that does).
#[derive(Default)]
struct Exact {
    at: [u64; 2],
    lost_ends: [[u64; 8]; 2],
    lost_index: [[u64; 8]; 2],
}

fn exact(args: &Args) {
    let counted = spread(&args.rest, args.threads, |path| {
        let image = load(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        let (width, height) = (image.width as usize, image.height as usize);
        let across = width.div_ceil(4);
        let mut blocks = vec![0u8; 16 * across * height.div_ceil(4)];
        let pixels = Pixels::rgba8(&image.rgba, image.width, image.height, 4 * width);
        encode_as_told(args, pixels, &mut blocks);
        let mut exact = Exact::default();
        if image.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255) {
            return None;
        }
        for (at, bytes) in blocks.as_chunks::<16>().0.iter().enumerate() {
            let block = Block::parse(bytes).expect("a valid block");
            let decoded = block.decode();
            let mode = usize::from(block.mode.number());
            let slot = if block.mode.rotates() && block.rotation != 0 {
                usize::from(block.rotation) - 1
            } else {
                3
            };
            let (bx, by) = (4 * (at % across), 4 * (at / across));
            for (pixel, decoded) in decoded.iter().enumerate() {
                let (x, y) = (bx + pixel % 4, by + pixel / 4);
                if x >= width || y >= height {
                    continue;
                }
                let alpha = image.rgba[4 * (y * width + x) + 3];
                let which = match alpha {
                    255 => 0,
                    0 => 1,
                    _ => continue,
                };
                exact.at[which] += 1;
                if decoded[3] == alpha {
                    continue;
                }
                let subset = block.subset(pixel);
                let ends = [
                    block.endpoint(subset, 0)[slot],
                    block.endpoint(subset, 1)[slot],
                ];
                if ends.contains(&alpha) {
                    exact.lost_index[which][mode] += 1;
                } else {
                    exact.lost_ends[which][mode] += 1;
                }
            }
        }
        Some((name(path).to_string(), exact))
    });
    let tuning = &args.tuning;
    println!(
        "Shortlist {:?}, settle {}, checked {}, exact {}, check {}, corrected {}, floor {}, extremes {:?}\n",
        tuning.shortlist,
        tuning.settle,
        tuning.checked,
        tuning.exact_indices,
        tuning.check_p,
        tuning.corrected,
        tuning.floor,
        tuning.extremes,
    );
    println!("| Image | 255s | lost: no end, index missed | 0s | lost: no end, index missed |");
    println!("|---|---|---|---|---|");
    let mut total = Exact::default();
    for (name, exact) in counted.iter().flatten() {
        let sum = |counts: &[u64; 8]| counts.iter().sum::<u64>();
        println!(
            "| {name} | {} | {}, {} | {} | {}, {} |",
            exact.at[0],
            sum(&exact.lost_ends[0]),
            sum(&exact.lost_index[0]),
            exact.at[1],
            sum(&exact.lost_ends[1]),
            sum(&exact.lost_index[1]),
        );
        for which in 0..2 {
            total.at[which] += exact.at[which];
            for mode in 0..8 {
                total.lost_ends[which][mode] += exact.lost_ends[which][mode];
                total.lost_index[which][mode] += exact.lost_index[which][mode];
            }
        }
    }
    println!("\n| All | at | lost | share | no end, by mode 0-7 | index missed, by mode 0-7 |");
    println!("|---|---|---|---|---|---|");
    for (which, label) in ["255s", "0s"].iter().enumerate() {
        let ends: Vec<String> = total.lost_ends[which].iter().map(u64::to_string).collect();
        let index: Vec<String> = total.lost_index[which].iter().map(u64::to_string).collect();
        let lost: u64 = total.lost_ends[which]
            .iter()
            .chain(&total.lost_index[which])
            .sum();
        println!(
            "| {label} | {} | {lost} | {:.3}% | {} | {} |",
            total.at[which],
            100.0 * lost as f64 / total.at[which].max(1) as f64,
            ends.join(" "),
            index.join(" "),
        );
    }
}

fn images(args: &Args) {
    let scored = spread(&args.rest, args.threads, |path| {
        let image = load(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        score(&image, args)
    });
    let tuning = &args.tuning;
    println!(
        "Modes {:08b}, shortlist {:?}, settle {}, checked {}, fit: {} insets, {} refits, exact {}, check {}, corrected {}; gates {}, flat {}, correlation {}, packed {}, split {}, form {:?}, floor {}\n",
        tuning.modes,
        tuning.shortlist,
        tuning.settle,
        tuning.checked,
        tuning.inset_count,
        tuning.refits,
        tuning.exact_indices,
        tuning.check_p,
        tuning.corrected,
        tuning.gates,
        tuning.flat,
        tuning.correlation,
        tuning.packed,
        tuning.split,
        tuning.form,
        tuning.floor,
    );
    println!("| Image | Colour PSNR | Alpha PSNR | Blocks by mode, 0 to 7 | Digest |");
    println!("|---|---|---|---|---|");
    for (path, scored) in args.rest.iter().zip(&scored) {
        let alpha = if scored.opaque {
            "-".to_string()
        } else {
            format!("{:.3}", psnr(scored.alpha as f64, scored.pixels as f64))
        };
        let modes: Vec<String> = scored.modes.iter().map(u64::to_string).collect();
        println!(
            "| {} | {:.3} | {alpha} | {} | {:016x} |",
            name(path),
            psnr(scored.color as f64, 3.0 * scored.pixels as f64),
            modes.join(" "),
            scored.digest,
        );
    }
    for (label, opaque) in [("without alpha", true), ("with alpha", false)] {
        let of: Vec<&Scored> = scored.iter().filter(|s| s.opaque == opaque).collect();
        if of.is_empty() {
            continue;
        }
        let mut all: Vec<f64> = of
            .iter()
            .map(|s| psnr(s.color as f64, 3.0 * s.pixels as f64))
            .collect();
        all.sort_by(f64::total_cmp);
        let tenth = all[((all.len() as f64 * 0.1).ceil() as usize).max(1) - 1];
        let median = all[all.len() / 2];
        let summed = psnr(
            of.iter().map(|s| s.color as f64).sum(),
            of.iter().map(|s| 3.0 * s.pixels as f64).sum(),
        );
        print!(
            "\nImages {label}: {}. Colour PSNR median {median:.3}, 10th percentile {tenth:.3}, summed {summed:.3}",
            of.len()
        );
        if !opaque {
            let mut alpha: Vec<f64> = of
                .iter()
                .map(|s| psnr(s.alpha as f64, s.pixels as f64))
                .collect();
            alpha.sort_by(f64::total_cmp);
            let tenth = alpha[((alpha.len() as f64 * 0.1).ceil() as usize).max(1) - 1];
            let median = alpha[alpha.len() / 2];
            let summed = psnr(
                of.iter().map(|s| s.alpha as f64).sum(),
                of.iter().map(|s| s.pixels as f64).sum(),
            );
            print!(
                "; alpha PSNR median {median:.3}, 10th percentile {tenth:.3}, summed {summed:.3}"
            );
        }
        println!(".");
    }
}

/// What the `planes` commands were told past the common arguments.
struct PlaneArgs {
    /// The counts of cuts the cluster fit keeps, a column each.
    kept: Vec<usize>,
    /// How many times the cluster fit's axis is turned.
    turns: u8,
    /// Whether the cluster fit refines its best fit.
    refine: bool,
    /// How many cuts the cluster fit ranks again by their rounded
    /// endpoints, by the size of the plane: 0 for none.
    ranked: [u8; 4],
    /// How many settings of the P-bits the cluster fit measures a cut
    /// under: 0 for every one.
    settings: u8,
    /// Whether the cluster fit cuts only between runs of pixels alike.
    runs: bool,
    /// The searches of the stored values after a fit, a column each.
    polish: Vec<Polish>,
    /// The bits of an index of the planes measured: 2 or 3.
    bits: u8,
    /// Whether `planes-time` leaves the reference fit out.
    skip_reference: bool,
    /// Whether planes with two-bit indices are also fitted the quick way
    /// with each search after it.
    quick_polish: bool,
    /// The instruction set whose lanes scan the cuts: none for one at a
    /// time.
    level: Option<Level>,
    /// How many of the choices the predictor ranks best are taken a mode.
    per_mode: usize,
    /// How many planes `planes-time` times, about.
    count: usize,
    /// How many rounds `planes-time` takes the least of.
    rounds: usize,
    files: Vec<String>,
}

fn plane_args(rest: &[String]) -> PlaneArgs {
    let mut args = PlaneArgs {
        kept: vec![1, 2, 4],
        turns: Cluster::DEFAULT.turns,
        refine: Cluster::DEFAULT.refine,
        ranked: Cluster::DEFAULT.ranked,
        settings: Cluster::DEFAULT.settings,
        runs: Cluster::DEFAULT.runs,
        polish: vec![Polish::None],
        bits: 2,
        skip_reference: false,
        quick_polish: false,
        level: None,
        per_mode: 2,
        count: 20_000,
        rounds: 5,
        files: Vec::new(),
    };
    let mut list = rest.iter();
    while let Some(arg) = list.next() {
        let mut value = |what: &str| list.next().unwrap_or_else(|| panic!("{arg} takes {what}"));
        match arg.as_str() {
            "--kept" => {
                args.kept = value("a list of counts")
                    .split(',')
                    .map(|kept| kept.parse().expect("a count"))
                    .collect();
            }
            "--axis-turns" => args.turns = value("a count").parse().expect("a count"),
            "--refine" => args.refine = true,
            "--level" => {
                args.level = Some(match value("a level").as_str() {
                    "avx512" => Level::Avx512,
                    "avx2" => Level::Avx2,
                    "sse4.2" => Level::Sse4_2,
                    "neon" => Level::Neon,
                    _ => panic!("--level takes avx512, avx2, sse4.2 or neon"),
                });
            }
            "--ranked" => {
                let counts: Vec<u8> = value("a count, or one for each size")
                    .split(',')
                    .map(|count| count.parse().expect("a count"))
                    .collect();
                args.ranked = match counts[..] {
                    [count] => [count; 4],
                    [a, b, c, d] => [a, b, c, d],
                    _ => panic!("--ranked takes a count or four"),
                };
            }
            "--settings" => args.settings = value("a count").parse().expect("a count"),
            "--runs" => args.runs = true,
            "--polish" => {
                args.polish = value("a list of searches")
                    .split(',')
                    .map(|polish| match polish {
                        "none" => Polish::None,
                        "walk" => Polish::Walk,
                        "reference" => Polish::Reference,
                        _ => {
                            let count = |prefix: &str| {
                                polish.strip_prefix(prefix).map(|count| {
                                    if count.is_empty() {
                                        4
                                    } else {
                                        count.parse().expect("a count")
                                    }
                                })
                            };
                            if let Some(rounds) = count("rounding-bits") {
                                Polish::RoundingAndBits(rounds)
                            } else if let Some(rounds) = count("rounding") {
                                Polish::Rounding(rounds)
                            } else {
                                Polish::Channels(count("channels").expect(
                                    "none, roundingN, rounding-bitsN, walk, channelsN or reference",
                                ))
                            }
                        }
                    })
                    .collect();
            }
            "--bits" => args.bits = value("2 or 3").parse().expect("2 or 3"),
            "--skip-reference" => args.skip_reference = true,
            "--quick-polish" => args.quick_polish = true,
            "--per-mode" => args.per_mode = value("a count").parse().expect("a count"),
            "--count" => args.count = value("a count").parse().expect("a count"),
            "--rounds" => args.rounds = value("a count").parse().expect("a count"),
            _ => args.files.push(arg.clone()),
        }
    }
    assert!(
        args.kept
            .iter()
            .all(|&kept| (1..=MOST_KEPT).contains(&kept)),
        "--kept takes counts of 1 to {MOST_KEPT}"
    );
    args
}

impl PlaneArgs {
    fn how(&self, kept: usize) -> Cluster {
        Cluster {
            kept,
            turns: self.turns,
            refine: self.refine,
            ranked: self.ranked,
            settings: self.settings,
            runs: self.runs,
            polish: Polish::None,
            level: self.level,
        }
    }
}

/// The kinds of plane, in the order the tables give them: those with
/// two-bit indices, then those with three.
const PLANE_KINDS: [&str; 11] = [
    "mode 2",
    "mode 3",
    "mode 7",
    "mode 5 colours",
    "mode 5 lone",
    "mode 4 colours",
    "mode 4 lone",
    "mode 0",
    "mode 1",
    "mode 4 colours, 3-bit",
    "mode 4 lone, 3-bit",
];

fn kind_of(plane: &SubsetPlane) -> usize {
    match (plane.index_bits(), plane.mode, plane.lone) {
        (2, 2, _) => 0,
        (2, 3, _) => 1,
        (2, 7, _) => 2,
        (2, 5, false) => 3,
        (2, 5, true) => 4,
        (2, 4, false) => 5,
        (2, _, _) => 6,
        (_, 0, _) => 7,
        (_, 1, _) => 8,
        (_, _, false) => 9,
        _ => 10,
    }
}

/// The classes of block by alpha, in the order the tables give them.
const ALPHA_CLASSES: [&str; 4] = ["opaque", "one alpha", "two alphas", "varying alpha"];

fn alpha_class(rgba: &Rgba) -> usize {
    let mut seen = [rgba[0][3]; 2];
    let mut count = 1;
    for texel in rgba {
        if !seen[..count].contains(&texel[3]) {
            if count == 2 {
                return 3;
            }
            seen[count] = texel[3];
            count += 1;
        }
    }
    match (count, seen[0]) {
        (1, 255) => 0,
        (1, _) => 1,
        _ => 2,
    }
}

/// The sizes of subset the tables split planes by: up to 4 pixels, 5 to
/// 8, 9 to 12 and 13 to 16.
const SIZES: [&str; 4] = ["1-4 px", "5-8 px", "9-12 px", "13-16 px"];

/// The choices of `mode` the predictor ranks best for `rgba`, at most
/// `count`, under `Default`'s tuning with every partition scored.
fn ranked_of(rgba: &Rgba, mode: u8, count: usize) -> Vec<Choice> {
    let tuning = Tuning {
        modes: 1 << mode,
        settle: 0.0,
        split: false,
        shortlist: Shortlist::Every,
        settle_three: 0.0,
        settle_last: 0.0,
        ..Tuning::DEFAULT
    };
    let none = Ranked {
        choice: Choice::all().next().expect("a choice"),
        predicted: 0.0,
        parts: [measure::Part::default(); 3],
    };
    let mut ranked = vec![none; CHOICES];
    let listed = measure::rank(rgba, Metric::Uniform, &tuning, &mut ranked);
    ranked[..listed]
        .iter()
        .map(|ranked| ranked.choice)
        .filter(|choice| choice.mode().number() == mode)
        .take(count)
        .collect()
}

/// The planes with `bits` bits an index of the choices the predictor ranks
/// best for a block, a few a mode, of the modes it predicts for the block.
fn planes_of(rgba: &Rgba, per_mode: usize, bits: u8) -> Vec<SubsetPlane> {
    let opaque = rgba.iter().all(|texel| texel[3] == 255);
    let modes: &[u8] = if bits == 2 {
        &[2, 3, 7, 5, 4]
    } else {
        &[0, 1, 4]
    };
    let mut planes = Vec::new();
    for &mode in modes {
        if !predicted(&Tuning::DEFAULT, mode, opaque) {
            continue;
        }
        for choice in ranked_of(rgba, mode, per_mode) {
            planes.extend(
                measure::subset_planes(rgba, Metric::Uniform, choice, bits)
                    .into_iter()
                    .flatten(),
            );
        }
    }
    planes
}

/// One plane as each fit coded it.
struct PlaneRow {
    texture: u16,
    class: u8,
    kind: u8,
    pixels: u8,
    /// Whether an earlier plane of the block has the same pixels,
    /// channels and weights.
    repeats: bool,
    /// Each fit's error, in the order of the fits.
    errors: Vec<u64>,
}

/// The quick fit as `Default` runs it, alpha's extremes left free: the
/// reference fit and the cluster fit keep none.
const QUICK: Tuning = Tuning {
    extremes: Extremes::Free,
    ..Tuning::DEFAULT
};

/// A fit the `planes` commands measure: its name, and the fit.
type Fitter<'a> = (String, Box<dyn Fn(&SubsetPlane) -> u64 + Sync + 'a>);

/// A search of the stored values, as a column's name gives it.
fn polish_name(polish: Polish) -> String {
    match polish {
        Polish::None => String::new(),
        Polish::Rounding(rounds) => format!(" +rounding {rounds}"),
        Polish::RoundingAndBits(rounds) => format!(" +rounding {rounds}, P-bits"),
        Polish::Walk => " +walk".to_string(),
        Polish::Channels(count) => format!(" +walk {count} ch"),
        Polish::Reference => " +reference walk".to_string(),
    }
}

/// The fits the `planes` commands measure, a column each: the reference
/// fit, the quick fit, and for planes with two-bit indices the cluster fit
/// for each count of cuts kept and each search after it, or for those
/// with three the quick fit and each search after it.
fn fitters(told: &PlaneArgs) -> Vec<Fitter<'static>> {
    let mut fitters: Vec<Fitter<'static>> = vec![
        (
            "reference".to_string(),
            Box::new(|plane: &SubsetPlane| plane.reference()),
        ),
        (
            "quick".to_string(),
            Box::new(|plane: &SubsetPlane| plane.quick(&QUICK)),
        ),
    ];
    if told.bits == 2 {
        for &kept in &told.kept {
            for &polish in &told.polish {
                let how = Cluster {
                    polish,
                    ..told.how(kept)
                };
                fitters.push((
                    format!("cluster {kept}{}", polish_name(polish)),
                    Box::new(move |plane: &SubsetPlane| plane.cluster(&how)),
                ));
            }
        }
    }
    if told.bits != 2 || told.quick_polish {
        for &polish in &told.polish {
            if polish == Polish::None {
                continue;
            }
            fitters.push((
                format!("quick{}", polish_name(polish)),
                Box::new(move |plane: &SubsetPlane| plane.quick_polished(&QUICK, polish)),
            ));
        }
    }
    fitters
}

fn plane_rows(
    sample: &Sample,
    args: &Args,
    told: &PlaneArgs,
    fitters: &[Fitter<'_>],
) -> Vec<PlaneRow> {
    let rows = spread(&sample.blocks, args.threads, |block| {
        if block.solid() {
            return Vec::new();
        }
        let class = alpha_class(&block.rgba) as u8;
        let planes = planes_of(&block.rgba, told.per_mode, told.bits);
        planes
            .iter()
            .enumerate()
            .map(|(at, plane)| PlaneRow {
                texture: block.texture,
                class,
                kind: kind_of(plane) as u8,
                pixels: plane.pixels() as u8,
                repeats: planes[..at].iter().any(|earlier| earlier.sorts_as(plane)),
                errors: fitters.iter().map(|(_, fit)| fit(plane)).collect(),
            })
            .collect()
    });
    rows.into_iter().flatten().collect()
}

/// A row of a table of planes: how many, the reference fit's error a
/// plane, and each other fit's summed error over the reference's in
/// decibels; then, for the last fit, in how many planes it beats the quick
/// fit and the reference fit, and loses to them.
fn plane_table_row(label: &str, rows: &[&PlaneRow], columns: usize) {
    if rows.is_empty() {
        return;
    }
    let mut sums = vec![0f64; columns];
    for row in rows {
        for (sum, &error) in sums.iter_mut().zip(&row.errors) {
            *sum += error as f64;
        }
    }
    let mut line = format!(
        "| {label} | {} | {:.1} |",
        rows.len(),
        sums[0] / rows.len() as f64
    );
    for sum in &sums[1..] {
        let _ = write!(line, " {:+.3} |", decibels(*sum, sums[0]));
    }
    let last = columns - 1;
    let count = |of: &dyn Fn(&PlaneRow) -> bool| rows.iter().filter(|row| of(row)).count();
    let share = |n: usize| 100.0 * n as f64 / rows.len() as f64;
    let under_quick = count(&|row| row.errors[last] < row.errors[1]);
    let over_quick = count(&|row| row.errors[last] > row.errors[1]);
    let under_reference = count(&|row| row.errors[last] < row.errors[0]);
    let over_reference = count(&|row| row.errors[last] > row.errors[0]);
    let _ = write!(
        line,
        " {:.1} / {:.1} | {:.2} / {:.1} |",
        share(under_quick),
        share(over_quick),
        share(under_reference),
        share(over_reference)
    );
    println!("{line}");
}

fn plane_heading(first: &str, fitters: &[Fitter<'_>]) {
    let mut heading = format!("| {first} | planes | reference a plane |");
    let mut rule = String::from("|---|---:|---:|");
    for (name, _) in &fitters[1..] {
        let _ = write!(heading, " {name} dB |");
        rule += "---:|";
    }
    let last = &fitters[fitters.len() - 1].0;
    let _ = write!(
        heading,
        " {last} under / over quick % | under / over reference % |"
    );
    rule += "---:|---:|";
    println!("{heading}\n{rule}");
}

fn planes(args: &Args) {
    let told = plane_args(&args.rest);
    let path = told.files.first().expect("a sample to read");
    let sample = Sample::read(path).expect("the sample is read");
    let fitters = fitters(&told);
    let started = Instant::now();
    let rows = plane_rows(&sample, args, &told, &fitters);
    let columns = fitters.len();
    println!(
        "{} planes with {}-bit indices from {} blocks of {} textures in {:.0} s: the predictor's \
         best {} choices a mode; the cluster fit's axis turned {} times{}, {:?} cuts ranked again by \
         size, {} settings of the P-bits (0 for all), runs {}; decibels are each fit's summed error \
         over the reference fit's, so under 0 is better than the reference\n",
        rows.len(),
        told.bits,
        sample.blocks.len(),
        sample.textures.len(),
        started.elapsed().as_secs_f64(),
        told.per_mode,
        told.turns,
        if told.refine {
            ", its best fit refined"
        } else {
            ""
        },
        told.ranked,
        told.settings,
        told.runs,
    );
    if let Some(out) = &args.out {
        let mut file = BufWriter::new(File::create(out).expect("the rows are written"));
        let mut heading = String::from("texture\tclass\tkind\tpixels");
        for (name, _) in &fitters {
            let _ = write!(heading, "\t{name}");
        }
        writeln!(file, "{heading}").expect("written");
        for row in &rows {
            let errors: Vec<String> = row.errors.iter().map(u64::to_string).collect();
            writeln!(
                file,
                "{}\t{}\t{}\t{}\t{}",
                sample.textures[usize::from(row.texture)],
                ALPHA_CLASSES[usize::from(row.class)],
                PLANE_KINDS[usize::from(row.kind)],
                row.pixels,
                errors.join("\t")
            )
            .expect("written");
        }
    }
    let all: Vec<&PlaneRow> = rows.iter().collect();
    let repeats = rows.iter().filter(|row| row.repeats).count();
    println!(
        "{repeats} planes ({:.1}%) have the pixels, channels and weights of an earlier plane of \
         their block: their sort, scan and choice of the best cuts could be shared.\n",
        100.0 * repeats as f64 / rows.len().max(1) as f64
    );
    for (kind, kind_name) in PLANE_KINDS.iter().enumerate() {
        let of: Vec<&PlaneRow> = all
            .iter()
            .copied()
            .filter(|row| usize::from(row.kind) == kind)
            .collect();
        if !of.is_empty() {
            let repeated = of.iter().filter(|row| row.repeats).count();
            println!("- {kind_name}: {repeated} of {} repeat", of.len());
        }
    }
    println!();

    println!("By kind of plane and class of block:\n");
    plane_heading("kind, class", &fitters);
    plane_table_row("all", &all, columns);
    for (class, class_name) in ALPHA_CLASSES.iter().enumerate() {
        let of: Vec<&PlaneRow> = all
            .iter()
            .copied()
            .filter(|row| usize::from(row.class) == class)
            .collect();
        plane_table_row(&format!("all, {class_name}"), &of, columns);
    }
    for (kind, kind_name) in PLANE_KINDS.iter().enumerate() {
        let of_kind: Vec<&PlaneRow> = all
            .iter()
            .copied()
            .filter(|row| usize::from(row.kind) == kind)
            .collect();
        plane_table_row(kind_name, &of_kind, columns);
        for (class, class_name) in ALPHA_CLASSES.iter().enumerate() {
            let of: Vec<&PlaneRow> = of_kind
                .iter()
                .copied()
                .filter(|row| usize::from(row.class) == class)
                .collect();
            plane_table_row(&format!("{kind_name}, {class_name}"), &of, columns);
        }
    }

    println!("\nBy size of subset:\n");
    plane_heading("pixels", &fitters);
    for (size, size_name) in SIZES.iter().enumerate() {
        let of: Vec<&PlaneRow> = all
            .iter()
            .copied()
            .filter(|row| (usize::from(row.pixels) - 1) / 4 == size)
            .collect();
        plane_table_row(size_name, &of, columns);
    }

    println!("\nBy texture:\n");
    plane_heading("texture", &fitters);
    let mut better = vec![(0, 0); columns - 2];
    for (texture, texture_name) in sample.textures.iter().enumerate() {
        let of: Vec<&PlaneRow> = all
            .iter()
            .copied()
            .filter(|row| usize::from(row.texture) == texture)
            .collect();
        plane_table_row(texture_name, &of, columns);
        let sums: Vec<f64> = (0..columns)
            .map(|column| of.iter().map(|row| row.errors[column] as f64).sum())
            .collect();
        for (at, count) in better.iter_mut().enumerate() {
            count.0 += usize::from(sums[2 + at] < sums[1]);
            count.1 += usize::from(sums[2 + at] > sums[1]);
        }
    }
    println!();
    for ((name, _), (under, over)) in fitters[2..].iter().zip(better) {
        println!("{name} under the quick fit on {under} textures, over it on {over}.");
    }
}

/// Some fixed arithmetic, timed: what a measurement next to it ran at.
fn guard() -> f64 {
    let started = Instant::now();
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..200_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
    }
    std::hint::black_box(x);
    started.elapsed().as_secs_f64()
}

fn planes_time(args: &Args) {
    let told = plane_args(&args.rest);
    let path = told.files.first().expect("a sample to read");
    let sample = Sample::read(path).expect("the sample is read");
    // Every so many blocks, for about the count of planes asked for.
    let blocks: Vec<&Sampled> = sample
        .blocks
        .iter()
        .filter(|block| !block.solid())
        .collect();
    let stride = (blocks.len() * 18 / told.count.max(1)).max(1);
    let mut kinds: Vec<Vec<SubsetPlane>> = vec![Vec::new(); PLANE_KINDS.len()];
    for block in blocks.iter().step_by(stride) {
        for plane in planes_of(&block.rgba, told.per_mode, told.bits) {
            kinds[kind_of(&plane)].push(plane);
        }
    }
    let mut fitters = fitters(&told);
    if told.skip_reference {
        drop(fitters.remove(0));
    }
    let mut least_guard = f64::INFINITY;
    let mut disturbed = 0;
    // The least time of each fitter over each kind's planes.
    let mut least = vec![vec![f64::INFINITY; fitters.len()]; PLANE_KINDS.len()];
    let mut digests = vec![vec![0u64; fitters.len()]; PLANE_KINDS.len()];
    for _ in 0..told.rounds {
        for (kind, planes) in kinds.iter().enumerate() {
            if planes.is_empty() {
                continue;
            }
            for (at, (_, fit)) in fitters.iter().enumerate() {
                for _try in 0..4 {
                    let before = guard();
                    let started = Instant::now();
                    let mut total = 0u64;
                    for plane in planes {
                        total = total.wrapping_add(fit(std::hint::black_box(plane)));
                    }
                    let took = started.elapsed().as_secs_f64();
                    let after = guard();
                    least_guard = least_guard.min(before).min(after);
                    digests[kind][at] = total;
                    if before.max(after) <= 1.05 * least_guard {
                        least[kind][at] = least[kind][at].min(took);
                        break;
                    }
                    disturbed += 1;
                }
            }
        }
    }
    println!(
        "Nanoseconds a plane, the least of {} rounds, {disturbed} measurements disturbed and taken again; \
         the cluster fit's axis turned {} times{}, {:?} cuts ranked again by size, {} settings of the \
         P-bits (0 for all), runs {}, its cuts scanned {}:\n",
        told.rounds,
        told.turns,
        if told.refine {
            ", its best fit refined"
        } else {
            ""
        },
        told.ranked,
        told.settings,
        told.runs,
        told.level
            .map_or("one at a time".to_string(), |level| format!(
                "in {level:?} lanes"
            )),
    );
    let mut heading = String::from("| kind | planes | pixels a plane |");
    let mut rule = String::from("|---|---:|---:|");
    for (name, _) in &fitters {
        let _ = write!(heading, " {name} |");
        rule += "---:|";
    }
    println!("{heading}\n{rule}");
    let mut totals = vec![0f64; fitters.len()];
    let mut count = 0;
    let mut pixels = 0;
    for (kind, planes) in kinds.iter().enumerate() {
        if planes.is_empty() {
            continue;
        }
        let kind_pixels: usize = planes.iter().map(SubsetPlane::pixels).sum();
        let mut line = format!(
            "| {} | {} | {:.1} |",
            PLANE_KINDS[kind],
            planes.len(),
            kind_pixels as f64 / planes.len() as f64
        );
        for (at, total) in totals.iter_mut().enumerate() {
            *total += least[kind][at];
            let _ = write!(
                line,
                " {:.0} |",
                1e9 * least[kind][at] / planes.len() as f64
            );
        }
        println!("{line}");
        count += planes.len();
        pixels += kind_pixels;
    }
    let mut line = format!("| all | {count} | {:.1} |", pixels as f64 / count as f64);
    for total in &totals {
        let _ = write!(line, " {:.0} |", 1e9 * total / count as f64);
    }
    println!("{line}");
    std::hint::black_box(digests);
}

fn main() {
    let mut list = std::env::args().skip(1);
    let command = list.next().unwrap_or_default();
    let args = args(list);
    match command.as_str() {
        "sample" => sample(&args),
        "oracle" => oracle(&args),
        "report" => report(&args),
        "calibrate" => calibrate(&args),
        "lists" => lists(&args),
        "images" => images(&args),
        "exact" => exact(&args),
        "show" => show(&args),
        "planes" => planes(&args),
        "planes-time" => planes_time(&args),
        _ => println!(
            "regret sample | oracle | report | calibrate | images | exact | show | planes | \
             planes-time: see the file's head"
        ),
    }
}
