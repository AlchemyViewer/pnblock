//! The regret tool: what the analytical encoder's decisions cost, block by
//! block, against the reference encoder as an oracle.
//!
//! ```text
//! cargo run --release -p pnblock --features unstable-measure --example regret -- COMMAND ...
//!
//! regret sample OUT.blocks [--per N] [--seed S] FILE.png...
//! regret oracle IN.blocks OUT.oracle [--threads T] [--first N]
//! regret report IN.blocks IN.oracle [--threads T] [TUNING]
//! regret calibrate IN.blocks [--threads T] [--out CURVES] [TUNING]
//! regret images [--threads T] [TUNING] FILE.png...
//! regret show IN.blocks [--per STEP] [--first N] [TUNING]
//! ```
//!
//! `sample` draws `--per` blocks (2,048 unless told) from each image, by
//! a generator seeded from `--seed` and the image's place in the list,
//! and keeps their pixels. `oracle` fits every sampled block as every
//! choice its alpha allows with the reference effort, one choice at a
//! time through `Encoder::encode_as`, and keeps the 285 errors a block:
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
//! prints PSNR. `show` prints blocks whose quick fit of mode 6 is far over
//! the reference's, with both fits.
//!
//! `TUNING` starts from the encoder's `Default` effort and takes any of
//! `--checked N` (choices fitted), `--shortlist every|shape:K|proxy:K`,
//! `--settle E` (no partition scored where mode 6 is predicted under E; 0
//! scores them always, which `calibrate` does), `--modes 1,3,4,5,6,7`,
//! `--planned` (the plan's curves in place of the fitted ones), `--curves
//! FILE` (those a `calibrate` wrote), `--turns MODEL,FIT`, `--insets
//! LOW:HIGH,...`, `--refits N`, `--along` (last indices along the line,
//! not by nearest decode) and `--no-check` (P-bits and first assignment
//! by the form, not by the error). The `Fast` effort is `--checked 1
//! --shortlist proxy:8 --settle 64`.
//!
//! Threads here are the tool's own: the crate starts none. Nothing here
//! is timed, so nothing needs pinning.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

use pnblock::block::{Block, Mode};
use pnblock::measure::{self, CHOICES, Curve, KINDS, KNOTS, Ranked, Shortlist, Tuning};
use pnblock::{Choice, Effort, Encoder, Metric, Pixels, Settings};

/// A block's sixteen pixels as RGBA, in rows from the top left.
type Rgba = [[u8; 4]; 16];

/// The error kept for a choice the oracle did not fit.
const NONE: u32 = u32::MAX;

/// A column of the tables: its heading, and a block's error under it.
type Column = (&'static str, fn(&Row) -> u32);

/// The modes the analytical encoder predicts, in the order the tables
/// give them.
const FAMILIES: [u8; 6] = [6, 5, 4, 1, 3, 7];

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
    rest: Vec<String>,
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
            "--settle" => args.tuning.settle = value("an error").parse().expect("an error"),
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
                    _ => panic!("--shortlist takes every, shape:K or proxy:K"),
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
    let encoder = Encoder::new(&Settings::new(Effort::Reference));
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
            .encode_as(pixels, &[choice], &mut bytes)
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
        1 | 3 => opaque,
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
            parts: [measure::Part::default(); 2],
        };
        let mut ranked = [none; CHOICES];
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
    /// what no line reaches and spread; and the quick fit's error.
    choices: Vec<([Feature; 2], u32)>,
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
                    (parts, entry.quick)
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
                        for (parts, quick) in &case.choices {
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

/// The curves found by a search from `start` for the least prediction
/// regret over `cases`: each kind's curve as a whole, its line's factor
/// and each of its costs in turn, multiplied or divided by a factor that
/// narrows, a change kept where the regret falls. The costs a kind's
/// cases never read are left alone.
fn search(cases: &[Case], start: &[Curve; KINDS], threads: usize) -> [Curve; KINDS] {
    let mut read = [[false; KNOTS]; KINDS];
    for case in cases {
        for (parts, _) in &case.choices {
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
            for kind in 0..KINDS {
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
    // every block.
    let args = Args {
        tuning: Tuning {
            shortlist: Shortlist::Every,
            settle: 0.0,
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
    let describe = |label: &str, fit: &[Case], test: &[Case], model: &[Curve; KINDS]| {
        let (a, b) = (
            regret_of(fit, model, threads),
            regret_of(test, model, threads),
        );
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
        describe("As given", &half_cases[fit], &half_cases[test], &start);
        let model = search(&half_cases[fit], &start, threads);
        describe("Searched", &half_cases[fit], &half_cases[test], &model);
    }

    let model = search(&whole, &start, threads);
    println!("\nSearched on every image:\n");
    println!("| Curves | Prediction regret | |");
    println!("|---|---|---|");
    describe("As given", &whole, &[], &start);
    describe("Searched", &whole, &[], &model);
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
    let reference = Encoder::new(&Settings::new(Effort::Reference));
    let mut shown = 0;
    let wanted = args.first.unwrap_or(8);
    for block in sample.blocks.iter().step_by(args.per.max(1)) {
        if !block.opaque() || block.solid() {
            continue;
        }
        let (quick, error) = measure::fit(&block.rgba, Metric::Uniform, mode6, &args.tuning);
        let mut best = [0u8; 16];
        let report = reference
            .encode_as(
                Pixels::rgba8(block.rgba.as_flattened(), 4, 4, 16),
                &[mode6],
                &mut best,
            )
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

fn score(image: &Image, tuning: &Tuning) -> Scored {
    let (width, height) = (image.width, image.height);
    let mut blocks = vec![0u8; 16 * (width.div_ceil(4) * height.div_ceil(4)) as usize];
    let pixels = Pixels::rgba8(&image.rgba, width, height, 4 * width as usize);
    let report =
        measure::encode(pixels, &mut blocks, Metric::Uniform, tuning).expect("sizes that agree");
    let mut decoded = vec![0u8; image.rgba.len()];
    let out = pnblock::PixelsMut::new(
        &mut decoded,
        4 * width as usize,
        pnblock::PixelFormat::Rgba8,
    );
    pnblock::decode(&blocks, width, height, out).expect("sizes that agree");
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

fn images(args: &Args) {
    let scored = spread(&args.rest, args.threads, |path| {
        let image = load(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        score(&image, &args.tuning)
    });
    let tuning = &args.tuning;
    println!(
        "Modes {:08b}, shortlist {:?}, settle {}, checked {}, fit: {} insets, {} refits, exact {}, check {}\n",
        tuning.modes,
        tuning.shortlist,
        tuning.settle,
        tuning.checked,
        tuning.inset_count,
        tuning.refits,
        tuning.exact_indices,
        tuning.check_p,
    );
    println!("| Image | Colour PSNR | Alpha PSNR | Blocks by mode, 0 to 7 | Digest |");
    println!("|---|---|---|---|---|");
    for (path, scored) in args.rest.iter().zip(&scored) {
        let alpha = if scored.opaque {
            "-".to_string()
        } else {
            format!("{:.2}", psnr(scored.alpha as f64, scored.pixels as f64))
        };
        let modes: Vec<String> = scored.modes.iter().map(u64::to_string).collect();
        println!(
            "| {} | {:.2} | {alpha} | {} | {:016x} |",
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
        print!(
            "\nImages {label}: {}. Colour PSNR median {median:.2}, 10th percentile {tenth:.2}",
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
            print!("; alpha PSNR median {median:.2}, 10th percentile {tenth:.2}");
        }
        println!(".");
    }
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
        "images" => images(&args),
        "show" => show(&args),
        _ => println!(
            "regret sample | oracle | report | calibrate | images | show: see the file's head"
        ),
    }
}
