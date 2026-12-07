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
//! regret explore IN.blocks IN.oracle [--threads T] [TUNING]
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
//! `report` prints the tables. For each block it takes the predictor's
//! list, fits every choice on it with the quick fit, and sets beside them
//! the oracle's errors:
//!
//! - **prediction regret**: the error of the choice predicted best less
//!   the least error of any choice on the list, both by the quick fit;
//! - **fitting regret**: the error of the quick fit less the reference
//!   fit's, on the same choice;
//! - what a check of the first few choices by decoding would recover, how
//!   near the model's predicted errors are to the measured ones, how far
//!   the whole is from the oracle's best of every choice, and the same by
//!   image, since a sum over blocks is mostly its worst textures.
//!
//! `calibrate` fits the model's curves by least squares of the predicted
//! error on the quick fit's measured one: on half the images, with the
//! regret on the other half beside it, and then on all of them, printed
//! as the encoder's constants and written to `--out`. `images` encodes
//! whole images and prints PSNR, as the encoder's efforts will once they
//! are built on this: the first choice alone, and the best of the first
//! two to four, none worse than the plainest mode 6. `explore` tabulates
//! the measured error against a subset's spread, to see what form the
//! model should take, and `show` prints blocks whose quick fit is far
//! over the reference's with both fits.
//!
//! `TUNING` is any of `--planned` (the plan's curves in place of the
//! fitted ones), `--curves FILE` (those a `calibrate` wrote), `--turns
//! MODEL,FIT`, `--insets LOW:HIGH,LOW:HIGH...`, `--refits N`, `--along`
//! (last indices along the line, not by nearest decode) and `--no-check`
//! (P-bits and first assignment by the form, not by the error).
//!
//! Threads here are the tool's own: the crate starts none. Nothing here
//! is timed, so nothing needs pinning.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

use pnblock::block::{Block, Mode};
use pnblock::measure::{self, CHOICES, Curve, KNOTS, Ranked, Tuning};
use pnblock::{Choice, Effort, Encoder, Metric, Pixels, Settings};

/// A block's sixteen pixels as RGBA, in rows from the top left.
type Rgba = [[u8; 4]; 16];

/// The error kept for a choice the oracle did not fit.
const NONE: u32 = u32::MAX;

/// One case of a fit by least squares: its factors of the unknowns, each
/// with the unknown's number, the value they should sum to, and what the
/// case counts for.
type Case = (Vec<(usize, f64)>, f64, f64);

/// A column of the table of images: its heading, and a block's error
/// under it.
type Column = (&'static str, fn(&Row) -> u32);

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
fn read_curves(path: &str) -> [Curve; 3] {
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

/// A block as the report needs it.
struct Row {
    texture: u16,
    opaque: bool,
    /// The predictor's list, in its order.
    list: Vec<Entry>,
    /// The plainest encode's error.
    plain: u32,
    /// The oracle's least error of any choice, and that choice's mode.
    least: u32,
    least_mode: u8,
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
        let none = Ranked {
            choice: all[0],
            predicted: 0.0,
            subsets: [[0.0; 3]; 2],
        };
        let mut ranked = [none; CHOICES];
        let count = measure::rank(&block.rgba, Metric::Uniform, &args.tuning, &mut ranked);
        let errors = oracle.map(|oracle| &oracle.errors[n]);
        let list = ranked[..count]
            .iter()
            .map(|ranked| {
                let (_, quick) =
                    measure::fit(&block.rgba, Metric::Uniform, ranked.choice, &args.tuning)
                        .expect("a mode the quick fit has");
                Entry {
                    choice: ranked.choice,
                    ranked: *ranked,
                    quick: quick as u32,
                    reference: errors.map_or(NONE, |errors| {
                        errors[slot[usize::from(ranked.choice.bits())]]
                    }),
                }
            })
            .collect();
        let (mut least, mut least_mode) = (NONE, 8);
        if let Some(errors) = errors {
            // Of choices as good, the one the reference effort keeps.
            for mode in [6, 5, 4, 1, 3, 7, 0, 2] {
                for (error, choice) in errors.iter().zip(&all) {
                    if choice.mode().number() == mode && *error < least {
                        least = *error;
                        least_mode = mode;
                    }
                }
            }
        }
        Some(Row {
            texture: block.texture,
            opaque: block.opaque(),
            list,
            plain: measure::plain(&block.rgba, Metric::Uniform).1 as u32,
            least,
            least_mode,
        })
    });
    rows.into_iter().flatten().collect()
}

/// The least quick-fit error among the first `k` of a list.
fn best_of(list: &[Entry], k: usize) -> u32 {
    list[..k.min(list.len())]
        .iter()
        .map(|entry| entry.quick)
        .min()
        .unwrap_or(NONE)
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

fn mode_of(entry: &Entry) -> u8 {
    entry.choice.mode().number()
}

/// The tables for one class of blocks.
#[expect(clippy::too_many_lines, reason = "a table after a table")]
fn tables(title: &str, rows: &[&Row], channels: f64) {
    if rows.is_empty() {
        return;
    }
    let samples = channels * 16.0 * rows.len() as f64;
    let line = |label: &str, error: f64, against: f64| {
        println!(
            "| {label:<58} | {:>12.0} | {:>7.2} | {:>+7.2} |",
            error,
            psnr(error, samples),
            -decibels(error, against),
        );
    };
    println!("\n## {title}: {} blocks\n", rows.len());

    let first = sum(rows, |row| row.list[0].quick);
    let on_first = sum(rows, |row| row.list[0].reference);
    let quick_best = sum(rows, |row| best_of(&row.list, usize::MAX));
    let family = sum(rows, |row| {
        row.list.iter().map(|e| e.reference).min().unwrap_or(NONE)
    });
    let least = sum(rows, |row| row.least);
    let floored = sum(rows, |row| row.list[0].quick.min(row.plain));
    println!("| What is encoded | Squared error | PSNR | dB to the oracle |");
    println!("|---|---|---|---|");
    line("Quick fit of the first choice", first, least);
    line(
        "  the same, no worse than the plainest mode 6",
        floored,
        least,
    );
    for k in [2, 3, 4, 8] {
        let label = format!("Quick fit, best of the first {k} by measured error");
        line(&label, sum(rows, |row| best_of(&row.list, k)), least);
    }
    line("Quick fit, best of the whole list", quick_best, least);
    line("Reference fit of the first choice", on_first, least);
    line("Reference fit, best of the list's choices", family, least);
    line(
        "Reference fit, best of every choice (the oracle)",
        least,
        least,
    );
    line("The plainest mode 6", sum(rows, |row| row.plain), least);

    println!("\nRegret, as squared error and as decibels of this class's PSNR:\n");
    println!("| Regret | Squared error | dB |");
    println!("|---|---|---|");
    let regret = |label: &str, over: f64, under: f64| {
        println!(
            "| {label:<58} | {:>12.0} | {:>6.3} |",
            over - under,
            decibels(over, under)
        );
    };
    regret(
        "Prediction, quick fit: first choice against the list's best",
        first,
        quick_best,
    );
    regret(
        "Prediction, reference fit: first choice against the list's best",
        on_first,
        family,
    );
    regret(
        "Fitting, on the first choice: quick against reference",
        first,
        on_first,
    );
    regret(
        "Families: the list's best against every choice's, reference",
        family,
        least,
    );
    regret(
        "All of it: quick fit of the first choice against the oracle",
        first,
        least,
    );

    // By the family of the first choice.
    println!("\nBy the mode of the first choice:\n");
    println!(
        "| Mode | Blocks | Quick fit | Reference fit, same choice | Fitting regret, dB | List's best, quick | Prediction regret, dB |"
    );
    println!("|---|---|---|---|---|---|---|");
    for mode in [6u8, 1] {
        let of: Vec<&Row> = rows
            .iter()
            .copied()
            .filter(|row| mode_of(&row.list[0]) == mode)
            .collect();
        if of.is_empty() {
            continue;
        }
        let quick = sum(&of, |row| row.list[0].quick);
        let reference = sum(&of, |row| row.list[0].reference);
        let best = sum(&of, |row| best_of(&row.list, usize::MAX));
        println!(
            "| {mode} | {} | {quick:.0} | {reference:.0} | {:.3} | {best:.0} | {:.3} |",
            of.len(),
            decibels(quick, reference),
            decibels(quick, best),
        );
    }

    // The first choice's family against the family of the list's best.
    let best_mode = |row: &Row| -> u8 {
        let best = best_of(&row.list, usize::MAX);
        row.list
            .iter()
            .find(|entry| entry.quick == best)
            .map_or(8, mode_of)
    };
    if rows.iter().any(|row| row.list.len() > 1) {
        println!("\nThe first choice's mode against the mode of the list's best by the quick fit");
        println!("(blocks, and the squared error the first choice gives up):\n");
        println!("| First choice | Best is mode 6 | Best is mode 1 |");
        println!("|---|---|---|");
        for first in [6u8, 1] {
            let mut cells = Vec::new();
            for best in [6u8, 1] {
                let of: Vec<&Row> = rows
                    .iter()
                    .copied()
                    .filter(|row| mode_of(&row.list[0]) == first && best_mode(row) == best)
                    .collect();
                let lost = sum(&of, |row| row.list[0].quick)
                    - sum(&of, |row| best_of(&row.list, usize::MAX));
                cells.push(format!("{} ({lost:.0})", of.len()));
            }
            println!("| mode {first} | {} | {} |", cells[0], cells[1]);
        }

        // The model's account of the blocks it gets wrong, a group at a
        // time: means a block.
        println!(
            "
Where the first choice and the list's best differ, means a block:
"
        );
        println!(
            "| First choice | Best | Blocks | First: predicted | quick | reference | Best: predicted | quick | reference |"
        );
        println!("|---|---|---|---|---|---|---|---|---|");
        for (first, best) in [(6u8, 1u8), (1, 6), (1, 1)] {
            let of: Vec<&Row> = rows
                .iter()
                .copied()
                .filter(|row| {
                    mode_of(&row.list[0]) == first
                        && best_mode(row) == best
                        && row.list[0].quick != best_of(&row.list, usize::MAX)
                })
                .collect();
            if of.is_empty() {
                continue;
            }
            let count = of.len() as f64;
            let best_entry = |row: &Row| -> Entry {
                let least = best_of(&row.list, usize::MAX);
                *row.list
                    .iter()
                    .find(|entry| entry.quick == least)
                    .expect("a list has a best")
            };
            let mean = |of_row: &dyn Fn(&Row) -> f64| {
                of.iter().map(|row| of_row(row)).sum::<f64>() / count
            };
            println!(
                "| mode {first} | mode {best} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
                of.len(),
                mean(&|row| f64::from(row.list[0].ranked.predicted)),
                mean(&|row| f64::from(row.list[0].quick)),
                mean(&|row| f64::from(row.list[0].reference)),
                mean(&|row| f64::from(best_entry(row).ranked.predicted)),
                mean(&|row| f64::from(best_entry(row).quick)),
                mean(&|row| f64::from(best_entry(row).reference)),
            );
        }

        // What it costs to look at no partition where mode 6 is
        // predicted under a bar.
        println!(
            "
Mode 6 taken without a look at the partitions where its predicted error is"
        );
        println!("under a bar: the blocks that spares, and the squared error it adds to the");
        println!(
            "first choice's:
"
        );
        println!("| Bar | Blocks spared | Error added | dB |");
        println!("|---|---|---|---|");
        for bar in [2.0f32, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0] {
            let mode6 = |row: &Row| -> Entry {
                *row.list
                    .iter()
                    .find(|entry| mode_of(entry) == 6)
                    .expect("mode 6 is on every list")
            };
            let spared: Vec<&Row> = rows
                .iter()
                .copied()
                .filter(|row| mode6(row).ranked.predicted < bar)
                .collect();
            let added =
                sum(&spared, |row| mode6(row).quick) - sum(&spared, |row| row.list[0].quick);
            println!(
                "| {bar} | {} ({:.1}%) | {added:.0} | {:.3} |",
                spared.len(),
                100.0 * spared.len() as f64 / rows.len() as f64,
                decibels(first + added, first),
            );
        }

        // Where the list's best by the quick fit stands in the list.
        let mut places = [0usize; 7];
        let labels = ["1", "2", "3", "4", "5-8", "9-16", "17+"];
        for row in rows {
            let best = best_of(&row.list, usize::MAX);
            let place = row.list.iter().position(|e| e.quick == best).unwrap_or(0);
            let bin = match place {
                0..=3 => place,
                4..=7 => 4,
                8..=15 => 5,
                _ => 6,
            };
            places[bin] += 1;
        }
        println!("\nWhere the list's best choice by the quick fit stands in the list:\n");
        println!("| Place | {} |", labels.join(" | "));
        println!("|---|{}", "---|".repeat(labels.len()));
        let cells: Vec<String> = places
            .iter()
            .map(|count| format!("{:.1}%", 100.0 * *count as f64 / rows.len() as f64))
            .collect();
        println!("| Blocks | {} |", cells.join(" | "));
    }

    // The model against the quick fit's measurements.
    println!("\nThe model's predicted error against the quick fit's measured error:\n");
    println!(
        "| Choices | Count | Predicted, summed | Measured, summed | Ratio | Median ratio | Within a factor of 1.5 |"
    );
    println!("|---|---|---|---|---|---|---|");
    let model = |label: &str, entries: Vec<&Entry>| {
        if entries.is_empty() {
            return;
        }
        let predicted: f64 = entries.iter().map(|e| f64::from(e.ranked.predicted)).sum();
        let measured: f64 = entries.iter().map(|e| f64::from(e.quick)).sum();
        let mut ratios: Vec<f64> = entries
            .iter()
            .map(|e| (f64::from(e.ranked.predicted) + 1.0) / (f64::from(e.quick) + 1.0))
            .collect();
        ratios.sort_by(f64::total_cmp);
        let near = ratios
            .iter()
            .filter(|r| (1.0 / 1.5..=1.5).contains(*r))
            .count();
        println!(
            "| {label} | {} | {predicted:.0} | {measured:.0} | {:.3} | {:.3} | {:.1}% |",
            entries.len(),
            predicted / measured.max(1.0),
            ratios[ratios.len() / 2],
            100.0 * near as f64 / entries.len() as f64,
        );
    };
    let of_mode = |mode: u8, first_only: bool| -> Vec<&Entry> {
        rows.iter()
            .flat_map(|row| {
                let found: Vec<&Entry> = row.list.iter().filter(|e| mode_of(e) == mode).collect();
                if first_only {
                    found.into_iter().take(1).collect::<Vec<_>>()
                } else {
                    found
                }
            })
            .collect()
    };
    model("Mode 6", of_mode(6, true));
    model("Mode 1, the partition predicted best", of_mode(1, true));
    model("Mode 1, every partition", of_mode(1, false));

    // What the oracle chose.
    println!("\nThe oracle's choice, by mode (blocks, and their share):\n");
    println!("| Mode | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |");
    println!("|---|---|---|---|---|---|---|---|---|");
    let cells: Vec<String> = (0..8u8)
        .map(|mode| {
            let count = rows.iter().filter(|row| row.least_mode == mode).count();
            format!("{count} ({:.1}%)", 100.0 * count as f64 / rows.len() as f64)
        })
        .collect();
    println!("| Blocks | {} |", cells.join(" | "));

    let plain_wins = rows
        .iter()
        .filter(|row| row.plain < row.list[0].quick)
        .count();
    println!(
        "\nThe plainest mode 6 beats the quick fit of the first choice on {plain_wins} blocks ({:.2}%), worth {:.0} of squared error.",
        100.0 * plain_wins as f64 / rows.len() as f64,
        first - floored,
    );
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
    println!("Tuning: {:?}", args.tuning);
    let opaque: Vec<&Row> = rows.iter().filter(|row| row.opaque).collect();
    let other: Vec<&Row> = rows.iter().filter(|row| !row.opaque).collect();
    tables("Opaque blocks (PSNR over three channels)", &opaque, 3.0);
    tables("Blocks with alpha (PSNR over four channels)", &other, 4.0);
    textures(&sample, &rows);
}

/// The table of PSNR an image, over the image's sampled blocks, those of
/// one colour counted as exact; and each column's median and tenth
/// percentile over the images without alpha and those with.
fn textures(sample: &Sample, rows: &[Row]) {
    let columns: [Column; 9] = [
        ("Quick, first", |row| row.list[0].quick.min(row.plain)),
        ("Quick, best of 2", |row| {
            best_of(&row.list, 2).min(row.plain)
        }),
        ("Quick, best of 3", |row| {
            best_of(&row.list, 3).min(row.plain)
        }),
        ("Quick, best of 4", |row| {
            best_of(&row.list, 4).min(row.plain)
        }),
        ("Quick, best of 8", |row| {
            best_of(&row.list, 8).min(row.plain)
        }),
        ("Quick, best of list", |row| {
            best_of(&row.list, usize::MAX).min(row.plain)
        }),
        ("Reference, first", |row| row.list[0].reference),
        ("Reference, best of list", |row| {
            row.list.iter().map(|e| e.reference).min().unwrap_or(NONE)
        }),
        ("Oracle", |row| row.least),
    ];
    println!(
        "
## By image
"
    );
    println!("PSNR over the image's sampled blocks, in every channel the image has (three");
    println!(
        "without alpha, four with). The quick fits are held to the plainest mode 6.
"
    );
    let heads: Vec<&str> = columns.iter().map(|c| c.0).collect();
    println!("| Image | Blocks | Opaque | {} |", heads.join(" | "));
    println!("|---|---|---|{}", "---|".repeat(columns.len()));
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
        let scores: Vec<f64> = columns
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
        println!(
            "
Images {label}: {}
",
            class.len()
        );
        println!("| | {} |", heads.join(" | "));
        println!("|---|{}", "---|".repeat(columns.len()));
        let mut rows = [Vec::new(), Vec::new(), Vec::new()];
        for column in 0..columns.len() {
            let mut all: Vec<f64> = class.iter().map(|scores| scores[column]).collect();
            all.sort_by(f64::total_cmp);
            let tenth = all[((all.len() as f64 * 0.1).ceil() as usize).max(1) - 1];
            let finite: Vec<f64> = all.iter().copied().filter(|s| s.is_finite()).collect();
            let mean = finite.iter().sum::<f64>() / finite.len().max(1) as f64;
            rows[0].push(format!("{:.2}", all[all.len() / 2]));
            rows[1].push(format!("{tenth:.2}"));
            rows[2].push(format!("{mean:.2}"));
        }
        println!("| Median | {} |", rows[0].join(" | "));
        println!("| 10th percentile | {} |", rows[1].join(" | "));
        println!("| Mean | {} |", rows[2].join(" | "));
    }
}

/// Which curve predicts `entry` of a block that is opaque or not.
fn kind(entry: &Entry, opaque: bool) -> usize {
    match (mode_of(entry), opaque) {
        (6, true) => 0,
        (6, false) => 1,
        _ => 2,
    }
}

/// What no line reaches of `entry`'s subsets, and each subset's pixels
/// and spread, as the model sees them.
fn features(entry: &Entry) -> (f64, [(f64, f32); 2]) {
    let mut line = 0.0;
    let mut subsets = [(0.0, 0.0); 2];
    for (subset, kept) in entry.ranked.subsets.iter().zip(&mut subsets) {
        let [n, trace, l1] = *subset;
        if n > 0.0 {
            line += f64::from((trace - l1) / n);
            *kept = (f64::from(n), l1 / (n * n));
        }
    }
    (line, subsets)
}

/// The error `curve` predicts for `entry`.
fn predicted(curve: &Curve, entry: &Entry) -> f64 {
    let (line, subsets) = features(entry);
    let cost: f64 = subsets
        .iter()
        .map(|&(n, spread)| n * f64::from(curve.at(spread)))
        .sum();
    f64::from(curve.line) * line + cost
}

/// The prediction regret of `rows` under `model`: the quick fit's error
/// of the choice the curves put first, less the list's least, summed.
fn regret_under(rows: &[&Row], model: &[Curve; 3]) -> f64 {
    let mut regret = 0.0;
    for row in rows {
        let mut first = (f64::INFINITY, NONE);
        let mut least = NONE;
        for entry in &row.list {
            let predicted = predicted(&model[kind(entry, row.opaque)], entry);
            if predicted < first.0 {
                first = (predicted, entry.quick);
            }
            least = least.min(entry.quick);
        }
        regret += f64::from(first.1) - f64::from(least);
    }
    regret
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

/// The curve that fits `entries` by least squares of the predicted error
/// on the quick fit's measured one, each fit counted by `1 / (error + 8)`
/// so that small errors and large bear alike. A knot no fit reaches takes
/// its neighbour's cost, and no cost is under the one before it.
fn fit_curve(entries: &[&Entry], line: Option<f32>) -> Curve {
    let mut reached = [false; KNOTS];
    let cases: Vec<Case> = entries
        .iter()
        .map(|entry| {
            let (residual, subsets) = features(entry);
            let mut value = f64::from(entry.quick);
            let weight = 1.0 / (value + 8.0);
            let mut factors = vec![0f64; 1 + KNOTS];
            match line {
                // A line factor that is given is taken off what is to fit.
                Some(line) => value -= f64::from(line) * residual,
                None => factors[0] = residual,
            }
            for (n, spread) in subsets {
                if n > 0.0 {
                    let (at, part) = knot(spread);
                    factors[1 + at] += n * (1.0 - part);
                    factors[2 + at] += n * part;
                    reached[at] = true;
                    reached[at + 1] = true;
                }
            }
            let factors = factors
                .into_iter()
                .enumerate()
                .filter(|(_, factor)| *factor != 0.0)
                .collect();
            (factors, value, weight)
        })
        .collect();
    let found = solve(&cases, 1 + KNOTS);
    let mut curve = Curve {
        line: line.unwrap_or(found[0] as f32),
        cost: [0.0; KNOTS],
    };
    let mut last = 0f32;
    for at in 0..KNOTS {
        if reached[at] {
            last = last.max(found[1 + at] as f32);
        }
        curve.cost[at] = last;
    }
    curve
}

/// The entries a curve of `which` kind is fitted to, of `rows`: mode 6
/// once a block, and mode 1 at the `depth` partitions `model` predicts
/// best.
fn fitted_to<'a>(
    rows: &[&'a Row],
    which: usize,
    model: &[Curve; 3],
    depth: usize,
) -> Vec<&'a Entry> {
    let mut entries = Vec::new();
    for row in rows {
        let mut of: Vec<(f64, &Entry)> = row
            .list
            .iter()
            .filter(|entry| kind(entry, row.opaque) == which)
            .map(|entry| (predicted(&model[which], entry), entry))
            .collect();
        of.sort_by(|a, b| a.0.total_cmp(&b.0));
        entries.extend(of.iter().take(depth).map(|(_, entry)| *entry));
    }
    entries
}

fn show_curves(model: &[Curve; 3]) {
    for (name, curve) in ["mode 6, opaque", "mode 6", "mode 1"].iter().zip(model) {
        let costs: Vec<String> = curve.cost.iter().map(|c| format!("{c:.4}")).collect();
        println!(
            "// {name}\nCurve {{\n    line: {:.4},\n    cost: [{}],\n}},",
            curve.line,
            costs.join(", ")
        );
    }
}

fn calibrate(args: &Args) {
    let [input] = &*args.rest else {
        panic!("a sample to read");
    };
    let sample = Sample::read(input).expect("the sample is read");
    let rows = rows(&sample, None, args);
    let all: Vec<&Row> = rows.iter().collect();
    let halves: [Vec<&Row>; 2] = [0, 1].map(|half| {
        all.iter()
            .copied()
            .filter(|r| r.texture % 2 == half)
            .collect()
    });
    let total = |rows: &[&Row]| sum(rows, |row| best_of(&row.list, usize::MAX));
    let describe = |label: &str, fit: &[&Row], test: &[&Row], model: &[Curve; 3]| {
        let (a, b) = (regret_under(fit, model), regret_under(test, model));
        println!(
            "| {label} | {:.0} ({:.3} dB) | {:.0} ({:.3} dB) |",
            a,
            decibels(total(fit) + a, total(fit)),
            b,
            decibels(total(test) + b, total(test)),
        );
    };

    // Each curve fitted in turn, mode 1 to the partitions the curves so
    // far predict best, until the list those are settles.
    let fit_all = |rows: &[&Row], depth: usize, line: Option<f32>| -> [Curve; 3] {
        let mut model = args.tuning.model;
        for _ in 0..4 {
            for which in 0..3 {
                let entries = fitted_to(rows, which, &model, depth);
                if !entries.is_empty() {
                    model[which] = fit_curve(&entries, line);
                }
            }
        }
        model
    };
    // A search from there for the least regret: mode 1's costs and its
    // line as a whole against mode 6's, by a factor that narrows.
    let search = |rows: &[&Row], start: &[Curve; 3]| -> [Curve; 3] {
        let mut model = *start;
        let mut least = regret_under(rows, &model);
        for factor in [1.3f32, 1.15, 1.07, 1.03] {
            let mut moved = true;
            while moved {
                moved = false;
                for part in 0..2 {
                    for scale in [factor, 1.0 / factor] {
                        let mut trial = model;
                        if part == 0 {
                            trial[2].line *= scale;
                        } else {
                            for cost in &mut trial[2].cost {
                                *cost *= scale;
                            }
                        }
                        let regret = regret_under(rows, &trial);
                        if regret < least {
                            least = regret;
                            model = trial;
                            moved = true;
                        }
                    }
                }
            }
        }
        model
    };

    for (fit, test) in [(0usize, 1usize), (1, 0)] {
        println!(
            "\nFitted on the {} images ({} blocks), tested on the others ({} blocks).\n",
            if fit == 0 {
                "even-numbered"
            } else {
                "odd-numbered"
            },
            halves[fit].len(),
            halves[test].len()
        );
        println!("| Curves | Regret fitted on | Regret tested on |");
        println!("|---|---|---|");
        describe("As given", &halves[fit], &halves[test], &args.tuning.model);
        for depth in [4usize, 8, 64] {
            for line in [None, Some(1.0)] {
                let model = fit_all(&halves[fit], depth, line);
                let label = format!(
                    "Least squares, mode 1 at its best {depth}, line {}",
                    if line.is_some() {
                        "held at 1"
                    } else {
                        "fitted"
                    }
                );
                describe(&label, &halves[fit], &halves[test], &model);
                let label = "  then searched for the least regret";
                describe(
                    label,
                    &halves[fit],
                    &halves[test],
                    &search(&halves[fit], &model),
                );
            }
        }
    }

    let depth = args.first.unwrap_or(8);
    let model = fit_all(&all, depth, Some(1.0));
    println!("\nFitted on every image, mode 1 at its best {depth}, line held at 1:\n");
    println!("| Curves | Regret | |");
    println!("|---|---|---|");
    describe("As given", &all, &[], &args.tuning.model);
    describe("Least squares", &all, &[], &model);
    let searched = search(&all, &model);
    describe("  then searched for the least regret", &all, &[], &searched);
    println!("\nLeast squares:\n");
    show_curves(&model);
    println!("\nSearched:\n");
    show_curves(&searched);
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

/// How many bins [`bin`] sorts a spread into.
const BINS: usize = 30;

/// The bin of a subset's spread, its largest eigenvalue a pixel: half
/// octaves from an eighth of a squared code value.
fn bin(spread: f64) -> usize {
    if spread < 0.125 {
        return 0;
    }
    (((2.0 * (spread / 0.125).log2()).floor() as usize) + 1).min(BINS - 1)
}

/// The least spread of a bin.
fn bin_from(bin: usize) -> f64 {
    if bin == 0 {
        0.0
    } else {
        0.125 * 2f64.powf((bin - 1) as f64 / 2.0)
    }
}

/// A subset's pixels, what no line reaches of it, and its spread a pixel.
fn outline(subset: &[f32; 3]) -> (f64, f64, f64) {
    let [n, trace, l1] = subset.map(f64::from);
    if n == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    (n, (trace - l1) / n, l1 / (n * n))
}

/// The unknowns that fit `cases` by least squares: each case is its
/// factors of the unknowns, the value they should sum to, and its weight.
fn solve(cases: &[Case], unknowns: usize) -> Vec<f64> {
    let mut matrix = vec![vec![0f64; unknowns + 1]; unknowns];
    for (factors, value, weight) in cases {
        for &(i, a) in factors {
            for &(j, b) in factors {
                matrix[i][j] += weight * a * b;
            }
            matrix[i][unknowns] += weight * a * value;
        }
    }
    for (i, row) in matrix.iter_mut().enumerate() {
        // An unknown no case bears on is left at nothing.
        row[i] += 1e-9;
    }
    for column in 0..unknowns {
        let pivot = (column..unknowns)
            .max_by(|&a, &b| matrix[a][column].abs().total_cmp(&matrix[b][column].abs()))
            .unwrap_or(column);
        matrix.swap(column, pivot);
        for row in 0..unknowns {
            if row != column {
                let factor = matrix[row][column] / matrix[column][column];
                for entry in column..=unknowns {
                    matrix[row][entry] -= factor * matrix[column][entry];
                }
            }
        }
    }
    (0..unknowns)
        .map(|i| matrix[i][unknowns] / matrix[i][i])
        .collect()
}

/// Tables of the measured error against the statistics, a mode at a
/// time, to see what form the model's corrections should take.
fn explore(args: &Args) {
    let [input, oracle] = &*args.rest else {
        panic!("a sample and its oracle to read");
    };
    let sample = Sample::read(input).expect("the sample is read");
    let oracle = Oracle::read(oracle).expect("the oracle is read");
    let rows = rows(&sample, Some(&oracle), args);
    let opaque: Vec<&Row> = rows.iter().filter(|row| row.opaque).collect();

    for (mode, levels, step) in [(6u8, 16.0, 255.0 / 127.0), (1, 8.0, 255.0 / 127.0)] {
        // Mode 6 once a block; mode 1 at the four partitions predicted
        // best and at the one the quick fit does best with.
        let mut entries: Vec<&Entry> = Vec::new();
        for row in &opaque {
            let of: Vec<&Entry> = row.list.iter().filter(|e| mode_of(e) == mode).collect();
            entries.extend(of.iter().take(4));
            if let Some(best) = of.iter().min_by_key(|e| e.quick)
                && !of.iter().take(4).any(|e| e.choice == best.choice)
            {
                entries.push(best);
            }
        }
        println!(
            "\n## Mode {mode}: {} fits of opaque blocks\n",
            entries.len()
        );

        // By the spread of the subset that spreads most.
        let mut sums = vec![[0f64; 6]; BINS];
        for entry in &entries {
            let (first, second) = (
                outline(&entry.ranked.subsets[0]),
                outline(&entry.ranked.subsets[1]),
            );
            let at = bin(first.2.max(second.2));
            let to = &mut sums[at];
            to[0] += 1.0;
            to[1] += first.1 + second.1;
            to[2] += first.0 * first.2 / (levels - 1.0f64).powi(2)
                + second.0 * second.2 / (levels - 1.0f64).powi(2);
            to[3] += (first.0 + second.0) * 3.0 * step * step / 18.0;
            to[4] += f64::from(entry.quick);
            to[5] += f64::from(entry.reference);
        }
        println!("Means a block, by the spread a pixel of the subset that spreads most:\n");
        println!("| Spread from | Fits | Line | Index | Ends | Quick fit | Reference fit |");
        println!("|---|---|---|---|---|---|---|");
        for (at, s) in sums.iter().enumerate() {
            if s[0] > 0.0 {
                println!(
                    "| {:.3} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
                    bin_from(at),
                    s[0],
                    s[1] / s[0],
                    s[2] / s[0],
                    s[3] / s[0],
                    s[4] / s[0],
                    s[5] / s[0]
                );
            }
        }

        // The measured error as a factor of the line term and a cost a
        // pixel that depends on the subset's spread alone.
        for (label, weighted) in [("every fit alike", false), ("by 1 / (error + 8)", true)] {
            for (what, reference) in [("quick fit", false), ("reference fit", true)] {
                let cases: Vec<Case> = entries
                    .iter()
                    .map(|entry| {
                        let mut factors = vec![(0usize, 0f64)];
                        for subset in &entry.ranked.subsets {
                            let (n, line, spread) = outline(subset);
                            if n > 0.0 {
                                factors[0].1 += line;
                                factors.push((1 + bin(spread), n));
                            }
                        }
                        // Two subsets of one bin are one unknown.
                        if factors.len() == 3 && factors[1].0 == factors[2].0 {
                            factors[1].1 += factors[2].1;
                            factors.pop();
                        }
                        let value = f64::from(if reference {
                            entry.reference
                        } else {
                            entry.quick
                        });
                        let weight = if weighted { 1.0 / (value + 8.0) } else { 1.0 };
                        (factors, value, weight)
                    })
                    .collect();
                let found = solve(&cases, 1 + BINS);
                println!(
                    "\nMode {mode}, {what}, {label}: line factor {:.3}; cost a pixel by spread,",
                    found[0]
                );
                println!("beside the plan's (spread / (K - 1)^2 + 3 * q^2 / 18):\n");
                println!("| Spread from | Fitted | The plan's at the bin's start |");
                println!("|---|---|---|");
                for at in 0..BINS {
                    let gaps: f64 = levels - 1.0;
                    let plan = bin_from(at) / (gaps * gaps) + 3.0 * step * step / 18.0;
                    println!(
                        "| {:.3} | {:.3} | {:.3} |",
                        bin_from(at),
                        found[1 + at],
                        plan
                    );
                }
            }
        }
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
        let (quick, error) =
            measure::fit(&block.rgba, Metric::Uniform, mode6, &args.tuning).expect("mode 6");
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
            let decoded = parsed.decode();
            for channel in 0..3 {
                let values: Vec<String> = decoded
                    .iter()
                    .map(|t| format!("{:3}", t[channel]))
                    .collect();
                println!("  {label} y[{channel}] {}", values.join(" "));
            }
        }
        shown += 1;
        if shown == wanted {
            break;
        }
    }
}

/// The squared error of the colours and of alpha of `bytes` against
/// `rgba`.
fn errors(rgba: &Rgba, bytes: &[u8; 16]) -> (u64, u64) {
    let decoded = Block::parse(bytes).expect("a block").decode();
    let (mut color, mut alpha) = (0, 0);
    for (from, to) in rgba.iter().zip(&decoded) {
        for channel in 0..4 {
            let d = u64::from(from[channel].abs_diff(to[channel]));
            *(if channel < 3 { &mut color } else { &mut alpha }) += d * d;
        }
    }
    (color, alpha)
}

/// FNV-1a over `bytes`, 64 bits, from `hash`.
fn digest(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

/// How many choices deep the whole-image encodes go.
const DEEPEST: usize = 4;

/// What encoding an image gave at each depth of list.
#[derive(Clone, Copy, Default)]
struct Scored {
    color: [u64; DEEPEST],
    alpha: [u64; DEEPEST],
    digest: [u64; DEEPEST],
    modes: [[u32; 8]; DEEPEST],
    opaque: bool,
    pixels: u64,
}

fn score(image: &Image, tuning: &Tuning) -> Scored {
    let (across, down) = image.blocks();
    let mut scored = Scored {
        digest: [0xCBF2_9CE4_8422_2325; DEEPEST],
        opaque: image.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255),
        pixels: 16 * u64::from(across) * u64::from(down),
        ..Scored::default()
    };
    let solid = Encoder::new(&Settings::new(Effort::Reference));
    let none = Ranked {
        choice: Choice::all().next().expect("a choice"),
        predicted: 0.0,
        subsets: [[0.0; 3]; 2],
    };
    for y in 0..down {
        for x in 0..across {
            let rgba = image.block(x, y);
            if rgba.iter().all(|texel| *texel == rgba[0]) {
                // A block of one colour is coded by rule, at any effort.
                let mut bytes = [0u8; 16];
                solid
                    .encode(Pixels::rgba8(rgba.as_flattened(), 4, 4, 16), &mut bytes)
                    .expect("sizes that agree");
                for depth in 0..DEEPEST {
                    scored.digest[depth] = digest(scored.digest[depth], &bytes);
                    scored.modes[depth][5] += 1;
                }
                continue;
            }
            let mut ranked = [none; CHOICES];
            let count = measure::rank(&rgba, Metric::Uniform, tuning, &mut ranked);
            // The floor first: nothing kept is worse than it.
            let mut best = measure::plain(&rgba, Metric::Uniform);
            for depth in 0..DEEPEST {
                if depth < count {
                    let fit = measure::fit(&rgba, Metric::Uniform, ranked[depth].choice, tuning)
                        .expect("a mode the quick fit has");
                    if fit.1 <= best.1 {
                        best = fit;
                    }
                }
                let (color, alpha) = errors(&rgba, &best.0);
                scored.color[depth] += color;
                scored.alpha[depth] += alpha;
                scored.digest[depth] = digest(scored.digest[depth], &best.0);
                let mode = Mode::of(best.0[0]).expect("a mode");
                scored.modes[depth][usize::from(mode.number())] += 1;
            }
        }
    }
    scored
}

fn images(args: &Args) {
    let began = Instant::now();
    let scored = spread(&args.rest, args.threads, |path| {
        let image = load(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        score(&image, &args.tuning)
    });
    println!("Tuning: {:?}\n", args.tuning);
    println!(
        "| Image | Colour PSNR: first choice | best of 2 | of 3 | of 4 | Alpha PSNR, of 4 | Modes of the first choice (1, 5, 6) | Digest, first choice |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for (path, scored) in args.rest.iter().zip(&scored) {
        let color: Vec<String> = (0..DEEPEST)
            .map(|d| {
                format!(
                    "{:.2}",
                    psnr(scored.color[d] as f64, 3.0 * scored.pixels as f64)
                )
            })
            .collect();
        let alpha = if scored.opaque {
            "-".to_string()
        } else {
            let alpha = scored.alpha[DEEPEST - 1] as f64;
            format!("{:.2}", psnr(alpha, scored.pixels as f64))
        };
        let modes = &scored.modes[0];
        println!(
            "| {} | {} | {alpha} | {} {} {} | {:016x} |",
            name(path),
            color.join(" | "),
            modes[1],
            modes[5],
            modes[6],
            scored.digest[0],
        );
    }
    for (label, opaque) in [("without alpha", true), ("with alpha", false)] {
        let of: Vec<&Scored> = scored.iter().filter(|s| s.opaque == opaque).collect();
        if of.is_empty() {
            continue;
        }
        println!(
            "\nImages {label}: {}. Colour PSNR, median and 10th percentile:\n",
            of.len()
        );
        println!("| | First choice | Best of 2 | Best of 3 | Best of 4 |");
        println!("|---|---|---|---|---|");
        let mut cells = [Vec::new(), Vec::new()];
        for depth in 0..DEEPEST {
            let mut all: Vec<f64> = of
                .iter()
                .map(|s| psnr(s.color[depth] as f64, 3.0 * s.pixels as f64))
                .collect();
            all.sort_by(f64::total_cmp);
            // The 10th percentile by the nearest rank.
            let tenth = all[((all.len() as f64 * 0.1).ceil() as usize).max(1) - 1];
            cells[0].push(format!("{:.2}", all[all.len() / 2]));
            cells[1].push(format!("{tenth:.2}"));
        }
        println!("| Median | {} |", cells[0].join(" | "));
        println!("| 10th percentile | {} |", cells[1].join(" | "));
    }
    println!(
        "\n{:.1} s on {} threads",
        began.elapsed().as_secs_f64(),
        args.threads
    );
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
        "explore" => explore(&args),
        "show" => show(&args),
        "images" => images(&args),
        _ => println!("regret sample | oracle | report | calibrate | images: see the file's head"),
    }
}
