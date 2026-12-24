//! The encoder through the crate's own interface: what it writes is
//! always a valid block, its report is the error of the blocks as they
//! decode, the reference effort never does worse than the plainest encode
//! there is, and the same pixels always make the same bytes.
//!
//! The reference effort takes milliseconds a block optimised and a good
//! part of a second unoptimised, so the tests that run it take few and
//! small images in a debug build and more in a release build. Those
//! marked ignored are the long ones: run them in release. The fast and
//! default efforts take microseconds, and every promise is held for them
//! on many more images.

#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{AlphaCounts, Block, Choice, Encoder, Mode, Report, Scratch, Settings};
use pnblock::{Decoder, Effort, Error, Format, Level, Metric, PixelFormat, Pixels, PixelsMut};
use proptest::prelude::*;

// The fuzz target's checks, which it includes too; a file of `tests/`
// would be a test of its own.
#[path = "encode/input.rs"]
mod input;

/// The reference encoder with the uniform metric.
fn reference() -> Encoder {
    Encoder::new(Settings::new(Effort::Reference))
}

/// `settings` with RDO's standard trade where the build has RDO
/// (`unstable-rdo`), and as they are where it hasn't, so that a test of
/// many settings runs in either build.
const fn standard_rdo(settings: Settings) -> Settings {
    #[cfg(feature = "unstable-rdo")]
    return settings.with_rdo(Rdo::Standard);
    #[cfg(not(feature = "unstable-rdo"))]
    settings
}

/// As [`standard_rdo`], with the trade for normal maps.
const fn normal_map_rdo(settings: Settings) -> Settings {
    #[cfg(feature = "unstable-rdo")]
    return settings.with_rdo(Rdo::NormalMap);
    #[cfg(not(feature = "unstable-rdo"))]
    settings
}

/// The blocks RDO changed, as `report` counts them: none in a build
/// without RDO, as in one with it where the settings don't ask for it.
fn rewritten(report: &Report) -> Option<u64> {
    #[cfg(feature = "unstable-rdo")]
    return report.rewritten();
    #[cfg(not(feature = "unstable-rdo"))]
    {
        let _ = report;
        None
    }
}

/// Every effort.
const EFFORTS: [Effort; 5] = [
    Effort::Reference,
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
];

/// The efforts that decide in closed form, quick enough for many images.
const QUICK: [Effort; 4] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
];

/// Any effort.
fn efforts() -> impl Strategy<Value = Effort> {
    prop_oneof![
        Just(Effort::Reference),
        Just(Effort::Fastest),
        Just(Effort::Faster),
        Just(Effort::Fast),
        Just(Effort::Default)
    ]
}

/// `debug` cases in a build with debug assertions, which is many times
/// slower, and `release` otherwise.
fn cases(debug: u32, release: u32) -> ProptestConfig {
    ProptestConfig::with_cases(if cfg!(debug_assertions) {
        debug
    } else {
        release
    })
}

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// An image as RGBA, four bytes a pixel, with no gap between its rows.
#[derive(Clone, Debug)]
struct Image {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl Image {
    fn pixels(&self) -> Pixels<'_> {
        Pixels::rgba8(&self.rgba, self.width, self.height, 4 * self.width as usize)
    }

    fn across(&self) -> usize {
        self.width.div_ceil(4) as usize
    }

    fn blocks(&self) -> usize {
        self.across() * self.height.div_ceil(4) as usize
    }

    /// The pixels of block `n` that the image has: each one's place in the
    /// block, 0 to 15, and where its four bytes begin.
    fn block(&self, n: usize) -> Vec<(usize, usize)> {
        let (left, top) = (4 * (n % self.across()), 4 * (n / self.across()));
        let (width, height) = (self.width as usize, self.height as usize);
        let mut all = Vec::new();
        for y in top..height.min(top + 4) {
            for x in left..width.min(left + 4) {
                all.push((4 * (y - top) + (x - left), 4 * (y * width + x)));
            }
        }
        all
    }

    /// Whether every pixel the image has in block `n` is opaque.
    fn opaque(&self, n: usize) -> bool {
        self.block(n)
            .iter()
            .all(|&(_, at)| self.rgba[at + 3] == 255)
    }

    /// A made-up image: `color` and `alpha` each pick a kind of content,
    /// and `seed` the rest.
    fn made(width: u32, height: u32, color: u8, alpha: u8, seed: u64) -> Self {
        let mut random = Random(seed);
        let ends: [[u8; 4]; 2] = [random.next().to_le_bytes(), random.next().to_le_bytes()]
            .map(|bytes| [bytes[0], bytes[1], bytes[2], bytes[3]]);
        let mut rgba = Vec::with_capacity(4 * (width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let noise = random.next().to_le_bytes();
                let mut pixel = [0u8; 4];
                for channel in 0..4 {
                    let [low, high] = [ends[0][channel], ends[1][channel]].map(i32::from);
                    let kind = if channel < 3 { color } else { alpha };
                    pixel[channel] = match kind {
                        // Noise.
                        0 => noise[channel],
                        // Two colours with a hard edge between them.
                        1 => ends[usize::from(noise[4] & 1)][channel],
                        // A ramp from one colour to the other, a little
                        // rough.
                        2 => {
                            let along = (x + y) as i32;
                            let span = (width + height - 1).max(2) as i32 - 1;
                            let value = low + (high - low) * along / span;
                            (value + i32::from(noise[channel] % 5) - 2).clamp(0, 255) as u8
                        }
                        // One colour, or nearly.
                        _ => (low + i32::from(noise[channel] % 3) - 1).clamp(0, 255) as u8,
                    };
                }
                match alpha {
                    4 => pixel[3] = 255,
                    5 => pixel[3] = if noise[5].is_multiple_of(4) { 0 } else { 255 },
                    _ => {}
                }
                rgba.extend_from_slice(&pixel);
            }
        }
        Self {
            width,
            height,
            rgba,
        }
    }
}

/// Made-up images of up to `side` pixels a side: every kind of colour
/// with every kind of alpha, opaque ones most often.
fn images(side: u32) -> impl Strategy<Value = Image> {
    let alpha = prop_oneof![4 => Just(4u8), 1 => Just(5u8), 2 => 0..4u8];
    (1..=side, 1..=side, 0..4u8, alpha, any::<u64>()).prop_map(
        |(width, height, color, alpha, seed)| Image::made(width, height, color, alpha, seed),
    )
}

/// Made-up images of sixteen blocks and up, as many as the vector code
/// takes at once: wide ones, whose every row of blocks is more than that,
/// ones of several rows, and ones of 256 blocks and up, as many as an
/// encode's batch.
fn large_images() -> impl Strategy<Value = Image> {
    let size = prop_oneof![
        (61..=90u32, 1..=9u32),
        (13..=29u32, 13..=29u32),
        (253..=284u32, 13..=20u32),
    ];
    let alpha = prop_oneof![4 => Just(4u8), 1 => Just(5u8), 2 => 0..4u8];
    (size, 0..4u8, alpha, any::<u64>()).prop_map(|((width, height), color, alpha, seed)| {
        Image::made(width, height, color, alpha, seed)
    })
}

/// [`images`], one in three of them large.
fn images_of_any_size(side: u32) -> impl Strategy<Value = Image> {
    prop_oneof![2 => images(side), 1 => large_images()]
}

/// `blocks` as both decoders give them, which agree: RGBA with no gap
/// between the rows.
fn decode(blocks: &[u8], width: u32, height: u32) -> Vec<u8> {
    let len = 4 * (width * height) as usize;
    let mut pixels = [vec![0u8; len], vec![0u8; len]];
    for (out, decoder) in pixels
        .iter_mut()
        .zip([Decoder::reference(), Decoder::new()])
    {
        let out = PixelsMut::new(out, width, height, 4 * width as usize, PixelFormat::Rgba8);
        decoder
            .decode(Format::Bc7, blocks, out)
            .expect("the image's own blocks");
    }
    assert_eq!(
        pixels[0], pixels[1],
        "the fast decoder against the reference"
    );
    let [decoded, _] = pixels;
    decoded
}

/// The squared error of each block of `image` as `decoded`, a unit in
/// each channel counted as `weights`.
fn errors(image: &Image, decoded: &[u8], weights: [u64; 4]) -> Vec<u64> {
    (0..image.blocks())
        .map(|n| {
            let mut error = 0;
            for (_, at) in image.block(n) {
                for channel in 0..4 {
                    let d = u64::from(image.rgba[at + channel].abs_diff(decoded[at + channel]));
                    error += weights[channel] * d * d;
                }
            }
            error
        })
        .collect()
}

/// Holds `blocks`, an encode of `image`, to everything an encode
/// promises of any blocks it writes, and `report` to what they decode to.
fn check(image: &Image, blocks: &[u8], report: &Report, weights: [u64; 4]) {
    assert_eq!(blocks.len(), 16 * image.blocks());
    let decoded = decode(blocks, image.width, image.height);
    let errors = errors(image, &decoded, weights);
    let mut modes = [0u64; 8];
    for (n, bytes) in blocks.as_chunks::<16>().0.iter().enumerate() {
        assert_ne!(bytes[0], 0, "block {n} is the reserved one");
        let block = Block::parse(bytes).expect("a first byte that is not 0");
        // The fields are in range, and each anchor's index is short of
        // its top bit: the block packs to the same bytes.
        assert_eq!(block.pack(), Ok(*bytes), "block {n}");
        assert!(Choice::of(&block).is_some(), "block {n}");
        modes[usize::from(block.mode.number())] += 1;
        // Alpha that doesn't count is not looked at.
        if weights[3] == 0 {
            continue;
        }
        if image.opaque(n) {
            // Opaque at every pixel, those beyond the image too.
            let texels = block.decode();
            assert!(texels.iter().all(|texel| texel[3] == 255), "block {n}");
        } else {
            assert_ne!(block.mode.alpha_bits(), 0, "block {n} has alpha");
        }
    }
    assert_eq!(report.error(), errors.iter().sum::<u64>());
    assert_eq!(report.worst(), errors.iter().copied().max().unwrap_or(0));
    assert_eq!(
        report.pixels(),
        u64::from(image.width) * u64::from(image.height)
    );
    assert_eq!(report.blocks(), image.blocks() as u64);
    for mode in Mode::ALL {
        assert_eq!(report.blocks_of(mode), modes[usize::from(mode.number())]);
    }
}

/// The error of the plainest encode of block `n` of `image`: mode 6, each
/// channel's least and greatest values cut to seven bits as the two
/// endpoints, both P-bits set, and each pixel at the index that decodes
/// nearest it.
fn trivial_mode_6(image: &Image, n: usize) -> u64 {
    let present = image.block(n);
    let mut block = Block::new(Mode::new(6).expect("a mode"));
    for channel in 0..4 {
        let values = present.iter().map(|&(_, at)| image.rgba[at + channel]);
        block.endpoints[0][0][channel] = values.clone().min().expect("a pixel") >> 1;
        block.endpoints[0][1][channel] = values.max().expect("a pixel") >> 1;
    }
    block.p_bits[0] = [1, 1];
    let palette: Vec<[u8; 4]> = (0..16)
        .map(|index| {
            block.indices = [index; 16];
            block.decode()[0]
        })
        .collect();
    let distance = |texel: &[u8; 4], at: usize| -> u64 {
        (0..4)
            .map(|channel| u64::from(texel[channel].abs_diff(image.rgba[at + channel])).pow(2))
            .sum()
    };
    block.indices = [0; 16];
    for &(pixel, at) in &present {
        let nearest = (0..16).min_by_key(|&index| distance(&palette[index], at));
        block.indices[pixel] = nearest.expect("sixteen indices") as u8;
    }
    block.order_anchors();
    let texels = Block::parse(&block.pack().expect("fields in range"))
        .expect("a block")
        .decode();
    present
        .iter()
        .map(|&(pixel, at)| distance(&texels[pixel], at))
        .sum()
}

/// The choice of each of `blocks`.
fn choices(blocks: &[u8]) -> Vec<Choice> {
    blocks
        .as_chunks::<16>()
        .0
        .iter()
        .map(|bytes| {
            let block = Block::parse(bytes).expect("a block");
            Choice::of(&block).expect("a block's own choice")
        })
        .collect()
}

/// Everything an encode with `effort` promises, of one image.
fn an_effort_keeps_its_promises(image: &Image, effort: Effort) {
    let encoder = Encoder::new(Settings::new(effort));
    let mut blocks = vec![0xE7u8; 16 * image.blocks()];
    let report = encoder
        .encode(image.pixels(), &mut blocks)
        .expect("sizes that agree");
    check(image, &blocks, &report, [1; 4]);

    // The reference effort's blocks are no worse than the plainest encode
    // of them. The others' bar is a quality measured texture by texture,
    // and not a block's.
    if effort == Effort::Reference {
        let decoded = decode(&blocks, image.width, image.height);
        for (n, &error) in errors(image, &decoded, [1; 4]).iter().enumerate() {
            let floor = trivial_mode_6(image, n);
            assert!(error <= floor, "block {n}: {error} over {floor}");
        }
    }

    // The same bytes again, and from the same pixels in another order of
    // bytes, behind a stride with other bytes in its gaps.
    let (width, height) = (image.width as usize, image.height as usize);
    let stride = 4 * width + 5;
    let mut bgra = vec![0x5Au8; stride * height];
    for y in 0..height {
        for x in 0..width {
            let [r, g, b, a]: [u8; 4] = image.rgba[4 * (y * width + x)..][..4]
                .try_into()
                .expect("four bytes");
            bgra[y * stride + 4 * x..][..4].copy_from_slice(&[b, g, r, a]);
        }
    }
    let pixels = Pixels::bgra8(&bgra, image.width, image.height, stride);
    let mut again = vec![0u8; blocks.len()];
    assert_eq!(encoder.encode(pixels, &mut again), Ok(report));
    assert_eq!(again, blocks, "the same pixels as BGRA");

    // Its own choices make its blocks again.
    let choices = choices(&blocks);
    let mut told = vec![0u8; blocks.len()];
    let retold = encoder
        .job(image.pixels(), &mut told)
        .choices(&choices)
        .encode();
    assert_eq!(retold, Ok(report));
    assert_eq!(told, blocks, "an encode's own choices");
}

proptest! {
    #![proptest_config(cases(5, 64))]

    #[test]
    fn the_reference_effort_keeps_its_promises_of_small_images(image in images(6)) {
        an_effort_keeps_its_promises(&image, Effort::Reference);
    }
}

proptest! {
    #![proptest_config(cases(96, 768))]

    #[test]
    fn the_quick_efforts_keep_their_promises(
        image in images_of_any_size(17),
        effort in 0..QUICK.len(),
    ) {
        an_effort_keeps_its_promises(&image, QUICK[effort]);
    }
}

proptest! {
    #![proptest_config(cases(96, 768))]

    #[test]
    #[ignore = "the release count of the property above: run it in release"]
    fn the_quick_efforts_keep_their_promises_at_length(
        image in images_of_any_size(17),
        effort in 0..QUICK.len(),
    ) {
        an_effort_keeps_its_promises(&image, QUICK[effort]);
    }
}

/// Images whose encodes once broke a promise, as proptest shrank them, at
/// the effort each broke it at.
#[test]
fn the_efforts_keep_their_promises_where_they_once_broke_them() {
    let image = |width, height, rgba: &[u8]| Image {
        width,
        height,
        rgba: rgba.to_vec(),
    };
    let broken = [
        (
            image(
                2,
                2,
                &[
                    79, 69, 9, 255, 236, 129, 76, 255, 155, 116, 168, 255, 234, 162, 126, 255,
                ],
            ),
            Effort::Fast,
        ),
        (
            image(1, 2, &[79, 69, 9, 255, 236, 129, 76, 255]),
            Effort::Default,
        ),
        (
            image(
                9,
                3,
                &[
                    18, 112, 61, 255, 18, 112, 61, 255, 183, 71, 247, 255, 18, 112, 61, 255, 18,
                    112, 61, 0, 18, 112, 61, 255, 183, 71, 247, 255, 18, 112, 61, 255, 183, 71,
                    247, 255, 18, 112, 61, 255, 18, 112, 61, 255, 18, 112, 61, 255, 183, 71, 247,
                    255, 183, 71, 247, 255, 183, 71, 247, 255, 18, 112, 61, 255, 183, 71, 247, 255,
                    183, 71, 247, 0, 18, 112, 61, 0, 18, 112, 61, 255, 183, 71, 247, 255, 183, 71,
                    247, 255, 18, 112, 61, 0, 183, 71, 247, 255, 18, 112, 61, 255, 18, 112, 61,
                    255, 183, 71, 247, 255,
                ],
            ),
            Effort::Default,
        ),
    ];
    for (image, effort) in broken {
        an_effort_keeps_its_promises(&image, effort);
    }
}

proptest! {
    #![proptest_config(cases(8, 400))]

    #[test]
    #[ignore = "minutes unoptimised: run it in release"]
    fn the_reference_effort_keeps_its_promises_at_length(image in images(13)) {
        an_effort_keeps_its_promises(&image, Effort::Reference);
    }
}

/// What the sixteen bytes that choose an encode for [`input::check`] say,
/// field by field, as its layout has them.
#[derive(Clone, Copy, Debug)]
struct Header {
    width: u8,
    height: u8,
    /// The bytes a row's stride runs past it, up to 7.
    past: u8,
    /// RGBA, BGRA, RGB, or RGBA in a large image ([`input::size`]).
    order: u8,
    /// The bands' block rows less 1.
    band: u8,
    /// In `Effort`'s order.
    effort: u8,
    /// Uniform, perceptual or the weights.
    metric: u8,
    /// None, standard or for normal maps.
    rdo: u8,
    exact_extremes: bool,
    threshold: Option<u8>,
    /// The effort that encodes again, in `Effort`'s order.
    escalation: Option<u8>,
    alpha_counts: bool,
    clear_color_ignored: bool,
    /// Whether `Job::choices` is checked, told the encode's own choices and
    /// then choices read from the pixels' bytes.
    told: bool,
    /// The machine's best, then in `Level`'s order.
    level: u8,
    /// None, then pixels a byte short, a stride a byte short, a block too
    /// few and a block too many.
    fault: u8,
    /// The bytes the buffer runs past the image, up to 3.
    extra: u8,
    step: u8,
    flat: u8,
    weights: [u16; 4],
}

impl Header {
    /// The sixteen bytes.
    fn bytes(&self) -> [u8; 16] {
        let mut bytes = [
            self.width | self.past << 5,
            self.height | self.order << 5 | self.band << 7,
            self.effort | self.metric << 3 | self.rdo << 5 | u8::from(self.exact_extremes) << 7,
            u8::from(self.threshold.is_some())
                | u8::from(self.escalation.is_some()) << 1
                | self.escalation.unwrap_or(0) << 2
                | u8::from(self.alpha_counts) << 5
                | u8::from(self.clear_color_ignored) << 6
                | u8::from(self.told) << 7,
            self.threshold.unwrap_or(0),
            self.level | self.fault << 3 | self.extra << 6,
            self.step,
            self.flat,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        for (c, weight) in self.weights.iter().enumerate() {
            bytes[8 + 2 * c..][..2].copy_from_slice(&weight.to_le_bytes());
        }
        bytes
    }
}

/// Headers of images up to 31 pixels a side, most up to 9 and one in four
/// of sixteen blocks or more, and one in sixteen of 256 blocks or more, in
/// every pixel order, with every setting and at every level, of sizes that
/// agree but for one in eight.
fn headers() -> impl Strategy<Value = Header> {
    let side = || prop_oneof![3 => 1..=9u8, 1 => 0..32u8];
    let sides = prop_oneof![3 => (side(), side()), 1 => (13..32u8, 13..32u8)];
    let order = prop_oneof![15 => 0..3u8, 1 => Just(3u8)];
    let image = (sides, 0..8u8, order, 0..2u8);
    let settings = (
        0..5u8,
        0..3u8,
        0..3u8,
        any::<bool>(),
        prop::option::of(prop_oneof![0..24u8, any::<u8>()]),
        prop::option::of(0..5u8),
        any::<bool>(),
        any::<bool>(),
        any::<bool>(),
    );
    let rest = (
        0..6u8,
        prop_oneof![7 => Just(0u8), 1 => 1..=4u8],
        0..4u8,
        prop_oneof![Just(0u8), any::<u8>()],
        any::<u8>(),
        prop_oneof![any::<[u16; 4]>(), prop::array::uniform4(0..3u16)],
    );
    (image, settings, rest).prop_map(
        |(
            ((width, height), past, order, band),
            (effort, metric, rdo, exact_extremes, threshold, escalation, alpha_counts, clear, told),
            (level, fault, extra, step, flat, weights),
        )| Header {
            width,
            height,
            past,
            order,
            band,
            effort,
            metric,
            rdo,
            exact_extremes,
            threshold,
            escalation,
            alpha_counts,
            clear_color_ignored: clear,
            told,
            level,
            fault,
            extra,
            step,
            flat,
            weights,
        },
    )
}

/// The bytes of an input for [`input::check`] after its header's.
#[derive(Clone, Debug)]
enum Source {
    /// A few bytes, repeated and stepped to fill the buffer.
    Repeated(Vec<u8>),
    /// A made-up image, each pixel in its place in the header's order and
    /// stride, and bytes of the seed's between its rows.
    Made { color: u8, alpha: u8, seed: u64 },
}

impl Source {
    /// The bytes for `header`'s image: a made-up image's run past it, so
    /// that none is repeated.
    fn bytes(&self, header: &Header) -> Vec<u8> {
        let [shape, tall, ..] = header.bytes();
        let (width, height) = input::size(shape, tall);
        let (width, height) = (width as usize, height as usize);
        match *self {
            Self::Repeated(ref bytes) => bytes.clone(),
            Self::Made { .. } if width == 0 || height == 0 => Vec::new(),
            Self::Made { color, alpha, seed } => {
                let image = Image::made(width as u32, height as u32, color, alpha, seed);
                let bytes = if header.order == 2 { 3 } else { 4 };
                let stride = bytes * width + usize::from(header.past);
                let mut random = Random(!seed);
                let mut out: Vec<u8> = (0..stride * height + 4)
                    .map(|_| random.next() as u8)
                    .collect();
                for (at, &[r, g, b, a]) in image.rgba.as_chunks::<4>().0.iter().enumerate() {
                    let pixel = if header.order == 1 {
                        [b, g, r, a]
                    } else {
                        [r, g, b, a]
                    };
                    let to = at / width * stride + at % width * bytes;
                    out[to..to + bytes].copy_from_slice(&pixel[..bytes]);
                }
                out
            }
        }
    }
}

/// The bytes after a header: made-up images most often, with alpha of
/// every kind, opaque ones most often, and a few bytes repeated else.
fn sources() -> impl Strategy<Value = Source> {
    let alpha = prop_oneof![4 => Just(4u8), 1 => Just(5u8), 2 => 0..4u8];
    prop_oneof![
        1 => prop::collection::vec(any::<u8>(), 0..=12).prop_map(Source::Repeated),
        3 => (0..4u8, alpha, any::<u64>())
            .prop_map(|(color, alpha, seed)| Source::Made { color, alpha, seed }),
    ]
}

proptest! {
    #![proptest_config(cases(512, 2048))]

    /// Every promise an encode makes, under every setting, pixel order and
    /// stride, at every level the machine has, with a scratch, in bands and
    /// told each block's choice, as the fuzz target holds them:
    /// [`input::check`]. A failing case's header's bytes and then its
    /// source's are an input to replay in the fuzz target.
    #[test]
    fn every_setting_keeps_the_encoders_promises(
        header in headers(),
        source in sources(),
    ) {
        input::check(&[&header.bytes()[..], &source.bytes(&header)].concat());
    }
}

proptest! {
    #![proptest_config(cases(512, 16384))]

    #[test]
    #[ignore = "minutes unoptimised: run it in release"]
    fn every_setting_keeps_the_encoders_promises_at_length(
        header in headers(),
        source in sources(),
    ) {
        input::check(&[&header.bytes()[..], &source.bytes(&header)].concat());
    }
}

/// `image` with alpha of every kind but opaque, and some of its pixels,
/// as `seed` picks them, at an alpha of 0 or 255.
fn with_extremes(mut image: Image, seed: u64) -> Image {
    let mut random = Random(seed);
    for pixel in image.rgba.as_chunks_mut::<4>().0 {
        match random.next() % 8 {
            0 | 1 => pixel[3] = 0,
            2 | 3 => pixel[3] = 255,
            _ => {}
        }
    }
    image
}

/// Made-up images of up to `side` pixels a side whose alpha is of any
/// kind but opaque, with pixels at 0 and at 255 among the rest.
fn extreme_images(side: u32) -> impl Strategy<Value = Image> {
    let alpha = prop_oneof![0..4u8, Just(5u8)];
    (1..=side, 1..=side, 0..4u8, alpha, any::<u64>()).prop_map(
        |(width, height, color, alpha, seed)| {
            with_extremes(Image::made(width, height, color, alpha, seed), !seed)
        },
    )
}

/// Holds every pixel of `image` whose alpha is 0 or 255 to decode to
/// exactly that in `blocks`.
fn extremes_kept(image: &Image, blocks: &[u8], what: &str) {
    let decoded = decode(blocks, image.width, image.height);
    for (at, (pixel, decoded)) in image
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(decoded.as_chunks::<4>().0)
        .enumerate()
    {
        if pixel[3] == 0 || pixel[3] == 255 {
            assert_eq!(decoded[3], pixel[3], "{what}: pixel {at}");
        }
    }
}

/// With exact extremes, `effort` keeps every alpha of 0 and 255 of
/// `image`: at every level the machine has, each making the same blocks;
/// under each metric that counts alpha; with an escalation and with the
/// pass for size; and its own choices told back make its blocks again.
/// Where alpha counts nothing it is free, and the encode is only valid.
fn exact_extremes_are_kept(image: &Image, effort: Effort) {
    let metrics = [
        Metric::Uniform,
        Metric::Perceptual,
        Metric::Weights([3, 5, 1, 2]),
        Metric::Weights([1, 2, 3, 0]),
    ];
    for metric in metrics {
        let counts = !matches!(metric, Metric::Weights([_, _, _, 0]));
        let settings = Settings::new(effort)
            .with_metric(metric)
            .with_exact_extremes(true);
        let mut first: Option<(Vec<u8>, Report)> = None;
        for level in Level::available() {
            let encoder = Encoder::at(settings, level).expect("a level it has");
            let mut blocks = vec![0u8; 16 * image.blocks()];
            let report = encoder
                .encode(image.pixels(), &mut blocks)
                .expect("sizes that agree");
            if let Some((made, made_report)) = &first {
                assert_eq!(
                    (&blocks, &report),
                    (made, made_report),
                    "{metric:?} {level:?}"
                );
            } else {
                if counts {
                    extremes_kept(image, &blocks, &format!("{effort:?} {metric:?}"));
                }
                let choices = choices(&blocks);
                let mut told = vec![0u8; blocks.len()];
                let retold = encoder
                    .job(image.pixels(), &mut told)
                    .choices(&choices)
                    .encode();
                assert_eq!(retold, Ok(report), "{metric:?}: told");
                assert_eq!(told, blocks, "{metric:?}: an encode's own choices");
                first = Some((blocks, report));
            }
        }
        if !counts || effort == Effort::Reference {
            continue;
        }
        // Each block over a threshold encoded again, and every block chosen
        // again for its size.
        let more = [
            settings.with_threshold(8).with_escalation(Effort::Default),
            #[cfg(feature = "unstable-rdo")]
            settings.with_rdo(Rdo::Standard),
            #[cfg(feature = "unstable-rdo")]
            settings.with_rdo(Rdo::NormalMap),
        ];
        for settings in more {
            let mut blocks = vec![0u8; 16 * image.blocks()];
            Encoder::new(settings)
                .encode(image.pixels(), &mut blocks)
                .expect("sizes that agree");
            extremes_kept(image, &blocks, &format!("{settings:?}"));
        }
    }
}

proptest! {
    #![proptest_config(cases(48, 384))]

    #[test]
    fn the_quick_efforts_keep_exact_extremes(
        image in extreme_images(17),
        effort in 0..QUICK.len(),
    ) {
        exact_extremes_are_kept(&image, QUICK[effort]);
    }
}

proptest! {
    #![proptest_config(cases(3, 32))]

    #[test]
    fn the_reference_effort_keeps_exact_extremes(image in extreme_images(6)) {
        exact_extremes_are_kept(&image, Effort::Reference);
    }
}

proptest! {
    #![proptest_config(cases(3, 32))]

    #[test]
    #[ignore = "the release count of the property above: run it in release"]
    fn the_reference_effort_keeps_exact_extremes_at_length(image in extreme_images(6)) {
        exact_extremes_are_kept(&image, Effort::Reference);
    }
}

/// The pairs of colours that are equal on every pixel of `rgba`: red and
/// green, red and blue, green and blue, a bit each.
fn ties(rgba: &[u8]) -> u8 {
    let mut ties = 0b111;
    for pixel in rgba.as_chunks::<4>().0 {
        ties &= u8::from(pixel[0] == pixel[1])
            | u8::from(pixel[0] == pixel[2]) << 1
            | u8::from(pixel[1] == pixel[2]) << 2;
    }
    ties
}

/// Made-up images whose colours are tied on every pixel, as `tie` says:
/// grey, or red and green alike, or red and blue, or green and blue.
fn tied(image: &Image, tie: u8) -> Image {
    let mut tied = image.clone();
    for pixel in tied.rgba.as_chunks_mut::<4>().0 {
        match tie {
            0 => [pixel[1], pixel[2]] = [pixel[0]; 2],
            1 => pixel[1] = pixel[0],
            2 => pixel[2] = pixel[0],
            _ => pixel[2] = pixel[1],
        }
    }
    tied
}

proptest! {
    #![proptest_config(cases(96, 768))]

    /// Colours equal on every pixel of a block decode equal: a grey block
    /// stays grey, and two colours alike stay alike, whatever the rest of
    /// the block holds, at every quick effort.
    #[test]
    fn colors_equal_on_every_pixel_decode_equal(
        image in images_of_any_size(13),
        tie in 0..4u8,
        effort in 0..QUICK.len(),
    ) {
        let image = tied(&image, tie);
        let encoder = Encoder::new(Settings::new(QUICK[effort]));
        let mut blocks = vec![0u8; 16 * image.blocks()];
        encoder
            .encode(image.pixels(), &mut blocks)
            .expect("sizes that agree");
        let decoded = decode(&blocks, image.width, image.height);
        for n in 0..image.blocks() {
            let pixels = image.block(n);
            let bytes = |rgba: &[u8]| -> Vec<u8> {
                pixels.iter().flat_map(|&(_, at)| rgba[at..at + 4].to_vec()).collect()
            };
            let source = ties(&bytes(&image.rgba));
            let kept = ties(&bytes(&decoded));
            prop_assert_eq!(kept & source, source, "block {}", n);
        }
    }
}

/// Every choice, obeyed for one block, and the reference effort as the
/// best of those the block's alpha allows.
fn every_choice_is_obeyed(image: &Image) {
    assert_eq!(image.blocks(), 1);
    let encoder = reference();
    let opaque = image.opaque(0);
    let solid = image
        .block(0)
        .windows(2)
        .all(|pair| image.rgba[pair[0].1..pair[0].1 + 4] == image.rgba[pair[1].1..pair[1].1 + 4]);
    let mut least = u64::MAX;
    let mut count = 0;
    for choice in Choice::all() {
        let mut bytes = [0u8; 16];
        let report = encoder
            .job(image.pixels(), &mut bytes)
            .choices(&[choice])
            .encode()
            .expect("sizes that agree");
        // Told a mode without alpha, a block with alpha decodes opaque,
        // which `check` would take for a fault.
        if opaque || choice.mode().alpha_bits() != 0 {
            check(image, &bytes, &report, [1; 4]);
            least = least.min(report.error());
        } else {
            let decoded = decode(&bytes, image.width, image.height);
            assert!(
                decoded
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| pixel[3] == 255)
            );
            assert_eq!(
                report.error(),
                errors(image, &decoded, [1; 4]).iter().sum::<u64>()
            );
        }
        let block = Block::parse(&bytes).expect("a block");
        assert_eq!(Choice::of(&block), Some(choice));
        assert_eq!(block.pack(), Ok(bytes));
        assert_eq!(report.blocks_of(choice.mode()), 1);
        count += 1;
    }
    assert_eq!(count, Choice::COUNT);

    // The search stops fits that cannot win short; it must find the same
    // least all the same. One colour is coded by rule, and exactly.
    let mut bytes = [0u8; 16];
    let report = encoder
        .encode(image.pixels(), &mut bytes)
        .expect("sizes that agree");
    assert_eq!(report.error(), if solid { 0 } else { least });
    assert!(report.error() <= least);
}

/// Every choice, obeyed by the quick fit for one block: each block is
/// valid, and the report is its error as it decodes.
fn every_choice_is_obeyed_by_the_quick_fit(image: &Image, effort: Effort) {
    assert_eq!(image.blocks(), 1);
    let encoder = Encoder::new(Settings::new(effort));
    let opaque = image.opaque(0);
    for choice in Choice::all() {
        let mut bytes = [0u8; 16];
        let report = encoder
            .job(image.pixels(), &mut bytes)
            .choices(&[choice])
            .encode()
            .expect("sizes that agree");
        let decoded = decode(&bytes, image.width, image.height);
        assert_eq!(
            report.error(),
            errors(image, &decoded, [1; 4]).iter().sum::<u64>()
        );
        if opaque || choice.mode().alpha_bits() != 0 {
            check(image, &bytes, &report, [1; 4]);
        }
        let block = Block::parse(&bytes).expect("a block");
        assert_eq!(Choice::of(&block), Some(choice));
        assert_eq!(block.pack(), Ok(bytes));
    }
}

proptest! {
    #![proptest_config(cases(24, 256))]

    #[test]
    fn every_choice_is_obeyed_by_the_quick_efforts(
        (width, height) in (1..=4u32, 1..=4u32),
        color in 0..4u8,
        alpha in prop_oneof![3 => Just(4u8), 1 => Just(5u8), 2 => 0..4u8],
        seed in any::<u64>(),
        effort in 0..QUICK.len(),
    ) {
        let image = Image::made(width, height, color, alpha, seed);
        every_choice_is_obeyed_by_the_quick_fit(&image, QUICK[effort]);
    }
}

proptest! {
    #![proptest_config(cases(3, 48))]

    #[test]
    fn every_choice_is_obeyed_and_the_reference_effort_is_the_best_of_them(
        (width, height) in (1..=4u32, 1..=4u32),
        color in 0..4u8,
        alpha in prop_oneof![3 => Just(4u8), 1 => Just(5u8), 2 => 0..4u8],
        seed in any::<u64>(),
    ) {
        every_choice_is_obeyed(&Image::made(width, height, color, alpha, seed));
    }
}

proptest! {
    #![proptest_config(cases(3, 48))]

    #[test]
    #[ignore = "the release count of the property above: run it in release"]
    fn every_choice_is_obeyed_and_the_reference_effort_is_the_best_of_them_at_length(
        (width, height) in (1..=4u32, 1..=4u32),
        color in 0..4u8,
        alpha in prop_oneof![3 => Just(4u8), 1 => Just(5u8), 2 => 0..4u8],
        seed in any::<u64>(),
    ) {
        every_choice_is_obeyed(&Image::made(width, height, color, alpha, seed));
    }
}

#[test]
fn a_block_of_one_color_comes_back_exactly_and_always_as_the_same_bytes() {
    for effort in EFFORTS {
        a_block_of_one_color_comes_back_exactly(effort);
    }
}

fn a_block_of_one_color_comes_back_exactly(effort: Effort) {
    let encoder = Encoder::new(Settings::new(effort));
    // The channels are coded apart, so every value of each beside a few
    // of the others is every case there is.
    for others in [0u8, 127, 128, 255] {
        for channel in 0..4 {
            for value in 0..=255u8 {
                let mut color = [others; 4];
                color[channel] = value;
                let image = Image {
                    width: 4,
                    height: 4,
                    rgba: color.repeat(16),
                };
                let mut bytes = [0u8; 16];
                let report = encoder
                    .encode(image.pixels(), &mut bytes)
                    .expect("sizes that agree");
                assert_eq!(report.error(), 0, "{color:?}");
                assert_eq!(report.blocks_of(Mode::new(5).expect("a mode")), 1);
                assert_eq!(decode(&bytes, 4, 4), image.rgba, "{color:?}");
                check(&image, &bytes, &report, [1; 4]);
                // Every block of one colour is the same block, whatever
                // the image's size leaves of it.
                for (width, height) in [(1, 1), (3, 2), (9, 6)] {
                    let image = Image {
                        width,
                        height,
                        rgba: color.repeat((width * height) as usize),
                    };
                    let mut blocks = vec![0u8; 16 * image.blocks()];
                    let report = encoder
                        .encode(image.pixels(), &mut blocks)
                        .expect("sizes that agree");
                    assert_eq!(report.error(), 0);
                    assert!(
                        blocks
                            .as_chunks::<16>()
                            .0
                            .iter()
                            .all(|block| *block == bytes)
                    );
                    // Told the rule's own choice, the fitter gives the
                    // rule's block.
                    let told = choices(&blocks);
                    let mut again = vec![0u8; blocks.len()];
                    assert_eq!(
                        encoder
                            .job(image.pixels(), &mut again)
                            .choices(&told)
                            .encode(),
                        Ok(report)
                    );
                    assert_eq!(again, blocks);
                }
            }
        }
    }
}

#[test]
fn pixels_without_alpha_are_opaque_ones() {
    let encoder = reference();
    let image = Image::made(7, 5, 2, 4, 11);
    let rgb: Vec<u8> = image
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let choices =
        vec![Choice::new(Mode::new(6).expect("a mode"), 0, 0, false).expect("a choice"); 4];
    let mut from_rgba = vec![0u8; 64];
    let mut from_rgb = vec![1u8; 64];
    let report = encoder
        .job(image.pixels(), &mut from_rgba)
        .choices(&choices)
        .encode();
    // Three bytes a pixel, and a stride with two bytes over.
    let stride = 3 * 7 + 2;
    let mut padded = vec![0xA5u8; stride * 5];
    for y in 0..5 {
        padded[y * stride..][..21].copy_from_slice(&rgb[21 * y..][..21]);
    }
    let pixels = Pixels::rgb8(&padded, 7, 5, stride);
    assert_eq!((pixels.width(), pixels.height()), (7, 5));
    assert_eq!(
        encoder
            .job(pixels, &mut from_rgb)
            .choices(&choices)
            .encode(),
        report
    );
    assert_eq!(from_rgb, from_rgba);
    check(
        &image,
        &from_rgb,
        &report.expect("sizes that agree"),
        [1; 4],
    );
}

proptest! {
    #![proptest_config(cases(24, 256))]

    #[test]
    fn pixels_beyond_the_image_and_bytes_between_its_rows_change_nothing(
        (width, height) in (1..=9u32, 1..=9u32),
        (color, alpha) in (0..4u8, 0..6u8),
        seed in any::<u64>(),
        over in 0..7usize,
        fill in any::<[u8; 2]>(),
        choice in (0..512u16).prop_filter_map("a choice", Choice::from_bits),
        effort in efforts(),
    ) {
        // The image is the top left of a larger one of other pixels: an
        // edge block must be fitted to the image's own.
        let image = Image::made(width, height, color, alpha, seed);
        let encoder = Encoder::new(Settings::new(effort));
        let choices = vec![choice; image.blocks()];
        let mut blocks = vec![0u8; 16 * image.blocks()];
        let report = encoder
            .job(image.pixels(), &mut blocks).choices(&choices).encode()
            .expect("sizes that agree");
        let (w, h) = (width as usize, height as usize);
        for fill in fill {
            let stride = 4 * (w + 4) + over;
            let mut wide = vec![fill; stride * (h + 4)];
            for y in 0..h {
                wide[y * stride..][..4 * w].copy_from_slice(&image.rgba[4 * w * y..][..4 * w]);
            }
            let pixels = Pixels::rgba8(&wide, width, height, stride);
            let mut again = vec![0u8; blocks.len()];
            prop_assert_eq!(encoder.job(pixels, &mut again).choices(&choices).encode(), Ok(report));
            prop_assert_eq!(&again, &blocks);
        }
        // The last row need not run on to a whole stride.
        let stride = 4 * w + over;
        let mut short = vec![0u8; stride * (h - 1) + 4 * w];
        for y in 0..h {
            short[y * stride..][..4 * w].copy_from_slice(&image.rgba[4 * w * y..][..4 * w]);
        }
        let pixels = Pixels::rgba8(&short, width, height, stride);
        let mut again = vec![0u8; blocks.len()];
        prop_assert_eq!(encoder.job(pixels, &mut again).choices(&choices).encode(), Ok(report));
        prop_assert_eq!(&again, &blocks);

        // And the error is of the image's own pixels, whatever the mode.
        let decoded = decode(&blocks, width, height);
        prop_assert_eq!(report.error(), errors(&image, &decoded, [1; 4]).iter().sum::<u64>());
        prop_assert_eq!(report.pixels(), u64::from(width * height));

        // An encode of its own, too, where it is quick.
        if effort != Effort::Reference {
            let report = encoder.encode(image.pixels(), &mut blocks).expect("sizes that agree");
            let stride = 4 * w + over;
            let mut wide = vec![fill[0]; stride * (h + 4)];
            for y in 0..h {
                wide[y * stride..][..4 * w].copy_from_slice(&image.rgba[4 * w * y..][..4 * w]);
            }
            let pixels = Pixels::rgba8(&wide, width, height, stride);
            let mut again = vec![0u8; blocks.len()];
            prop_assert_eq!(encoder.encode(pixels, &mut again), Ok(report));
            prop_assert_eq!(&again, &blocks);
        }
    }

    #[test]
    fn a_metric_of_weights_counts_each_channel_by_its_weight(
        (color, alpha) in (0..4u8, 0..6u8),
        seed in any::<u64>(),
        weights in prop_oneof![
            any::<[u16; 4]>(),
            prop::array::uniform4(0..3u16),
        ],
        choice in (0..512u16).prop_filter_map("a choice", Choice::from_bits),
        effort in efforts(),
    ) {
        let image = Image::made(4, 4, color, alpha, seed);
        weights_count_each_channel(&image, weights, choice, effort)?;
    }
}

/// `weights` count each channel of the block `image` by its weight, told
/// `choice` at `effort`, and in an encode of the effort's own where it is
/// quick.
fn weights_count_each_channel(
    image: &Image,
    weights: [u16; 4],
    choice: Choice,
    effort: Effort,
) -> Result<(), TestCaseError> {
    let settings = Settings::new(effort).with_metric(Metric::Weights(weights));
    let encoder = Encoder::new(settings);
    prop_assert_eq!(encoder.settings(), settings);
    let mut bytes = [0u8; 16];
    let encoded = encoder
        .job(image.pixels(), &mut bytes)
        .choices(&[choice])
        .encode();
    if weights == [0; 4] {
        prop_assert!(
            matches!(encoded, Err(Error::Weights { .. })),
            "{:?}",
            encoded
        );
        return Ok(());
    }
    let report = encoded.expect("sizes that agree");
    let decoded = decode(&bytes, 4, 4);
    let weighted = errors(image, &decoded, weights.map(u64::from));
    prop_assert_eq!(report.error(), weighted[0]);
    prop_assert_eq!(report.worst(), weighted[0]);
    let block = Block::parse(&bytes).expect("a block");
    prop_assert_eq!(block.pack(), Ok(bytes));
    prop_assert_eq!(Choice::of(&block), Some(choice));
    // An opaque block stays opaque wherever alpha counts, and is never far
    // from it where alpha does not.
    if image.opaque(0) {
        let least = if weights[3] != 0 || choice.mode().alpha_bits() == 0 {
            255
        } else {
            247
        };
        prop_assert!(
            decoded
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] >= least)
        );
    }
    // Weights of one are the uniform metric.
    if weights == [1; 4] {
        let mut uniform = [0u8; 16];
        Encoder::new(Settings::new(effort))
            .job(image.pixels(), &mut uniform)
            .choices(&[choice])
            .encode()
            .expect("sizes that agree");
        prop_assert_eq!(uniform, bytes);
    }
    // An encode of its own counts by the weights too, where it is quick,
    // and keeps an opaque block opaque where alpha counts.
    if effort != Effort::Reference {
        let report = encoder
            .encode(image.pixels(), &mut bytes)
            .expect("sizes that agree");
        let decoded = decode(&bytes, 4, 4);
        let weighted = errors(image, &decoded, weights.map(u64::from));
        prop_assert_eq!(report.error(), weighted[0]);
        if image.opaque(0) && weights[3] != 0 {
            prop_assert!(
                decoded
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| pixel[3] == 255)
            );
        }
    }
    Ok(())
}

/// Blocks whose weighed encodes once broke a promise, as proptest shrank
/// them, each with the weights, the choice and the effort it broke it at.
#[test]
fn weights_count_each_channel_where_they_once_did_not() -> Result<(), TestCaseError> {
    let choice = |mode, partition| {
        Choice::new(Mode::new(mode).expect("a mode"), partition, 0, false).expect("a choice")
    };
    weights_count_each_channel(
        &Image::made(4, 4, 0, 0, 0),
        [0; 4],
        choice(7, 10),
        Effort::Fast,
    )?;
    weights_count_each_channel(
        &Image::made(4, 4, 0, 0, 939_843_854_472_649_758),
        [35063, 55614, 21960, 0],
        choice(0, 0),
        Effort::Fastest,
    )
}

/// The PSNR is the four channels', each counted by its weight, against what
/// the blocks decode to; reports of bands add up to the whole image's; and an
/// exact image's is infinite.
#[test]
fn the_psnr_is_of_the_channels_as_they_are_weighed() {
    let image = Image::made(32, 24, 1, 1, 77);
    let mut blocks = [0u8; 8 * 6 * 16];
    for effort in [Effort::Fastest, Effort::Default] {
        for weights in [[1u16; 4], [1, 1, 1, 0], [2, 2, 2, 2], [299, 587, 114, 1000]] {
            let settings = Settings::new(effort).with_metric(Metric::Weights(weights));
            let encoder = Encoder::new(settings);
            let report = encoder.encode(image.pixels(), &mut blocks).expect("sizes");
            let weights = weights.map(u64::from);
            let error: u64 = errors(&image, &decode(&blocks, 32, 24), weights)
                .iter()
                .sum();
            let weight = 32 * 24 * weights.iter().sum::<u64>();
            let psnr = 10.0 * (255.0 * 255.0 * weight as f64 / error as f64).log10();
            assert!(
                (report.psnr() - psnr).abs() < 1e-9,
                "{} dB, not {psnr}",
                report.psnr()
            );
        }
        // The perceptual metric is on the same scale as the uniform one.
        let [uniform, perceptual] = [Metric::Uniform, Metric::Perceptual].map(|metric| {
            let encoder = Encoder::new(Settings::new(effort).with_metric(metric));
            encoder
                .encode(image.pixels(), &mut blocks)
                .expect("sizes")
                .psnr()
        });
        assert!(
            (uniform - perceptual).abs() < 3.0,
            "{uniform} and {perceptual} dB"
        );
    }
    let flat = [90u8, 160, 220, 255].repeat(8 * 8);
    let encoder = Encoder::new(Settings::new(Effort::Fastest));
    let exact = encoder.encode(Pixels::rgba8(&flat, 8, 8, 32), &mut blocks[..64]);
    assert_eq!(exact.map(|report| report.psnr()), Ok(f64::INFINITY));
    assert_eq!(Report::default().psnr(), f64::INFINITY);
}

#[test]
fn weights_of_one_are_the_uniform_metric_and_weights_of_none_are_refused() {
    for effort in EFFORTS {
        weights_of_one_are_uniform_and_of_none_are_refused(effort);
    }
}

fn weights_of_one_are_uniform_and_of_none_are_refused(effort: Effort) {
    let image = Image::made(8, 4, 2, 2, 5);
    let mut uniform = [0u8; 32];
    let report = Encoder::new(Settings::new(effort)).encode(image.pixels(), &mut uniform);
    let ones = Encoder::new(Settings::new(effort).with_metric(Metric::Weights([1; 4])));
    let mut weighted = [0u8; 32];
    assert_eq!(ones.encode(image.pixels(), &mut weighted), report);
    assert_eq!(weighted, uniform);

    let none = Encoder::new(Settings::new(effort).with_metric(Metric::Weights([0; 4])));
    let before = weighted;
    let refused = none.encode(image.pixels(), &mut weighted);
    assert!(
        matches!(
            refused,
            Err(Error::Weights {
                format: Format::Bc7,
                ..
            })
        ),
        "{refused:?}"
    );
    assert_eq!(weighted, before);
    // Whatever the image's size, none at all too.
    let refused = none.encode(Pixels::rgba8(&[], 0, 0, 0), &mut []);
    assert!(matches!(refused, Err(Error::Weights { .. })), "{refused:?}");

    // Alpha alone: the colours cost nothing, so the alpha is fitted as
    // well as a block can fit it.
    let alpha = Encoder::new(Settings::new(effort).with_metric(Metric::Weights([0, 0, 0, 1])));
    let weighed = alpha
        .encode(image.pixels(), &mut weighted)
        .expect("sizes that agree");
    check(&image, &weighted, &weighed, [0, 0, 0, 1]);
    if effort == Effort::Reference {
        let uniform_alpha: u64 = errors(&image, &decode(&uniform, 8, 4), [0, 0, 0, 1])
            .iter()
            .sum();
        assert!(weighed.error() <= uniform_alpha);
    }
}

/// Weights all alike are the uniform metric whatever they are: the same
/// blocks, of the same modes, the same blocks over a threshold, and the
/// error and the worst block's the uniform metric's times the weight. Each
/// effort, the quick ones at every level the machine has and with blocks
/// over the threshold encoded again.
#[test]
fn weights_all_alike_encode_as_the_uniform_metric_whatever_they_are() {
    let mixed = mixed_images();
    let small = [Image::made(8, 4, 2, 2, 5)];
    for effort in EFFORTS {
        let images: &[Image] = if effort == Effort::Reference {
            &small
        } else {
            &mixed[..2]
        };
        let again = (effort == Effort::Fastest).then_some(Effort::Default);
        for image in images {
            let settings = |metric| {
                let settings = Settings::new(effort).with_metric(metric).with_threshold(8);
                match again {
                    Some(again) => settings.with_escalation(again),
                    None => settings,
                }
            };
            let mut uniform = vec![0u8; 16 * image.blocks()];
            let expected = Encoder::new(settings(Metric::Uniform))
                .encode(image.pixels(), &mut uniform)
                .expect("sizes that agree");
            let levels: Vec<_> = if effort == Effort::Reference {
                vec![None]
            } else {
                Level::available().map(Some).collect()
            };
            for k in [2u16, 3, 7, 64, 255, 1000, 65_535] {
                let settings = settings(Metric::Weights([k; 4]));
                for &level in &levels {
                    let encoder = match level {
                        Some(level) => Encoder::at(settings, level).expect("a level it has"),
                        None => Encoder::new(settings),
                    };
                    let mut blocks = vec![0u8; uniform.len()];
                    let report = encoder
                        .encode(image.pixels(), &mut blocks)
                        .expect("sizes that agree");
                    let k = u64::from(k);
                    let at = format!("{effort:?} at {level:?}, weights of {k}");
                    assert!(blocks == uniform, "{at}");
                    assert_eq!(report.error(), k * expected.error(), "{at}");
                    assert_eq!(report.worst(), k * expected.worst(), "{at}");
                    assert_eq!(report.over(), expected.over(), "{at}");
                    for mode in Mode::ALL {
                        assert_eq!(report.blocks_of(mode), expected.blocks_of(mode), "{at}");
                    }
                }
            }
        }
    }
}

/// An alpha that doesn't count costs an opaque image nothing: a block is
/// tried in every mode it is under the uniform metric, those that store no
/// alpha among them, and its colours come as near or nearer. Of a few kinds of
/// image, at every quick effort and level.
#[test]
fn alpha_of_no_weight_costs_an_opaque_image_nothing() {
    let (width, height) = (64u32, 64u32);
    let image = |color: fn(i32, i32) -> [i32; 3]| -> Vec<u8> {
        let at = |i: u32| color((i % width) as i32, (i / width) as i32);
        (0..width * height).flat_map(at).map(|v| v as u8).collect()
    };
    let kinds = [
        // Two ramps of colours far apart in every block.
        image(|x, y| {
            let t = 16 * (y % 4) + 5 * (x % 2);
            if x % 4 < 2 {
                [220, 40 + 2 * t, 30]
            } else {
                [20, 60 + 2 * t, 230 - t]
            }
        }),
        // A smooth gradient, whose channels run apart.
        image(|x, y| [4 * x, 4 * y, 255 - 2 * x - y]),
        // Flat cells, each edge in the middle of a block.
        image(|x, y| match ((x + 2) / 8 + (y + 1) / 8) % 3 {
            0 => [200, 90, 30],
            1 => [40, 160, 70],
            _ => [30, 60, 190],
        }),
    ];
    for (kind, rgb) in kinds.iter().enumerate() {
        let pixels = Pixels::packed(rgb, width, height, PixelFormat::Rgb8);
        for effort in QUICK {
            let error = |encoder: Encoder| {
                let mut blocks = vec![0u8; 16 * 256];
                let report = encoder.encode(pixels, &mut blocks);
                report.expect("sizes that agree").error()
            };
            let settings = Settings::new(effort);
            let uniform = error(Encoder::new(settings));
            let apart = settings.with_metric(Metric::Weights([1, 1, 1, 0]));
            let levels = Level::available().filter_map(|level| Encoder::at(apart, level));
            for encoder in levels.chain([Encoder::new(apart)]) {
                let apart = error(encoder);
                assert!(
                    apart <= uniform + uniform / 50,
                    "image {kind}, {encoder:?}: {apart} against {uniform}"
                );
            }
        }
    }
}

/// Where alpha has no weight it isn't looked at: an image makes the blocks
/// and report that its colours make with no alpha at all, whatever its own
/// is. At every effort, under weights the vector code takes and those it
/// leaves to the code of a block at a time, with and without the settings
/// that look at blocks again.
#[test]
fn alpha_of_no_weight_is_not_looked_at() {
    // No block of one colour, which would keep its alpha: every one has two
    // pixels at least, one clear and one not.
    let blended = |mut image: Image| {
        let mut random = Random(41);
        let width = image.width as usize;
        for (n, pixel) in image.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let clear = (n % width + n / width).is_multiple_of(2);
            pixel[3] = if clear { 0 } else { random.next() as u8 | 1 };
        }
        image
    };
    let large = [
        (38, 23, 0, 1),
        (70, 22, 2, 2),
        (43, 38, 1, 3),
        (30, 46, 3, 4),
    ];
    let large = large.map(|(w, h, color, seed)| blended(Image::made(w, h, color, 0, seed)));
    let small = [(6, 7, 0, 5), (7, 3, 2, 6)];
    let small = small.map(|(w, h, color, seed)| blended(Image::made(w, h, color, 0, seed)));
    let settings: &[fn(Settings) -> Settings] = &[
        |s| s,
        |s| s.with_exact_extremes(true),
        |s| s.with_threshold(4).with_escalation(Effort::Default),
        #[cfg(feature = "unstable-rdo")]
        |s| s.with_threshold(9).with_rdo(Rdo::Standard),
    ];
    for effort in QUICK.into_iter().chain([Effort::Reference]) {
        let images = if effort == Effort::Reference {
            &small[..]
        } else {
            &large[..]
        };
        for image in images {
            let rgb: Vec<u8> = image
                .rgba
                .chunks(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            let (width, height) = (image.width, image.height);
            let rgb = Pixels::rgb8(&rgb, width, height, 3 * width as usize);
            for weights in [
                [1, 1, 1, 0],
                [1, 1, 0, 0],
                [3, 5, 1, 0],
                [0, 1, 1, 0],
                [299, 587, 114, 0],
            ] {
                for with in settings {
                    let settings = with(Settings::new(effort));
                    let settings = settings.with_metric(Metric::Weights(weights));
                    let mut expected = vec![0u8; 16 * image.blocks()];
                    let report = Encoder::new(settings).encode(rgb, &mut expected);
                    let levels = Level::available().filter_map(|l| Encoder::at(settings, l));
                    for encoder in levels.chain([Encoder::new(settings)]) {
                        let mut blocks = vec![0u8; expected.len()];
                        assert_eq!(encoder.encode(image.pixels(), &mut blocks), report);
                        assert!(blocks == expected, "{encoder:?}, {width} by {height}");
                    }
                }
            }
        }
    }
}

/// Each effort's weights under the perceptual metric for an opaque block,
/// in 32nds of the uniform metric's unit; any other block counts 32 in
/// every channel.
fn perceptual(effort: Effort) -> [u64; 4] {
    match effort {
        Effort::Faster => [24, 51, 21, 32],
        Effort::Fast => [30, 37, 29, 32],
        _ => [21, 58, 17, 32],
    }
}

/// Under the perceptual metric an opaque block is counted by its effort's
/// own weights and any other block every channel alike, 32 each: the error
/// reported is each block's as it decodes, by the weights of its kind, and
/// the reference effort's weights are the default effort's. A block with
/// alpha is encoded as under the uniform metric, so an image whose every
/// block has some is the uniform metric's blocks, at 32 times the error.
/// The quick efforts make the same blocks and report at every level the
/// machine has.
#[test]
fn perceptual_weighs_opaque_blocks_by_the_effort_and_others_alike() {
    let alpha = Image::made(37, 29, 0, 0, 7);
    assert!((0..alpha.blocks()).all(|n| !alpha.opaque(n)));
    for effort in EFFORTS {
        let mut images = if effort == Effort::Reference {
            vec![Image::made(8, 4, 2, 2, 5), Image::made(8, 4, 0, 4, 6)]
        } else {
            mixed_images().to_vec()
        };
        if effort != Effort::Reference {
            images.push(alpha.clone());
        }
        for image in &images {
            let settings = Settings::new(effort).with_metric(Metric::Perceptual);
            let mut blocks = vec![0u8; 16 * image.blocks()];
            let report = Encoder::new(settings)
                .encode(image.pixels(), &mut blocks)
                .expect("sizes that agree");
            let decoded = decode(&blocks, image.width, image.height);
            let (opaque, other) = (
                errors(image, &decoded, perceptual(effort)),
                errors(image, &decoded, [32; 4]),
            );
            let each: Vec<u64> = (0..image.blocks())
                .map(|n| if image.opaque(n) { opaque[n] } else { other[n] })
                .collect();
            assert_eq!(report.error(), each.iter().sum::<u64>(), "{effort:?}");
            assert_eq!(report.worst(), each.iter().copied().max().unwrap_or(0));
            if effort != Effort::Reference {
                for level in Level::available() {
                    let encoder = Encoder::at(settings, level).expect("a level it has");
                    let mut at = vec![0u8; blocks.len()];
                    let again = encoder
                        .encode(image.pixels(), &mut at)
                        .expect("sizes that agree");
                    assert!(at == blocks && again == report, "{effort:?} at {level:?}");
                }
            }
            if (0..image.blocks()).all(|n| !image.opaque(n)) {
                let mut uniform = vec![0u8; blocks.len()];
                let expected = Encoder::new(Settings::new(effort))
                    .encode(image.pixels(), &mut uniform)
                    .expect("sizes that agree");
                assert!(uniform == blocks, "{effort:?}");
                assert_eq!(report.error(), 32 * expected.error(), "{effort:?}");
            }
            // Blocks over a threshold encoded again by the default effort,
            // and still counted by the effort's own weights.
            if effort == Effort::Fastest {
                let again = settings.with_threshold(8).with_escalation(Effort::Default);
                let report = Encoder::new(again)
                    .encode(image.pixels(), &mut blocks)
                    .expect("sizes that agree");
                let decoded = decode(&blocks, image.width, image.height);
                let (opaque, other) = (
                    errors(image, &decoded, perceptual(effort)),
                    errors(image, &decoded, [32; 4]),
                );
                let each =
                    (0..image.blocks()).map(|n| if image.opaque(n) { opaque[n] } else { other[n] });
                assert_eq!(report.error(), each.sum::<u64>(), "encoded again");
            }
        }
    }
}

/// Made-up images for the tests of every level and every machine: noise,
/// edges, ramps and flat colour, with alpha of every kind, and blocks past
/// the edges.
fn mixed_images() -> [Image; 4] {
    [
        Image::made(37, 29, 0, 0, 1),
        Image::made(70, 21, 2, 5, 2),
        Image::made(43, 37, 1, 4, 3),
        Image::made(29, 45, 3, 2, 4),
    ]
}

/// FNV-1a of `bytes`.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3)
    })
}

/// An encoder runs at the level it is pinned to, and unpinned at the
/// machine's best, as a decoder does: none of `Level`'s where the machine
/// has none, as for an x86-64 build without `std`, which runs its target's
/// SSE2.
#[test]
fn an_encoder_runs_at_its_level_or_the_machines_best() {
    let available: Vec<Level> = Level::available().collect();
    // Each better than those after it on its architecture.
    let all = [
        Level::Avx512,
        Level::Avx2,
        Level::Sse4_2,
        Level::Neon,
        Level::WasmSimd128,
    ];
    let rank = |level| all.iter().position(|&l| l == level);
    // Whether the build's target enables one of x86's levels, which has no
    // code below it.
    let x86_target_level = cfg!(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse4.2"
    ));
    for effort in EFFORTS {
        let settings = Settings::new(effort);
        let unpinned = Encoder::new(settings).level();
        assert_eq!(unpinned, Decoder::new().level(), "{effort:?}");
        assert_eq!(unpinned, available.first().copied(), "{effort:?}");
        // Without `std` the crate can't ask the processor, and the default
        // target has none of x86's levels.
        if cfg!(all(
            not(feature = "std"),
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "sse4.2")
        )) {
            assert_eq!(unpinned, None, "{effort:?}");
        }
        for level in all {
            let encoder = Encoder::at(settings, level);
            assert_eq!(
                encoder.is_some(),
                available.contains(&level),
                "{effort:?} at {level:?}"
            );
            let Some(encoder) = encoder else { continue };
            let runs = encoder.level();
            assert_eq!(
                runs,
                Decoder::at(level).and_then(|decoder| decoder.level()),
                "{effort:?} at {level:?}"
            );
            let runs = runs.expect("an encoder pinned to a level has one");
            if x86_target_level {
                // Pinned below the target's level, it runs the target's.
                assert!(
                    available.contains(&runs) && rank(runs) <= rank(level),
                    "{effort:?} at {level:?} runs {runs:?}"
                );
            } else {
                assert_eq!(runs, level, "{effort:?}");
            }
        }
    }
}

/// Each quick effort makes the same blocks and report at every level the
/// machine has, held to it, as at its best.
#[test]
fn every_level_makes_the_same_blocks() {
    for image in mixed_images() {
        for effort in QUICK {
            for metric in [Metric::Uniform, Metric::Weights([3, 5, 1, 2])] {
                let settings = Settings::new(effort).with_metric(metric);
                let mut expected = vec![0u8; 16 * image.blocks()];
                let report = Encoder::new(settings)
                    .encode(image.pixels(), &mut expected)
                    .expect("sizes that agree");
                for level in Level::available() {
                    let encoder = Encoder::at(settings, level).expect("a level the machine has");
                    let mut blocks = vec![0u8; expected.len()];
                    let at = encoder
                        .encode(image.pixels(), &mut blocks)
                        .expect("sizes that agree");
                    assert!(
                        blocks == expected && at == report,
                        "{effort:?} at {level:?}"
                    );
                }
            }
        }
    }
}

/// Bands of four rows encoded one after another in one scratch make the
/// blocks and reports each band encoded alone makes, whatever the scratch
/// held before: each quick effort and metric at every level the machine
/// has, the scratch kept from image to image and setting to setting.
#[test]
fn a_scratch_changes_no_block() {
    const NEW: Scratch = Scratch::new();
    let mut scratch = Box::new(NEW);
    for image in mixed_images() {
        let (w, h) = (image.width as usize, image.height);
        let across = 16 * image.across();
        for effort in QUICK {
            for metric in [Metric::Uniform, Metric::Weights([3, 5, 1, 2])] {
                let settings = Settings::new(effort).with_metric(metric);
                for level in Level::available() {
                    let encoder = Encoder::at(settings, level).expect("a level the machine has");
                    for top in (0..h).step_by(4) {
                        let rows = 4.min(h - top);
                        let band = Pixels::rgba8(
                            &image.rgba[top as usize * 4 * w..],
                            image.width,
                            rows,
                            4 * w,
                        );
                        let (mut alone, mut kept) = (vec![0u8; across], vec![1u8; across]);
                        let report = encoder.encode(band, &mut alone).expect("sizes that agree");
                        let with = encoder
                            .job(band, &mut kept)
                            .scratch(&mut scratch)
                            .encode()
                            .expect("sizes that agree");
                        assert!(
                            kept == alone && with == report,
                            "{effort:?} at {level:?}, the band from row {top}"
                        );
                    }
                }
            }
        }
    }
}

/// An encode with a scratch from `Scratch::boxed` makes the blocks and
/// report an encode without one makes: each quick effort, plain and with
/// an escalation and RDO (where the build has it), the scratch kept from
/// encode to encode.
#[cfg(feature = "std")]
#[test]
fn a_boxed_scratch_changes_no_block() {
    let mut scratch = Scratch::boxed();
    for image in mixed_images() {
        for effort in QUICK {
            let plain = Settings::new(effort);
            let more = standard_rdo(plain.with_threshold(6).with_escalation(Effort::Default));
            for settings in [plain, more] {
                let encoder = Encoder::new(settings);
                let mut alone = vec![0u8; 16 * image.blocks()];
                let mut kept = vec![1u8; alone.len()];
                let report = encoder
                    .encode(image.pixels(), &mut alone)
                    .expect("sizes that agree");
                let with = encoder
                    .job(image.pixels(), &mut kept)
                    .scratch(&mut scratch)
                    .encode()
                    .expect("sizes that agree");
                assert!(kept == alone && with == report, "{settings:?}");
            }
        }
    }
}

/// Pixels of three bytes make the blocks and report the same pixels of
/// four, alpha 255, make: each quick effort, at every level the machine
/// has, with rows packed so that the image's last row ends inside a
/// vector's read, and with bytes between the rows.
#[test]
fn rgb_pixels_encode_as_opaque_rgba_ones() {
    for image in mixed_images() {
        let (w, h) = (image.width as usize, image.height as usize);
        let opaque: Vec<u8> = image
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b, 255])
            .collect();
        let rgba = Pixels::rgba8(&opaque, image.width, image.height, 4 * w);
        for over in [0, 5] {
            let stride = 3 * w + over;
            let mut rgb = vec![0x5Au8; stride * (h - 1) + 3 * w];
            for (y, pixel) in opaque.as_chunks::<4>().0.chunks(w).enumerate() {
                for (x, &[r, g, b, _]) in pixel.iter().enumerate() {
                    rgb[y * stride + 3 * x..][..3].copy_from_slice(&[r, g, b]);
                }
            }
            let pixels = Pixels::rgb8(&rgb, image.width, image.height, stride);
            for effort in QUICK {
                let settings = Settings::new(effort);
                let mut expected = vec![0u8; 16 * image.blocks()];
                let report = Encoder::new(settings)
                    .encode(rgba, &mut expected)
                    .expect("sizes that agree");
                for level in Level::available() {
                    let encoder = Encoder::at(settings, level).expect("a level the machine has");
                    let mut blocks = vec![0u8; expected.len()];
                    let at = encoder
                        .encode(pixels, &mut blocks)
                        .expect("sizes that agree");
                    assert!(
                        blocks == expected && at == report,
                        "{effort:?} at {level:?}, {over} bytes between rows"
                    );
                }
            }
        }
    }
}

/// The blocks of `image` that decode further than `threshold` from its
/// pixels in a channel of non-zero weight, and its pixels' alpha by
/// class, counted from a decode of `blocks`.
fn counted(image: &Image, blocks: &[u8], weights: [u16; 4], threshold: u8) -> (u64, [u64; 3]) {
    let decoded = decode(blocks, image.width, image.height);
    let (mut over, mut alpha) = (0, [0u64; 3]);
    for n in 0..image.blocks() {
        let mut off = false;
        for (_, at) in image.block(n) {
            let (src, got) = (&image.rgba[at..at + 4], &decoded[at..at + 4]);
            off |= (0..4).any(|c| weights[c] != 0 && src[c].abs_diff(got[c]) > threshold);
            alpha[match src[3] {
                0 => 0,
                255 => 1,
                _ => 2,
            }] += 1;
        }
        over += u64::from(off);
    }
    (over, alpha)
}

/// The checks count what a decode of the blocks shows, and change no
/// block: each quick effort and the reference, under a metric that
/// leaves alpha out too, on images wider than a run of decoded blocks.
#[test]
fn checks_count_what_the_blocks_decode_to_and_change_nothing() {
    let mut images = mixed_images().to_vec();
    images.push(Image::made(150, 9, 2, 5, 9));
    for image in &images {
        for effort in QUICK {
            for weights in [[1u16; 4], [3, 5, 1, 0]] {
                let settings = Settings::new(effort).with_metric(Metric::Weights(weights));
                let mut plain = vec![0u8; 16 * image.blocks()];
                let report = Encoder::new(settings)
                    .encode(image.pixels(), &mut plain)
                    .expect("sizes that agree");
                assert_eq!((report.over(), report.alpha()), (None, None));
                for threshold in [0, 8, 16] {
                    let checked = settings.with_threshold(threshold).with_alpha_counts(true);
                    let mut blocks = vec![0u8; plain.len()];
                    let with = Encoder::new(checked)
                        .encode(image.pixels(), &mut blocks)
                        .expect("sizes that agree");
                    assert!(blocks == plain, "{effort:?}: the same blocks");
                    assert_eq!(
                        (with.error(), with.worst(), with.blocks()),
                        (report.error(), report.worst(), report.blocks())
                    );
                    let (over, alpha) = counted(image, &blocks, weights, threshold);
                    assert_eq!(
                        (with.over(), input::alpha_of(&with)),
                        (Some(over), Some(alpha)),
                        "{effort:?}, weights {weights:?}, over {threshold}"
                    );
                    for level in Level::available() {
                        let encoder = Encoder::at(checked, level).expect("a level the machine has");
                        let at = encoder
                            .encode(image.pixels(), &mut blocks)
                            .expect("sizes that agree");
                        assert_eq!(at, with, "{effort:?} at {level:?}");
                    }
                }
            }
        }
    }
}

/// A count of reports merged is known where every block in them was
/// counted: their sum where each counted it or has no blocks, and none
/// where one has blocks it did not count. The default report is that of
/// no blocks, which merging leaves out.
#[test]
fn merged_reports_count_what_every_block_was_counted_for() {
    let image = Image::made(64, 64, 2, 4, 11);
    let plain = Settings::new(Effort::Fast);
    let asked = standard_rdo(plain.with_threshold(0).with_alpha_counts(true));
    let (_, counted) = encoded(&image, asked);
    let (_, uncounted) = encoded(&image, plain);
    assert!(counted.over().is_some_and(|n| n > 0));
    #[cfg(feature = "unstable-rdo")]
    assert!(counted.rewritten().is_some_and(|n| n > 0));
    let counts = |report: &Report| (report.over(), input::alpha_of(report), rewritten(report));
    let mut merged = Report::default();
    assert_eq!(counts(&merged), (None, None, None));
    merged.merge(&counted);
    assert_eq!(merged, counted);
    merged.merge(&counted);
    let twice = |n: u64| 2 * n;
    assert_eq!(
        counts(&merged),
        (
            counted.over().map(twice),
            input::alpha_of(&counted).map(|alpha| alpha.map(twice)),
            rewritten(&counted).map(twice)
        )
    );
    // An image of no pixels has no blocks to leave uncounted.
    let empty = Pixels::rgba8(&[], 0, 0, 0);
    let nothing = Encoder::new(plain)
        .encode(empty, &mut [])
        .expect("no blocks");
    let before = counts(&merged);
    merged.merge(&nothing);
    assert_eq!(counts(&merged), before);
    // Blocks not counted leave the sum unknown, merged either way.
    merged.merge(&uncounted);
    assert_eq!(counts(&merged), (None, None, None));
    let mut merged = uncounted;
    merged.merge(&counted);
    assert_eq!(counts(&merged), (None, None, None));
    assert_eq!(merged.error(), counted.error() + uncounted.error());
}

/// Pixels of three bytes count every pixel at alpha 255, and reports of
/// bands add their counts up.
#[test]
fn rgb_pixels_are_all_opaque_and_bands_add_their_counts() {
    let image = Image::made(37, 29, 0, 0, 1);
    let rgb: Vec<u8> = image
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, _]| [r, g, b])
        .collect();
    let settings = Settings::new(Effort::Fast)
        .with_threshold(16)
        .with_alpha_counts(true);
    let encoder = Encoder::new(settings);
    let mut blocks = vec![0u8; 16 * image.blocks()];
    let whole = encoder
        .encode(Pixels::rgb8(&rgb, 37, 29, 3 * 37), &mut blocks)
        .expect("sizes that agree");
    assert_eq!(input::alpha_of(&whole), Some([0, 37 * 29, 0]));
    let mut merged = Report::default();
    for top in (0..29u32).step_by(8) {
        let rows = 8.min(29 - top);
        let band = Pixels::rgb8(&rgb[top as usize * 3 * 37..], 37, rows, 3 * 37);
        let mut part = vec![0u8; 16 * 10 * rows.div_ceil(4) as usize];
        merged.merge(&encoder.encode(band, &mut part).expect("sizes that agree"));
    }
    assert_eq!(
        (merged.over(), merged.alpha()),
        (whole.over(), whole.alpha())
    );
}

/// Whether each block of `image` decodes, as `decoded`, further than
/// `threshold` from its pixels in a channel of non-zero weight, the colour
/// of pixels whose alpha is 0 left out where `clear` is set.
fn over_each(
    image: &Image,
    decoded: &[u8],
    weights: [u16; 4],
    threshold: u8,
    clear: bool,
) -> Vec<bool> {
    (0..image.blocks())
        .map(|n| {
            image.block(n).iter().any(|&(_, at)| {
                let hidden = clear && image.rgba[at + 3] == 0;
                (0..4).any(|c| {
                    weights[c] != 0
                        && image.rgba[at + c].abs_diff(decoded[at + c]) > threshold
                        && !(hidden && c < 3)
                })
            })
        })
        .collect()
}

/// Encoding the blocks over the threshold again changes only those, keeps
/// no new block that is neither within the threshold nor of less error, and
/// leaves a report of the blocks kept that holds as any encode's does, with
/// those still over counted: lean and quick efforts encoded again with
/// higher ones, under a metric that leaves alpha out too, with the colour of
/// clear pixels counted and not, on images cut at their edges and with more
/// blocks over than are encoded again at a time, the same at every level the
/// machine has and in a scratch.
///
/// A block the other effort codes within the threshold is kept as that
/// effort codes it. Another choice is kept only where it is within the
/// threshold and the effort's own isn't, and on some blocks it is, some of
/// them of more error than the block before.
///
/// Without a threshold, or told its choices, an encode encodes nothing
/// again, and leaving out clear pixels' colour changes no block but those it
/// encodes again.
#[test]
fn blocks_over_the_threshold_are_encoded_again_and_kept_where_better() {
    const NEW: Scratch = Scratch::new();
    let mut scratch = Box::new(NEW);
    let mut images = mixed_images().to_vec();
    images.push(Image::made(1030, 4, 0, 0, 7));
    // Smoother blocks, which some choices code within a low threshold.
    images.push(varied(38, 23, |n| [0, 1, 0, 0, 2, 0, 3, 4, 0][n % 9]));
    let (mut kept, mut brought, mut dearer) = (0, 0, 0);
    for image in &images {
        for (effort, up) in [
            (Effort::Fastest, Effort::Default),
            (Effort::Faster, Effort::Default),
            (Effort::Fastest, Effort::Fast),
            (Effort::Fast, Effort::Default),
            (Effort::Default, Effort::Default),
        ] {
            for weights in [[1u16; 4], [3, 5, 1, 0]] {
                let wide = weights.map(u64::from);
                let settings = Settings::new(effort).with_metric(Metric::Weights(weights));
                let mut plain = vec![0u8; 16 * image.blocks()];
                Encoder::new(settings)
                    .encode(image.pixels(), &mut plain)
                    .expect("sizes that agree");
                let mut blocks = vec![0u8; plain.len()];
                let report = Encoder::new(settings.with_escalation(up))
                    .encode(image.pixels(), &mut blocks)
                    .expect("sizes that agree");
                assert!(blocks == plain && report.over().is_none(), "no threshold");
                let decoded = decode(&plain, image.width, image.height);
                let before = errors(image, &decoded, wide);
                // The other effort's own blocks, whole ones as it encodes
                // them again but for their choice.
                let mut own = vec![0u8; plain.len()];
                let metric = Metric::Weights(weights);
                Encoder::new(Settings::new(up).with_metric(metric))
                    .encode(image.pixels(), &mut own)
                    .expect("sizes that agree");
                let theirs = decode(&own, image.width, image.height);
                let across = (image.width as usize).div_ceil(4);
                let whole = |n: usize| {
                    4 * (n % across) + 4 <= image.width as usize
                        && 4 * (n / across) + 4 <= image.height as usize
                };
                for (threshold, clear) in [(0, false), (6, false), (16, false), (16, true)] {
                    let over = over_each(image, &decoded, weights, threshold, clear);
                    let own_over = over_each(image, &theirs, weights, threshold, clear);
                    let counted = settings
                        .with_threshold(threshold)
                        .with_clear_color_ignored(clear);
                    let mut alone = vec![0u8; plain.len()];
                    let report = Encoder::new(counted)
                        .encode(image.pixels(), &mut alone)
                        .expect("sizes that agree");
                    assert!(alone == plain, "counting changes no block");
                    assert_eq!(
                        report.over(),
                        Some(over.iter().filter(|&&o| o).count() as u64),
                        "{effort:?}, over {threshold}, clear {clear}"
                    );
                    let escalated = counted.with_escalation(up);
                    let report = Encoder::new(escalated)
                        .encode(image.pixels(), &mut blocks)
                        .expect("sizes that agree");
                    check(image, &blocks, &report, wide);
                    let decoded = decode(&blocks, image.width, image.height);
                    let after = errors(image, &decoded, wide);
                    let (a, b) = (plain.as_chunks::<16>().0, blocks.as_chunks::<16>().0);
                    let own = own.as_chunks::<16>().0;
                    let still = over_each(image, &decoded, weights, threshold, clear);
                    for n in 0..image.blocks() {
                        let at = format!("{effort:?} to {up:?}, over {threshold}, block {n}");
                        if a[n] == b[n] {
                            assert_eq!(after[n], before[n]);
                        } else {
                            assert!(over[n] && (!still[n] || after[n] < before[n]), "{at}");
                            kept += 1;
                            dearer += usize::from(after[n] >= before[n]);
                        }
                        if !over[n] || !whole(n) {
                            continue;
                        }
                        // What the other effort's own block settles.
                        if !own_over[n] {
                            assert!(b[n] == own[n], "{at}: its own is within");
                        } else if still[n] {
                            assert!(b[n] == own[n] || b[n] == a[n], "{at}: none within");
                        } else {
                            brought += 1;
                        }
                    }
                    assert_eq!(
                        report.over(),
                        Some(still.iter().filter(|&&o| o).count() as u64),
                        "{effort:?} to {up:?}, over {threshold}"
                    );
                    for level in Level::available() {
                        let encoder =
                            Encoder::at(escalated, level).expect("a level the machine has");
                        let mut at = vec![0u8; plain.len()];
                        let again = encoder
                            .encode(image.pixels(), &mut at)
                            .expect("sizes that agree");
                        assert!(at == blocks && again == report, "{effort:?} at {level:?}");
                    }
                    let mut within = vec![0u8; plain.len()];
                    let again = Encoder::new(escalated)
                        .job(image.pixels(), &mut within)
                        .scratch(&mut scratch)
                        .encode()
                        .expect("sizes that agree");
                    assert!(within == blocks && again == report, "in a scratch");
                    let told = choices(&plain);
                    let (mut obeyed, mut alone) = (vec![0u8; plain.len()], vec![0u8; plain.len()]);
                    Encoder::new(escalated)
                        .job(image.pixels(), &mut obeyed)
                        .choices(&told)
                        .encode()
                        .expect("sizes that agree");
                    Encoder::new(settings)
                        .job(image.pixels(), &mut alone)
                        .choices(&told)
                        .encode()
                        .expect("sizes that agree");
                    assert!(obeyed == alone, "choices obeyed");
                }
            }
        }
    }
    assert!(kept > 0, "some blocks are better encoded again");
    assert!(
        brought > 0 && dearer > 0,
        "some are brought within the threshold by another choice: {brought}, {dearer}"
    );
}

/// What the quick efforts make of [`mixed_images`], with the uniform
/// metric, as digests: the same on every machine and at every instruction
/// set, which the tests' runs on other architectures hold.
#[test]
fn every_machine_makes_the_same_blocks() {
    let mut digests = Vec::new();
    for effort in QUICK {
        let encoder = Encoder::new(Settings::new(effort));
        let mut all = Vec::new();
        for image in mixed_images() {
            let mut blocks = vec![0u8; 16 * image.blocks()];
            encoder
                .encode(image.pixels(), &mut blocks)
                .expect("sizes that agree");
            all.extend_from_slice(&blocks);
        }
        digests.push(digest(&all));
    }
    assert_eq!(
        digests,
        [
            0x9d00_9ed8_d6a8_671e,
            0x0de0_7699_4387_4ced,
            0xb659_42c8_e18f_1bc2,
            0x75b2_9838_8c8a_cf24
        ]
    );
}

/// A small image of a little of everything, `width` by `height`: a smooth
/// ramp with a little noise, whose blocks the pass for size takes from one
/// another, with blocks of other kinds set in it. `kind` gives block `n`
/// its kind:
///
/// 0. the ramp, opaque;
/// 1. the ramp, cut out: each pixel's alpha 0 or 255;
/// 2. the ramp under blended alpha, from 255 down;
/// 3. one colour, the ramp's at the block's first pixel, its alpha 255, 0
///    and in between by turns;
/// 4. noise, opaque;
/// 5. grey: the ramp's green in every colour, opaque;
/// 6. grey with a tint: the ramp's green, red 9 above it and blue 7 below,
///    opaque;
/// 7. one colour that varies, the ramp's red, the others each one odd
///    value, opaque;
/// 8. two colours, the ramp's at the block's first pixel and one far from
///    it, each pixel's alpha 0, 255 or any.
///
/// A block of kind 5, 6 or 7 is of one channel, which the encoder codes
/// by its rule for grey blocks.
fn varied(width: u32, height: u32, kind: impl Fn(usize) -> u8) -> Image {
    let mut image = smooth(width, height, 3);
    let mut random = Random((u64::from(width) << 32) | u64::from(height));
    let mut flat = 0;
    for n in 0..image.blocks() {
        let pixels = image.block(n);
        let first = pixels[0].1;
        let [r, g, b, _] = image.rgba[first..first + 4] else {
            unreachable!("four bytes a pixel")
        };
        let alpha = [255, 0, 96][flat % 3];
        flat += usize::from(kind(n) == 3);
        for (place, at) in pixels {
            let noise = random.next().to_le_bytes();
            let pixel = &mut image.rgba[at..at + 4];
            let green = pixel[1];
            match kind(n) {
                1 => pixel[3] = if noise[0].is_multiple_of(3) { 0 } else { 255 },
                2 => pixel[3] = 255 - 12 * place as u8,
                3 => pixel.copy_from_slice(&[r, g, b, alpha]),
                4 => pixel.copy_from_slice(&[noise[0], noise[1], noise[2], 255]),
                5 => pixel[..3].fill(green),
                6 => pixel[..3].copy_from_slice(&[green + 9, green, green - 7]),
                7 => pixel[1..3].copy_from_slice(&[101, 33]),
                8 => {
                    let [r, g, b] = if noise[0].is_multiple_of(2) {
                        [r, g, b]
                    } else {
                        [255 - r, g / 2, b ^ 0x5A]
                    };
                    let alpha = [0, 255, noise[1], noise[2]][usize::from(noise[3] % 4)];
                    pixel.copy_from_slice(&[r, g, b, alpha]);
                }
                _ => {}
            }
        }
    }
    image
}

/// The bytes of `report`, for a digest: the error, the worst block's, the
/// pixels and the blocks of each mode, then each count, a byte that says
/// whether it was made before its value.
fn report_bytes(report: &Report) -> Vec<u8> {
    let (error, worst, pixels, modes) = measured(report);
    let mut bytes: Vec<u8> = [error, worst, pixels]
        .into_iter()
        .chain(modes)
        .flat_map(u64::to_le_bytes)
        .collect();
    let alpha = report.alpha();
    for count in [
        report.over(),
        alpha.map(|alpha| alpha.clear()),
        alpha.map(|alpha| alpha.opaque()),
        alpha.map(|alpha| alpha.partial()),
        rewritten(report),
    ] {
        bytes.push(u8::from(count.is_some()));
        bytes.extend(count.unwrap_or(0).to_le_bytes());
    }
    bytes
}

/// How a case of [`every_machine_makes_the_same_bytes_under_every_setting`]
/// encodes its image.
#[derive(Clone, Copy, Debug)]
enum Call {
    /// [`Encoder::encode`].
    Encode,
    /// An encode told its choices (`Job::choices`), every 37th choice
    /// there is in turn, from the one numbered here: every mode, alpha or
    /// not.
    As(usize),
    /// Bands of a row of blocks, each below the last (`Job::below`), with
    /// a scratch.
    Below,
    /// An encode told the choices of the blocks the encoder makes itself.
    Own,
}

/// The blocks `encoder` writes of `image` as `call` says, and the bytes
/// of its report after them.
fn written(encoder: &Encoder, image: &Image, call: Call) -> Vec<u8> {
    let (mut blocks, report) = match call {
        Call::Encode => {
            let mut blocks = vec![0u8; 16 * image.blocks()];
            let report = encoder
                .encode(image.pixels(), &mut blocks)
                .expect("sizes that agree");
            (blocks, report)
        }
        Call::As(first) => {
            let all: Vec<Choice> = Choice::all().collect();
            let told: Vec<Choice> = (0..image.blocks())
                .map(|k| all[(first + 37 * k) % all.len()])
                .collect();
            let mut blocks = vec![0u8; 16 * image.blocks()];
            let report = encoder
                .job(image.pixels(), &mut blocks)
                .choices(&told)
                .encode()
                .expect("sizes that agree");
            (blocks, report)
        }
        Call::Below => banded(image, encoder, 1),
        Call::Own => {
            let mut own = vec![0u8; 16 * image.blocks()];
            encoder
                .encode(image.pixels(), &mut own)
                .expect("sizes that agree");
            let told: Vec<Choice> = own
                .as_chunks::<16>()
                .0
                .iter()
                .map(|bytes| {
                    let block = Block::parse(bytes).expect("a block");
                    Choice::of(&block).expect("a block's own choice")
                })
                .collect();
            let mut blocks = vec![0u8; 16 * image.blocks()];
            let report = encoder
                .job(image.pixels(), &mut blocks)
                .choices(&told)
                .encode()
                .expect("sizes that agree");
            (blocks, report)
        }
    };
    blocks.extend(report_bytes(&report));
    blocks
}

/// What every kind of setting makes of a [`varied`] image, blocks and
/// report alike, as digests: the same on every machine and at every
/// instruction set, which the tests' runs on other architectures and
/// without `std` hold. A quick setting's digest is of every quick effort's
/// bytes in turn, each the same at every level the machine has. The
/// reference effort, scalar code at every level, encodes a smaller image
/// of four blocks, once a setting.
#[test]
fn every_machine_makes_the_same_bytes_under_every_setting() {
    type Case = (&'static str, Call, fn(Settings) -> Settings);
    // The cases of RDO run where the build has it (`unstable-rdo`). The
    // others write the same bytes in either build, but for the two whose
    // settings take RDO where it is there.
    let quick: &[Case] = &[
        #[cfg(feature = "unstable-rdo")]
        ("RDO", Call::Encode, |s| s.with_rdo(Rdo::Standard)),
        #[cfg(feature = "unstable-rdo")]
        ("RDO for normal maps", Call::Encode, |s| {
            s.with_rdo(Rdo::NormalMap)
        }),
        ("perceptual", Call::Encode, |s| {
            s.with_metric(Metric::Perceptual)
        }),
        #[cfg(feature = "unstable-rdo")]
        ("perceptual, RDO", Call::Encode, |s| {
            s.with_metric(Metric::Perceptual).with_rdo(Rdo::Standard)
        }),
        ("weights", Call::Encode, |s| {
            s.with_metric(Metric::Weights([3, 5, 1, 2]))
        }),
        #[cfg(feature = "unstable-rdo")]
        ("weights, RDO", Call::Encode, |s| {
            s.with_metric(Metric::Weights([3, 5, 1, 2]))
                .with_rdo(Rdo::Standard)
        }),
        // Weights that sum past 255 over their greatest common divisor.
        ("weights past 255", Call::Encode, |s| {
            s.with_metric(Metric::Weights([299, 587, 114, 1000]))
        }),
        #[cfg(feature = "unstable-rdo")]
        ("weights far past 255, RDO", Call::Encode, |s| {
            s.with_metric(Metric::Weights([65535, 7, 4097, 300]))
                .with_rdo(Rdo::Standard)
        }),
        ("weights without alpha", Call::Encode, |s| {
            s.with_metric(Metric::Weights([3, 5, 1, 0]))
        }),
        ("exact extremes", Call::Encode, |s| {
            s.with_exact_extremes(true)
        }),
        #[cfg(feature = "unstable-rdo")]
        ("exact extremes, RDO", Call::Encode, |s| {
            s.with_exact_extremes(true).with_rdo(Rdo::NormalMap)
        }),
        ("escalation", Call::Encode, |s| {
            s.with_threshold(6).with_escalation(Effort::Default)
        }),
        #[cfg(feature = "unstable-rdo")]
        ("escalation, clear colour ignored, RDO", Call::Encode, |s| {
            s.with_threshold(6)
                .with_clear_color_ignored(true)
                .with_escalation(Effort::Default)
                .with_rdo(Rdo::Standard)
        }),
        ("alpha counts", Call::Encode, |s| {
            s.with_threshold(16).with_alpha_counts(true)
        }),
        ("told its choices", Call::As(0), |s| {
            s.with_threshold(8).with_alpha_counts(true)
        }),
        ("told its choices, exact extremes", Call::As(5), |s| {
            s.with_metric(Metric::Perceptual).with_exact_extremes(true)
        }),
        ("bands below one another", Call::Below, |s| {
            normal_map_rdo(
                s.with_metric(Metric::Perceptual)
                    .with_threshold(6)
                    .with_alpha_counts(true),
            )
        }),
    ];
    let reference: [Case; 3] = [
        ("reference", Call::Encode, |s| s),
        // The same blocks with RDO as without, which the reference effort
        // has none of, but the blocks it changed counted, at 0.
        ("reference, every other setting", Call::Encode, |s| {
            standard_rdo(
                s.with_metric(Metric::Perceptual)
                    .with_exact_extremes(true)
                    .with_threshold(8)
                    .with_alpha_counts(true),
            )
        }),
        ("reference told its choices", Call::As(208), |s| {
            s.with_metric(Metric::Weights([3, 5, 1, 2]))
        }),
    ];
    let image = varied(38, 23, |n| [0, 1, 0, 0, 2, 0, 3, 4, 0][n % 9]);
    let small = varied(7, 7, |n| [1, 3, 2, 4][n]);
    let mut digests = Vec::new();
    for &(name, call, settings) in quick {
        let mut all = Vec::new();
        for effort in QUICK {
            let settings = settings(Settings::new(effort));
            let bytes = written(&Encoder::new(settings), &image, call);
            for level in Level::available() {
                let encoder = Encoder::at(settings, level).expect("a level the machine has");
                assert!(
                    written(&encoder, &image, call) == bytes,
                    "{name}: {effort:?} at {level:?}"
                );
            }
            all.extend(bytes);
        }
        digests.push((name, digest(&all)));
    }
    for (name, call, settings) in reference {
        let encoder = Encoder::new(settings(Settings::new(Effort::Reference)));
        digests.push((name, digest(&written(&encoder, &small, call))));
    }
    let expected: &[(&str, u64)] = &[
        #[cfg(feature = "unstable-rdo")]
        ("RDO", 0x8ef8_3af5_6182_134a),
        #[cfg(feature = "unstable-rdo")]
        ("RDO for normal maps", 0x1a25_3ddc_1d15_8be1),
        ("perceptual", 0x60e6_b93b_dcf3_5621),
        #[cfg(feature = "unstable-rdo")]
        ("perceptual, RDO", 0x6fb2_5ca8_7797_6774),
        ("weights", 0xb708_1dec_6040_c079),
        #[cfg(feature = "unstable-rdo")]
        ("weights, RDO", 0xab3d_7599_0c4c_9b2a),
        ("weights past 255", 0x30e4_c5e4_c7e9_7e10),
        #[cfg(feature = "unstable-rdo")]
        ("weights far past 255, RDO", 0xa241_b999_b080_4f33),
        ("weights without alpha", 0x5a75_7584_6fdc_d7f0),
        ("exact extremes", 0xafcb_0ce4_89e0_3a2e),
        #[cfg(feature = "unstable-rdo")]
        ("exact extremes, RDO", 0x0b4c_cbaf_e6a9_9252),
        ("escalation", 0x6fb8_f016_63dd_1550),
        #[cfg(feature = "unstable-rdo")]
        (
            "escalation, clear colour ignored, RDO",
            0xd9aa_76e5_024b_fe29,
        ),
        ("alpha counts", 0x240b_3aa7_af35_93db),
        ("told its choices", 0x007e_9988_40db_cdc6),
        ("told its choices, exact extremes", 0x5ad9_c335_dc5a_a0ae),
        #[cfg(feature = "unstable-rdo")]
        ("bands below one another", 0xd6e2_f34a_4428_6d8e),
        #[cfg(not(feature = "unstable-rdo"))]
        ("bands below one another", 0x9660_ccb7_9da1_ae38),
        ("reference", 0x6525_8901_5471_9a1c),
        #[cfg(feature = "unstable-rdo")]
        ("reference, every other setting", 0x6e78_520a_cb3f_2665),
        #[cfg(not(feature = "unstable-rdo"))]
        ("reference, every other setting", 0xdb0d_fcad_36a4_3052),
        ("reference told its choices", 0x056e_1aa8_fd16_a8ab),
    ];
    assert!(digests == expected, "{digests:#x?}");
}

/// What the quick efforts make, on the paths
/// [`every_machine_makes_the_same_bytes_under_every_setting`] leaves out, of
/// a [`varied`] image with grey blocks, blocks and report alike, as
/// digests: the same on every machine and at every instruction set. Under
/// weights that give a colour none, `Fast` and `Default` encode a block at
/// a time; told their choices under weights the lanes can't hold, they fit
/// them a block at a time; and an escalation may go to any effort. Each
/// quick effort's bytes are the same at every level the machine has.
#[test]
fn every_machine_makes_the_same_bytes_on_every_path() {
    type Case = (&'static str, Call, fn(Settings) -> Settings);
    let quick: [Case; 7] = [
        // A normal map of two channels.
        ("no weight on blue or alpha", Call::Encode, |s| {
            s.with_metric(Metric::Weights([1, 1, 0, 0]))
        }),
        ("no weight on red", Call::Encode, |s| {
            s.with_metric(Metric::Weights([0, 5, 1, 2]))
        }),
        (
            "told its choices, no weight on blue or alpha",
            Call::As(3),
            |s| s.with_metric(Metric::Weights([1, 1, 0, 0])),
        ),
        ("told its choices, weights past 255", Call::As(11), |s| {
            s.with_metric(Metric::Weights([299, 587, 114, 1000]))
        }),
        ("told its own choices, weights past 255", Call::Own, |s| {
            s.with_metric(Metric::Weights([299, 587, 114, 1000]))
        }),
        ("escalation to Faster", Call::Encode, |s| {
            s.with_threshold(6).with_escalation(Effort::Faster)
        }),
        ("escalation to Fast, perceptual", Call::Encode, |s| {
            s.with_metric(Metric::Perceptual)
                .with_threshold(6)
                .with_escalation(Effort::Fast)
        }),
    ];
    let image = varied(38, 23, |n| [5, 0, 6, 1, 7, 0, 2, 5, 3, 4, 0][n % 11]);
    let small = varied(7, 7, |n| [5, 2, 6, 4][n]);
    let mut digests = Vec::new();
    for (name, call, settings) in quick {
        let mut all = Vec::new();
        for effort in QUICK {
            let settings = settings(Settings::new(effort));
            let bytes = written(&Encoder::new(settings), &image, call);
            for level in Level::available() {
                let encoder = Encoder::at(settings, level).expect("a level the machine has");
                assert!(
                    written(&encoder, &image, call) == bytes,
                    "{name}: {effort:?} at {level:?}"
                );
            }
            all.extend(bytes);
        }
        digests.push((name, digest(&all)));
    }
    // Escalation to the reference effort, from the quickest, of a smaller
    // image: the reference takes milliseconds a block.
    let settings = Settings::new(Effort::Fastest)
        .with_threshold(2)
        .with_escalation(Effort::Reference);
    let bytes = written(&Encoder::new(settings), &small, Call::Encode);
    for level in Level::available() {
        let encoder = Encoder::at(settings, level).expect("a level the machine has");
        assert!(
            written(&encoder, &small, Call::Encode) == bytes,
            "escalation to the reference at {level:?}"
        );
    }
    digests.push(("escalation to the reference", digest(&bytes)));
    let expected: [(&str, u64); 8] = [
        ("no weight on blue or alpha", 0xd696_1e7b_e1d0_39ca),
        ("no weight on red", 0x4764_ce8b_cb66_539f),
        (
            "told its choices, no weight on blue or alpha",
            0x50a0_1123_83e7_a5ed,
        ),
        ("told its choices, weights past 255", 0x3e91_b360_f0e2_1f1a),
        (
            "told its own choices, weights past 255",
            0xf300_2fef_2dab_7fa4,
        ),
        ("escalation to Faster", 0x6ff3_2164_3bb4_78ee),
        ("escalation to Fast, perceptual", 0x0239_eff4_7afd_498e),
        ("escalation to the reference", 0xaa9d_41ad_e6df_4559),
    ];
    assert!(digests == expected, "{digests:#x?}");
}

/// What the quick efforts make of a [`varied`] image mostly of blocks with
/// alpha and two colours, which Fast and Default fit in mode 4 beside the
/// choices they predict, as digests, one an effort: the same on every
/// machine and at every instruction set. Each is of the blocks and report
/// of an encode with no other setting, with exact extremes and under the
/// perceptual metric, in turn.
#[test]
fn every_machine_makes_the_same_blocks_of_two_colors() {
    let image = varied(38, 23, |n| [8, 8, 2, 8, 1, 8, 0][n % 7]);
    let digests = QUICK.map(|effort| {
        let plain = Settings::new(effort);
        let mut all = Vec::new();
        for settings in [
            plain,
            plain.with_exact_extremes(true),
            plain.with_metric(Metric::Perceptual),
        ] {
            let bytes = written(&Encoder::new(settings), &image, Call::Encode);
            for level in Level::available() {
                let encoder = Encoder::at(settings, level).expect("a level the machine has");
                assert!(
                    written(&encoder, &image, Call::Encode) == bytes,
                    "{settings:?} at {level:?}"
                );
            }
            all.extend(bytes);
        }
        digest(&all)
    });
    let expected = [
        0xd86e_7744_559b_8a87,
        0x4c85_9d83_ba28_938c,
        0x69c9_fbba_c8cc_b43c,
        0x5c18_3d8f_6001_cdf4,
    ];
    assert!(digests == expected, "{digests:#018x?}");
}

/// Each quick effort encodes [`mixed_images`] at every level the machine
/// has within half the stack of a Windows program's main thread, as a
/// program links the library: the efforts that take their blocks in
/// batches hold large arrays of them, and the vector code a level compiles
/// is inlined deep. The pass for size runs after, as deep.
#[test]
fn quick_efforts_fit_half_a_main_threads_stack() {
    const HALF_MAIN_STACK: usize = 512 * 1024;
    std::thread::Builder::new()
        .stack_size(HALF_MAIN_STACK)
        .spawn(|| {
            for image in mixed_images() {
                for effort in QUICK {
                    let plain = Settings::new(effort);
                    for settings in [
                        plain,
                        #[cfg(feature = "unstable-rdo")]
                        plain.with_rdo(Rdo::Standard),
                    ] {
                        for level in Level::available() {
                            let encoder =
                                Encoder::at(settings, level).expect("a level the machine has");
                            let mut blocks = vec![0u8; 16 * image.blocks()];
                            encoder
                                .encode(image.pixels(), &mut blocks)
                                .expect("sizes that agree");
                        }
                    }
                }
            }
        })
        .expect("a thread starts")
        .join()
        .expect("the encodes fit the stack");
}

/// An encode fits a thread of the size [`Scratch`]'s docs say it needs in a
/// release build on Windows, where a thread keeps the most of its stack for
/// itself: with a scratch and without, told its choices, and escalating, at
/// every level the machine has.
///
/// The figures are of an optimised build, so a build of any other has no such
/// test. Nor has one without `std`, which has no `Scratch::boxed`. An overflow
/// ends the program, and names the thread.
#[test]
#[cfg(all(feature = "std", target_arch = "x86_64", not(debug_assertions)))]
fn an_encode_fits_the_stack_the_docs_give() {
    let image = Image::made(70, 37, 0, 5, 9);
    let all: Vec<Choice> = Choice::all().collect();
    let told: Vec<Choice> = (0..image.blocks())
        .map(|n| all[37 * n % all.len()])
        .collect();
    // Whether it has a scratch, its choices, and an escalation; and the
    // thread's KB for the lean efforts, for the other two, and for Reference.
    let cases = [
        (true, false, false, [128, 128, 64]),
        (true, false, true, [128, 128, 128]),
        (false, false, false, [192, 256, 64]),
        (false, false, true, [320, 320, 320]),
        (false, true, false, [192, 256, 64]),
    ];
    for level in Level::available() {
        for (kept, given, again, sizes) in cases {
            for effort in EFFORTS {
                let kb = match effort {
                    Effort::Fastest | Effort::Faster => sizes[0],
                    Effort::Reference => sizes[2],
                    _ => sizes[1],
                };
                let mut settings = Settings::new(effort);
                if again {
                    settings = settings.with_threshold(0).with_escalation(Effort::Default);
                }
                // The reference effort takes as much for one block as for all.
                let (width, height) = match effort {
                    Effort::Reference => (4, 4),
                    _ => (image.width, image.height),
                };
                let pixels = Pixels::rgba8(&image.rgba, width, height, 4 * image.width as usize);
                let count = Format::Bc7.blocks_len(width, height).expect("a size");
                let told = &told[..count / 16];
                let name = format!("{level:?} {effort:?} {kept} {given} {again}, {kb} KB");
                std::thread::scope(|scope| {
                    std::thread::Builder::new()
                        .name(name)
                        .stack_size(kb * 1024)
                        .spawn_scoped(scope, move || {
                            let encoder = Encoder::at(settings, level).expect("a level it has");
                            let mut blocks = vec![0; count];
                            let mut scratch = kept.then(Scratch::boxed);
                            let mut job = encoder.job(pixels, &mut blocks);
                            if let Some(scratch) = &mut scratch {
                                job = job.scratch(scratch);
                            }
                            if given {
                                job = job.choices(told);
                            }
                            job.encode().expect("sizes that agree");
                        })
                        .expect("a thread starts");
                });
            }
        }
    }
}

#[test]
fn bands_of_an_image_encode_apart_and_their_reports_add_up() {
    let image = Image::made(10, 12, 2, 0, 3);
    for effort in QUICK {
        let encoder = Encoder::new(Settings::new(effort));
        let mut whole = vec![0u8; 16 * image.blocks()];
        let report = encoder
            .encode(image.pixels(), &mut whole)
            .expect("sizes that agree");
        let mut bands = vec![0u8; whole.len()];
        let mut merged = Report::default();
        for (band, blocks) in bands.as_chunks_mut::<48>().0.iter_mut().enumerate() {
            let rows = &image.rgba[4 * 10 * 4 * band..][..4 * 10 * 4];
            let part = encoder
                .encode(Pixels::rgba8(rows, 10, 4, 40), blocks)
                .expect("sizes that agree");
            merged.merge(&part);
        }
        assert_eq!(bands, whole);
        assert_eq!(merged, report);
    }
    let encoder = reference();
    let choice = Choice::new(Mode::new(6).expect("a mode"), 0, 0, false).expect("a choice");
    let choices = vec![choice; image.blocks()];
    let mut whole = vec![0u8; 16 * image.blocks()];
    let report = encoder
        .job(image.pixels(), &mut whole)
        .choices(&choices)
        .encode()
        .expect("sizes that agree");
    // Three rows of blocks, each a band of four rows of pixels.
    let mut bands = vec![0u8; whole.len()];
    let mut merged = Report::default();
    for (band, blocks) in bands.as_chunks_mut::<48>().0.iter_mut().enumerate() {
        let rows = &image.rgba[4 * 10 * 4 * band..][..4 * 10 * 4];
        let pixels = Pixels::rgba8(rows, 10, 4, 40);
        let part = encoder
            .job(pixels, blocks)
            .choices(&choices[..3])
            .encode()
            .expect("sizes that agree");
        merged.merge(&part);
    }
    assert_eq!(bands, whole);
    assert_eq!(merged, report);
    assert_eq!(merged.blocks(), 9);
}

#[test]
fn sizes_that_do_not_agree_are_refused_and_nothing_is_written() {
    let encoder = reference();
    let image = Image::made(5, 9, 0, 0, 1);
    let choice = Choice::new(Mode::new(6).expect("a mode"), 0, 0, false).expect("a choice");
    // Five pixels by nine are two blocks by three.
    for found in [0, 16, 95, 97, 112] {
        let mut blocks = vec![7u8; found];
        let refused = |result: Result<Report, Error>| {
            matches!(
                result,
                Err(Error::Blocks {
                    width: 5,
                    height: 9,
                    expected: 96,
                    found: given,
                    ..
                }) if given == found
            )
        };
        let result = encoder.encode(image.pixels(), &mut blocks);
        assert!(refused(result), "{result:?}");
        let result = encoder
            .job(image.pixels(), &mut blocks)
            .choices(&[choice; 6])
            .encode();
        assert!(refused(result), "{result:?}");
        assert!(blocks.iter().all(|&byte| byte == 7), "nothing is written");
    }
    let mut blocks = vec![7u8; 96];
    for found in [0, 5, 7] {
        let choices = vec![choice; found];
        let result = encoder
            .job(image.pixels(), &mut blocks)
            .choices(&choices)
            .encode();
        let refused = matches!(
            result,
            Err(Error::Choices { expected: 6, found: given, .. }) if given == found
        );
        assert!(refused, "{result:?}");
        assert!(result.is_err_and(|error| error.to_string().contains("6 blocks")));
    }
    for (pixels, bytes) in [
        (Pixels::rgba8(&image.rgba, 5, 9, 19), 4),
        (Pixels::bgra8(&image.rgba, 5, 9, 19), 4),
        (Pixels::rgb8(&image.rgba, 5, 9, 14), 3),
    ] {
        let result = encoder.encode(pixels, &mut blocks);
        let refused = matches!(
            result,
            Err(Error::Stride { width: 5, stride, row, .. }) if (stride, row) == (5 * bytes - 1, 5 * bytes)
        );
        assert!(refused, "{result:?}");
    }
    // Eight strides and the last row's twenty bytes.
    for stride in [20, 33] {
        let expected = 8 * stride + 20;
        let data = vec![0u8; expected];
        let pixels = Pixels::rgba8(&data[..expected - 1], 5, 9, stride);
        let result = encoder.encode(pixels, &mut blocks);
        let refused = matches!(
            result,
            Err(Error::Pixels { expected: e, found: f, .. }) if (e, f) == (expected, expected - 1)
        );
        assert!(refused, "{result:?}");
        let message = format!(
            "the pixels take {expected} bytes, and {} were given",
            expected - 1
        );
        assert_eq!(result.map_err(|error| error.to_string()), Err(message));
        assert!(blocks.iter().all(|&byte| byte == 7), "nothing is written");
        let pixels = Pixels::rgba8(&data, 5, 9, stride);
        encoder
            .job(pixels, &mut blocks)
            .choices(&[choice; 6])
            .encode()
            .expect("pixels enough for the image");
        blocks.fill(7);
    }
    // Three bytes a pixel: eight strides and fifteen bytes.
    let data = vec![0u8; 8 * 16 + 15];
    let pixels = Pixels::rgb8(&data[..data.len() - 1], 5, 9, 16);
    let result = encoder.encode(pixels, &mut blocks);
    let refused = matches!(
        result,
        Err(Error::Pixels {
            expected: 143,
            found: 142,
            ..
        })
    );
    assert!(refused, "{result:?}");
    let pixels = Pixels::rgb8(&data, 5, 9, 16);
    encoder
        .job(pixels, &mut blocks)
        .choices(&[choice; 6])
        .encode()
        .expect("pixels enough for the image");
}

/// Pixels made from a pixel format are the shorthands' pixels, and a
/// pixel format the encoder does not read is refused through every way to
/// encode, before the sizes are checked, and nothing is written.
#[test]
fn pixels_of_a_format_the_encoder_does_not_read_are_refused() {
    const NEW: Scratch = Scratch::new();
    let image = Image::made(5, 9, 0, 0, 1);
    let rgb: Vec<u8> = image
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, _]| [r, g, b])
        .collect();
    let encoder = Encoder::new(Settings::new(Effort::Fast));
    let encode = |pixels| {
        let mut blocks = vec![0u8; 96];
        let report = encoder.encode(pixels, &mut blocks);
        (blocks, report)
    };
    for (given, shorthand) in [
        (
            Pixels::new(&image.rgba, 5, 9, 20, PixelFormat::Rgba8),
            Pixels::rgba8(&image.rgba, 5, 9, 20),
        ),
        (
            Pixels::new(&image.rgba, 5, 9, 20, PixelFormat::Bgra8),
            Pixels::bgra8(&image.rgba, 5, 9, 20),
        ),
        (
            Pixels::new(&rgb, 5, 9, 15, PixelFormat::Rgb8),
            Pixels::rgb8(&rgb, 5, 9, 15),
        ),
    ] {
        assert_eq!(format!("{given:?}"), format!("{shorthand:?}"));
        assert_eq!(encode(given), encode(shorthand));
    }
    let mut scratch = Box::new(NEW);
    let choice = Choice::new(Mode::new(6).expect("a mode"), 0, 0, false).expect("a choice");
    let data = vec![0u8; 16 * 5 * 9];
    let others = [
        PixelFormat::R8,
        PixelFormat::Rg8,
        PixelFormat::R16,
        PixelFormat::Rg16,
        PixelFormat::Rgba16f,
        PixelFormat::Rgba32f,
        PixelFormat::R32f,
        PixelFormat::Rg32f,
    ];
    for pixels in others {
        let refused = |result: Result<Report, Error>| {
            matches!(
                result,
                Err(Error::Source { format: Format::Bc7, pixels: p, .. }) if p == pixels
            )
        };
        // The blocks of five pixels by nine, too few of them, and an image
        // of none.
        for (width, height, count) in [(5, 9, 96), (5, 9, 16), (0, 0, 0)] {
            let given = Pixels::new(&data, width, height, 80, pixels);
            let mut blocks = vec![7u8; count];
            let result = encoder.encode(given, &mut blocks);
            assert!(refused(result), "{result:?}");
            let result = encoder
                .job(given, &mut blocks)
                .scratch(&mut scratch)
                .encode();
            assert!(refused(result), "{result:?}");
            let result = encoder
                .job(given, &mut blocks)
                .scratch(&mut scratch)
                .below(&[])
                .encode();
            assert!(refused(result), "{result:?}");
            let choices = vec![choice; count / 16];
            let result = encoder.job(given, &mut blocks).choices(&choices).encode();
            assert!(refused(result), "{result:?}");
            assert!(blocks.iter().all(|&byte| byte == 7), "nothing is written");
        }
    }
    let given = Pixels::new(&data, 5, 9, 80, PixelFormat::R16);
    assert_eq!(
        encoder
            .encode(given, &mut [0; 96])
            .map_err(|error| error.to_string()),
        Err("Bc7 blocks are not encoded from R16 pixels".to_string())
    );
}

#[test]
fn an_image_of_no_pixels_takes_no_blocks() {
    let encoder = reference();
    for (width, height) in [(0, 0), (0, 7), (7, 0)] {
        let pixels = Pixels::rgba8(&[], width, height, 0);
        assert_eq!(encoder.encode(pixels, &mut []), Ok(Report::default()));
        assert_eq!(
            encoder.job(pixels, &mut []).choices(&[]).encode(),
            Ok(Report::default())
        );
        let mut blocks = [7u8; 16];
        assert!(matches!(
            encoder.encode(pixels, &mut blocks),
            Err(Error::Blocks {
                expected: 0,
                found: 16,
                ..
            })
        ));
        assert_eq!(blocks, [7; 16]);
    }
    let report = Report::default();
    assert_eq!((report.error(), report.worst(), report.pixels()), (0, 0, 0));
    assert_eq!(report.blocks(), 0);
}

/// An image of no pixels takes no blocks under every setting, whatever
/// the settings ask beside the blocks (a threshold, an escalation, the
/// counts of alpha, the pass for size), through every way to encode, and
/// counts what the settings ask at 0.
#[test]
fn an_image_of_no_pixels_takes_no_blocks_under_every_setting() {
    const NEW: Scratch = Scratch::new();
    let mut scratch = Box::new(NEW);
    for effort in EFFORTS {
        let plain = Settings::new(effort);
        for settings in [
            plain,
            plain.with_threshold(8),
            plain.with_threshold(8).with_escalation(Effort::Default),
            plain.with_threshold(8).with_clear_color_ignored(true),
            plain.with_alpha_counts(true),
            plain.with_exact_extremes(true),
            plain.with_metric(Metric::Perceptual),
            #[cfg(feature = "unstable-rdo")]
            plain.with_rdo(Rdo::Standard),
            #[cfg(feature = "unstable-rdo")]
            plain.with_rdo(Rdo::NormalMap).with_threshold(8),
        ] {
            let encoder = Encoder::new(settings);
            for (width, height) in [(0, 0), (0, 7), (7, 0)] {
                let pixels = Pixels::rgba8(&[], width, height, 0);
                // No block, and what the settings ask counted, at 0.
                let none = encoder.encode(pixels, &mut []).expect("no blocks");
                assert_eq!(
                    (none.error(), none.worst(), none.pixels(), none.blocks()),
                    (0, 0, 0, 0)
                );
                assert_eq!(none.over(), settings.threshold().map(|_| 0));
                assert_eq!(
                    input::alpha_of(&none),
                    settings.alpha_counts().then_some([0; 3])
                );
                #[cfg(feature = "unstable-rdo")]
                assert_eq!(none.rewritten(), settings.rdo().map(|_| 0));
                let none = Ok(none);
                assert_eq!(
                    encoder.job(pixels, &mut []).scratch(&mut scratch).encode(),
                    none,
                    "{settings:?}"
                );
                assert_eq!(
                    encoder
                        .job(pixels, &mut [])
                        .scratch(&mut scratch)
                        .below(&[])
                        .encode(),
                    none,
                    "{settings:?}"
                );
                assert_eq!(
                    encoder.job(pixels, &mut []).choices(&[]).encode(),
                    none,
                    "{settings:?}"
                );
            }
        }
    }
}

#[test]
fn an_image_past_what_can_be_addressed_is_refused() {
    let pixels = Pixels::rgba8(&[], u32::MAX, u32::MAX, 0);
    let result = reference().encode(pixels, &mut []);
    let refused = matches!(
        result,
        Err(Error::TooLarge {
            width: u32::MAX,
            height: u32::MAX,
            ..
        })
    );
    assert!(refused, "{result:?}");
}

#[test]
fn there_are_285_choices_and_each_is_nine_bits() {
    let all: Vec<Choice> = Choice::all().collect();
    assert_eq!(all.len(), Choice::COUNT);
    assert_eq!(Choice::COUNT, 285);
    assert!(all.windows(2).all(|pair| pair[0] < pair[1]), "in order");
    // Table.M of the ARB extension: the partitions of each mode, or its
    // rotations and index selections.
    let counts = [16, 64, 64, 64, 8, 4, 1, 64];
    for (mode, count) in Mode::ALL.into_iter().zip(counts) {
        let of_mode: Vec<Choice> = Choice::of_mode(mode).collect();
        assert_eq!(of_mode.len(), count, "{mode:?}");
        assert!(of_mode.iter().all(|choice| choice.mode() == mode));
        let filtered: Vec<Choice> = all.iter().copied().filter(|c| c.mode() == mode).collect();
        assert_eq!(of_mode, filtered);
    }
    for choice in &all {
        assert!(choice.bits() < 512);
        assert_eq!(Choice::from_bits(choice.bits()), Some(*choice));
        let (mode, partition) = (choice.mode(), choice.partition());
        let (rotation, selector) = (choice.rotation(), choice.index_selector());
        assert_eq!(
            Choice::new(mode, partition, rotation, selector),
            Some(*choice)
        );
        assert!(partition < mode.partitions());
        assert!(rotation == 0 || mode.rotates());
        assert!(!selector || mode.selects_indices());
        // The choice of a block of those fields.
        let mut block = Block::new(mode);
        block.partition = partition;
        block.rotation = rotation;
        block.index_selector = selector;
        assert_eq!(Choice::of(&block), Some(*choice));
    }
    let valid = (0..=u16::MAX).filter(|&bits| Choice::from_bits(bits).is_some());
    assert_eq!(valid.count(), 285);
}

#[test]
fn a_choice_holds_only_what_its_mode_has() {
    let mode = |number| Mode::new(number).expect("a mode");
    assert!(Choice::new(mode(0), 15, 0, false).is_some());
    assert!(Choice::new(mode(0), 16, 0, false).is_none());
    assert!(Choice::new(mode(1), 63, 0, false).is_some());
    assert!(Choice::new(mode(1), 64, 0, false).is_none());
    assert!(Choice::new(mode(1), 0, 1, false).is_none());
    assert!(Choice::new(mode(6), 1, 0, false).is_none());
    assert!(Choice::new(mode(6), 0, 0, true).is_none());
    assert!(Choice::new(mode(4), 0, 3, true).is_some());
    assert!(Choice::new(mode(4), 0, 4, false).is_none());
    assert!(Choice::new(mode(4), 1, 0, false).is_none());
    assert!(Choice::new(mode(5), 0, 3, false).is_some());
    assert!(Choice::new(mode(5), 0, 0, true).is_none());
    // A block whose fields do not fit its mode has no choice.
    let mut block = Block::new(mode(6));
    block.partition = 3;
    assert_eq!(Choice::of(&block), None);

    let choice = Choice::new(mode(4), 0, 2, true).expect("a choice");
    assert_eq!(
        format!("{choice:?}"),
        "Choice { mode: 4, rotation: 2, index_selector: true }"
    );
    let choice = Choice::new(mode(7), 41, 0, false).expect("a choice");
    assert_eq!(format!("{choice:?}"), "Choice { mode: 7, partition: 41 }");
    let choice = Choice::new(mode(6), 0, 0, false).expect("a choice");
    assert_eq!(format!("{choice:?}"), "Choice { mode: 6 }");
    assert_eq!(choice.bits(), 6);
}

/// The blocks of `image` encoded with `settings`, and the report.
fn encoded(image: &Image, settings: Settings) -> (Vec<u8>, Report) {
    let mut blocks = vec![0u8; 16 * image.blocks()];
    let report = Encoder::new(settings)
        .encode(image.pixels(), &mut blocks)
        .expect("sizes that agree");
    (blocks, report)
}

/// What `report` measured, apart from the counts its settings ask for: the
/// error, the worst block's, the pixels and the blocks of each mode.
fn measured(report: &Report) -> (u64, u64, u64, [u64; 8]) {
    let modes = Mode::ALL.map(|mode| report.blocks_of(mode));
    (report.error(), report.worst(), report.pixels(), modes)
}

/// Blocks chosen again for their size are reported as they decode, under
/// each metric, and the report counts those that differ from the effort's
/// own; every level writes the same blocks and report.
#[cfg(feature = "unstable-rdo")]
#[test]
fn a_pass_for_size_reports_the_blocks_it_writes() {
    for image in mixed_images() {
        for effort in QUICK {
            for metric in [
                Metric::Uniform,
                Metric::Weights([3, 5, 1, 2]),
                Metric::Perceptual,
            ] {
                let settings = Settings::new(effort).with_metric(metric);
                let rdo = settings.with_rdo(Rdo::Standard);
                let (plain, _) = encoded(&image, settings);
                let (blocks, report) = encoded(&image, rdo);
                match metric {
                    Metric::Perceptual => {
                        let decoded = decode(&blocks, image.width, image.height);
                        let (opaque, other) = (
                            errors(&image, &decoded, perceptual(effort)),
                            errors(&image, &decoded, [32; 4]),
                        );
                        let each: Vec<u64> = (0..image.blocks())
                            .map(|n| if image.opaque(n) { opaque[n] } else { other[n] })
                            .collect();
                        assert_eq!(report.error(), each.iter().sum::<u64>(), "{effort:?}");
                        assert_eq!(report.worst(), each.iter().copied().max().unwrap_or(0));
                    }
                    Metric::Weights(w) => check(&image, &blocks, &report, w.map(u64::from)),
                    _ => check(&image, &blocks, &report, [1; 4]),
                }
                let changed = plain
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(blocks.as_chunks::<16>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    report.rewritten(),
                    Some(changed as u64),
                    "{effort:?} {metric:?}"
                );
                for level in Level::available() {
                    let encoder = Encoder::at(rdo, level).expect("a level it has");
                    let mut at = vec![0u8; blocks.len()];
                    let again = encoder
                        .encode(image.pixels(), &mut at)
                        .expect("sizes that agree");
                    assert!(at == blocks && again == report, "{effort:?} at {level:?}");
                }
            }
        }
    }
    // Noise with a price on size: some blocks change.
    let image = Image::made(64, 64, 2, 4, 11);
    let (_, report) = encoded(&image, Settings::new(Effort::Fast).with_rdo(Rdo::Standard));
    assert!(report.rewritten().is_some_and(|n| n > 0));
    // Without the pass nothing is counted.
    let (_, report) = encoded(&image, Settings::new(Effort::Fast));
    assert_eq!(report.rewritten(), None);
}

/// The pass for normal maps takes the quickest effort's trade at every
/// effort: at that effort it writes the same blocks as the effort's own,
/// at the others it chooses apart from it, and at the reference effort,
/// which chooses no block again, it writes the blocks it would without and
/// counts none changed.
#[cfg(feature = "unstable-rdo")]
#[test]
fn the_pass_for_normal_maps_takes_the_quickest_efforts_trade() {
    let mut apart = 0;
    for image in mixed_images() {
        for effort in QUICK {
            let settings = Settings::new(effort);
            let standard = encoded(&image, settings.with_rdo(Rdo::Standard));
            let normal = encoded(&image, settings.with_rdo(Rdo::NormalMap));
            if effort == Effort::Fastest {
                assert_eq!(normal, standard);
            } else {
                apart += usize::from(normal.0 != standard.0);
            }
        }
    }
    assert!(apart > 0);
    let image = Image::made(8, 8, 0, 0, 1);
    let reference = Settings::new(Effort::Reference);
    let (blocks, report) = encoded(&image, reference.with_rdo(Rdo::NormalMap));
    let plain = encoded(&image, reference);
    assert_eq!((blocks, measured(&report)), (plain.0, measured(&plain.1)));
    assert_eq!(report.rewritten(), Some(0));
}

/// An image the encode makes exact keeps every block through the pass for
/// size, under each metric.
#[cfg(feature = "unstable-rdo")]
#[test]
fn a_pass_for_size_leaves_an_image_made_exact() {
    // Blocks of one colour, every other one with a pixel a code value
    // off, which the two efforts here make exact: a copy of a neighbour
    // would cost a block little error, and the pass would take sixteen.
    let (width, height) = (32u32, 16u32);
    let mut rgba = vec![0u8; (4 * width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let block = x / 4 + y / 4 * (width / 4);
            let off = u8::from(block % 2 == 1 && x % 4 == 1 && y % 4 == 2);
            let at = (4 * (y * width + x)) as usize;
            rgba[at..at + 4].copy_from_slice(&[120 + off, 64, 200, 255]);
        }
    }
    let image = Image {
        width,
        height,
        rgba,
    };
    for effort in [Effort::Fast, Effort::Default] {
        for metric in [Metric::Uniform, Metric::Perceptual] {
            let settings = Settings::new(effort).with_metric(metric);
            let (plain, report) = encoded(&image, settings);
            assert_eq!(report.error(), 0, "{effort:?} {metric:?}");
            let (blocks, report) = encoded(&image, settings.with_rdo(Rdo::Standard));
            assert_eq!(blocks, plain, "{effort:?} {metric:?}");
            assert_eq!(report.rewritten(), Some(0));
        }
    }
}

/// A smooth image with noise of up to `noise` code values in each colour,
/// the same every run, opaque, its size cutting the blocks at its right
/// and bottom edges: rows whose blocks the pass for size takes from one
/// another.
fn smooth(width: u32, height: u32, noise: u64) -> Image {
    let mut random = Random(noise + 7);
    let mut rgba = Vec::with_capacity((4 * width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let mut shake = || u32::try_from(random.next() % noise).expect("small");
            rgba.extend([
                (40 + 2 * x + shake()) as u8,
                (30 + 3 * y + shake()) as u8,
                (20 + x + y + shake()) as u8,
                255,
            ]);
        }
    }
    Image {
        width,
        height,
        rgba,
    }
}

/// The pass for size leaves a block of one colour as the effort made it,
/// in rows whose other blocks it takes from their neighbours, under every
/// metric and trade: it decodes to its colour exactly, as the same bytes.
#[cfg(feature = "unstable-rdo")]
#[test]
fn a_pass_for_size_leaves_a_block_of_one_color_as_it_is() {
    for noise in [3, 8] {
        let mut image = smooth(98, 66, noise);
        // Every third block of one colour: its first pixel's.
        let flat: Vec<usize> = (0..image.blocks()).filter(|n| n % 3 == 1).collect();
        for &n in &flat {
            let pixels = image.block(n);
            let first = pixels[0].1;
            let color: [u8; 4] = image.rgba[first..first + 4].try_into().expect("a pixel");
            for &(_, at) in &pixels {
                image.rgba[at..at + 4].copy_from_slice(&color);
            }
        }
        for effort in QUICK {
            for metric in [
                Metric::Uniform,
                Metric::Perceptual,
                Metric::Weights([3, 5, 1, 2]),
            ] {
                let settings = Settings::new(effort).with_metric(metric);
                let (plain, _) = encoded(&image, settings);
                for rdo in [Rdo::Standard, Rdo::NormalMap] {
                    let (blocks, report) = encoded(&image, settings.with_rdo(rdo));
                    assert!(
                        report.rewritten().is_some_and(|n| n > 0),
                        "{effort:?} {metric:?} {rdo:?}"
                    );
                    let decoded = decode(&blocks, image.width, image.height);
                    for &n in &flat {
                        assert_eq!(
                            blocks[16 * n..16 * n + 16],
                            plain[16 * n..16 * n + 16],
                            "block {n}: {effort:?} {metric:?} {rdo:?}"
                        );
                        for (_, at) in image.block(n) {
                            assert_eq!(decoded[at..at + 4], image.rgba[at..at + 4]);
                        }
                    }
                }
            }
        }
    }
}

/// The pass for size codes no block with alpha in a mode that stores
/// none, which would decode its alpha at 255, though such blocks lie
/// beside it, with exact extremes and without.
#[cfg(feature = "unstable-rdo")]
#[test]
fn a_pass_for_size_codes_a_block_with_alpha_in_a_mode_with_alpha() {
    let mut beside = 0;
    for noise in [3, 8] {
        let mut image = smooth(98, 66, noise);
        // Every third block with one pixel's alpha just under 255.
        let soft: Vec<usize> = (0..image.blocks()).filter(|n| n % 3 == 2).collect();
        for &n in &soft {
            let pixels = image.block(n);
            let at = pixels[n % pixels.len()].1;
            image.rgba[at + 3] = 250 + (n % 5) as u8;
        }
        let across = image.across();
        for effort in QUICK {
            for exact in [false, true] {
                let settings = Settings::new(effort).with_exact_extremes(exact);
                for rdo in [Rdo::Standard, Rdo::NormalMap] {
                    let (blocks, report) = encoded(&image, settings.with_rdo(rdo));
                    assert!(
                        report.rewritten().is_some_and(|n| n > 0),
                        "{effort:?} {exact} {rdo:?}"
                    );
                    let mode = |n: usize| blocks[16 * n].trailing_zeros();
                    for &n in &soft {
                        assert!(
                            mode(n) >= 4,
                            "block {n} in mode {}: {effort:?} {exact} {rdo:?}",
                            mode(n)
                        );
                        let before = n.checked_sub(1).filter(|_| n % across != 0);
                        let neighbours = [before, n.checked_sub(across)];
                        beside +=
                            usize::from(neighbours.into_iter().flatten().any(|k| mode(k) < 4));
                    }
                }
            }
        }
    }
    // The pass had heads without alpha to offer them.
    assert!(beside > 0);
}

/// The furthest any pixel of block `n` of `image` decodes from it in a
/// channel a threshold counts under the uniform metric, colour left out
/// of a pixel whose alpha is 0 where `clear_color_ignored`.
#[cfg(feature = "unstable-rdo")]
fn furthest(image: &Image, decoded: &[u8], n: usize, clear_color_ignored: bool) -> u8 {
    let mut furthest = 0;
    for (_, at) in image.block(n) {
        let clear = clear_color_ignored && image.rgba[at + 3] == 0;
        for channel in (0..4).filter(|&c| c == 3 || !clear) {
            furthest = furthest.max(image.rgba[at + channel].abs_diff(decoded[at + channel]));
        }
    }
    furthest
}

/// With a threshold, the pass puts no block over it that the effort left
/// within it, and takes none further past it; the blocks over are
/// counted after the pass, an escalation's too.
#[cfg(feature = "unstable-rdo")]
#[test]
fn a_threshold_caps_the_pass_for_size() {
    for image in mixed_images() {
        for clear_color_ignored in [false, true] {
            for escalation in [None, Some(Effort::Default)] {
                let mut settings = Settings::new(Effort::Fastest)
                    .with_threshold(6)
                    .with_clear_color_ignored(clear_color_ignored);
                if let Some(effort) = escalation {
                    settings = settings.with_escalation(effort);
                }
                let (plain, before) = encoded(&image, settings);
                let (blocks, after) = encoded(&image, settings.with_rdo(Rdo::Standard));
                let (plain, decoded) = (
                    decode(&plain, image.width, image.height),
                    decode(&blocks, image.width, image.height),
                );
                let mut over = 0;
                for n in 0..image.blocks() {
                    let was = furthest(&image, &plain, n, clear_color_ignored);
                    let is = furthest(&image, &decoded, n, clear_color_ignored);
                    assert!(is <= was.max(6), "block {n}: {was} to {is}");
                    over += u64::from(is > 6);
                }
                assert_eq!(after.over(), Some(over));
                assert!(after.over() <= before.over());
            }
        }
    }
}

/// An encode told its choices obeys them, and neither encodes a block over
/// the threshold again nor chooses one again for its size; it counts what
/// its settings ask, the blocks over as they decode and the pixels' alpha,
/// and none rewritten.
#[test]
fn an_encode_told_its_choices_chooses_none_again() {
    let image = Image::made(40, 36, 0, 5, 12);
    let settings = Settings::new(Effort::Fast)
        .with_threshold(0)
        .with_alpha_counts(true);
    let (plain, counted) = encoded(&image, settings);
    assert!(counted.over().is_some_and(|n| n > 0));
    let told = standard_rdo(settings.with_escalation(Effort::Default));
    let mut blocks = vec![0u8; plain.len()];
    let report = Encoder::new(told)
        .job(image.pixels(), &mut blocks)
        .choices(&choices(&plain))
        .encode()
        .expect("sizes that agree");
    assert_eq!(blocks, plain);
    assert_eq!(
        (report.over(), report.alpha()),
        (counted.over(), counted.alpha())
    );
    #[cfg(feature = "unstable-rdo")]
    assert_eq!(report.rewritten(), Some(0));
}

/// `image` encoded by `encoder` a band of `rows` block rows at a time,
/// each below the last, with a scratch: its blocks and the bands' reports
/// merged.
fn banded(image: &Image, encoder: &Encoder, rows: usize) -> (Vec<u8>, Report) {
    const NEW: Scratch = Scratch::new();
    let mut scratch = Box::new(NEW);
    banded_by(image, rows, |pixels, above, band| {
        encoder
            .job(pixels, band)
            .scratch(&mut scratch)
            .below(above)
            .encode()
    })
}

/// `image` encoded by `encode` a band of `rows` block rows at a time, each
/// below the last row of blocks it wrote: its blocks and the bands' reports
/// merged.
fn banded_by(
    image: &Image,
    rows: usize,
    mut encode: impl FnMut(Pixels<'_>, &[u8], &mut [u8]) -> Result<Report, Error>,
) -> (Vec<u8>, Report) {
    let (width, across) = (image.width as usize, image.across());
    let mut blocks = vec![0u8; 16 * image.blocks()];
    let mut merged = Report::default();
    let mut top = 0;
    while top < image.height as usize {
        let height = (4 * rows).min(image.height as usize - top);
        let pixels = Pixels::rgba8(
            &image.rgba[4 * width * top..],
            image.width,
            height as u32,
            4 * width,
        );
        let (done, band) = blocks.split_at_mut(16 * across * (top / 4));
        let above = done
            .len()
            .checked_sub(16 * across)
            .map_or(&[][..], |at| &done[at..]);
        let band = &mut band[..16 * across * height.div_ceil(4)];
        let report = encode(pixels, above, band).expect("sizes that agree");
        merged.merge(&report);
        top += height;
    }
    (blocks, merged)
}

/// Bands encoded each below the last, a block row or two at a time, write
/// the blocks of an encode of the whole image and, merged, its report: with
/// the pass for size where the build has it, under each metric, with a
/// threshold and without.
#[test]
fn bands_below_one_another_write_the_whole_images_blocks() {
    for effort in QUICK {
        for metric in [Metric::Uniform, Metric::Perceptual] {
            for threshold in [None, Some(6)] {
                let mut settings = standard_rdo(Settings::new(effort).with_metric(metric));
                if let Some(threshold) = threshold {
                    settings = settings.with_threshold(threshold);
                }
                // The pass changes blocks of some image, if not of one the
                // effort makes exact.
                let mut changed = 0;
                for image in mixed_images() {
                    let whole = encoded(&image, settings);
                    changed += rewritten(&whole.1).unwrap_or(0);
                    for rows in [1, 2] {
                        let bands = banded(&image, &Encoder::new(settings), rows);
                        assert!(bands == whole, "{effort:?} {metric:?} {threshold:?} {rows}");
                    }
                }
                #[cfg(feature = "unstable-rdo")]
                assert!(changed > 0, "{effort:?} {metric:?} {threshold:?}");
                #[cfg(not(feature = "unstable-rdo"))]
                assert_eq!(changed, 0);
            }
        }
    }
}

/// An image of whole batches of blocks with alpha, 256 blocks each, whose
/// choices under exact extremes have more planes than are fitted at once:
/// its blocks are those of its rows of blocks encoded alone, whose planes
/// are never as many, at every instruction set.
#[test]
fn a_batch_of_many_planes_writes_the_blocks_of_its_rows() {
    let image = varied(128, 72, |n| [1, 8, 1, 2][n % 4]);
    for effort in QUICK {
        for settings in [
            Settings::new(effort),
            Settings::new(effort).with_exact_extremes(true),
        ] {
            for level in Level::available() {
                let encoder = Encoder::at(settings, level).expect("a level the machine has");
                let mut blocks = vec![0u8; 16 * image.blocks()];
                let report = encoder
                    .encode(image.pixels(), &mut blocks)
                    .expect("sizes that agree");
                assert!(
                    (blocks, report) == banded(&image, &encoder, 1),
                    "{settings:?} at {level:?}"
                );
            }
        }
    }
}

/// Each setting reads back as its builder set it, and an encoder gives back
/// the settings it was made with.
#[test]
fn settings_read_back_as_they_were_set() {
    let plain = Settings::new(Effort::Fast);
    assert_eq!(plain.effort(), Effort::Fast);
    assert_eq!(plain.metric(), Metric::Uniform);
    assert_eq!(plain.threshold(), None);
    assert_eq!(plain.escalation(), None);
    assert!(!plain.clear_color_ignored());
    assert!(!plain.alpha_counts());
    #[cfg(feature = "unstable-rdo")]
    assert_eq!(plain.rdo(), None);
    assert!(!plain.exact_extremes());
    let all = normal_map_rdo(plain)
        .with_metric(Metric::Perceptual)
        .with_threshold(16)
        .with_escalation(Effort::Default)
        .with_clear_color_ignored(true)
        .with_alpha_counts(true)
        .with_exact_extremes(true);
    assert_eq!(all.effort(), Effort::Fast);
    assert_eq!(all.metric(), Metric::Perceptual);
    assert_eq!(all.threshold(), Some(16));
    assert_eq!(all.escalation(), Some(Effort::Default));
    assert!(all.clear_color_ignored());
    assert!(all.alpha_counts());
    #[cfg(feature = "unstable-rdo")]
    assert_eq!(all.rdo(), Some(Rdo::NormalMap));
    assert!(all.exact_extremes());
    // Each switch turns off as it turns on, and the effort changes alone.
    let off = all
        .with_clear_color_ignored(false)
        .with_alpha_counts(false)
        .with_exact_extremes(false);
    assert!(!off.clear_color_ignored());
    assert!(!off.alpha_counts());
    assert!(!off.exact_extremes());
    let slower = all.with_effort(Effort::Default);
    assert_eq!(slower.effort(), Effort::Default);
    assert_eq!(slower.with_effort(Effort::Fast), all);
    assert_eq!(
        Settings::new(Effort::Default),
        plain.with_effort(Effort::Default)
    );
    for settings in [plain, all, off, slower] {
        assert_eq!(Encoder::new(settings).settings(), settings);
    }
}

/// RDO clears as it is set, and leaves the other options as they are.
#[cfg(feature = "unstable-rdo")]
#[test]
fn rdo_clears_as_it_is_set() {
    let plain = Settings::new(Effort::Fast).with_metric(Metric::Perceptual);
    let all = plain
        .with_threshold(16)
        .with_escalation(Effort::Default)
        .with_rdo(Rdo::Standard);
    let cleared = all.without_rdo();
    assert_eq!(cleared.rdo(), None);
    assert_eq!(
        cleared,
        plain.with_threshold(16).with_escalation(Effort::Default)
    );
    assert_eq!(plain.without_rdo(), plain);
}

/// Each option clears as it is set, and leaves the others as they are; an
/// encode with an option cleared counts and changes what it would without
/// it ever set.
#[test]
fn each_option_clears_as_it_is_set() {
    let plain = Settings::new(Effort::Fast).with_metric(Metric::Perceptual);
    let all = standard_rdo(plain.with_threshold(16).with_escalation(Effort::Default));

    let cleared = all.without_threshold();
    assert_eq!(cleared.threshold(), None);
    assert_eq!(
        cleared,
        standard_rdo(plain.with_escalation(Effort::Default))
    );
    let cleared = all.without_escalation();
    assert_eq!(cleared.escalation(), None);
    assert_eq!(cleared, standard_rdo(plain.with_threshold(16)));
    // Clearing what is not set changes nothing.
    let unset = plain.without_threshold().without_escalation();
    #[cfg(feature = "unstable-rdo")]
    let unset = unset.without_rdo();
    assert_eq!(unset, plain);

    let none = all.without_threshold().without_escalation();
    #[cfg(feature = "unstable-rdo")]
    let none = none.without_rdo();
    assert_eq!(none, plain);
    let image = Image::made(20, 12, 2, 5, 16);
    let (blocks, report) = encoded(&image, none);
    assert_eq!((report.over(), rewritten(&report)), (None, None));
    let (again, unset) = encoded(&image, plain);
    assert_eq!(report, unset);
    assert!(blocks == again, "the same blocks as with none set");
}

/// Each effort's value as an integer is the one its docs give, which never
/// changes.
#[test]
fn the_efforts_values_never_change() {
    assert_eq!(Effort::Fastest as u8, 0);
    assert_eq!(Effort::Faster as u8, 1);
    assert_eq!(Effort::Fast as u8, 2);
    assert_eq!(Effort::Default as u8, 3);
    assert_eq!(Effort::Reference as u8, 8);
}

/// The alpha counts read back by class, and add up when merged.
#[test]
fn the_alpha_counts_read_back_by_class() {
    // Two clear pixels and three in between; the rest are opaque.
    let image = Image::made(7, 5, 0, 4, 1);
    let mut rgba = image.rgba.clone();
    for (n, alpha) in [(0, 0), (6, 0), (9, 1), (17, 128), (34, 254)] {
        rgba[4 * n + 3] = alpha;
    }
    let settings = Settings::new(Effort::Fastest).with_alpha_counts(true);
    let mut blocks = vec![0u8; 16 * image.blocks()];
    let report = Encoder::new(settings)
        .encode(Pixels::rgba8(&rgba, 7, 5, 4 * 7), &mut blocks)
        .expect("sizes that agree");
    let alpha = report.alpha().expect("counted");
    assert_eq!((alpha.clear(), alpha.opaque(), alpha.partial()), (2, 30, 3));
    let mut merged = report;
    merged.merge(&report);
    let twice = merged.alpha().expect("counted");
    assert_eq!((twice.clear(), twice.opaque(), twice.partial()), (4, 60, 6));
    // The default counts are of no pixels.
    let none = AlphaCounts::default();
    assert_eq!((none.clear(), none.opaque(), none.partial()), (0, 0, 0));
}

/// The default effort is [`Effort::Default`] and the default settings are
/// its own, and the efforts compare in the order of the work they do.
#[test]
fn the_defaults_are_the_default_effort_and_efforts_rise_in_order() {
    assert_eq!(Effort::default(), Effort::Default);
    assert_eq!(Settings::default(), Settings::new(Effort::Default));
    let rising = [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
        Effort::Reference,
    ];
    for (n, a) in rising.into_iter().enumerate() {
        for (m, b) in rising.into_iter().enumerate() {
            assert_eq!(a.cmp(&b), n.cmp(&m), "{a:?} {b:?}");
            assert_eq!(a.partial_cmp(&b), Some(n.cmp(&m)), "{a:?} {b:?}");
        }
    }
}

/// A row above of another width is refused with an error of its own, and
/// nothing is written: with a scratch or without, and given choices, which
/// never read it.
#[test]
fn a_row_above_of_another_width_is_refused() {
    const NEW: Scratch = Scratch::new();
    let mut scratch = Box::new(NEW);
    let image = Image::made(10, 8, 0, 4, 13);
    let encoder = Encoder::new(standard_rdo(Settings::new(Effort::Fast)));
    let told = vec![Choice::all().next().expect("a choice"); image.blocks()];
    let mut blocks = vec![7u8; 16 * image.blocks()];
    for mix in 0..3 {
        let job = encoder.job(image.pixels(), &mut blocks).below(&[0; 32]);
        let job = match mix {
            0 => job,
            1 => job.scratch(&mut scratch),
            _ => job.choices(&told),
        };
        let result = job.encode();
        let refused = matches!(
            result,
            Err(Error::Above {
                width: 10,
                expected: 48,
                found: 32,
                ..
            })
        );
        assert!(refused, "{result:?}: {mix}");
        assert_eq!(
            result.map_err(|error| error.to_string()),
            Err("a row of blocks above a band 10 pixels wide takes 48 bytes, not 32".to_string())
        );
    }
    assert!(blocks.iter().all(|&b| b == 7));
}

/// A job's options make the same blocks and report in any mix and in any
/// order. A scratch changes nothing. Bands below one another write the
/// whole image's blocks, with a scratch or without. Told choices are
/// obeyed alike with a scratch, which they don't use, and below a row
/// above, which they don't read, but whose length is checked even so.
#[test]
fn a_jobs_options_make_the_same_blocks_in_any_mix() {
    const NEW: Scratch = Scratch::new();
    let mut scratch = Box::new(NEW);
    let image = Image::made(20, 12, 2, 5, 16);
    for effort in QUICK {
        let settings = standard_rdo(
            Settings::new(effort)
                .with_threshold(6)
                .with_alpha_counts(true),
        );
        let encoder = Encoder::new(settings);
        let whole = encoded(&image, settings);
        let mut blocks = vec![0u8; whole.0.len()];
        let report = encoder
            .job(image.pixels(), &mut blocks)
            .scratch(&mut scratch)
            .encode()
            .expect("sizes that agree");
        assert!((blocks, report) == whole, "{effort:?}");
        for rows in [1, 2] {
            let alone = banded_by(&image, rows, |pixels, above, band| {
                encoder.job(pixels, band).below(above).encode()
            });
            assert!(alone == whole, "{effort:?} {rows}");
            let after = banded_by(&image, rows, |pixels, above, band| {
                encoder
                    .job(pixels, band)
                    .below(above)
                    .scratch(&mut scratch)
                    .encode()
            });
            assert!(after == whole, "{effort:?} {rows}");
        }
        // Choices other than the encode's own, so that a row above read
        // would show.
        let all: Vec<Choice> = Choice::all().collect();
        let told: Vec<Choice> = (0..image.blocks())
            .map(|n| all[(7 + 37 * n) % all.len()])
            .collect();
        let mut alone = vec![0u8; whole.0.len()];
        let report = encoder
            .job(image.pixels(), &mut alone)
            .choices(&told)
            .encode()
            .expect("sizes that agree");
        let row = [0x55; 16 * 5];
        let mut blocks = vec![0u8; whole.0.len()];
        let mut job = |mix: usize| {
            let job = encoder.job(image.pixels(), &mut blocks);
            let job = match mix {
                0 => job.choices(&told).scratch(&mut scratch),
                1 => job.scratch(&mut scratch).choices(&told),
                2 => job.below(&row).choices(&told),
                _ => job.scratch(&mut scratch).choices(&told).below(&row),
            };
            job.encode()
        };
        for mix in 0..4 {
            assert_eq!(job(mix), Ok(report), "{effort:?} {mix}");
        }
        assert!(blocks == alone, "{effort:?}");
        let mut blocks = vec![7u8; whole.0.len()];
        let wrong = encoder
            .job(image.pixels(), &mut blocks)
            .scratch(&mut scratch)
            .choices(&told[1..])
            .encode();
        let refused = matches!(
            wrong,
            Err(Error::Choices { expected, found, .. })
                if (expected, found) == (image.blocks(), image.blocks() - 1)
        );
        assert!(refused, "{wrong:?}: {effort:?}");
        assert!(blocks.iter().all(|&b| b == 7), "{effort:?}");
    }
}

/// Without the pass for size a band encodes as it does alone, whatever lies
/// above it; and the reference effort has no pass, so with it the blocks
/// and what they measure are those without, and none is counted changed.
#[test]
fn without_a_pass_the_row_above_is_not_read() {
    const NEW: Scratch = Scratch::new();
    let mut scratch = Box::new(NEW);
    let image = Image::made(20, 8, 2, 5, 14);
    for effort in QUICK {
        let settings = Settings::new(effort);
        let alone = encoded(&image, settings);
        let mut blocks = vec![0u8; alone.0.len()];
        let report = Encoder::new(settings)
            .job(image.pixels(), &mut blocks)
            .scratch(&mut scratch)
            .below(&[0x55; 80])
            .encode()
            .expect("sizes that agree");
        assert!(blocks == alone.0 && report == alone.1, "{effort:?}");
    }
    #[cfg(feature = "unstable-rdo")]
    {
        let image = Image::made(8, 4, 2, 4, 15);
        let plain = encoded(&image, Settings::new(Effort::Reference));
        let rdo = encoded(
            &image,
            Settings::new(Effort::Reference).with_rdo(Rdo::Standard),
        );
        assert_eq!((plain.0, measured(&plain.1)), (rdo.0, measured(&rdo.1)));
        assert_eq!(rdo.1.rewritten(), Some(0));
    }
}

/// The measuring hook, given an encode's blocks and the pass's own
/// settings, writes the blocks the pass for size writes: under the uniform
/// metric at every effort with a pass, with and without a threshold, and
/// under the perceptual metric at the effort whose weights the hook counts
/// by.
#[cfg(feature = "unstable-measure")]
#[test]
fn the_measuring_hook_writes_the_pass_for_sizes_blocks() {
    use pnblock::measure::{self, Guard, MeanOf};
    let cases = [
        (Effort::Fastest, Metric::Uniform, Rdo::Standard, 0.15),
        (Effort::Faster, Metric::Uniform, Rdo::Standard, 0.25),
        (Effort::Fast, Metric::Uniform, Rdo::Standard, 0.25),
        (Effort::Default, Metric::Uniform, Rdo::Standard, 0.25),
        (Effort::Default, Metric::Perceptual, Rdo::Standard, 0.25),
        (Effort::Fastest, Metric::Uniform, Rdo::NormalMap, 0.15),
        (Effort::Faster, Metric::Uniform, Rdo::NormalMap, 0.15),
        (Effort::Fast, Metric::Uniform, Rdo::NormalMap, 0.15),
        (Effort::Default, Metric::Uniform, Rdo::NormalMap, 0.15),
        (Effort::Default, Metric::Perceptual, Rdo::NormalMap, 0.15),
    ];
    let mut changed = 0;
    for image in mixed_images() {
        for (effort, metric, rdo, lambda) in cases {
            for threshold in [None, Some(12)] {
                let mut settings = Settings::new(effort).with_metric(metric);
                if let Some(threshold) = threshold {
                    settings = settings.with_threshold(threshold);
                }
                let (mut blocks, _) = encoded(&image, settings);
                let (written, _) = encoded(&image, settings.with_rdo(rdo));
                let model = measure::Rdo {
                    cap: threshold,
                    guard: Some(Guard {
                        growth: 1.0,
                        floor: 4,
                        mean: 1.0,
                    }),
                    afresh: true,
                    mean_of: MeanOf::Row,
                    ..measure::Rdo::new(lambda)
                };
                let tally = measure::rdo(image.pixels(), &mut blocks, metric, &model)
                    .expect("sizes that agree");
                assert_eq!(
                    blocks, written,
                    "{effort:?} {metric:?} {rdo:?} {threshold:?}"
                );
                changed += tally.rewritten;
            }
        }
    }
    assert!(changed > 0, "the pass changed no block");
}
