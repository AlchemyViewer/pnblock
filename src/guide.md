
# For viewers and games

If your program streams textures and keeps them as BC7, you have three
decisions to make:

- [which effort](#which-effort) to encode with as textures load;
- whether to make the blocks you keep on disk smaller
  ([a disk cache](#a-disk-cache));
- what to do with textures whose alpha is tested rather than blended
  ([alpha-tested textures](#alpha-tested-textures)).

The figures in this guide were measured on one thread of a Ryzen 9
9950X3D (Zen 5) desktop, in an optimised release build. They cover two
sets of textures, 86 images in all:

- 44 textures from a virtual world's asset cache, 58 megapixels in all,
  18 of them with alpha;
- 21 colour, normal and material textures, measured as they are and again
  after a round trip through JPEG 2000, which is how that virtual world
  sends its textures.

## Which effort

| Effort | Per block, AVX2 | Per block, AVX-512 | 1024×1024 texture, AVX2 | Median RGB PSNR | Median SSIMULACRA 2 |
|---|---|---|---|---|---|
| [`Fastest`](crate::Effort::Fastest) | 76 ns | 53 ns | 5.0 ms | 50.6 dB | 91.4 |
| [`Faster`](crate::Effort::Faster) | 117 ns | 82 ns | 7.7 ms | 51.0 dB | 92.1 |
| [`Fast`](crate::Effort::Fast) | 166 ns | 107 ns | 10.9 ms | 51.4 dB | 92.2 |
| [`Default`](crate::Effort::Default) | 467 ns | 272 ns | 30.6 ms | 52.1 dB | 92.8 |

Each effort ran with its default settings (`Settings::new(effort)`). The
1024×1024 column is the time per block times 65,536 blocks. The scores
are medians over the 26 of the 44 without alpha, and the efforts rank the
same way on the textures with alpha and on the second set. SSIMULACRA 2
scores how alike two images look to people: 100 means identical, and 90
or more is very hard to tell apart even when flicking between the two.

- **`Fastest` for textures as they stream in,** where the encode runs
  alongside the decode of each texture as it loads.
- **`Faster` when there's time to spare,** such as on a thread that
  re-encodes the textures in view. It takes 1.5 times as long as
  `Fastest`, for 0.4 dB more.
- **`Fast` for blocks written once and loaded many times,** as in a disk
  cache. See [below](#a-disk-cache) for making them smaller there.
- **`Default` for a build step,** where an asset is encoded once for
  everyone. [`Reference`](crate::Effort::Reference) takes milliseconds
  per block, and is for measuring the others.

Every effort writes the same bytes on every instruction set and
platform, with the same version of pnblock and the same settings; a
later release may write different, better blocks. So blocks cached on
one machine are exactly the blocks another machine would make with that
version.

If you encode a band of rows at a time, keep the encoder's working memory
in a [`Scratch`](crate::bc7::Scratch) between encodes, with
[`Job::scratch`](crate::bc7::Job::scratch). An encode of a single block
then takes tens of nanoseconds rather than hundreds. It also needs much
less stack, which matters on a thread with a small stack: in a release
build on Windows, an encode with a scratch runs on a 128 KB thread, where
one without needs up to 320 KB.
[`Scratch`](crate::bc7::Scratch#stack) gives the figures for each
effort, and for debug builds.

### Checking the result

Two counts tell you what you got from an encode. They cost about 10 ns
per block, and never change a block.

- [`Settings::with_threshold`](crate::bc7::Settings::with_threshold)
  counts the blocks where some pixel decodes further from the image than
  the threshold, in a channel the metric weighs
  ([`Report::over`](crate::bc7::Report::over)). A viewer can use it to
  keep a texture as RGBA8 where its BC7 would show: for example, when
  more than 1% of its blocks are over a threshold of 16.
- [`Settings::with_alpha_counts`](crate::bc7::Settings::with_alpha_counts)
  counts the pixels with alpha 0, alpha 255 and alpha in between
  ([`Report::alpha`](crate::bc7::Report::alpha)). A texture with none in
  between is a cutout, and one with none at 0 or in between is opaque.

### Re-encoding the worst blocks

A texture kept as RGBA8 takes four times the memory of its BC7, so it
pays to keep fewer of them. With
[`Settings::with_escalation`](crate::bc7::Settings::with_escalation),
`Fastest` re-encodes only the blocks over the threshold with `Default`,
and keeps each new block that has less error. On the 44 textures, with
a threshold of 16, that's about 1.5% of the blocks, and the whole encode
takes under a third of `Default`'s time. Across the 86 images, it left
8 with more than 1% of their blocks over 16, against 15 with `Fastest`
alone and 9 with `Default`.

Here's that whole workflow, as a viewer might run it on each texture it
loads:

```
use pnblock::bc7::{Encoder, Settings};
use pnblock::{Effort, Format, Pixels};

/// What a viewer keeps of a texture.
enum Kept {
    /// BC7 blocks, for the GPU.
    Bc7(Vec<u8>),
    /// The RGBA8 pixels, where too many blocks would show.
    Rgba8(Vec<u8>),
}

fn keep(rgba: Vec<u8>, width: u32, height: u32) -> Result<Kept, pnblock::Error> {
    // Count the blocks over 16, and re-encode those with `Default`.
    let settings = Settings::new(Effort::Fastest)
        .with_threshold(16)
        .with_escalation(Effort::Default);
    let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
    let len = Format::Bc7.blocks_len(width, height).expect("a size that fits in memory");
    let mut blocks = vec![0u8; len];
    let report = Encoder::new(settings).encode(pixels, &mut blocks)?;

    // Keep the pixels if more than 1% of the blocks are still over.
    let over = report.over().unwrap_or(0);
    if over * 100 > report.blocks() {
        Ok(Kept::Rgba8(rgba))
    } else {
        Ok(Kept::Bc7(blocks))
    }
}
# let gradient: Vec<u8> = (0..8 * 8u32).flat_map(|i| [i as u8, 128, 64, 255]).collect();
# assert!(matches!(keep(gradient, 8, 8)?, Kept::Bc7(_)));
# Ok::<(), pnblock::Error>(())
```

## A disk cache

Blocks kept on disk are usually packed by a general-purpose compressor,
which finds bytes that repeat.
[`Settings::with_rdo`](crate::bc7::Settings::with_rdo) adds a
rate-distortion optimisation (RDO) pass: after the encode, it chooses
each block again for its size after compression as well as its error.
Where a block can share more bytes with the block before it or the block
above for little extra error, it does. Blocks that go straight to the GPU
gain nothing from it.

Here's the size with RDO, as a fraction of the size without it:

| Effort | The 44 | The 21 | The 21, after JPEG 2000 |
|---|---|---|---|
| `Fastest` | 0.902 / 0.912 | 0.956 / 0.957 | 0.910 / 0.914 |
| `Faster` | 0.865 / 0.877 | 0.928 / 0.931 | 0.873 / 0.878 |
| `Fast` | 0.861 / 0.871 | 0.928 / 0.930 | 0.872 / 0.877 |
| `Default` | 0.871 / 0.879 | 0.932 / 0.935 | 0.881 / 0.886 |

The first figure in each cell is under the uniform metric, and the second
under the perceptual metric, with data maps kept uniform. Each
texture's blocks are packed as one Zstandard frame at level 3, and kept
without RDO wherever that packs smaller
([see below](#when-rdo-makes-a-texture-larger)).

Each effort has its own setting for how much quality RDO may give up,
chosen to keep the loss small under either metric. `Fastest` gives up
less than the others, which all give up about the same, and every metric
uses its effort's setting. At its setting, `Fastest` actually scored
better with RDO than without on most measures, because the RDO pass
finds blocks with less error than its own search does.
[`Reference`](crate::Effort::Reference) has no RDO pass, and writes the
same blocks with the setting as without it.

### Normal maps

For normal maps, use [`Rdo::NormalMap`](crate::bc7::Rdo::NormalMap),
which applies `Fastest`'s setting at every effort.

On 32 normal maps, [`Rdo::Standard`](crate::bc7::Rdo::Standard) moved
the normals' angles further than `NormalMap` did at `Faster` and `Fast`.
It also grew the steps of one code value at the edges between smooth
blocks, which lighting reveals in a normal map, by about half, where
`NormalMap` grew them by 5 to 14%. The maps came to about 0.95 of their
size without RDO, against 0.91 to 0.92 under `Standard`. At `Fastest`
the two are the same.

### What RDO protects

The RDO pass has guard rails, so it can't undo what the encode did well:

- No block's error grows past the largest of twice its own error, the
  mean error of its row's blocks, and about 60 dB over the block. Textures
  and maps the encode made nearly lossless can fall towards 60 dB per
  block: three that the encode had made at 71 to 78 dB came out at 58 to
  65 dB.
- A row of blocks that the encode made exact, every block of it, is left
  as it is, so an image the encode made exact stays exact.
- A block of one colour is left as it is too. It decodes to exactly that
  colour, as the same bytes wherever it lies.
- A block with alpha is never coded in a mode that stores none.
- With a threshold set
  ([`Settings::with_threshold`](crate::bc7::Settings::with_threshold)),
  RDO never moves a block over the threshold that the encode left
  within it, and never moves one further over. The count a viewer decides
  by still holds.

Each row of blocks is chosen with only the row above it in view. So if
you encode a band of rows at a time, with
[`Job::below`](crate::bc7::Job::below), giving each band the last row of
blocks of the band before, you still get the whole image's blocks. Do
the bands in order from the top, and make every band but the last a
multiple of 4 rows of pixels. Bands encoded apart, on separate threads
for example, give other blocks, depending on where the image is split.
To encode with RDO on several threads, use `Job::parallel` or
`Job::parallel_in` with the `parallel` feature: they keep the whole
image's blocks.

RDO takes about 1.8 to 2.1 µs per block on one core, some 25 to 30
times `Fastest`'s encode. Run it where the cache is written, not while
drawing a frame.

### When RDO makes a texture larger

A few textures compress larger with RDO instead. The pass models a
compressor that sees the block before and the block above, so a texture
whose blocks repeat ones further back can lose those repeats. Between
three and seven of the 86 images did, depending on effort and metric,
the worst by 17%. Keeping the smaller version changed a set's total by
0.1% at most.

If your cache must never grow, encode such a texture both ways and keep
whichever packs smaller. It costs one more encode without RDO and one
more pack:

```
use pnblock::bc7::{Encoder, Rdo, Settings};
use pnblock::{Effort, Format, Pixels};

/// The blocks of `pixels`, with RDO or without, whichever packs smaller
/// under `pack`, the cache's own compressor.
fn smaller(pixels: Pixels<'_>, pack: impl Fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
    let len = Format::Bc7.blocks_len(pixels.width(), pixels.height()).unwrap();
    let settings = Settings::new(Effort::Fast);
    let mut plain = vec![0u8; len];
    let mut fewer = vec![0u8; len];
    Encoder::new(settings).encode(pixels, &mut plain).unwrap();
    let report = Encoder::new(settings.with_rdo(Rdo::Standard))
        .encode(pixels, &mut fewer)
        .unwrap();
    if report.rewritten() == Some(0) {
        return pack(&plain);
    }
    let (plain, fewer) = (pack(&plain), pack(&fewer));
    if fewer.len() < plain.len() { fewer } else { plain }
}
# let rgba = [0u8; 8 * 8 * 4];
# smaller(Pixels::rgba8(&rgba, 8, 8, 32), |bytes| bytes.to_vec());
```

Most caches can skip this and simply keep the blocks with RDO.

## Alpha-tested textures

BC7 keeps alpha 0 and 255 exact in nearly every pixel. On the 18 of the
44 textures with alpha, `Fastest` and `Faster` moved
0.03% of all pixels off an exact 255, and under 0.01% off an exact 0.
`Fast` and `Default` moved 0.06 to 0.10% off 255, and 0.04 to 0.07% off
0.

A threshold count tells you where a block's alpha moved further than a
renderer can bear.
[`Settings::with_exact_extremes`](crate::bc7::Settings::with_exact_extremes)
keeps every such pixel exact, at every effort, and costs little. On 53
textures with alpha, from a larger set of 207, where the efforts otherwise
moved 24,446 to 76,265 pixels off 255 and 25,000 to 113,905 off 0, it
moved none. Median colour PSNR fell by at most 0.03 dB at any effort.

### The colour of clear pixels

A texture's clear pixels often hold colour that nothing shows, left
behind by whatever tool made it. The threshold counts that colour like
any other, so such a texture can count most of its blocks as over, and
be kept as RGBA8 for nothing. One of the 44 had 13,471 of its 16,384
blocks over 16 at `Fastest`, but only 4 without its clear pixels' colour.

[`Settings::with_clear_color_ignored`](crate::bc7::Settings::with_clear_color_ignored)
holds a pixel whose alpha is 0 to the threshold in alpha alone, both in
[`Report::over`](crate::bc7::Report::over) and for escalation. Across
the 86 images, it took the textures with more than 1% of
their blocks over 16 from 15 to 14 at `Fastest`, and from 8 to 7 when
escalating to `Default`.

It suits a viewer that premultiplies alpha, or that doesn't filter
across clear pixels, where their colour never shows. A viewer that
filters straight alpha does show that colour at the edges of what it
draws, and should leave it counted.

Turn it on from the material's alpha mode alone, and only where the
alpha means opacity. Alpha that holds data, such as gloss, an emissive
mask, or a specular map's environment strength, must not use it: the
colour under a mask's zeros does show, and the threshold would no longer
check it.
