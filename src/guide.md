
# For viewers and games

This guide is about colour textures kept as BC7. BC1 takes half the memory,
and shows its loss on smooth or finely coloured textures: [`s3tc`](crate::s3tc)
encodes it. Material maps want other formats: BC5 for normal maps, and BC4,
the size of BC1, for a single channel of roughness, occlusion or a mask.
[`rgtc`](crate::rgtc) encodes both. HDR light, such as a sky, a reflection
probe or a lightmap, wants BC6H, which [`bc6h`](crate::bc6h) encodes.

If your program streams textures and keeps them as BC7, you have three
decisions to make:

- [which effort](#which-effort) to encode with as textures load;
- what to do with textures whose alpha is tested rather than blended
  ([alpha-tested textures](#alpha-tested-textures));
- whether to make the blocks you keep on disk smaller
  ([a disk cache](#a-disk-cache)).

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
`Fastest` re-encodes only the blocks over the threshold with `Default`.
For each one, `Default` looks for a block within the threshold among the
ways it fits it, and falls back to the one with the least error. On the
44 textures, with a threshold of 16, that's about 1.5% of the blocks, and
the whole encode takes under a third of `Default`'s time. Across the 86
images, it left 7 with more than 1% of their blocks over 16, against 15
with `Fastest` alone and 9 with `Default`. A block brought within the
threshold can have a little more squared error than before: at most, that
took 0.05 dB off an image's PSNR.

`Default` can escalate to itself too, which looks for blocks within the
threshold in the same way. That left 7 of the 86 images over, not 9.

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
their blocks over 16 from 15 to 14 at `Fastest`, and from 7 to 6 when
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

## A disk cache

Blocks kept on disk are usually packed by a general-purpose compressor,
which finds bytes that repeat. A rate-distortion optimisation (RDO) pass
chooses each block again, after the encode, for its size after
compression as well as its error. Where a block can share more bytes with
the block before it or the block above for little extra error, it does.
On the textures here, the blocks came out 4 to 14% smaller after
Zstandard. Blocks that go straight to the GPU gain nothing from it.

RDO is still being tuned, so it needs the `unstable-rdo` feature. It
isn't covered by semantic versioning: the blocks it writes, how much
quality it trades, and its API may change, or go, in any release.
