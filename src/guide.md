
# For viewers and games

A program that streams textures and keeps them as BC7 has three choices
to make: the effort to encode with as textures load, how to make their
mip levels, and what to do with textures whose alpha is tested rather
than blended. The figures here are from one thread of a Zen 5 desktop,
on 44 textures from a virtual world's asset cache (58 megapixels, 18 of
them with alpha), and from the reference set of colour, normal and
material textures this crate is measured on.

## Which effort

| Effort | ns a block, AVX2 | ns a block, AVX-512 | A 1024 px texture, AVX2 | RGB PSNR, median | SSIMULACRA 2, median |
|---|---|---|---|---|---|
| [`Fastest`](crate::Effort::Fastest) | 82 | 53 | 5.3 ms | 50.3 dB | 91.3 |
| [`Faster`](crate::Effort::Faster) | 123 | 84 | 8.1 ms | 50.8 dB | 92.1 |
| [`Fast`](crate::Effort::Fast) | 156 | 100 | 10.2 ms | 51.3 dB | 92.2 |
| [`Default`](crate::Effort::Default) | 499 | 274 | 32.7 ms | 52.1 dB | 92.8 |

The scores are the medians over the 26 textures without alpha; the order
is the same on those with alpha and on the reference set.

- **`Fastest` for textures as they stream in.** It keeps the encode
  beside the decode: pnj2k's decode to BC7, with every mip level, takes
  1.31 times as long as its decode to RGBA8 of the same texture.
- **`Faster` when there is time to spare,** as on a thread that encodes
  again the textures in view: 1.5 times `Fastest`'s time for 0.5 dB.
- **`Fast` for blocks written once and loaded many times,** as in a disk
  cache ([below](#a-disk-cache), on making them smaller there).
- **`Default` for a build step,** where an asset is encoded once for
  everyone. [`Reference`](crate::Effort::Reference) takes milliseconds a
  block and is for measuring the others.

Every effort writes the same bytes on every instruction set and
platform, so blocks cached on one machine are the blocks another would
make. A program that encodes a band of rows at a time keeps the encoder's
working memory in a [`Scratch`](crate::Scratch) between calls
([`Encoder::encode_with`](crate::Encoder::encode_with)): a call of one
block then takes tens of nanoseconds rather than hundreds.

Two counts tell a program what it has after an encode, at about 10 ns a
block, and change no block.
[`Settings::with_threshold`](crate::Settings::with_threshold) counts the
blocks where a pixel decodes further from the image than the threshold
in a channel the metric weighs ([`Report::over`](crate::Report::over)), so
that a viewer can keep a texture whose BC7 would show as RGBA8: one viewer
does where more than 1% of a texture's blocks are over 16.
[`Settings::with_alpha_counts`](crate::Settings::with_alpha_counts) counts
the pixels with alpha 0, 255 and between
([`Report::alpha`](crate::Report::alpha)): a texture with none between is
a cutout, and one with none at 0 or between is opaque.

A viewer that keeps such textures as RGBA8, at four times their BC7's
memory, can have fewer of them: `Fastest` escalating to `Default`
([`Settings::with_escalation`](crate::Settings::with_escalation))
encodes again with `Default` only the blocks over the threshold, and
keeps each new block whose error is less. It takes 110 ns a block held to
AVX2 and 77 at AVX-512, against `Default`'s 499 and 274. Over the 44 and
the reference set, it left 11 textures with more than 1% of their blocks
over 16, against 15 at `Fastest` alone and 12 at `Default`.

## A disk cache

Blocks kept on disk are usually packed by a general compressor, which
finds bytes that repeat. [`Settings::with_rdo`](crate::Settings::with_rdo)
chooses each block again, after the encode, for its size after such a
compressor as well as its error: where a block can take more of the
bytes of the block before it or the block above for little error, it
does. Blocks that go straight to the GPU gain nothing by it.

| Effort | The 44 | Reference set | Reference set, decoded from JPEG 2000 |
|---|---|---|---|
| `Fastest` | 0.905 / 0.915 | 0.962 / 0.963 | 0.914 / 0.918 |
| `Faster` | 0.864 / 0.876 | 0.931 / 0.934 | 0.875 / 0.880 |
| `Fast` | 0.857 / 0.869 | 0.930 / 0.932 | 0.874 / 0.879 |
| `Default` | 0.866 / 0.876 | 0.936 / 0.938 | 0.882 / 0.888 |

Each figure is a set's blocks with the pass over the same without it,
first under the uniform metric, then under the perceptual metric with
data maps kept uniform. Each texture's blocks are packed as one frame at
Zstandard's level 3, and kept without the pass where that packs smaller
(as below). Each effort trades as much error as left its scores where
they stood beside the encoders it is measured against, under either
metric: `Fastest` less than the others, which trade alike, and every
metric takes its effort's trade. At its trade, `Fastest` gained in most
of its own scores, the pass finding blocks with less error than its own
search does. [`Reference`](crate::Effort::Reference) has no pass, and
writes the same blocks with the setting as without.

Normal maps take [`Rdo::NormalMap`](crate::Rdo::NormalMap): `Fastest`'s
trade at every effort. On the 32 normal maps it was measured on,
[`Rdo::Capped`](crate::Rdo::Capped) kept every score, but the margin of
the mean angle over the encoders measured against narrowed to 0.03° at
`Faster` and `Fast`, and steps of a code value at the edges between
smooth blocks, which lighting shows in a normal map, grew by about half.
At `Fastest`'s trade the margin stayed at 0.05° to 0.08° and the steps
grew by 5 to 14%; the maps came to 0.95 to 0.96 of their size without
the pass, against 0.92 under `Capped`. At `Fastest` the two are the same.

What the encode made is guarded: no block's error grows past the most of
twice its own, the mean error of its row's blocks and about 60 dB over
the block, so textures and maps the encode made nearly lossless can fall
towards 60 dB a block. Three the encode had made at 71 to 78 dB came to
58 to 65 dB, still above the encoders the efforts are measured against.
A row of blocks the encode made exact, every block of it, is left as it
is, so an image the encode made exact stays exact.

Each row of blocks is chosen below the row above it alone, so a program
that encodes a band of rows at a time writes the whole image's blocks
with [`Encoder::encode_below`](crate::Encoder::encode_below), giving each
band the last row of blocks of the band before.

It takes about 1.3 to 2.2 µs a block on one core, some 20 times
`Fastest`'s encode: run it where the cache is written, not on a frame.
With a threshold ([`Settings::with_threshold`](crate::Settings::with_threshold))
it moves no block over that the encode left within, and none further
over, so the count a viewer decides by holds.

A few textures pack larger instead: the pass models a compressor that
sees the block before and the block above, and a texture whose blocks
repeat ones further back can lose those repeats. Three to eight of the
86 did, the worst by 17%; keeping the smaller moved a set's total by
0.2% at most. A cache that must never grow encodes such a texture both
ways and keeps the smaller, for one more encode without the pass and one
more pack:

```
use pnblock::{Effort, Encoder, Pixels, Rdo, Settings};

/// The blocks of `pixels`, `width` by `height`, that pack smaller under
/// `pack`, a cache's own compressor: with the pass or without it.
fn smaller(
    pixels: Pixels<'_>,
    (width, height): (u32, u32),
    pack: impl Fn(&[u8]) -> Vec<u8>,
) -> Vec<u8> {
    let count = width.div_ceil(4) as usize * height.div_ceil(4) as usize;
    let settings = Settings::new(Effort::Fast);
    let mut plain = vec![0u8; 16 * count];
    let mut fewer = vec![0u8; 16 * count];
    Encoder::new(&settings).encode(pixels, &mut plain).unwrap();
    let report = Encoder::new(&settings.with_rdo(Rdo::Capped))
        .encode(pixels, &mut fewer)
        .unwrap();
    if report.rewritten() == 0 {
        return pack(&plain);
    }
    let (plain, fewer) = (pack(&plain), pack(&fewer));
    if fewer.len() < plain.len() { fewer } else { plain }
}
# let rgba = [0u8; 8 * 8 * 4];
# smaller(Pixels::rgba8(&rgba, 8, 8, 32), (8, 8), |bytes| bytes.to_vec());
```

Most caches can skip that and take the blocks with the pass.

## Box mips or wavelet mips

pnj2k's decode to BC7 makes each mip level below the first the rounded
mean of each two by two pixels of the level above (`MipFilter::Box`, its
default): a GPU's box mips. They look alike whatever made the first
level, and they are what pnj2k's `bc7::encode_image` makes from pixels,
so a texture made from a codestream and the same texture made from pixels
share their mips. The means are vector code: on 36 material textures of
1024 and 2048 pixels a side, lossless and lossy, a decode to BC7 with
every mip took 0.997 to 1.002 times as long as with wavelet mips, by
class.

A JPEG 2000 codestream also holds its image at each resolution its
transform makes, usually down to a 32nd of the whole, and the decode can
take the levels it has from those as it makes them (`MipFilter::Wavelet`).
They are the codec's own low-pass filter, sharper than a mean, with a
little ringing at hard edges. Each sample of a resolution sits on a pixel
of the level above, where a box mip's sits between two, so level `m` lies
(2^m - 1) / 2 pixels of the first level up and to the left of a box mip:
a quarter of its own pixel at level 1, nearly half by level 5. A renderer
that blends between levels shows detail moving a little as the level
changes. On those textures wavelet mips scored 30 to 50 dB against box
mips of the source, where BC7 took box mips to 40 to 59 dB; held to means
centred where the wavelet's samples sit, a lossy texture's deepest levels
rose from 22 to 39 dB. Below the codestream's lowest resolution, a level
is the mean of the one above with either filter.

## Alpha-tested textures

A mean thins a cutout. Level by level, the share of pixels that pass an
alpha test changes, so foliage, fences and hair fade or thicken in the
distance. On the 16 of those 40 textures with alpha, the levels of 16
pixels a side and more were up to 26 points from level 0's share passing
a test at 64, 128 or 192, with either filter.

pnj2k's `Mips::coverage(cutoff)` scales each level's alpha below the
first so that the share passing a test at `cutoff` is level 0's, as near
as a scale of its alpha can bring it: on those levels, within 2.8 points.
The smallest levels are as near as their few pixels allow. It costs 0.98
to 1.07 times a decode to BC7 without it (1.14 on a texture that decodes
in under a millisecond), and holds the levels below the first whole until
level 0 is done, a third more of level 0's RGBA8. Give it the cutoff the
renderer tests against, 128 for a test at one half, and leave it off for
alpha that is blended.

Set the cutoff, and the clear-colour switch below, from the material's
alpha mode alone, and only where its alpha is opacity. Alpha that is
data, such as gloss, an emissive mask or a specular map's environment
strength, must get neither: a cutoff of 128 raised a legacy normal map's
mean gloss at 16 pixels a side from 88 to 95, and an emissive mask's mean
at 32 pixels by 70%, and the switch leaves the colour of a mask's zeros,
which show, out of the threshold.

BC7 keeps alpha 0 and 255 exact in nearly every pixel. On the first
cache's 18 textures with alpha, `Fastest` and `Faster` moved 0.03% of all pixels off
an exact 255 and under 0.01% off an exact 0; `Fast` and `Default` moved
0.07 to 0.10% off 255 and 0.06 to 0.08% off 0. A threshold count tells
where a block's alpha moved further than a renderer can bear.

A texture's clear pixels often hold colour that nothing shows, whatever
the tool that made it left there. The threshold counts that colour as it
counts any other, so such a texture can count most of its blocks over and
be kept as RGBA8 for nothing: one of the 44 had 13,471 of its 16,384
blocks over 16 at `Fastest`, and 4 without its clear pixels' colour.
[`Settings::with_clear_colour_ignored`](crate::Settings::with_clear_colour_ignored)
holds a pixel whose alpha is 0 to the threshold in alpha alone, in
[`Report::over`](crate::Report::over) and for an escalation. It suits a
viewer that premultiplies alpha, or does not filter across clear pixels,
where their colour never shows; one that filters straight alpha shows it
at the edges of what it draws, and should leave it counted. Over the 44
and the reference set, it took the textures with more than 1% of their
blocks over 16 from 15 to 14 at `Fastest`, and from 11 to 10 escalating
to `Default`.
