
With the feature,
[`Settings::with_rdo`](crate::bc7::Settings::with_rdo) adds the pass.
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
