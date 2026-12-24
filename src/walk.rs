//! The walk every format's decoder shares: an image's blocks in bands of
//! four rows of pixels, from the top. A format brings a kernel that
//! decodes one block, and the walk places what it gives: the blocks
//! wholly inside the image a row of four pixels to a store, and those the
//! right or the bottom edge cuts a pixel row at a time, the part inside
//! the image only.
//!
//! The vector walk, [`image`], takes its kernel as a [`Kernel`], a trait
//! whose methods are inlined into it, and never as closures. A closure
//! that holds vector code is built for the build's target, not for the
//! level the walk was dispatched to, so its every vector operation would
//! be a call. The reference walk, [`reference()`], has no vector code, and
//! takes its decoder of a block as a function.

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, u8x16, u64x2};

use crate::pixels::Rows;

/// A format's decoder of one block in vector code, as [`image`] drives
/// it, for blocks of `BLOCK` bytes and rows of four pixels of `ROW` bytes:
/// four times the bytes a pixel takes in the output.
///
/// A block's decode is in two parts. The scalar part reads what the
/// vector part needs from the block's bytes, often through a chain of
/// loads that each wait on the one before; the walk does it a block
/// ahead, so that the vector part of a block starts on what is already
/// there and the processor has the next block's chain to work on
/// meanwhile. The vector part makes the block's four rows of pixels.
pub(crate) trait Kernel<const BLOCK: usize, const ROW: usize>: Copy {
    /// What the scalar part of a block's decode gives the vector part.
    type Parsed: Copy;

    /// A row of a block's four pixels, as the vector part gives it.
    type Row<S: Simd>: Copy;

    /// The scalar part of decoding the block `bytes`.
    fn parse(self, bytes: &[u8; BLOCK]) -> Self::Parsed;

    /// The vector part: the four rows of the block `bytes`, from the top,
    /// whose scalar part is `parsed`.
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; BLOCK], parsed: Self::Parsed)
    -> [Self::Row<S>; 4];

    /// Writes `row`'s four pixels to `out`.
    fn store<S: Simd>(row: Self::Row<S>, out: &mut [u8; ROW]);

    /// `row`'s four pixels, for a block the image's edge cuts.
    fn bytes<S: Simd>(row: &Self::Row<S>) -> &[u8; ROW];
}

/// Decodes `blocks`, rows of them from the top, into the `width` by
/// `height` pixels of `out`, whose rows lie as `rows` says, with
/// `kernel` and `simd`'s instruction set. The caller has checked the
/// sizes.
#[inline(always)]
pub(crate) fn image<S: Simd, K: Kernel<BLOCK, ROW>, const BLOCK: usize, const ROW: usize>(
    simd: S,
    kernel: K,
    blocks: &[[u8; BLOCK]],
    width: usize,
    height: usize,
    out: &mut [u8],
    rows: Rows,
) {
    // The blocks across the image, and those of them wholly inside it.
    let (across, whole) = (width.div_ceil(4), width / 4);
    for (band, blocks) in blocks.chunks_exact(across).enumerate() {
        let top = 4 * band;
        let lines = (height - top).min(4);
        if lines < 4 {
            // The bottom edge: every block is cut.
            for (n, bytes) in blocks.iter().enumerate() {
                let inside = [(width - 4 * n).min(4), lines];
                cut(simd, kernel, bytes, out, rows, [ROW * n, top], inside);
            }
            continue;
        }
        // The four lines as the buffer has them, and then as the image has.
        let four = &mut out[rows.band(top, 4)..];
        let (line0, rest) = four.split_at_mut(rows.stride);
        let (line1, rest) = rest.split_at_mut(rows.stride);
        let (line2, line3) = rest.split_at_mut(rows.stride);
        let [line0, line1, line2, line3] = if rows.flipped {
            [line3, line2, line1, line0]
        } else {
            [line0, line1, line2, line3]
        };
        let (out0, _) = line0[..ROW * whole].as_chunks_mut::<ROW>();
        let (out1, _) = line1[..ROW * whole].as_chunks_mut::<ROW>();
        let (out2, _) = line2[..ROW * whole].as_chunks_mut::<ROW>();
        let (out3, _) = line3[..ROW * whole].as_chunks_mut::<ROW>();
        // Each block's scalar part is done a block ahead: the next block's
        // goes before this one's vector part, which then waits on none of
        // its own loads. The last block of a band parses itself again.
        let mut next = kernel.parse(&blocks[0]);
        for (n, ((((bytes, out0), out1), out2), out3)) in blocks
            .iter()
            .zip(out0)
            .zip(out1)
            .zip(out2)
            .zip(out3)
            .enumerate()
        {
            let parsed = next;
            next = kernel.parse(blocks.get(n + 1).unwrap_or(bytes));
            let [row0, row1, row2, row3] = kernel.rows(simd, bytes, parsed);
            K::store(row0, out0);
            K::store(row1, out1);
            K::store(row2, out2);
            K::store(row3, out3);
        }
        if whole < across {
            // The right edge.
            let inside = [width - 4 * whole, 4];
            cut(
                simd,
                kernel,
                &blocks[whole],
                out,
                rows,
                [ROW * whole, top],
                inside,
            );
        }
    }
}

/// Decodes one block that reaches past the image's edge: the first
/// `pixels` of its first `lines` rows, to `at` bytes into each of the image's
/// rows from the row `top`.
#[inline(always)]
fn cut<S: Simd, K: Kernel<BLOCK, ROW>, const BLOCK: usize, const ROW: usize>(
    simd: S,
    kernel: K,
    bytes: &[u8; BLOCK],
    out: &mut [u8],
    rows: Rows,
    [at, top]: [usize; 2],
    [pixels, lines]: [usize; 2],
) {
    let four = kernel.rows(simd, bytes, kernel.parse(bytes));
    let inside = ROW / 4 * pixels;
    for (line, row) in four.iter().enumerate().take(lines) {
        let from = rows.start(top + line) + at;
        out[from..from + inside].copy_from_slice(&K::bytes(row)[..inside]);
    }
}

/// Decodes `blocks`, rows of them from the top, into the `width` by
/// `height` pixels of `out`, whose rows lie as `rows` says, a block
/// and a pixel at a time: `texels` gives a block's sixteen pixels, in rows
/// from the top left, `PIXEL` bytes each as the output has them. The
/// caller has checked the sizes.
pub(crate) fn reference<const BLOCK: usize, const PIXEL: usize>(
    blocks: &[[u8; BLOCK]],
    width: usize,
    height: usize,
    out: &mut [u8],
    rows: Rows,
    texels: impl Fn(&[u8; BLOCK]) -> [[u8; PIXEL]; 16],
) {
    let across = width.div_ceil(4);
    for (n, bytes) in blocks.iter().enumerate() {
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let texels = texels(bytes);
        // The pixels of an edge block that lie outside the image are not
        // written.
        for y in top..height.min(top + 4) {
            for x in left..width.min(left + 4) {
                let at = rows.start(y) + PIXEL * x;
                out[at..at + PIXEL].copy_from_slice(&texels[4 * (y - top) + (x - left)]);
            }
        }
    }
}

/// Decodes `blocks`, rows of them from the top, into the `width` by
/// `height` pixels of `out`, whose rows lie as `rows` says, with
/// `kernel` at `level`'s instruction set: each kernel is dispatched on its
/// own, so that an unoptimised build's frame holds one kernel's values.
pub(crate) fn run<K: Kernel<BLOCK, ROW>, const BLOCK: usize, const ROW: usize>(
    level: Level,
    kernel: K,
    blocks: &[u8],
    width: usize,
    height: usize,
    out: &mut [u8],
    rows: Rows,
) {
    let (blocks, _) = blocks.as_chunks::<BLOCK>();
    dispatch!(level, simd => image(simd, kernel, blocks, width, height, out, rows));
}

/// A block of eight bytes in the low half of a vector of sixteen, and
/// again in the high half.
#[inline(always)]
pub(crate) fn block8<S: Simd>(simd: S, bytes: &[u8; 8]) -> u8x16<S> {
    u64x2::splat(simd, u64::from_le_bytes(*bytes)).bitcast()
}
