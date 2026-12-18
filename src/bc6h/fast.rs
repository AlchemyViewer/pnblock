//! The fast decoder: a block's sixteen pixels in vector code, through
//! [`fearless_simd`], with no branch on what the block holds.
//!
//! Every mode goes down one path. What differs between modes (where each
//! field lies, the widths, the transform, the unquantizing) is in tables
//! this module derives from the format's own ([`tables`](super::tables))
//! when it is compiled, and a block picks its rows of them by its low five
//! bits. The steps, each of which gives what
//! [the reference](super::reference) gives:
//!
//! 1. **Fields.** The endpoints' twelve variables are gathered into 32-bit
//!    lanes, a lane each: red's E0 to E3, then green's, then blue's, then
//!    four spare lanes. A mode's fields fall into runs of bits that lie
//!    together in the block and in a variable, and a lane takes four runs:
//!    each is a shuffle that brings the run's four bytes of the block to
//!    the lane, a mask that keeps the run, and a shift (a multiplication
//!    by a power of two where a level has no shift by lane) that lifts it
//!    to its place, 8 bits up. Where a variable has
//!    more runs than four (up to seven, in a mode of one subset whose high
//!    bits are stored reversed, a bit at a time), the rest go to a spare
//!    lane, which a last shuffle adds to the variable's; the last spare
//!    lane is never used, and so zero, and every other lane adds it.
//! 2. **Endpoints.** In 16-bit lanes: the differences are sign-extended by
//!    `(x ^ s) - s`, with `s` the top bit of each one's width, E0 is added
//!    to them, and every endpoint is kept to EPB bits and, in the signed
//!    format, sign-extended from them the same way.
//! 3. **Unquantizing.** For EPB below 15 the section's
//!    `((x << 15) + 0x4000) >> (EPB - 1)` is `(2x + 1) << (15 - EPB)`, a
//!    multiplication and an addition by numbers of the mode's, and 0 and
//!    the largest values are taken apart by comparisons, the signed ones on
//!    their magnitude. Unsigned values are then offset by -0x8000, so that
//!    both formats' fit 16-bit signed lanes.
//! 4. **Pairs.** Each subset's pair of endpoints, a channel at a time, is
//!    four bytes; a subset's three, with a fourth pair for alpha, are a
//!    block of 16. Each pixel takes its subset's block, by a mask of each
//!    row's pixels from a table of the partitions.
//! 5. **Weights.** The indices, each anchor's missing bit put back as a
//!    zero by `x + (x & high)` (BC7's rows of `high`), are spread to a lane
//!    each and become pairs of weights `(64 - w, w)` from the format's
//!    table, as in BC7, looked up at `i` and at `i ^ (2^b - 1)`: the weights
//!    mirror each other.
//! 6. **Interpolation.** Each pair of endpoints times its pair of weights
//!    is one multiply-add of 16-bit lanes into a 32-bit one,
//!    `(64 - w) * e0 + w * e1`, then `+ 32 >> 6`, which packs to 16 bits
//!    exactly. The packing works within halves of 128 bits, as x86's
//!    does, and a row holds its pixels in the order that brings them out
//!    from left to right.
//! 7. **Scaling.** The section's final unquantization, in 16-bit lanes:
//!    `(i * 31) >> 6` is the high half of `i * 31 * 1024`, and `(|i| *
//!    31) >> 5` of `|i| * 31 * 2048`. The alpha pair is a constant that
//!    scales to 1.0, 0x3C00.
//!
//! A row of four pixels is a vector of 16 lanes, red, green, blue and alpha
//! a pixel: the row's half floats. Single floats come from them by the
//! processor's conversion where x86 has one (F16C, at AVX2 and AVX-512),
//! and by bit arithmetic elsewhere: both give every half's exact value.
//!
//! A block of a reserved mode takes a row of zeros for its fields, and so
//! decodes to zeros, with alpha 1.0.
//!
//! The scalar part of the work (the rows a block reads, and its indices as
//! a number of 64 bits) waits on one load after another, and
//! [the walk](crate::decode::walk) does it a block ahead of the vector
//! part.
//!
//! Only the scalar fallback runs the reference decoder instead
//! ([`vectors`](crate::level::vectors)). At x86's SSE2, below SSE4.2, each
//! shuffle of bytes takes a byte at a time, and the code still takes about
//! nine tenths of the reference's time. Unlike BC7's, its frame fits half
//! a main thread's stack there unoptimised.
//!
//! The steps' functions are inlined only when optimised: unoptimised, every
//! value of every kernel's every copy would have its own place in one
//! frame, which would then outgrow a main thread's stack.

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{
    Level, dispatch, i16x16, i16x32, i32x8, i32x16, u8x16, u8x32, u8x64, u16x16, u32x8, u32x16,
    u64x4,
};

use super::reference;
use super::tables::{FIELDS, MODES, PB};
use crate::bptc;
use crate::bptc::HIGH;
use crate::decode::walk::{self, Kernel};
use crate::level::vectors;
use crate::pixels::PixelFormat;

/// The runs of bits each lane gathers.
const SLOTS: usize = 4;

/// The first spare lane.
const SPARE: usize = 12;

/// The lane of `channel` of `endpoint`.
const fn lane(endpoint: usize, channel: usize) -> usize {
    4 * channel + endpoint
}

/// The 32-bit lane in which the fields of lane `lane` of the endpoints'
/// 16-bit lanes are gathered: the second four and the third four change
/// places, so that the 32-bit lanes pack to 16 bits in order within halves
/// of 128 bits ([`pack_in_halves`]).
const fn gathered(lane: usize) -> usize {
    match lane {
        4..8 => lane + 4,
        8..12 => lane - 4,
        _ => lane,
    }
}

/// What gathering a mode's fields takes, for sixteen 32-bit lanes, each
/// that of a lane of the endpoints by [`gathered`].
#[repr(C, align(64))]
struct Gather {
    /// For each of a lane's runs, the four bytes of the block it lies in.
    from: [[u8; 64]; SLOTS],
    /// The run's bits within those four bytes.
    mask: [[u32; 16]; SLOTS],
    /// The power of two that lifts the run to its place in the variable,
    /// 8 bits up.
    lift: [[u32; 16]; SLOTS],
    /// The same lift as a shift.
    shift: [[u32; 16]; SLOTS],
    /// Each lane's four bytes among the spare lanes': the spare lane that
    /// holds the variable's runs past the fourth, or the last, which holds
    /// none.
    borrow: [u8; 64],
}

/// Each of the block's first 82 bits as its variable and the variable's
/// bit, in order, for row `row` of [`MODES`]; and how many there are.
const fn bits_of(row: usize) -> ([u8; 82], [u8; 82], usize) {
    let (mut vars, mut bits) = ([0; 82], [0; 82]);
    let mut at = 0;
    let fields = FIELDS[row];
    let mut n = 0;
    while n < fields.len() {
        let field = fields[n];
        let mut k = 0;
        while k < field.len() {
            vars[at] = field.var;
            bits[at] = field.bit(k);
            at += 1;
            k += 1;
        }
        n += 1;
    }
    (vars, bits, at)
}

const fn gather(row: usize) -> Gather {
    let mut g = Gather {
        from: [[0; 64]; SLOTS],
        mask: [[0; 16]; SLOTS],
        lift: [[0; 16]; SLOTS],
        shift: [[0; 16]; SLOTS],
        borrow: [0; 64],
    };
    // Which spare lane each lane borrows, 15 for none, and how many runs
    // each lane has taken.
    let mut spare_of = [15; 16];
    let mut taken = [0; 16];
    let mut spares = 0;
    if row < MODES.len() {
        let (vars, bits, count) = bits_of(row);
        let mut at = 0;
        while at < count {
            let (var, first) = (vars[at], bits[at]);
            // The run: the bits from here on that go into the variable's
            // next bits.
            let mut len = 1;
            while at + len < count
                && vars[at + len] == var
                && bits[at + len] as usize == first as usize + len
            {
                len += 1;
            }
            if var > PB {
                let index = (var - PB - 1) as usize;
                let own = lane(index / 3, index % 3);
                let target = if taken[own] < SLOTS {
                    own
                } else {
                    if spare_of[own] == 15 {
                        spare_of[own] = SPARE + spares;
                        spares += 1;
                    }
                    spare_of[own]
                };
                assert!(taken[target] < SLOTS, "a variable takes at most two lanes");
                let slot = taken[target];
                taken[target] += 1;
                let (byte, shift) = (at / 8, at % 8);
                let place = gathered(target);
                let mut b = 0;
                while b < 4 {
                    g.from[slot][4 * place + b] = (byte + b) as u8;
                    b += 1;
                }
                g.mask[slot][place] = ((1u32 << len) - 1) << shift;
                g.shift[slot][place] = (first as usize + 8 - shift) as u32;
                g.lift[slot][place] = 1u32 << g.shift[slot][place];
            }
            at += len;
        }
    }
    assert!(spares < 4, "the last spare lane stays zero");
    let mut lane = 0;
    while lane < 16 {
        let from = 4 * (spare_of[lane] - SPARE);
        let mut b = 0;
        while b < 4 {
            g.borrow[4 * gathered(lane) + b] = (from + b) as u8;
            b += 1;
        }
        lane += 1;
    }
    g
}

/// A [`Gather`] for each row of [`MODES`], then the reserved modes' at 14,
/// and a 16th that no block reaches.
static GATHERS: [Gather; 16] = {
    let mut all = [const { gather(14) }; 16];
    let mut row = 0;
    while row < MODES.len() {
        all[row] = gather(row);
        row += 1;
    }
    all
};

/// What making a mode's endpoints from its fields takes, in sixteen 16-bit
/// lanes laid out as [`Gather`]'s, for one format.
#[repr(C, align(32))]
struct Ends {
    /// The top bit of each endpoint stored as a difference: what
    /// sign-extends it.
    sign: [u16; 16],
    /// All ones in each lane E0 is added to.
    base: [u16; 16],
    /// EPB's bits.
    keep: u16,
    /// EPB's top bit in the signed format, which sign-extends an endpoint
    /// once E0 is added; 0 in the unsigned.
    top_bit: u16,
    /// Unquantizing: a magnitude `x` becomes `x * scale + offset`, or
    /// `top` from `limit` up, or 0 at 0.
    scale: u16,
    offset: u16,
    limit: u16,
    top: u16,
}

const fn ends(row: usize, signed: bool) -> Ends {
    let mut e = Ends {
        sign: [0; 16],
        base: [0; 16],
        keep: 0,
        top_bit: 0,
        scale: 0,
        offset: 0,
        // A reserved block: every value is 0.
        limit: 0,
        top: 0,
    };
    if row >= MODES.len() {
        return e;
    }
    let m = &MODES[row];
    let epb = m.endpoint_bits as u32;
    let mut end = 1;
    while end < m.endpoints() {
        let mut channel = 0;
        while channel < 3 {
            if m.transformed {
                e.sign[lane(end, channel)] = 1 << (m.bits(end, channel) - 1);
                e.base[lane(end, channel)] = 0xFFFF;
            }
            channel += 1;
        }
        end += 1;
    }
    e.keep = ((1u32 << epb) - 1) as u16;
    e.top_bit = if signed { 1 << (epb - 1) } else { 0 };
    // `(2x + 1) << (15 - EPB)`, or x itself from the bits where the
    // section keeps it.
    let (scale, offset) = if epb >= 15 + signed as u32 {
        (1, 0)
    } else {
        (2 << (15 - epb), 1 << (15 - epb))
    };
    e.scale = scale;
    e.offset = offset;
    (e.limit, e.top) = match (signed, epb) {
        (false, _) => (((1u32 << epb) - 1) as u16, 0xFFFF),
        // Past any magnitude, which is at most 0x8000.
        (true, 16) => (0x8001, 0),
        (true, _) => ((1 << (epb - 1)) - 1, 0x7FFF),
    };
    e
}

/// [`Ends`] for each row of [`GATHERS`], unsigned and then signed.
static ENDS: [[Ends; 16]; 2] = {
    let mut all = [
        [const { ends(14, false) }; 16],
        [const { ends(14, true) }; 16],
    ];
    let mut row = 0;
    while row < MODES.len() {
        all[0][row] = ends(row, false);
        all[1][row] = ends(row, true);
        row += 1;
    }
    all
};

/// Each lane's E0, a channel to four lanes: the bytes of the first of
/// each four, in blocks of 16 bytes.
static FIRSTS: [u8; 32] = [
    0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9, 0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9,
];

/// The pair of alpha's ends: the value whose final scaling is 1.0, in each
/// format's offset. Unsigned: `(0x7BDF * 31) >> 6` is 0x3C00, and the value
/// is offset by 0x8000. Signed: `(0x3DF0 * 31) >> 5` is 0x3C00.
const ALPHA: [u16; 2] = [0x7BDF ^ 0x8000, 0x3DF0];

/// The endpoints' lanes, all ones, and the spare lanes, which take alpha.
static ENDPOINT_LANES: [u16; 16] = {
    let mut all = [0; 16];
    let mut lane = 0;
    while lane < SPARE {
        all[lane] = 0xFFFF;
        lane += 1;
    }
    all
};

/// The scalar part's reading of a block's first byte, for its low five
/// bits.
#[repr(C, align(8))]
struct Head {
    /// The block's row of [`GATHERS`] and [`ENDS`]: its mode's, or 14.
    row: u8,
    /// The partition's bits within the second half of the block, where
    /// there is one.
    partition_mask: u8,
    /// The first of the mode's partitions among [`SUBSETS`]' and
    /// [`HIGH`]'s rows: 1 with two subsets, 0 with one.
    shape: u8,
    /// Where the indices begin in the block's second half.
    indices: u8,
    /// The bit pixel 0's index lacks: the indices' width less one.
    anchor: u8,
    /// The row of [`HIGH`] for the indices' width.
    high: u8,
    /// The row of [`PLANES`] for the indices' width.
    plane: u8,
}

const fn head(low: usize) -> Head {
    let first = low as u8;
    let number = if first & 3 < 2 { first & 3 } else { first & 31 };
    let row = super::tables::MODES_BY_NUMBER[number as usize] as usize;
    // A reserved block reads as one of one subset; its fields are zeros.
    let two = row < MODES.len() && MODES[row].subsets() == 2;
    Head {
        row: row as u8,
        partition_mask: if two { 31 } else { 0 },
        shape: two as u8,
        indices: if two { 82 - 64 } else { 65 - 64 },
        anchor: if two { 2 } else { 3 },
        high: if two { 3 - 2 } else { 4 - 2 },
        plane: if two { 0 } else { 1 },
    }
}

/// A [`Head`] for each value of a block's low five bits.
static HEADS: [Head; 32] = {
    let mut all = [const { head(0) }; 32];
    let mut low = 1;
    while low < 32 {
        all[low] = head(low);
        low += 1;
    }
    all
};

/// The pixels of a row, from the left, in the order a row's vector holds
/// them, a block of 16 bytes each. A row's sums of 32 bits pack to 16 bits
/// within halves of 128 bits ([`pack_in_halves`]), which brings the order
/// back to the pixels'.
const ORDER: [usize; 4] = [0, 2, 1, 3];

/// The second subset's pixels of a row, for each partition: in the 16
/// bytes of each such pixel, all ones, the row's pixels in [`ORDER`]. The
/// first is one subset's, then BC6H's 32 partitions into two.
#[repr(C, align(64))]
struct Seconds([[[u8; 64]; 4]; 33]);

static SECONDS: Seconds = {
    let mut all = [[[0; 64]; 4]; 33];
    let mut partition = 0;
    while partition < 32 {
        let subset = bptc::partition(2, partition as u8);
        let mut row = 0;
        while row < 4 {
            let mut byte = 0;
            while byte < 64 {
                all[1 + partition][row][byte] = 0xFF * subset[4 * row + ORDER[byte / 16]];
                byte += 1;
            }
            row += 1;
        }
        partition += 1;
    }
    Seconds(all)
};

/// For each row of four pixels, each pixel's weights, `64 - w` and `w` in
/// 16-bit lanes, four times in its block of 16: the bytes of the 32-bit
/// lane that holds them in the pixel's block of [`weights`]' pairs, which
/// is the row's lane of every block.
static SPREAD: [[u8; 64]; 4] = {
    let mut all = [[0; 64]; 4];
    let mut row = 0;
    while row < 4 {
        let mut byte = 0;
        while byte < 64 {
            all[row][byte] = (4 * row + byte % 4) as u8;
            byte += 1;
        }
        row += 1;
    }
    all
};

/// What spreading a block's indices to pairs of weights takes, a 16-bit
/// lane a pixel. The indices are a number of 64 bits, twice in each
/// block of 16 bytes. The lanes are the pixels' in columns, the columns in
/// [`ORDER`] (lane `4 * b + y` is pixel `ORDER[b] + 4 * y`), so that once
/// the pairs widen to 32 bits, each block of 16 bytes holds a column, a
/// row's pixel in the lane of that row.
#[repr(C, align(32))]
struct Plane {
    /// The two bytes each pixel's index lies in.
    from: [u8; 32],
    /// The power of two that lifts the index to the lane's high byte.
    lift: [u16; 16],
    /// The index's bits there.
    mask: [u16; 16],
    /// The index's bits in the low byte, which turn a copy of it there
    /// into the index counted from the other end.
    flip: [u16; 16],
    /// The weights, in each block.
    weights: [u8; 32],
}

const fn plane(bits: usize) -> Plane {
    let mut p = Plane {
        from: [0; 32],
        lift: [0; 16],
        mask: [0; 16],
        flip: [0; 16],
        weights: [0; 32],
    };
    let mut lane = 0;
    while lane < 16 {
        let pixel = ORDER[lane / 4] + 4 * (lane % 4);
        let first = bits * pixel;
        // A byte of each block's own copy of the indices, and the next.
        let (byte, shift) = (first / 8, first % 8);
        p.from[2 * lane] = byte as u8;
        p.from[2 * lane + 1] = (byte + 1) as u8;
        p.lift[lane] = 1 << (8 - shift);
        p.mask[lane] = ((1 << bits) - 1) << 8;
        p.flip[lane] = (1 << bits) - 1;
        lane += 1;
    }
    let weights = bptc::weights(bits as u8);
    let mut index = 0;
    while index < weights.len() {
        p.weights[index] = weights[index];
        p.weights[16 + index] = weights[index];
        index += 1;
    }
    p
}

/// The indices of 3 bits (two subsets), then of 4 (one).
static PLANES: [Plane; 2] = [plane(3), plane(4)];

/// The scalar part of a block's decode: which rows of the tables it reads,
/// and its indices.
#[derive(Clone, Copy)]
struct Parsed {
    /// The row of [`GATHERS`] and [`ENDS`].
    row: usize,
    /// The entry of [`SECONDS`].
    shape: usize,
    /// The row of [`PLANES`].
    plane: usize,
    /// The indices, each within 64 bits, with the bit each anchor lacks
    /// put back as a zero.
    indices: u64,
}

/// The scalar part of decoding the block `bytes`. It waits on loads one
/// after another (the block, its [`Head`], then the row of [`HIGH`] for
/// its partition), so the walk does it a block ahead of the vector part.
#[inline(always)]
fn parse(bytes: &[u8; 16]) -> Parsed {
    let ([low, high], []) = bytes.as_chunks::<8>() else {
        unreachable!("sixteen bytes are two eights");
    };
    let (low, high) = (u64::from_le_bytes(*low), u64::from_le_bytes(*high));
    let head = &HEADS[(low & 31) as usize];
    // The partition is the block's bits 77 to 81.
    let partition = (high >> 13) as usize & usize::from(head.partition_mask);
    let shape = usize::from(head.shape) + partition;
    let tops = &HIGH[usize::from(head.high) & 3][shape & 255];
    let indices = high >> (head.indices & 63);
    let indices = indices.wrapping_add(indices & (!0 << (head.anchor & 63)));
    let indices = indices.wrapping_add(indices & tops[0]);
    Parsed {
        row: usize::from(head.row) & 15,
        shape: shape.min(32),
        plane: usize::from(head.plane) & 1,
        indices,
    }
}

/// The endpoints of the block `bytes`, whose scalar part is `parsed`, in
/// the signed format where `SIGNED` is set: sixteen 16-bit lanes laid out
/// as [`Gather`]'s, the unsigned format's offset by -0x8000, and alpha's
/// pair in the spare lanes.
#[cfg_attr(not(debug_assertions), inline(always))]
fn endpoints<S: Simd, const SIGNED: bool>(simd: S, bytes: &[u8; 16], parsed: Parsed) -> u16x16<S> {
    let g = &GATHERS[parsed.row];
    let block = u8x64::block_splat(u8x16::load_array_ref(simd, bytes));
    let mut fields = u32x16::splat(simd, 0);
    for slot in 0..SLOTS {
        let run: u32x16<S> = block
            .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &g.from[slot]))
            .bitcast();
        let run = run & u32x16::load_array_ref(simd, &g.mask[slot]);
        fields |= if shifts_by_lane(simd) {
            run << u32x16::load_array_ref(simd, &g.shift[slot])
        } else {
            run * u32x16::load_array_ref(simd, &g.lift[slot])
        };
    }
    let (_, high) = fields.bitcast::<u8x64<S>>().split();
    let (_, spare) = high.split();
    let borrowed: u32x16<S> = u8x64::block_splat(spare)
        .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &g.borrow))
        .bitcast();
    let (low, high) = ((fields | borrowed) >> 8).split();
    let x = narrow_in_halves(simd, low, high);

    let e = &ENDS[usize::from(SIGNED)][parsed.row];
    let sign = u16x16::load_array_ref(simd, &e.sign);
    let x = (x ^ sign) - sign;
    let base: u16x16<S> = x
        .bitcast::<u8x32<S>>()
        .swizzle_dyn_within_blocks(u8x32::load_array_ref(simd, &FIRSTS))
        .bitcast();
    let x = x + (base & u16x16::load_array_ref(simd, &e.base));
    let top_bit = u16x16::splat(simd, e.top_bit);
    let x = ((x & e.keep) ^ top_bit) - top_bit;

    let zero = u16x16::splat(simd, 0);
    let (magnitude, negative) = if SIGNED {
        let x: fearless_simd::i16x16<S> = x.bitcast();
        (
            x.abs().bitcast::<u16x16<S>>(),
            (x >> 15).bitcast::<u16x16<S>>(),
        )
    } else {
        (x, zero)
    };
    let value = magnitude * e.scale + e.offset;
    let value = magnitude.simd_eq(zero).select(zero, value);
    let value = magnitude
        .simd_ge(e.limit)
        .select(u16x16::splat(simd, e.top), value);
    let value = (value ^ negative) - negative;
    let lanes = u16x16::load_array_ref(simd, &ENDPOINT_LANES);
    let value = (value & lanes) | (u16x16::splat(simd, ALPHA[usize::from(SIGNED)]) & !lanes);
    if SIGNED {
        value
    } else {
        value ^ (lanes & 0x8000)
    }
}

/// Each pixel's pair of weights, `64 - w` and `w`, a byte each, in columns
/// from the top left.
#[cfg_attr(not(debug_assertions), inline(always))]
fn weights<S: Simd>(simd: S, parsed: Parsed) -> u8x32<S> {
    let p = &PLANES[parsed.plane];
    let indices: u8x32<S> = u64x4::splat(simd, parsed.indices).bitcast();
    let index: u16x16<S> = indices
        .swizzle_dyn_within_blocks(u8x32::load_array_ref(simd, &p.from))
        .bitcast();
    let index =
        (index * u16x16::load_array_ref(simd, &p.lift)) & u16x16::load_array_ref(simd, &p.mask);
    let index = (index | (index >> 8)) ^ u16x16::load_array_ref(simd, &p.flip);
    u8x32::load_array_ref(simd, &p.weights).swizzle_dyn_within_blocks(index.bitcast::<u8x32<S>>())
}

/// The interpolation's last step and the section's final unquantization,
/// for a row's sums `(64 - w) * e0 + w * e1` in the format's offset: the
/// bits of half floats.
///
/// `+ 32 >> 6` gives a value of 16 bits, offset by -0x8000 in the unsigned
/// format, which packs exactly. The scaling by 31/64 of the unsigned or
/// 31/32 of the signed magnitude is then the high half of a product by 31
/// times 1024 or 2048.
///
/// The sign is put back only on a magnitude that scales to more than zero,
/// as in the reference decoder: so -1, the one negative value that scales
/// to zero, gives +0. A comparison with -1 finds the values below it beside
/// the product rather than after it.
#[inline(always)]
fn finish<S: Simd, const SIGNED: bool>(simd: S, sums: i32x16<S>) -> u16x16<S> {
    let (low, high) = ((sums + 32) >> 6).split();
    let value = pack_in_halves(simd, low, high);
    if SIGNED {
        let magnitude = value.abs().bitcast::<u16x16<S>>();
        let sign = value
            .simd_lt(fearless_simd::i16x16::splat(simd, -1))
            .select(u16x16::splat(simd, 0x8000), u16x16::splat(simd, 0));
        high_product(magnitude, 31 << 11) | sign
    } else {
        high_product(value.bitcast::<u16x16<S>>() ^ 0x8000, 31 << 10)
    }
}

/// Each lane of `a` and of `b` to 16 bits, saturated, a half of 128 bits
/// at a time: the first half's four lanes of `a`, then of `b`, then the
/// second half's of each, as x86's packing instructions give them, which
/// do not cross the halves.
#[inline(always)]
fn pack_in_halves<S: Simd>(simd: S, a: i32x8<S>, b: i32x8<S>) -> i16x16<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx2().is_some() {
        return x86::pack(simd, a, b);
    }
    let ((a0, a1), (b0, b1)) = (a.split(), b.split());
    simd.saturating_narrow_i32x8(a0.combine(b0), a1.combine(b1))
}

/// Each lane of `a` and of `b`, all below 2^16, to 16 bits, in the order of
/// [`pack_in_halves`].
#[inline(always)]
fn narrow_in_halves<S: Simd>(simd: S, a: u32x8<S>, b: u32x8<S>) -> u16x16<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx2().is_some() {
        return x86::pack_unsigned(simd, a, b);
    }
    let _ = simd;
    let ((a0, a1), (b0, b1)) = (a.split(), b.split());
    a0.combine(b0).narrow(a1.combine(b1))
}

/// Whether `simd` shifts each 32-bit lane by its own count in one
/// instruction, as x86's from AVX2 do: elsewhere a multiplication by a
/// power of two is quicker.
#[inline(always)]
fn shifts_by_lane<S: Simd>(simd: S) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx2().is_some() {
        return true;
    }
    let _ = simd;
    false
}

/// The high half of each lane of `x` times `by`.
#[inline(always)]
fn high_product<S: Simd>(x: u16x16<S>, by: u16) -> u16x16<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if x.simd.level().as_sse4_2().is_some() {
        return x86::high_product(x, by);
    }
    let (low, high) = x.widening_mul(u16x16::splat(x.simd, by));
    (low >> 16).narrow(high >> 16)
}

/// The rows of the block `bytes`, whose scalar part is `parsed`, in the
/// signed format where `SIGNED` is set: four pixels a vector, as the bits
/// of half floats, red, green, blue and alpha.
#[cfg_attr(not(debug_assertions), inline(always))]
fn texels<S: Simd, const SIGNED: bool>(
    simd: S,
    bytes: &[u8; 16],
    parsed: Parsed,
) -> [u16x16<S>; 4] {
    let ends = endpoints::<S, SIGNED>(simd, bytes, parsed);
    // A subset's pairs, red's, green's, blue's and alpha's: the first
    // subset's in the lanes of E0 and E1, the second's in those of E2 and
    // E3.
    let (low, high) = ends.bitcast::<u32x8<S>>().split();
    let first = u8x64::block_splat(low.unzip_low(high).bitcast::<u8x16<S>>());
    let second = u8x64::block_splat(low.unzip_high(high).bitcast::<u8x16<S>>());
    let apart = first ^ second;
    let seconds = &SECONDS.0[parsed.shape];

    // Each pixel's weights in a 32-bit lane: a column of the block to
    // each block of 16 bytes.
    let (low, high) = weights(simd, parsed).widen();
    let weights = low.combine(high).bitcast::<u8x64<S>>();
    [
        row::<S, SIGNED>(simd, first, apart, &seconds[0], weights, 0),
        row::<S, SIGNED>(simd, first, apart, &seconds[1], weights, 1),
        row::<S, SIGNED>(simd, first, apart, &seconds[2], weights, 2),
        row::<S, SIGNED>(simd, first, apart, &seconds[3], weights, 3),
    ]
}

/// Row `row` of a block, from its first subset's pairs `first`, the bits
/// in which the second's differ, `apart`, the row's pixels of the second
/// subset `second` (a row of [`SECONDS`]), and the pixels' weights
/// `weights`, a column to a block. Its pixels are in [`ORDER`] until the
/// sums pack.
#[cfg_attr(not(debug_assertions), inline(always))]
fn row<S: Simd, const SIGNED: bool>(
    simd: S,
    first: u8x64<S>,
    apart: u8x64<S>,
    second: &[u8; 64],
    weights: u8x64<S>,
    row: usize,
) -> u16x16<S> {
    let pairs = first ^ (apart & u8x64::load_array_ref(simd, second));
    let weights = weights.swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &SPREAD[row]));
    let sums = pairs
        .bitcast::<i16x32<S>>()
        .pairwise_dot_product(weights.bitcast::<i16x32<S>>());
    finish::<S, SIGNED>(simd, sums)
}

/// A row's single floats, from its half floats: each half's exact value.
#[cfg_attr(not(debug_assertions), inline(always))]
fn singles<S: Simd>(halves: u16x16<S>) -> u8x64<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if halves.simd.level().as_avx2().is_some() {
        let (low, high) = halves.split();
        return x86::singles(halves.simd, low)
            .combine(x86::singles(halves.simd, high))
            .bitcast();
    }
    let (low, high) = halves.widen();
    let row = low.combine(high);
    let sign = (row & 0x8000) << 16;
    let magnitude = row & 0x7FFF;
    // A normal half: the exponent's bias moves from 15 to 127.
    let normal = (magnitude << 13) + ((127 - 15) << 23);
    // Infinity and the NaNs: the exponent's top, and a NaN made quiet.
    let normal = magnitude
        .simd_ge(0x7C00)
        .select(normal + ((127 - 15) << 23), normal);
    let normal = magnitude
        .simd_gt(0x7C00)
        .select(normal | 0x0040_0000, normal);
    // Below the least normal half: `magnitude * 2^-24`, a normal single,
    // and exact.
    let small = (magnitude
        .bitcast::<i32x16<S>>()
        .to_float::<fearless_simd::f32x16<S>>()
        * (1.0 / 16_777_216.0))
        .bitcast::<u32x16<S>>();
    let bits = magnitude.simd_lt(0x400).select(small, normal);
    (bits | sign).bitcast()
}

/// The conversion of half floats by F16C, which every x86 level from AVX2
/// up has.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::{
        __m128i, __m256, __m256i, _mm_mulhi_epu16, _mm_set1_epi16, _mm256_cvtph_ps,
        _mm256_mulhi_epu16, _mm256_packs_epi32, _mm256_packus_epi32, _mm256_set1_epi16,
    };
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{
        __m128i, __m256, __m256i, _mm_mulhi_epu16, _mm_set1_epi16, _mm256_cvtph_ps,
        _mm256_mulhi_epu16, _mm256_packs_epi32, _mm256_packus_epi32, _mm256_set1_epi16,
    };

    use fearless_simd::prelude::*;
    use fearless_simd::{f32x8, i16x16, i32x8, u16x8, u16x16, u32x8};

    fearless_simd::kernel!(
        #[inline(always)]
        fn packs(token: Avx2, a: __m256i, b: __m256i) -> __m256i {
            let _ = token;
            _mm256_packs_epi32(a, b)
        }
    );

    fearless_simd::kernel!(
        #[inline(always)]
        fn packus(token: Avx2, a: __m256i, b: __m256i) -> __m256i {
            let _ = token;
            _mm256_packus_epi32(a, b)
        }
    );

    /// [`pack_in_halves`](super::pack_in_halves) for a token that has AVX2:
    /// the caller has asked it.
    #[inline(always)]
    pub(super) fn pack<S: Simd>(simd: S, a: i32x8<S>, b: i32x8<S>) -> i16x16<S> {
        let Some(token) = simd.level().as_avx2() else {
            unreachable!("the caller found AVX2");
        };
        packs(token, a.into(), b.into()).simd_into(simd)
    }

    /// [`narrow_in_halves`](super::narrow_in_halves) for a token that has
    /// AVX2: the caller has asked it.
    #[inline(always)]
    pub(super) fn pack_unsigned<S: Simd>(simd: S, a: u32x8<S>, b: u32x8<S>) -> u16x16<S> {
        let Some(token) = simd.level().as_avx2() else {
            unreachable!("the caller found AVX2");
        };
        packus(token, a.into(), b.into()).simd_into(simd)
    }

    fearless_simd::kernel!(
        #[inline(always)]
        fn high_256(token: Avx2, x: __m256i, by: i16) -> __m256i {
            let _ = token;
            _mm256_mulhi_epu16(x, _mm256_set1_epi16(by))
        }
    );

    fearless_simd::kernel!(
        #[inline(always)]
        fn high_128(token: Sse4_2, x: __m128i, by: i16) -> __m128i {
            let _ = token;
            _mm_mulhi_epu16(x, _mm_set1_epi16(by))
        }
    );

    /// The high half of each lane of `x` times `by`, for a token that has
    /// SSE4.2: the caller has asked it.
    #[inline(always)]
    pub(super) fn high_product<S: Simd>(x: u16x16<S>, by: u16) -> u16x16<S> {
        let simd = x.simd;
        let by = by.cast_signed();
        if let Some(token) = simd.level().as_avx2() {
            return high_256(token, x.into(), by).simd_into(simd);
        }
        let Some(token) = simd.level().as_sse4_2() else {
            unreachable!("the caller found SSE4.2");
        };
        let (low, high) = x.split();
        let low: u16x8<S> = high_128(token, low.into(), by).simd_into(simd);
        let high: u16x8<S> = high_128(token, high.into(), by).simd_into(simd);
        low.combine(high)
    }

    fearless_simd::kernel!(
        #[inline(always)]
        fn convert(token: Avx2, halves: __m128i) -> __m256 {
            let _ = token;
            _mm256_cvtph_ps(halves)
        }
    );

    /// The single floats of eight half floats.
    #[inline(always)]
    pub(super) fn singles<S: Simd>(simd: S, halves: u16x8<S>) -> f32x8<S> {
        let Some(token) = simd.level().as_avx2() else {
            unreachable!("the caller found AVX2");
        };
        convert(token, halves.into()).simd_into(simd)
    }
}

/// BC6H's kernel for [the walk](walk::image), to half floats.
#[derive(Clone, Copy)]
struct Halves<const SIGNED: bool>;

impl<const SIGNED: bool> Kernel<16, 32> for Halves<SIGNED> {
    type Parsed = Parsed;
    type Row<S: Simd> = u8x32<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> Parsed {
        parse(bytes)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], parsed: Parsed) -> [u8x32<S>; 4] {
        let [row0, row1, row2, row3] = texels::<S, SIGNED>(simd, bytes, parsed);
        [
            row0.bitcast(),
            row1.bitcast(),
            row2.bitcast(),
            row3.bitcast(),
        ]
    }

    #[inline(always)]
    fn store<S: Simd>(row: u8x32<S>, out: &mut [u8; 32]) {
        row.store_array(out);
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &u8x32<S>) -> &[u8; 32] {
        row.as_array()
    }
}

/// BC6H's kernel for [the walk](walk::image), to single floats.
#[derive(Clone, Copy)]
struct Singles<const SIGNED: bool>;

impl<const SIGNED: bool> Kernel<16, 64> for Singles<SIGNED> {
    type Parsed = Parsed;
    type Row<S: Simd> = u8x64<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> Parsed {
        parse(bytes)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], parsed: Parsed) -> [u8x64<S>; 4] {
        let [row0, row1, row2, row3] = texels::<S, SIGNED>(simd, bytes, parsed);
        [singles(row0), singles(row1), singles(row2), singles(row3)]
    }

    #[inline(always)]
    fn store<S: Simd>(row: u8x64<S>, out: &mut [u8; 64]) {
        row.store_array(out);
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &u8x64<S>) -> &[u8; 64] {
        row.as_array()
    }
}

/// Decodes the rows of blocks `blocks` into `out`, as [`reference::image`]
/// does.
#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "an image and its format")]
fn decode<S: Simd>(
    simd: S,
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    signed: bool,
    pixels: PixelFormat,
) {
    match (pixels == PixelFormat::Rgba32f, signed) {
        (false, false) => walk::image(simd, Halves::<false>, blocks, width, height, out, stride),
        (false, true) => walk::image(simd, Halves::<true>, blocks, width, height, out, stride),
        (true, false) => walk::image(simd, Singles::<false>, blocks, width, height, out, stride),
        (true, true) => walk::image(simd, Singles::<true>, blocks, width, height, out, stride),
    }
}

/// Decodes `blocks`, rows of them from the top, of the signed format where
/// `signed` is set, into the `width` by `height` pixels of `out`, whose
/// rows are `stride` bytes apart, with `level`'s instruction set. The
/// caller has checked the sizes, and that `pixels` is
/// [`PixelFormat::Rgba16f`] or [`PixelFormat::Rgba32f`].
#[expect(clippy::too_many_arguments, reason = "an image and its format")]
pub(crate) fn image(
    level: Level,
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    signed: bool,
    pixels: PixelFormat,
) {
    if !vectors(level) {
        return reference::image(blocks, width, height, out, stride, signed, pixels);
    }
    dispatch!(level, simd => decode(simd, blocks, width, height, out, stride, signed, pixels));
}
