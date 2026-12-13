//! The fast decoder: a block's sixteen pixels in vector code, through
//! [`fearless_simd`], with no branch on what the block holds but one where
//! vectors are 128 bits.
//!
//! Every mode goes down one path. What differs between modes (where a
//! field lies, how wide it is, how many subsets) is in tables this module
//! derives from the format's own ([`tables`](crate::tables)) when it is
//! compiled, and a block picks its rows of them by its first byte. The
//! steps, each of which gives what [the reference](crate::reference)
//! gives:
//!
//! 1. **Endpoints.** Each stored channel of each endpoint is at most eight
//!    bits within two neighbouring bytes of the block. A shuffle brings
//!    those two bytes to a 16-bit lane, a mask keeps the field, and a
//!    multiplication by a power of two lifts it to the top of the lane,
//!    which is a left shift by a count of the lane's own. The P-bit comes
//!    the same way from its byte. To fill the low bits with the top ones
//!    the value `v`, moved to the lane's low byte, is multiplied by
//!    `256 + 2^(8 - p)` for a precision of `p` bits: the high byte of the
//!    product is `v + (v >> p)`, and the product cannot carry out of the
//!    lane, because the low `8 - p` bits of `v` are zero and so
//!    `v <= 256 - 2^(8 - p)`. A mode that stores no alpha has 255, made
//!    from the mode's own bit in the first byte, which is always set.
//! 2. **Indices.** A set of indices lies within 64 bits. The bit each
//!    anchor lacks is put back as a zero by `x + (x & high)`, with `high`
//!    the bits from the missing one up, which doubles those bits and so
//!    shifts them left by one; what is above the indices falls off the
//!    top. The anchors are taken in rising order, so each is where the
//!    specification's sum of widths puts it. The indices are then spread
//!    to a lane each as the endpoints were.
//! 3. **Weights.** Each index `i` of `b` bits becomes the pair of bytes
//!    `(64 - w, w)`, looked up at `i ^ (2^b - 1)` and at `i`: the weights
//!    mirror each other, `w[2^b - 1 - i] = 64 - w[i]`.
//! 4. **Interpolation.** Each pixel's pair of endpoints is looked up by
//!    its subset, and the pair's products with the pair of weights are
//!    summed: `(64 - w) * e0 + w * e1`, at most 64 * 255, then the
//!    specification's `+ 32 >> 6`.
//! 5. **Order.** A last shuffle of each pixel's four bytes does the
//!    rotation and the output's channel order together.
//!
//! A reserved block, whose first byte is 0, takes a row of zeros for its
//! mode and so decodes to zeros.
//!
//! The scalar part of the work (the rows a block reads, and its indices
//! as two numbers of 64 bits) waits on one load after another, and is done
//! a block ahead of the vector part: a block's vector part then starts on
//! what is already there, and the processor has the next block's chain of
//! loads to work on meanwhile.
//!
//! Where vectors are 128 bits (SSE4.2, NEON and WebAssembly's SIMD), a
//! block of one subset (modes 4 to 6, most of the blocks of most textures)
//! takes a shorter way to its pairs of endpoints: its eight endpoints in
//! one vector, and each channel's pair spread to every pixel by one
//! shuffle, where the one path works on 32 lanes, room for three subsets'
//! 24, in four vectors and gathers each pixel's by its subset. With vectors
//! of 256 bits and more the shorter way saves too few instructions to pay
//! for the branch. Of the 128-bit levels, only SSE4.2's gain has been
//! timed.
//!
//! Two levels run the reference decoder instead, being slower at this
//! than it is: the scalar fallback, which a target without SIMD has, and
//! x86 below SSE4.2. The shuffle of bytes the code is built on came with
//! SSSE3, and the levels have none between SSE2 and SSE4.2.

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, u8x16, u8x32, u8x64, u16x8, u16x16, u16x32, u64x8};

use crate::pixels::PixelFormat;
use crate::reference;
use crate::tables::{self, LAYOUTS, MODES};

/// What decoding a block of one mode takes. The vectors are four blocks
/// of eight 16-bit lanes: a block a channel, red to alpha, and a lane an
/// endpoint, the subset's number twice plus the end.
#[repr(C, align(64))]
struct ModeRow {
    /// The two bytes of the block each lane's field lies in.
    field_from: [u8; 64],
    /// The field's bits within those two bytes.
    field_mask: [u16; 32],
    /// The power of two that lifts the field to the lane's top.
    field_lift: [u16; 32],
    /// The byte of the block each lane's P-bit lies in, twice.
    p_from: [u8; 64],
    /// The P-bit within the low byte.
    p_mask: [u16; 32],
    /// What takes the P-bit to under the field.
    p_lift: [u16; 32],
    /// `256 + 2^(8 - p)` for each lane's precision `p`, or 256 at eight
    /// bits.
    widen: [u16; 32],
}

const fn mode_row(number: usize) -> ModeRow {
    let mut row = ModeRow {
        field_from: [0; 64],
        field_mask: [0; 32],
        field_lift: [0; 32],
        p_from: [0; 64],
        p_mask: [0; 32],
        p_lift: [0; 32],
        widen: [0; 32],
    };
    if number >= 8 {
        // The reserved first byte, and the rows no first byte reaches.
        return row;
    }
    let (m, at) = (&MODES[number], &LAYOUTS[number]);
    let mut channel = 0;
    while channel < 4 {
        let width = m.channel_bits(channel) as u32;
        let mut endpoint = 0;
        while endpoint < m.endpoints() {
            let lane = 8 * channel + endpoint;
            if width == 0 {
                // No alpha is stored: 255, from the mode's bit.
                row.p_mask[lane] = 1 << number;
                row.p_lift[lane] = 0xFF << (8 - number);
                row.widen[lane] = 256;
            } else {
                let first = at.endpoint(m, channel, endpoint) as u32;
                let (byte, shift) = ((first / 8) as u8, first % 8);
                row.field_from[2 * lane] = byte;
                row.field_from[2 * lane + 1] = byte + 1;
                row.field_mask[lane] = (((1 << width) - 1) << shift) as u16;
                row.field_lift[lane] = 1 << (16 - shift - width);
                let mut precision = width;
                if m.has_p_bits() {
                    let bit = at.p_bits as u32 + m.p_bit_of(endpoint) as u32;
                    row.p_from[2 * lane] = (bit / 8) as u8;
                    row.p_from[2 * lane + 1] = (bit / 8) as u8;
                    row.p_mask[lane] = 1 << (bit % 8);
                    row.p_lift[lane] = 1 << (15 - width - bit % 8);
                    precision += 1;
                }
                row.widen[lane] = if precision < 8 {
                    256 + (1 << (8 - precision))
                } else {
                    256
                };
            }
            endpoint += 1;
        }
        channel += 1;
    }
    row
}

/// A row for each mode, the reserved one's at 8. Sixteen rows, so that a
/// masked number is always one of them.
static MODE_ROWS: [ModeRow; 16] = {
    let mut rows = [const { mode_row(8) }; 16];
    let mut number = 0;
    while number < 8 {
        rows[number] = mode_row(number);
        number += 1;
    }
    rows
};

/// What decoding the endpoints of a block of one subset takes: a
/// [`ModeRow`]'s first subset, a lane an endpoint, two to a channel.
#[repr(C, align(16))]
struct OneRow {
    field_from: [u8; 16],
    field_mask: [u16; 8],
    field_lift: [u16; 8],
    p_from: [u8; 16],
    p_mask: [u16; 8],
    p_lift: [u16; 8],
    widen: [u16; 8],
}

const fn one_row(number: usize) -> OneRow {
    let all = mode_row(number);
    let mut row = OneRow {
        field_from: [0; 16],
        field_mask: [0; 8],
        field_lift: [0; 8],
        p_from: [0; 16],
        p_mask: [0; 8],
        p_lift: [0; 8],
        widen: [0; 8],
    };
    let mut lane = 0;
    while lane < 8 {
        // Channel `lane / 2`'s end `lane % 2`.
        let from = 8 * (lane / 2) + lane % 2;
        row.field_from[2 * lane] = all.field_from[2 * from];
        row.field_from[2 * lane + 1] = all.field_from[2 * from + 1];
        row.field_mask[lane] = all.field_mask[from];
        row.field_lift[lane] = all.field_lift[from];
        row.p_from[2 * lane] = all.p_from[2 * from];
        row.p_from[2 * lane + 1] = all.p_from[2 * from + 1];
        row.p_mask[lane] = all.p_mask[from];
        row.p_lift[lane] = all.p_lift[from];
        row.widen[lane] = all.widen[from];
        lane += 1;
    }
    row
}

/// A [`OneRow`] for each row of [`MODE_ROWS`]. Only those of the modes
/// with one subset, and the reserved one's, are read.
static ONE_ROWS: [OneRow; 16] = {
    let mut rows = [const { one_row(8) }; 16];
    let mut number = 0;
    while number < 8 {
        rows[number] = one_row(number);
        number += 1;
    }
    rows
};

/// For a block of one subset, where each pixel's two endpoints are among
/// the eight lanes of [`OneRow`]'s: the high bytes of a channel's two, the
/// same for every pixel. Red's and green's, then blue's and alpha's.
static PAIRS: [[u8; 64]; 2] = {
    let mut all = [[0; 64]; 2];
    let mut half = 0;
    while half < 2 {
        let mut byte = 0;
        while byte < 64 {
            let channel = 2 * half + byte / 32;
            all[half][byte] = (4 * channel + 2 * (byte % 2) + 1) as u8;
            byte += 1;
        }
        half += 1;
    }
    all
};

/// What the scalar part of decoding a block takes, for one first byte.
/// The first byte holds the mode and, in the two modes that have them, the
/// rotation and the index selector, so one load gives all of this, where
/// finding the mode and then reading its row would be two in a row.
#[repr(C, align(16))]
struct Head {
    /// The block's row of [`MODE_ROWS`]: its mode, or 8 for the reserved
    /// first byte.
    mode: u8,
    /// The first bit of the partition: the bit after the mode's.
    partition_at: u8,
    partition_mask: u8,
    /// The first of the mode's partitions among [`GATHER`]'s rows.
    shape: u8,
    /// The rotation's row of [`ORDER`]'s rows for a format.
    rotation: u8,
    /// The row of [`PLANES`] for the widths of the indices that take the
    /// colours and the alpha.
    planes: u8,
    /// The row of [`HIGH`] for the primary indices' width.
    high: u8,
    /// How the primary indices come out of the block's two halves: the
    /// low half shifted right by `low_right` and kept where `low_keep` is
    /// 1, joined with the high half shifted left by `high_left` and then
    /// right by `high_right`. One of the two shifts of the high half is 0.
    low_right: u8,
    high_left: u8,
    high_right: u8,
    /// The secondary indices are the high half shifted right by this.
    second_right: u8,
    /// The bit pixel 0's primary index lacks: the indices' width less
    /// one.
    anchor: u8,
    /// The same for the secondary indices.
    anchor2: u8,
    /// 1 where the primary indices begin in the block's low half.
    low_keep: u8,
    /// 1 where the mode has secondary indices.
    two_sets: u8,
    /// 1 where the index selector is set.
    selector: u8,
}

const fn head(first: usize) -> Head {
    let mut head = Head {
        mode: 8,
        partition_at: 0,
        partition_mask: 0,
        shape: 0,
        rotation: 0,
        planes: 0,
        high: 0,
        low_right: 0,
        high_left: 0,
        high_right: 0,
        second_right: 0,
        anchor: 0,
        anchor2: 0,
        low_keep: 0,
        two_sets: 0,
        selector: 0,
    };
    if first == 0 {
        // The reserved first byte: its row's endpoints are zeros, and so
        // its pixels whatever the indices.
        return head;
    }
    let number = first.trailing_zeros() as usize;
    let (m, at) = (&MODES[number], &LAYOUTS[number]);
    head.mode = number as u8;
    head.partition_at = at.partition;
    head.partition_mask = (1 << m.partition_bits) - 1;
    head.shape = match m.subsets {
        1 => 0,
        2 => 1,
        _ => 65,
    };
    // Both fields are within the first byte where a mode has them; where
    // it has none the mask is 0.
    head.rotation = ((first >> at.rotation) & ((1 << m.rotation_bits) - 1)) as u8;
    let selector = (first >> at.index_selection) & m.index_selection_bits as usize;
    assert!(
        m.rotation_bits == 0 || at.rotation + m.rotation_bits <= 8,
        "the rotation is in the first byte"
    );
    assert!(
        m.index_selection_bits == 0 || at.index_selection < 8,
        "the index selector is in the first byte"
    );
    head.selector = selector as u8;
    let two_sets = m.index_bits2 != 0;
    let bits2 = if two_sets {
        m.index_bits2
    } else {
        m.index_bits
    };
    head.anchor = m.index_bits - 1;
    head.anchor2 = bits2 - 1;
    head.two_sets = two_sets as u8;
    if at.indices < 64 {
        head.low_right = at.indices;
        head.low_keep = 1;
        head.high_left = 64 - at.indices;
    } else {
        head.high_right = at.indices - 64;
    }
    if two_sets {
        assert!(
            at.indices2 >= 64,
            "the secondary indices are in the high half"
        );
        head.second_right = at.indices2 - 64;
    }
    head.high = m.index_bits - 2;
    head.planes = match (m.index_bits, bits2) {
        (2, 2) => 0,
        (3, 3) => 1,
        (4, 4) => 2,
        // Mode 4's (2, 3), and the next row's (3, 2) with its selector
        // set.
        _ => 3 + selector as u8,
    };
    head
}

/// A [`Head`] for each first byte.
static HEADS: [Head; 256] = {
    let mut all = [const { head(0) }; 256];
    let mut first = 1;
    while first < 256 {
        all[first] = head(first);
        first += 1;
    }
    all
};

/// For each partition, where each pixel's two endpoints are among a
/// channel's eight lanes: the high bytes of the lanes of its subset. Row
/// 0 is one subset, rows 1 to 64 the partitions into two, and 65 to 128
/// those into three; the rest are never reached.
#[repr(C, align(32))]
struct Gather([u8; 32]);

static GATHER: [Gather; 256] = {
    let mut all = [const { Gather([0; 32]) }; 256];
    let mut shape = 0;
    while shape < 129 {
        let (subsets, partition) = shape_of(shape);
        let subset = tables::partition(subsets, partition);
        let mut pixel = 0;
        while pixel < 16 {
            all[shape].0[2 * pixel] = 4 * subset[pixel] + 1;
            all[shape].0[2 * pixel + 1] = 4 * subset[pixel] + 3;
            pixel += 1;
        }
        shape += 1;
    }
    all
};

/// The subsets and the partition of a row of [`GATHER`].
const fn shape_of(shape: usize) -> (u8, u8) {
    match shape {
        0 => (1, 0),
        1..=64 => (2, shape as u8 - 1),
        _ => (3, shape as u8 - 65),
    }
}

/// For indices of 2, 3 and 4 bits and each row of [`GATHER`], for the two
/// anchors after pixel 0, the lower first: the bits from the one the
/// anchor's index lacks up, among the indices as they are once every
/// earlier anchor's bit is back. An anchor the partition lacks has none.
static HIGH: [[[u64; 2]; 256]; 4] = {
    let mut all = [[[0; 2]; 256]; 4];
    let mut bits = 2;
    while bits <= 4 {
        let mut shape = 0;
        while shape < 129 {
            let (subsets, partition) = shape_of(shape);
            let [_, a, b] = tables::anchors(subsets, partition);
            // Pixel 16 for an anchor there is not.
            let [lower, upper] = match subsets {
                1 => [16, 16],
                2 => [a as usize, 16],
                _ if a < b => [a as usize, b as usize],
                _ => [b as usize, a as usize],
            };
            if lower < 16 {
                all[bits - 2][shape][0] = !0 << (bits * (lower + 1) - 1);
            }
            if upper < 16 {
                all[bits - 2][shape][1] = !0 << (bits * (upper + 1) - 1);
            }
            shape += 1;
        }
        bits += 1;
    }
    all
};

/// What spreading two sets of indices to weights takes. The vectors are
/// four blocks of eight 16-bit lanes, a lane a pixel: the colours' indices
/// for pixels 0 to 7 and 8 to 15, then the alpha's. A block reads the
/// colours' 64 bits of indices from its low half and the alpha's from its
/// high half.
#[repr(C, align(64))]
struct Planes {
    /// The two bytes each lane's index lies in.
    from: [u8; 64],
    /// The power of two that lifts the index to the lane's high byte.
    lift: [u16; 32],
    /// The index's bits there.
    mask: [u16; 32],
    /// The index's bits in the low byte, which turn a copy of it there
    /// into the index counted from the other end.
    flip: [u16; 32],
    /// The weights, a block to each plane's width.
    weights: [u8; 64],
}

const fn planes(color_bits: usize, alpha_bits: usize) -> Planes {
    let mut k = Planes {
        from: [0; 64],
        lift: [0; 32],
        mask: [0; 32],
        flip: [0; 32],
        weights: [0; 64],
    };
    let mut block = 0;
    while block < 4 {
        let (bits, base) = if block < 2 {
            (color_bits, 0)
        } else {
            (alpha_bits, 8)
        };
        let mut lane = 0;
        while lane < 8 {
            let first = bits * (8 * (block % 2) + lane);
            let (byte, shift) = (first / 8, first % 8);
            let at = 8 * block + lane;
            k.from[2 * at] = (base + byte) as u8;
            // An index that ends its byte has no next to read.
            k.from[2 * at + 1] = (base + if byte < 7 { byte + 1 } else { 7 }) as u8;
            k.lift[at] = 1 << (8 - shift);
            k.mask[at] = ((1 << bits) - 1) << 8;
            k.flip[at] = (1 << bits) - 1;
            lane += 1;
        }
        let weights = tables::weights(bits as u8);
        let mut index = 0;
        while index < weights.len() {
            k.weights[16 * block + index] = weights[index];
            index += 1;
        }
        block += 1;
    }
    k
}

/// The widths in use: both sets alike at 2, 3 and 4 bits, then mode 4's 2
/// and 3 with its index selector clear and set.
static PLANES: [Planes; 8] = [
    planes(2, 2),
    planes(3, 3),
    planes(4, 4),
    planes(2, 3),
    planes(3, 2),
    planes(2, 2),
    planes(2, 2),
    planes(2, 2),
];

/// For each output format and rotation, where each byte of four pixels
/// comes from among their bytes as red, green, blue and alpha.
static ORDER: [[[u8; 16]; 4]; 2] = {
    let mut all = [[[0; 16]; 4]; 2];
    let mut format = 0;
    while format < 2 {
        let mut rotation = 0;
        while rotation < 4 {
            // The rotation swaps alpha with a colour, and BGRA then swaps
            // red and blue.
            let mut from = [0, 1, 2, 3];
            if rotation > 0 {
                from[3] = rotation - 1;
                from[rotation - 1] = 3;
            }
            if format == 1 {
                from.swap(0, 2);
            }
            let mut byte = 0;
            while byte < 16 {
                all[format][rotation][byte] = (byte / 4 * 4 + from[byte % 4]) as u8;
                byte += 1;
            }
            rotation += 1;
        }
        format += 1;
    }
    all
};

/// The rows of [`ORDER`] for `format`.
fn order(format: PixelFormat) -> &'static [[u8; 16]; 4] {
    &ORDER[usize::from(format == PixelFormat::Bgra8)]
}

/// The scalar part of a block's decode: which rows of the tables it reads,
/// and its two sets of indices.
#[derive(Clone, Copy)]
struct Parsed {
    /// The row of [`MODE_ROWS`].
    mode: usize,
    /// The row of [`GATHER`].
    shape: usize,
    /// The row of [`PLANES`].
    planes: usize,
    /// The row of [`ORDER`]'s rows for a format.
    rotation: usize,
    /// The indices that take the colours, each within 64 bits with the
    /// bit each anchor lacks put back as a zero.
    color: u64,
    /// The same for the alpha.
    alpha: u64,
}

/// The scalar part of decoding the block `bytes`. It waits on loads one
/// after another (the block, its first byte's [`Head`], then the rows of
/// [`HIGH`] for its partition), so [`decode`] does it a block ahead of the
/// vector part, which then finds it done.
#[inline(always)]
fn parse(bytes: &[u8; 16]) -> Parsed {
    // The block as two halves, and never as one number of 128 bits: the
    // compiler would then make the vector [`texels`] loads of the same
    // bytes from that number's parts, through the stack, where the load
    // waits on the stores.
    let ([low, high], []) = bytes.as_chunks::<8>() else {
        unreachable!("sixteen bytes are two eights");
    };
    let (low, high) = (u64::from_le_bytes(*low), u64::from_le_bytes(*high));
    let head = &HEADS[(low & 0xFF) as usize];
    let partition = (low >> (head.partition_at & 63)) as usize & usize::from(head.partition_mask);
    let shape = (usize::from(head.shape) + partition) & 255;

    // The two sets of indices, each within 64 bits, with the bit each
    // anchor lacks put back as a zero.
    let tops = &HIGH[usize::from(head.high) & 3][shape];
    let first = ((low >> (head.low_right & 63)) & u64::from(head.low_keep).wrapping_neg())
        | ((high << (head.high_left & 63)) >> (head.high_right & 63));
    let first = first.wrapping_add(first & (!0 << (head.anchor & 63)));
    let first = first.wrapping_add(first & tops[0]);
    let first = first.wrapping_add(first & tops[1]);
    let second = high >> (head.second_right & 63);
    let second = second.wrapping_add(second & (!0 << (head.anchor2 & 63)));
    // Where there is one set it takes the alpha too, and where the index
    // selector is set the two change places.
    let second = first ^ ((first ^ second) & u64::from(head.two_sets).wrapping_neg());
    let swap = (first ^ second) & u64::from(head.selector).wrapping_neg();
    Parsed {
        mode: usize::from(head.mode) & 15,
        shape,
        planes: usize::from(head.planes) & 7,
        rotation: usize::from(head.rotation) & 3,
        color: first ^ swap,
        alpha: second ^ swap,
    }
}

/// The sixteen pixels of the block `bytes`, whose scalar part is `parsed`,
/// a row of four to a vector, their bytes ordered by `order`'s row for the
/// block's rotation.
#[inline(always)]
fn texels<S: Simd>(
    simd: S,
    bytes: &[u8; 16],
    parsed: Parsed,
    order: &[[u8; 16]; 4],
) -> [u8x16<S>; 4] {
    if narrow(simd) && parsed.shape == 0 {
        return texels_one(simd, bytes, parsed, order);
    }
    let row = &MODE_ROWS[parsed.mode];

    // The endpoints, widened: a block a channel, a 16-bit lane an
    // endpoint, the value in the lane's high byte.
    let block = u8x64::block_splat(u8x16::load_array_ref(simd, bytes));
    let field: u16x32<S> = block
        .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &row.field_from))
        .bitcast();
    let field = (field & u16x32::load_array_ref(simd, &row.field_mask))
        * u16x32::load_array_ref(simd, &row.field_lift);
    let p: u16x32<S> = block
        .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &row.p_from))
        .bitcast();
    let p =
        (p & u16x32::load_array_ref(simd, &row.p_mask)) * u16x32::load_array_ref(simd, &row.p_lift);
    let ends = ((field | p) >> 8) * u16x32::load_array_ref(simd, &row.widen);
    let ends: u8x64<S> = ends.bitcast();

    let (color, alpha) = weights(simd, parsed);

    // Each pixel's pair of endpoints, a channel at a time, against its
    // pair of weights.
    let gather = u8x32::load_array_ref(simd, &GATHER[parsed.shape].0);
    let gather = gather.combine(gather);
    let (red_green, blue_alpha) = ends.split();
    let (red, green) = red_green.split();
    let (blue, opacity) = blue_alpha.split();
    let red_green = red
        .combine(red)
        .combine(green.combine(green))
        .swizzle_dyn_within_blocks(gather);
    let blue_alpha = blue
        .combine(blue)
        .combine(opacity.combine(opacity))
        .swizzle_dyn_within_blocks(gather);
    let red_green = mix(red_green, color.combine(color));
    let blue_alpha = mix(blue_alpha, color.combine(alpha));
    rows(simd, red_green, blue_alpha, &order[parsed.rotation])
}

/// The sixteen pixels of the block `bytes` as RGBA, four rows of four
/// pixels, as [`decode`] decodes them with `simd`'s instruction set.
#[cfg(feature = "unstable-measure")]
#[inline(always)]
pub(crate) fn block<S: Simd>(simd: S, bytes: &[u8; 16]) -> [u8x16<S>; 4] {
    texels(simd, bytes, parse(bytes), order(PixelFormat::Rgba8))
}

/// Whether blocks of one subset take [`texels_one`]: where vectors are 128
/// bits, which make each step of [`texels`] with the endpoints of three
/// subsets four instructions. That is SSE4.2 on x86, and every level that
/// runs this code elsewhere: NEON and WebAssembly's SIMD. With wider
/// vectors the branch costs more than it saves.
#[inline(always)]
fn narrow<S: Simd>(simd: S) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    return simd.level().as_avx2().is_none();
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = simd;
        true
    }
}

/// [`texels`] for a block of one subset: its eight endpoints in a vector
/// of 128 bits, and each channel's pair spread to every pixel.
///
/// Inlined only when optimised: unoptimised, every value of both ways
/// would have its own place in one frame, which would then outgrow a main
/// thread's stack.
#[cfg_attr(not(debug_assertions), inline(always))]
fn texels_one<S: Simd>(
    simd: S,
    bytes: &[u8; 16],
    parsed: Parsed,
    order: &[[u8; 16]; 4],
) -> [u8x16<S>; 4] {
    let row = &ONE_ROWS[parsed.mode];
    let block = u8x16::load_array_ref(simd, bytes);
    let field: u16x8<S> = block
        .swizzle_dyn_within_blocks(u8x16::load_array_ref(simd, &row.field_from))
        .bitcast();
    let field = (field & u16x8::load_array_ref(simd, &row.field_mask))
        * u16x8::load_array_ref(simd, &row.field_lift);
    let p: u16x8<S> = block
        .swizzle_dyn_within_blocks(u8x16::load_array_ref(simd, &row.p_from))
        .bitcast();
    let p =
        (p & u16x8::load_array_ref(simd, &row.p_mask)) * u16x8::load_array_ref(simd, &row.p_lift);
    let ends = ((field | p) >> 8) * u16x8::load_array_ref(simd, &row.widen);
    let ends = u8x64::block_splat(ends.bitcast::<u8x16<S>>());

    let (color, alpha) = weights(simd, parsed);

    let [red_green, blue_alpha] = PAIRS.map(
        #[inline(always)]
        |pairs| ends.swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &pairs)),
    );
    let red_green = mix(red_green, color.combine(color));
    let blue_alpha = mix(blue_alpha, color.combine(alpha));
    rows(simd, red_green, blue_alpha, &order[parsed.rotation])
}

/// Each index of a block to a pair of weights, (64 - w, w), a byte each:
/// the colours' for pixels 0 to 15, then the alpha's.
#[inline(always)]
fn weights<S: Simd>(simd: S, parsed: Parsed) -> (u8x32<S>, u8x32<S>) {
    // A block for the colours' pixels 0 to 7, one for 8 to 15, then the
    // alpha's two.
    let k = &PLANES[parsed.planes];
    let indices: u8x64<S> = u64x8::splat(simd, parsed.color)
        .zip_low(u64x8::splat(simd, parsed.alpha))
        .bitcast();
    let index: u16x32<S> = indices
        .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &k.from))
        .bitcast();
    let index =
        (index * u16x32::load_array_ref(simd, &k.lift)) & u16x32::load_array_ref(simd, &k.mask);
    let index = (index | (index >> 8)) ^ u16x32::load_array_ref(simd, &k.flip);
    let weights = u8x64::load_array_ref(simd, &k.weights)
        .swizzle_dyn_within_blocks(index.bitcast::<u8x64<S>>());
    weights.split()
}

/// The rows of a block from its red and green and its blue and alpha,
/// sixteen 16-bit lanes a channel and a lane a pixel, four bytes a pixel
/// in the order `order` gives.
#[inline(always)]
fn rows<S: Simd>(
    simd: S,
    red_green: u16x32<S>,
    blue_alpha: u16x32<S>,
    order: &[u8; 16],
) -> [u8x16<S>; 4] {
    let (red, green): (u16x16<S>, u16x16<S>) = red_green.split();
    let (blue, opacity) = blue_alpha.split();
    // Each half of these is eight pixels, and each half of a half's
    // lanes, zipped, a row of four: no lane leaves its 128 bits.
    let (red_green0, red_green1) = (red | (green << 8)).split();
    let (blue_alpha0, blue_alpha1) = (blue | (opacity << 8)).split();
    let order = u8x16::load_array_ref(simd, order);
    [
        red_green0.zip_low(blue_alpha0),
        red_green0.zip_high(blue_alpha0),
        red_green1.zip_low(blue_alpha1),
        red_green1.zip_high(blue_alpha1),
    ]
    .map(
        #[inline(always)]
        |row| row.bitcast::<u8x16<S>>().swizzle_dyn_within_blocks(order),
    )
}

/// The specification's interpolation of pairs of endpoints by pairs of
/// weights, `(64 - w, w)`: `((64 - w) * e0 + w * e1 + 32) >> 6`, a 16-bit
/// lane a pair. The sum is at most 64 * 255.
#[inline(always)]
fn mix<S: Simd>(ends: u8x64<S>, weights: u8x64<S>) -> u16x32<S> {
    // x86 has the sum of a pair of products of bytes as one instruction
    // from SSSE3 on, and a multiplication that rounds as this shift does:
    // by 512, `(x * 512 + 2^14) >> 15`, which is `(x + 32) >> 6`.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let simd = ends.simd;
        let level = simd.level();
        if level.as_avx512().is_some() {
            return x86::mix_512(simd, ends, weights);
        }
        if level.as_avx2().is_some() {
            let ((ends0, ends1), (weights0, weights1)) = (ends.split(), weights.split());
            let low = x86::mix_256(simd, ends0, weights0);
            return low.combine(x86::mix_256(simd, ends1, weights1));
        }
        if level.as_sse4_2().is_some() {
            let ((ends0, ends1), (weights0, weights1)) = (ends.split(), weights.split());
            let ((e0, e1), (e2, e3)) = (ends0.split(), ends1.split());
            let ((w0, w1), (w2, w3)) = (weights0.split(), weights1.split());
            let low = x86::mix_128(simd, e0, w0).combine(x86::mix_128(simd, e1, w1));
            let high = x86::mix_128(simd, e2, w2).combine(x86::mix_128(simd, e3, w3));
            return low.combine(high);
        }
    }
    (ends.pairwise_dot_product(weights) + 32) >> 6
}

/// [`mix`] by x86's own instructions. Each function is for a token whose
/// level has them: the caller has asked the token.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::{
        __m128i, __m256i, __m512i, _mm_maddubs_epi16, _mm_mulhrs_epi16, _mm_set1_epi16,
        _mm256_maddubs_epi16, _mm256_mulhrs_epi16, _mm256_set1_epi16, _mm512_maddubs_epi16,
        _mm512_mulhrs_epi16, _mm512_set1_epi16,
    };
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{
        __m128i, __m256i, __m512i, _mm_maddubs_epi16, _mm_mulhrs_epi16, _mm_set1_epi16,
        _mm256_maddubs_epi16, _mm256_mulhrs_epi16, _mm256_set1_epi16, _mm512_maddubs_epi16,
        _mm512_mulhrs_epi16, _mm512_set1_epi16,
    };

    use fearless_simd::prelude::*;
    use fearless_simd::{u8x16, u8x32, u8x64, u16x8, u16x16, u16x32};

    fearless_simd::kernel!(
        #[inline(always)]
        fn sums_512(token: Avx512, ends: __m512i, weights: __m512i) -> __m512i {
            let _ = token;
            _mm512_mulhrs_epi16(_mm512_maddubs_epi16(ends, weights), _mm512_set1_epi16(512))
        }
    );

    fearless_simd::kernel!(
        #[inline(always)]
        fn sums_256(token: Avx2, ends: __m256i, weights: __m256i) -> __m256i {
            let _ = token;
            _mm256_mulhrs_epi16(_mm256_maddubs_epi16(ends, weights), _mm256_set1_epi16(512))
        }
    );

    fearless_simd::kernel!(
        #[inline(always)]
        fn sums_128(token: Sse4_2, ends: __m128i, weights: __m128i) -> __m128i {
            let _ = token;
            _mm_mulhrs_epi16(_mm_maddubs_epi16(ends, weights), _mm_set1_epi16(512))
        }
    );

    #[inline(always)]
    pub(super) fn mix_512<S: Simd>(simd: S, ends: u8x64<S>, weights: u8x64<S>) -> u16x32<S> {
        let Some(token) = simd.level().as_avx512() else {
            unreachable!("the caller found AVX-512");
        };
        sums_512(token, ends.into(), weights.into()).simd_into(simd)
    }

    #[inline(always)]
    pub(super) fn mix_256<S: Simd>(simd: S, ends: u8x32<S>, weights: u8x32<S>) -> u16x16<S> {
        let Some(token) = simd.level().as_avx2() else {
            unreachable!("the caller found AVX2");
        };
        sums_256(token, ends.into(), weights.into()).simd_into(simd)
    }

    #[inline(always)]
    pub(super) fn mix_128<S: Simd>(simd: S, ends: u8x16<S>, weights: u8x16<S>) -> u16x8<S> {
        let Some(token) = simd.level().as_sse4_2() else {
            unreachable!("the caller found SSE4.2");
        };
        sums_128(token, ends.into(), weights.into()).simd_into(simd)
    }
}

/// Decodes the rows of blocks `blocks` into `out`, as
/// [`reference::image`] does.
#[inline(always)]
fn decode<S: Simd>(
    simd: S,
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    format: PixelFormat,
) {
    let order = order(format);
    // The blocks across the image, and those of them wholly inside it.
    let (across, whole) = (width.div_ceil(4), width / 4);
    for (band, blocks) in blocks.chunks_exact(across).enumerate() {
        let top = 4 * band;
        let lines = (height - top).min(4);
        let out = &mut out[top * stride..];
        if lines < 4 {
            // The bottom edge: every block is cut.
            for (n, bytes) in blocks.iter().enumerate() {
                let pixels = (width - 4 * n).min(4);
                cut(simd, bytes, order, out, stride, 16 * n, pixels, lines);
            }
            continue;
        }
        let (line0, rest) = out.split_at_mut(stride);
        let (line1, rest) = rest.split_at_mut(stride);
        let (line2, line3) = rest.split_at_mut(stride);
        let (out0, _) = line0[..16 * whole].as_chunks_mut::<16>();
        let (out1, _) = line1[..16 * whole].as_chunks_mut::<16>();
        let (out2, _) = line2[..16 * whole].as_chunks_mut::<16>();
        let (out3, _) = line3[..16 * whole].as_chunks_mut::<16>();
        // Each block's scalar part is done a block ahead: the next block's
        // goes before this one's vector part, which then waits on none of
        // its own loads. The last block of a band parses itself again.
        let mut next = parse(&blocks[0]);
        for (n, ((((bytes, out0), out1), out2), out3)) in blocks
            .iter()
            .zip(out0)
            .zip(out1)
            .zip(out2)
            .zip(out3)
            .enumerate()
        {
            let parsed = next;
            next = parse(blocks.get(n + 1).unwrap_or(bytes));
            let [row0, row1, row2, row3] = texels(simd, bytes, parsed, order);
            row0.store_array(out0);
            row1.store_array(out1);
            row2.store_array(out2);
            row3.store_array(out3);
        }
        if whole < across {
            // The right edge.
            let pixels = width - 4 * whole;
            cut(
                simd,
                &blocks[whole],
                order,
                out,
                stride,
                16 * whole,
                pixels,
                4,
            );
        }
    }
}

/// Decodes one block that reaches past the image's edge: the first
/// `pixels` of its first `lines` rows, to `at` bytes into each of `out`'s
/// rows.
#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "one block's place in an image")]
fn cut<S: Simd>(
    simd: S,
    bytes: &[u8; 16],
    order: &[[u8; 16]; 4],
    out: &mut [u8],
    stride: usize,
    at: usize,
    pixels: usize,
    lines: usize,
) {
    let rows = texels(simd, bytes, parse(bytes), order);
    for (line, row) in rows.iter().enumerate().take(lines) {
        let from = line * stride + at;
        out[from..from + 4 * pixels].copy_from_slice(&row.as_array()[..4 * pixels]);
    }
}

/// Decodes `blocks`, rows of them from the top, into the `width` by
/// `height` pixels of `out`, whose rows are `stride` bytes apart, with
/// `level`'s instruction set. The caller has checked the sizes.
pub(crate) fn image(
    level: Level,
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    format: PixelFormat,
) {
    if !shuffles(level) {
        return reference::image(blocks, width, height, out, stride, format);
    }
    dispatch!(level, simd => decode(simd, blocks, width, height, out, stride, format));
}

/// Whether `level` has the shuffle of bytes the vector code is built on,
/// as an instruction: every level but the scalar fallback and x86's
/// below SSE4.2, which run the reference decoder instead. The vector code
/// gives the same pixels there, a lane at a time, at less than the
/// reference's speed.
pub(crate) fn shuffles(level: Level) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    return level.as_sse4_2().is_some();
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    return !level.is_fallback();
}
