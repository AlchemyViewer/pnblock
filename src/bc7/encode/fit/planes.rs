//! The planes of a choice: for each, the pixels of its subset, the slots of
//! the block's endpoints it fills and the channel each of them holds, and
//! how the mode stores it. Every fit takes a block's planes from here, and
//! so do the tables the vector lanes read, made when the crate is compiled.
//!
//! A mode of one set of indices has a plane a subset, of every channel it
//! stores. Modes 4 and 5 have two over the whole block, the colours and the
//! lone channel, each with indices of its own: the primary take the colours
//! and the secondary the lone channel, or the other way about under the
//! index selector. Under a rotation, alpha and a colour have changed places,
//! so that the lone channel is the colour and alpha lies among the colours.
//!
//! Where a block's alpha is held, as an opaque block's is at 255 or a clear
//! one's at 0, no plane has it. In modes 6 and 7 its endpoints lie over the
//! colours' P-bits, which are held with it.

use core::hint::select_unpredictable;

use crate::bc7::block::{Block, PBits};
use crate::bc7::choice::Choice;
use crate::bc7::encode::analytic::stats::{SECOND, THIRD};
use crate::bptc;

/// How a mode stores one plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shape {
    /// The bits stored of each channel of an endpoint.
    pub(crate) bits: u8,
    /// The P-bits.
    pub(crate) p: PBits,
    /// Whether the P-bits are held at 1, as under an opaque block's alpha.
    pub(crate) held: bool,
    /// The bits of an index.
    pub(crate) index_bits: u8,
}

/// One plane of a choice.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spec {
    /// The subset it is of, its pixels, a bit each, and its anchor.
    pub(crate) subset: u8,
    pub(crate) mask: u16,
    pub(crate) anchor: u8,
    /// The slots of the subset's endpoints it fills, `count` of them, and
    /// the block's channel each holds.
    pub(crate) slots: [u8; 4],
    pub(crate) channels: [u8; 4],
    pub(crate) count: u8,
    /// How it is stored.
    pub(crate) shape: Shape,
    /// Whether its indices are the block's secondary ones.
    pub(crate) secondary: bool,
}

/// The planes of a choice, in the order the block holds them: its subsets in
/// turn, or the colours and then the lone channel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    specs: [Spec; 3],
    count: u8,
    /// Where alpha is held, the slot it is stored in, and the greatest value
    /// stored there, which widens to 255.
    pub(crate) held: Option<(u8, u8)>,
}

/// A plane of nothing, to fill a plan's places past its last.
const NONE: Spec = Spec {
    subset: 0,
    mask: 0,
    anchor: 0,
    slots: [0; 4],
    channels: [0; 4],
    count: 0,
    shape: Shape {
        bits: 0,
        p: PBits::None,
        held: false,
        index_bits: 0,
    },
    secondary: false,
};

impl Plan {
    /// The planes of `choice`, `held` where the block's alpha is, which only
    /// a mode that stores alpha can hold.
    pub(crate) const fn of(choice: Choice, held: bool) -> Self {
        let mode = choice.mode();
        let m = mode.info();
        let held = held && m.alpha_bits != 0;
        let mut plan = Self {
            specs: [NONE; 3],
            count: 0,
            held: None,
        };
        if m.index_bits2 == 0 {
            let partition = choice.partition();
            let masks = match m.subsets {
                1 => [u16::MAX, 0, 0],
                2 => {
                    let second = SECOND[(partition & 63) as usize];
                    [!second, second, 0]
                }
                _ => {
                    let [one, two] = THIRD[(partition & 63) as usize];
                    [!(one | two), one, two]
                }
            };
            let anchors = bptc::anchors(m.subsets, partition);
            while plan.count < m.subsets && plan.count < 3 {
                let subset = plan.count as usize;
                plan.specs[subset] = Spec {
                    subset: plan.count,
                    mask: masks[subset],
                    anchor: anchors[subset] & 15,
                    slots: [0, 1, 2, 3],
                    channels: [0, 1, 2, 3],
                    count: if held || m.alpha_bits == 0 { 3 } else { 4 },
                    shape: Shape {
                        bits: m.color_bits,
                        p: mode.p_bits(),
                        held,
                        index_bits: m.index_bits,
                    },
                    secondary: false,
                };
                plan.count += 1;
            }
            if held {
                plan.held = Some((3, most(m.alpha_bits)));
            }
            return plan;
        }
        // Under a rotation, alpha and a colour have changed places.
        let alpha = match choice.rotation() {
            0 => 3,
            rotation => (rotation - 1) & 3,
        };
        let mut source = [0u8, 1, 2, 3];
        source[3] = alpha;
        source[alpha as usize] = 3;
        let swapped = choice.index_selector();
        let (color_index, lone_index) = if swapped {
            (m.index_bits2, m.index_bits)
        } else {
            (m.index_bits, m.index_bits2)
        };
        // The colours: three slots, less alpha where it is held there.
        let (slots, count) = match if held { alpha } else { 3 } {
            0 => ([1u8, 2, 0, 0], 2),
            1 => ([0, 2, 0, 0], 2),
            2 => ([0, 1, 0, 0], 2),
            _ => ([0, 1, 2, 0], 3),
        };
        let whole = Spec {
            mask: u16::MAX,
            ..NONE
        };
        let color = Shape {
            bits: m.color_bits,
            p: PBits::None,
            held: false,
            index_bits: color_index,
        };
        plan.specs[0] = Spec {
            slots,
            channels: [
                source[slots[0] as usize],
                source[slots[1] as usize],
                source[slots[2] as usize],
                0,
            ],
            count,
            shape: color,
            secondary: swapped,
            ..whole
        };
        plan.count = 1;
        // The lone channel, unless it is alpha held.
        if !(held && alpha == 3) {
            plan.specs[1] = Spec {
                slots: [3, 0, 0, 0],
                channels: [alpha, 0, 0, 0],
                count: 1,
                shape: Shape {
                    bits: m.alpha_bits,
                    index_bits: lone_index,
                    ..color
                },
                secondary: !swapped,
                ..whole
            };
            plan.count = 2;
        }
        if held {
            let bits = if alpha == 3 {
                m.alpha_bits
            } else {
                m.color_bits
            };
            plan.held = Some((alpha, most(bits)));
        }
        plan
    }

    /// The planes.
    pub(crate) const fn specs(&self) -> &[Spec] {
        self.specs.split_at(self.count as usize).0
    }

    /// The block of `choice`, whose planes these are, with none of them
    /// fitted yet: the choice's own fields, and alpha's ends where it is
    /// held, at 255, or at 0 where `clear`.
    pub(crate) fn block(&self, choice: Choice, clear: bool) -> Block {
        let mut block = Block::new(choice.mode());
        block.partition = choice.partition();
        block.rotation = choice.rotation();
        block.index_selector = choice.index_selector();
        if let Some((slot, most)) = self.held {
            let subsets = usize::from(choice.mode().subsets());
            for end in block.endpoints[..subsets].as_flattened_mut() {
                end[usize::from(slot)] = if clear { 0 } else { most };
            }
        }
        block
    }
}

/// The greatest value of `bits` bits.
const fn most(bits: u8) -> u8 {
    ((1u16 << bits) - 1) as u8
}

impl Spec {
    /// Puts the plane as fitted into `block`: its ends `stored`, a value a
    /// slot, their P-bits `p`, and of the indices `indices`, one a pixel of
    /// the block, its subset's.
    ///
    /// The anchor's index is stored without its top bit, which must be
    /// clear: where it is set, the plane's two ends change places and every
    /// index of the subset turns about, which decodes the same. By selects,
    /// since which way it goes is the block's own.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn put(
        &self,
        block: &mut Block,
        (stored, p): (&[[u8; 4]; 2], [u8; 2]),
        indices: &[u8; 16],
    ) {
        // A subset is under 3 and a slot under 4, which the bounds need not
        // check.
        let subset = usize::from(self.subset) % 3;
        let top = 1u8 << (self.shape.index_bits - 1);
        let turn = indices[usize::from(self.anchor & 15)] & top != 0;
        let flip = select_unpredictable(turn, 2 * top - 1, 0);
        let [low, high] = stored.map(u32::from_le_bytes);
        let first = select_unpredictable(turn, high, low).to_le_bytes();
        let second = select_unpredictable(turn, low, high).to_le_bytes();
        let ends = &mut block.endpoints[subset];
        for (k, &slot) in self.slots.iter().enumerate().take(usize::from(self.count)) {
            ends[0][usize::from(slot & 3)] = first[k];
            ends[1][usize::from(slot & 3)] = second[k];
        }
        if self.shape.p != PBits::None {
            let [p0, p1] = p;
            block.p_bits[subset] = select_unpredictable(turn, [p1, p0], [p0, p1]);
        }
        let kept = if self.secondary {
            &mut block.indices2
        } else {
            &mut block.indices
        };
        // The subset's own indices, by a mask of bytes made from its mask
        // of bits rather than a branch a pixel, sixteen at once.
        let own = u128::from(bytes_of(self.mask as u8))
            | u128::from(bytes_of((self.mask >> 8) as u8)) << 64;
        let turned = u128::from_le_bytes(*indices) ^ u128::from_le_bytes([flip; 16]);
        *kept = ((u128::from_le_bytes(*kept) & !own) | (turned & own)).to_le_bytes();
    }
}

/// Each bit of `bits` widened to a byte of all ones or of none, the lowest
/// bit the lowest byte: the byte's own bit picked out of copies of `bits`,
/// carried into its top place by adding 127, and that place spread down.
pub(in crate::bc7::encode) fn bytes_of(bits: u8) -> u64 {
    let picked = (u64::from(bits) * 0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
    let tops = (picked + 0x7F7F_7F7F_7F7F_7F7F) & 0x8080_8080_8080_8080;
    (tops >> 7) * 0xFF
}
