//! How the planes the fit kernel fits are stored and laid out: a plane's
//! shape and kind, the settings of its P-bits, each choice's planes, and
//! where their fields go in a block's bits; and the numbers the kernel,
//! the lean fit and the quick fit share for them. The kernel, the lean
//! path and the predictor's lanes all read these, and none of them owns
//! them.

use crate::bc7::block::{Mode, PBits};
use crate::bc7::choice::Choice;
use crate::tables;

use super::super::stats::{SECOND, THIRD};

/// How a mode stores one plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::bc7::encode::analytic) struct Shape {
    /// The bits stored of each channel of an endpoint.
    pub(in crate::bc7::encode::analytic) bits: u8,
    /// The P-bits.
    pub(in crate::bc7::encode::analytic) p: PBits,
    /// Whether the P-bits are held at 1, as under an opaque block's alpha.
    pub(in crate::bc7::encode::analytic) held: bool,
    /// The bits of an index.
    pub(in crate::bc7::encode::analytic) index_bits: u8,
}

/// The settings of the P-bits of each kind of plane, in the order
/// `quick::Plane::settings` gives them: a P-bit an endpoint, one a subset,
/// none, and both held at 1.
pub(in crate::bc7::encode::analytic) const SETTINGS: [[[u8; 2]; 4]; 4] = [
    [[0, 0], [0, 1], [1, 0], [1, 1]],
    [[0, 0], [1, 1], [0, 0], [0, 0]],
    [[0, 0]; 4],
    [[1, 1]; 4],
];

/// How many settings each row of [`SETTINGS`] holds.
pub(in crate::bc7::encode::analytic) const SETTING_COUNTS: [usize; 4] = [4, 2, 1, 1];

/// 1.5 times 2^23: a float of that size has a unit for its last bit, so a
/// number under 2^22 added to it is rounded to a whole one, of two as near
/// the even.
pub(in crate::bc7::encode::analytic) const ROUND: f32 = 12_582_912.0;

/// For 2-, 3- and 4-bit indices, the factor that makes a level's weight of
/// the level: `w = ((128 * k + top) * magic) >> 16`, the format's
/// `round(64 * k / top)`, the quotient of `128 * k + top` by `2 * top`.
pub(in crate::bc7::encode::analytic) const WEIGHT_MAGIC: [i32; 3] = [10_923, 4_682, 2_185];

/// The most the weights of a plane's channels may sum to for its last
/// indices to be found in 32-bit lanes (`quick::Plane::corrected_lanes`): a
/// projection times 128 is then at most `128 * 255 * 255^2`, under `2^31`.
pub(in crate::bc7::encode::analytic) const LANE_WEIGHT: u32 = 255;

/// How a kind of plane is stored, and its count of channels.
#[derive(Clone, Copy, Debug)]
pub(in crate::bc7::encode::analytic) struct Kind {
    pub(in crate::bc7::encode::analytic) n: u8,
    pub(in crate::bc7::encode::analytic) shape: Shape,
}

/// Every kind of plane a choice can have: its count of channels, its bits,
/// its P-bits, whether they are held, and its index bits.
pub(in crate::bc7::encode::analytic) static KIND_LIST: [Kind; KINDS] = {
    const fn kind(n: u8, bits: u8, p: PBits, held: bool, index_bits: u8) -> Kind {
        Kind {
            n,
            shape: Shape {
                bits,
                p,
                held,
                index_bits,
            },
        }
    }
    [
        kind(3, 4, PBits::Endpoint, false, 3),
        kind(3, 6, PBits::Subset, false, 3),
        kind(3, 5, PBits::None, false, 2),
        kind(3, 7, PBits::Endpoint, false, 2),
        kind(3, 5, PBits::None, false, 3),
        kind(2, 5, PBits::None, false, 2),
        kind(2, 5, PBits::None, false, 3),
        kind(1, 6, PBits::None, false, 3),
        kind(1, 6, PBits::None, false, 2),
        kind(3, 7, PBits::None, false, 2),
        kind(2, 7, PBits::None, false, 2),
        kind(1, 8, PBits::None, false, 2),
        kind(3, 7, PBits::Endpoint, true, 4),
        kind(4, 7, PBits::Endpoint, false, 4),
        kind(3, 5, PBits::Endpoint, true, 2),
        kind(4, 5, PBits::Endpoint, false, 2),
    ]
};

/// How many kinds of plane there are.
pub(in crate::bc7::encode::analytic) const KINDS: usize = 16;

/// The kind of a plane of `n` channels stored as `shape`.
const fn kind_of(n: usize, shape: &Shape) -> u8 {
    let mut kind = 0;
    while kind < KINDS {
        let k = &KIND_LIST[kind];
        let s = &k.shape;
        if k.n as usize == n
            && s.bits == shape.bits
            && s.p as u8 == shape.p as u8
            && s.held == shape.held
            && s.index_bits == shape.index_bits
        {
            return kind as u8;
        }
        kind += 1;
    }
    panic!("every plane is of a kind listed");
}

/// One plane of a choice: which subset and slots of the block it fills,
/// from which of the block's channels, over which pixels, of which kind.
#[derive(Clone, Copy, Debug)]
pub(in crate::bc7::encode::analytic) struct Spec {
    subset: u8,
    /// The plane's channels: the block's channel each is, and the slot of
    /// the endpoints each goes in, `count` of them.
    pub(in crate::bc7::encode::analytic) channels: [u8; 4],
    slots: [usize; 4],
    pub(in crate::bc7::encode::analytic) count: u8,
    pub(in crate::bc7::encode::analytic) kind: u8,
    pub(in crate::bc7::encode::analytic) mask: u16,
    pub(in crate::bc7::encode::analytic) anchor: u8,
    secondary: bool,
    /// Where the plane's fields go in the block's 128 bits: each channel's
    /// two ends, the two ends' P-bits, and its first index; each pixel's
    /// index follows those before it, an anchor's a bit short.
    pub(in crate::bc7::encode::analytic) ends: [[u8; 2]; 4],
    pub(in crate::bc7::encode::analytic) p_at: [u8; 2],
    pub(in crate::bc7::encode::analytic) index_at: u8,
    /// The pixels that are their subset's anchor, in the choice's
    /// partition.
    pub(in crate::bc7::encode::analytic) anchors: u16,
}

/// The planes of a choice, as `one::subsets` and `one::dual` fit
/// them, in their order, and the block's bits that are no plane's: its
/// mode, partition, rotation and index selection, and alpha held at 255.
#[derive(Clone, Copy, Debug)]
pub(in crate::bc7::encode::analytic) struct Plan {
    pub(in crate::bc7::encode::analytic) specs: [Spec; 3],
    pub(in crate::bc7::encode::analytic) count: u8,
    pub(in crate::bc7::encode::analytic) header: u128,
}

/// The planes of every choice, by its bits, with its alpha free and held.
pub(in crate::bc7::encode::analytic) static PLANS: [[Plan; 2]; 512] = {
    let none = Plan {
        specs: [SPEC; 3],
        count: 0,
        header: 0,
    };
    let mut plans = [[none; 2]; 512];
    let mut bits = 0;
    while bits < 512 {
        if let Some(choice) = Choice::from_bits(bits as u16) {
            plans[bits][0] = plan(choice, false);
            plans[bits][1] = plan(choice, true);
        }
        bits += 1;
    }
    plans
};

/// A plane of nothing, to fill a plan's places past its last.
const SPEC: Spec = Spec {
    subset: 0,
    channels: [0; 4],
    slots: [0; 4],
    count: 0,
    kind: 0,
    mask: 0,
    anchor: 0,
    secondary: false,
    ends: [[0; 2]; 4],
    p_at: [0; 2],
    index_at: 0,
    anchors: 0,
};

/// The planes of `choice`, `held` where its alpha is held at 255 (only a
/// mode that stores alpha has it held), in the order the per-block fit
/// takes them, each with the places of its fields, and the block's other
/// bits.
const fn plan(choice: Choice, held: bool) -> Plan {
    let mut plan = planes(choice, held);
    let mode = choice.mode();
    let m = mode.info();
    let at = mode.layout();
    let held = held && m.alpha_bits != 0;
    // The pixels that are their own subset's anchors.
    let partition = choice.partition();
    let anchors = tables::anchors(m.subsets, partition);
    let subsets = tables::partition(m.subsets, partition);
    let mut anchor_mask = 0u16;
    let mut subset = 0;
    while subset < 3 {
        let pixel = anchors[subset] as usize;
        if subsets[pixel] as usize == subset {
            anchor_mask |= 1 << pixel;
        }
        subset += 1;
    }
    let mut index = 0;
    while index < plan.count as usize {
        let spec = &mut plan.specs[index];
        let subset = spec.subset as usize;
        let mut k = 0;
        while k < spec.count as usize {
            let channel = spec.slots[k];
            spec.ends[k] = [
                at.endpoint(m, channel, 2 * subset),
                at.endpoint(m, channel, 2 * subset + 1),
            ];
            k += 1;
        }
        if m.endpoint_p_bits + m.shared_p_bits != 0 {
            spec.p_at = [
                at.p_bits + m.p_bit_of(2 * subset) as u8,
                at.p_bits + m.p_bit_of(2 * subset + 1) as u8,
            ];
        }
        spec.index_at = if spec.secondary {
            at.indices + 16 * m.index_bits - m.subsets
        } else {
            at.indices
        };
        spec.anchors = anchor_mask;
        index += 1;
    }
    // The block's own fields, and alpha held at 255 where no plane holds
    // it: the greatest value stored, which widens to 255.
    let mut header = 1u128 << mode.number();
    if m.partition_bits != 0 {
        header |= (partition as u128) << at.partition;
    }
    if m.rotation_bits != 0 {
        header |= (choice.rotation() as u128) << at.rotation;
    }
    if m.index_selection_bits != 0 && choice.index_selector() {
        header |= 1 << at.index_selection;
    }
    if held {
        if m.index_bits2 == 0 {
            let most = (1u128 << m.alpha_bits) - 1;
            let mut end = 0;
            while end < 2 * m.subsets as usize {
                header |= most << at.endpoint(m, 3, end);
                end += 1;
            }
        } else {
            let rotation = choice.rotation() as usize;
            let (channel, bits) = if rotation == 0 {
                (3, m.alpha_bits)
            } else {
                (rotation - 1, m.color_bits)
            };
            let most = (1u128 << bits) - 1;
            header |= most << at.endpoint(m, channel, 0);
            header |= most << at.endpoint(m, channel, 1);
        }
    }
    plan.header = header;
    plan
}

/// The planes of `choice`, `held` where its alpha is held at 255, in the
/// order the per-block fit takes them: which subset and slots each fills,
/// from which channels, over which pixels.
const fn planes(choice: Choice, held: bool) -> Plan {
    let mode = choice.mode();
    let m = mode.info();
    let held = held && m.alpha_bits != 0;
    let mut plan = Plan {
        specs: [SPEC; 3],
        count: 0,
        header: 0,
    };
    if m.index_bits2 == 0 {
        let partition = choice.partition();
        let shape = Shape {
            bits: m.color_bits,
            p: mode.p_bits(),
            held,
            index_bits: m.index_bits,
        };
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
        let anchors = tables::anchors(m.subsets, partition);
        let colours = m.alpha_bits == 0 || held;
        let count = if colours { 3 } else { 4 };
        let kind = kind_of(count, &shape);
        let mut subset = 0;
        while subset < m.subsets as usize {
            plan.specs[subset] = Spec {
                subset: (subset % 3) as u8,
                channels: [0, 1, 2, 3],
                slots: [0, 1, 2, 3],
                count: count as u8,
                kind,
                mask: masks[subset],
                anchor: anchors[subset % 3] & 15,
                ..SPEC
            };
            subset += 1;
        }
        plan.count = m.subsets;
        return plan;
    }
    let rotation = choice.rotation() as usize;
    let mut source = [0u8, 1, 2, 3];
    if rotation != 0 {
        source[3] = (rotation - 1) as u8;
        source[rotation - 1] = 3;
    }
    let alpha = if rotation == 0 { 3 } else { rotation - 1 };
    let (narrow, wide) = (m.index_bits, m.index_bits2);
    let swapped = choice.index_selector();
    let colour_shape = Shape {
        bits: m.color_bits,
        p: PBits::None,
        held: false,
        index_bits: if swapped { wide } else { narrow },
    };
    let lone_shape = Shape {
        bits: m.alpha_bits,
        p: PBits::None,
        held: false,
        index_bits: if swapped { narrow } else { wide },
    };
    let mut colour = Spec {
        subset: 0,
        channels: [source[0], source[1], source[2], 0],
        slots: [0, 1, 2, 0],
        count: 3,
        kind: kind_of(3, &colour_shape),
        mask: u16::MAX,
        anchor: 0,
        secondary: swapped,
        ..SPEC
    };
    if held && alpha != 3 {
        let slots: [usize; 2] = match alpha {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        };
        colour.channels = [source[slots[0]], source[slots[1]], 0, 0];
        colour.slots = [slots[0], slots[1], 0, 0];
        colour.count = 2;
        colour.kind = kind_of(2, &colour_shape);
    }
    plan.specs[0] = colour;
    plan.count = 1;
    if !(held && alpha == 3) {
        plan.specs[1] = Spec {
            subset: 0,
            channels: [source[3], 0, 0, 0],
            slots: [3, 0, 0, 0],
            count: 1,
            kind: kind_of(1, &lone_shape),
            mask: u16::MAX,
            anchor: 0,
            secondary: !swapped,
            ..SPEC
        };
        plan.count = 2;
    }
    plan
}

/// What a batch's passes over its blocks read of a choice's plan.
#[derive(Clone, Copy, Debug)]
pub(in crate::bc7::encode::analytic) struct Layout {
    /// The block's bits that are no plane's.
    pub(in crate::bc7::encode::analytic) header: u128,
    /// How many planes.
    pub(in crate::bc7::encode::analytic) count: u8,
    /// Whether the mode stores no alpha, which then decodes to 255.
    pub(in crate::bc7::encode::analytic) opaque: bool,
    /// Each plane's kind, its channels as `lean::lanes::Job::channels`
    /// holds them, alpha's place among its channels (4 for none), and its
    /// subset.
    pub(in crate::bc7::encode::analytic) kinds: [u8; 3],
    pub(in crate::bc7::encode::analytic) channels: [u8; 3],
    pub(in crate::bc7::encode::analytic) alpha: [u8; 3],
    pub(in crate::bc7::encode::analytic) masks: [u16; 3],
}

/// The layout of the plan of each choice, by its bits and whether its
/// alpha is held, as [`PLANS`] is laid out: twice the bits, and one more
/// where held.
pub(in crate::bc7::encode::analytic) static LAYOUTS: [Layout; 1024] = {
    let none = Layout {
        header: 0,
        count: 0,
        opaque: false,
        kinds: [0; 3],
        channels: [0; 3],
        alpha: [4; 3],
        masks: [0; 3],
    };
    let mut layouts = [none; 1024];
    let mut at = 0;
    while at < 1024 {
        let plan = &PLANS[at >> 1][at & 1];
        let layout = &mut layouts[at];
        layout.header = plan.header;
        layout.count = plan.count;
        if let Some(mode) = Mode::new((at >> 1 & 7) as u8) {
            layout.opaque = mode.info().alpha_bits == 0;
        }
        let mut index = 0;
        while index < plan.count as usize && index < 3 {
            let spec = &plan.specs[index];
            layout.kinds[index] = spec.kind;
            layout.masks[index] = spec.mask;
            let mut k = 0;
            while k < spec.count as usize && k < 4 {
                layout.channels[index] |= (spec.channels[k] & 3) << (2 * k);
                if spec.channels[k] == 3 {
                    layout.alpha[index] = k as u8;
                }
                k += 1;
            }
            index += 1;
        }
        at += 1;
    }
    layouts
};

/// Where each plane of each choice puts its fields in the block's bits, a
/// row of sixteen bytes a plane, for a group's rows to be turned into
/// lanes: each channel's first end, the first end's P-bit, the first
/// index, the anchor, and the subset's pixels and the anchors' (low byte
/// first), a byte each. A channel's second end follows its first, as an
/// end's P-bit follows the other's where each has its own.
pub(in crate::bc7::encode::analytic) static PLACES: [[[u8; 16]; 3]; 1024] = {
    let mut places = [[[0; 16]; 3]; 1024];
    let mut at = 0;
    while at < 1024 {
        let plan = &PLANS[at >> 1][at & 1];
        let mut index = 0;
        while index < plan.count as usize && index < 3 {
            let spec = &plan.specs[index];
            let row = &mut places[at][index];
            let mut k = 0;
            while k < spec.count as usize && k < 4 {
                row[k] = spec.ends[k][0];
                k += 1;
            }
            row[4] = spec.p_at[0];
            row[5] = spec.index_at;
            row[6] = spec.anchor;
            row[8] = spec.mask as u8;
            row[9] = (spec.mask >> 8) as u8;
            row[10] = spec.anchors as u8;
            row[11] = (spec.anchors >> 8) as u8;
            index += 1;
        }
        at += 1;
    }
    places
};
