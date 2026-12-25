//! How the planes the fit kernel fits are laid out: a plane's kind, the
//! settings of its P-bits, each choice's [planes](Plan) as the lanes read
//! them, and where their fields go in a block's bits; and the numbers the
//! kernel, the lean fit and the quick fit share for them. The kernel, the
//! lean path and the predictor's lanes all read these, and none of them owns
//! them.

use crate::bc7::block::PBits;
use crate::bc7::choice::Choice;
use crate::bc7::encode::fit::planes::{Plan, Shape, Spec};
use crate::bptc;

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
const fn kind_of(n: u8, shape: &Shape) -> u8 {
    let mut kind = 0;
    while kind < KINDS {
        let k = &KIND_LIST[kind];
        let s = &k.shape;
        if k.n == n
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

/// What a batch's passes over its blocks read of a choice's planes.
#[derive(Clone, Copy, Debug)]
pub(in crate::bc7::encode::analytic) struct Layout {
    /// The block's bits that are no plane's: its mode, partition, rotation
    /// and index selection, and alpha held at 255.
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

/// The layout of each choice, by its bits and whether its alpha is held:
/// twice the bits, and one more where held.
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
        if let Some(choice) = Choice::from_bits((at >> 1) as u16) {
            let plan = Plan::of(choice, at & 1 != 0);
            let layout = &mut layouts[at];
            layout.header = header(choice, &plan);
            layout.opaque = choice.mode().info().alpha_bits == 0;
            let specs = plan.specs();
            layout.count = specs.len() as u8;
            let mut index = 0;
            while index < specs.len() {
                let spec = &specs[index];
                layout.kinds[index] = kind_of(spec.count, &spec.shape);
                layout.masks[index] = spec.mask;
                let mut k = 0;
                while k < spec.count {
                    let channel = spec.channels[k as usize];
                    layout.channels[index] |= channel << (2 * k);
                    if channel == 3 {
                        layout.alpha[index] = k;
                    }
                    k += 1;
                }
                index += 1;
            }
        }
        at += 1;
    }
    layouts
};

/// The bits of a block of `choice`, whose planes are `plan`, that are no
/// plane's.
const fn header(choice: Choice, plan: &Plan) -> u128 {
    let mode = choice.mode();
    let (m, at) = (mode.info(), mode.layout());
    let mut header = 1u128 << mode.number();
    if m.partition_bits != 0 {
        header |= (choice.partition() as u128) << at.partition;
    }
    if m.rotation_bits != 0 {
        header |= (choice.rotation() as u128) << at.rotation;
    }
    if m.index_selection_bits != 0 && choice.index_selector() {
        header |= 1 << at.index_selection;
    }
    if let Some((slot, most)) = plan.held {
        let mut end = 0;
        while end < 2 * m.subsets as usize {
            header |= (most as u128) << at.endpoint(m, slot as usize, end);
            end += 1;
        }
    }
    header
}

/// Where each plane of each choice puts its fields in the block's bits, a
/// row of sixteen bytes a plane, for a group's rows to be turned into
/// lanes: each channel's first end, the first end's P-bit, the first
/// index, the anchor, and the subset's pixels and the anchors' (low byte
/// first), a byte each. A channel's second end follows its first, as an
/// end's P-bit follows the other's where each has its own. Each pixel's
/// index follows those before it, an anchor's a bit short.
pub(in crate::bc7::encode::analytic) static PLACES: [[[u8; 16]; 3]; 1024] = {
    let mut places = [[[0; 16]; 3]; 1024];
    let mut at = 0;
    while at < 1024 {
        if let Some(choice) = Choice::from_bits((at >> 1) as u16) {
            let plan = Plan::of(choice, at & 1 != 0);
            let specs = plan.specs();
            let mut index = 0;
            while index < specs.len() {
                places[at][index] = places_of(choice, &specs[index]);
                index += 1;
            }
        }
        at += 1;
    }
    places
};

/// The row of [`PLACES`] of the plane `spec` of `choice`.
const fn places_of(choice: Choice, spec: &Spec) -> [u8; 16] {
    let mode = choice.mode();
    let (m, at) = (mode.info(), mode.layout());
    let end = 2 * spec.subset as usize;
    let mut row = [0; 16];
    let mut k = 0;
    while k < spec.count as usize {
        row[k] = at.endpoint(m, spec.slots[k] as usize, end);
        k += 1;
    }
    if m.endpoint_p_bits + m.shared_p_bits != 0 {
        row[4] = at.p_bits + m.p_bit_of(end) as u8;
    }
    row[5] = if spec.secondary {
        at.indices + 16 * m.index_bits - m.subsets
    } else {
        at.indices
    };
    row[6] = spec.anchor;
    // The pixels that are their own subset's anchors.
    let anchors = bptc::anchors(m.subsets, choice.partition());
    let subsets = bptc::partition(m.subsets, choice.partition());
    let mut own = 0u16;
    let mut subset = 0;
    while subset < 3 {
        let pixel = anchors[subset] as usize;
        if subsets[pixel] as usize == subset {
            own |= 1 << pixel;
        }
        subset += 1;
    }
    [row[8], row[9]] = spec.mask.to_le_bytes();
    [row[10], row[11]] = own.to_le_bytes();
    row
}
