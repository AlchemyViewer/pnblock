//! The whole block's choices: mode 6, and modes 5 and 4 with every rotation
//! and index selection.

use super::super::model::{
    M4_COLOR_2, M4_COLOR_3, M4_LONE_2, M4_LONE_3, M5_COLOR, M5_LONE, M6, M6_HELD, Principal,
};
use super::super::stats::{Stats, parts};
use super::curves::{Model, Reading, pair_of, same};
use super::{Part, Sink, choice};

/// Mode 6, and modes 5 and 4, those the tuning predicts, offered to `sink`
/// for the block `stats` is of. Gives the whole block's outline in the
/// channels mode 6 fits, `channels`, and whether mode 6 is predicted under
/// [`Tuning::settle`](super::super::Tuning::settle). `held` says alpha is held.
pub(super) fn whole_block(
    stats: &Stats,
    model: &Model<'_>,
    held: bool,
    weights: &[u32; 4],
    channels: &[usize],
    sink: &mut impl Sink,
) -> (Principal, bool) {
    let tuning = model.tuning;
    let has = |mode: u8| tuning.modes >> mode & 1 != 0;
    let outline = model.outline(&stats.whole, channels);
    let mut settled = false;
    if has(6) {
        let kind = if held { M6_HELD } else { M6 };
        let (predicted, part) = model.cost_of(kind, &model.read(stats.whole.n, channels, &outline));
        settled = predicted < tuning.settle;
        let none = Part::default();
        sink.offer(choice(6, 0, 0, false), predicted, || [part, none, none]);
    }
    let modes = [has(5), has(4)];
    if modes[0] || modes[1] {
        rotations(
            stats,
            model,
            held,
            weights,
            (channels, &outline),
            modes,
            sink,
        );
    }
    (outline, settled)
}

/// Modes 5 and 4 offered to `sink`: mode 5's four rotations, then mode 4's
/// with its index selector clear and then set. `whole` is the block's
/// outline in the channels mode 6 fits, and `modes` says whether modes 5
/// and 4 are predicted.
#[inline(never)]
fn rotations(
    stats: &Stats,
    model: &Model<'_>,
    held: bool,
    weights: &[u32; 4],
    whole: (&[usize], &Principal),
    modes: [bool; 2],
    sink: &mut impl Sink,
) {
    let (whole_channels, whole_outline) = whole;
    let n = stats.whole.n;
    let tied = stats.whole.tied();
    // For each rotation, what the model reads of the colour plane and
    // whether it has three channels, and of the lone plane, which costs
    // nothing where it is not fitted: each read once for the kinds of both
    // modes.
    let mut colors = [Reading::default(); 4];
    let mut three = [false; 4];
    let mut lone = [Reading::NONE; 4];
    let mut fitted = [false; 4];
    for rotation in 0..4 {
        let mut source = [0usize, 1, 2, 3];
        if rotation != 0 {
            source.swap(3, rotation - 1);
        }
        // Held alpha and any channel of weight 0 are left out.
        let mut channels = [0; 3];
        let mut count = 0;
        for &channel in &source[..3] {
            if !(held && channel == 3) && weights[channel] != 0 {
                channels[count] = channel;
                count += 1;
            }
        }
        let channels = &channels[..count];
        let outline = if same(channels, whole_channels) {
            *whole_outline
        } else {
            model.outline(&stats.whole, channels)
        };
        colors[rotation] = model.read(n, channels, &outline);
        three[rotation] = count == 3;
        let alone = source[3];
        if !(held && alone == 3) && weights[alone] != 0 {
            let outline = model.outline(&stats.whole, &[alone]);
            lone[rotation] = model.read(n, &[alone], &outline);
            fitted[rotation] = true;
        }
    }
    let none = Part::default();
    let families = [
        (modes[0], 5, false, M5_COLOR, M5_LONE),
        // The selector gives the colours three bits of index and the lone
        // channel two.
        (modes[1], 4, false, M4_COLOR_2, M4_LONE_3),
        (modes[1], 4, true, M4_COLOR_3, M4_LONE_2),
    ];
    for (wanted, mode, selector, color, alone) in families {
        if !wanted {
            continue;
        }
        for rotation in 0..4 {
            if parts(tied, rotation) {
                continue;
            }
            let kind = if three[rotation] {
                color
            } else {
                pair_of(color)
            };
            let (a, first) = model.cost_of(kind, &colors[rotation]);
            let (b, second) = model.cost_of(alone, &lone[rotation]);
            let predicted = if fitted[rotation] { a + b } else { a };
            let second = if fitted[rotation] { second } else { none };
            sink.offer(choice(mode, 0, rotation as u8, selector), predicted, || {
                [first, second, none]
            });
        }
    }
}
