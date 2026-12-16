//! The whole block's choices: mode 6, and modes 5 and 4 with every rotation
//! and index selection, the general way and the lean way, where every
//! channel has some weight and the curves are read.

use super::super::model::{
    M4_COLOR_2, M4_COLOR_3, M4_LONE_2, M4_LONE_3, M5_COLOR, M5_LONE, M6, M6_HELD, Place, Principal,
    Scatter, scatter,
};
use super::super::stats::{Moments, Stats, parts};
use super::curves::{Model, Reading, fixed, n_of, pair_of, read_at, same, turned};
use super::subsets::part_of;
use super::{Axes, Part, Sink, choice};

/// Mode 6, and modes 5 and 4 where `modes` says, offered to `sink` for the
/// block `stats` is of, the general way: any weights, either form. Gives
/// the whole block's outline in the channels mode 6 fits,
/// `whole_channels`, and whether mode 6 is predicted under
/// [`Tuning::settle`]. `held` says alpha is held.
pub(super) fn whole_general(
    stats: &Stats,
    model: &Model<'_>,
    held: bool,
    weights: &[u32; 4],
    whole_channels: &[usize],
    modes: [bool; 2],
    sink: &mut impl Sink,
) -> (Principal, bool) {
    let tuning = model.tuning;
    let whole = &stats.whole;
    let n = whole.n;
    // The block's scatter matrix, made once for the planes of all its
    // pixels.
    let scatter = scatter(whole);
    let whole_outline = model.outline_in(&scatter, whole_channels);
    let mut settled = false;
    if tuning.modes >> 6 & 1 != 0 {
        let kind = if held { M6_HELD } else { M6 };
        let span = model.ranges(stats, u16::MAX, whole_channels);
        let reading = model.read_in(n, whole_channels, &whole_outline, span);
        let (predicted, part) = model.cost_in(kind, &reading);
        settled = predicted < tuning.settle;
        let none = Part::default();
        sink.offer(choice(6, 0, 0, false), predicted, || [part, none, none]);
    }
    if modes[0] || modes[1] {
        let whole = (whole_channels, &whole_outline);
        rotations(stats, model, held, weights, whole, modes, sink);
    }
    (whole_outline, settled)
}

/// [`whole_general`] where every channel has some weight and the model
/// reads its curves, and the block has some pixel: the whole block's
/// outline and each rotation's planes in channels known here, outlined
/// from the block's scatter matrix, and each kind's cost read in place.
/// `six` says mode 6 is predicted. `HELD` says alpha is held, `UNIT` that
/// every weight is 1, and `FULL` that the image has every pixel of the
/// block, by whose count, 16, and its square a division is a
/// multiplication, to the bit. The axes the fit would find again are kept
/// in `axes`.
#[inline(never)]
pub(super) fn whole_lean<const HELD: bool, const UNIT: bool, const FULL: bool>(
    model: &Model<'_>,
    whole: &Moments,
    six: bool,
    modes: [bool; 2],
    sink: &mut impl Sink,
    axes: &mut Axes,
) -> (Principal, bool) {
    let n = whole.n;
    let scatter = scatter(whole);
    let channels: &[usize] = if HELD { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    let outline = if HELD {
        turned::<3, UNIT>(model, &scatter, [0, 1, 2], Axes::WHOLE, axes)
    } else {
        turned::<4, UNIT>(model, &scatter, [0, 1, 2, 3], Axes::WHOLE, axes)
    };
    if HELD {
        // Rotation 0's colours are the whole block's channels.
        axes.planes[Axes::ROTATION] = axes.planes[Axes::WHOLE];
        axes.keys[Axes::ROTATION] = axes.keys[Axes::WHOLE];
    }
    let mut settled = false;
    if six {
        let kind = if HELD { M6_HELD } else { M6 };
        let reading = read_at::<UNIT, FULL>(model, n, channels, &outline);
        let predicted =
            model.families.six.costs::<UNIT>(n_of::<FULL>(n), reading)[usize::from(!HELD)];
        settled = predicted < model.tuning.settle;
        let none = Part::default();
        sink.offer(choice(6, 0, 0, false), predicted, || {
            [part_of(model, kind, n, &outline, channels), none, none]
        });
    }
    if modes[0] || modes[1] {
        let tied = whole.tied();
        lean::<HELD, UNIT, FULL, _>(model, n, &scatter, &outline, (modes, tied), sink, axes);
    }
    (outline, settled)
}

/// Modes 5 and 4 offered to `sink`: mode 5's four rotations, then mode 4's
/// with its index selector clear and then set. `whole` is the block's
/// outline in the channels mode 6 fits, and `modes` says whether modes 5
/// and 4 are predicted.
#[inline(never)]
pub(super) fn rotations(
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
    let spans = model.spans();
    // For each rotation, what the model reads of the colour plane and
    // whether it has three channels, and of the lone plane, which costs
    // nothing where it is not fitted: each read once for the kinds of both
    // modes.
    let mut colours = [Reading::default(); 4];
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
        let span = if spans {
            model.apart(stats, u16::MAX, channels, &outline)
        } else {
            0.0
        };
        colours[rotation] = model.read(n, channels, &outline, span);
        three[rotation] = count == 3;
        let alone = source[3];
        if !(held && alone == 3) && weights[alone] != 0 {
            let outline = model.outline(&stats.whole, &[alone]);
            let span = if spans {
                model.ranges(stats, u16::MAX, &[alone])
            } else {
                0.0
            };
            lone[rotation] = model.read(n, &[alone], &outline, span);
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
    for (wanted, mode, selector, colour, alone) in families {
        if !wanted {
            continue;
        }
        for rotation in 0..4 {
            if parts(tied, rotation) {
                continue;
            }
            let kind = if three[rotation] {
                colour
            } else {
                pair_of(colour)
            };
            let (a, first) = model.cost_of(kind, &colours[rotation]);
            let (b, second) = model.cost_of(alone, &lone[rotation]);
            let predicted = if fitted[rotation] { a + b } else { a };
            let second = if fitted[rotation] { second } else { none };
            sink.offer(choice(mode, 0, rotation as u8, selector), predicted, || {
                [first, second, none]
            });
        }
    }
}

/// [`rotations`] where every channel has some weight and the model reads
/// its curves: each rotation's planes in channels known here, outlined
/// from the block's scatter matrix `scatter`, and each kind's cost read
/// in place. `n` is the block's count of pixels, which is not 0, and
/// `whole` its outline in the channels mode 6 fits; `modes` says whether
/// modes 5 and 4 are predicted, and which colours are tied
/// ([`Moments::tied`]), whose rotations are left out. `HELD` says alpha is
/// held, `UNIT` that every weight is 1, and `FULL` that `n` is 16. The
/// axes of the colours of three channels, which the fit would find again,
/// are kept in `axes`.
#[inline(never)]
pub(super) fn lean<const HELD: bool, const UNIT: bool, const FULL: bool, S: Sink>(
    model: &Model<'_>,
    n: u32,
    scatter: &Scatter,
    whole: &Principal,
    (modes, tied): ([bool; 2], u8),
    sink: &mut S,
    axes: &mut Axes,
) {
    // The colours of each rotation, and the channel it puts alone. Held
    // alpha is left out of the colours, and is never alone: rotation 0
    // has no lone plane.
    const COLOURS: [&[usize]; 4] = [&[0, 1, 2], &[3, 1, 2], &[0, 3, 2], &[0, 1, 3]];
    const HELD_COLOURS: [&[usize]; 4] = [&[0, 1, 2], &[1, 2], &[0, 2], &[0, 1]];
    const ALONE: [usize; 4] = [3, 0, 1, 2];
    let nf = n_of::<FULL>(n);
    let read = |channels: &[usize], outline: &Principal| {
        read_at::<UNIT, FULL>(model, n, channels, outline)
    };
    let colours: [&[usize]; 4] = if HELD { HELD_COLOURS } else { COLOURS };
    // Each plane's outline, from the matrix's entries, the channels known.
    let outline_1 = |c: usize| fixed::<1, UNIT>(model, scatter, [c]);
    let outline_2 = |c: usize, d: usize| fixed::<2, UNIT>(model, scatter, [c, d]);
    let mut outline_3 = |channels: [usize; 3], rotation: usize| {
        turned::<3, UNIT>(model, scatter, channels, Axes::ROTATION + rotation, axes)
    };
    let outlines: [Principal; 8] = if HELD {
        [
            *whole,
            outline_2(1, 2),
            outline_2(0, 2),
            outline_2(0, 1),
            Principal::default(),
            outline_1(0),
            outline_1(1),
            outline_1(2),
        ]
    } else {
        [
            outline_3([0, 1, 2], 0),
            outline_3([3, 1, 2], 1),
            outline_3([0, 3, 2], 2),
            outline_3([0, 1, 3], 3),
            outline_1(3),
            outline_1(0),
            outline_1(1),
            outline_1(2),
        ]
    };
    let readings: [(f32, f32, Place); 8] = core::array::from_fn(|plane| {
        if plane < 4 {
            read(colours[plane], &outlines[plane])
        } else {
            read(&[ALONE[plane - 4]], &outlines[plane])
        }
    });
    let part = |kind: usize, plane: usize, channels: &[usize]| {
        part_of(model, kind, n, &outlines[plane], channels)
    };
    let none = Part::default();
    let families = [
        (modes[0], 5, false, M5_COLOR, M5_LONE),
        // The selector gives the colours three bits of index and the lone
        // channel two.
        (modes[1], 4, false, M4_COLOR_2, M4_LONE_3),
        (modes[1], 4, true, M4_COLOR_3, M4_LONE_2),
    ];
    // Each family's four rotations' predictions, in the order offered:
    // each plane's cost in the three families' kinds at once.
    let laid = model.families;
    let wanted = [modes[0], modes[1], modes[1]];
    let mut predicted = [f32::INFINITY; 12];
    for rotation in 0..4 {
        let colours = if HELD && rotation != 0 {
            &laid.paired
        } else {
            &laid.colour
        };
        let colour = colours.costs::<UNIT>(nf, readings[rotation]);
        let fitted = !HELD || rotation != 0;
        let lone = laid.lone.costs::<UNIT>(nf, readings[4 + rotation]);
        for family in 0..3 {
            let both = if fitted {
                colour[family] + lone[family]
            } else {
                colour[family]
            };
            let offered = wanted[family] && !parts(tied, rotation);
            predicted[4 * family + rotation] = if offered { both } else { f32::INFINITY };
        }
    }
    if S::LEAST {
        // A sink that keeps the first of the least it is offered, offered
        // only the first of the least of these, keeps what it keeps offered
        // all of them in order. Found by neighbours, of two alike the
        // earlier, so that each key stays the first least of a run of them;
        // no prediction (never NaN) of a family not asked for, at infinity,
        // is under any other.
        let mut keys: [(f32, u8); 16] = core::array::from_fn(|at| {
            (
                if at < 12 {
                    predicted[at]
                } else {
                    f32::INFINITY
                },
                at as u8,
            )
        });
        for width in [8, 4, 2, 1] {
            for at in 0..width {
                let (low, high) = (keys[2 * at], keys[2 * at + 1]);
                keys[at] = if high.0 < low.0 { high } else { low };
            }
        }
        let (least, at) = keys[0];
        let (wanted, mode, selector, _, _) = families[usize::from(at / 4)];
        if wanted {
            sink.offer(choice(mode, 0, at % 4, selector), least, || [none; 3]);
        }
        return;
    }
    for (at, &(wanted, mode, selector, colour, alone)) in families.iter().enumerate() {
        if !wanted {
            continue;
        }
        for rotation in 0..4 {
            if parts(tied, rotation) {
                continue;
            }
            let kind = if HELD && rotation != 0 {
                pair_of(colour)
            } else {
                colour
            };
            let fitted = !HELD || rotation != 0;
            sink.offer(
                choice(mode, 0, rotation as u8, selector),
                predicted[4 * at + rotation],
                || {
                    let first = part(kind, rotation, colours[rotation]);
                    let second = if fitted {
                        part(alone, 4 + rotation, &[ALONE[rotation]])
                    } else {
                        none
                    };
                    [first, second, none]
                },
            );
        }
    }
}
