//! Which partitions into two are scored: every one, or the one nearest the
//! split of the block's pixels at their mean along its axis.

use super::super::model::Principal;
use super::super::stats::{Stats, nearest};
use super::Shortlist;
use super::curves::Model;

/// Each pixel's place along `outline`'s axis, the principal axis of the
/// block in `channels`, the pixels the image lacks at nothing.
fn places(stats: &Stats, channels: &[usize], model: &Model<'_>, outline: &Principal) -> [f32; 16] {
    // Every pixel's, as a pixel the image lacks has nothing in any
    // channel, and then those at nothing.
    let mut at = [0f32; 16];
    for (index, &channel) in channels.iter().enumerate() {
        let scale = model.weight[channel] * outline.axis[index];
        for (at, &x) in at.iter_mut().zip(&stats.x[channel]) {
            *at += scale * f32::from(x);
        }
    }
    for (pixel, at) in at.iter_mut().enumerate() {
        if stats.mask >> pixel & 1 == 0 {
            *at = 0.0;
        }
    }
    at
}

/// The partitions to score, a bit each. `outline` is that of the whole
/// block in `channels`.
pub(super) fn shortlist(
    stats: &Stats,
    channels: &[usize],
    model: &Model<'_>,
    outline: &Principal,
) -> u64 {
    if model.tuning.shortlist == Shortlist::Every {
        return u64::MAX;
    }
    // Each pixel by its side of the mean place.
    let present = stats.mask;
    let at = places(stats, channels, model, outline);
    let n = present.count_ones() as f32;
    let mut total = 0.0;
    for (pixel, &at) in at.iter().enumerate() {
        if present >> pixel & 1 != 0 {
            total += at;
        }
    }
    let mut upper = 0u16;
    for (pixel, &at) in at.iter().enumerate() {
        upper |= u16::from(n * at > total) << pixel;
    }
    1 << nearest(upper & present, present)
}

/// The kinds of the modes in `modes` (each one's number and kind) that the
/// tuning predicts, one or two, and how many.
pub(super) fn wanted(model: &Model<'_>, modes: &[(u8, usize)]) -> ([usize; 2], usize) {
    let mut kinds = [0; 2];
    let mut wanted = 0;
    for &(mode, kind) in modes {
        if model.tuning.modes >> mode & 1 != 0 && wanted < 2 {
            kinds[wanted] = kind;
            wanted += 1;
        }
    }
    (kinds, wanted)
}
