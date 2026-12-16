//! Which partitions are scored: the gates on a block's variance and on its
//! channels' moving apart, the shortlists by the places of the block's
//! pixels along its axis, and the partitions into three found by splitting
//! the block twice.

use super::super::model::Principal;
use super::super::stats::{Moments, SECOND, Stats, matched, nearest};
use super::Shortlist;
use super::bounds::count4;
use super::curves::Model;

/// Whether partitions are worth scoring for a plane of the block's in
/// `channels` with the outline `outline`, by the gates
/// ([`Tuning::gates`]): a channel's variance of at least `variance` a
/// pixel, each channel's by its weight, and what no line reaches at least
/// 16 in all and more than 1/250 of the whole.
pub(super) fn gated(
    whole: &Moments,
    channels: &[usize],
    weight: &[f32; 4],
    outline: &Principal,
    variance: f32,
) -> bool {
    let n = whole.n as f32;
    if n == 0.0 {
        return false;
    }
    let mut most = 0.0f32;
    for &channel in channels {
        most = most.max(weight[channel] * whole.scatter(channel, channel) as f32);
    }
    let line = outline.trace - outline.l1;
    most >= variance * n * n && line >= 16.0 * n && line > 0.004 * outline.trace
}

/// Whether some channel of the block moves apart from the others, which
/// is what a lone plane of modes 4 and 5 is for ([`Tuning::correlation`]):
/// on a block with alpha, alpha's correlation with a colour under 0.995;
/// otherwise, or failing that, the least correlation of two colours that
/// vary under 0.85. A block that varies little has none.
pub(super) fn moves_apart(whole: &Moments, opaque: bool) -> bool {
    let n = whole.n as f32;
    if n == 0.0 {
        return false;
    }
    // Sums of products about the mean.
    let c = |i: usize, j: usize| whole.scatter(i, j) as f32 / n;
    let correlation = |i: usize, j: usize| {
        let (a, b) = (c(i, i), c(j, j));
        if a == 0.0 || b == 0.0 {
            1.0
        } else {
            c(i, j).abs() / super::super::sqrt(a * b)
        }
    };
    let channels = if opaque { 3 } else { 4 };
    let most = (0..channels).map(|k| c(k, k)).fold(0.0f32, f32::max);
    if opaque {
        if most < 32.0 {
            return false;
        }
    } else {
        if most < 16.0 {
            return false;
        }
        if c(3, 3) != 0.0 && (0..3).map(|k| correlation(3, k)).fold(1.0f32, f32::min) < 0.995 {
            return true;
        }
    }
    let varies = |k: usize| c(k, k) > 16.0;
    if (0..3).filter(|&k| varies(k)).count() < 2 {
        return false;
    }
    let mut least = 1.0f32;
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        if varies(i) && varies(j) {
            least = least.min(correlation(i, j));
        }
    }
    least < 0.85
}

/// The partition into three for mode 0, of the first sixteen, and for mode
/// 2, of all of them, found by splitting the block twice
/// ([`Tuning::split`]), or nothing where it cannot be split so.
///
/// The block splits first at the mean of its pixels' places along its
/// axis. The part whose pixels lie farther from their mean, summed, splits
/// again between its darkest and its brightest pixel by the sum of the
/// channels, each of its pixels going with the nearer. Each partition is
/// then scored by how many pixels it puts with the same others, under the
/// best of the six ways to match its subsets to the three parts.
pub(super) fn split(
    stats: &Stats,
    channels: &[usize],
    model: &Model<'_>,
    outline: &Principal,
) -> Option<(u8, u8)> {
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
    upper &= present;
    let lower = present & !upper;
    if upper == 0 || lower == 0 {
        return None;
    }
    let spread = |mask: u16| {
        let moments = stats.subset(mask);
        let mut sum = 0.0;
        for &channel in channels {
            sum += model.weight[channel] * moments.scatter(channel, channel) as f32;
        }
        sum / moments.n as f32
    };
    let half = if spread(upper) > spread(lower) {
        upper
    } else {
        lower
    };
    if half.count_ones() < 2 {
        return None;
    }
    // The darkest pixel of the half by the sum of the channels, the first
    // of the least alike, and the brightest, the last of the greatest: one
    // least and one greatest of whole numbers with each pixel's number in
    // their low bits, a lane a pixel.
    let mut bright = [0u32; 16];
    for &channel in channels {
        for (bright, &x) in bright.iter_mut().zip(&stats.x[channel]) {
            *bright += u32::from(x);
        }
    }
    let (mut least, mut most) = (u32::MAX, 0);
    for (pixel, &bright) in bright.iter().enumerate() {
        let key = bright << 4 | pixel as u32;
        let inside = half >> pixel & 1 != 0;
        least = least.min(if inside { key } else { u32::MAX });
        most = most.max(if inside { key } else { 0 });
    }
    let (dark, light) = ((least & 15) as usize, (most & 15) as usize);
    if dark == light {
        return None;
    }
    // Each pixel's squared distance to the two, each channel's by its
    // weight, summed in the channels' order: a lane a pixel.
    let (mut to_light, mut to_dark) = ([0f32; 16], [0f32; 16]);
    for &channel in channels {
        let x = &stats.x[channel];
        let (l, d) = (f32::from(x[light]), f32::from(x[dark]));
        let w = model.weight[channel];
        for (pixel, &x) in x.iter().enumerate() {
            let x = f32::from(x);
            let (a, b) = (x - l, x - d);
            to_light[pixel] += w * a * a;
            to_dark[pixel] += w * b * b;
        }
    }
    let mut near_light = 0u16;
    for (pixel, (to_light, to_dark)) in to_light.iter().zip(&to_dark).enumerate() {
        near_light |= u16::from(to_light <= to_dark) << pixel;
    }
    near_light &= half;
    let parts = [present & !half, half & !near_light, near_light];
    Some(matched(parts, present))
}

/// Each pixel's place along `outline`'s axis, the principal axis of the
/// block in `channels`, the pixels the image lacks at nothing.
pub(super) fn places(
    stats: &Stats,
    channels: &[usize],
    model: &Model<'_>,
    outline: &Principal,
) -> [f32; 16] {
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

/// The sum of squares about their mean of the places of the pixels of
/// `mask`, of which there are `n`: the sum of the squares less the square
/// of the sum over the count.
pub(super) fn within(at: &[f32; 16], mask: u16) -> f32 {
    // The mask's pixels in order, as a loop over all sixteen that passed
    // the others over would add them: the same sums.
    let n = mask.count_ones() as f32;
    let (mut sum, mut squares) = (0.0, 0.0);
    let mut bits = mask;
    while bits != 0 {
        let at = at[bits.trailing_zeros() as usize];
        bits &= bits - 1;
        sum += at;
        squares += at * at;
    }
    if n == 0.0 {
        0.0
    } else {
        squares - sum * sum / n
    }
}

/// The partitions to score, a bit each. `outline` is that of the whole
/// block in `channels`.
pub(super) fn shortlist(
    stats: &Stats,
    channels: &[usize],
    model: &Model<'_>,
    outline: &Principal,
) -> u64 {
    let (by_shape, by_sign, count) = match model.tuning.shortlist {
        Shortlist::Every => return u64::MAX,
        Shortlist::Shape(count) => (true, false, count),
        Shortlist::Proxy(count) => (false, false, count),
        Shortlist::Sign(count) => (true, true, count),
    };
    let count = usize::from(count).min(64);
    if count == 0 {
        return 0;
    }
    let present = stats.mask;
    let at = places(stats, channels, model, outline);
    let mut score = [0f32; 64];
    if by_shape {
        let mut upper = 0u16;
        if by_sign {
            // Each pixel by its side of the mean place.
            let n = present.count_ones() as f32;
            let mut total = 0.0;
            for (pixel, &at) in at.iter().enumerate() {
                if present >> pixel & 1 != 0 {
                    total += at;
                }
            }
            for (pixel, &at) in at.iter().enumerate() {
                upper |= u16::from(n * at > total) << pixel;
            }
            upper &= present;
        } else {
            // The split of the places in two with the least spread within
            // the parts: each pixel's place as the last of the lower part.
            let mut least = f32::INFINITY;
            for (pixel, &bound) in at.iter().enumerate() {
                if present >> pixel & 1 == 0 {
                    continue;
                }
                let mut lower = 0u16;
                for (other, &place) in at.iter().enumerate() {
                    lower |= u16::from(place <= bound) << other;
                }
                lower &= present;
                if lower == present {
                    continue;
                }
                let spread = within(&at, lower) + within(&at, present & !lower);
                if spread < least {
                    least = spread;
                    upper = present & !lower;
                }
            }
        }
        // The pixels a partition puts on the other side either way round:
        // those it does not, of the pixels there are.
        let n = present.count_ones();
        if count == 1 {
            return 1 << nearest(upper, present);
        }
        for (scores, masks) in score
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(SECOND.as_chunks::<4>().0)
        {
            let apart = count4(core::array::from_fn(|at| (upper ^ masks[at]) & present));
            for (score, apart) in scores.iter_mut().zip(apart) {
                *score = apart.min(n - apart) as f32;
            }
        }
    } else {
        for (score, &mask) in score.iter_mut().zip(&SECOND) {
            *score = within(&at, present & !mask) + within(&at, present & mask);
        }
    }
    if count >= 64 {
        return u64::MAX;
    }
    // The `count` least by score, of two alike the lower partition: kept
    // in order as the partitions are met in theirs.
    let mut kept = [(0f32, 0u8); 64];
    let mut held = 0;
    for (partition, &score) in score.iter().enumerate() {
        if held == count && score.total_cmp(&kept[count - 1].0).is_ge() {
            continue;
        }
        let mut at = held.min(count - 1);
        while at > 0 && kept[at - 1].0.total_cmp(&score).is_gt() {
            kept[at] = kept[at - 1];
            at -= 1;
        }
        kept[at] = (score, partition as u8);
        held = (held + 1).min(count);
    }
    let mut chosen = 0;
    for &(_, partition) in &kept[..held] {
        chosen |= 1 << partition;
    }
    chosen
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
