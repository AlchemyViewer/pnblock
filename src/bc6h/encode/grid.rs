//! The endpoints a mode can store: [`Grid`].

use crate::bc6h::fields::sign_extend;
use crate::bc6h::palette::unquantize;
use crate::bc6h::tables::ModeInfo;

/// Endpoints of so many bits, and how far from the first of a block the
/// others may be.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    bits: u8,
    pub(crate) signed: bool,
    /// The least endpoint and the greatest.
    pub(crate) ends: [i32; 2],
    /// How far a step of an endpoint takes what is interpolated.
    pub(crate) step: f64,
    /// The least and the greatest difference from the first endpoint in each
    /// channel, where the others are stored so.
    pub(crate) limits: Option<[[i32; 2]; 3]>,
}

impl Grid {
    /// The endpoints of `mode`.
    pub(crate) fn of(mode: &ModeInfo, signed: bool) -> Self {
        let mut grid = Self::free(mode.endpoint_bits, signed);
        if mode.transformed {
            grid.limits = Some(mode.delta_bits.map(|bits| {
                let reach = 1 << (bits - 1);
                [-reach, reach - 1]
            }));
        }
        grid
    }

    /// Endpoints of `bits` bits, however far apart.
    pub(crate) fn free(bits: u8, signed: bool) -> Self {
        // Signed, the least number of so many bits is left out: of sixteen
        // it means minus infinity, and of fewer the same as the next.
        let ends = if signed {
            let top = (1 << (bits - 1)) - 1;
            [-top, top]
        } else {
            [0, (1 << bits) - 1]
        };
        Self {
            bits,
            signed,
            ends,
            step: f64::from(1 << (16 - bits)),
            limits: None,
        }
    }

    /// What `end` is once it has sixteen bits.
    pub(crate) fn wide(&self, end: i32) -> i32 {
        unquantize(end, self.bits, self.signed)
    }

    /// The least and the greatest endpoint once they have sixteen bits.
    pub(crate) fn range(&self) -> [f64; 2] {
        self.ends.map(|end| f64::from(self.wide(end)))
    }

    /// The endpoint nearest to `wide`, a number of sixteen bits.
    pub(crate) fn nearest(&self, wide: f64) -> i32 {
        let [least, most] = self.ends;
        let near = ((wide / self.step) as i32).clamp(least, most);
        let mut best = (f64::INFINITY, near);
        for end in near - 1..=near + 1 {
            if (least..=most).contains(&end) {
                let apart = (f64::from(self.wide(end)) - wide).abs();
                if apart < best.0 {
                    best = (apart, end);
                }
            }
        }
        best.1
    }

    /// Whether `end` is an endpoint.
    pub(crate) fn has(&self, end: i32) -> bool {
        (self.ends[0]..=self.ends[1]).contains(&end)
    }

    /// Whether a block whose first endpoint is `first` in `channel` can store
    /// `other` as another.
    ///
    /// The decoder wraps the sum of the first and a difference, so an endpoint
    /// near one end of the range is near the other end too.
    pub(crate) fn holds(&self, channel: usize, [first, other]: [i32; 2]) -> bool {
        self.has(first)
            && self.has(other)
            && self.limits.is_none_or(|limits| {
                let [down, up] = limits[channel];
                let apart = sign_extend(other - first, self.bits);
                down <= apart && apart <= up
            })
    }

    /// The least and the greatest that an endpoint may be beside a first of
    /// `first`, in numbers of sixteen bits, where it may be from the first of
    /// `limits` to the second steps from it.
    pub(crate) fn reach(&self, first: f64, limits: [i32; 2]) -> [f64; 2] {
        let [least, most] = self.range();
        let [down, up] = limits.map(|apart| first + f64::from(apart) * self.step);
        [down.max(least), up.min(most)]
    }

    /// The endpoint nearest to `other` that a block can store in `channel`
    /// whose first is `first`.
    pub(crate) fn in_reach(&self, channel: usize, first: i32, other: i32) -> i32 {
        if self.holds(channel, [first, other]) {
            return other;
        }
        let [down, up] = self.limits.map_or(self.ends, |limits| {
            let [down, up] = limits[channel];
            [first + down, first + up]
        });
        other.clamp(down, up).clamp(self.ends[0], self.ends[1])
    }

    /// The middle of what decodes to `value`, among numbers of sixteen bits.
    pub(crate) fn middle(&self, value: f64) -> f64 {
        let scale = if self.signed { 32.0 } else { 64.0 };
        let magnitude = (value.abs() + 0.5) * scale / 31.0;
        if value < 0.0 {
            -magnitude
        } else if value > 0.0 || !self.signed {
            magnitude
        } else {
            // What is under 0 and scales to it is on its other side.
            0.0
        }
    }
}
