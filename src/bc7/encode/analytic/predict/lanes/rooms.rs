//! The room the predictor's lanes write in: made on an encode's stack, or
//! kept in a scratch from one encode to the next.

use fearless_simd::prelude::*;

use super::super::super::kernel::{F, Room, repeated};
use super::threes;

/// The predictor's room, set up once an encode or kept in a scratch
/// ([`KeptRooms`]): the lanes' arrays ([`Room`]); for Default's ranking the
/// least each partition into two could be predicted at (`listed::rank`);
/// and for the partitions into three each different subset's cost in mode
/// 2, the first of them in mode 0 written in `leasts`, which the ranking
/// has read by then ([`threes::Costs`]).
pub(crate) struct Rooms<S: Simd> {
    pub(in crate::bc7::encode::analytic) lanes: Room<S>,
    pub(super) leasts: [F<S>; 64],
    pub(super) threes: [F<S>; threes::SUBSETS],
}

impl<S: Simd> Rooms<S> {
    /// Room for an encode's groups at `simd`'s instruction set. Out of
    /// line, as [`Room::new`] is, so that it is written where its caller
    /// keeps it.
    #[inline(never)]
    pub(super) fn new(simd: S) -> Self {
        let zero = simd.vectorize(
            #[inline(always)]
            || F::splat(simd, 0.0),
        );
        Self {
            lanes: Room::new(simd),
            leasts: repeated(zero),
            threes: repeated(zero),
        }
    }
}

/// The predictor's room ([`Rooms`]) as a [`Scratch`](crate::bc7::Scratch)
/// keeps it from one encode to the next, for the lean efforts' encodes
/// (which use its [`Room`]) as well as the predictor's. Each instruction
/// set's vectors are a type of their own, so the room is kept at the one it
/// was last set up for, or at none yet; an encode at another sets it up
/// again. An encode at an instruction set with no variant here makes its
/// room on the stack, as an encode without a scratch does.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    expect(
        clippy::large_enum_variant,
        reason = "a scratch is on the heap, and boxing the room would allocate"
    )
)]
pub(crate) enum KeptRooms {
    /// No room set up yet.
    None,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512(Rooms<fearless_simd::x86::Avx512>),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2(Rooms<fearless_simd::x86::Avx2>),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse4_2(Rooms<fearless_simd::x86::Sse4_2>),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse2(Rooms<fearless_simd::x86::Sse2>),
    #[cfg(target_arch = "aarch64")]
    Neon(Rooms<fearless_simd::aarch64::Neon>),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    WasmSimd128(Rooms<fearless_simd::wasm32::WasmSimd128>),
    /// On a target with none of the instruction sets above, where
    /// fearless_simd always has its fallback.
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2",
            target_feature = "fxsr"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    Fallback(Rooms<fearless_simd::Fallback>),
}

impl KeptRooms {
    /// The room at `simd`'s instruction set, set up there if it was kept at
    /// another or at none; none where no variant keeps it.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn at<S: Simd>(
        &mut self,
        simd: S,
    ) -> Option<&mut Rooms<S>> {
        if self.held::<S>().is_none() {
            self.set_up(simd);
        }
        self.held::<S>()
    }

    /// The room, where it is kept at `S`'s instruction set.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn held<S: Simd>(&mut self) -> Option<&mut Rooms<S>> {
        let rooms: &mut dyn core::any::Any = match self {
            Self::None => return None,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(rooms) => rooms,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2(rooms) => rooms,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse4_2(rooms) => rooms,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2(rooms) => rooms,
            #[cfg(target_arch = "aarch64")]
            Self::Neon(rooms) => rooms,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::WasmSimd128(rooms) => rooms,
            #[cfg(not(any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_feature = "sse2",
                    target_feature = "fxsr"
                ),
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            Self::Fallback(rooms) => rooms,
        };
        rooms.downcast_mut()
    }

    /// Sets the room up at `simd`'s instruction set. Out of line, so that
    /// its frame is no part of an encode's.
    ///
    /// The room is made on the stack, in this frame, and copied in: the
    /// compiler writes a call's value through a reference only once the
    /// call has returned. Made here as `Self::Avx2(Rooms::new(token))` and
    /// the like, it was made on the stack twice over.
    #[inline(never)]
    fn set_up<S: Simd>(&mut self, simd: S) {
        *self = Self::of(simd);
    }

    /// The room set up at `simd`'s instruction set, where a variant keeps
    /// it there; none otherwise. Out of line, so that the room is written
    /// in place of its value, where [`KeptRooms::set_up`] keeps it.
    #[inline(never)]
    fn of<S: Simd>(simd: S) -> Self {
        let token: &dyn core::any::Any = &simd;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            use fearless_simd::x86::{Avx2, Avx512, Sse2, Sse4_2};
            if let Some(&token) = token.downcast_ref::<Avx512>() {
                return Self::Avx512(Rooms::new(token));
            }
            if let Some(&token) = token.downcast_ref::<Avx2>() {
                return Self::Avx2(Rooms::new(token));
            }
            if let Some(&token) = token.downcast_ref::<Sse4_2>() {
                return Self::Sse4_2(Rooms::new(token));
            }
            if let Some(&token) = token.downcast_ref::<Sse2>() {
                return Self::Sse2(Rooms::new(token));
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(&token) = token.downcast_ref::<fearless_simd::aarch64::Neon>() {
            return Self::Neon(Rooms::new(token));
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(&token) = token.downcast_ref::<fearless_simd::wasm32::WasmSimd128>() {
            return Self::WasmSimd128(Rooms::new(token));
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "sse2",
                target_feature = "fxsr"
            ),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        if let Some(&token) = token.downcast_ref::<fearless_simd::Fallback>() {
            return Self::Fallback(Rooms::new(token));
        }
        Self::None
    }
}
