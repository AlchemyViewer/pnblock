//! The auto traits each public type has. Losing one would break code that
//! relies on it, so each is held here, where a change that loses one fails
//! to build.
//!
//! Every type is `Send`, `Sync` and `Unpin`, and so is every iterator the
//! crate returns. Every type is also `UnwindSafe` and `RefUnwindSafe`, but
//! for [`Job`] and [`PixelsMut`]: each holds a mutable borrow, so is
//! `RefUnwindSafe` alone. The measuring hooks behind the `unstable-measure`
//! feature may change in any release, so they aren't held here.

use std::panic::{RefUnwindSafe, UnwindSafe};

#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{
    AlphaCounts, Block, Choice, Encoder, Job, Mode, PBits, PackError, Report, Scratch, Settings,
};
use pnblock::{
    Decoder, Effort, Error, Format, Level, Metric, PixelFormat, Pixels, PixelsMut, Profile,
    Transfer,
};
use pnblock::{bc6h, rgtc, s3tc};

/// Builds where `T` can be sent to and shared with other threads, and
/// moved when pinned.
fn threads<T: Send + Sync + Unpin>() {}

/// Builds where `T` can be used after a panic unwinds past it.
fn unwinds<T: UnwindSafe + RefUnwindSafe>() {}

/// Builds where `T` can be used through a shared borrow after a panic
/// unwinds past it.
fn unwinds_shared<T: RefUnwindSafe>() {}

/// Builds where the iterator `T` can be sent to and shared with other
/// threads, moved when pinned, and used after a panic unwinds past it.
fn iterates<T: Iterator + Send + Sync + Unpin + UnwindSafe + RefUnwindSafe>(_: &T) {}

#[test]
fn every_public_type_has_its_auto_traits() {
    threads::<Decoder>();
    threads::<Effort>();
    threads::<Error>();
    threads::<Format>();
    threads::<Level>();
    threads::<Metric>();
    threads::<PixelFormat>();
    threads::<Pixels<'static>>();
    threads::<PixelsMut<'static>>();
    threads::<Profile>();
    threads::<Transfer>();
    threads::<AlphaCounts>();
    threads::<Block>();
    threads::<Choice>();
    threads::<Encoder>();
    threads::<Job<'static>>();
    threads::<Mode>();
    threads::<PBits>();
    threads::<PackError>();
    #[cfg(feature = "unstable-rdo")]
    threads::<Rdo>();
    threads::<Report>();
    threads::<Scratch>();
    threads::<Settings>();
    threads::<bc6h::Encoder>();
    #[cfg(feature = "parallel")]
    threads::<bc6h::Job<'static>>();
    threads::<bc6h::Report>();
    threads::<bc6h::Settings>();
    threads::<rgtc::Channel>();
    threads::<rgtc::Encoder>();
    #[cfg(feature = "parallel")]
    threads::<rgtc::Job<'static>>();
    threads::<rgtc::Mode>();
    threads::<rgtc::Report>();
    threads::<rgtc::Settings>();
    threads::<s3tc::Encoder>();
    #[cfg(feature = "parallel")]
    threads::<s3tc::Job<'static>>();
    threads::<s3tc::Mode>();
    threads::<s3tc::Report>();
    threads::<s3tc::Settings>();

    unwinds::<Decoder>();
    unwinds::<Effort>();
    unwinds::<Error>();
    unwinds::<Format>();
    unwinds::<Level>();
    unwinds::<Metric>();
    unwinds::<PixelFormat>();
    unwinds::<Pixels<'static>>();
    unwinds::<Profile>();
    unwinds::<Transfer>();
    unwinds::<AlphaCounts>();
    unwinds::<Block>();
    unwinds::<Choice>();
    unwinds::<Encoder>();
    unwinds::<Mode>();
    unwinds::<PBits>();
    unwinds::<PackError>();
    #[cfg(feature = "unstable-rdo")]
    unwinds::<Rdo>();
    unwinds::<Report>();
    unwinds::<Scratch>();
    unwinds::<Settings>();
    unwinds::<bc6h::Encoder>();
    unwinds::<bc6h::Report>();
    unwinds::<bc6h::Settings>();
    unwinds::<rgtc::Channel>();
    unwinds::<rgtc::Encoder>();
    unwinds::<rgtc::Mode>();
    unwinds::<rgtc::Report>();
    unwinds::<rgtc::Settings>();
    unwinds::<s3tc::Encoder>();
    unwinds::<s3tc::Mode>();
    unwinds::<s3tc::Report>();
    unwinds::<s3tc::Settings>();

    // A mutable borrow isn't `UnwindSafe`, but is `RefUnwindSafe`.
    unwinds_shared::<PixelsMut<'static>>();
    unwinds_shared::<Job<'static>>();
    #[cfg(feature = "parallel")]
    unwinds_shared::<bc6h::Job<'static>>();
    #[cfg(feature = "parallel")]
    unwinds_shared::<rgtc::Job<'static>>();
    #[cfg(feature = "parallel")]
    unwinds_shared::<s3tc::Job<'static>>();

    iterates(&Choice::all());
    iterates(&Choice::of_mode(Mode::new(6).expect("a mode")));
    iterates(&Level::available());
}
