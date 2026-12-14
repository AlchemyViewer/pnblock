//! BC7, the BPTC chapter's format of RGBA8 blocks: its tables, a block's
//! fields, and its decoders.

pub mod block;
pub(crate) mod fast;
pub(crate) mod reference;
pub(crate) mod tables;
