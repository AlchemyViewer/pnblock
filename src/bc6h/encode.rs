//! What BC6H's encoder stands on: the rules that make an image's values ones
//! a block can hold ([`input`]), the values of a block and what an error in
//! each counts for ([`texels`]), the blocks of one colour ([`solid`]), the
//! fit of a mode ([`fit`]), and the search of them all ([`exhaustive`]).
//! A block's bytes are its [`Fields`](super::fields::Fields)' to write.

pub(crate) mod exhaustive;
pub(crate) mod fit;
pub(crate) mod input;
pub(crate) mod solid;
pub(crate) mod texels;

use super::fields::Fields;

/// A block, and its error against the values it was fitted to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fitted {
    pub(crate) fields: Fields,
    /// The squared error of every value by its weight. Where the weights are
    /// whole numbers it is one too, and exact.
    pub(crate) error: f64,
}
