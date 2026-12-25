//! What BC6H's encoder stands on: the rules that make an image's values ones
//! a block can hold ([`input`]), the values of a block and what an error in
//! each counts for ([`texels`]), and the blocks of one colour ([`solid`]).
//! A block's bytes are its [`Fields`]' to write.
//!
//! And the search for the best block there is ([`exhaustive`]), which has the
//! fits of a mode of one subset ([`fit`]) and of two ([`two`]). Those have
//! the pixels that share a line ([`part`]), where a fit of them begins
//! ([`shapes`]), and the endpoints that a mode can store ([`grid`]).

pub(crate) mod exhaustive;
pub(crate) mod fit;
pub(crate) mod grid;
pub(crate) mod input;
pub(crate) mod part;
pub(crate) mod shapes;
pub(crate) mod solid;
pub(crate) mod texels;
pub(crate) mod two;

use super::fields::Fields;

/// A block, and its error against the values it was fitted to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fitted {
    pub(crate) fields: Fields,
    /// The squared error of every value by its weight. Where the weights are
    /// whole numbers it is one too, and exact.
    pub(crate) error: f64,
}
