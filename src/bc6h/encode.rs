//! What BC6H's encoder stands on: the rules that make an image's values ones
//! a block can hold ([`input`]), and the blocks of one colour ([`solid`]).
//! A block's bytes are its [`Fields`](super::fields::Fields)' to write.

pub(crate) mod input;
pub(crate) mod solid;
