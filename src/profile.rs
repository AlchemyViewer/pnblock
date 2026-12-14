//! Whose arithmetic a decode follows where a format allows more than one
//! answer: [`Profile`].

/// Whose arithmetic a [`Decoder`](crate::Decoder) follows where a
/// format leaves the rounding open.
///
/// BC1 to BC5's specifications give real numbers, which decoders round as
/// they choose. BC6H and BC7 are exact by theirs, in integer steps, and
/// decode alike under every profile.
///
/// A decoder takes [`Profile::Exact`] unless
/// [`Decoder::with_profile`](crate::Decoder::with_profile) sets another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Profile {
    /// Each value is the exact one, rounded to nearest. BC1 to BC3's
    /// colours widen to eight bits by repeating their top bits, and their
    /// thirds and halves round halves up. BC3's alpha and BC4 and BC5
    /// take exact sevenths and fifths, rounded to the output's precision.
    /// A signed endpoint of -128 is read as -127 before the endpoints are
    /// compared.
    #[default]
    Exact,
}
