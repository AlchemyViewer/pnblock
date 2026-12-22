//! The rules for a block told its choice: where the choice is a rule's,
//! the rule's block, so that the choices of the blocks an encode made make
//! its blocks again.

use fearless_simd::Level;

use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::bc7::encode::fit::Fitted;
use crate::bc7::encode::grey::{self, Grey};
use crate::bc7::encode::solid;
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;

/// The block a rule makes of `texels` told `choice`, where the choice is
/// the rule's: a block of one colour told the solid block's choice; and
/// where `greys`, as at every effort but the reference, a block of one
/// channel told mode 6, coded as one channel by a search at `level`, the
/// encoder's, and a grey block of two values told mode 3's first
/// partition. None where the choice told is no rule's, and a block's fit
/// codes it.
pub(crate) fn ruled(
    level: Level,
    texels: &Texels,
    choice: Choice,
    weigh: &Weigh,
    greys: bool,
) -> Option<Fitted> {
    if choice == solid::CHOICE
        && let Some(color) = texels.solid()
    {
        return Some(Fitted {
            block: solid::block(color),
            error: 0,
        });
    }
    if !greys {
        return None;
    }
    let grey = Grey::of(texels)?;
    if choice.mode() == Mode::ALL[6] {
        return Some(grey::fitted(level, &grey, &weigh.at(texels.opaque()).weights).0);
    }
    if choice.mode() == Mode::ALL[3] && choice.partition() == 0 {
        return grey::two(&grey).map(|block| Fitted { block, error: 0 });
    }
    None
}
