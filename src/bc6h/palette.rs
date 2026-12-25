//! What a block's endpoints decode to, a step of the specification at a
//! time, in integers: to sixteen bits ([`unquantize`]), between the two
//! ([`between`]), and to a half float ([`value`], [`bits`]). The reference
//! decoder reads them, and the encoder's exact errors.

/// The section's unquantization of `x`, an endpoint of `epb` bits once
/// transformed, to 16 bits.
pub(crate) const fn unquantize(x: i32, epb: u8, signed: bool) -> i32 {
    let epb = epb as i32;
    if !signed {
        if epb >= 15 {
            x
        } else if x == 0 {
            0
        } else if x == (1 << epb) - 1 {
            0xFFFF
        } else {
            ((x << 15) + 0x4000) >> (epb - 1)
        }
    } else if epb >= 16 {
        x
    } else {
        let (negative, x) = if x < 0 { (true, -x) } else { (false, x) };
        let unq = if x == 0 {
            0
        } else if x >= (1 << (epb - 1)) - 1 {
            0x7FFF
        } else {
            ((x << 15) + 0x4000) >> (epb - 1)
        };
        if negative { -unq } else { unq }
    }
}

/// What lies `weight` 64ths of the way from the first of `ends` to the
/// second: the BPTC chapter's equation 2, whose shift rounds toward minus
/// infinity.
pub(crate) const fn between(ends: [i32; 2], weight: i32) -> i32 {
    ((64 - weight) * ends[0] + weight * ends[1] + 32) >> 6
}

/// The section's final unquantization of an interpolated `i`, as a whole
/// number: a half float's bits, or minus the bits of its magnitude.
pub(crate) const fn value(i: i32, signed: bool) -> i32 {
    if signed {
        let magnitude = (i.abs() * 31) >> 5;
        if i < 0 { -magnitude } else { magnitude }
    } else {
        (i * 31) >> 6
    }
}

/// The bits of the half float that `value` stands for.
///
/// A value of 0 is +0, whatever it was made from: a signed -1 scales to a
/// magnitude of 0, which graphics hardware gives as +0, where the section's
/// pseudocode taken word for word gives -0.
pub(crate) const fn bits(value: i32) -> u16 {
    let magnitude = value.unsigned_abs() as u16;
    if value < 0 {
        magnitude | 0x8000
    } else {
        magnitude
    }
}
