//! Reading what JavaScript passes, and turning pnblock's refusals into
//! errors to throw.
//!
//! An argument or an option of the wrong type throws a `TypeError`, and one
//! out of its range a `RangeError`. What only an image's sizes or formats
//! together make wrong throws a `PnblockError`.

use js_sys::{
    Array, Number, Object, RangeError, Reflect, TypeError, Uint8Array, Uint8ClampedArray,
};
use pnblock::Error;
use wasm_bindgen::{JsCast, JsValue};

/// An option object of the caller's: `undefined` and `null` read as one
/// with no options set.
pub(crate) struct Options {
    object: Option<Object>,
}

impl Options {
    /// Reads `value` as an option object, whose keys must be among `known`.
    pub(crate) fn new(value: Option<impl Into<JsValue>>, known: &[&str]) -> Result<Self, JsValue> {
        let value = value.map_or(JsValue::UNDEFINED, Into::into);
        if value.is_undefined() || value.is_null() {
            return Ok(Self { object: None });
        }
        if !value.is_object() || value.is_function() || Array::is_array(&value) {
            return Err(type_error("options must be an object"));
        }
        let object: Object = value.unchecked_into();
        for key in Object::keys(&object).iter() {
            let key = key.as_string().unwrap_or_default();
            if !known.contains(&key.as_str()) {
                return Err(type_error(&format!(
                    "options has no \"{key}\": it takes {}",
                    known.join(", ")
                )));
            }
        }
        Ok(Self {
            object: Some(object),
        })
    }

    /// The value at `key`, where it is neither `undefined` nor `null`.
    pub(crate) fn value(&self, key: &str) -> Result<Option<JsValue>, JsValue> {
        let Some(object) = &self.object else {
            return Ok(None);
        };
        let value = Reflect::get(object, &JsValue::from_str(key))?;
        Ok((!value.is_undefined() && !value.is_null()).then_some(value))
    }

    /// A boolean, `false` where it is not given.
    pub(crate) fn bool(&self, key: &str) -> Result<bool, JsValue> {
        self.value(key)?.map_or(Ok(false), |value| {
            value
                .as_bool()
                .ok_or_else(|| type_error(&format!("{} must be a boolean", name(key))))
        })
    }

    /// The value that a name among `choices` stands for.
    pub(crate) fn choice<T: Copy>(
        &self,
        key: &str,
        choices: &[(&str, T)],
    ) -> Result<Option<T>, JsValue> {
        self.value(key)?
            .map(|value| choice(&value, &name(key), choices))
            .transpose()
    }

    /// An integer from 0 to `max`.
    #[cfg(feature = "encode")]
    pub(crate) fn integer(&self, key: &str, max: u32) -> Result<Option<u32>, JsValue> {
        self.value(key)?
            .map(|value| integer(&value, &name(key), max))
            .transpose()
    }
}

/// The name of the option `key` in an error's message.
pub(crate) fn name(key: &str) -> String {
    format!("options.{key}")
}

/// The value that the string `value`, one of the names among `choices`,
/// stands for.
pub(crate) fn choice<T: Copy>(
    value: &JsValue,
    name: &str,
    choices: &[(&str, T)],
) -> Result<T, JsValue> {
    let Some(given) = value.as_string() else {
        return Err(type_error(&format!("{name} must be a string")));
    };
    let found = choices.iter().find(|(known, _)| *known == given);
    found.map(|&(_, meant)| meant).ok_or_else(|| {
        let known: Vec<&str> = choices.iter().map(|&(known, _)| known).collect();
        range_error(&format!(
            "{name} is \"{given}\", not one of {}",
            known.join(", ")
        ))
    })
}

/// The number `value` as an integer from 0 to `max`.
#[cfg(feature = "encode")]
pub(crate) fn integer(value: &JsValue, name: &str, max: u32) -> Result<u32, JsValue> {
    let number = value
        .as_f64()
        .ok_or_else(|| type_error(&format!("{name} must be a number")))?;
    whole(number, name, max)
}

/// `number` as an integer from 0 to `max`.
pub(crate) fn whole(number: f64, name: &str, max: u32) -> Result<u32, JsValue> {
    if number.fract() == 0.0 && number >= 0.0 && number <= f64::from(max) {
        Ok(number as u32)
    } else {
        // Written by JavaScript, as Rust would bring its own code for it
        // into the module.
        let number = Number::from(number).to_string_with_radix(10);
        let number = number.map_or_else(|_| String::new(), String::from);
        Err(range_error(&format!(
            "{name} is {number}, not an integer from 0 to {max}"
        )))
    }
}

/// An image's width and height.
pub(crate) fn size(width: f64, height: f64) -> Result<(u32, u32), JsValue> {
    Ok((
        whole(width, "width", u32::MAX)?,
        whole(height, "height", u32::MAX)?,
    ))
}

/// The bytes of `value`, a `Uint8Array` (as Node's `Buffer` is) or a
/// `Uint8ClampedArray`, where they are: none is copied.
pub(crate) fn bytes(value: &JsValue, name: &str) -> Result<Uint8Array, JsValue> {
    if let Some(bytes) = value.dyn_ref::<Uint8Array>() {
        return Ok(bytes.clone());
    }
    let clamped = value.dyn_ref::<Uint8ClampedArray>().ok_or_else(|| {
        type_error(&format!(
            "{name} must be a Uint8Array or a Uint8ClampedArray"
        ))
    })?;
    Ok(Uint8Array::new_with_byte_offset_and_length(
        &clamped.buffer(),
        clamped.byte_offset(),
        clamped.length(),
    ))
}

/// `bytes`, copied into the module's memory.
pub(crate) fn copied(bytes: &Uint8Array) -> Result<Vec<u8>, JsValue> {
    let mut copy = zeros(bytes.length() as usize)?;
    bytes.copy_to(&mut copy);
    Ok(copy)
}

/// `len` zeros in the module's memory, or a `PnblockError` where it has no
/// room for them.
pub(crate) fn zeros(len: usize) -> Result<Vec<u8>, JsValue> {
    let mut zeros = Vec::new();
    if zeros.try_reserve_exact(len).is_err() {
        return Err(error(
            "tooLarge",
            &format!("the module's memory has no room for {len} bytes"),
        ));
    }
    zeros.resize(len, 0);
    Ok(zeros)
}

/// Swaps `height` rows of `row` bytes, `stride` apart, top for bottom.
pub(crate) fn flip(data: &mut [u8], height: u32, row: usize, stride: usize) {
    let height = height as usize;
    for top in 0..height / 2 {
        let (above, below) = data.split_at_mut((height - 1 - top) * stride);
        above[top * stride..][..row].swap_with_slice(&mut below[..row]);
    }
}

/// A `TypeError`.
pub(crate) fn type_error(message: &str) -> JsValue {
    TypeError::new(message).into()
}

/// A `RangeError`.
pub(crate) fn range_error(message: &str) -> JsValue {
    RangeError::new(message).into()
}

/// An `Error` named `PnblockError`, whose `code` says what was wrong.
pub(crate) fn error(code: &str, message: &str) -> JsValue {
    let error = js_sys::Error::new(message);
    error.set_name("PnblockError");
    set(&error, "code", code);
    error.into()
}

/// The refusal of an image of more bytes than the module can address.
pub(crate) fn too_large(width: u32, height: u32) -> JsValue {
    error(
        "tooLarge",
        &format!("an image of {width} by {height} is more than the module can address"),
    )
}

/// The refusal of `found` bytes of blocks, where an image takes `expected`.
pub(crate) fn blocks_size(width: u32, height: u32, expected: usize, found: usize) -> JsValue {
    error(
        "badBlocksSize",
        &format!("an image of {width} by {height} takes {expected} bytes of blocks, not {found}"),
    )
}

/// A pnblock error as a `PnblockError`, with the code its C API's status
/// has.
pub(crate) fn thrown(e: Error) -> JsValue {
    let code = match e {
        Error::Blocks { .. } => "badBlocksSize",
        Error::Stride { .. } => "badStride",
        Error::Pixels { .. } => "badPixelsSize",
        Error::Format { .. } | Error::Source { .. } => "badPixelFormat",
        Error::Above { .. } => "badAboveSize",
        Error::TooLarge { .. } => "tooLarge",
        _ => "other",
    };
    error(code, &e.to_string())
}

/// Sets `key` on `object`, an object of the bindings' own making.
pub(crate) fn set(object: &Object, key: &str, value: impl Into<JsValue>) {
    // Setting a property of a new, ordinary object cannot fail: it is
    // neither frozen nor a proxy.
    let _ = Reflect::set(object, &JsValue::from_str(key), &value.into());
}
