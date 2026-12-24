//! Reading what JavaScript passes, and turning pnblock's refusals into
//! errors to throw.
//!
//! An argument or an option of the wrong type throws a `TypeError`, and one
//! out of its range a `RangeError`. What only an image's sizes or formats
//! together make wrong throws a `PnblockError`.
//!
//! A JavaScript call that throws must be caught. An exception that isn't
//! leaves through the module's functions without a word to them: what they
//! hold is never freed, and a `Bc7Encoder` that was encoding refuses every
//! call after it. So what can throw for a value of the caller's, or for want
//! of memory, is called through [`checked`], and never through `js_sys`'s
//! own.

use js_sys::{Number, Object, RangeError, Reflect, TypeError, Uint8Array, Uint8ClampedArray};
use pnblock::Error;
use wasm_bindgen::{JsCast, JsValue};

/// JavaScript's own functions, whose exceptions come back as errors.
mod checked {
    use js_sys::{Array, Object, Uint8Array};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        /// The keys of `object`. A proxy's may throw.
        #[wasm_bindgen(catch, js_namespace = Object)]
        pub(super) fn keys(object: &Object) -> Result<Array, JsValue>;

        /// Whether `value` is an array. It throws for a revoked proxy.
        #[wasm_bindgen(catch, js_namespace = Array, js_name = isArray)]
        pub(super) fn is_array(value: &JsValue) -> Result<bool, JsValue>;

        /// A typed array of any kind. Its sizes are read as they are, and
        /// made numbers in Rust ([`super::size_of`]): made so by JavaScript,
        /// once the call has been caught, a caller's own value could throw.
        pub(super) type TypedArray;

        #[wasm_bindgen(catch, method, getter)]
        pub(super) fn buffer(this: &TypedArray) -> Result<JsValue, JsValue>;

        #[wasm_bindgen(catch, method, getter, js_name = byteOffset)]
        pub(super) fn byte_offset(this: &TypedArray) -> Result<JsValue, JsValue>;

        #[wasm_bindgen(catch, method, getter, js_name = byteLength)]
        pub(super) fn byte_length(this: &TypedArray) -> Result<JsValue, JsValue>;

        /// `Uint8Array`, by its constructors.
        #[wasm_bindgen(extends = Uint8Array, js_name = Uint8Array)]
        pub(super) type Bytes;

        /// The `length` bytes of `buffer` from `offset` on, where they are.
        /// It throws where the buffer has been transferred away.
        #[wasm_bindgen(catch, constructor, js_class = "Uint8Array")]
        pub(super) fn of(buffer: &JsValue, offset: f64, length: f64) -> Result<Bytes, JsValue>;

        /// `length` zeros. It throws where there is no memory for them.
        #[wasm_bindgen(catch, constructor, js_class = "Uint8Array")]
        pub(super) fn zeros(length: f64) -> Result<Bytes, JsValue>;
    }
}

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
        if !value.is_object() || value.is_function() || checked::is_array(&value)? {
            return Err(type_error("options must be an object"));
        }
        let object: Object = value.unchecked_into();
        for key in checked::keys(&object)?.iter() {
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
///
/// An argument that is to be one comes here as it was passed, and not as an
/// `f64`: JavaScript would make a number of it, of `null` a 0.
pub(crate) fn integer(value: &JsValue, name: &str, max: u32) -> Result<u32, JsValue> {
    let number = value
        .as_f64()
        .ok_or_else(|| type_error(&format!("{name} must be a number")))?;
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
pub(crate) fn size(width: &JsValue, height: &JsValue) -> Result<(u32, u32), JsValue> {
    Ok((
        integer(width, "width", u32::MAX)?,
        integer(height, "height", u32::MAX)?,
    ))
}

/// A size a typed array gives, as a float: that of one over 4 GiB, or that far
/// into its buffer, is no `u32`.
fn size_of(size: &JsValue) -> Result<f64, JsValue> {
    size.as_f64()
        .ok_or_else(|| type_error("an array's own size must be a number"))
}

/// The bytes of a typed array of the caller's, where they are.
pub(crate) struct Bytes(checked::TypedArray);

impl Bytes {
    /// The bytes of `array`, a typed array of any kind.
    pub(crate) fn of(array: &impl JsCast) -> Self {
        let array: &JsValue = array.as_ref();
        Self(array.clone().unchecked_into())
    }

    /// How many there are: none once the array's buffer has been transferred
    /// to another thread, and the most a `usize` holds where there are more.
    pub(crate) fn len(&self) -> Result<usize, JsValue> {
        Ok(size_of(&self.0.byte_length()?)? as usize)
    }

    /// The first `len`, no more than there are, copied into the module's
    /// memory.
    pub(crate) fn copied(&self, len: usize) -> Result<Vec<u8>, JsValue> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut copy = zeros(len)?;
        // Seen as bytes only now that there is room for them: making it may
        // have moved the module's memory, which the array may be a part of.
        // It is refused then, as one whose buffer was transferred.
        let offset = size_of(&self.0.byte_offset()?)?;
        let bytes = checked::Bytes::of(&self.0.buffer()?, offset, len as f64)?;
        // Of what isn't a buffer JavaScript makes an array of another length,
        // and the copy would panic. This array is JavaScript's own, whose
        // length can be read without a throw.
        if bytes.length() as usize != len {
            return Err(type_error("an array's own buffer must hold its bytes"));
        }
        bytes.copy_to(&mut copy);
        Ok(copy)
    }
}

/// The bytes of `value`, a `Uint8Array` (as Node's `Buffer` is) or a
/// `Uint8ClampedArray`.
pub(crate) fn bytes(value: &JsValue, name: &str) -> Result<Bytes, JsValue> {
    if value.is_instance_of::<Uint8Array>() || value.is_instance_of::<Uint8ClampedArray>() {
        return Ok(Bytes::of(value));
    }
    Err(type_error(&format!(
        "{name} must be a Uint8Array or a Uint8ClampedArray"
    )))
}

/// `bytes`, copied out of the module into a `Uint8Array` of their own, or a
/// `PnblockError` where JavaScript has no room for them.
pub(crate) fn copied_out(bytes: &[u8]) -> Result<Uint8Array, JsValue> {
    let len = bytes.len();
    let Ok(copy) = checked::Bytes::zeros(len as f64) else {
        return Err(error(
            "tooLarge",
            &format!("JavaScript has no room for a result of {len} bytes"),
        ));
    };
    copy.copy_from(bytes);
    Ok(copy.unchecked_into())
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
/// has, or as a `RangeError` where an option alone is wrong.
pub(crate) fn thrown(e: Error) -> JsValue {
    let code = match e {
        Error::Blocks { .. } => "badBlocksSize",
        Error::Stride { .. } => "badStride",
        Error::Pixels { .. } => "badPixelsSize",
        Error::Format { .. } | Error::Source { .. } => "badPixelFormat",
        Error::Above { .. } => "badAboveSize",
        Error::TooLarge { .. } => "tooLarge",
        // Wrong by themselves, whatever the image is.
        Error::Weights { .. } => return range_error(&format!("options.metric: {e}")),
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
