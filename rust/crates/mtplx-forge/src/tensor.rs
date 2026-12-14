//! Host tensors and the one MLX operation the forge needs: affine quantization.
//!
//! The data movement of the conversion (stacking, splitting and transposing
//! experts, the `+1` norm shift) runs on host bytes, exactly; only
//! `mx.quantize` runs in MLX, through the same `libmlx` the Python runtime
//! links, so its bytes match Python's.

use mlx_rs::{Array, Dtype as MlxDtype};

use crate::safetensors::{Dtype, Tensor};
use crate::{ForgeError, Result};

const fn mlx_dtype(dtype: Dtype) -> MlxDtype {
    match dtype {
        Dtype::Bool => MlxDtype::Bool,
        Dtype::U8 => MlxDtype::Uint8,
        Dtype::U16 => MlxDtype::Uint16,
        Dtype::U32 => MlxDtype::Uint32,
        Dtype::U64 => MlxDtype::Uint64,
        Dtype::I8 => MlxDtype::Int8,
        Dtype::I16 => MlxDtype::Int16,
        Dtype::I32 => MlxDtype::Int32,
        Dtype::I64 => MlxDtype::Int64,
        Dtype::F16 => MlxDtype::Float16,
        Dtype::BF16 => MlxDtype::Bfloat16,
        Dtype::F32 => MlxDtype::Float32,
    }
}

fn host_dtype(dtype: MlxDtype) -> Result<Dtype> {
    Ok(match dtype {
        MlxDtype::Bool => Dtype::Bool,
        MlxDtype::Uint8 => Dtype::U8,
        MlxDtype::Uint16 => Dtype::U16,
        MlxDtype::Uint32 => Dtype::U32,
        MlxDtype::Uint64 => Dtype::U64,
        MlxDtype::Int8 => Dtype::I8,
        MlxDtype::Int16 => Dtype::I16,
        MlxDtype::Int32 => Dtype::I32,
        MlxDtype::Int64 => Dtype::I64,
        MlxDtype::Float16 => Dtype::F16,
        MlxDtype::Bfloat16 => Dtype::BF16,
        MlxDtype::Float32 => Dtype::F32,
        other => {
            return Err(ForgeError::failed(format!(
                "unsupported MLX dtype {other:?}"
            )));
        }
    })
}

/// An MLX array holding a copy of `tensor`.
///
/// # Errors
///
/// Fails when a dimension does not fit an `i32`.
pub fn to_array(tensor: &Tensor) -> Result<Array> {
    let shape = tensor
        .shape
        .iter()
        .map(|&dim| i32::try_from(dim).map_err(ForgeError::failed))
        .collect::<Result<Vec<i32>>>()?;
    // SAFETY: `data` holds exactly `numel * size` bytes of `dtype`, and MLX
    // copies them into its own buffer before this returns.
    Ok(unsafe {
        Array::from_raw_data(tensor.data.as_ptr().cast(), &shape, mlx_dtype(tensor.dtype))
    })
}

/// The row-major bytes of `array`, evaluated.
///
/// # Errors
///
/// Fails when MLX fails to evaluate the array.
pub fn from_array(array: &Array) -> Result<Tensor> {
    let array = array.contiguous()?;
    array.eval()?;
    let dtype = host_dtype(array.dtype())?;
    let shape: Vec<usize> = array
        .shape()
        .iter()
        .map(|&dim| usize::try_from(dim).map_err(ForgeError::failed))
        .collect::<Result<_>>()?;
    let bytes = array.nbytes();
    let data = if bytes == 0 {
        Vec::new()
    } else {
        // SAFETY: the array is evaluated and row-contiguous (`contiguous`
        // above), so its data pointer addresses `nbytes` readable bytes for
        // as long as `array` lives; they are copied out here.
        unsafe {
            let ptr = mlx_sys::mlx_array_data_uint8(array.as_ptr());
            if ptr.is_null() {
                return Err(ForgeError::failed("MLX returned no data"));
            }
            std::slice::from_raw_parts(ptr, bytes).to_vec()
        }
    };
    Ok(Tensor { dtype, shape, data })
}

/// `mx.quantize(weight, group_size=group, bits=bits)` (affine): the packed
/// `U32` codes, then the scales and biases in the weight's float type.
///
/// # Errors
///
/// Fails when MLX refuses the shape or the group.
pub fn quantize(weight: &Tensor, bits: i32, group: i32) -> Result<(Tensor, Tensor, Tensor)> {
    let array = to_array(weight)?;
    let options = mlx_rs::ops::QuantizeOptions {
        group_size: Some(group),
        bits: Some(bits),
        ..mlx_rs::ops::QuantizeOptions::default()
    };
    let (codes, scales, biases) =
        mlx_rs::ops::quantize(&array, options).map_err(ForgeError::failed)?;
    let biases = biases.ok_or_else(|| ForgeError::failed("affine quantize returned no biases"))?;
    Ok((
        from_array(&codes)?,
        from_array(&scales)?,
        from_array(&biases)?,
    ))
}

/// A bf16 value's f32.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// An f32 rounded to bf16 the way MLX rounds it (to nearest, ties to even;
/// NaN stays NaN).
#[must_use]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return u16::try_from((bits >> 16) | 0x40).unwrap_or(0x7fc0);
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

/// The bf16 words of a `BF16` tensor's bytes.
#[must_use]
pub fn bf16_words(data: &[u8]) -> Vec<u16> {
    data.chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

/// Bytes of bf16 words.
#[must_use]
pub fn words_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// `value + 1.0` on a bf16 vector, as MLX computes it (f32 add, round to bf16).
#[must_use]
pub fn shift_norm(tensor: &Tensor) -> Tensor {
    let words: Vec<u16> = bf16_words(&tensor.data)
        .into_iter()
        .map(|word| f32_to_bf16(bf16_to_f32(word) + 1.0))
        .collect();
    Tensor {
        dtype: tensor.dtype,
        shape: tensor.shape.clone(),
        data: words_bytes(&words),
    }
}

/// Swap two axes of a tensor (a copy in the new row-major order).
#[must_use]
pub fn swap_axes(tensor: &Tensor, a: usize, b: usize) -> Tensor {
    let rank = tensor.shape.len();
    let mut shape = tensor.shape.clone();
    shape.swap(a, b);
    let item = tensor.dtype.size();
    let mut strides = vec![1usize; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * tensor.shape[axis + 1];
    }
    let mut source_strides = strides.clone();
    source_strides.swap(a, b);
    let count = tensor.numel();
    let mut data = vec![0u8; count * item];
    let mut index = vec![0usize; rank];
    for out in 0..count {
        let offset: usize = index.iter().zip(&source_strides).map(|(i, s)| i * s).sum();
        data[out * item..(out + 1) * item]
            .copy_from_slice(&tensor.data[offset * item..(offset + 1) * item]);
        for axis in (0..rank).rev() {
            index[axis] += 1;
            if index[axis] < shape[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    Tensor {
        dtype: tensor.dtype,
        shape,
        data,
    }
}

/// Split a tensor into two equal halves along `axis`.
///
/// # Errors
///
/// Fails when the axis does not split evenly.
pub fn split_half(tensor: &Tensor, axis: usize) -> Result<(Tensor, Tensor)> {
    let dim = tensor.shape[axis];
    if !dim.is_multiple_of(2) {
        return Err(ForgeError::failed("cannot split an odd axis in two"));
    }
    let outer: usize = tensor.shape[..axis].iter().product();
    let inner: usize = tensor.shape[axis + 1..].iter().product::<usize>() * tensor.dtype.size();
    let half = dim / 2 * inner;
    let mut first = Vec::with_capacity(outer * half);
    let mut second = Vec::with_capacity(outer * half);
    for block in tensor.data.chunks_exact(dim * inner) {
        first.extend_from_slice(&block[..half]);
        second.extend_from_slice(&block[half..]);
    }
    let mut shape = tensor.shape.clone();
    shape[axis] = dim / 2;
    Ok((
        Tensor {
            dtype: tensor.dtype,
            shape: shape.clone(),
            data: first,
        },
        Tensor {
            dtype: tensor.dtype,
            shape,
            data: second,
        },
    ))
}

/// Stack same-shaped tensors along a new leading axis.
///
/// # Errors
///
/// Fails when the parts disagree in dtype or shape, or there are none.
pub fn stack(parts: &[Tensor]) -> Result<Tensor> {
    let first = parts
        .first()
        .ok_or_else(|| ForgeError::failed("nothing to stack"))?;
    let mut data = Vec::with_capacity(first.data.len() * parts.len());
    for part in parts {
        if part.dtype != first.dtype || part.shape != first.shape {
            return Err(ForgeError::failed("stacked experts disagree in shape"));
        }
        data.extend_from_slice(&part.data);
    }
    let mut shape = vec![parts.len()];
    shape.extend_from_slice(&first.shape);
    Ok(Tensor {
        dtype: first.dtype,
        shape,
        data,
    })
}
