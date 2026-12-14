//! Pillow's bicubic resample (`Image.resize(size, Image.BICUBIC)` of an RGB
//! image: `libImaging/Resample.c`), bit for bit.
//!
//! Two separable passes, each output pixel a sum of input pixels weighted by
//! Keys' cubic (`a = -0.5`), stretched by the scale when shrinking. The
//! weights are computed in double, normalized to sum to one, then rounded to
//! 22-bit fixed point; each pass rounds its sums to bytes, which the second
//! pass reads. Pillow 13 runs the vertical pass first when the height shrinks
//! by more than twice what the width does. The kernel is written as Pillow's
//! source reads; fused as clang may compile it (`fmadd`), it gave the same
//! bytes on 400 random sizes, the fixed-point rounding absorbing the last bit.

use num_traits::ToPrimitive;

use crate::RgbImage;

/// `PRECISION_BITS`: the fixed-point weights' fraction bits.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// The bicubic filter's support, in input pixels at scale one.
const SUPPORT: f64 = 2.0;

/// `bicubic_filter`: Keys' cubic convolution kernel with `a = -0.5`.
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// One axis' weights (`precompute_coeffs` and `normalize_coeffs_8bpc`):
/// for each output pixel, its first input pixel, how many it reads, and
/// `ksize` fixed-point weights.
struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

impl Coeffs {
    fn new(in_size: u32, out_size: u32) -> Self {
        let scale = f64::from(in_size) / f64::from(out_size);
        let filterscale = scale.max(1.0);
        let support = SUPPORT * filterscale;
        let ksize = support.ceil().to_usize().unwrap_or(0) * 2 + 1;
        let size = i64::from(in_size);
        let one = f64::from(1_u32 << PRECISION_BITS);
        let mut bounds = Vec::with_capacity(out_size as usize);
        let mut weights = vec![0_i32; out_size as usize * ksize];
        let mut kernel = vec![0.0_f64; ksize];
        for out in 0..out_size {
            let center = (f64::from(out) + 0.5) * scale;
            let ss = 1.0 / filterscale;
            // `(int)` truncates toward zero, as `to_i64` does.
            let xmin = (center - support + 0.5).to_i64().unwrap_or(0).max(0);
            let xmax = (center + support + 0.5).to_i64().unwrap_or(0).min(size) - xmin;
            let count = usize::try_from(xmax).unwrap_or(0).min(ksize);
            kernel.fill(0.0);
            let mut total = 0.0;
            for (x, k) in (0_i64..).zip(kernel.iter_mut().take(count)) {
                let at = (x + xmin).to_f64().unwrap_or(0.0);
                let w = bicubic((at - center + 0.5) * ss);
                *k = w;
                total += w;
            }
            let row = &mut weights[out as usize * ksize..][..ksize];
            for (k, fixed) in kernel.iter_mut().take(count).zip(row.iter_mut()) {
                if total != 0.0 {
                    *k /= total;
                }
                let scaled = if *k < 0.0 {
                    -0.5 + *k * one
                } else {
                    0.5 + *k * one
                };
                *fixed = scaled.to_i32().unwrap_or(0);
            }
            bounds.push((usize::try_from(xmin).unwrap_or(0), count));
        }
        Self {
            ksize,
            bounds,
            weights,
        }
    }

    fn weights(&self, out: usize) -> &[i32] {
        &self.weights[out * self.ksize..][..self.bounds[out].1]
    }
}

/// `clip8`: a fixed-point sum to a byte.
fn clip8(sum: i32) -> u8 {
    u8::try_from((sum >> PRECISION_BITS).clamp(0, 255)).unwrap_or(u8::MAX)
}

/// The rounding term each sum starts from.
const HALF: i32 = 1 << (PRECISION_BITS - 1);

/// `ImagingResampleHorizontal_8bpc` over the source rows `rows`.
fn horizontal_pass(
    pixels: &[u8],
    stride: usize,
    rows: std::ops::Range<usize>,
    coeffs: &Coeffs,
    width: u32,
) -> Vec<u8> {
    let out_stride = width as usize * 3;
    let mut out = vec![0_u8; rows.len() * out_stride];
    for (y, out_row) in rows.zip(out.chunks_exact_mut(out_stride)) {
        let row = &pixels[y * stride..][..stride];
        for (xx, pixel) in out_row.chunks_exact_mut(3).enumerate() {
            let xmin = coeffs.bounds[xx].0;
            let mut sums = [HALF; 3];
            for (x, &k) in coeffs.weights(xx).iter().enumerate() {
                let at = (x + xmin) * 3;
                for (sum, &value) in sums.iter_mut().zip(&row[at..at + 3]) {
                    *sum += i32::from(value) * k;
                }
            }
            for (byte, sum) in pixel.iter_mut().zip(sums) {
                *byte = clip8(sum);
            }
        }
    }
    out
}

/// `ImagingResampleVertical_8bpc`.
fn vertical_pass(pixels: &[u8], stride: usize, coeffs: &Coeffs) -> Vec<u8> {
    let mut out = vec![0_u8; coeffs.bounds.len() * stride];
    for (yy, out_row) in out.chunks_exact_mut(stride).enumerate() {
        let ymin = coeffs.bounds[yy].0;
        let weights = coeffs.weights(yy);
        for (column, byte) in out_row.iter_mut().enumerate() {
            let mut sum = HALF;
            for (y, &k) in weights.iter().enumerate() {
                sum += i32::from(pixels[(y + ymin) * stride + column]) * k;
            }
            *byte = clip8(sum);
        }
    }
    out
}

/// `Image.resize((width, height), Image.BICUBIC)` of `image`
/// (`ImagingResampleInner` of Pillow 13): each pass only when its size
/// changes; horizontal first, over just the rows the vertical pass reads,
/// unless the height shrinks by more than twice what the width does, when
/// the vertical pass runs first over the whole image.
#[must_use]
pub fn bicubic_resize(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    if (width, height) == (image.width, image.height) {
        return image.clone();
    }
    if width == 0 || height == 0 || image.width == 0 || image.height == 0 {
        return RgbImage {
            width,
            height,
            pixels: Vec::new(),
        };
    }
    let shrink_h = i64::from(image.height) - i64::from(height);
    let shrink_w = i64::from(image.width) - i64::from(width);
    let horizontal_first = !(shrink_h > 0 && shrink_h > shrink_w * 2);
    let horizontal = Coeffs::new(image.width, width);
    let mut vertical = Coeffs::new(image.height, height);
    let in_stride = image.width as usize * 3;
    let out_stride = width as usize * 3;
    let pixels = if horizontal_first {
        let mut stride = in_stride;
        let mut pixels = std::borrow::Cow::Borrowed(image.pixels.as_slice());
        if width != image.width {
            // Only the rows the vertical pass reads.
            let first = vertical.bounds.first().map_or(0, |bound| bound.0);
            let last = vertical.bounds.last().map_or(0, |&(at, count)| at + count);
            for bound in &mut vertical.bounds {
                bound.0 -= first;
            }
            pixels = horizontal_pass(&image.pixels, stride, first..last, &horizontal, width).into();
            stride = out_stride;
        }
        if height != image.height {
            pixels = vertical_pass(&pixels, stride, &vertical).into();
        }
        pixels.into_owned()
    } else {
        let mut pixels = vertical_pass(&image.pixels, in_stride, &vertical);
        if width != image.width {
            pixels = horizontal_pass(&pixels, in_stride, 0..height as usize, &horizontal, width);
        }
        pixels
    };
    RgbImage {
        width,
        height,
        pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one_in_fixed_point() {
        for (from, to) in [(64, 32), (64, 37), (50, 128), (7, 32), (100, 40), (1, 33)] {
            let coeffs = Coeffs::new(from, to);
            for out in 0..to as usize {
                let sum: i32 = coeffs.weights(out).iter().sum();
                assert!(
                    (sum - (1 << PRECISION_BITS)).abs() <= 4,
                    "{from}->{to} at {out}: {sum}"
                );
            }
        }
    }

    #[test]
    fn a_flat_image_stays_flat() {
        let image = RgbImage {
            width: 9,
            height: 5,
            pixels: [10_u8, 200, 77].repeat(45),
        };
        let out = bicubic_resize(&image, 23, 3);
        assert_eq!(out.pixels, [10_u8, 200, 77].repeat(69));
    }
}
