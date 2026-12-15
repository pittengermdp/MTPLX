//! Decoding a request's image bytes as `processing.decode_image` does:
//! Pillow's open, the 8000-pixel side limit (checked on the header, before
//! the pixels are decoded), `ImageOps.exif_transpose`, then `convert("RGB")`.
//!
//! The formats are JPEG, PNG, GIF (the first frame), WebP and BMP; Pillow
//! opens more (TIFF, ICO, PPM and others), which the port refuses as it
//! refuses a file that is no image. Each format is read in the Pillow mode
//! it opens as and converted as Pillow converts that mode:
//!
//! - JPEG through libjpeg-turbo, the library Pillow's wheel decodes with:
//!   accurate DCT, fancy upsampling. A CMYK or YCCK file is read as Adobe
//!   (inverted) CMYK, as Pillow assumes, then `cmyk2rgb`.
//! - PNG: a 16-bit sample keeps its high byte, except 16-bit grayscale,
//!   which Pillow opens as `I;16` and clips to 255. Alpha is dropped.
//! - GIF: the first frame's palette indices on the screen, filled with the
//!   frame's transparent index (else 0) outside the frame.
//! - The orientation is read from the EXIF block of a JPEG's APP1, a PNG's
//!   `eXIf` or a WebP's `EXIF` chunk (not from XMP).

use std::io::Cursor;

use image::ImageDecoder;
use turbojpeg::{Colorspace, PixelFormat};

use crate::{Error, Result, RgbImage};

/// `MAX_IMAGE_BYTES`: the largest image file accepted.
pub const MAX_IMAGE_BYTES: usize = 50 * 1024 * 1024;

/// `MAX_IMAGE_DIM`: the longest side accepted, in pixels.
pub const MAX_IMAGE_DIM: u64 = 8000;

/// A file the decoders do not read.
fn undecodable(error: impl std::fmt::Display) -> Error {
    Error::Image(format!("cannot decode image: {error}"))
}

/// The side limit, on the size the file's header declares.
fn check_size(width: u64, height: u64) -> Result<()> {
    if width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(Error::Image(format!(
            "image is {width}x{height}, limit is {MAX_IMAGE_DIM} per side"
        )));
    }
    Ok(())
}

/// `decode_image(data)`: the image as 8-bit RGB, upright.
///
/// # Errors
///
/// Fails for a file over 50 MB, a side over 8000 pixels, or bytes the
/// decoders do not read.
pub fn decode_image(data: &[u8]) -> Result<RgbImage> {
    if data.len() > MAX_IMAGE_BYTES {
        return Err(Error::Image(format!(
            "image payload is {} bytes, limit is {MAX_IMAGE_BYTES}",
            data.len()
        )));
    }
    let (image, exif) = if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        jpeg(data)?
    } else if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        png(data)?
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        (gif(data)?, None)
    } else if data.len() >= 12 && data.starts_with(b"RIFF") && &data[8..12] == b"WEBP" {
        webp(data)?
    } else if data.starts_with(b"BM") {
        (bmp(data)?, None)
    } else {
        return Err(undecodable("not an image the port reads"));
    };
    Ok(transpose(image, exif.as_deref().map_or(1, orientation)))
}

/// 8-bit pixels of `channels` bytes, the first three (or the first, for
/// gray) as RGB.
fn rgb_of(width: u32, height: u32, pixels: &[u8], channels: usize) -> RgbImage {
    let pixels = match channels {
        1 => pixels.iter().flat_map(|&v| [v, v, v]).collect(),
        2 => pixels
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0]])
            .collect(),
        3 => pixels.to_vec(),
        _ => pixels
            .chunks_exact(channels)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
    };
    RgbImage {
        width,
        height,
        pixels,
    }
}

/// A size as `u32`.
fn side(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| undecodable(format!("a side of {n} pixels")))
}

/// Pillow's `cmyk2rgb`: `255 - k - c * (255 - k) / 255`, rounded as
/// `MULDIV255`.
fn cmyk_rgb(cmyk: &[u8]) -> [u8; 3] {
    let nk = 255 - i32::from(cmyk[3]);
    let channel = |c: u8| {
        let product = i32::from(c) * nk + 128;
        let scaled = ((product >> 8) + product) >> 8;
        u8::try_from((nk - scaled).clamp(0, 255)).unwrap_or(0)
    };
    [channel(cmyk[0]), channel(cmyk[1]), channel(cmyk[2])]
}

fn jpeg(data: &[u8]) -> Result<(RgbImage, Option<Vec<u8>>)> {
    let mut decompressor = turbojpeg::Decompressor::new().map_err(undecodable)?;
    let header = decompressor.read_header(data).map_err(undecodable)?;
    let (width, height) = (side(header.width)?, side(header.height)?);
    check_size(u64::from(width), u64::from(height))?;
    let cmyk = matches!(header.colorspace, Colorspace::CMYK | Colorspace::YCCK);
    let format = if cmyk {
        PixelFormat::CMYK
    } else {
        PixelFormat::RGB
    };
    let pitch = header.width * format.size();
    let mut pixels = vec![0_u8; header.height * pitch];
    decompressor
        .decompress(
            data,
            turbojpeg::Image {
                pixels: pixels.as_mut_slice(),
                width: header.width,
                pitch,
                height: header.height,
                format,
            },
        )
        .map_err(undecodable)?;
    let image = if cmyk {
        // Pillow reads JPEG CMYK as Adobe's inverted CMYK ("CMYK;I").
        let pixels = pixels
            .chunks_exact(4)
            .flat_map(|p| cmyk_rgb(&[255 - p[0], 255 - p[1], 255 - p[2], 255 - p[3]]))
            .collect();
        RgbImage {
            width,
            height,
            pixels,
        }
    } else {
        RgbImage {
            width,
            height,
            pixels,
        }
    };
    Ok((image, jpeg_exif(data)))
}

/// The first APP1 `Exif\0\0` segment's TIFF block, as Pillow keeps it.
fn jpeg_exif(data: &[u8]) -> Option<Vec<u8>> {
    let mut at = 2;
    loop {
        while data.get(at) == Some(&0xFF) && data.get(at + 1) == Some(&0xFF) {
            at += 1;
        }
        if data.get(at) != Some(&0xFF) {
            return None;
        }
        let marker = *data.get(at + 1)?;
        if marker == 0xD9 || marker == 0xDA {
            return None;
        }
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            at += 2;
            continue;
        }
        let length = usize::from(u16::from_be_bytes([*data.get(at + 2)?, *data.get(at + 3)?]));
        let segment = data.get(at + 4..at + 2 + length)?;
        if marker == 0xE1
            && let Some(tiff) = segment.strip_prefix(b"Exif\0\0")
        {
            return Some(tiff.to_vec());
        }
        at += 2 + length;
    }
}

fn png(data: &[u8]) -> Result<(RgbImage, Option<Vec<u8>>)> {
    let mut decoder = png::Decoder::new(Cursor::new(data));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(undecodable)?;
    let (width, height, source) = {
        let info = reader.info();
        (info.width, info.height, info.color_type)
    };
    check_size(u64::from(width), u64::from(height))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| undecodable("a PNG too large to hold"))?;
    let mut buffer = vec![0_u8; size];
    let frame = reader.next_frame(&mut buffer).map_err(undecodable)?;
    buffer.truncate(frame.buffer_size());
    // Chunks after the image data (an `eXIf` may follow it); Pillow reads
    // them when it loads the pixels, and a bad one there does not fail it.
    let _ = reader.finish();
    let exif = reader.info().exif_metadata.as_ref().map(|e| e.to_vec());
    let (color, depth) = reader.output_color_type();
    let channels = color.samples();
    let image = if depth == png::BitDepth::Sixteen {
        let samples: Vec<u16> = buffer
            .chunks_exact(2)
            .map(|s| u16::from_be_bytes([s[0], s[1]]))
            .collect();
        let eight: Vec<u8> = if source == png::ColorType::Grayscale {
            // `I;16` to RGB clips (`I16_RGB`); a tRNS adds an alpha sample.
            samples
                .chunks_exact(channels)
                .map(|p| u8::try_from(p[0].min(255)).unwrap_or(u8::MAX))
                .collect()
        } else {
            samples.iter().map(|&v| v.to_be_bytes()[0]).collect()
        };
        let channels = if source == png::ColorType::Grayscale {
            1
        } else {
            channels
        };
        rgb_of(width, height, &eight, channels)
    } else {
        rgb_of(width, height, &buffer, channels)
    };
    Ok((image, exif))
}

fn gif(data: &[u8]) -> Result<RgbImage> {
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    let mut decoder = options.read_info(Cursor::new(data)).map_err(undecodable)?;
    let (width, height) = (u32::from(decoder.width()), u32::from(decoder.height()));
    check_size(u64::from(width), u64::from(height))?;
    let global = decoder.global_palette().map(<[u8]>::to_vec);
    let frame = decoder
        .read_next_frame()
        .map_err(undecodable)?
        .ok_or_else(|| undecodable("a GIF without a frame"))?;
    let palette = frame.palette.clone().or(global);
    let (screen_w, screen_h) = (width as usize, height as usize);
    let mut indices = vec![frame.transparent.unwrap_or(0); screen_w * screen_h];
    let (left, top) = (usize::from(frame.left), usize::from(frame.top));
    let frame_w = usize::from(frame.width);
    for (y, row) in frame.buffer.chunks_exact(frame_w.max(1)).enumerate() {
        let Some(line) = indices.get_mut((top + y) * screen_w..(top + y + 1) * screen_w) else {
            break;
        };
        for (x, &index) in row.iter().enumerate() {
            if let Some(slot) = line.get_mut(left + x) {
                *slot = index;
            }
        }
    }
    // An index past the palette reads Pillow's initial gray ramp.
    let color = |index: u8| {
        let at = usize::from(index) * 3;
        palette
            .as_deref()
            .and_then(|p| p.get(at..at + 3))
            .map_or([index; 3], |c| [c[0], c[1], c[2]])
    };
    Ok(RgbImage {
        width,
        height,
        pixels: indices.into_iter().flat_map(color).collect(),
    })
}

fn webp(data: &[u8]) -> Result<(RgbImage, Option<Vec<u8>>)> {
    let mut decoder =
        image::codecs::webp::WebPDecoder::new(Cursor::new(data)).map_err(undecodable)?;
    let (width, height) = decoder.dimensions();
    check_size(u64::from(width), u64::from(height))?;
    let exif = decoder.exif_metadata().map_err(undecodable)?;
    let channels = usize::from(decoder.color_type().channel_count());
    let mut buffer = vec![0_u8; usize::try_from(decoder.total_bytes()).map_err(undecodable)?];
    decoder.read_image(&mut buffer).map_err(undecodable)?;
    Ok((rgb_of(width, height, &buffer, channels), exif))
}

fn bmp(data: &[u8]) -> Result<RgbImage> {
    let decoder = image::codecs::bmp::BmpDecoder::new(Cursor::new(data)).map_err(undecodable)?;
    let (width, height) = decoder.dimensions();
    check_size(u64::from(width), u64::from(height))?;
    let channels = usize::from(decoder.color_type().channel_count());
    if decoder.color_type().bytes_per_pixel() != decoder.color_type().channel_count() {
        return Err(undecodable("a BMP of more than 8 bits a sample"));
    }
    let mut buffer = vec![0_u8; usize::try_from(decoder.total_bytes()).map_err(undecodable)?];
    decoder.read_image(&mut buffer).map_err(undecodable)?;
    Ok(rgb_of(width, height, &buffer, channels))
}

/// The EXIF orientation (tag 0x0112 of IFD0), 1 when absent.
fn orientation(exif: &[u8]) -> u16 {
    let tiff = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    let big = match tiff.get(..4) {
        Some(b"MM\0*") => true,
        Some(b"II*\0") => false,
        _ => return 1,
    };
    let u16_at = |at: usize| {
        let b = tiff.get(at..at + 2)?;
        Some(if big {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    };
    let u32_at = |at: usize| {
        let b = tiff.get(at..at + 4)?;
        let b = [b[0], b[1], b[2], b[3]];
        Some(if big {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    };
    let read = || {
        let ifd = usize::try_from(u32_at(4)?).ok()?;
        for entry in 0..usize::from(u16_at(ifd)?) {
            let at = ifd + 2 + 12 * entry;
            if u16_at(at)? == 0x0112 {
                return match u16_at(at + 2)? {
                    3 => u16_at(at + 8),
                    4 => u16::try_from(u32_at(at + 8)?).ok(),
                    _ => None,
                };
            }
        }
        None
    };
    read().unwrap_or(1)
}

/// `exif_transpose`: the picture upright for `orientation` 2 to 8.
fn transpose(image: RgbImage, orientation: u16) -> RgbImage {
    if !(2..=8).contains(&orientation) {
        return image;
    }
    let (w, h) = (image.width as usize, image.height as usize);
    let swapped = orientation >= 5;
    let (out_w, out_h) = if swapped { (h, w) } else { (w, h) };
    let mut pixels = vec![0_u8; image.pixels.len()];
    for y in 0..out_h {
        for x in 0..out_w {
            // The source pixel of output (x, y).
            let (sx, sy) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            let from = (sy * w + sx) * 3;
            let to = (y * out_w + x) * 3;
            pixels[to..to + 3].copy_from_slice(&image.pixels[from..from + 3]);
        }
    }
    let side = |n: usize| u32::try_from(n).unwrap_or(0);
    RgbImage {
        width: side(out_w),
        height: side(out_h),
        pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture() -> RgbImage {
        // 3 x 2: pixel (x, y) holds [x, y, 0].
        let pixels = (0..2_u8)
            .flat_map(|y| (0..3_u8).flat_map(move |x| [x, y, 0]))
            .collect();
        RgbImage {
            width: 3,
            height: 2,
            pixels,
        }
    }

    fn at(image: &RgbImage, x: usize, y: usize) -> (u8, u8) {
        let i = (y * image.width as usize + x) * 3;
        (image.pixels[i], image.pixels[i + 1])
    }

    #[test]
    fn orientations_turn_the_picture_upright() {
        // Orientation 6 (Pillow's ROTATE_270): the bottom-left corner goes to
        // the top-left; 8 (ROTATE_90): the top-right does.
        let six = transpose(picture(), 6);
        assert_eq!((six.width, six.height), (2, 3));
        assert_eq!(at(&six, 0, 0), (0, 1));
        let eight = transpose(picture(), 8);
        assert_eq!(at(&eight, 0, 0), (2, 0));
        assert_eq!(at(&transpose(picture(), 2), 0, 0), (2, 0));
        assert_eq!(at(&transpose(picture(), 3), 0, 0), (2, 1));
        assert_eq!(at(&transpose(picture(), 4), 0, 0), (0, 1));
        assert_eq!(at(&transpose(picture(), 5), 1, 0), (0, 1));
        assert_eq!(at(&transpose(picture(), 7), 0, 0), (2, 1));
        assert_eq!(transpose(picture(), 9), picture());
    }

    #[test]
    fn orientation_reads_either_byte_order() {
        let le = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0";
        let be = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x03\0\0";
        assert_eq!(orientation(le), 6);
        assert_eq!(orientation(&[b"Exif\0\0".as_slice(), be].concat()), 3);
        assert_eq!(orientation(b"garbage"), 1);
    }

    #[test]
    fn pillow_cmyk_to_rgb() {
        assert_eq!(cmyk_rgb(&[0, 0, 0, 0]), [255, 255, 255]);
        assert_eq!(cmyk_rgb(&[255, 255, 255, 0]), [0, 0, 0]);
        assert_eq!(cmyk_rgb(&[0, 0, 0, 255]), [0, 0, 0]);
        assert_eq!(cmyk_rgb(&[128, 0, 64, 100]), [77, 155, 116]);
    }

    #[test]
    fn oversized_and_unknown_files_are_refused() {
        let mut file = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut file, 8001, 1);
            encoder.set_color(png::ColorType::Rgb);
            let mut writer = encoder.write_header().expect("header");
            writer.write_image_data(&vec![0; 8001 * 3]).expect("data");
        }
        let error = decode_image(&file).map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("per side"), "{error}");
        let error = decode_image(b"not an image").unwrap_err().to_string();
        assert!(error.contains("cannot decode"), "{error}");
    }
}
