use anyhow::{Context, Result, anyhow, bail};
use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use half::f16;
use image::codecs::jpeg::JpegEncoder;
use image::{ColorType, DynamicImage, ImageDecoder, ImageReader, Limits, RgbImage};
use std::fs;
use std::io::Cursor;
use std::path::Path;
use tokenizers::{EncodeOptions, Tokenizer};

use crate::manifest::Manifest;
use crate::metadata::{ImageMetadata, extract_metadata_from_bytes};

/// Maximum decoded pixel count (100 MP) to guard against decompression bombs / OOM.
pub const MAX_DECODED_PIXELS: u64 = 100_000_000;
/// Thumbnail long edge in pixels (SPEC.md section 5).
pub const THUMB_MAX_EDGE: u32 = 320;
/// Thumbnail JPEG quality.
pub const THUMB_JPEG_QUALITY: u8 = 82;

pub fn is_supported_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "webp" | "bmp" | "gif"
    )
}

pub fn is_jpeg_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg")
}

pub struct DecodedImage {
    /// NCHW float32 tensor of length `3 * image_size * image_size`.
    pub tensor_nchw: Vec<f32>,
    /// Encoded JPEG thumbnail bytes (<= 320 px long edge).
    pub thumbnail_jpeg: Vec<u8>,
    /// Extracted EXIF metadata (date taken, GPS/location, camera, dimensions).
    pub metadata: ImageMetadata,
}

/// Decode, EXIF-orient, build model input tensor (square bilinear antialiased, NCHW, scaled)
/// and build the 320 px long-edge JPEG thumbnail.
pub fn decode_and_preprocess(path: &Path, manifest: &Manifest) -> Result<DecodedImage> {
    let target = manifest.image_size as u32;
    let min_decode = target.max(THUMB_MAX_EDGE);

    let bytes = fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    let orientation = read_exif_orientation(&bytes).unwrap_or(1);

    let (decoded, orig_dims) = if is_jpeg_path(path) {
        match decode_jpeg_scaled(&bytes, min_decode) {
            Ok((img, w, h)) => (img, (Some(w), Some(h))),
            Err(tj_err) => {
                // Fallback to `image` crate for phone JPEGs with extraneous metadata bytes
                // that cause turbojpeg warnings/errors (e.g. motion photos, HDR gain maps).
                tracing::debug!(
                    "turbojpeg failed on {} ({tj_err:#}); falling back to image crate",
                    path.display()
                );
                let img = decode_other_image(&bytes, path)
                    .with_context(|| format!("JPEG decode failed (turbojpeg: {tj_err:#})"))?;
                let (w, h) = img.dimensions();
                (img, (Some(w), Some(h)))
            }
        }
    } else {
        let img = decode_other_image(&bytes, path)?;
        let (w, h) = img.dimensions();
        (img, (Some(w), Some(h)))
    };

    let metadata = extract_metadata_from_bytes(&bytes, orig_dims.0, orig_dims.1);
    let rgb = apply_exif_orientation(decoded, orientation);

    let tensor_nchw = resize_and_normalize_nchw(&rgb, manifest)?;
    let thumbnail_jpeg = make_thumbnail_jpeg(&rgb, THUMB_MAX_EDGE, THUMB_JPEG_QUALITY)?;

    Ok(DecodedImage {
        tensor_nchw,
        thumbnail_jpeg,
        metadata,
    })
}

fn read_exif_orientation(bytes: &[u8]) -> Option<u32> {
    let mut cursor = Cursor::new(bytes);
    let exif = exif::Reader::new().read_from_container(&mut cursor).ok()?;
    let field = exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)?;
    field.value.get_uint(0)
}

fn decode_jpeg_scaled(bytes: &[u8], min_target: u32) -> Result<(RgbImage, u32, u32)> {
    let mut decompressor =
        turbojpeg::Decompressor::new().context("Failed to initialize turbojpeg decompressor")?;
    let header = decompressor
        .read_header(bytes)
        .context("Failed to read JPEG header")?;

    let w = header.width as u64;
    let h = header.height as u64;
    if w == 0 || h == 0 {
        bail!("JPEG has zero dimension ({w}x{h})");
    }
    if w.saturating_mul(h) > MAX_DECODED_PIXELS {
        bail!(
            "Image exceeds max decoded pixel limit ({w}x{h} = {} > {MAX_DECODED_PIXELS})",
            w.saturating_mul(h)
        );
    }

    // Choose the smallest supported scaling factor whose output dimensions stay >= min_target.
    let scaling = choose_scaling_factor(header.width, header.height, min_target as usize);
    decompressor.set_scaling_factor(scaling)?;
    let scaled_w = scaling.scale(header.width);
    let scaled_h = scaling.scale(header.height);

    let mut pixels = vec![0u8; scaled_w * scaled_h * 3];
    let image = turbojpeg::Image {
        pixels: pixels.as_mut_slice(),
        width: scaled_w,
        pitch: scaled_w * 3,
        height: scaled_h,
        format: turbojpeg::PixelFormat::RGB,
    };
    decompressor
        .decompress(bytes, image)
        .context("turbojpeg decompress failed")?;

    let img = RgbImage::from_raw(scaled_w as u32, scaled_h as u32, pixels)
        .ok_or_else(|| anyhow!("Failed to construct RgbImage from turbojpeg buffer"))?;
    Ok((img, header.width as u32, header.height as u32))
}

fn choose_scaling_factor(
    width: usize,
    height: usize,
    min_target: usize,
) -> turbojpeg::ScalingFactor {
    // Supported libjpeg-turbo scaling factors in ascending order of output size.
    let candidates = turbojpeg::Decompressor::supported_scaling_factors();
    let mut best = turbojpeg::ScalingFactor::ONE;
    let mut best_area = width.saturating_mul(height);

    for factor in candidates {
        let sw = factor.scale(width);
        let sh = factor.scale(height);
        if sw >= min_target && sh >= min_target {
            let area = sw.saturating_mul(sh);
            if area < best_area {
                best = factor;
                best_area = area;
            }
        }
    }
    best
}

fn decode_other_image(bytes: &[u8], path: &Path) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .with_context(|| format!("Failed to detect format for {}", path.display()))?;

    let mut limits = Limits::default();
    limits.max_image_width = Some(32_768);
    limits.max_image_height = Some(32_768);
    limits.max_alloc = Some(MAX_DECODED_PIXELS.saturating_mul(4).saturating_add(16 * 1024 * 1024));
    reader.limits(limits);

    let (w, h) = reader
        .into_dimensions()
        .with_context(|| format!("Failed to read dimensions for {}", path.display()))?;
    if w == 0 || h == 0 {
        bail!("Image has zero dimension ({w}x{h})");
    }
    if (w as u64).saturating_mul(h as u64) > MAX_DECODED_PIXELS {
        bail!(
            "Image exceeds max decoded pixel limit ({w}x{h} = {} > {MAX_DECODED_PIXELS})",
            (w as u64).saturating_mul(h as u64)
        );
    }

    // Re-open with the same limits to decode (first frame for GIF).
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .with_context(|| format!("Failed to detect format for {}", path.display()))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(32_768);
    limits.max_image_height = Some(32_768);
    limits.max_alloc = Some(MAX_DECODED_PIXELS.saturating_mul(4).saturating_add(16 * 1024 * 1024));
    reader.limits(limits);

    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("Failed to create decoder for {}", path.display()))?;
    let orientation = decoder.orientation().ok();
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .with_context(|| format!("Failed to decode {}", path.display()))?;
    if let Some(o) = orientation {
        dyn_img.apply_orientation(o);
    }
    Ok(dyn_img.into_rgb8())
}

pub fn apply_exif_orientation(img: RgbImage, orientation: u32) -> RgbImage {
    match orientation {
        2 => image::imageops::flip_horizontal(&img),
        3 => image::imageops::rotate180(&img),
        4 => image::imageops::flip_vertical(&img),
        5 => image::imageops::flip_horizontal(&image::imageops::rotate90(&img)),
        6 => image::imageops::rotate90(&img),
        7 => image::imageops::flip_horizontal(&image::imageops::rotate270(&img)),
        8 => image::imageops::rotate270(&img),
        _ => img,
    }
}

/// Resize to square `(image_size, image_size)` (aspect ratio not kept) using
/// bilinear interpolation with antialiasing, scale to `(p/255 - mean) / std`, NCHW.
pub fn resize_and_normalize_nchw(img: &RgbImage, manifest: &Manifest) -> Result<Vec<f32>> {
    let dst_size = manifest.image_size as u32;
    let src_w = img.width();
    let src_h = img.height();

    let resized_bytes = if src_w == dst_size && src_h == dst_size {
        img.as_raw().clone()
    } else {
        let src_fir = FirImage::from_vec_u8(src_w, src_h, img.as_raw().clone(), PixelType::U8x3)
            .context("Failed to wrap source image for resizing")?;
        let mut dst_fir = FirImage::new(dst_size, dst_size, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let options = ResizeOptions::new()
            .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
        resizer
            .resize(&src_fir, &mut dst_fir, &options)
            .context("fast_image_resize failed")?;
        dst_fir.into_vec()
    };

    let hw = (dst_size as usize) * (dst_size as usize);
    let mut out = vec![0.0f32; 3 * hw];
    let inv_255 = 1.0f32 / 255.0f32;
    let [mean_r, mean_g, mean_b] = manifest.mean;
    let [std_r, std_g, std_b] = manifest.std;
    let inv_std_r = 1.0f32 / std_r;
    let inv_std_g = 1.0f32 / std_g;
    let inv_std_b = 1.0f32 / std_b;

    let (ch_r, rest) = out.split_at_mut(hw);
    let (ch_g, ch_b) = rest.split_at_mut(hw);

    for (i, px) in resized_bytes.chunks_exact(3).enumerate() {
        ch_r[i] = (px[0] as f32 * inv_255 - mean_r) * inv_std_r;
        ch_g[i] = (px[1] as f32 * inv_255 - mean_g) * inv_std_g;
        ch_b[i] = (px[2] as f32 * inv_255 - mean_b) * inv_std_b;
    }

    Ok(out)
}

pub fn make_thumbnail_jpeg(img: &RgbImage, max_edge: u32, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = img.dimensions();
    let long = w.max(h);
    let (tw, th) = if long <= max_edge {
        (w.max(1), h.max(1))
    } else {
        let scale = max_edge as f32 / long as f32;
        (
            ((w as f32 * scale).round() as u32).max(1),
            ((h as f32 * scale).round() as u32).max(1),
        )
    };

    let thumb_bytes = if (tw, th) == (w, h) {
        img.as_raw().clone()
    } else {
        let src_fir = FirImage::from_vec_u8(w, h, img.as_raw().clone(), PixelType::U8x3)?;
        let mut dst_fir = FirImage::new(tw, th, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let options = ResizeOptions::new()
            .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
        resizer.resize(&src_fir, &mut dst_fir, &options)?;
        dst_fir.into_vec()
    };

    // Prefer turbojpeg for fast JPEG encoding; fallback to `image` crate if needed.
    if let Ok(mut compressor) = turbojpeg::Compressor::new()
        && compressor.set_quality(quality as i32).is_ok()
    {
        let tj_img = turbojpeg::Image {
            pixels: thumb_bytes.as_slice(),
            width: tw as usize,
            pitch: tw as usize * 3,
            height: th as usize,
            format: turbojpeg::PixelFormat::RGB,
        };
        if let Ok(encoded) = compressor.compress_to_vec(tj_img) {
            return Ok(encoded);
        }
    }

    let mut out = Vec::with_capacity(16 * 1024);
    let mut encoder = JpegEncoder::new_with_quality(&mut out, quality);
    encoder.encode(&thumb_bytes, tw, th, ColorType::Rgb8.into())?;
    Ok(out)
}

pub fn write_thumbnail(dest: &Path, jpeg_bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(dest, jpeg_bytes)
        .with_context(|| format!("Failed to write thumbnail {}", dest.display()))?;
    Ok(())
}

/// Tokenize text according to SigLIP 2 rules (SPEC.md section 4):
/// - lowercase (if configured)
/// - Gemma tokenizer
/// - append `<eos>`
/// - truncate keeping `<eos>` at the end
/// - pad with `pad_token_id` (0) to exactly `max_seq_len` (64)
pub struct TextTokenizer {
    tokenizer: Tokenizer,
    max_seq_len: usize,
    pad_token_id: u32,
    eos_token_id: u32,
    lowercase: bool,
}

impl TextTokenizer {
    pub fn from_manifest(tokenizer_path: &Path, manifest: &Manifest) -> Result<Self> {
        let tokenizer = tokenizers::from_file(tokenizer_path)
            .map_err(|e| anyhow!("Failed to load tokenizer {}: {e}", tokenizer_path.display()))?;
        let pad_token_id = tokenizer
            .token_to_id("<pad>")
            .unwrap_or(manifest.pad_token_id);
        let eos_token_id = tokenizer
            .token_to_id("<eos>")
            .unwrap_or(manifest.eos_token_id);
        Ok(Self {
            tokenizer,
            max_seq_len: manifest.max_seq_len,
            pad_token_id,
            eos_token_id,
            lowercase: manifest.lowercase,
        })
    }

    /// Returns `(input_ids, attention_mask)` each of length `max_seq_len`.
    pub fn encode(&self, text: &str) -> Result<(Vec<i64>, Vec<i64>)> {
        let normalized = if self.lowercase {
            text.to_lowercase()
        } else {
            text.to_string()
        };

        let encodings = self
            .tokenizer
            .encode(normalized.as_str(), &EncodeOptions::default())
            .wait()
            .map_err(|e| anyhow!("Tokenization failed: {e}"))?;

        let mut ids: Vec<u32> = encodings[0].ids().to_vec();
        // Remove trailing eos if tokenizer already emitted one so we don't duplicate it.
        while ids.last() == Some(&self.eos_token_id) {
            ids.pop();
        }
        // Truncate keeping room for `<eos>`.
        let max_content = self.max_seq_len.saturating_sub(1);
        if ids.len() > max_content {
            ids.truncate(max_content);
        }
        ids.push(self.eos_token_id);

        let real_len = ids.len();
        let mut input_ids = vec![self.pad_token_id as i64; self.max_seq_len];
        let mut attention_mask = vec![0i64; self.max_seq_len];
        for (i, &id) in ids.iter().enumerate() {
            input_ids[i] = id as i64;
            attention_mask[i] = 1;
        }
        debug_assert!(real_len <= self.max_seq_len && real_len >= 1);
        Ok((input_ids, attention_mask))
    }
}

pub fn l2_normalize(vec: &mut [f32]) {
    let sum_sq: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm = sum_sq.sqrt();
    if norm > 0.0 {
        let inv = (1.0 / norm) as f32;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

pub fn f32_to_f16_le_bytes(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    bytes
}

pub fn f16_le_bytes_to_f16(bytes: &[u8], out: &mut Vec<f16>) {
    for chunk in bytes.chunks_exact(2) {
        out.push(f16::from_le_bytes([chunk[0], chunk[1]]));
    }
}


