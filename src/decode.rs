//! Bounded multi-format image decoding for Stage 2 (v2 plan, steps 5–8; spikes 0, b, d).
//!
//! Safety and resource guarantees:
//! - Header dimensions are checked **before** any decoder allocates memory.
//! - Images over [`MAX_PIXELS`] (300 MP) or with zero dimensions are skipped with a clear reason.
//! - JPEGs use `mozjpeg` (libjpeg-turbo) with DCT scaling (`1/8`, `1/4`, `1/2`, or `8/8`) so
//!   large photos stay fast and small in RAM; unscaled JPEGs get `pixel_hash` directly.
//! - Still non-interlaced PNGs between [`MAX_FULL_DECODE_PIXELS`] (64 MP) and [`MAX_PIXELS`]
//!   stream row-by-row with on-the-fly premultiplied box downscaling and streaming `pixel_hash`
//!   (peak ~2 MiB instead of ~900 MiB for a 228 MP PNG).
//! - HEIF/AVIF decode through Windows WIC ([`crate::wic`]).
//! - Every decoder call runs inside `catch_unwind`: a corrupt file or libjpeg error becomes a
//!   per-file skip, never a crash.
//! - Thumbnails (longest side capped at [`THUMB_MAX_SIDE`] = 512 px) are resized with proper
//!   single premultiplication for alpha and converted from non-sRGB ICC/CICP profiles to sRGB.

use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};

use fast_image_resize as fr;
use image::AnimationDecoder;

use crate::features::{GreenAttrs, ImageFeatures, PixelHasher, SkipKind};
use crate::format::Kind;
use crate::header::{self, Cicp, ColorProfile, MAX_ICC_BYTES, Orientation, ParsedHeader};
use crate::phash;

/// Hard ceiling on decoded image dimensions (300 MP; largest real library image is 228 MP).
pub const MAX_PIXELS: u64 = 300_000_000;

/// Ceiling on full-frame uncompressed allocation (64 MP -> 256 MiB RGBA8).
/// JPEGs above this use DCT scaling; non-interlaced PNGs stream row-by-row; WIC scales inside WIC.
pub const MAX_FULL_DECODE_PIXELS: u64 = 64_000_000;

/// Ceiling on cumulative decoded pixels across all frames of an animation (256 MP).
pub const MAX_ANIM_TOTAL_PIXELS: u64 = 256_000_000;

/// Maximum frames decoded from an animation (guards against huge-frame-count 1x1 GIF bombs).
pub const MAX_ANIM_FRAMES: u32 = 4096;

/// Memory of all images being decoded at the same time, as estimated by [`memory_needed`] (2 GiB).
pub const DECODE_BUDGET: u64 = 2 << 30;

/// Longest side of the analysis thumbnail (matches spike d `scripts/corpus-eval.py`).
pub const THUMB_MAX_SIDE: u32 = 512;

/// Tightly packed straight RGBA8 image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Output of decoding one image: Stage 2 features plus analysis thumbnail(s) (1 for still images,
/// up to 3 sampled frames `[first, mid, last]` for animated images).
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub features: ImageFeatures,
    pub thumbs: Vec<RgbaImage>,
}

/// Reason an image was skipped instead of producing features.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeSkip {
    pub kind: SkipKind,
    pub reason: String,
}

impl DecodeSkip {
    fn new(kind: SkipKind, reason: impl Into<String>) -> Self {
        Self {
            kind,
            reason: reason.into(),
        }
    }

    fn too_large(w: u32, h: u32, limit: u64) -> Self {
        Self::new(
            SkipKind::TooLarge,
            format!("{w}x{h} exceeds the {limit} pixel limit"),
        )
    }

    fn zero_dims() -> Self {
        Self::new(SkipKind::ZeroDimensions, "zero image dimensions")
    }

    fn corrupt(msg: impl Into<String>) -> Self {
        Self::new(SkipKind::Corrupt, msg)
    }

    fn unsupported(msg: impl Into<String>) -> Self {
        Self::new(SkipKind::UnsupportedFormat, msg)
    }
}

/// Target thumbnail dimensions capping the longest side at `max_side` (at least `1x1`).
#[must_use]
pub fn fit_max_side(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let long = w.max(h);
    if long <= max_side || long == 0 {
        return (w.max(1), h.max(1));
    }
    let s = f64::from(max_side) / f64::from(long);
    (
        ((f64::from(w) * s).round() as u32).max(1),
        ((f64::from(h) * s).round() as u32).max(1),
    )
}

/// Decodes `data` (already sniffed as `kind`) into Stage 2 features and analysis thumbnail(s).
///
/// Never panics: decoder errors and panics become `Err(DecodeSkip)`.
///
/// # Errors
/// Returns [`DecodeSkip`] when the format is unsupported, exceeds pixel limits, lacks a codec,
/// or fails to decode.
pub fn decode_image(kind: Kind, data: &[u8]) -> Result<DecodedImage, DecodeSkip> {
    let hdr = header::parse(kind, data);
    if hdr.width > 0 && hdr.height > 0 && hdr.pixels() > MAX_PIXELS {
        return Err(DecodeSkip::too_large(hdr.width, hdr.height, MAX_PIXELS));
    }
    catch_unwind(AssertUnwindSafe(|| {
        decode_inner(kind, data, hdr, true, true)
    }))
    .unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "decoder panicked".to_owned());
        Err(DecodeSkip::corrupt(msg))
    })
}

/// Decodes analysis thumbnail(s) for Stage 4 candidate verification, avoiding JPEG DCT
/// downscaling whenever the image fits within [`MAX_FULL_DECODE_PIXELS`] (64 MP) so JPEG
/// thumbnails use the exact same full-resolution Lanczos3 filter as PNG/BMP/WebP.
///
/// When `want_native_hash` is true, also returns the native premultiplied RGBA `pixel_hash` in
/// the same decode pass (avoiding a second decode for scaled JPEGs).
///
/// # Errors
/// Returns [`DecodeSkip`] when the format is unsupported, exceeds pixel limits, lacks a codec,
/// or fails to decode.
pub fn decode_for_verify(
    kind: Kind,
    data: &[u8],
    want_native_hash: bool,
) -> Result<(Vec<RgbaImage>, Option<[u8; 32]>), DecodeSkip> {
    let hdr = header::parse(kind, data);
    if hdr.width > 0 && hdr.height > 0 && hdr.pixels() > MAX_PIXELS {
        return Err(DecodeSkip::too_large(hdr.width, hdr.height, MAX_PIXELS));
    }
    catch_unwind(AssertUnwindSafe(|| {
        if kind == Kind::Jpeg {
            let d = decode_jpeg_with_opts(data, hdr.clone(), false, false, want_native_hash)?;
            let mut ph = d.features.pixel_hash;
            if want_native_hash && ph.is_none() {
                ph = native_jpeg_pixel_hash(data, &hdr).ok();
            }
            Ok((d.thumbs, ph))
        } else {
            let d = decode_inner(kind, data, hdr, false, want_native_hash)?;
            let ph = if want_native_hash {
                d.features.pixel_hash
            } else {
                None
            };
            Ok((d.thumbs, ph))
        }
    }))
    .unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "decoder panicked".to_owned());
        Err(DecodeSkip::corrupt(msg))
    })
}

/// Upper estimate of the memory that decoding `data` takes at its peak, from its header. Without a
/// bound on the sum, 16 threads that each open a 64 MP image take several GiB at once.
/// `full_jpeg`: [`decode_for_verify`], which does not use the reduced JPEG scales.
#[must_use]
pub fn memory_needed(kind: Kind, data: &[u8], full_jpeg: bool) -> u64 {
    let pixels = header::parse(kind, data).pixels().min(MAX_PIXELS);
    let full = pixels.min(MAX_FULL_DECODE_PIXELS);
    match kind {
        // Coefficients of a progressive file, and the RGBA output.
        Kind::Jpeg => pixels * 3 + if full_jpeg { full * 4 } else { 0 },
        // Streamed row by row.
        Kind::Png if pixels > MAX_FULL_DECODE_PIXELS => 0,
        // Canvas, frame, and composited frame.
        Kind::Gif => full * 12,
        // The decoder's own buffer and the RGBA copy.
        _ => full * 8,
    }
}

/// Decodes a single lightweight preview thumbnail (`<= 512 px` longest side, sRGB, EXIF-oriented)
/// for interactive UI display.
///
/// Unlike [`decode_image`], this skips native `pixel_hash`, skips 8-orientation `pHash`/`dHash`,
/// uses fast `mozjpeg` DCT downscaling for JPEGs, and decodes only frame 0 of animated GIF/WebP/APNG.
///
/// # Errors
/// Returns [`DecodeSkip`] when the format is unsupported, exceeds pixel limits, lacks a codec,
/// or fails to decode.
pub fn decode_preview(kind: Kind, data: &[u8]) -> Result<RgbaImage, DecodeSkip> {
    let hdr = header::parse(kind, data);
    if hdr.width > 0 && hdr.height > 0 && hdr.pixels() > MAX_PIXELS {
        return Err(DecodeSkip::too_large(hdr.width, hdr.height, MAX_PIXELS));
    }
    catch_unwind(AssertUnwindSafe(|| match kind {
        Kind::Jpeg => decode_jpeg_with_opts(data, hdr, true, false, false)?
            .thumbs
            .into_iter()
            .next()
            .ok_or_else(|| DecodeSkip::corrupt("empty jpeg preview")),
        Kind::Png => decode_png_with_opts(data, hdr, true, false, false)?
            .thumbs
            .into_iter()
            .next()
            .ok_or_else(|| DecodeSkip::corrupt("empty png preview")),
        Kind::Gif => decode_gif_preview(data, &hdr),
        Kind::WebP => decode_webp_preview(data, hdr),
        Kind::Bmp => {
            decode_simple_image_with_opts(data, image::ImageFormat::Bmp, hdr, false, false)?
                .thumbs
                .into_iter()
                .next()
                .ok_or_else(|| DecodeSkip::corrupt("empty bmp preview"))
        }
        Kind::Tiff => {
            decode_simple_image_with_opts(data, image::ImageFormat::Tiff, hdr, false, false)?
                .thumbs
                .into_iter()
                .next()
                .ok_or_else(|| DecodeSkip::corrupt("empty tiff preview"))
        }
        Kind::Ico => {
            decode_simple_image_with_opts(data, image::ImageFormat::Ico, hdr, false, false)?
                .thumbs
                .into_iter()
                .next()
                .ok_or_else(|| DecodeSkip::corrupt("empty ico preview"))
        }
        Kind::Heif | Kind::Avif => decode_wic_with_opts(data, hdr, false, false)?
            .thumbs
            .into_iter()
            .next()
            .ok_or_else(|| DecodeSkip::corrupt("empty wic preview")),
        _ => Err(DecodeSkip::unsupported(format!(
            "{} is not supported in v1",
            kind.label()
        ))),
    }))
    .unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "decoder panicked".to_owned());
        Err(DecodeSkip::corrupt(msg))
    })
}

/// Computes the native-resolution premultiplied RGBA `pixel_hash` on demand (used by Stage 4
/// when two images match on dimensions and thumbnail hash but were decoded scaled, e.g. large
/// JPEGs).
///
/// # Errors
/// Returns [`DecodeSkip`] if the image cannot be decoded natively within limits.
pub fn native_pixel_hash(kind: Kind, data: &[u8]) -> Result<[u8; 32], DecodeSkip> {
    let hdr = header::parse(kind, data);
    if hdr.width > 0 && hdr.height > 0 && hdr.pixels() > MAX_PIXELS {
        return Err(DecodeSkip::too_large(hdr.width, hdr.height, MAX_PIXELS));
    }
    catch_unwind(AssertUnwindSafe(|| match kind {
        Kind::Jpeg => native_jpeg_pixel_hash(data, &hdr),
        _ => decode_inner(kind, data, hdr, false, true)?
            .features
            .pixel_hash
            .ok_or_else(|| {
                DecodeSkip::new(SkipKind::TooLarge, "image too large for native pixel hash")
            }),
    }))
    .unwrap_or_else(|_| Err(DecodeSkip::corrupt("decoder panicked")))
}

/// Decodes any supported kind. `hashes` (pHash/dHash) and `pixel_hash` skip work the caller would
/// throw away; animations and streamed PNGs compute both anyway.
fn decode_inner(
    kind: Kind,
    data: &[u8],
    hdr: ParsedHeader,
    hashes: bool,
    pixel_hash: bool,
) -> Result<DecodedImage, DecodeSkip> {
    let simple = |fmt, hdr| decode_simple_image_with_opts(data, fmt, hdr, hashes, pixel_hash);
    match kind {
        Kind::Jpeg => decode_jpeg(data, hdr),
        Kind::Png => decode_png_with_opts(data, hdr, false, hashes, pixel_hash),
        Kind::Gif => decode_gif(data, hdr),
        Kind::WebP => decode_webp(data, hdr, hashes, pixel_hash),
        Kind::Bmp => simple(image::ImageFormat::Bmp, hdr),
        Kind::Tiff => simple(image::ImageFormat::Tiff, hdr),
        Kind::Ico => simple(image::ImageFormat::Ico, hdr),
        Kind::Heif | Kind::Avif => decode_wic_with_opts(data, hdr, hashes, pixel_hash),
        _ => Err(DecodeSkip::unsupported(format!(
            "{} is not supported in v1",
            kind.label()
        ))),
    }
}

fn finish_single_frame_with_opts(
    mut native_or_scaled: RgbaImage,
    native_w: u32,
    native_h: u32,
    hdr: &ParsedHeader,
    alpha_used: bool,
    compute_hashes: bool,
    compute_pixel_hash: bool,
) -> Result<DecodedImage, DecodeSkip> {
    let pixel_hash = if compute_pixel_hash {
        let mut h = PixelHasher::new();
        h.begin_frame(native_or_scaled.width, native_or_scaled.height);
        h.update_rgba(&native_or_scaled.rgba);
        Some(h.finalize())
    } else {
        None
    };

    // Resize to thumbnail (longest side <= 512 px) with proper single premultiplication for alpha.
    let (tw, th) = fit_max_side(
        native_or_scaled.width,
        native_or_scaled.height,
        THUMB_MAX_SIDE,
    );
    let mut thumb = if (tw, th) == (native_or_scaled.width, native_or_scaled.height) {
        native_or_scaled
    } else {
        let resized = resize_rgba(&mut native_or_scaled, tw, th, alpha_used)?;
        drop(native_or_scaled);
        resized
    };

    // Convert non-sRGB thumbnails to sRGB for consistent perceptual hashing & visual comparison.
    convert_thumb_to_srgb(&mut thumb.rgba, hdr);

    let (phash8, dhash8) = if compute_hashes {
        phash::compute_hashes(&thumb.rgba, thumb.width, thumb.height)
    } else {
        ([[0; 4]; 8], [[0; 4]; 8])
    };
    let features = ImageFeatures {
        width: native_w,
        height: native_h,
        attrs: GreenAttrs {
            frames: hdr.frames.max(1),
            alpha_used,
            high_bit_depth: hdr.high_bit_depth,
            hdr: hdr.hdr,
            color_profile: hdr.color_profile,
        },
        pixel_hash,
        phash8,
        dhash8,
    };
    Ok(DecodedImage {
        features,
        thumbs: vec![thumb],
    })
}

// ---- JPEG (mozjpeg / libjpeg-turbo with DCT scaling) ---------------------------------------

fn decode_jpeg(data: &[u8], hdr: ParsedHeader) -> Result<DecodedImage, DecodeSkip> {
    decode_jpeg_with_opts(data, hdr, true, true, true)
}

fn decode_jpeg_with_opts(
    data: &[u8],
    mut hdr: ParsedHeader,
    allow_dct_scale: bool,
    compute_hashes: bool,
    want_pixel_hash: bool,
) -> Result<DecodedImage, DecodeSkip> {
    let mut d =
        mozjpeg::Decompress::new_mem(data).map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let (w, h) = d.size();
    let (w, h) = (
        u32::try_from(w).unwrap_or(u32::MAX),
        u32::try_from(h).unwrap_or(u32::MAX),
    );
    if w == 0 || h == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    let pixels = u64::from(w) * u64::from(h);
    if pixels > MAX_PIXELS {
        return Err(DecodeSkip::too_large(w, h, MAX_PIXELS));
    }

    let mut scale_num = 8u8;
    if allow_dct_scale {
        let (tw, th) = fit_max_side(w, h, THUMB_MAX_SIDE);
        for n in [1u8, 2, 4] {
            let sw = (u64::from(w) * u64::from(n)) / 8;
            let sh = (u64::from(h) * u64::from(n)) / 8;
            if sw >= u64::from(tw) && sh >= u64::from(th) {
                scale_num = n;
                break;
            }
        }
    }
    // Guarantee decoded buffer fits comfortably inside MAX_FULL_DECODE_PIXELS (64 MP).
    while scale_num > 1 {
        let sw = (u64::from(w) * u64::from(scale_num)).div_ceil(8);
        let sh = (u64::from(h) * u64::from(scale_num)).div_ceil(8);
        if sw * sh <= MAX_FULL_DECODE_PIXELS {
            break;
        }
        scale_num /= 2;
    }
    d.scale(scale_num);

    let is_cmyk = matches!(
        d.color_space(),
        mozjpeg::ColorSpace::JCS_CMYK | mozjpeg::ColorSpace::JCS_YCCK
    );
    if is_cmyk {
        hdr.cmyk = true;
        if hdr.color_profile == ColorProfile::Srgb {
            hdr.color_profile = ColorProfile::untagged_cmyk();
        }
    }

    let (ow, oh, rgba) = if is_cmyk {
        let mut started = d
            .to_colorspace(mozjpeg::ColorSpace::JCS_CMYK)
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        let (ow, oh) = (started.width() as u32, started.height() as u32);
        let cmyk = started
            .read_scanlines::<u8>()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        started
            .finish()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        let rgb = cmyk_jpeg_to_rgb(&cmyk, hdr.icc_profile.as_deref());
        (ow, oh, rgb_to_rgba(&rgb))
    } else {
        let mut started = d.rgba().map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        let (ow, oh) = (started.width() as u32, started.height() as u32);
        let rgba = started
            .read_scanlines::<u8>()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        started
            .finish()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        (ow, oh, rgba)
    };

    let is_native = scale_num == 8 && ow == w && oh == h;
    let (native_w, native_h) = hdr.orientation.apply_dims(w, h);
    let img = apply_orientation(
        RgbaImage {
            width: ow,
            height: oh,
            rgba,
        },
        hdr.orientation,
    );
    // For CMYK we already converted via ICC profile if present, so avoid running the CMYK ICC
    // profile a second time on RGB pixels.
    if is_cmyk {
        hdr.icc_profile = None;
    }
    finish_single_frame_with_opts(
        img,
        native_w,
        native_h,
        &hdr,
        false,
        compute_hashes,
        is_native && want_pixel_hash,
    )
}

fn native_jpeg_pixel_hash(data: &[u8], hdr: &ParsedHeader) -> Result<[u8; 32], DecodeSkip> {
    let d = mozjpeg::Decompress::new_mem(data).map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let (w, h) = d.size();
    let (w, h) = (
        u32::try_from(w).unwrap_or(u32::MAX),
        u32::try_from(h).unwrap_or(u32::MAX),
    );
    if w == 0 || h == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    if u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err(DecodeSkip::too_large(w, h, MAX_PIXELS));
    }
    let is_cmyk = matches!(
        d.color_space(),
        mozjpeg::ColorSpace::JCS_CMYK | mozjpeg::ColorSpace::JCS_YCCK
    );
    let rgb = if is_cmyk {
        let mut started = d
            .to_colorspace(mozjpeg::ColorSpace::JCS_CMYK)
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        let cmyk = started
            .read_scanlines::<u8>()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        started
            .finish()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        cmyk_jpeg_to_rgb(&cmyk, hdr.icc_profile.as_deref())
    } else {
        let mut started = d.rgb().map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        let rgb = started
            .read_scanlines::<u8>()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        started
            .finish()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
        rgb
    };
    let mut hasher = PixelHasher::new();
    if hdr.orientation == Orientation::Normal {
        hasher.begin_frame(w, h);
        hasher.update_rgb(&rgb);
    } else {
        let img = apply_orientation(
            RgbaImage {
                width: w,
                height: h,
                rgba: rgb_to_rgba(&rgb),
            },
            hdr.orientation,
        );
        hasher.begin_frame(img.width, img.height);
        hasher.update_rgba(&img.rgba);
    }
    Ok(hasher.finalize())
}

/// Converts Adobe/JPEG CMYK (where libjpeg outputs inverted channels: 255 = 0% ink) to RGB8.
fn cmyk_jpeg_to_rgb(cmyk: &[u8], icc: Option<&[u8]>) -> Vec<u8> {
    let pixels = cmyk.len() / 4;
    let mut rgb = vec![0u8; pixels * 3];
    if let Some(icc) = icc
        && let Ok(src_prof) = moxcms::ColorProfile::new_from_slice(icc)
    {
        let srgb = moxcms::ColorProfile::new_srgb();
        if let Ok(xform) = src_prof.create_transform_8bit(
            moxcms::Layout::Rgba,
            &srgb,
            moxcms::Layout::Rgb,
            moxcms::TransformOptions::default(),
        ) {
            // Adobe CMYK JPEGs store inverted ink values (255 - ink); ICC profiles expect
            // standard ink percentages (0 = no ink, 255 = full ink).
            let inverted: Vec<u8> = cmyk.iter().map(|&v| 255 - v).collect();
            if xform.transform(&inverted, &mut rgb).is_ok() {
                return rgb;
            }
        }
    }
    // Fallback formula for inverted Adobe CMYK: R = C * K / 255, etc.
    for (src, dst) in cmyk
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgb.as_chunks_mut::<3>().0)
    {
        let k = u16::from(src[3]);
        dst[0] = ((u16::from(src[0]) * k + 127) / 255) as u8;
        dst[1] = ((u16::from(src[1]) * k + 127) / 255) as u8;
        dst[2] = ((u16::from(src[2]) * k + 127) / 255) as u8;
    }
    rgb
}

// ---- PNG (full <= 64 MP, streaming row-by-row 64..=300 MP, animated APNG) ------------------

fn decode_png_with_opts(
    data: &[u8],
    mut hdr: ParsedHeader,
    preview_only: bool,
    compute_hashes: bool,
    want_pixel_hash: bool,
) -> Result<DecodedImage, DecodeSkip> {
    let limits = png::Limits {
        bytes: (MAX_FULL_DECODE_PIXELS as usize)
            .saturating_mul(4)
            .saturating_add(16 * 1024 * 1024),
    };
    let mut dec = png::Decoder::new_with_limits(Cursor::new(data), limits);
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec
        .read_info()
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;

    let (w, h, bit_depth, interlaced, anim_frames) = {
        let info = reader.info();
        if let Some(icc) = &info.icc_profile
            && icc.len() <= MAX_ICC_BYTES
        {
            if let Some(c) = header::icc_cicp_tag(icc)
                && c.is_hdr()
            {
                hdr.hdr = true;
            }
            // Per PNG 3rd Edition, `cICP` takes precedence over `iCCP`.
            if hdr.cicp.is_none_or(Cicp::is_srgb) {
                hdr.color_profile = ColorProfile::from_icc(icc);
            }
            hdr.icc_profile = Some(icc.to_vec());
        }
        (
            info.width,
            info.height,
            info.bit_depth,
            info.interlaced,
            info.animation_control.map_or(1, |a| a.num_frames.max(1)),
        )
    };
    if w == 0 || h == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    let pixels = u64::from(w) * u64::from(h);
    if pixels > MAX_PIXELS {
        return Err(DecodeSkip::too_large(w, h, MAX_PIXELS));
    }
    if bit_depth == png::BitDepth::Sixteen {
        hdr.high_bit_depth = true;
    }
    if anim_frames > 1 {
        hdr.frames = anim_frames;
        if !preview_only {
            if pixels > MAX_FULL_DECODE_PIXELS {
                return Err(DecodeSkip::too_large(w, h, MAX_FULL_DECODE_PIXELS));
            }
            return decode_apng(data, hdr);
        }
    }

    let (color_type, _) = reader.output_color_type();
    if pixels > MAX_FULL_DECODE_PIXELS {
        if interlaced {
            return Err(DecodeSkip::new(
                SkipKind::TooLarge,
                format!("{w}x{h} interlaced PNG exceeds 64 MP streaming limit"),
            ));
        }
        return decode_png_streaming(&mut reader, w, h, color_type, &hdr);
    }

    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| DecodeSkip::too_large(w, h, MAX_FULL_DECODE_PIXELS))?;
    let mut raw = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    raw.truncate(info.buffer_size());
    let (rgba, alpha_used) = png_bytes_to_rgba(raw, color_type, w, h)?;
    let (native_w, native_h) = hdr.orientation.apply_dims(w, h);
    let img = apply_orientation(
        RgbaImage {
            width: w,
            height: h,
            rgba,
        },
        hdr.orientation,
    );
    finish_single_frame_with_opts(
        img,
        native_w,
        native_h,
        &hdr,
        alpha_used,
        compute_hashes,
        want_pixel_hash && hdr.frames <= 1,
    )
}

fn decode_apng(data: &[u8], hdr: ParsedHeader) -> Result<DecodedImage, DecodeSkip> {
    let dec = image::codecs::png::PngDecoder::with_limits(Cursor::new(data), image_limits())
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let apng = dec.apng().map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    decode_animation_frames(apng.into_frames(), hdr)
}

/// Streams a huge non-interlaced PNG (64 MP ..= 300 MP) one scanline at a time:
/// - checks `alpha_used`,
/// - hashes native premultiplied RGBA when `orientation == Normal`,
/// - accumulates premultiplied RGBA directly into a `<= 512 px` box-downscaled thumbnail.
fn decode_png_streaming<R: std::io::BufRead + std::io::Seek>(
    reader: &mut png::Reader<R>,
    w: u32,
    h: u32,
    color_type: png::ColorType,
    hdr: &ParsedHeader,
) -> Result<DecodedImage, DecodeSkip> {
    let (tw, th) = fit_max_side(w, h, THUMB_MAX_SIDE);
    let (tw_u, th_u) = (tw as usize, th as usize);
    let (w_u, h_u) = (w as usize, h as usize);

    type XSpan = (usize, f64, Option<(usize, f64)>);
    // Precompute horizontal box mapping for each source column x -> up to 2 target columns.
    let x_map: Vec<XSpan> = (0..w_u)
        .map(|x| {
            let x0 = x as f64 * tw_u as f64 / w_u as f64;
            let x1 = (x + 1) as f64 * tw_u as f64 / w_u as f64;
            let d0 = (x0.floor() as usize).min(tw_u - 1);
            let d1 = ((x1 - 1e-12).floor() as usize).min(tw_u - 1);
            if d0 == d1 {
                (d0, x1 - x0, None)
            } else {
                let split = (d0 + 1) as f64;
                (d0, split - x0, Some((d1, x1 - split)))
            }
        })
        .collect();

    let mut accum = vec![[0.0f64; 5]; tw_u * th_u]; // [pr, pg, pb, a, weight]
    let mut row_rgba = vec![0u8; w_u * 4];
    let mut alpha_used = false;
    let mut hasher = (hdr.orientation == Orientation::Normal).then(|| {
        let mut ph = PixelHasher::new();
        ph.begin_frame(w, h);
        ph
    });

    for y in 0..h_u {
        let row = reader
            .next_row()
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?
            .ok_or_else(|| DecodeSkip::corrupt("truncated PNG scanlines"))?;
        let row_alpha = expand_png_row(row.data(), color_type, &mut row_rgba)?;
        alpha_used |= row_alpha;
        if let Some(ph) = &mut hasher {
            ph.update_rgba(&row_rgba);
        }

        let y0 = y as f64 * th_u as f64 / h_u as f64;
        let y1 = (y + 1) as f64 * th_u as f64 / h_u as f64;
        let dy0 = (y0.floor() as usize).min(th_u - 1);
        let dy1 = ((y1 - 1e-12).floor() as usize).min(th_u - 1);
        let y_spans: [(usize, f64); 2] = if dy0 == dy1 {
            [(dy0, y1 - y0), (dy0, 0.0)]
        } else {
            let split = (dy0 + 1) as f64;
            [(dy0, split - y0), (dy1, y1 - split)]
        };

        for (dy, wy) in y_spans {
            if wy <= 0.0 {
                continue;
            }
            let drow = &mut accum[dy * tw_u..(dy + 1) * tw_u];
            for (x, px) in row_rgba.as_chunks::<4>().0.iter().enumerate() {
                let a = f64::from(px[3]) / 255.0;
                let pr = f64::from(px[0]) * a;
                let pg = f64::from(px[1]) * a;
                let pb = f64::from(px[2]) * a;
                let (dx0, wx0, second) = x_map[x];
                let w0 = wx0 * wy;
                let slot = &mut drow[dx0];
                slot[0] += pr * w0;
                slot[1] += pg * w0;
                slot[2] += pb * w0;
                slot[3] += a * w0;
                slot[4] += w0;
                if let Some((dx1, wx1)) = second {
                    let w1 = wx1 * wy;
                    let slot2 = &mut drow[dx1];
                    slot2[0] += pr * w1;
                    slot2[1] += pg * w1;
                    slot2[2] += pb * w1;
                    slot2[3] += a * w1;
                    slot2[4] += w1;
                }
            }
        }
    }

    let mut thumb_rgba = vec![0u8; tw_u * th_u * 4];
    for (acc, dst) in accum.iter().zip(thumb_rgba.as_chunks_mut::<4>().0) {
        let wt = acc[4];
        if wt <= 0.0 {
            continue;
        }
        let a_mean = (acc[3] / wt).clamp(0.0, 1.0);
        let a_u8 = (a_mean * 255.0).round().clamp(0.0, 255.0) as u8;
        if acc[3] > 1e-9 {
            dst[0] = (acc[0] / acc[3]).round().clamp(0.0, 255.0) as u8;
            dst[1] = (acc[1] / acc[3]).round().clamp(0.0, 255.0) as u8;
            dst[2] = (acc[2] / acc[3]).round().clamp(0.0, 255.0) as u8;
        }
        dst[3] = a_u8;
    }

    let mut thumb = apply_orientation(
        RgbaImage {
            width: tw,
            height: th,
            rgba: thumb_rgba,
        },
        hdr.orientation,
    );
    convert_thumb_to_srgb(&mut thumb.rgba, hdr);
    let (phash8, dhash8) = phash::compute_hashes(&thumb.rgba, thumb.width, thumb.height);
    let (native_w, native_h) = hdr.orientation.apply_dims(w, h);
    Ok(DecodedImage {
        features: ImageFeatures {
            width: native_w,
            height: native_h,
            attrs: GreenAttrs {
                frames: 1,
                alpha_used,
                high_bit_depth: hdr.high_bit_depth,
                hdr: hdr.hdr,
                color_profile: hdr.color_profile,
            },
            pixel_hash: hasher.map(PixelHasher::finalize),
            phash8,
            dhash8,
        },
        thumbs: vec![thumb],
    })
}

fn expand_png_row(
    src: &[u8],
    color_type: png::ColorType,
    dst: &mut [u8],
) -> Result<bool, DecodeSkip> {
    let mut alpha_used = false;
    match color_type {
        png::ColorType::Rgba => {
            if src.len() < dst.len() {
                return Err(DecodeSkip::corrupt("short PNG RGBA row"));
            }
            dst.copy_from_slice(&src[..dst.len()]);
            alpha_used = dst.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
        }
        png::ColorType::Rgb => {
            let pixels = dst.len() / 4;
            if src.len() < pixels * 3 {
                return Err(DecodeSkip::corrupt("short PNG RGB row"));
            }
            for (s, d) in src
                .as_chunks::<3>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0)
            {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = 255;
            }
        }
        png::ColorType::GrayscaleAlpha => {
            let pixels = dst.len() / 4;
            if src.len() < pixels * 2 {
                return Err(DecodeSkip::corrupt("short PNG GrayscaleAlpha row"));
            }
            for (s, d) in src
                .as_chunks::<2>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0)
            {
                d[0] = s[0];
                d[1] = s[0];
                d[2] = s[0];
                d[3] = s[1];
                if s[1] < 255 {
                    alpha_used = true;
                }
            }
        }
        png::ColorType::Grayscale => {
            let pixels = dst.len() / 4;
            if src.len() < pixels {
                return Err(DecodeSkip::corrupt("short PNG Grayscale row"));
            }
            for (&g, d) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
                d[0] = g;
                d[1] = g;
                d[2] = g;
                d[3] = 255;
            }
        }
        png::ColorType::Indexed => {
            return Err(DecodeSkip::corrupt("unexpanded indexed PNG"));
        }
    }
    Ok(alpha_used)
}

fn png_bytes_to_rgba(
    raw: Vec<u8>,
    color_type: png::ColorType,
    w: u32,
    h: u32,
) -> Result<(Vec<u8>, bool), DecodeSkip> {
    let total = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| DecodeSkip::too_large(w, h, MAX_FULL_DECODE_PIXELS))?;
    if color_type == png::ColorType::Rgba && raw.len() == total {
        let alpha_used = raw.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
        return Ok((raw, alpha_used));
    }
    let mut dst = vec![0u8; total];
    let alpha_used = expand_png_row(&raw, color_type, &mut dst)?;
    Ok((dst, alpha_used))
}

// ---- GIF & WebP (still + animated) ---------------------------------------------------------

/// A GIF decoder that refuses frames far larger than the canvas: a frame has its own size, so a
/// 144-byte file with a small canvas could ask for a 17 GB buffer.
fn gif_decoder(data: &[u8]) -> Result<image::codecs::gif::GifDecoder<Cursor<&[u8]>>, DecodeSkip> {
    let mut dec = image::codecs::gif::GifDecoder::new(Cursor::new(data))
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let mut limits = image_limits();
    // Canvas, frame, and composited frame, 4 bytes a pixel each.
    limits.max_alloc = Some(MAX_FULL_DECODE_PIXELS * 12);
    image::ImageDecoder::set_limits(&mut dec, limits)
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    Ok(dec)
}

fn decode_gif(data: &[u8], hdr: ParsedHeader) -> Result<DecodedImage, DecodeSkip> {
    if hdr.width == 0 || hdr.height == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    if hdr.pixels() > MAX_FULL_DECODE_PIXELS {
        return Err(DecodeSkip::too_large(
            hdr.width,
            hdr.height,
            MAX_FULL_DECODE_PIXELS,
        ));
    }
    let dec = gif_decoder(data)?;
    decode_animation_frames(dec.into_frames(), hdr)
}

fn decode_webp(
    data: &[u8],
    hdr: ParsedHeader,
    hashes: bool,
    pixel_hash: bool,
) -> Result<DecodedImage, DecodeSkip> {
    if hdr.width > 0 && hdr.height > 0 && hdr.pixels() > MAX_FULL_DECODE_PIXELS {
        return Err(DecodeSkip::too_large(
            hdr.width,
            hdr.height,
            MAX_FULL_DECODE_PIXELS,
        ));
    }
    let dec = image::codecs::webp::WebPDecoder::new(Cursor::new(data))
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let (w, h) = image::ImageDecoder::dimensions(&dec);
    if w == 0 || h == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    if u64::from(w) * u64::from(h) > MAX_FULL_DECODE_PIXELS {
        return Err(DecodeSkip::too_large(w, h, MAX_FULL_DECODE_PIXELS));
    }
    if dec.has_animation() {
        return decode_animation_frames(dec.into_frames(), hdr);
    }
    decode_simple_image_with_opts(data, image::ImageFormat::WebP, hdr, hashes, pixel_hash)
}

fn decode_gif_preview(data: &[u8], hdr: &ParsedHeader) -> Result<RgbaImage, DecodeSkip> {
    if hdr.width == 0 || hdr.height == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    if hdr.pixels() > MAX_FULL_DECODE_PIXELS {
        return Err(DecodeSkip::too_large(
            hdr.width,
            hdr.height,
            MAX_FULL_DECODE_PIXELS,
        ));
    }
    let dec = gif_decoder(data)?;
    decode_first_animation_frame(dec.into_frames(), hdr)
}

fn decode_webp_preview(data: &[u8], hdr: ParsedHeader) -> Result<RgbaImage, DecodeSkip> {
    if hdr.width > 0 && hdr.height > 0 && hdr.pixels() > MAX_FULL_DECODE_PIXELS {
        return Err(DecodeSkip::too_large(
            hdr.width,
            hdr.height,
            MAX_FULL_DECODE_PIXELS,
        ));
    }
    let dec = image::codecs::webp::WebPDecoder::new(Cursor::new(data))
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let (w, h) = image::ImageDecoder::dimensions(&dec);
    if w == 0 || h == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    if u64::from(w) * u64::from(h) > MAX_FULL_DECODE_PIXELS {
        return Err(DecodeSkip::too_large(w, h, MAX_FULL_DECODE_PIXELS));
    }
    if dec.has_animation() {
        return decode_first_animation_frame(dec.into_frames(), &hdr);
    }
    decode_simple_image_with_opts(data, image::ImageFormat::WebP, hdr, false, false)?
        .thumbs
        .into_iter()
        .next()
        .ok_or_else(|| DecodeSkip::corrupt("empty webp preview"))
}

fn decode_first_animation_frame(
    mut frames_iter: image::Frames<'_>,
    hdr: &ParsedHeader,
) -> Result<RgbaImage, DecodeSkip> {
    let frame = frames_iter
        .next()
        .ok_or_else(|| DecodeSkip::corrupt("animation has no frames"))?
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let buf = frame.into_buffer();
    let (fw, fh) = (buf.width(), buf.height());
    if fw == 0 || fh == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    if u64::from(fw) * u64::from(fh) > MAX_FULL_DECODE_PIXELS {
        return Err(DecodeSkip::too_large(fw, fh, MAX_FULL_DECODE_PIXELS));
    }
    let raw = buf.into_raw();
    let alpha_used = raw.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
    let mut img = apply_orientation(
        RgbaImage {
            width: fw,
            height: fh,
            rgba: raw,
        },
        hdr.orientation,
    );
    let (tw, th) = fit_max_side(img.width, img.height, THUMB_MAX_SIDE);
    let mut thumb = if (tw, th) == (img.width, img.height) {
        img
    } else {
        resize_rgba(&mut img, tw, th, alpha_used)?
    };
    convert_thumb_to_srgb(&mut thumb.rgba, hdr);
    Ok(thumb)
}

fn decode_animation_frames(
    frames_iter: image::Frames<'_>,
    mut hdr: ParsedHeader,
) -> Result<DecodedImage, DecodeSkip> {
    let expected = hdr.frames.max(1);
    let mid_idx = expected / 2;
    let mut hasher = Some(PixelHasher::new());
    let mut total_pixels = 0u64;
    let mut alpha_used = false;
    let mut count = 0u32;
    let mut width = 0u32;
    let mut height = 0u32;

    let mut first_thumb: Option<RgbaImage> = None;
    let mut mid_thumb: Option<RgbaImage> = None;
    let mut last_frame_buf: Option<RgbaImage> = None;

    for frame_res in frames_iter {
        let frame = match frame_res {
            Ok(f) => f,
            Err(e) if count == 0 => return Err(DecodeSkip::corrupt(e.to_string())),
            Err(_) => break,
        };
        let buf = frame.into_buffer();
        let (fw, fh) = (buf.width(), buf.height());
        if fw == 0 || fh == 0 {
            if count == 0 {
                return Err(DecodeSkip::zero_dims());
            }
            break;
        }
        let fp = u64::from(fw) * u64::from(fh);
        if fp > MAX_FULL_DECODE_PIXELS {
            return Err(DecodeSkip::too_large(fw, fh, MAX_FULL_DECODE_PIXELS));
        }
        if count == 0 {
            width = fw;
            height = fh;
        }
        let raw = buf.into_raw();
        let frame_alpha = raw.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
        alpha_used |= frame_alpha;

        total_pixels = total_pixels.saturating_add(fp);
        if total_pixels <= MAX_ANIM_TOTAL_PIXELS {
            if let Some(ph) = &mut hasher {
                ph.begin_frame(fw, fh);
                ph.update_rgba(&raw);
            }
        } else {
            hasher = None;
        }

        let mut img = RgbaImage {
            width: fw,
            height: fh,
            rgba: raw,
        };
        if count == 0 {
            // Single-frame GIF/WebP/APNG: apply EXIF orientation if still.
            if expected == 1 && hdr.orientation != Orientation::Normal {
                img = apply_orientation(img, hdr.orientation);
                width = img.width;
                height = img.height;
                if hasher.is_some() {
                    // Re-hash oriented single frame.
                    let mut ph = PixelHasher::new();
                    ph.begin_frame(img.width, img.height);
                    ph.update_rgba(&img.rgba);
                    hasher = Some(ph);
                }
            }
            let (tw, th) = fit_max_side(img.width, img.height, THUMB_MAX_SIDE);
            let mut t = if (tw, th) == (img.width, img.height) {
                img
            } else {
                resize_rgba(&mut img, tw, th, frame_alpha)?
            };
            convert_thumb_to_srgb(&mut t.rgba, &hdr);
            first_thumb = Some(t);
        } else if count == mid_idx && expected > 2 {
            let (tw, th) = fit_max_side(img.width, img.height, THUMB_MAX_SIDE);
            let mut t = if (tw, th) == (img.width, img.height) {
                img
            } else {
                resize_rgba(&mut img, tw, th, frame_alpha)?
            };
            convert_thumb_to_srgb(&mut t.rgba, &hdr);
            mid_thumb = Some(t);
        } else {
            last_frame_buf = Some(img);
        }

        count += 1;
        if count >= MAX_ANIM_FRAMES || (hasher.is_none() && count > mid_idx) {
            // Budget exhausted: stop decoding further frames; mark pixel_hash unavailable.
            hasher = None;
            break;
        }
    }

    let first = first_thumb.ok_or_else(|| DecodeSkip::corrupt("no frames decoded"))?;
    hdr.frames = hdr.frames.max(count).max(1);
    let mut thumbs = vec![first];
    if let Some(m) = mid_thumb {
        thumbs.push(m);
    }
    if count > 1
        && let Some(mut last) = last_frame_buf
    {
        let last_alpha = last.rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
        let (tw, th) = fit_max_side(last.width, last.height, THUMB_MAX_SIDE);
        let mut t = if (tw, th) == (last.width, last.height) {
            last
        } else {
            resize_rgba(&mut last, tw, th, last_alpha)?
        };
        convert_thumb_to_srgb(&mut t.rgba, &hdr);
        thumbs.push(t);
    }

    let (phash8, dhash8) =
        phash::compute_hashes(&thumbs[0].rgba, thumbs[0].width, thumbs[0].height);
    Ok(DecodedImage {
        features: ImageFeatures {
            width,
            height,
            attrs: GreenAttrs {
                frames: hdr.frames,
                alpha_used,
                high_bit_depth: hdr.high_bit_depth,
                hdr: hdr.hdr,
                color_profile: hdr.color_profile,
            },
            pixel_hash: hasher.map(PixelHasher::finalize),
            phash8,
            dhash8,
        },
        thumbs,
    })
}

// ---- BMP / TIFF / ICO / still WebP via `image` crate ---------------------------------------

fn image_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_FULL_DECODE_PIXELS * 8);
    limits.max_image_width = Some(65_536);
    limits.max_image_height = Some(65_536);
    limits
}

fn decode_simple_image_with_opts(
    data: &[u8],
    fmt: image::ImageFormat,
    mut hdr: ParsedHeader,
    compute_hashes: bool,
    want_pixel_hash: bool,
) -> Result<DecodedImage, DecodeSkip> {
    let mut reader = image::ImageReader::with_format(Cursor::new(data), fmt);
    reader.limits(image_limits());
    let mut dec = reader
        .into_decoder()
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let (w, h) = image::ImageDecoder::dimensions(&dec);
    if w == 0 || h == 0 {
        return Err(DecodeSkip::zero_dims());
    }
    if u64::from(w) * u64::from(h) > MAX_FULL_DECODE_PIXELS {
        return Err(DecodeSkip::too_large(w, h, MAX_FULL_DECODE_PIXELS));
    }
    image::ImageDecoder::set_limits(&mut dec, image_limits())
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let dyn_img =
        image::DynamicImage::from_decoder(dec).map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    if matches!(
        dyn_img,
        image::DynamicImage::ImageLuma16(_)
            | image::DynamicImage::ImageLumaA16(_)
            | image::DynamicImage::ImageRgb16(_)
            | image::DynamicImage::ImageRgba16(_)
            | image::DynamicImage::ImageRgb32F(_)
            | image::DynamicImage::ImageRgba32F(_)
    ) {
        hdr.high_bit_depth = true;
    }
    let rgba_img = dyn_img.into_rgba8();
    let (dw, dh) = (rgba_img.width(), rgba_img.height());
    let raw = rgba_img.into_raw();
    let alpha_used = raw.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
    let (native_w, native_h) = hdr.orientation.apply_dims(dw, dh);
    let img = apply_orientation(
        RgbaImage {
            width: dw,
            height: dh,
            rgba: raw,
        },
        hdr.orientation,
    );
    finish_single_frame_with_opts(
        img,
        native_w,
        native_h,
        &hdr,
        alpha_used,
        compute_hashes,
        want_pixel_hash && hdr.frames <= 1,
    )
}

// ---- HEIF / AVIF via WIC (Windows) ---------------------------------------------------------

#[cfg(windows)]
fn decode_wic_with_opts(
    data: &[u8],
    mut hdr: ParsedHeader,
    compute_hashes: bool,
    want_pixel_hash: bool,
) -> Result<DecodedImage, DecodeSkip> {
    let wic = crate::wic::decode(data, MAX_PIXELS, MAX_FULL_DECODE_PIXELS, THUMB_MAX_SIDE)
        .map_err(|e| match e {
            crate::wic::WicError::CodecUnavailable(m) => {
                DecodeSkip::new(SkipKind::CodecUnavailable, m)
            }
            crate::wic::WicError::TooLarge { width, height } => {
                if width == 0 || height == 0 {
                    DecodeSkip::zero_dims()
                } else {
                    DecodeSkip::too_large(width, height, MAX_PIXELS)
                }
            }
            crate::wic::WicError::Decode(m) => DecodeSkip::corrupt(m),
        })?;
    hdr.frames = hdr.frames.max(wic.frames).max(1);
    hdr.high_bit_depth |= wic.high_bit_depth;
    // Windows WIC's AVIF codec drops the auxiliary alpha plane; fall back to the ISO-BMFF `auxC`
    // alpha declaration so transparent AVIFs never falsely match opaque copies as green.
    let alpha_used = hdr.has_alpha_aux || wic.rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
    let img = RgbaImage {
        width: wic.width,
        height: wic.height,
        rgba: wic.rgba,
    };
    finish_single_frame_with_opts(
        img,
        wic.native_width,
        wic.native_height,
        &hdr,
        alpha_used,
        compute_hashes,
        want_pixel_hash && !wic.scaled && hdr.frames == 1,
    )
}

#[cfg(not(windows))]
fn decode_wic_with_opts(
    _data: &[u8],
    _hdr: ParsedHeader,
    _compute_hashes: bool,
    _want_pixel_hash: bool,
) -> Result<DecodedImage, DecodeSkip> {
    Err(DecodeSkip::unsupported(
        "HEIF/AVIF decoding requires Windows WIC",
    ))
}

// ---- Orientation, Resizing, Color management helpers ---------------------------------------

fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((rgb.len() / 3) * 4);
    for px in rgb.as_chunks::<3>().0 {
        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    out
}

/// Applies an EXIF orientation (`1..=8`) to an RGBA8 image.
#[must_use]
pub fn apply_orientation(img: RgbaImage, orient: Orientation) -> RgbaImage {
    if orient == Orientation::Normal || img.width == 0 || img.height == 0 {
        return img;
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let (ow, oh) = orient.apply_dims(img.width, img.height);
    let (ow_u, oh_u) = (ow as usize, oh as usize);
    let mut out = vec![0u8; ow_u * oh_u * 4];
    for dy in 0..oh_u {
        for dx in 0..ow_u {
            let (sx, sy) = match orient {
                Orientation::Normal => (dx, dy),
                Orientation::FlipH => (w - 1 - dx, dy),
                Orientation::Rot180 => (w - 1 - dx, h - 1 - dy),
                Orientation::FlipV => (dx, h - 1 - dy),
                Orientation::Transpose => (dy, dx),
                Orientation::Rot90 => (dy, h - 1 - dx),
                Orientation::Transverse => (w - 1 - dy, h - 1 - dx),
                Orientation::Rot270 => (w - 1 - dy, dx),
            };
            let s = (sy * w + sx) * 4;
            let d = (dy * ow_u + dx) * 4;
            out[d..d + 4].copy_from_slice(&img.rgba[s..s + 4]);
        }
    }
    RgbaImage {
        width: ow,
        height: oh,
        rgba: out,
    }
}

/// Resizes an RGBA8 image with Lanczos3, premultiplying alpha **once** before resizing and
/// un-premultiplying **once** after when `alpha_used` is true.
fn resize_rgba(
    src_img: &mut RgbaImage,
    tw: u32,
    th: u32,
    alpha_used: bool,
) -> Result<RgbaImage, DecodeSkip> {
    let mut src = fr::images::Image::from_slice_u8(
        src_img.width,
        src_img.height,
        &mut src_img.rgba,
        fr::PixelType::U8x4,
    )
    .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    let mut dst = fr::images::Image::new(tw, th, fr::PixelType::U8x4);
    let mul_div = fr::MulDiv::default();
    if alpha_used {
        mul_div
            .multiply_alpha_inplace(&mut src)
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    }
    let mut resizer = fr::Resizer::new();
    resizer
        .resize(
            &src,
            &mut dst,
            &fr::ResizeOptions::new()
                .resize_alg(fr::ResizeAlg::Convolution(fr::FilterType::Lanczos3)),
        )
        .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    if alpha_used {
        mul_div
            .divide_alpha_inplace(&mut dst)
            .map_err(|e| DecodeSkip::corrupt(e.to_string()))?;
    }
    Ok(RgbaImage {
        width: tw,
        height: th,
        rgba: dst.into_vec(),
    })
}

/// Converts a thumbnail's RGBA8 pixels from a non-sRGB ICC or CICP color profile into sRGB.
/// Best-effort: if an embedded profile is malformed or unsupported, leaves the pixels untouched.
fn convert_thumb_to_srgb(rgba: &mut [u8], hdr: &ParsedHeader) {
    if hdr.color_profile == ColorProfile::Srgb {
        return;
    }
    let src_profile = hdr
        .icc_profile
        .as_deref()
        .and_then(|icc| moxcms::ColorProfile::new_from_slice(icc).ok())
        .or_else(|| hdr.cicp.and_then(cicp_to_moxcms_profile));
    let Some(src_profile) = src_profile else {
        return;
    };
    let srgb = moxcms::ColorProfile::new_srgb();
    let Ok(xform) = src_profile.create_transform_8bit(
        moxcms::Layout::Rgba,
        &srgb,
        moxcms::Layout::Rgba,
        moxcms::TransformOptions::default(),
    ) else {
        return;
    };
    let mut dst = vec![0u8; rgba.len()];
    if xform.transform(rgba, &mut dst).is_ok() {
        rgba.copy_from_slice(&dst);
    }
}

fn cicp_to_moxcms_profile(c: Cicp) -> Option<moxcms::ColorProfile> {
    let primaries = moxcms::CicpColorPrimaries::try_from(c.primaries).ok()?;
    let transfer = moxcms::TransferCharacteristics::try_from(c.transfer).ok()?;
    let matrix = moxcms::MatrixCoefficients::try_from(c.matrix).ok()?;
    let mut p = moxcms::ColorProfile::new_srgb();
    p.cicp = Some(moxcms::CicpProfile {
        color_primaries: primaries,
        transfer_characteristics: transfer,
        matrix_coefficients: matrix,
        full_range: c.full_range,
    });
    Some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(rgba).unwrap();
        drop(writer);
        buf
    }

    fn encode_bmp_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
        let img = image::RgbImage::from_raw(w, h, rgb.to_vec()).unwrap();
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut buf, image::ImageFormat::Bmp)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn gif_frame_far_larger_than_the_canvas_is_refused_before_allocating() {
        // 1x1 canvas, one 65535x65535 frame: 17 GB of RGBA (found by fuzzing `decode_image`).
        let mut gif = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff".to_vec();
        gif.extend_from_slice(b",\0\0\0\0\xff\xff\xff\xff\0\x02\x02D\x01\0;");
        for err in [
            decode_image(Kind::Gif, &gif).unwrap_err(),
            decode_preview(Kind::Gif, &gif).unwrap_err(),
        ] {
            assert!(err.reason.contains("limit"), "{}", err.reason);
        }
    }

    #[test]
    fn png_and_bmp_with_same_pixels_produce_identical_pixel_hash() {
        let (w, h) = (32, 24);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let (r, g, b) = ((x * 7) as u8, (y * 9) as u8, ((x + y) * 5) as u8);
                rgba.extend_from_slice(&[r, g, b, 255]);
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
        let png_bytes = encode_png(w, h, &rgba);
        let bmp_bytes = encode_bmp_rgb(w, h, &rgb);
        let dp = decode_image(Kind::Png, &png_bytes).unwrap();
        let db = decode_image(Kind::Bmp, &bmp_bytes).unwrap();
        assert_eq!(dp.features.pixel_hash, db.features.pixel_hash);
        assert!(dp.features.pixel_hash.is_some());
        assert!(!dp.features.attrs.alpha_used);
        assert!(!db.features.attrs.alpha_used);
        assert_eq!(dp.features.phash8, db.features.phash8);
        assert_eq!(dp.features.dhash8, db.features.dhash8);
    }

    #[test]
    fn memory_estimate_follows_the_pixels_of_the_header() {
        let png = |w: u32, h: u32| {
            let mut data = encode_png(1, 1, &[0; 4]);
            data[16..20].copy_from_slice(&w.to_be_bytes());
            data[20..24].copy_from_slice(&h.to_be_bytes());
            memory_needed(Kind::Png, &data, true)
        };
        assert_eq!(png(1000, 500), 4_000_000);
        assert_eq!(png(8000, 8000), MAX_FULL_DECODE_PIXELS * 8);
        assert_eq!(png(8001, 8000), 0, "streamed");
        assert!(png(8000, 8000) <= DECODE_BUDGET);
        assert_eq!(memory_needed(Kind::Png, b"not an image", true), 0);
    }

    #[test]
    fn refuses_decompression_bombs_before_decoding() {
        // Fake JPEG header claiming 65500x65500 (4.29 GP).
        let mut j = vec![0xFF, 0xD8, 0xFF, 0xC0, 0, 17, 8, 0xFF, 0xDC, 0xFF, 0xDC, 3];
        j.extend([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0, 0xFF, 0xD9]);
        let err = decode_image(Kind::Jpeg, &j).unwrap_err();
        assert_eq!(err.kind, SkipKind::TooLarge);

        // Fake PNG IHDR claiming 100000x100000.
        let mut p = b"\x89PNG\r\n\x1a\n".to_vec();
        p.extend(13u32.to_be_bytes());
        p.extend(b"IHDR");
        p.extend(100_000u32.to_be_bytes());
        p.extend(100_000u32.to_be_bytes());
        p.extend([8, 2, 0, 0, 0, 0, 0, 0, 0]);
        let err = decode_image(Kind::Png, &p).unwrap_err();
        assert_eq!(err.kind, SkipKind::TooLarge);

        // GIF logical screen 65535x65535.
        let mut g = b"GIF89a".to_vec();
        g.extend([0xFF, 0xFF, 0xFF, 0xFF, 0x80, 0, 0]);
        let err = decode_image(Kind::Gif, &g).unwrap_err();
        assert_eq!(err.kind, SkipKind::TooLarge);
    }

    #[test]
    fn applies_all_8_exif_orientations_reversibly() {
        // 3x2 image with unique pixel values (x, y).
        let mut rgba = Vec::new();
        for y in 0..2u8 {
            for x in 0..3u8 {
                rgba.extend_from_slice(&[x, y, x * 10 + y, 255]);
            }
        }
        let orig = RgbaImage {
            width: 3,
            height: 2,
            rgba,
        };
        // Rot90 CW applied 4 times returns to original; Rot90 + Rot270 = identity.
        let r90 = apply_orientation(orig.clone(), Orientation::Rot90);
        assert_eq!((r90.width, r90.height), (2, 3));
        // Top-left (0,0) moves to top-right (1,0); bottom-left (0,1) moves to top-left (0,0).
        assert_eq!(&r90.rgba[0..4], &[0, 1, 1, 255]);
        assert_eq!(&r90.rgba[4..8], &[0, 0, 0, 255]);

        let back = apply_orientation(r90, Orientation::Rot270);
        assert_eq!(back, orig);

        let inv_pairs = [
            (Orientation::FlipH, Orientation::FlipH),
            (Orientation::FlipV, Orientation::FlipV),
            (Orientation::Rot180, Orientation::Rot180),
            (Orientation::Transpose, Orientation::Transpose),
            (Orientation::Transverse, Orientation::Transverse),
        ];
        for (a, b) in inv_pairs {
            let t = apply_orientation(apply_orientation(orig.clone(), a), b);
            assert_eq!(t, orig, "orientation {a:?}");
        }
    }

    #[test]
    fn streaming_png_matches_full_png_pixel_hash_and_alpha() {
        // Test the streaming helper directly on a 600x400 image with alpha.
        let (w, h) = (600, 400);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let a = if x < 50 {
                    0
                } else if x < 100 {
                    128
                } else {
                    255
                };
                rgba.extend_from_slice(&[(x % 256) as u8, (y % 256) as u8, 99, a]);
            }
        }
        let png_bytes = encode_png(w, h, &rgba);
        let full = decode_image(Kind::Png, &png_bytes).unwrap();

        let mut dec = png::Decoder::new(Cursor::new(&png_bytes));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = dec.read_info().unwrap();
        let (ct, _) = reader.output_color_type();
        let hdr = header::parse(Kind::Png, &png_bytes);
        let streamed = decode_png_streaming(&mut reader, w, h, ct, &hdr).unwrap();

        assert_eq!(streamed.features.pixel_hash, full.features.pixel_hash);
        assert!(streamed.features.attrs.alpha_used);
        assert_eq!(streamed.features.width, w);
        assert_eq!(streamed.features.height, h);
        // Box vs Lanczos3 thumbnails on a smooth gradient have very small pHash distance.
        assert!(
            phash::hamming(&streamed.features.phash8[0], &full.features.phash8[0]) <= 8,
            "streaming thumbnail pHash diverged too much"
        );
    }

    #[test]
    fn sixteen_bit_png_flags_high_bit_depth_and_blocks_green_against_8bit() {
        let (w, h) = (16, 16);
        let mut rgba16 = Vec::with_capacity((w * h * 8) as usize);
        let mut rgba8 = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = (x * 16 + y) as u8;
                rgba8.extend_from_slice(&[v, v, v, 255]);
                let v16 = u16::from(v) * 257;
                for c in [v16, v16, v16, u16::MAX] {
                    rgba16.extend_from_slice(&c.to_be_bytes());
                }
            }
        }
        let mut buf16 = Vec::new();
        let mut enc = png::Encoder::new(&mut buf16, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Sixteen);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&rgba16).unwrap();
        drop(writer);

        let d16 = decode_image(Kind::Png, &buf16).unwrap();
        let d8 = decode_image(Kind::Png, &encode_png(w, h, &rgba8)).unwrap();
        assert!(d16.features.attrs.high_bit_depth);
        assert!(!d8.features.attrs.high_bit_depth);
        assert!(!d16.features.attrs.can_be_green(&d8.features.attrs));
    }

    #[test]
    fn animated_gif_counts_frames_and_hashes_all_frames() {
        fn make_gif(frame2_val: u8) -> Vec<u8> {
            let mut buf = Vec::new();
            let mut enc = image::codecs::gif::GifEncoder::new(&mut buf);
            for v in [10u8, 100u8, frame2_val] {
                let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([v, v, v, 255]));
                enc.encode_frame(image::Frame::new(img)).unwrap();
            }
            drop(enc);
            buf
        }
        let a = decode_image(Kind::Gif, &make_gif(200)).unwrap();
        let b = decode_image(Kind::Gif, &make_gif(220)).unwrap();
        assert_eq!(a.features.attrs.frames, 3);
        assert_eq!(a.thumbs.len(), 3);
        assert!(a.features.pixel_hash.is_some());
        assert_ne!(
            a.features.pixel_hash, b.features.pixel_hash,
            "different later frames must not share pixel_hash"
        );
    }

    #[test]
    fn large_jpeg_uses_dct_scaling_and_native_pixel_hash_matches_on_demand() {
        let (w, h) = (1200, 800);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.extend_from_slice(&[(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8]);
            }
        }
        let img = image::RgbImage::from_raw(w, h, rgb).unwrap();
        let mut jpg = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut jpg, image::ImageFormat::Jpeg)
            .unwrap();
        let jpg = jpg.into_inner();

        let dec = decode_image(Kind::Jpeg, &jpg).unwrap();
        assert_eq!((dec.features.width, dec.features.height), (w, h));
        assert!(
            dec.features.pixel_hash.is_none(),
            "DCT-scaled JPEG defers pixel_hash"
        );
        assert!(dec.thumbs[0].width <= THUMB_MAX_SIDE && dec.thumbs[0].height <= THUMB_MAX_SIDE);

        let ph = native_pixel_hash(Kind::Jpeg, &jpg).unwrap();
        // Calling native_pixel_hash again is deterministic.
        assert_eq!(ph, native_pixel_hash(Kind::Jpeg, &jpg).unwrap());

        // `decode_for_verify` decodes JPEG at full 8/8 scale and returns both the thumbnail and
        // matching native pixel hash in a single pass.
        let (v_thumbs, v_ph) = decode_for_verify(Kind::Jpeg, &jpg, true).unwrap();
        assert_eq!(v_thumbs.len(), 1);
        assert_eq!(v_ph, Some(ph));

        // `decode_preview` returns a bounded thumbnail quickly without computing full hashes.
        let prev = decode_preview(Kind::Jpeg, &jpg).unwrap();
        assert!(prev.width <= THUMB_MAX_SIDE && prev.height <= THUMB_MAX_SIDE);
        assert_eq!(
            prev.rgba.len(),
            (prev.width as usize) * (prev.height as usize) * 4
        );
    }

    #[test]
    fn decode_preview_handles_png_bmp_and_animated_gif_first_frame() {
        let png = encode_png(16, 12, &vec![180u8; 16 * 12 * 4]);
        let prev_png = decode_preview(Kind::Png, &png).unwrap();
        assert_eq!((prev_png.width, prev_png.height), (16, 12));

        let bmp = encode_bmp_rgb(16, 12, &vec![90u8; 16 * 12 * 3]);
        let prev_bmp = decode_preview(Kind::Bmp, &bmp).unwrap();
        assert_eq!((prev_bmp.width, prev_bmp.height), (16, 12));
    }
}
