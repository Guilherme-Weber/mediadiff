//! Stage 4 layered pair verification (v2 plan, step 10; Spike d `docs/spikes/04-corpus.md`).
//!
//! Turns Stage 3 candidate pairs (`SSCD >= 0.5 || best_hamming8(pHash) <= 48`) into precision-first
//! verdicts (`Green` duplicate, `Yellow` alert to review, or `Different`):
//! 1. Exact bytes & green-blocking attributes (frames, alpha, 16-bit, HDR, non-sRGB profile).
//! 2. Same native premultiplied RGBA pixels (including lazy on-demand `decode::native_pixel_hash`
//!    for large DCT-scaled JPEGs when dimensions and attributes match).
//! 3. Orientation selection from 8-orientation pHash + dHash (only orientations allowed by the
//!    aspect ratio within 3%; any non-identity rotation or mirror caps the pair at `Yellow`).
//! 4. Same-frame comparison (`|ln(ar_a / ar_b)| <= 0.02`): premultiplied Pillow-compatible box
//!    resampling to common size (one octave lower when sizes differ and `min >= 128`), `+-1 px`
//!    micro-alignment, Oklab error over black and over white when alpha is used, and full-coverage
//!    2D integral-image worst-cell error (`<= 0.0206`) and worst-cell signed bias (`<= 0.0028`).
//! 5. Native pixel branch under 64 px (`max <= 0.0032` and `mean <= 0.0428`; integer upscales of
//!    sprites box-reduce cleanly back to native pixels).
//! 6. Pure-Rust 2D radix-2 FFT normalized cross-correlation (16 scales at 160 px, `f64` integral
//!    images) + Oklab check on the matched region to explain cropped `Yellow` alerts. Crop
//!    registration never promotes a pair to `Green`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::decode::{self, RgbaImage};
use crate::features::{GreenBlock, ImageFeatures};
use crate::format::Kind;
use crate::knn::CandidatePair;
use crate::paths::path_key;
use crate::phash;
use crate::read::{self, Opener, ReadOptions};
use crate::scan::FsView;

/// Default worst-cell Oklab mean error threshold for `Green` (`Reencoded`, Spike d train fit).
pub const DEFAULT_GREEN_CELL_ERR: f32 = 0.0206;

/// Default worst-cell Oklab signed bias threshold for `Green` (`Reencoded`, Spike d unrounded
/// train fit: strictly below the tightest train non-green `s0072/hue_20` at `0.002783`).
pub const DEFAULT_GREEN_CELL_BIAS: f32 = 0.00276;

/// Shorter-side pixel threshold below which the native tiny-image branch applies.
pub const TINY_MAX_SIDE: u32 = 64;

/// Default maximum per-pixel Oklab error for `Green` on tiny (`< 64 px`) images.
pub const DEFAULT_TINY_GREEN_MAX: f32 = 0.0032;

/// Default mean per-pixel Oklab error for `Green` on tiny (`< 64 px`) images.
pub const DEFAULT_TINY_GREEN_MEAN: f32 = 0.0428;

/// Aspect ratio log tolerance when checking which dihedral orientations are geometrically valid.
const ORIENT_AR_LOG_TOL: f64 = 0.03;

/// Aspect ratio log tolerance for same-frame pixel comparison.
const FRAME_AR_LOG_TOL: f64 = 0.02;

/// Margin by which a non-identity orientation must beat orientation `0` on `pHash + dHash`.
const ORIENT_TIE_MARGIN: u32 = 8;

/// Worst-cell Oklab error threshold confirming a rotated/mirrored `Edited` alert.
pub const DEFAULT_YELLOW_ROTATED_CELL_ERR: f32 = 0.08;

/// Minimum SSCD letterbox cosine to classify a non-green pair as `Yellow` (Spike d train fit).
pub const DEFAULT_YELLOW_SSCD_MIN: f32 = 0.2102;

/// Maximum 8-orientation pHash Hamming distance for `Yellow` when SSCD embeddings are absent.
pub const DEFAULT_YELLOW_PHASH8_MAX: u32 = 48;

/// Minimum normalized cross-correlation score confirming a crop edit.
pub const DEFAULT_CROP_NCC_MIN: f32 = 0.90;

/// Maximum Oklab worst-cell error on the registered crop region confirming a crop edit.
pub const DEFAULT_CROP_CELL_ERR_MAX: f32 = 0.06;

/// Longest side of the grayscale reference image used for FFT/NCC crop search.
const CROP_SEARCH_MAX_SIDE: u32 = 160;

/// Default RAM budget for decoded thumbnails held during batched Stage 4 verification (512 MiB).
pub const DEFAULT_THUMB_BUDGET_BYTES: usize = 512 * 1024 * 1024;

/// Controls when FFT/NCC crop registration runs during verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CropMode {
    /// Never run crop registration during batch scan (default per Spike d conclusion 8:
    /// crops still land in `Yellow` via SSCD/pHash8; Stage 5 UI runs `register_crop` lazily).
    #[default]
    Off,
    /// Run crop registration on non-green, non-tiny pairs whose aspect ratios differ or whose
    /// same-frame error is large, when SSCD/pHash8 indicates visual relatedness.
    Auto,
    /// Run crop registration on every non-green, non-tiny pair (matches Spike d evaluation).
    Always,
}

impl CropMode {
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => Some(Self::Off),
            "auto" => Some(Self::Auto),
            "always" | "all" => Some(Self::Always),
            _ => None,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Always => "always",
        }
    }
}

/// Configuration for Stage 4 layered verification.
#[derive(Debug, Clone, Copy)]
pub struct VerifyOptions {
    pub green_cell_err_max: f32,
    pub green_cell_bias_max: f32,
    pub tiny_max_side: u32,
    pub tiny_green_max: f32,
    pub tiny_green_mean: f32,
    pub yellow_rotated_cell_err_max: f32,
    pub yellow_sscd_min: f32,
    pub yellow_phash8_max: u32,
    pub crop_ncc_min: f32,
    pub crop_cell_err_max: f32,
    pub crop_mode: CropMode,
    /// Compute `decode::native_pixel_hash` on demand when two candidates have identical dimensions,
    /// green-compatible attributes, `orient == 0`, and at least one lacks a cached `pixel_hash`.
    pub check_native_pixels: bool,
    /// Maximum estimated decoded-thumbnail RAM held in a single verification batch.
    pub thumb_budget_bytes: usize,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            green_cell_err_max: DEFAULT_GREEN_CELL_ERR,
            green_cell_bias_max: DEFAULT_GREEN_CELL_BIAS,
            tiny_max_side: TINY_MAX_SIDE,
            tiny_green_max: DEFAULT_TINY_GREEN_MAX,
            tiny_green_mean: DEFAULT_TINY_GREEN_MEAN,
            yellow_rotated_cell_err_max: DEFAULT_YELLOW_ROTATED_CELL_ERR,
            yellow_sscd_min: DEFAULT_YELLOW_SSCD_MIN,
            yellow_phash8_max: DEFAULT_YELLOW_PHASH8_MAX,
            crop_ncc_min: DEFAULT_CROP_NCC_MIN,
            crop_cell_err_max: DEFAULT_CROP_CELL_ERR_MAX,
            crop_mode: CropMode::Auto,
            check_native_pixels: true,
            thumb_budget_bytes: DEFAULT_THUMB_BUDGET_BYTES,
        }
    }
}

/// High-level user-facing certainty tier (v2 plan).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Certainty {
    /// Confirmed duplicate (safe for bulk actions).
    Green,
    /// Alert to review (edited or visually similar; never enters bulk green actions).
    Yellow,
    /// Unrelated images (discarded).
    Different,
}

impl Certainty {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Green => "green",
            Self::Yellow => "yellow",
            Self::Different => "different",
        }
    }
}

/// Fine-grained visual relationship class (v2 plan, step 10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PairClass {
    Exact,
    SamePixels,
    Reencoded,
    Edited,
    Similar,
    Different,
}

impl PairClass {
    #[must_use]
    pub const fn certainty(self) -> Certainty {
        match self {
            Self::Exact | Self::SamePixels | Self::Reencoded => Certainty::Green,
            Self::Edited | Self::Similar => Certainty::Yellow,
            Self::Different => Certainty::Different,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::SamePixels => "same_pixels",
            Self::Reencoded => "reencoded",
            Self::Edited => "edited",
            Self::Similar => "similar",
            Self::Different => "different",
        }
    }
}

/// Oklab pixel comparison metrics at the optimal micro-alignment shift.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameMetrics {
    pub mean: f32,
    pub p99: f32,
    pub max: f32,
    pub cell_err: f32,
    pub cell_bias: f32,
    pub glob_bias: f32,
    pub shift: (i8, i8),
}

/// Result of FFT/NCC crop registration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CropMatch {
    /// Peak normalized cross-correlation (`-1.0..=1.0`).
    pub ncc: f32,
    /// Fraction of the larger image area covered by the matched region (`0.0..=1.0`).
    pub cover: f32,
    /// Worst-cell Oklab mean error between the cropped region and the smaller image.
    pub cell_err: f32,
    /// Worst-cell Oklab signed bias between the cropped region and the smaller image.
    pub cell_bias: f32,
    /// True if image A was the larger container image; false if image B was larger.
    pub a_is_larger: bool,
    /// Bounding box `(x0, y0, x1, y1)` on the larger image's 512 px thumbnail.
    pub bbox: (u32, u32, u32, u32),
}

/// Verified classification and diagnostic evidence for one candidate pair.
#[derive(Debug, Clone, PartialEq)]
pub struct PairVerdict {
    pub hash_a: [u8; 32],
    pub hash_b: [u8; 32],
    pub rep_a: Arc<Path>,
    pub rep_b: Arc<Path>,
    pub class: PairClass,
    pub certainty: Certainty,
    pub blocking_attrs: Vec<GreenBlock>,
    /// Dihedral orientation `0..8` of B relative to A (`0` = identity).
    pub orient: u8,
    /// `|ln(ar_a / ar_b_oriented)|`.
    pub ar_log: f32,
    pub tiny: bool,
    pub sscd_cosine: Option<f32>,
    pub sscd_csls: Option<f32>,
    pub phash_best8: u32,
    pub frame: Option<FrameMetrics>,
    pub crop: Option<CropMatch>,
    pub reasons: Vec<String>,
}

/// Descriptor of one content representative for batched verification.
#[derive(Debug, Clone)]
pub struct VerifyRep<'a> {
    pub path: &'a Path,
    pub kind: Kind,
    pub features: &'a ImageFeatures,
}

/// Summary statistics of Stage 4 verification.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct VerifyStats {
    pub candidates_in: u64,
    pub thumbs_decoded: u64,
    pub native_hashes_computed: u64,
    pub green_same_pixels: u64,
    pub green_reencoded: u64,
    pub yellow_edited: u64,
    pub yellow_similar: u64,
    pub different: u64,
    pub elapsed: Duration,
}

/// Output of [`verify_candidates`].
#[derive(Debug, Default)]
pub struct VerifyOutcome {
    pub verdicts: Vec<PairVerdict>,
    pub stats: VerifyStats,
    pub cancelled: bool,
}

// ---- Dihedral orientation & orientation selection ------------------------------------------

/// Selects the best dihedral orientation `o` (`0..8`) of `b` relative to `a` using their
/// 8-orientation 256-bit pHash and dHash, restricted to orientations geometrically consistent
/// with the native aspect ratios (`|ln(ra / rb)| <= 0.03` or `|ln(ra * rb)| <= 0.03`).
///
/// Matches `scripts/corpus-eval.py::pair_signals`.
/// Returns `(orient, best_phash8, best_dhash8)`.
#[must_use]
pub fn choose_orientation(a: &ImageFeatures, b: &ImageFeatures) -> (u8, u32, u32) {
    let mut ph = [0u32; 8];
    let mut dh = [0u32; 8];
    let mut min_ph = u32::MAX;
    let mut min_dh = u32::MAX;
    for o in 0..8 {
        ph[o] = phash::hamming(&a.phash8[0], &b.phash8[o]);
        dh[o] = phash::hamming(&a.dhash8[0], &b.dhash8[o]);
        min_ph = min_ph.min(ph[o]);
        min_dh = min_dh.min(dh[o]);
    }
    let ra = f64::from(a.width.max(1)) / f64::from(a.height.max(1));
    let rb = f64::from(b.width.max(1)) / f64::from(b.height.max(1));
    let same = (ra / rb).ln().abs() <= ORIENT_AR_LOG_TOL;
    let swapped = (ra * rb).ln().abs() <= ORIENT_AR_LOG_TOL;

    let mut best_o = 0usize;
    let mut best_sum = u32::MAX;
    let mut any_allowed = false;
    for o in 0..8 {
        let ok = if o % 2 == 0 { same } else { swapped };
        if !ok {
            continue;
        }
        any_allowed = true;
        let sum = ph[o] + dh[o];
        if sum < best_sum {
            best_sum = sum;
            best_o = o;
        }
    }
    if !any_allowed {
        best_o = 0;
        best_sum = ph[0] + dh[0];
    }
    // Prefer identity unless another orientation is clearly better by > ORIENT_TIE_MARGIN bits.
    if same && best_sum.saturating_add(ORIENT_TIE_MARGIN) >= ph[0] + dh[0] {
        best_o = 0;
    }
    (best_o as u8, min_ph, min_dh)
}

/// Applies dihedral orientation `o` (`0..8`) to an RGBA8 image, matching `src/phash.rs` and
/// `scripts/corpus-eval.py::orientations` (`0..4` = 0/90/180/270° CCW; `4..8` = fliplr then CCW).
#[must_use]
pub fn orient_rgba(img: &RgbaImage, orient: u8) -> RgbaImage {
    let o = orient & 7;
    let (w, h) = (img.width as usize, img.height as usize);
    let expected = w.saturating_mul(h).saturating_mul(4);
    if o == 0 || w == 0 || h == 0 || img.rgba.len() < expected {
        return img.clone();
    }
    let (ow, oh) = if o % 2 == 1 { (h, w) } else { (w, h) };
    let mut out = vec![0u8; ow * oh * 4];
    for r in 0..oh {
        for c in 0..ow {
            let (sr, sc) = match o {
                1 => (c, w - 1 - r),
                2 => (h - 1 - r, w - 1 - c),
                3 => (h - 1 - c, r),
                4 => (r, w - 1 - c),
                5 => (c, r),
                6 => (h - 1 - r, c),
                _ => (h - 1 - c, w - 1 - r),
            };
            let s = (sr * w + sc) * 4;
            let d = (r * ow + c) * 4;
            out[d..d + 4].copy_from_slice(&img.rgba[s..s + 4]);
        }
    }
    RgbaImage {
        width: ow as u32,
        height: oh as u32,
        rgba: out,
    }
}

/// Human-readable short description of dihedral orientation `1..8`.
#[must_use]
pub const fn orient_label(orient: u8) -> &'static str {
    match orient & 7 {
        0 => "normal",
        1 => "rotated 90° CCW",
        2 => "rotated 180°",
        3 => "rotated 90° CW",
        4 => "mirrored horizontally",
        5 => "transposed",
        6 => "mirrored vertically",
        _ => "transversed",
    }
}

/// Aspect ratio log difference `|ln(ar_a / ar_b_oriented)|` from native dimensions.
#[must_use]
pub fn aspect_log_diff(wa: u32, ha: u32, wb: u32, hb: u32, orient: u8) -> f64 {
    let (obw, obh) = if orient % 2 == 1 { (hb, wb) } else { (wb, hb) };
    let ra = f64::from(wa.max(1)) / f64::from(ha.max(1));
    let rb = f64::from(obw.max(1)) / f64::from(obh.max(1));
    (ra / rb).ln().abs()
}

// ---- Premultiplied Pillow-compatible box resampling & Oklab --------------------------------

struct BoxTap {
    start: usize,
    weights: Vec<f32>,
}

fn box_weights(src_len: usize, dst_len: usize) -> Vec<BoxTap> {
    let scale = src_len as f64 / dst_len as f64;
    let support = (scale * 0.5).max(0.5);
    let mut out = Vec::with_capacity(dst_len);
    for i in 0..dst_len {
        let center = (i as f64 + 0.5) * scale;
        let left = (center - support).max(0.0);
        let right = (center + support).min(src_len as f64);
        let start = (left.floor() as usize).min(src_len - 1);
        let end = ((right.ceil() as usize).max(start + 1)).min(src_len);
        let mut weights = Vec::with_capacity(end - start);
        let mut sum = 0.0f64;
        for j in start..end {
            let a = (j as f64).max(left);
            let b = ((j + 1) as f64).min(right);
            let w = (b - a).max(0.0);
            weights.push(w as f32);
            sum += w;
        }
        if sum > 0.0 {
            let inv = (1.0 / sum) as f32;
            for w in &mut weights {
                *w *= inv;
            }
        } else {
            weights.clear();
            weights.push(1.0);
        }
        out.push(BoxTap { start, weights });
    }
    out
}

/// Separable box-filter resize of an RGBA8 image matching Pillow's `Image.BOX` (with alpha
/// premultiplication when `alpha` is true so transparent RGB values never bleed).
#[must_use]
pub fn box_resize_rgba(img: &RgbaImage, dst_w: u32, dst_h: u32, alpha: bool) -> RgbaImage {
    let sw = img.width as usize;
    let sh = img.height as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let expected = sw.saturating_mul(sh).saturating_mul(4);
    if sw == 0 || sh == 0 || (sw == dw && sh == dh) || img.rgba.len() < expected {
        return img.clone();
    }
    let horiz = box_weights(sw, dw);
    let vert = box_weights(sh, dh);

    // Convert source to f32 (premultiplied when alpha is present).
    let mut src_f = vec![[0.0f32; 4]; sw * sh];
    if alpha {
        for (dst, px) in src_f.iter_mut().zip(img.rgba.as_chunks::<4>().0) {
            let a = f32::from(px[3]);
            let af = a / 255.0;
            *dst = [
                f32::from(px[0]) * af,
                f32::from(px[1]) * af,
                f32::from(px[2]) * af,
                a,
            ];
        }
    } else {
        for (dst, px) in src_f.iter_mut().zip(img.rgba.as_chunks::<4>().0) {
            *dst = [f32::from(px[0]), f32::from(px[1]), f32::from(px[2]), 255.0];
        }
    }

    let mut tmp = vec![[0.0f32; 4]; sh * dw];
    for y in 0..sh {
        let srow = &src_f[y * sw..(y + 1) * sw];
        let drow = &mut tmp[y * dw..(y + 1) * dw];
        for (dx, tap) in horiz.iter().enumerate() {
            let mut acc = [0.0f32; 4];
            for (k, &wt) in tap.weights.iter().enumerate() {
                let p = srow[tap.start + k];
                acc[0] += p[0] * wt;
                acc[1] += p[1] * wt;
                acc[2] += p[2] * wt;
                acc[3] += p[3] * wt;
            }
            drow[dx] = acc;
        }
    }

    let mut out = vec![0u8; dw * dh * 4];
    for (dy, tap) in vert.iter().enumerate() {
        let out_row = &mut out[dy * dw * 4..(dy + 1) * dw * 4];
        for dx in 0..dw {
            let mut acc = [0.0f32; 4];
            for (k, &wt) in tap.weights.iter().enumerate() {
                let p = tmp[(tap.start + k) * dw + dx];
                acc[0] += p[0] * wt;
                acc[1] += p[1] * wt;
                acc[2] += p[2] * wt;
                acc[3] += p[3] * wt;
            }
            let off = dx * 4;
            if alpha {
                let a = acc[3].clamp(0.0, 255.0);
                if a > 0.5 {
                    let inv_a = 255.0 / a;
                    out_row[off] = (acc[0] * inv_a).round().clamp(0.0, 255.0) as u8;
                    out_row[off + 1] = (acc[1] * inv_a).round().clamp(0.0, 255.0) as u8;
                    out_row[off + 2] = (acc[2] * inv_a).round().clamp(0.0, 255.0) as u8;
                    out_row[off + 3] = a.round() as u8;
                } else {
                    out_row[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
            } else {
                out_row[off] = acc[0].round().clamp(0.0, 255.0) as u8;
                out_row[off + 1] = acc[1].round().clamp(0.0, 255.0) as u8;
                out_row[off + 2] = acc[2].round().clamp(0.0, 255.0) as u8;
                out_row[off + 3] = 255;
            }
        }
    }
    RgbaImage {
        width: dw as u32,
        height: dh as u32,
        rgba: out,
    }
}

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0f32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let c = i as f64 / 255.0;
            let lin = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            *slot = lin as f32;
        }
        table
    })
}

#[inline]
fn srgb_to_linear_f32(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_rgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// Converts an RGBA8 image into Oklab layer(s): 1 layer when `alpha` is false, or 2 layers
/// (composited over black and over white) when `alpha` is true.
fn lab_layers(img: &RgbaImage, alpha: bool) -> Vec<Vec<[f32; 3]>> {
    let n = (img.width as usize).saturating_mul(img.height as usize);
    let lut = srgb_lut();
    if !alpha {
        let mut layer = vec![[0.0f32; 3]; n];
        for (dst, px) in layer.iter_mut().zip(img.rgba.as_chunks::<4>().0) {
            *dst = linear_rgb_to_oklab(
                lut[px[0] as usize],
                lut[px[1] as usize],
                lut[px[2] as usize],
            );
        }
        return vec![layer];
    }
    let mut on_black = vec![[0.0f32; 3]; n];
    let mut on_white = vec![[1.0f32, 0.0, 0.0]; n];
    for ((dst_b, dst_w), px) in on_black
        .iter_mut()
        .zip(&mut on_white)
        .zip(img.rgba.as_chunks::<4>().0)
    {
        if px[3] == 255 {
            let lab = linear_rgb_to_oklab(
                lut[px[0] as usize],
                lut[px[1] as usize],
                lut[px[2] as usize],
            );
            *dst_b = lab;
            *dst_w = lab;
        } else if px[3] == 0 {
            *dst_b = [0.0, 0.0, 0.0];
            *dst_w = [1.0, 0.0, 0.0];
        } else {
            let a = f32::from(px[3]) / 255.0;
            let inv_255 = 1.0 / 255.0;
            let r = f32::from(px[0]) * inv_255;
            let g = f32::from(px[1]) * inv_255;
            let b = f32::from(px[2]) * inv_255;
            let rb = srgb_to_linear_f32(r * a);
            let gb = srgb_to_linear_f32(g * a);
            let bb = srgb_to_linear_f32(b * a);
            *dst_b = linear_rgb_to_oklab(rb, gb, bb);

            let bg = 1.0 - a;
            let rw = srgb_to_linear_f32(r * a + bg);
            let gw = srgb_to_linear_f32(g * a + bg);
            let bw = srgb_to_linear_f32(b * a + bg);
            *dst_w = linear_rgb_to_oklab(rw, gw, bw);
        }
    }
    vec![on_black, on_white]
}

// ---- Integral-image worst-cell statistics & same-frame Oklab comparison --------------------

/// Cell start coordinates covering `0..n` with the final cell flush against the edge so border
/// edits are never dropped (Spike d finding 3).
fn cell_starts(n: usize, cell: usize) -> Vec<usize> {
    if n <= cell {
        return vec![0];
    }
    let mut starts: Vec<usize> = (0..=n - cell).step_by(cell).collect();
    if starts.last().copied() != Some(n - cell) {
        starts.push(n - cell);
    }
    starts
}

/// Computes `(worst_cell_err, worst_cell_bias, global_bias)` over a `(bh x bw)` diff/error grid
/// using `f64` 2D prefix sums (integral images).
fn cell_stats(
    diff: &[[f32; 3]],
    err: &[f32],
    bw: usize,
    bh: usize,
    cell: usize,
) -> (f32, f32, f32) {
    if bw == 0 || bh == 0 {
        return (0.0, 0.0, 0.0);
    }
    let cw = cell.min(bw).max(1);
    let ch = cell.min(bh).max(1);
    let stride = bw + 1;
    let total = (bh + 1) * stride;
    let mut se = vec![0.0f64; total];
    let mut sd0 = vec![0.0f64; total];
    let mut sd1 = vec![0.0f64; total];
    let mut sd2 = vec![0.0f64; total];

    for y in 0..bh {
        let row_src = y * bw;
        let row_prev = y * stride;
        let row_cur = (y + 1) * stride;
        let mut re = 0.0f64;
        let mut r0 = 0.0f64;
        let mut r1 = 0.0f64;
        let mut r2 = 0.0f64;
        for x in 0..bw {
            let i = row_src + x;
            re += f64::from(err[i]);
            r0 += f64::from(diff[i][0]);
            r1 += f64::from(diff[i][1]);
            r2 += f64::from(diff[i][2]);
            let dst = row_cur + x + 1;
            let above = row_prev + x + 1;
            se[dst] = se[above] + re;
            sd0[dst] = sd0[above] + r0;
            sd1[dst] = sd1[above] + r1;
            sd2[dst] = sd2[above] + r2;
        }
    }

    let n_all = (bw * bh) as f64;
    let last = bh * stride + bw;
    let g0 = sd0[last] / n_all;
    let g1 = sd1[last] / n_all;
    let g2 = sd2[last] / n_all;
    let glob_bias = (g0 * g0 + g1 * g1 + g2 * g2).sqrt() as f32;

    let ys = cell_starts(bh, ch);
    let xs = cell_starts(bw, cw);
    let inv_area = 1.0 / (cw * ch) as f64;
    let mut max_err = 0.0f64;
    let mut max_bias_sq = 0.0f64;
    for &y0 in &ys {
        let r0 = y0 * stride;
        let r1 = (y0 + ch) * stride;
        for &x0 in &xs {
            let x1 = x0 + cw;
            let e = (se[r1 + x1] - se[r0 + x1] - se[r1 + x0] + se[r0 + x0]) * inv_area;
            if e > max_err {
                max_err = e;
            }
            let d0 = (sd0[r1 + x1] - sd0[r0 + x1] - sd0[r1 + x0] + sd0[r0 + x0]) * inv_area;
            let d1 = (sd1[r1 + x1] - sd1[r0 + x1] - sd1[r1 + x0] + sd1[r0 + x0]) * inv_area;
            let d2 = (sd2[r1 + x1] - sd2[r0 + x1] - sd2[r1 + x0] + sd2[r0 + x0]) * inv_area;
            let bsq = d0 * d0 + d1 * d1 + d2 * d2;
            if bsq > max_bias_sq {
                max_bias_sq = bsq;
            }
        }
    }
    (max_err as f32, max_bias_sq.sqrt() as f32, glob_bias)
}

/// Linear-interpolated percentile (matches `numpy.percentile(..., q)`).
fn percentile(vals: &[f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut buf = vals.to_vec();
    let idx_f = (q / 100.0) * (buf.len() - 1) as f64;
    let lo = idx_f.floor() as usize;
    let hi = (lo + 1).min(buf.len() - 1);
    let frac = (idx_f - lo as f64) as f32;
    buf.select_nth_unstable_by(lo, f32::total_cmp);
    let v_lo = buf[lo];
    if hi == lo {
        return v_lo;
    }
    let v_hi = buf[hi..].iter().copied().fold(f32::INFINITY, f32::min);
    v_lo + (v_hi - v_lo) * frac
}

/// Resamples two thumbnails to a common size, micro-aligns by `+-1 px`, and computes Oklab
/// worst-cell error, worst-cell signed bias, and global error metrics (matching
/// `scripts/corpus-eval.py::compare_frame`).
#[must_use]
pub fn compare_frame(a: &RgbaImage, b: &RgbaImage, alpha: bool, tiny: bool) -> FrameMetrics {
    let (wa, ha) = (a.width.max(1), a.height.max(1));
    let (wb, hb) = (b.width.max(1), b.height.max(1));
    let mut w = wa.min(wb);
    let mut h = ha.min(hb);
    if !tiny && (wa, ha) != (wb, hb) && w.min(h) >= 128 {
        // Different sizes: compare one octave below the smaller thumbnail so resampler ringing
        // fades while real visual edits still stand out.
        w /= 2;
        h /= 2;
    }
    let ra = box_resize_rgba(a, w, h, alpha);
    let rb = box_resize_rgba(b, w, h, alpha);
    let la = lab_layers(&ra, alpha);
    let lb = lab_layers(&rb, alpha);

    let wu = w as usize;
    let hu = h as usize;
    let cell = if tiny { 4 } else { (wu.min(hu) / 16).max(4) };
    let thin = tiny || wu.min(hu) <= 8;
    let m: usize = if thin { 0 } else { 2 };
    let bw = wu.saturating_sub(2 * m).max(1);
    let bh = hu.saturating_sub(2 * m).max(1);

    let shifts: &[(isize, isize)] = if thin {
        &[(0, 0)]
    } else {
        &[
            (-1, -1),
            (0, -1),
            (1, -1),
            (-1, 0),
            (0, 0),
            (1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
        ]
    };

    // Pass 1: find the micro-alignment shift minimizing combined mean Oklab error.
    let mut best_mean = f64::INFINITY;
    let mut best_shift = (0isize, 0isize);
    for &(dx, dy) in shifts {
        let mut sum_err = 0.0f64;
        for y in 0..bh {
            let ay = m + y;
            let by = (ay as isize + dy) as usize;
            let a_row = ay * wu + m;
            let b_row = by * wu + (m as isize + dx) as usize;
            for x in 0..bw {
                let mut e_max = 0.0f32;
                for (xa, yb) in la.iter().zip(&lb) {
                    let pa = xa[a_row + x];
                    let pb = yb[b_row + x];
                    let d0 = pb[0] - pa[0];
                    let d1 = pb[1] - pa[1];
                    let d2 = pb[2] - pa[2];
                    let e = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
                    if e > e_max {
                        e_max = e;
                    }
                }
                sum_err += f64::from(e_max);
            }
        }
        let mean = sum_err / (bw * bh) as f64;
        if mean < best_mean {
            best_mean = mean;
            best_shift = (dx, dy);
        }
    }

    // Pass 2: compute per-layer worst-cell stats and combined max/p99 at the winning shift.
    let (dx, dy) = best_shift;
    let n = bw * bh;
    let mut combined_err = vec![0.0f32; n];
    let mut layer_diff = vec![[0.0f32; 3]; n];
    let mut layer_err = vec![0.0f32; n];
    let mut worst_cell_err = 0.0f32;
    let mut worst_cell_bias = 0.0f32;
    let mut worst_glob_bias = 0.0f32;

    for (xa, yb) in la.iter().zip(&lb) {
        for y in 0..bh {
            let ay = m + y;
            let by = (ay as isize + dy) as usize;
            let a_row = ay * wu + m;
            let b_row = by * wu + (m as isize + dx) as usize;
            let dst_row = y * bw;
            for x in 0..bw {
                let pa = xa[a_row + x];
                let pb = yb[b_row + x];
                let d0 = pb[0] - pa[0];
                let d1 = pb[1] - pa[1];
                let d2 = pb[2] - pa[2];
                let e = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
                let di = dst_row + x;
                layer_diff[di] = [d0, d1, d2];
                layer_err[di] = e;
                if e > combined_err[di] {
                    combined_err[di] = e;
                }
            }
        }
        let (ce, cb, gb) = cell_stats(&layer_diff, &layer_err, bw, bh, cell);
        worst_cell_err = worst_cell_err.max(ce);
        worst_cell_bias = worst_cell_bias.max(cb);
        worst_glob_bias = worst_glob_bias.max(gb);
    }

    let max_err = combined_err.iter().copied().fold(0.0f32, f32::max);
    let p99 = percentile(&combined_err, 99.0);
    FrameMetrics {
        mean: best_mean as f32,
        p99,
        max: max_err,
        cell_err: worst_cell_err,
        cell_bias: worst_cell_bias,
        glob_bias: worst_glob_bias,
        shift: (dx as i8, dy as i8),
    }
}

fn max_frame_metrics(a: FrameMetrics, b: FrameMetrics) -> FrameMetrics {
    FrameMetrics {
        mean: a.mean.max(b.mean),
        p99: a.p99.max(b.p99),
        max: a.max.max(b.max),
        cell_err: a.cell_err.max(b.cell_err),
        cell_bias: a.cell_bias.max(b.cell_bias),
        glob_bias: a.glob_bias.max(b.glob_bias),
        shift: a.shift,
    }
}

// ---- Pure-Rust 2D radix-2 FFT & normalized cross-correlation crop registration -------------

/// In-place 1D radix-2 Cooley-Tukey FFT (`len` must be a power of 2).
fn fft_1d(buf: &mut [[f64; 2]], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * std::f64::consts::PI / len as f64;
        let (w_sin, w_cos) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut ur, mut ui) = (1.0f64, 0.0f64);
            for k in 0..half {
                let a = buf[start + k];
                let b = buf[start + k + half];
                let tr = b[0] * ur - b[1] * ui;
                let ti = b[0] * ui + b[1] * ur;
                buf[start + k] = [a[0] + tr, a[1] + ti];
                buf[start + k + half] = [a[0] - tr, a[1] - ti];
                let next_ur = ur * w_cos - ui * w_sin;
                let next_ui = ur * w_sin + ui * w_cos;
                ur = next_ur;
                ui = next_ui;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for c in buf.iter_mut() {
            c[0] *= inv_n;
            c[1] *= inv_n;
        }
    }
}

/// In-place 2D FFT on a row-major `h x w` buffer (`h` and `w` powers of 2).
fn fft_2d(buf: &mut [[f64; 2]], w: usize, h: usize, inverse: bool) {
    for y in 0..h {
        fft_1d(&mut buf[y * w..(y + 1) * w], inverse);
    }
    let mut col = vec![[0.0f64; 2]; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = buf[y * w + x];
        }
        fft_1d(&mut col, inverse);
        for y in 0..h {
            buf[y * w + x] = col[y];
        }
    }
}

/// Multi-scale FFT normalized cross-correlation locating `small` inside `big` (`f32` luma).
/// Uses `f64` prefix sums to prevent catastrophic cancellation in sliding variance.
fn ncc_search(
    big: &[f32],
    bw: usize,
    bh: usize,
    small: &[f32],
    sw: usize,
    sh: usize,
) -> (f64, (usize, usize, usize, usize)) {
    let mut best = (-1.0f64, (0usize, 0usize, bw, bh));
    if bw < 8 || bh < 8 || sw == 0 || sh == 0 {
        return best;
    }
    let fw = bw.next_power_of_two();
    let fh = bh.next_power_of_two();

    // Forward 2D FFT of `big` padded with zeros to `(fh, fw)`.
    let mut f_big = vec![[0.0f64; 2]; fh * fw];
    for y in 0..bh {
        for x in 0..bw {
            f_big[y * fw + x][0] = f64::from(big[y * bw + x]);
        }
    }
    fft_2d(&mut f_big, fw, fh, false);

    // 2D `f64` prefix sums of `big` and `big^2` for exact sliding-window variance.
    let stride = bw + 1;
    let mut s1 = vec![0.0f64; (bh + 1) * stride];
    let mut s2 = vec![0.0f64; (bh + 1) * stride];
    for y in 0..bh {
        let mut r1 = 0.0f64;
        let mut r2 = 0.0f64;
        let prev = y * stride;
        let cur = (y + 1) * stride;
        for x in 0..bw {
            let v = f64::from(big[y * bw + x]);
            r1 += v;
            r2 += v * v;
            s1[cur + x + 1] = s1[prev + x + 1] + r1;
            s2[cur + x + 1] = s2[prev + x + 1] + r2;
        }
    }

    let wmax = (bw as f64).min(bh as f64 * sw as f64 / sh as f64);
    let mut pad = vec![[0.0f64; 2]; fh * fw];
    // 16 geometrically spaced scales from 0.45 to 1.0 (matches `np.geomspace(0.45, 1.0, 16)`).
    let ratio = (1.0f64 / 0.45f64).powf(1.0 / 15.0);
    let mut scale = 0.45f64;
    for step in 0..16 {
        let f = if step == 15 { 1.0 } else { scale };
        scale *= ratio;
        let tw = (wmax * f).round() as usize;
        let th = ((tw as f64 * sh as f64) / sw as f64).round() as usize;
        if th > bh || tw > bw || th < 8 || tw < 8 {
            continue;
        }
        let tpl = phash::box_resize(small, sw, sh, tw, th);
        let n = (tw * th) as f64;
        let mean = tpl.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let mut norm_sq = 0.0f64;
        pad.fill([0.0, 0.0]);
        for y in 0..th {
            for x in 0..tw {
                let d = f64::from(tpl[y * tw + x]) - mean;
                norm_sq += d * d;
                pad[y * fw + x][0] = d;
            }
        }
        let tn = norm_sq.sqrt();
        if tn < 1e-3 {
            continue;
        }

        fft_2d(&mut pad, fw, fh, false);
        // Cross-correlation in frequency domain: F(big) * conj(F(tpl)).
        for (p, fb) in pad.iter_mut().zip(&f_big) {
            let re = fb[0] * p[0] + fb[1] * p[1];
            let im = fb[1] * p[0] - fb[0] * p[1];
            *p = [re, im];
        }
        fft_2d(&mut pad, fw, fh, true);

        let max_y = bh - th;
        let max_x = bw - tw;
        for y in 0..=max_y {
            let r0 = y * stride;
            let r1 = (y + th) * stride;
            let p_row = y * fw;
            for x in 0..=max_x {
                let x1 = x + tw;
                let win = s1[r1 + x1] - s1[r0 + x1] - s1[r1 + x] + s1[r0 + x];
                let win2 = s2[r1 + x1] - s2[r0 + x1] - s2[r1 + x] + s2[r0 + x];
                let var = (win2 - win * win / n).max(1e-6);
                let ncc = pad[p_row + x][0] / (var.sqrt() * tn);
                if ncc > best.0 {
                    best = (ncc, (x, y, tw, th));
                }
            }
        }
    }
    best
}

/// Checks whether one image is a (possibly rescaled) crop of the other via multi-scale FFT NCC
/// at 160 px followed by Oklab `compare_frame` on the matched region.
///
/// `a_is_larger` comes from native pixel counts (`wa * ha >= wb * hb`), since 512 px thumbnails
/// can make a squarer crop appear larger than a wide source.
#[must_use]
pub fn register_crop(
    a: &RgbaImage,
    b: &RgbaImage,
    alpha: bool,
    a_is_larger: bool,
) -> Option<CropMatch> {
    let (big_img, small_img) = if a_is_larger { (a, b) } else { (b, a) };
    if big_img.width < 8 || big_img.height < 8 || small_img.width < 4 || small_img.height < 4 {
        return None;
    }
    let g_big_full = phash::rgba_to_luma_on_mid_gray(&big_img.rgba, big_img.width, big_img.height);
    let g_small =
        phash::rgba_to_luma_on_mid_gray(&small_img.rgba, small_img.width, small_img.height);
    let long = big_img.width.max(big_img.height);
    let f = f64::from(CROP_SEARCH_MAX_SIDE) / f64::from(long);
    let (bw, bh) = if f < 1.0 {
        (
            ((f64::from(big_img.width) * f).round() as usize).max(8),
            ((f64::from(big_img.height) * f).round() as usize).max(8),
        )
    } else {
        (big_img.width as usize, big_img.height as usize)
    };
    let g_big = phash::box_resize(
        &g_big_full,
        big_img.width as usize,
        big_img.height as usize,
        bw,
        bh,
    );
    let (ncc, (x, y, tw, th)) = ncc_search(
        &g_big,
        bw,
        bh,
        &g_small,
        small_img.width as usize,
        small_img.height as usize,
    );
    let sx = f64::from(big_img.width) / bw as f64;
    let sy = f64::from(big_img.height) / bh as f64;
    let x0 = ((x as f64 * sx).round() as u32).min(big_img.width);
    let y0 = ((y as f64 * sy).round() as u32).min(big_img.height);
    let x1 = (((x + tw) as f64 * sx).round() as u32).min(big_img.width);
    let y1 = (((y + th) as f64 * sy).round() as u32).min(big_img.height);
    let rw = x1.saturating_sub(x0);
    let rh = y1.saturating_sub(y0);
    let cover = (f64::from(rw) * f64::from(rh))
        / (f64::from(big_img.width) * f64::from(big_img.height)).max(1.0);
    if rw < 4 || rh < 4 {
        return Some(CropMatch {
            ncc: ncc as f32,
            cover: cover as f32,
            cell_err: 9.0,
            cell_bias: 9.0,
            a_is_larger,
            bbox: (x0, y0, x1, y1),
        });
    }
    let mut reg_rgba = Vec::with_capacity((rw * rh * 4) as usize);
    let big_stride = big_img.width as usize * 4;
    for row in y0..y1 {
        let start = row as usize * big_stride + x0 as usize * 4;
        let end = start + rw as usize * 4;
        reg_rgba.extend_from_slice(&big_img.rgba[start..end]);
    }
    let region = RgbaImage {
        width: rw,
        height: rh,
        rgba: reg_rgba,
    };
    let m = compare_frame(&region, small_img, alpha, false);
    Some(CropMatch {
        ncc: ncc as f32,
        cover: cover as f32,
        cell_err: m.cell_err,
        cell_bias: m.cell_bias,
        a_is_larger,
        bbox: (x0, y0, x1, y1),
    })
}

// ---- Layered pair verdict ------------------------------------------------------------------

/// Metadata describing a candidate pair entering [`verify_pair`].
#[derive(Debug, Clone)]
pub struct PairInput<'a> {
    pub hash_a: [u8; 32],
    pub hash_b: [u8; 32],
    pub rep_a: Arc<Path>,
    pub rep_b: Arc<Path>,
    pub feat_a: &'a ImageFeatures,
    pub feat_b: &'a ImageFeatures,
    pub thumbs_a: Option<&'a [RgbaImage]>,
    pub thumbs_b: Option<&'a [RgbaImage]>,
    pub sscd_cosine: Option<f32>,
    pub sscd_csls: Option<f32>,
    /// True if on-demand `decode::native_pixel_hash` confirmed identical native pixels.
    pub native_same_pixels: bool,
}

/// Evaluates one pair through the full layered verification stack.
#[must_use]
pub fn verify_pair(input: &PairInput<'_>, opts: &VerifyOptions) -> PairVerdict {
    let fa = input.feat_a;
    let fb = input.feat_b;
    let blocking = fa.attrs.blocking_diffs(&fb.attrs);
    let (orient, phash_best8, _) = choose_orientation(fa, fb);
    let ar_log = aspect_log_diff(fa.width, fa.height, fb.width, fb.height, orient) as f32;
    let tiny = fa.width.min(fa.height).min(fb.width).min(fb.height) < opts.tiny_max_side;

    let mut reasons = Vec::new();
    for b in &blocking {
        reasons.push(format!("blocking_attr:{}", b.label()));
    }

    // 1. Exact bytes.
    if input.hash_a == input.hash_b {
        reasons.push("exact_bytes".into());
        return PairVerdict {
            hash_a: input.hash_a,
            hash_b: input.hash_b,
            rep_a: Arc::clone(&input.rep_a),
            rep_b: Arc::clone(&input.rep_b),
            class: PairClass::Exact,
            certainty: Certainty::Green,
            blocking_attrs: blocking,
            orient: 0,
            ar_log: 0.0,
            tiny,
            sscd_cosine: input.sscd_cosine,
            sscd_csls: input.sscd_csls,
            phash_best8: 0,
            frame: None,
            crop: None,
            reasons,
        };
    }

    // 2. Native same pixels (only Green when no blocking attributes exist).
    let cached_same_px = matches!(
        (fa.pixel_hash, fb.pixel_hash),
        (Some(pa), Some(pb)) if pa == pb
    );
    let is_same_px = input.native_same_pixels || cached_same_px;
    if is_same_px && blocking.is_empty() {
        reasons.push("same_pixels".into());
        return PairVerdict {
            hash_a: input.hash_a,
            hash_b: input.hash_b,
            rep_a: Arc::clone(&input.rep_a),
            rep_b: Arc::clone(&input.rep_b),
            class: PairClass::SamePixels,
            certainty: Certainty::Green,
            blocking_attrs: blocking,
            orient: 0,
            ar_log,
            tiny,
            sscd_cosine: input.sscd_cosine,
            sscd_csls: input.sscd_csls,
            phash_best8,
            frame: None,
            crop: None,
            reasons,
        };
    }

    let alpha = fa.attrs.alpha_used || fb.attrs.alpha_used;

    // 3. Same-frame Oklab verification when thumbnails are present and aspect ratio matches.
    let mut frame_metrics: Option<FrameMetrics> = None;
    if f64::from(ar_log) <= FRAME_AR_LOG_TOL
        && let (Some(ta_list), Some(tb_list)) = (input.thumbs_a, input.thumbs_b)
        && let (Some(ta0), Some(tb0)) = (ta_list.first(), tb_list.first())
    {
        let tb0_rot = orient_rgba(tb0, orient);
        let mut m = compare_frame(ta0, &tb0_rot, alpha, tiny);
        if fa.attrs.frames > 1
            && fb.attrs.frames > 1
            && ta_list.len() == tb_list.len()
            && ta_list.len() > 1
        {
            for (xa, xb) in ta_list.iter().skip(1).zip(tb_list.iter().skip(1)) {
                let xb_rot = orient_rgba(xb, orient);
                let m2 = compare_frame(xa, &xb_rot, alpha, tiny);
                m = max_frame_metrics(m, m2);
            }
        }
        frame_metrics = Some(m);

        // Green decision: no blocking attributes, orientation 0, and within fitted Oklab bounds.
        if blocking.is_empty() && orient == 0 {
            let green_ok = if tiny {
                m.max <= opts.tiny_green_max && m.mean <= opts.tiny_green_mean
            } else {
                m.cell_err <= opts.green_cell_err_max && m.cell_bias <= opts.green_cell_bias_max
            };
            if green_ok {
                reasons.push(if tiny {
                    format!("reencoded_tiny(max={:.4},mean={:.4})", m.max, m.mean)
                } else {
                    format!(
                        "reencoded(cell_err={:.4},bias={:.4})",
                        m.cell_err, m.cell_bias
                    )
                });
                return PairVerdict {
                    hash_a: input.hash_a,
                    hash_b: input.hash_b,
                    rep_a: Arc::clone(&input.rep_a),
                    rep_b: Arc::clone(&input.rep_b),
                    class: PairClass::Reencoded,
                    certainty: Certainty::Green,
                    blocking_attrs: blocking,
                    orient,
                    ar_log,
                    tiny,
                    sscd_cosine: input.sscd_cosine,
                    sscd_csls: input.sscd_csls,
                    phash_best8,
                    frame: frame_metrics,
                    crop: None,
                    reasons,
                };
            }
        }
    }

    // 4. Optional lazy FFT/NCC crop registration (explains Yellow crops; never makes Green).
    let run_crop = match opts.crop_mode {
        CropMode::Off => false,
        CropMode::Always => !tiny,
        CropMode::Auto => {
            !tiny
                && (f64::from(ar_log) > FRAME_AR_LOG_TOL
                    || frame_metrics.is_some_and(|m| m.cell_err > opts.yellow_rotated_cell_err_max))
                && (input.sscd_cosine.is_some_and(|c| c >= 0.45)
                    || phash_best8 <= opts.yellow_phash8_max)
        }
    };
    let crop = if run_crop
        && let (Some(ta_list), Some(tb_list)) = (input.thumbs_a, input.thumbs_b)
        && let (Some(ta0), Some(tb0)) = (ta_list.first(), tb_list.first())
    {
        let tb0_rot = orient_rgba(tb0, orient);
        let a_is_larger = u64::from(fa.width) * u64::from(fa.height)
            >= u64::from(fb.width) * u64::from(fb.height);
        register_crop(ta0, &tb0_rot, alpha, a_is_larger)
    } else {
        None
    };

    // A true crop must cover strictly less than the full frame (< 96% area) so full-frame
    // re-encodes or color edits are not mislabeled as crops.
    let crop_confirmed = crop.is_some_and(|c| {
        c.ncc >= opts.crop_ncc_min && c.cell_err <= opts.crop_cell_err_max && c.cover < 0.96
    });
    let rot_confirmed = orient != 0
        && frame_metrics.is_some_and(|m| m.cell_err <= opts.yellow_rotated_cell_err_max);
    let sim_yellow = is_same_px
        || match input.sscd_cosine {
            Some(cos) => cos >= opts.yellow_sscd_min,
            None => phash_best8 <= opts.yellow_phash8_max,
        };

    if crop_confirmed {
        if let Some(c) = crop {
            reasons.push(format!(
                "crop(ncc={:.3},cover={:.2},cell_err={:.4})",
                c.ncc, c.cover, c.cell_err
            ));
        }
        return PairVerdict {
            hash_a: input.hash_a,
            hash_b: input.hash_b,
            rep_a: Arc::clone(&input.rep_a),
            rep_b: Arc::clone(&input.rep_b),
            class: PairClass::Edited,
            certainty: Certainty::Yellow,
            blocking_attrs: blocking,
            orient,
            ar_log,
            tiny,
            sscd_cosine: input.sscd_cosine,
            sscd_csls: input.sscd_csls,
            phash_best8,
            frame: frame_metrics,
            crop,
            reasons,
        };
    }

    if rot_confirmed {
        reasons.push(format!("orientation:{}", orient_label(orient)));
        return PairVerdict {
            hash_a: input.hash_a,
            hash_b: input.hash_b,
            rep_a: Arc::clone(&input.rep_a),
            rep_b: Arc::clone(&input.rep_b),
            class: PairClass::Edited,
            certainty: Certainty::Yellow,
            blocking_attrs: blocking,
            orient,
            ar_log,
            tiny,
            sscd_cosine: input.sscd_cosine,
            sscd_csls: input.sscd_csls,
            phash_best8,
            frame: frame_metrics,
            crop,
            reasons,
        };
    }

    if sim_yellow {
        let same_frame_edit = !blocking.is_empty()
            || is_same_px
            || orient != 0
            || frame_metrics.is_some_and(|m| m.mean <= 0.10 && m.cell_err <= 0.30);
        let class = if same_frame_edit {
            if let Some(m) = frame_metrics {
                reasons.push(format!(
                    "visual_diff(cell_err={:.4},bias={:.4})",
                    m.cell_err, m.cell_bias
                ));
            } else if orient != 0 {
                reasons.push(format!("orientation:{}", orient_label(orient)));
            } else if let Some(cos) = input.sscd_cosine {
                reasons.push(format!("sscd={cos:.3}"));
            }
            PairClass::Edited
        } else {
            if let Some(cos) = input.sscd_cosine {
                reasons.push(format!("similar(sscd={cos:.3})"));
            } else {
                reasons.push(format!("similar(phash8={phash_best8})"));
            }
            PairClass::Similar
        };
        return PairVerdict {
            hash_a: input.hash_a,
            hash_b: input.hash_b,
            rep_a: Arc::clone(&input.rep_a),
            rep_b: Arc::clone(&input.rep_b),
            class,
            certainty: Certainty::Yellow,
            blocking_attrs: blocking,
            orient,
            ar_log,
            tiny,
            sscd_cosine: input.sscd_cosine,
            sscd_csls: input.sscd_csls,
            phash_best8,
            frame: frame_metrics,
            crop,
            reasons,
        };
    }

    PairVerdict {
        hash_a: input.hash_a,
        hash_b: input.hash_b,
        rep_a: Arc::clone(&input.rep_a),
        rep_b: Arc::clone(&input.rep_b),
        class: PairClass::Different,
        certainty: Certainty::Different,
        blocking_attrs: blocking,
        orient,
        ar_log,
        tiny,
        sscd_cosine: input.sscd_cosine,
        sscd_csls: input.sscd_csls,
        phash_best8,
        frame: frame_metrics,
        crop,
        reasons,
    }
}

// ---- Batched disk-friendly verification driver ---------------------------------------------

fn estimate_thumb_bytes(f: &ImageFeatures) -> usize {
    let (tw, th) = decode::fit_max_side(f.width, f.height, decode::THUMB_MAX_SIDE);
    let frames = if f.attrs.frames > 2 {
        3usize
    } else if f.attrs.frames == 2 {
        2usize
    } else {
        1usize
    };
    (tw as usize)
        .saturating_mul(th as usize)
        .saturating_mul(4)
        .saturating_mul(frames)
        .max(4096)
}

/// Execution context for [`verify_candidates`].
pub struct VerifyContext<'a> {
    pub opts: &'a VerifyOptions,
    pub read_opts: &'a ReadOptions,
    pub decode_threads: usize,
    pub cancel: &'a AtomicBool,
    pub progress: Option<&'a AtomicU64>,
}

/// Runs Stage 4 layered verification across all Stage 3 `candidates`, reading and decoding
/// thumbnails in memory-bounded, listing-ordered batches through `fs` (works identically with
/// `RealFs` and `MemFs`) and computing on-demand `decode::native_pixel_hash` from the same read
/// buffer whenever needed.
pub fn verify_candidates<F: FsView + Opener>(
    fs: &F,
    candidates: &[CandidatePair],
    reps: &HashMap<[u8; 32], VerifyRep<'_>>,
    ctx: &VerifyContext<'_>,
) -> VerifyOutcome {
    let opts = ctx.opts;
    let read_opts = ctx.read_opts;
    let decode_threads = ctx.decode_threads;
    let cancel = ctx.cancel;
    let progress_counter = ctx.progress;
    let t0 = Instant::now();
    let mut outcome = VerifyOutcome::default();
    outcome.stats.candidates_in = candidates.len() as u64;
    if candidates.is_empty() {
        outcome.stats.elapsed = t0.elapsed();
        return outcome;
    }

    // 1. Pre-screen every candidate with cheap header/hash signals to decide whether thumbnails
    //    or on-demand `native_pixel_hash` are needed.
    let mut fast_verdicts: Vec<PairVerdict> = Vec::new();
    let mut thumb_indices: Vec<usize> = Vec::new();
    let mut need_native_hash: HashSet<[u8; 32]> = HashSet::new();

    for (ci, cand) in candidates.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            outcome.cancelled = true;
            outcome.stats.elapsed = t0.elapsed();
            return outcome;
        }
        let (Some(ra), Some(rb)) = (reps.get(&cand.hash_a), reps.get(&cand.hash_b)) else {
            continue;
        };
        let fa = ra.features;
        let fb = rb.features;
        let blocking = fa.attrs.blocking_diffs(&fb.attrs);
        let (orient, phash_best8, _) = choose_orientation(fa, fb);
        let ar_log = aspect_log_diff(fa.width, fa.height, fb.width, fb.height, orient);
        let tiny = fa.width.min(fa.height).min(fb.width).min(fb.height) < opts.tiny_max_side;

        // Check if on-demand native pixel hash can resolve a scaled decode (e.g. large JPEG).
        if opts.check_native_pixels
            && blocking.is_empty()
            && orient == 0
            && fa.width == fb.width
            && fa.height == fb.height
            && (fa.pixel_hash.is_none() || fb.pixel_hash.is_none())
        {
            if fa.pixel_hash.is_none() {
                need_native_hash.insert(cand.hash_a);
            }
            if fb.pixel_hash.is_none() {
                need_native_hash.insert(cand.hash_b);
            }
        }

        let same_frame = ar_log <= FRAME_AR_LOG_TOL;
        let wants_crop = match opts.crop_mode {
            CropMode::Off => false,
            CropMode::Always => !tiny,
            CropMode::Auto => {
                !tiny
                    && (!same_frame || blocking.is_empty())
                    && (cand.sscd_cosine.is_some_and(|c| c >= 0.45)
                        || phash_best8 <= opts.yellow_phash8_max)
            }
        };
        // Fast path: when blocking attributes forbid green and neither same-frame comparison nor
        // crop registration applies, classify immediately without decoding thumbnails.
        let needs_thumb = if !blocking.is_empty() && !wants_crop {
            false
        } else {
            same_frame || wants_crop
        };

        if needs_thumb {
            thumb_indices.push(ci);
        } else {
            let v = verify_pair(
                &PairInput {
                    hash_a: cand.hash_a,
                    hash_b: cand.hash_b,
                    rep_a: Arc::clone(&cand.rep_a),
                    rep_b: Arc::clone(&cand.rep_b),
                    feat_a: fa,
                    feat_b: fb,
                    thumbs_a: None,
                    thumbs_b: None,
                    sscd_cosine: cand.sscd_cosine,
                    sscd_csls: cand.sscd_csls,
                    native_same_pixels: false,
                },
                opts,
            );
            fast_verdicts.push(v);
            if let Some(p) = progress_counter {
                p.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    // Order thumbnail-requiring pairs by connected component so clusters of related images land in
    // the same memory-bounded batch (drastically reducing redundant thumbnail decodes across batches).
    cluster_pairs_by_component(&mut thumb_indices, candidates);

    // 2. Partition `thumb_indices` into memory-bounded batches whose unique thumbnails fit inside
    //    `opts.thumb_budget_bytes`.
    let budget = opts.thumb_budget_bytes.max(16 * 1024 * 1024);
    let mut batches: Vec<(Vec<usize>, Vec<[u8; 32]>)> = Vec::new();
    let mut cur_pairs: Vec<usize> = Vec::new();
    let mut cur_hashes: HashSet<[u8; 32]> = HashSet::new();
    let mut cur_bytes: usize = 0;

    for ci in thumb_indices {
        let cand = &candidates[ci];
        let mut add_bytes = 0usize;
        if !cur_hashes.contains(&cand.hash_a)
            && let Some(r) = reps.get(&cand.hash_a)
        {
            add_bytes = add_bytes.saturating_add(estimate_thumb_bytes(r.features));
        }
        if cand.hash_b != cand.hash_a
            && !cur_hashes.contains(&cand.hash_b)
            && let Some(r) = reps.get(&cand.hash_b)
        {
            add_bytes = add_bytes.saturating_add(estimate_thumb_bytes(r.features));
        }
        if !cur_pairs.is_empty() && cur_bytes.saturating_add(add_bytes) > budget {
            let mut hs: Vec<[u8; 32]> = cur_hashes.drain().collect();
            hs.sort_unstable();
            batches.push((std::mem::take(&mut cur_pairs), hs));
            cur_bytes = 0;
            // Recompute `add_bytes` for the fresh batch.
            add_bytes = 0;
            if let Some(r) = reps.get(&cand.hash_a) {
                add_bytes = add_bytes.saturating_add(estimate_thumb_bytes(r.features));
            }
            if cand.hash_b != cand.hash_a
                && let Some(r) = reps.get(&cand.hash_b)
            {
                add_bytes = add_bytes.saturating_add(estimate_thumb_bytes(r.features));
            }
        }
        cur_hashes.insert(cand.hash_a);
        cur_hashes.insert(cand.hash_b);
        cur_bytes = cur_bytes.saturating_add(add_bytes);
        cur_pairs.push(ci);
    }
    if !cur_pairs.is_empty() {
        let mut hs: Vec<[u8; 32]> = cur_hashes.into_iter().collect();
        hs.sort_unstable();
        batches.push((cur_pairs, hs));
    }

    // Persist on-demand native pixel hashes across batches so they are computed at most once.
    let mut native_px_cache: HashMap<[u8; 32], [u8; 32]> = HashMap::new();
    let mut all_verdicts = fast_verdicts;
    all_verdicts.reserve(candidates.len());

    let workers = if decode_threads == 0 {
        std::thread::available_parallelism()
            .map_or(8, usize::from)
            .clamp(1, 16)
    } else {
        decode_threads.clamp(1, 64)
    };

    for (batch_pairs, batch_hashes) in batches {
        if cancel.load(Ordering::Relaxed) {
            outcome.cancelled = true;
            outcome.stats.elapsed = t0.elapsed();
            return outcome;
        }
        // Sort files by path key so HDD reads happen in disk/listing order.
        let mut to_read: Vec<([u8; 32], Kind, PathBuf)> = batch_hashes
            .into_iter()
            .filter_map(|h| reps.get(&h).map(|r| (h, r.kind, r.path.to_path_buf())))
            .collect();
        to_read.sort_by_cached_key(|(_, _, p)| path_key(p));

        let paths: Vec<&Path> = to_read.iter().map(|(_, _, p)| p.as_path()).collect();
        let mut ropts = *read_opts;
        ropts.keep_bytes = true;

        let mut thumbs_map: HashMap<[u8; 32], Vec<RgbaImage>> =
            HashMap::with_capacity(to_read.len());

        struct ThumbJob {
            hash: [u8; 32],
            kind: Kind,
            bytes: read::Bytes,
            want_native: bool,
        }
        type ThumbOut = ([u8; 32], Option<Vec<RgbaImage>>, Option<[u8; 32]>);

        std::thread::scope(|s| {
            let (jtx, jrx) = crossbeam_channel::bounded::<ThumbJob>(workers * 2);
            let (otx, orx) = crossbeam_channel::unbounded::<ThumbOut>();
            for _ in 0..workers {
                let jrx = jrx.clone();
                let otx = otx.clone();
                s.spawn(move || {
                    for job in jrx {
                        if cancel.load(Ordering::Relaxed) {
                            drop(job.bytes);
                            break;
                        }
                        let (thumbs, native) = match decode::decode_for_verify(
                            job.kind,
                            &job.bytes,
                            job.want_native,
                        ) {
                            Ok((t, nh)) => (Some(t), nh),
                            Err(_) => (None, None),
                        };
                        drop(job.bytes);
                        if otx.send((job.hash, thumbs, native)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(jrx);
            drop(otx);

            read::read_files(fs, &paths, &ropts, cancel, |done| {
                let (hash, kind, _) = to_read[done.job];
                if let Ok(mut rf) = done.result
                    && let Some(bytes) = rf.bytes.take()
                {
                    let want_native =
                        need_native_hash.contains(&hash) && !native_px_cache.contains_key(&hash);
                    let _ = jtx.send(ThumbJob {
                        hash,
                        kind,
                        bytes,
                        want_native,
                    });
                }
                while let Ok((h, th, nat)) = orx.try_recv() {
                    if let Some(t) = th {
                        thumbs_map.insert(h, t);
                        outcome.stats.thumbs_decoded += 1;
                    }
                    if let Some(nh) = nat {
                        native_px_cache.insert(h, nh);
                        outcome.stats.native_hashes_computed += 1;
                    }
                }
            });
            drop(jtx);
            for (h, th, nat) in orx {
                if let Some(t) = th {
                    thumbs_map.insert(h, t);
                    outcome.stats.thumbs_decoded += 1;
                }
                if let Some(nh) = nat {
                    native_px_cache.insert(h, nh);
                    outcome.stats.native_hashes_computed += 1;
                }
            }
        });

        if cancel.load(Ordering::Relaxed) {
            outcome.cancelled = true;
            outcome.stats.elapsed = t0.elapsed();
            return outcome;
        }

        // Parallel verification of every pair in this batch.
        let batch_verdicts: Vec<PairVerdict> = batch_pairs
            .into_par_iter()
            .filter_map(|ci| {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let cand = &candidates[ci];
                let ra = reps.get(&cand.hash_a)?;
                let rb = reps.get(&cand.hash_b)?;
                let pa = ra
                    .features
                    .pixel_hash
                    .or_else(|| native_px_cache.get(&cand.hash_a).copied());
                let pb = rb
                    .features
                    .pixel_hash
                    .or_else(|| native_px_cache.get(&cand.hash_b).copied());
                let native_same_pixels = matches!((pa, pb), (Some(a), Some(b)) if a == b);
                let v = verify_pair(
                    &PairInput {
                        hash_a: cand.hash_a,
                        hash_b: cand.hash_b,
                        rep_a: Arc::clone(&cand.rep_a),
                        rep_b: Arc::clone(&cand.rep_b),
                        feat_a: ra.features,
                        feat_b: rb.features,
                        thumbs_a: thumbs_map.get(&cand.hash_a).map(Vec::as_slice),
                        thumbs_b: thumbs_map.get(&cand.hash_b).map(Vec::as_slice),
                        sscd_cosine: cand.sscd_cosine,
                        sscd_csls: cand.sscd_csls,
                        native_same_pixels,
                    },
                    opts,
                );
                if let Some(p) = progress_counter {
                    p.fetch_add(1, Ordering::Relaxed);
                }
                Some(v)
            })
            .collect();

        all_verdicts.extend(batch_verdicts);
    }

    if cancel.load(Ordering::Relaxed) {
        outcome.cancelled = true;
        outcome.stats.elapsed = t0.elapsed();
        return outcome;
    }

    // Deterministic sort of verdicts.
    all_verdicts.sort_by(|a, b| {
        a.class
            .cmp(&b.class)
            .then_with(|| {
                let ca = a.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
                let cb = b.sscd_cosine.unwrap_or(f32::NEG_INFINITY);
                cb.total_cmp(&ca)
            })
            .then_with(|| a.phash_best8.cmp(&b.phash_best8))
            .then_with(|| a.hash_a.cmp(&b.hash_a))
            .then_with(|| a.hash_b.cmp(&b.hash_b))
    });

    for v in &all_verdicts {
        match v.class {
            PairClass::Exact | PairClass::SamePixels => outcome.stats.green_same_pixels += 1,
            PairClass::Reencoded => outcome.stats.green_reencoded += 1,
            PairClass::Edited => outcome.stats.yellow_edited += 1,
            PairClass::Similar => outcome.stats.yellow_similar += 1,
            PairClass::Different => outcome.stats.different += 1,
        }
    }
    outcome.verdicts = all_verdicts;
    outcome.stats.elapsed = t0.elapsed();
    outcome
}

/// Groups candidate indices by connected components of their `(hash_a, hash_b)` graph so pairs
/// sharing images pack into the same thumbnail batch. Deterministic regardless of input order.
fn cluster_pairs_by_component(thumb_indices: &mut [usize], candidates: &[CandidatePair]) {
    if thumb_indices.len() < 2 {
        return;
    }
    let mut nodes: Vec<[u8; 32]> = Vec::with_capacity(thumb_indices.len() * 2);
    for &ci in thumb_indices.iter() {
        nodes.push(candidates[ci].hash_a);
        nodes.push(candidates[ci].hash_b);
    }
    nodes.sort_unstable();
    nodes.dedup();
    let idx_of: HashMap<[u8; 32], usize> = nodes.iter().enumerate().map(|(i, &h)| (h, i)).collect();
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            let p = parent[x];
            parent[x] = parent[p];
            x = p;
        }
        x
    };
    for &ci in thumb_indices.iter() {
        let ra = find(&mut parent, idx_of[&candidates[ci].hash_a]);
        let rb = find(&mut parent, idx_of[&candidates[ci].hash_b]);
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi] = lo;
        }
    }
    let mut comp_size: Vec<usize> = vec![0; nodes.len()];
    for i in 0..nodes.len() {
        let r = find(&mut parent, i);
        comp_size[r] += 1;
    }
    thumb_indices.sort_by_cached_key(|&ci| {
        let c = &candidates[ci];
        let r = find(&mut parent, idx_of[&c.hash_a]);
        (std::cmp::Reverse(comp_size[r]), r, c.hash_a, c.hash_b)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::GreenAttrs;

    fn make_pattern(w: u32, h: u32) -> RgbaImage {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 5 + y * 3) % 220 + 20) as u8;
                let g = (((x as f32 * 0.12).sin() * 80.0 + 128.0).clamp(0.0, 255.0)) as u8;
                let b = (((y as f32 * 0.09).cos() * 70.0 + 120.0).clamp(0.0, 255.0)) as u8;
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        RgbaImage {
            width: w,
            height: h,
            rgba,
        }
    }

    fn features_from(img: &RgbaImage, attrs: GreenAttrs) -> ImageFeatures {
        let (phash8, dhash8) = phash::compute_hashes(&img.rgba, img.width, img.height);
        ImageFeatures {
            width: img.width,
            height: img.height,
            attrs,
            pixel_hash: None,
            phash8,
            dhash8,
        }
    }

    #[test]
    fn identical_and_mildly_noised_images_pass_green_while_local_patch_fails() {
        let base = make_pattern(128, 128);
        // Simulate mild zero-mean compression noise (+-2 levels alternating).
        let mut noisy = base.clone();
        for (i, px) in noisy.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let delta: i16 = if i % 2 == 0 { 2 } else { -2 };
            px[0] = (i16::from(px[0]) + delta).clamp(0, 255) as u8;
            px[1] = (i16::from(px[1]) - delta).clamp(0, 255) as u8;
        }
        let m_noisy = compare_frame(&base, &noisy, false, false);
        assert!(
            m_noisy.cell_err <= DEFAULT_GREEN_CELL_ERR
                && m_noisy.cell_bias <= DEFAULT_GREEN_CELL_BIAS,
            "mild zero-mean noise should pass green: {m_noisy:?}"
        );

        // Local watermark/patch in the bottom-right corner (border cell must catch it!).
        let mut patched = base.clone();
        for y in 116..128 {
            for x in 116..128 {
                let off = (y * 128 + x) * 4;
                patched.rgba[off] = 250;
                patched.rgba[off + 1] = 20;
                patched.rgba[off + 2] = 20;
            }
        }
        let m_patch = compare_frame(&base, &patched, false, false);
        assert!(
            m_patch.cell_err > DEFAULT_GREEN_CELL_ERR,
            "bottom-right border patch must blow up worst cell: {m_patch:?}"
        );
    }

    #[test]
    fn alpha_edit_visible_only_on_one_background_is_caught() {
        // Two 64x64 images with alpha = 128: one dark green, one dark blue.
        // Over black they are closer; over white they diverge strongly.
        let mut a = RgbaImage {
            width: 64,
            height: 64,
            rgba: vec![0; 64 * 64 * 4],
        };
        let mut b = a.clone();
        for px in a.rgba.as_chunks_mut::<4>().0 {
            *px = [10, 10, 10, 255];
        }
        for px in b.rgba.as_chunks_mut::<4>().0 {
            *px = [10, 10, 10, 100];
        }
        let m = compare_frame(&a, &b, true, false);
        assert!(
            m.cell_err > 0.2,
            "alpha transparency difference must be caught on white background: {m:?}"
        );
    }

    #[test]
    fn tiny_integer_sprite_upscale_matches_green_and_1px_edit_fails() {
        let sprite = make_pattern(24, 24);
        // 4x nearest-neighbor upscale -> 96x96.
        let mut up = vec![0u8; 96 * 96 * 4];
        for y in 0..96 {
            for x in 0..96 {
                let s = ((y / 4) * 24 + (x / 4)) * 4;
                let d = (y * 96 + x) * 4;
                up[d..d + 4].copy_from_slice(&sprite.rgba[s..s + 4]);
            }
        }
        let up_img = RgbaImage {
            width: 96,
            height: 96,
            rgba: up,
        };
        let m_ok = compare_frame(&sprite, &up_img, false, true);
        assert!(
            m_ok.max <= DEFAULT_TINY_GREEN_MAX,
            "exact 4x sprite upscale must box-reduce to ~0 error: {m_ok:?}"
        );

        // Edit a single sprite pixel -> must fail tiny green threshold.
        let mut edited = sprite.clone();
        edited.rgba[40] = edited.rgba[40].wrapping_add(80);
        let m_bad = compare_frame(&sprite, &edited, false, true);
        assert!(
            m_bad.max > DEFAULT_TINY_GREEN_MAX,
            "1px sprite edit must block green on tiny branch: {m_bad:?}"
        );
    }

    #[test]
    fn orientation_selection_and_pixel_rotation_cap_at_yellow_edited() {
        let a = make_pattern(120, 80);
        // Rotate B by 90° CW (`orient = 3`); rotating B by `orient = 1` (90° CCW) restores A.
        let b = orient_rgba(&a, 3);
        let fa = features_from(&a, GreenAttrs::default());
        let fb = features_from(&b, GreenAttrs::default());
        let (o, best_ph, _) = choose_orientation(&fa, &fb);
        assert_eq!(o, 1, "expected 90° CCW to align B back to A");
        assert!(best_ph <= 4);

        let v = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [2; 32],
                rep_a: Arc::from(Path::new(r"F:\a.png")),
                rep_b: Arc::from(Path::new(r"F:\b_rot.png")),
                feat_a: &fa,
                feat_b: &fb,
                thumbs_a: Some(&[a]),
                thumbs_b: Some(&[b]),
                sscd_cosine: Some(0.85),
                sscd_csls: Some(0.6),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v.certainty, Certainty::Yellow);
        assert_eq!(v.class, PairClass::Edited);
        assert_eq!(v.orient, 1);
    }

    #[test]
    fn fft_ncc_crop_registration_finds_cropped_region_and_stays_yellow() {
        // Aperiodic textured 200x160 image (strong unique luminance landmarks) and a 120x96 crop
        // from (40, 30)..(160, 126).
        let mut big = RgbaImage {
            width: 200,
            height: 160,
            rgba: Vec::with_capacity(200 * 160 * 4),
        };
        for y in 0..160u32 {
            for x in 0..200u32 {
                let fx = x as f32;
                let fy = y as f32;
                // Distinct asymmetric blobs + non-periodic gradient so only (40, 30) correlates.
                let mut lum = 60.0 + fx * 0.45 + fy * 0.35;
                if ((55..95).contains(&x) && (45..75).contains(&y))
                    || ((115..145).contains(&x) && (85..115).contains(&y))
                {
                    lum += 75.0;
                }
                if (70..130).contains(&x) && (78..92).contains(&y) {
                    lum -= 65.0;
                }
                let d1 = ((fx - 125.0).powi(2) + (fy - 58.0).powi(2)).sqrt();
                if d1 < 18.0 {
                    lum += 80.0 * (1.0 - d1 / 18.0);
                }
                let r = (lum + (fx * 0.08).sin() * 20.0).clamp(0.0, 255.0) as u8;
                let g = (lum + (fy * 0.11).cos() * 18.0).clamp(0.0, 255.0) as u8;
                let b = (lum * 0.85 + ((x * 3 + y * 5) % 41) as f32).clamp(0.0, 255.0) as u8;
                big.rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        let mut crop_rgba = Vec::with_capacity(120 * 96 * 4);
        for y in 30..126u32 {
            let start = (y as usize * 200 + 40) * 4;
            crop_rgba.extend_from_slice(&big.rgba[start..start + 120 * 4]);
        }
        let crop_img = RgbaImage {
            width: 120,
            height: 96,
            rgba: crop_rgba,
        };
        let m = register_crop(&big, &crop_img, false, true).expect("crop match");
        assert!(m.ncc >= 0.95, "expected high NCC, got {m:?}");
        assert!(
            m.cell_err <= DEFAULT_CROP_CELL_ERR_MAX,
            "expected low region Oklab error, got {m:?}"
        );
        assert!(
            (m.bbox.0 as i32 - 40).abs() <= 4 && (m.bbox.1 as i32 - 30).abs() <= 4,
            "unexpected crop bbox: {:?}",
            m.bbox
        );

        let fa = features_from(&big, GreenAttrs::default());
        let fb = features_from(&crop_img, GreenAttrs::default());
        let opts = VerifyOptions {
            crop_mode: CropMode::Always,
            ..VerifyOptions::default()
        };
        let v = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [2; 32],
                rep_a: Arc::from(Path::new(r"F:\big.png")),
                rep_b: Arc::from(Path::new(r"F:\crop.png")),
                feat_a: &fa,
                feat_b: &fb,
                thumbs_a: Some(&[big]),
                thumbs_b: Some(&[crop_img]),
                sscd_cosine: Some(0.92),
                sscd_csls: Some(0.75),
                native_same_pixels: false,
            },
            &opts,
        );
        // Crop must NEVER be Green.
        assert_eq!(v.certainty, Certainty::Yellow);
        assert_eq!(v.class, PairClass::Edited);
        assert!(v.crop.is_some());
    }

    #[test]
    fn blocking_attributes_prevent_green_even_for_identical_pixels() {
        let img = make_pattern(64, 64);
        let f8 = features_from(&img, GreenAttrs::default());
        let f16 = features_from(
            &img,
            GreenAttrs {
                high_bit_depth: true,
                ..GreenAttrs::default()
            },
        );
        let v = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [2; 32],
                rep_a: Arc::from(Path::new(r"F:\a8.png")),
                rep_b: Arc::from(Path::new(r"F:\a16.png")),
                feat_a: &f8,
                feat_b: &f16,
                thumbs_a: Some(std::slice::from_ref(&img)),
                thumbs_b: Some(std::slice::from_ref(&img)),
                sscd_cosine: Some(1.0),
                sscd_csls: Some(0.9),
                native_same_pixels: true,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v.certainty, Certainty::Yellow);
        assert_eq!(v.class, PairClass::Edited);
        assert_eq!(v.blocking_attrs, [GreenBlock::BitDepth]);
    }
}
