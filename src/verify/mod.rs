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
//!    2D integral-image worst-cell error (`<= 0.0206`) and worst-cell signed bias (`<= 0.00276`).
//! 5. Native pixel branch under 64 px (`max <= 0.0032` and `mean <= 0.0428`; integer upscales of
//!    sprites box-reduce cleanly back to native pixels).
//! 6. Pure-Rust 2D radix-2 FFT normalized cross-correlation (16 scales at 160 px, `f64` integral
//!    images) + Oklab check on the matched region to explain cropped `Yellow` alerts. Crop
//!    registration never promotes a pair to `Green`.

mod crop;
mod driver;
pub mod geom;

use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::decode::RgbaImage;
use crate::features::{GreenBlock, ImageFeatures};
use crate::format::Kind;
use crate::phash;
use crate::simd;

pub use crop::register_crop;
pub use driver::{VerifyContext, verify_candidates};
pub use geom::{GeomMatch, KeypointSet, extract_keypoints, match_keypoints, verify_geometry};

/// Default worst-cell Oklab mean error threshold for `Green` (`Reencoded`, Spike d train fit).
pub const DEFAULT_GREEN_CELL_ERR: f32 = 0.0206;

/// Default worst-cell Oklab signed bias threshold for `Green` (`Reencoded`, Spike d unrounded
/// train fit: strictly below the tightest train non-green `s0072/hue_20` at `0.002783`).
/// `0.0035` and `0.005` each added a false green on held-out images (`docs/review-2026-12.md`).
pub const DEFAULT_GREEN_CELL_BIAS: f32 = 0.00276;

/// Worst single pixel (Oklab error at up to 512 px) from which a pair is not `Green`: a mouth, an
/// eyebrow or a small mark fades in the cell means above. Set on 137 labeled pairs of a real library
/// (`docs/adr/0007-green-checks-the-worst-pixel.md`).
pub const DEFAULT_GREEN_PIXEL_MAX: f32 = 0.16;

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
pub const DEFAULT_CROP_CELL_ERR_MAX: f32 = 0.12;

/// High-confidence SSCD fallback promoting sparse/flat artwork without extractable corners
/// into `PairClass::Variant` (ordinary crops/edits are proven geometrically via RANSAC).
pub const DEFAULT_VARIANT_SSCD_FALLBACK: f32 = 0.90;

/// Minimum aligned Oklab-L gradient cosine proving same-frame lineart/edge overlap for `Variant`.
pub const DEFAULT_VARIANT_GRAD_COS_MIN: f32 = 0.35;

/// Legacy SSCD threshold kept for backward-compatible re-evaluation of older SQLite sessions
/// saved before geometric RANSAC verification existed.
pub const DEFAULT_VARIANT_SSCD_MIN: f32 = 0.78;

/// Longest side of the grayscale reference image used for FFT/NCC crop search.
const CROP_SEARCH_MAX_SIDE: u32 = 160;

/// Default RAM budget for decoded thumbnails, and what is computed from them, held during batched
/// Stage 4 verification (2 GiB).
pub const DEFAULT_THUMB_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;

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
    pub green_pixel_max: f32,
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
            green_pixel_max: DEFAULT_GREEN_PIXEL_MAX,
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
    /// Same-frame pair with very low Oklab error (subtle compression/contrast/subsampling diff)
    /// that did not pass Green's strict bias gate.
    NearIdentical,
    /// Same-frame artwork variant with localized visual edits (censor bar, text/watermark, outfit
    /// or prop swap) while most of the image remains identical.
    Variant,
    Edited,
    Similar,
    Different,
}

impl PairClass {
    #[must_use]
    pub const fn certainty(self) -> Certainty {
        match self {
            Self::Exact | Self::SamePixels | Self::Reencoded => Certainty::Green,
            Self::NearIdentical | Self::Variant | Self::Edited | Self::Similar => Certainty::Yellow,
            Self::Different => Certainty::Different,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::SamePixels => "same_pixels",
            Self::Reencoded => "reencoded",
            Self::NearIdentical => "near_identical",
            Self::Variant => "variant",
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
    /// Worst pixel, including the border that the other metrics leave out to allow for the shift.
    pub max: f32,
    pub cell_err: f32,
    pub cell_bias: f32,
    pub glob_bias: f32,
    pub shift: (i8, i8),
    /// Residual Oklab metrics after a clamped global per-channel affine tone fit
    /// (`alpha in [0.80, 1.25]`, `beta_L in [-0.08, 0.08]`, `beta_{a,b} in [-0.03, 0.03]`).
    /// Used exclusively for Yellow `NearIdentical` detection on optimizer/contrast-shifted copies
    /// (never loosens Green thresholds).
    pub tone_mean: f32,
    pub tone_p99: f32,
    pub tone_max: f32,
    pub tone_cell_err: f32,
    /// Signed cosine similarity of aligned Oklab lightness gradients (`-1.0..=1.0`).
    /// Separates same-lineart variants (`> 0.35..1.0`) from unrelated drawings on similar
    /// backgrounds (`~0.0`).
    pub grad_cos: f32,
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
    pub geom: Option<GeomMatch>,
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
    oriented(img, orient).into_owned()
}

/// [`orient_rgba`] that borrows the image when there is nothing to turn.
fn oriented(img: &RgbaImage, orient: u8) -> Cow<'_, RgbaImage> {
    let o = orient & 7;
    let (w, h) = (img.width as usize, img.height as usize);
    let expected = w.saturating_mul(h).saturating_mul(4);
    if o == 0 || w == 0 || h == 0 || img.rgba.len() < expected {
        return Cow::Borrowed(img);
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
    Cow::Owned(RgbaImage {
        width: ow as u32,
        height: oh as u32,
        rgba: out,
    })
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
    simd::dispatch(|| resized(img, dst_w, dst_h, alpha)).into_owned()
}

/// [`box_resize_rgba`] that borrows the image when it already has the wanted size.
#[inline(always)]
fn resized(img: &RgbaImage, dst_w: u32, dst_h: u32, alpha: bool) -> Cow<'_, RgbaImage> {
    let sw = img.width as usize;
    let sh = img.height as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let expected = sw.saturating_mul(sh).saturating_mul(4);
    if sw == 0 || sh == 0 || (sw == dw && sh == dh) || img.rgba.len() < expected {
        return Cow::Borrowed(img);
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
    let mut acc_row = vec![[0.0f32; 4]; dw];
    for (dy, tap) in vert.iter().enumerate() {
        let out_row = &mut out[dy * dw * 4..(dy + 1) * dw * 4];
        // Row by row, not column by column: same additions per pixel, sequential memory.
        acc_row.fill([0.0; 4]);
        for (k, &wt) in tap.weights.iter().enumerate() {
            let src = &tmp[(tap.start + k) * dw..(tap.start + k + 1) * dw];
            for (acc, p) in acc_row.iter_mut().zip(src) {
                for (s, &v) in acc.iter_mut().zip(p) {
                    *s += v * wt;
                }
            }
        }
        for (dx, acc) in acc_row.iter().enumerate() {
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
    Cow::Owned(RgbaImage {
        width: dw as u32,
        height: dh as u32,
        rgba: out,
    })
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

#[inline(always)]
fn srgb_to_linear_f32(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Cube root of a finite `x >= 0`, correctly rounded for every normal `f32` up to 1.5 (checked one
/// by one). The C runtime's `cbrtf` is off by an ulp in 30% of them, may differ between Windows
/// versions, and is a call per value; this one runs on whole vectors.
#[inline(always)]
fn cbrt(x: f32) -> f32 {
    // Exponent / 3 gives about 5 bits; each Halley step triples them.
    let mut t = f64::from(f32::from_bits(x.to_bits() / 3 + 709_958_130));
    let x64 = f64::from(x);
    for _ in 0..2 {
        let r = t * t * t;
        t = t * (x64 + x64 + r) / (x64 + r + r);
    }
    if x == 0.0 { 0.0 } else { t as f32 }
}

#[inline(always)]
fn linear_rgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = cbrt(0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b);
    let m = cbrt(0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b);
    let s = cbrt(0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b);
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// Pixels converted to Oklab per step.
const LAB_CHUNK: usize = 64;

/// One Oklab layer in planes (`L`, `a`, `b`), so the per-pixel loops run on whole vectors.
pub(crate) struct LabLayer([Vec<f32>; 3]);

impl LabLayer {
    /// Converts `n` pixels; `linear(i)` gives the linear RGB of pixel `i`.
    #[inline(always)]
    fn from_linear(n: usize, linear: impl Fn(usize) -> [f32; 3]) -> Self {
        let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; n]);
        let [pl, pa, pb] = &mut planes;
        let out = pl
            .chunks_mut(LAB_CHUNK)
            .zip(pa.chunks_mut(LAB_CHUNK))
            .zip(pb.chunks_mut(LAB_CHUNK));
        for (c, ((ol, oa), ob)) in out.enumerate() {
            let mut rgb = [[0.0f32; LAB_CHUNK]; 3];
            for x in 0..ol.len() {
                let px = linear(c * LAB_CHUNK + x);
                for (plane, v) in rgb.iter_mut().zip(px) {
                    plane[x] = v;
                }
            }
            let mut lab = [[0.0f32; LAB_CHUNK]; 3];
            for x in 0..LAB_CHUNK {
                let v = linear_rgb_to_oklab(rgb[0][x], rgb[1][x], rgb[2][x]);
                lab[0][x] = v[0];
                lab[1][x] = v[1];
                lab[2][x] = v[2];
            }
            ol.copy_from_slice(&lab[0][..ol.len()]);
            oa.copy_from_slice(&lab[1][..oa.len()]);
            ob.copy_from_slice(&lab[2][..ob.len()]);
        }
        Self(planes)
    }

    /// `n` pixels of every plane from `at` on.
    #[inline(always)]
    fn row(&self, at: usize, n: usize) -> [&[f32]; 3] {
        std::array::from_fn(|c| &self.0[c][at..at + n])
    }
}

/// Converts an RGBA8 image into Oklab layer(s): 1 layer when `alpha` is false, or 2 layers
/// (composited over black and over white) when `alpha` is true.
#[inline(always)]
fn lab_layers(img: &RgbaImage, alpha: bool) -> Vec<LabLayer> {
    let lut = srgb_lut();
    let px = img.rgba.as_chunks::<4>().0;
    let n = px
        .len()
        .min((img.width as usize).saturating_mul(img.height as usize));
    let opaque = |p: &[u8; 4]| [p[0], p[1], p[2]].map(|c| lut[c as usize]);
    if !alpha {
        return vec![LabLayer::from_linear(n, |i| opaque(&px[i]))];
    }
    let over = |bg: f32| {
        LabLayer::from_linear(n, |i| {
            let p = &px[i];
            match p[3] {
                255 => opaque(p),
                0 => [bg; 3],
                a => {
                    let a = f32::from(a) / 255.0;
                    let rest = bg * (1.0 - a);
                    [p[0], p[1], p[2]]
                        .map(|c| srgb_to_linear_f32(f32::from(c) * (1.0 / 255.0) * a + rest))
                }
            }
        })
    };
    let (on_black, mut on_white) = (over(0.0), over(1.0));
    // Exact white where nothing covers the background (rounding would give 0.99999994).
    let [l, a, b] = &mut on_white.0;
    for (i, _) in px.iter().take(n).enumerate().filter(|(_, p)| p[3] == 0) {
        (l[i], a[i], b[i]) = (1.0, 0.0, 0.0);
    }
    vec![on_black, on_white]
}

/// Oklab distance of each pixel of two rows (`out[x] = |b[x] - a[x]|`).
#[inline(always)]
fn row_distance(a: [&[f32]; 3], b: [&[f32]; 3], out: &mut [f32]) {
    let n = out.len();
    let [a0, a1, a2] = a.map(|p| &p[..n]);
    let [b0, b1, b2] = b.map(|p| &p[..n]);
    for x in 0..n {
        let d0 = b0[x] - a0[x];
        let d1 = b1[x] - a1[x];
        let d2 = b2[x] - a2[x];
        out[x] = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
    }
}

// ---- Worst-cell statistics & same-frame Oklab comparison --------------------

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

/// Integral image of `N` values per pixel, kept only at the corners of the cell grid.
struct CellSums<const N: usize> {
    /// Corner coordinates in ascending order (both include 0 and the far edge).
    ys: Vec<usize>,
    xs: Vec<usize>,
    /// `sums[yi * xs.len() + xi]` = sum over `[0, ys[yi]) x [0, xs[xi])`.
    sums: Vec<[f64; N]>,
}

fn cell_corners(n: usize, cell: usize) -> Vec<usize> {
    let mut out: Vec<usize> = cell_starts(n, cell)
        .into_iter()
        .flat_map(|s| [s, s + cell])
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

impl<const N: usize> CellSums<N> {
    /// `value(y, x)` gives the values of a pixel of a `(bh x bw)` grid; cells are `ch x cw`.
    /// Adds in the order of a full integral image (along the row, then down), so every corner has
    /// the same bits without storing `bw * bh` sums.
    #[inline(always)]
    fn new(
        bw: usize,
        bh: usize,
        cw: usize,
        ch: usize,
        value: impl Fn(usize, usize) -> [f64; N],
    ) -> Self {
        let ys = cell_corners(bh, ch);
        let xs = cell_corners(bw, cw);
        let mut sums = Vec::with_capacity(ys.len() * xs.len());
        let mut above = vec![[0.0f64; N]; xs.len()];
        let mut next = 0;
        for y in 0..=bh {
            if ys.get(next) == Some(&y) {
                sums.extend_from_slice(&above);
                next += 1;
            }
            if y == bh {
                break;
            }
            let mut run = [0.0f64; N];
            let mut x = 0;
            for (&corner, col) in xs.iter().zip(&mut above) {
                while x < corner {
                    for (r, v) in run.iter_mut().zip(value(y, x)) {
                        *r += v;
                    }
                    x += 1;
                }
                for (c, r) in col.iter_mut().zip(run) {
                    *c += r;
                }
            }
        }
        Self { ys, xs, sums }
    }

    fn total(&self) -> [f64; N] {
        self.sums.last().copied().unwrap_or([0.0; N])
    }

    /// Calls `f` with the sums of every `ch x cw` cell.
    fn for_each_cell(
        &self,
        bw: usize,
        bh: usize,
        cw: usize,
        ch: usize,
        mut f: impl FnMut([f64; N]),
    ) {
        let at = |v: &[usize], x: usize| v.binary_search(&x).unwrap_or(0);
        let cols: Vec<(usize, usize)> = cell_starts(bw, cw)
            .into_iter()
            .map(|x| (at(&self.xs, x), at(&self.xs, x + cw)))
            .collect();
        for y in cell_starts(bh, ch) {
            let r0 = at(&self.ys, y) * self.xs.len();
            let r1 = at(&self.ys, y + ch) * self.xs.len();
            for &(x0, x1) in &cols {
                f(std::array::from_fn(|c| {
                    self.sums[r1 + x1][c] - self.sums[r0 + x1][c] - self.sums[r1 + x0][c]
                        + self.sums[r0 + x0][c]
                }));
            }
        }
    }
}

/// Computes `(worst_cell_err, worst_cell_bias, global_bias)` over a `(bh x bw)` grid;
/// `value(y, x)` = `[error, dL, da, db]` of a pixel.
#[inline(always)]
fn cell_stats(
    bw: usize,
    bh: usize,
    cell: usize,
    value: impl Fn(usize, usize) -> [f64; 4],
) -> (f32, f32, f32) {
    if bw == 0 || bh == 0 {
        return (0.0, 0.0, 0.0);
    }
    let cw = cell.min(bw).max(1);
    let ch = cell.min(bh).max(1);
    let grid = CellSums::new(bw, bh, cw, ch, value);
    let n_all = (bw * bh) as f64;
    let [_, g0, g1, g2] = grid.total().map(|v| v / n_all);
    let glob_bias = (g0 * g0 + g1 * g1 + g2 * g2).sqrt() as f32;

    let inv_area = 1.0 / (cw * ch) as f64;
    let mut max_err = 0.0f64;
    let mut max_bias_sq = 0.0f64;
    grid.for_each_cell(bw, bh, cw, ch, |sums| {
        let [e, d0, d1, d2] = sums.map(|v| v * inv_area);
        if e > max_err {
            max_err = e;
        }
        let bsq = d0 * d0 + d1 * d1 + d2 * d2;
        if bsq > max_bias_sq {
            max_bias_sq = bsq;
        }
    });
    (max_err as f32, max_bias_sq.sqrt() as f32, glob_bias)
}

/// Worst-cell mean error over the same cell grid used by [`cell_stats`].
#[inline(always)]
fn worst_cell_mean(err: &[f32], bw: usize, bh: usize, cell: usize) -> f32 {
    let cw = cell.min(bw).max(1);
    let ch = cell.min(bh).max(1);
    let grid = CellSums::new(bw, bh, cw, ch, |y, x| [f64::from(err[y * bw + x])]);
    let inv_area = 1.0 / (cw * ch) as f64;
    let mut max_err = 0.0f64;
    grid.for_each_cell(bw, bh, cw, ch, |[sum]| {
        let e = sum * inv_area;
        if e > max_err {
            max_err = e;
        }
    });
    max_err as f32
}

/// Linear-interpolated percentile (matches `numpy.percentile(..., q)`) of values `>= 0`.
/// Changes `buf`.
fn percentile(buf: &mut Vec<f32>, q: f64) -> f32 {
    // The bits of floats >= 0 sort like the floats: count them by exponent and top mantissa bits.
    const SHIFT: u32 = 19;

    if buf.is_empty() {
        return 0.0;
    }
    let idx_f = (q / 100.0) * (buf.len() - 1) as f64;
    let lo = idx_f.floor() as usize;
    let hi = (lo + 1).min(buf.len() - 1);
    let frac = (idx_f - lo as f64) as f32;
    // Drop everything below the bin that holds the value: a high percentile leaves few to sort.
    let mut bins = [0u32; 1 << (32 - SHIFT)];
    for v in buf.iter() {
        bins[(v.to_bits() >> SHIFT) as usize] += 1;
    }
    let (mut bin, mut below) = (0u32, 0usize);
    while below + bins[bin as usize] as usize <= lo {
        below += bins[bin as usize] as usize;
        bin += 1;
    }
    buf.retain(|v| v.to_bits() >> SHIFT >= bin);
    let (lo, hi) = (lo - below, hi - below);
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
    compare_frame_cached(a, b, alpha, tiny, &mut None, [None; 2])
}

fn compare_frame_cached(
    a: &RgbaImage,
    b: &RgbaImage,
    alpha: bool,
    tiny: bool,
    lab_a: &mut LabCache,
    caches: [Option<&ImageCache>; 2],
) -> FrameMetrics {
    simd::dispatch(|| compare_frame_impl(a, b, alpha, tiny, lab_a, caches))
}

/// What pairs of the same image share, computed once from its first thumbnail when first needed.
#[derive(Default)]
pub(crate) struct ImageCache {
    keypoints: OnceLock<KeypointSet>,
    /// Oklab layers at the size of the thumbnail, for the `alpha` flag of the first pair.
    lab: OnceLock<(bool, Vec<LabLayer>)>,
}

impl ImageCache {
    /// Upper bound of its memory for a thumbnail of `pixels`.
    pub(crate) const fn max_bytes(pixels: usize, alpha: bool) -> usize {
        const KEYPOINTS: usize = 485 * size_of::<geom::Keypoint>();
        let layers = if alpha { 2 } else { 1 };
        pixels
            .saturating_mul(layers * 3 * size_of::<f32>())
            .saturating_add(KEYPOINTS)
    }

    fn lab(&self, img: &RgbaImage, alpha: bool) -> Option<&[LabLayer]> {
        let (of, layers) = self
            .lab
            .get_or_init(|| (alpha, simd::dispatch(|| lab_layers(img, alpha))));
        (*of == alpha).then_some(layers)
    }
}

/// Oklab layers of image A at the last smaller size it was compared at, reused by the next pairs of A.
pub(crate) type LabCache = Option<((u32, u32, bool), Vec<LabLayer>)>;

#[inline(always)]
fn compare_frame_impl(
    a: &RgbaImage,
    b: &RgbaImage,
    alpha: bool,
    tiny: bool,
    lab_a: &mut LabCache,
    caches: [Option<&ImageCache>; 2],
) -> FrameMetrics {
    let valid = |img: &RgbaImage| -> bool {
        img.width > 0
            && img.height > 0
            && (img.width as usize)
                .checked_mul(img.height as usize)
                .and_then(|px| px.checked_mul(4))
                .is_some_and(|need| img.rgba.len() >= need)
    };
    if !valid(a) || !valid(b) {
        return FrameMetrics {
            mean: 9.0,
            p99: 9.0,
            max: 9.0,
            cell_err: 9.0,
            cell_bias: 9.0,
            glob_bias: 9.0,
            shift: (0, 0),
            tone_mean: 9.0,
            tone_p99: 9.0,
            tone_max: 9.0,
            tone_cell_err: 9.0,
            grad_cos: 0.0,
        };
    }
    let (wa, ha) = (a.width, a.height);
    let (wb, hb) = (b.width, b.height);
    let mut w = wa.min(wb);
    let mut h = ha.min(hb);
    if !tiny && (wa, ha) != (wb, hb) && w.min(h) >= 128 {
        // Different sizes: compare one octave below the smaller thumbnail so resampler ringing
        // fades while real visual edits still stand out.
        w /= 2;
        h /= 2;
    }
    let [cached_a, cached_b] = [(a, caches[0]), (b, caches[1])].map(|(img, cache)| {
        cache
            .filter(|_| (img.width, img.height) == (w, h))
            .and_then(|c| c.lab(img, alpha))
    });
    let la: &[LabLayer] = if let Some(l) = cached_a {
        l
    } else {
        if lab_a.as_ref().is_none_or(|(k, _)| *k != (w, h, alpha)) {
            *lab_a = Some(((w, h, alpha), lab_layers(&resized(a, w, h, alpha), alpha)));
        }
        lab_a.as_ref().map_or(&[], |(_, l)| l)
    };
    let owned_b;
    let lb: &[LabLayer] = if let Some(l) = cached_b {
        l
    } else {
        owned_b = lab_layers(&resized(b, w, h, alpha), alpha);
        &owned_b
    };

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

    // Pass 1: find the micro-alignment shift minimizing combined mean Oklab error. All shifts go
    // through a row together: each keeps its own running sum in pixel order (the bits of one full
    // pass per shift) while the CPU works on the independent sums side by side.
    let mut sums = [0.0f64; 9];
    let mut rows = vec![0.0f32; shifts.len() * bw];
    let mut layer_row = vec![0.0f32; bw];
    for y in 0..bh {
        let ay = m + y;
        for (&(dx, dy), row) in shifts.iter().zip(rows.chunks_exact_mut(bw)) {
            let a_at = ay * wu + m;
            let b_at = (ay as isize + dy) as usize * wu + (m as isize + dx) as usize;
            for (li, (xa, yb)) in la.iter().zip(lb).enumerate() {
                let (pa, pb) = (xa.row(a_at, bw), yb.row(b_at, bw));
                if li == 0 {
                    row_distance(pa, pb, row);
                } else {
                    row_distance(pa, pb, &mut layer_row);
                    for (e, &l) in row.iter_mut().zip(&layer_row) {
                        *e = if l > *e { l } else { *e };
                    }
                }
            }
        }
        if let [r0, r1, r2, r3, r4, r5, r6, r7, r8] = rows.chunks_exact(bw).collect::<Vec<_>>()[..]
        {
            for x in 0..bw {
                let e = [
                    r0[x], r1[x], r2[x], r3[x], r4[x], r5[x], r6[x], r7[x], r8[x],
                ];
                for (s, v) in sums.iter_mut().zip(e) {
                    *s += f64::from(v);
                }
            }
        } else {
            for &v in &rows {
                sums[0] += f64::from(v);
            }
        }
    }
    let mut best_mean = f64::INFINITY;
    let mut best_shift = (0isize, 0isize);
    for (&shift, sum) in shifts.iter().zip(sums) {
        let mean = sum / (bw * bh) as f64;
        if mean < best_mean {
            best_mean = mean;
            best_shift = shift;
        }
    }

    // Pass 2: compute per-layer worst-cell stats, combined max/p99, and clamped global affine
    // Oklab tone-fit residuals at the winning shift.
    let (dx, dy) = best_shift;
    let n = bw * bh;
    let n_f = n as f64;
    let mut combined_err = vec![0.0f32; n];
    let mut tone_combined_err = if tiny { Vec::new() } else { vec![0.0f32; n] };
    let mut layer_err = vec![0.0f32; n];
    let mut worst_cell_err = 0.0f32;
    let mut worst_cell_bias = 0.0f32;
    let mut worst_glob_bias = 0.0f32;
    let mut worst_tone_cell_err = 0.0f32;
    let mut min_grad_cos = f32::INFINITY;

    // Offsets of row `y` of the compared area in A and in B.
    let row_at = |y: usize| {
        let ay = m + y;
        (
            ay * wu + m,
            (ay as isize + dy) as usize * wu + (m as isize + dx) as usize,
        )
    };

    for (xa, yb) in la.iter().zip(lb) {
        let mut sum_a = [0.0f64; 3];
        let mut sum_b = [0.0f64; 3];
        let mut sum_aa = [0.0f64; 3];
        let mut sum_ab = [0.0f64; 3];
        for y in 0..bh {
            let (a_at, b_at) = row_at(y);
            let (pa, pb) = (xa.row(a_at, bw), yb.row(b_at, bw));
            let err_row = &mut layer_err[y * bw..(y + 1) * bw];
            row_distance(pa, pb, err_row);
            for (c, &e) in combined_err[y * bw..].iter_mut().zip(err_row.iter()) {
                *c = if e > *c { e } else { *c };
            }
            if !tiny {
                for x in 0..bw {
                    for c in 0..3 {
                        let ac = f64::from(pa[c][x]);
                        let bc = f64::from(pb[c][x]);
                        sum_a[c] += ac;
                        sum_b[c] += bc;
                        sum_aa[c] += ac * ac;
                        sum_ab[c] += ac * bc;
                    }
                }
            }
        }
        let (ce, cb, gb) = cell_stats(bw, bh, cell, |y, x| {
            let (a_at, b_at) = row_at(y);
            let (pa, pb) = (a_at + x, b_at + x);
            [
                f64::from(layer_err[y * bw + x]),
                f64::from(yb.0[0][pb] - xa.0[0][pa]),
                f64::from(yb.0[1][pb] - xa.0[1][pa]),
                f64::from(yb.0[2][pb] - xa.0[2][pa]),
            ]
        });
        worst_cell_err = worst_cell_err.max(ce);
        worst_cell_bias = worst_cell_bias.max(cb);
        worst_glob_bias = worst_glob_bias.max(gb);

        // Aligned Oklab lightness gradient cosine (invariant to flat/dark backgrounds).
        let layer_gcos = if bw >= 3 && bh >= 3 {
            let (la0, lb0) = (&xa.0[0], &yb.0[0]);
            let mut g_dot = 0.0f64;
            let mut g_na = 0.0f64;
            let mut g_nb = 0.0f64;
            for y in 1..(bh - 1) {
                let ay = m + y;
                let by = (ay as isize + dy) as usize;
                let ax0 = m;
                let bx0 = (m as isize + dx) as usize;
                let ar = ay * wu + ax0;
                let ar_up = (ay - 1) * wu + ax0;
                let ar_dn = (ay + 1) * wu + ax0;
                let br = by * wu + bx0;
                let br_up = (by - 1) * wu + bx0;
                let br_dn = (by + 1) * wu + bx0;
                for x in 1..(bw - 1) {
                    let gax = f64::from(la0[ar + x + 1] - la0[ar + x - 1]);
                    let gay = f64::from(la0[ar_dn + x] - la0[ar_up + x]);
                    let gbx = f64::from(lb0[br + x + 1] - lb0[br + x - 1]);
                    let gby = f64::from(lb0[br_dn + x] - lb0[br_up + x]);
                    g_dot += gax * gbx + gay * gby;
                    g_na += gax * gax + gay * gay;
                    g_nb += gbx * gbx + gby * gby;
                }
            }
            if g_na > 1e-12 && g_nb > 1e-12 {
                (g_dot / (g_na * g_nb).sqrt()) as f32
            } else {
                0.0
            }
        } else {
            0.0
        };
        min_grad_cos = min_grad_cos.min(layer_gcos);

        if !tiny {
            let mut alpha_fit = [1.0f32; 3];
            let mut beta_fit = [0.0f32; 3];
            for c in 0..3 {
                let ma = sum_a[c] / n_f;
                let mb = sum_b[c] / n_f;
                let var_a = (sum_aa[c] / n_f - ma * ma).max(0.0);
                let cov = sum_ab[c] / n_f - ma * mb;
                let a_c = if var_a > 1e-6 {
                    (cov / var_a).clamp(0.80, 1.25)
                } else {
                    1.0
                };
                let b_lim = if c == 0 { 0.08 } else { 0.03 };
                let b_c = (mb - a_c * ma).clamp(-b_lim, b_lim);
                alpha_fit[c] = a_c as f32;
                beta_fit[c] = b_c as f32;
            }
            for y in 0..bh {
                let (a_at, b_at) = row_at(y);
                let [a0, a1, a2] = xa.row(a_at, bw);
                let [b0, b1, b2] = yb.row(b_at, bw);
                let err_row = &mut layer_err[y * bw..(y + 1) * bw];
                for x in 0..bw {
                    let d0 = b0[x] - (alpha_fit[0] * a0[x] + beta_fit[0]);
                    let d1 = b1[x] - (alpha_fit[1] * a1[x] + beta_fit[1]);
                    let d2 = b2[x] - (alpha_fit[2] * a2[x] + beta_fit[2]);
                    err_row[x] = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
                }
                for (c, &e) in tone_combined_err[y * bw..].iter_mut().zip(err_row.iter()) {
                    *c = if e > *c { e } else { *c };
                }
            }
            let t_ce = worst_cell_mean(&layer_err, bw, bh, cell);
            worst_tone_cell_err = worst_tone_cell_err.max(t_ce);
        }
    }

    let mut max_err = combined_err.iter().copied().fold(0.0f32, f32::max);
    // The border of `m` pixels, where the winning shift stays inside B.
    for y in 0..hu {
        let Some(by) = y.checked_add_signed(dy).filter(|&v| v < hu) else {
            continue;
        };
        let inner = (m..hu - m).contains(&y);
        for x in (0..wu).filter(|x| !inner || !(m..wu - m).contains(x)) {
            let Some(bx) = x.checked_add_signed(dx).filter(|&v| v < wu) else {
                continue;
            };
            let (pa, pb) = (y * wu + x, by * wu + bx);
            for (xa, yb) in la.iter().zip(lb) {
                let e: f32 = (0..3).map(|c| (yb.0[c][pb] - xa.0[c][pa]).powi(2)).sum();
                max_err = max_err.max(e.sqrt());
            }
        }
    }
    let p99 = percentile(&mut combined_err, 99.0);
    let (tone_mean, tone_p99, tone_max, tone_cell_err) = if tiny {
        (best_mean as f32, p99, max_err, worst_cell_err)
    } else {
        let t_sum: f64 = tone_combined_err.iter().map(|&e| f64::from(e)).sum();
        let t_max = tone_combined_err.iter().copied().fold(0.0f32, f32::max);
        let t_p99 = percentile(&mut tone_combined_err, 99.0);
        ((t_sum / n_f) as f32, t_p99, t_max, worst_tone_cell_err)
    };
    FrameMetrics {
        mean: best_mean as f32,
        p99,
        max: max_err,
        cell_err: worst_cell_err,
        cell_bias: worst_cell_bias,
        glob_bias: worst_glob_bias,
        shift: (dx as i8, dy as i8),
        tone_mean,
        tone_p99,
        tone_max,
        tone_cell_err,
        grad_cos: if min_grad_cos.is_finite() {
            min_grad_cos
        } else {
            0.0
        },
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
        tone_mean: a.tone_mean.max(b.tone_mean),
        tone_p99: a.tone_p99.max(b.tone_p99),
        tone_max: a.tone_max.max(b.tone_max),
        tone_cell_err: a.tone_cell_err.max(b.tone_cell_err),
        grad_cos: a.grad_cos.min(b.grad_cos),
    }
}

/// How a Yellow pair qualified as [`PairClass::NearIdentical`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NearIdenticalKind {
    /// Raw Oklab error is small and uniform (compression, downscale, or subtle contrast).
    Raw,
    /// Residual Oklab error after clamped global affine tone-fit is small and uniform
    /// (global contrast / gamma / optimizer color shift).
    ToneFit,
}

/// Evaluates whether same-frame Oklab metrics belong in Yellow [`PairClass::NearIdentical`]
/// (never loosens Green; shared by [`verify_pair`] and
/// [`crate::session::StoredYellowAlert::category`]).
#[must_use]
pub(crate) fn classify_near_identical(m: &FrameMetrics) -> Option<NearIdenticalKind> {
    let rat = m.cell_err / m.mean.max(1e-4);
    let mp = m.max / m.p99.max(1e-4);
    let gb_r = m.glob_bias / m.cell_err.max(1e-4);
    let cb_r = m.cell_bias / m.cell_err.max(1e-4);

    // Micro/localized artwork spike (glasses, mouth, watermark, signature, text, patch):
    // explicitly blocked from `NearIdentical` so tiny visual differences always land in `Variant`.
    let micro_spike = m.max >= 0.18 && mp >= 3.5 && m.mean <= 0.03 && gb_r <= 0.35;
    let micro_cell = m.cell_err >= 0.012
        && m.mean <= 0.015
        && rat >= 6.0
        && m.max >= 0.10
        && mp >= 2.5
        && gb_r <= 0.25;
    // Green in every other way: the one visible change is the reason it is here.
    let green_but_one_spot = m.max >= DEFAULT_GREEN_PIXEL_MAX
        && m.cell_err <= DEFAULT_GREEN_CELL_ERR
        && m.cell_bias <= DEFAULT_GREEN_CELL_BIAS;
    if micro_spike || micro_cell || green_but_one_spot {
        return None;
    }

    // No visible difference anywhere: how concentrated it is (`rat`, `cb_r`) says nothing then.
    let imperceptible = m.max < 0.05 && m.cell_err <= 0.006;

    let raw_near = m.max < 0.20
        && m.p99 <= 0.15
        && (imperceptible
            || (m.cell_err <= 0.025
                && (rat < 6.0
                    || (m.max < 0.09 && m.cell_err <= 0.015 && cb_r < 0.72 && rat < 11.0)))
            || (m.cell_err <= 0.045
                && m.mean <= 0.035
                && (rat < 3.5 || (m.max < 0.12 && mp < 2.2 && rat < 10.0)))
            || (m.cell_err <= 0.075 && m.mean <= 0.065 && rat < 2.2 && (m.p99 - m.mean) <= 0.08));
    if raw_near {
        return Some(NearIdenticalKind::Raw);
    }

    let t_rat = m.tone_cell_err / m.tone_mean.max(1e-4);
    let t_mp = m.tone_max / m.tone_p99.max(1e-4);
    let tone_near = m.tone_max < 0.20
        && m.tone_p99 <= 0.12
        && m.tone_cell_err <= 0.045
        && m.tone_mean <= 0.030
        && (t_rat < 3.5 || (m.tone_max < 0.12 && t_mp < 2.2 && t_rat < 10.0))
        && !(m.tone_max >= 0.18 && t_mp >= 3.5);
    if tone_near {
        return Some(NearIdenticalKind::ToneFit);
    }

    None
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
    verify_pair_cached(input, None, None, &mut None, opts)
}

/// Internal entry point used by [`verify_candidates`] to share the [`ImageCache`] of each image
/// across pairs inside a thumbnail batch, and the resized Oklab layers of image A (`lab_a`: `None` before
/// the first pair of that image) across its consecutive pairs.
#[must_use]
pub(crate) fn verify_pair_cached(
    input: &PairInput<'_>,
    cache_a: Option<&ImageCache>,
    cache_b: Option<&ImageCache>,
    lab_a: &mut LabCache,
    opts: &VerifyOptions,
) -> PairVerdict {
    let fa = input.feat_a;
    let fb = input.feat_b;
    let blocking = fa.attrs.blocking_diffs(&fb.attrs);
    let (mut orient, phash_best8, _) = choose_orientation(fa, fb);
    let mut ar_log = aspect_log_diff(fa.width, fa.height, fb.width, fb.height, orient) as f32;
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
            geom: None,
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
            geom: None,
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
        let tb0_rot = oriented(tb0, orient);
        let caches = [cache_a, cache_b.filter(|_| orient == 0)];
        let mut m = compare_frame_cached(ta0, &tb0_rot, alpha, tiny, lab_a, caches);
        if fa.attrs.frames > 1
            && fb.attrs.frames > 1
            && ta_list.len() == tb_list.len()
            && ta_list.len() > 1
        {
            for (xa, xb) in ta_list.iter().skip(1).zip(tb_list.iter().skip(1)) {
                let xb_rot = oriented(xb, orient);
                let m2 = compare_frame(xa, &xb_rot, alpha, tiny);
                m = max_frame_metrics(m, m2);
            }
        }
        frame_metrics = Some(m);
    }

    // If `choose_orientation` proposed a non-identity rotation/mirror from pHash+dHash, only keep
    // it when Oklab actually confirms the rotated match (`cell_err <= yellow_rotated_cell_err_max`).
    // Otherwise reset to upright (`orient = 0`) so burst/similar photos are never shown or diffed
    // upside-down/mirrored.
    if orient != 0 && !frame_metrics.is_some_and(|m| m.cell_err <= opts.yellow_rotated_cell_err_max)
    {
        orient = 0;
        ar_log = aspect_log_diff(fa.width, fa.height, fb.width, fb.height, 0) as f32;
        frame_metrics = if f64::from(ar_log) <= FRAME_AR_LOG_TOL
            && let (Some(ta_list), Some(tb_list)) = (input.thumbs_a, input.thumbs_b)
            && let (Some(ta0), Some(tb0)) = (ta_list.first(), tb_list.first())
        {
            let mut m = compare_frame_cached(ta0, tb0, alpha, tiny, lab_a, [cache_a, cache_b]);
            if fa.attrs.frames > 1
                && fb.attrs.frames > 1
                && ta_list.len() == tb_list.len()
                && ta_list.len() > 1
            {
                for (xa, xb) in ta_list.iter().skip(1).zip(tb_list.iter().skip(1)) {
                    m = max_frame_metrics(m, compare_frame(xa, xb, alpha, tiny));
                }
            }
            Some(m)
        } else {
            None
        };
    }

    if let Some(m) = frame_metrics
        && blocking.is_empty()
        && orient == 0
    {
        let all_frames_verified = if fa.attrs.frames > 1 || fb.attrs.frames > 1 {
            input
                .thumbs_a
                .is_some_and(|ta| ta.len() == fa.attrs.frames as usize)
                && input
                    .thumbs_b
                    .is_some_and(|tb| tb.len() == fb.attrs.frames as usize)
                && fa.attrs.frames == fb.attrs.frames
        } else {
            true
        };
        let green_ok = if tiny {
            m.max <= opts.tiny_green_max && m.mean <= opts.tiny_green_mean
        } else {
            m.cell_err <= opts.green_cell_err_max
                && m.cell_bias <= opts.green_cell_bias_max
                && m.max < opts.green_pixel_max
        };
        if green_ok && all_frames_verified {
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
                geom: None,
                reasons,
            };
        }
        if green_ok && !all_frames_verified {
            reasons.push("unverified_multiframe".into());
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
                && (input.sscd_cosine.is_some_and(|c| c >= 0.55)
                    || (input.sscd_cosine.is_none() && phash_best8 <= opts.yellow_phash8_max))
        }
    };
    let crop = if run_crop
        && let (Some(ta_list), Some(tb_list)) = (input.thumbs_a, input.thumbs_b)
        && let (Some(ta0), Some(tb0)) = (ta_list.first(), tb_list.first())
    {
        let tb0_rot = oriented(tb0, orient);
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
            geom: None,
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
            geom: None,
            reasons,
        };
    }

    if sim_yellow {
        let same_frame = f64::from(ar_log) <= FRAME_AR_LOG_TOL && orient == 0;
        // `Frames` (animated vs still), `BitDepth` (16-bit vs 8-bit), and `Hdr` never classify as
        // `NearIdentical` so lossy/static copies never look interchangeable with masters.
        // `ColorProfile` (e.g. Display P3 ICC vs sRGB) and visually-opaque `Alpha` (verified over
        // BOTH black and white backgrounds in `compare_frame`) may classify as Yellow
        // `NearIdentical` (still strictly blocked from `Green` above).
        let has_hard_block = blocking
            .iter()
            .any(|b| !matches!(b, GreenBlock::ColorProfile | GreenBlock::Alpha));
        // Near-identical: same frame, no hard blocking attrs, no local spikes, uniform
        // compression / downscale / subtle contrast or clamped global affine tone-fit match.
        let near_kind = if same_frame && !has_hard_block && !tiny {
            frame_metrics.as_ref().and_then(classify_near_identical)
        } else {
            None
        };
        let is_near_identical = near_kind.is_some();
        // Variant: proven structurally rather than by loose color mean or global SSCD alone:
        // 1) Same-frame aligned lineart/edges (`grad_cos >= 0.35`, `mean <= 0.22`);
        // 2) Geometric keypoint RANSAC proof (handles crops, zooms, borders, speech bubbles,
        //    signatures, slight shifts, and outfit/bg edits with 16+ spatially spread inliers);
        // 3) Same native pixels blocked from Green (`BitDepth`/`Frames`/`Hdr`), or ultra-high SSCD
        //    (`>= 0.90`) fallback for corner-less flat/minimalist artwork.
        let same_frame_aligned = same_frame
            && frame_metrics
                .is_some_and(|m| m.grad_cos >= DEFAULT_VARIANT_GRAD_COS_MIN && m.mean <= 0.22);
        let geom = if !is_near_identical
            && !is_same_px
            && !same_frame_aligned
            && !tiny
            && let (Some(ta_list), Some(tb_list)) = (input.thumbs_a, input.thumbs_b)
            && let (Some(ta0), Some(tb0)) = (ta_list.first(), tb_list.first())
        {
            let owned_a;
            let ka: &KeypointSet = if let Some(c) = cache_a {
                c.keypoints.get_or_init(|| geom::extract_keypoints(ta0))
            } else {
                owned_a = geom::extract_keypoints(ta0);
                &owned_a
            };
            let owned_b;
            let kb: &KeypointSet = if orient == 0
                && let Some(c) = cache_b
            {
                c.keypoints.get_or_init(|| geom::extract_keypoints(tb0))
            } else {
                let tb0_rot = oriented(tb0, orient);
                owned_b = geom::extract_keypoints(&tb0_rot);
                &owned_b
            };
            let mut found = geom::match_keypoints(ka, kb);
            // Few points can come from a shared frame, logo or template: look at the pixels too.
            let aligned = frame_metrics.is_some_and(|m| m.cell_err <= 0.20 || m.grad_cos >= 0.50);
            if let Some(g) = found.as_mut()
                && g.is_confirmed()
                && g.inliers < geom::STRONG_GEOM_INLIERS
                && orient == 0
                && !aligned
            {
                g.same = geom::overlap_same(ta0, tb0, g);
            }
            found
        } else {
            None
        };
        let geom_confirmed = geom.is_some_and(|g| g.is_confirmed() && !g.differs());
        let high_sscd_fallback = input
            .sscd_cosine
            .is_some_and(|c| c >= DEFAULT_VARIANT_SSCD_FALLBACK);
        let is_variant = !is_near_identical
            && (is_same_px || same_frame_aligned || geom_confirmed || high_sscd_fallback);
        let class = if let Some(kind) = near_kind {
            if let Some(m) = frame_metrics {
                match kind {
                    NearIdenticalKind::Raw => reasons.push(format!(
                        "near_identical(cell_err={:.4},bias={:.4})",
                        m.cell_err, m.cell_bias
                    )),
                    NearIdenticalKind::ToneFit => reasons.push(format!(
                        "near_identical(tone_err={:.4},raw={:.4})",
                        m.tone_cell_err, m.cell_err
                    )),
                }
            }
            PairClass::NearIdentical
        } else if is_variant {
            if geom_confirmed && let Some(g) = geom {
                reasons.push(format!("variant(geom={},scale={:.2})", g.inliers, g.scale));
            } else if same_frame_aligned && let Some(m) = frame_metrics {
                reasons.push(format!(
                    "variant(cell_err={:.4},grad={:.2})",
                    m.cell_err, m.grad_cos
                ));
            } else if is_same_px {
                reasons.push("same_pixels".into());
            } else if let Some(cos) = input.sscd_cosine {
                reasons.push(format!("variant(sscd={cos:.3})"));
            }
            PairClass::Variant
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
            geom,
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
        geom: None,
        reasons,
    }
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
    fn cbrt_is_correctly_rounded() {
        assert_eq!(cbrt(0.0), 0.0);
        // Every 997th normal f32 up to 1.5.
        for bits in (f32::MIN_POSITIVE.to_bits()..=1.5f32.to_bits()).step_by(997) {
            let x = f32::from_bits(bits);
            assert_eq!(cbrt(x), f64::from(x).cbrt() as f32, "cbrt({x:e})");
        }
    }

    #[test]
    fn percentile_matches_a_full_sort() {
        let mut state = 0x9e37_79b9_u32;
        for n in [1usize, 2, 7, 100, 5_000] {
            // Zeros, repeated values and several orders of magnitude.
            let values: Vec<f32> = (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let v = (state >> 20) as f32 / 4096.0;
                    if v < 0.2 { 0.0 } else { v * v * v }
                })
                .collect();
            let mut sorted = values.clone();
            sorted.sort_unstable_by(f32::total_cmp);
            for q in [0.0, 50.0, 99.0, 100.0] {
                let at = (q / 100.0) * (n - 1) as f64;
                let (lo, hi) = (at.floor() as usize, (at.floor() as usize + 1).min(n - 1));
                let frac = (at - lo as f64) as f32;
                let want = sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
                assert_eq!(percentile(&mut values.clone(), q), want, "n {n} q {q}");
            }
        }
    }

    /// Ten 512 px images, each paired with the next two: with the smallest budget only a few fit
    /// in a batch, but the ones the next batch needs stay in memory and are not decoded again.
    #[test]
    fn small_batches_decode_each_image_once_and_change_no_verdict() {
        use crate::knn::CandidateSources;
        use std::sync::atomic::AtomicBool;

        let mut fs = crate::scan::MemFs::default();
        let mut images = Vec::new();
        for i in 0..10u8 {
            let mut img = make_pattern(512, 512);
            for px in img
                .rgba
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .take(9_000 * usize::from(i))
            {
                px[0] = px[0].wrapping_add(90);
            }
            let mut png = Vec::new();
            image::ImageEncoder::write_image(
                image::codecs::png::PngEncoder::new(&mut png),
                &img.rgba,
                512,
                512,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
            // The hash order is not the path order.
            let path = std::path::PathBuf::from(format!(r"C:\lib\{i}.png"));
            fs.put(&path, &png, 0, None);
            images.push((
                [i.wrapping_mul(77); 32],
                path,
                features_from(&img, GreenAttrs::default()),
            ));
        }
        let reps: std::collections::HashMap<[u8; 32], VerifyRep<'_>> = images
            .iter()
            .map(|(h, path, features)| {
                (
                    *h,
                    VerifyRep {
                        path,
                        kind: Kind::Png,
                        features,
                    },
                )
            })
            .collect();
        let mut candidates = Vec::new();
        for i in 0..images.len() {
            for j in (i + 1..images.len()).take(2) {
                let (a, b) = if images[i].0 < images[j].0 {
                    (i, j)
                } else {
                    (j, i)
                };
                candidates.push(crate::knn::CandidatePair {
                    hash_a: images[a].0,
                    hash_b: images[b].0,
                    rep_a: Arc::from(images[a].1.as_path()),
                    rep_b: Arc::from(images[b].1.as_path()),
                    sscd_cosine: Some(0.9),
                    sscd_csls: None,
                    phash_best8: 10,
                    phash_orient: 0,
                    sources: CandidateSources {
                        from_sscd: true,
                        from_phash: false,
                    },
                });
            }
        }
        let run = |thumb_budget_bytes: usize| {
            verify_candidates(
                &fs,
                &candidates,
                &reps,
                &VerifyContext {
                    opts: &VerifyOptions {
                        thumb_budget_bytes,
                        ..VerifyOptions::default()
                    },
                    read_opts: &crate::read::ReadOptions::default(),
                    decode_threads: 2,
                    cancel: &AtomicBool::new(false),
                    progress: None,
                },
            )
        };
        let (small, large) = (run(0), run(DEFAULT_THUMB_BUDGET_BYTES));
        assert_eq!(small.verdicts.len(), candidates.len());
        assert!(small.verdicts.iter().all(|v| v.frame.is_some()));
        assert_eq!(small.verdicts, large.verdicts);
        assert_eq!(large.stats.thumbs_decoded, 10);
        assert_eq!(small.stats.thumbs_decoded, 10);
    }

    #[test]
    fn cell_sums_have_the_bits_of_a_full_integral_image() {
        for (bw, bh, cell) in [
            (1, 1, 4),
            (5, 3, 4),
            (37, 23, 4),
            (64, 64, 8),
            (101, 67, 31),
        ] {
            let mut state = 0x9e37_79b9_u32;
            let err: Vec<f32> = (0..bw * bh)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 8) as f32 * 1e-7
                })
                .collect();
            let (cw, ch) = (cell.min(bw), cell.min(bh));
            let mut full = vec![vec![0.0f64; bw + 1]; bh + 1];
            for y in 0..bh {
                let mut run = 0.0f64;
                for x in 0..bw {
                    run += f64::from(err[y * bw + x]);
                    full[y + 1][x + 1] = full[y][x + 1] + run;
                }
            }
            let mut want = Vec::new();
            for y in cell_starts(bh, ch) {
                for x in cell_starts(bw, cw) {
                    let (y1, x1) = (y + ch, x + cw);
                    want.push((full[y1][x1] - full[y][x1] - full[y1][x] + full[y][x]).to_bits());
                }
            }
            let grid = CellSums::new(bw, bh, cw, ch, |y, x| [f64::from(err[y * bw + x])]);
            let mut got = Vec::new();
            grid.for_each_cell(bw, bh, cw, ch, |[s]| got.push(s.to_bits()));
            assert_eq!(got, want, "{bw}x{bh} cell {cell}");
            assert_eq!(grid.total()[0].to_bits(), full[bh][bw].to_bits());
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
    fn a_small_strong_change_is_a_variant_wherever_it_is() {
        let base = make_pattern(512, 384);
        let feat = features_from(&base, GreenAttrs::default());
        // A thin line that moved, inside the frame and in the border that the shift leaves out.
        for (x0, y0) in [(250, 180), (300, 0)] {
            let mut b = base.clone();
            for x in x0..x0 + 6 {
                let i = (y0 * 512 + x) * 4;
                for c in &mut b.rgba[i..i + 3] {
                    *c = if x % 2 == 0 {
                        c.saturating_add(90)
                    } else {
                        c.saturating_sub(90)
                    };
                }
            }
            let m = compare_frame(&base, &b, false, false);
            assert!(m.cell_err <= DEFAULT_GREEN_CELL_ERR && m.cell_bias <= DEFAULT_GREEN_CELL_BIAS);
            let v = verify_pair(
                &PairInput {
                    hash_a: [1; 32],
                    hash_b: [2; 32],
                    rep_a: Arc::from(Path::new(r"F:\a.png")),
                    rep_b: Arc::from(Path::new(r"F:\b.png")),
                    feat_a: &feat,
                    feat_b: &features_from(&b, GreenAttrs::default()),
                    thumbs_a: Some(std::slice::from_ref(&base)),
                    thumbs_b: Some(std::slice::from_ref(&b)),
                    sscd_cosine: Some(0.99),
                    sscd_csls: None,
                    native_same_pixels: false,
                },
                &VerifyOptions::default(),
            );
            assert_eq!(v.certainty, Certainty::Yellow, "mark at {x0},{y0}: {m:?}");
            assert_eq!(v.class, PairClass::Variant, "mark at {x0},{y0}: {m:?}");
        }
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
        // Bidirectional check: even when the caller guesses the wrong direction (`a_is_larger = false`,
        // e.g. when a crop was upscaled to a larger pixel resolution than the full image),
        // `register_crop` must automatically try the reverse direction and locate the crop.
        let m_rev = register_crop(&big, &crop_img, false, false).expect("reverse crop match");
        assert!(m_rev.a_is_larger);
        assert!(
            m_rev.ncc >= 0.95,
            "expected reverse high NCC, got {m_rev:?}"
        );
        assert!(
            m_rev.cell_err <= DEFAULT_CROP_CELL_ERR_MAX,
            "expected low reverse Oklab error, got {m_rev:?}"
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
        assert_eq!(v.class, PairClass::Variant);
        assert_eq!(v.blocking_attrs, [GreenBlock::BitDepth]);
    }

    #[test]
    fn multiframe_unverified_frames_never_become_green() {
        let img = make_pattern(64, 64);
        let attrs = GreenAttrs {
            frames: 5,
            ..GreenAttrs::default()
        };
        let fa = features_from(&img, attrs);
        let fb = features_from(&img, attrs);
        let two_thumbs = [img.clone(), img.clone()];
        let v_partial = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [2; 32],
                rep_a: Arc::from(Path::new(r"F:\a.gif")),
                rep_b: Arc::from(Path::new(r"F:\b.gif")),
                feat_a: &fa,
                feat_b: &fb,
                thumbs_a: Some(&two_thumbs),
                thumbs_b: Some(&two_thumbs),
                sscd_cosine: Some(0.99),
                sscd_csls: Some(0.95),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_partial.certainty, Certainty::Yellow);
        assert!(
            v_partial
                .reasons
                .iter()
                .any(|r| r == "unverified_multiframe")
        );

        let five_thumbs = [img.clone(), img.clone(), img.clone(), img.clone(), img];
        let v_full = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [2; 32],
                rep_a: Arc::from(Path::new(r"F:\a.gif")),
                rep_b: Arc::from(Path::new(r"F:\b.gif")),
                feat_a: &fa,
                feat_b: &fb,
                thumbs_a: Some(&five_thumbs),
                thumbs_b: Some(&five_thumbs),
                sscd_cosine: Some(0.99),
                sscd_csls: Some(0.95),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_full.certainty, Certainty::Green);
        assert_eq!(v_full.class, PairClass::Reencoded);
    }

    #[test]
    fn compare_frame_and_register_crop_handle_malformed_buffers() {
        let truncated = RgbaImage {
            width: 32,
            height: 32,
            rgba: vec![0u8; 10],
        };
        let zero = RgbaImage {
            width: 0,
            height: 16,
            rgba: Vec::new(),
        };
        let overflow = RgbaImage {
            width: u32::MAX,
            height: u32::MAX,
            rgba: vec![0u8; 4],
        };
        let m1 = compare_frame(&truncated, &truncated, false, false);
        assert!(m1.cell_err >= 9.0);
        let m2 = compare_frame(&zero, &truncated, true, true);
        assert!(m2.cell_err >= 9.0);
        let m3 = compare_frame(&overflow, &truncated, false, false);
        assert!(m3.cell_err >= 9.0);
        assert!(register_crop(&truncated, &truncated, false, true).is_none());
        assert!(register_crop(&overflow, &truncated, false, true).is_none());
    }

    #[test]
    fn imperceptible_concentrated_difference_is_near_identical() {
        // Recompressed copy, equal almost everywhere: `cell_err / mean` is 10 with nothing to see.
        let copy = FrameMetrics {
            mean: 0.000_43,
            p99: 0.006_71,
            max: 0.036_96,
            cell_err: 0.004_29,
            cell_bias: 0.003_84,
            glob_bias: 0.000_06,
            shift: (0, 0),
            tone_mean: 0.000_5,
            tone_p99: 0.006_58,
            tone_max: 0.036_98,
            tone_cell_err: 0.004_24,
            grad_cos: 0.999_97,
        };
        assert_eq!(classify_near_identical(&copy), Some(NearIdenticalKind::Raw));
        // Same shape with a visible point or a stronger cell: a small local edit.
        for edit in [
            FrameMetrics {
                max: 0.12,
                tone_max: 0.12,
                ..copy
            },
            FrameMetrics {
                cell_err: 0.009,
                cell_bias: 0.008,
                tone_cell_err: 0.009,
                ..copy
            },
        ] {
            assert_eq!(classify_near_identical(&edit), None);
        }
    }

    #[test]
    fn near_identical_and_local_variant_classes_separate_from_green_and_edited() {
        let w = 128u32;
        let h = 128u32;
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                base[i] = ((x * 2 + y) % 200 + 20) as u8;
                base[i + 1] = ((x + y * 2) % 200 + 20) as u8;
                base[i + 2] = ((x * 3 + y) % 180 + 30) as u8;
                base[i + 3] = 255;
            }
        }
        let img_a = RgbaImage {
            width: w,
            height: h,
            rgba: base.clone(),
        };

        // 1. Subtle global contrast/compression shift (+4 on RGB) -> NearIdentical (still Yellow).
        let mut near_rgba = base.clone();
        for px in near_rgba.as_chunks_mut::<4>().0 {
            px[0] = px[0].saturating_add(4);
            px[1] = px[1].saturating_add(4);
            px[2] = px[2].saturating_add(4);
        }
        let img_near = RgbaImage {
            width: w,
            height: h,
            rgba: near_rgba,
        };

        // 2. Crisp localized edit (16x24 bright magenta bar in center) -> Variant (Yellow).
        let mut var_rgba = base.clone();
        for y in 52..76 {
            for x in 56..72 {
                let i = ((y * w + x) * 4) as usize;
                var_rgba[i] = 255;
                var_rgba[i + 1] = 20;
                var_rgba[i + 2] = 220;
            }
        }
        let img_var = RgbaImage {
            width: w,
            height: h,
            rgba: var_rgba,
        };

        // 3. Broad global color grade (+45 on red, -30 on blue) -> Edited (NOT Variant/NearIdentical).
        let mut edit_rgba = base;
        for px in edit_rgba.as_chunks_mut::<4>().0 {
            px[0] = px[0].saturating_add(45);
            px[2] = px[2].saturating_sub(30);
        }
        let img_edit = RgbaImage {
            width: w,
            height: h,
            rgba: edit_rgba,
        };

        let fa = features_from(&img_a, GreenAttrs::default());
        let fn_near = features_from(&img_near, GreenAttrs::default());
        let fn_var = features_from(&img_var, GreenAttrs::default());
        let fn_edit = features_from(&img_edit, GreenAttrs::default());
        let ta = [img_a];
        let tn = [img_near];
        let tv = [img_var];
        let te = [img_edit];

        let v_near = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [2; 32],
                rep_a: Arc::from(Path::new(r"F:\a.png")),
                rep_b: Arc::from(Path::new(r"F:\near.jpg")),
                feat_a: &fa,
                feat_b: &fn_near,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&tn),
                sscd_cosine: Some(0.98),
                sscd_csls: Some(0.95),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_near.certainty, Certainty::Yellow);
        assert_eq!(v_near.class, PairClass::NearIdentical);

        let v_var = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [3; 32],
                rep_a: Arc::from(Path::new(r"F:\a.png")),
                rep_b: Arc::from(Path::new(r"F:\var.png")),
                feat_a: &fa,
                feat_b: &fn_var,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&tv),
                sscd_cosine: Some(0.92),
                sscd_csls: Some(0.88),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_var.certainty, Certainty::Yellow);
        assert_eq!(v_var.class, PairClass::Variant);

        let v_edit = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [4; 32],
                rep_a: Arc::from(Path::new(r"F:\a.png")),
                rep_b: Arc::from(Path::new(r"F:\edit.png")),
                feat_a: &fa,
                feat_b: &fn_edit,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&te),
                sscd_cosine: Some(0.90),
                sscd_csls: Some(0.85),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_edit.certainty, Certainty::Yellow);
        assert_eq!(v_edit.class, PairClass::Variant);

        // 4. Unconfirmed pHash-chosen rotation (e.g. rotated hash matches closer, but pixel error
        // stays huge > 0.08) must reset `orient` back to 0 and classify as `Similar`, never
        // flipping B upside down in the comparer or emitting false `Edited`.
        let mut flipped_diff = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                flipped_diff[i] = 240u8.saturating_sub(((x + y) % 180) as u8);
                flipped_diff[i + 1] = ((x * 5) % 200) as u8;
                flipped_diff[i + 2] = 30;
                flipped_diff[i + 3] = 255;
            }
        }
        let img_other = RgbaImage {
            width: w,
            height: h,
            rgba: flipped_diff,
        };
        let mut fo = features_from(&img_other, GreenAttrs::default());
        // Force choose_orientation to pick orient = 2 (Rot180) on pHash/dHash while pixels do not match.
        fo.phash8[2] = fa.phash8[0];
        fo.dhash8[2] = fa.dhash8[0];
        let to = [img_other];
        let v_unconf = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [5; 32],
                rep_a: Arc::from(Path::new(r"F:\a.png")),
                rep_b: Arc::from(Path::new(r"F:\burst.jpg")),
                feat_a: &fa,
                feat_b: &fo,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&to),
                sscd_cosine: Some(0.65),
                sscd_csls: Some(0.60),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_unconf.certainty, Certainty::Yellow);
        assert_eq!(v_unconf.class, PairClass::Similar);
        assert_eq!(v_unconf.orient, 0);

        // 5. Micro localized facial/accessory edit (tiny 4x4 bright spot inside 128x128 so 16x16
        // cell_err stays small ~0.015-0.025, mimicking glasses or mouth open/closed) must classify
        // as `Variant`, NEVER `NearIdentical`.
        let mut micro_rgba = ta[0].rgba.clone();
        for y in 60..64 {
            for x in 60..64 {
                let i = ((y * w + x) * 4) as usize;
                micro_rgba[i] = 255;
                micro_rgba[i + 1] = 250;
                micro_rgba[i + 2] = 20;
            }
        }
        let img_micro = RgbaImage {
            width: w,
            height: h,
            rgba: micro_rgba,
        };
        let fm = features_from(&img_micro, GreenAttrs::default());
        let tm = [img_micro];
        let v_micro = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [6; 32],
                rep_a: Arc::from(Path::new(r"F:\a.png")),
                rep_b: Arc::from(Path::new(r"F:\glasses.png")),
                feat_a: &fa,
                feat_b: &fm,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&tm),
                sscd_cosine: Some(0.99),
                sscd_csls: Some(0.96),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_micro.certainty, Certainty::Yellow);
        assert_eq!(v_micro.class, PairClass::Variant);

        // 6. Display-P3 vs sRGB (`GreenBlock::ColorProfile`) with matching pixels/subtle
        // compression stays strictly `Certainty::Yellow` (never Green!) and classifies as
        // `NearIdentical` instead of falling into `Similar`.
        let mut f_p3 = features_from(&tn[0], GreenAttrs::default());
        f_p3.attrs.color_profile = crate::header::ColorProfile::NonSrgb([1; 8]);
        let v_prof = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [7; 32],
                rep_a: Arc::from(Path::new(r"F:\srgb.jpg")),
                rep_b: Arc::from(Path::new(r"F:\p3.png")),
                feat_a: &fa,
                feat_b: &f_p3,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&tn),
                sscd_cosine: Some(0.996),
                sscd_csls: Some(0.95),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_prof.certainty, Certainty::Yellow);
        assert_eq!(v_prof.class, PairClass::NearIdentical);
        assert_eq!(v_prof.blocking_attrs, [GreenBlock::ColorProfile]);
    }

    #[test]
    fn affine_tone_fit_promotes_global_contrast_while_blocking_recolors_and_bg_swaps() {
        let (w, h) = (128u32, 128u32);
        let base = make_pattern(w, h);
        let fa = features_from(&base, GreenAttrs::default());
        let ta = [base];

        // 1. Global contrast/optimizer curve (compressed dynamic range + slight lift) fails raw
        // Green and raw NearIdentical (`max > 0.20` or `cell_err > 0.05`), but clamped affine
        // Oklab tone-fit collapses residuals and classifies as Yellow `NearIdentical`.
        let contrast_rgba: Vec<u8> = ta[0]
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| {
                let curve = |v: u8| ((f32::from(v) * 0.80 + 26.0).clamp(0.0, 255.0)) as u8;
                [curve(px[0]), curve(px[1]), curve(px[2]), px[3]]
            })
            .collect();
        let img_contrast = RgbaImage {
            width: w,
            height: h,
            rgba: contrast_rgba,
        };
        let fc = features_from(&img_contrast, GreenAttrs::default());
        let tc = [img_contrast];
        let v_contrast = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [2; 32],
                rep_a: Arc::from(Path::new(r"F:\orig.png")),
                rep_b: Arc::from(Path::new(r"F:\opt.jpg")),
                feat_a: &fa,
                feat_b: &fc,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&tc),
                sscd_cosine: Some(0.98),
                sscd_csls: Some(0.95),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_contrast.certainty, Certainty::Yellow);
        assert_eq!(v_contrast.class, PairClass::NearIdentical);
        let m_c = v_contrast.frame.expect("frame metrics");
        assert!(
            m_c.tone_cell_err < m_c.cell_err,
            "tone-fit should reduce global contrast residual: raw={} tone={}",
            m_c.cell_err,
            m_c.tone_cell_err
        );

        // 2. Grayscale conversion is a real color variant: clamped `alpha in [0.80, 1.25]` must
        // NOT collapse chroma to zero, keeping it strictly in `Variant`.
        let gray_rgba: Vec<u8> = ta[0]
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| {
                let y = (0.299 * f32::from(px[0])
                    + 0.587 * f32::from(px[1])
                    + 0.114 * f32::from(px[2])) as u8;
                [y, y, y, px[3]]
            })
            .collect();
        let img_gray = RgbaImage {
            width: w,
            height: h,
            rgba: gray_rgba,
        };
        let fg = features_from(&img_gray, GreenAttrs::default());
        let tg = [img_gray];
        let v_gray = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [3; 32],
                rep_a: Arc::from(Path::new(r"F:\orig.png")),
                rep_b: Arc::from(Path::new(r"F:\gray.png")),
                feat_a: &fa,
                feat_b: &fg,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&tg),
                sscd_cosine: Some(0.94),
                sscd_csls: Some(0.90),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_gray.certainty, Certainty::Yellow);
        assert_eq!(v_gray.class, PairClass::Variant);

        // 3. Background color swap (top half tinted cyan) must stay `Variant` even under tone-fit.
        let mut bg_rgba = ta[0].rgba.clone();
        for y in 0..(h / 2) {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                bg_rgba[i] = bg_rgba[i].saturating_sub(90);
                bg_rgba[i + 2] = bg_rgba[i + 2].saturating_add(90);
            }
        }
        let img_bg = RgbaImage {
            width: w,
            height: h,
            rgba: bg_rgba,
        };
        let fb = features_from(&img_bg, GreenAttrs::default());
        let tb = [img_bg];
        let v_bg = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [4; 32],
                rep_a: Arc::from(Path::new(r"F:\orig.png")),
                rep_b: Arc::from(Path::new(r"F:\bg.png")),
                feat_a: &fa,
                feat_b: &fb,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&tb),
                sscd_cosine: Some(0.92),
                sscd_csls: Some(0.88),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_bg.certainty, Certainty::Yellow);
        assert_eq!(v_bg.class, PairClass::Variant);
    }

    #[test]
    fn geometric_ransac_promotes_cropped_variants_and_rejects_dark_bg_false_positives() {
        // Rich textured canvas with sharp multi-scale corners (mimics lineart/detailed art).
        let (w, h) = (256u32, 256u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let gx = ((x / 16) + (y / 24)) % 2;
                let diag = ((x + 2 * y) / 13) % 3;
                let spot = u8::from((x.wrapping_mul(37) ^ y.wrapping_mul(59)) % 19 == 0);
                let r = (30 + gx * 90 + diag * 35 + u32::from(spot) * 80).min(255) as u8;
                let g = (40 + ((x * 3 + y * 5) % 140) + u32::from(spot) * 60).min(255) as u8;
                let b = (50 + ((x ^ y) % 150)).min(255) as u8;
                rgba[i] = r;
                rgba[i + 1] = g;
                rgba[i + 2] = b;
                rgba[i + 3] = 255;
            }
        }
        let full = RgbaImage {
            width: w,
            height: h,
            rgba,
        };
        let fa = features_from(&full, GreenAttrs::default());
        let ta = [full];

        // 1. 70% x 60% crop (different aspect ratio, low SSCD = 0.72) must be proven geometrically
        // by keypoint RANSAC and classified as `Variant`, NOT `Similar`.
        let (cw, ch) = (180u32, 152u32);
        let (ox, oy) = (40u32, 52u32);
        let mut crop_rgba = Vec::with_capacity((cw * ch * 4) as usize);
        for y in 0..ch {
            let src_row = ((oy + y) * w + ox) as usize * 4;
            crop_rgba.extend_from_slice(&ta[0].rgba[src_row..src_row + (cw as usize * 4)]);
        }
        let cropped = RgbaImage {
            width: cw,
            height: ch,
            rgba: crop_rgba,
        };
        let fc = features_from(&cropped, GreenAttrs::default());
        let tc = [cropped];
        let scan_opts = VerifyOptions {
            crop_mode: CropMode::Off,
            ..VerifyOptions::default()
        };
        let v_crop = verify_pair(
            &PairInput {
                hash_a: [1; 32],
                hash_b: [2; 32],
                rep_a: Arc::from(Path::new(r"F:\full.png")),
                rep_b: Arc::from(Path::new(r"F:\crop.jpg")),
                feat_a: &fa,
                feat_b: &fc,
                thumbs_a: Some(&ta),
                thumbs_b: Some(&tc),
                sscd_cosine: Some(0.72),
                sscd_csls: Some(0.68),
                native_same_pixels: false,
            },
            &scan_opts,
        );
        assert_eq!(v_crop.certainty, Certainty::Yellow);
        assert_eq!(v_crop.class, PairClass::Variant);
        assert!(
            v_crop.geom.is_some_and(GeomMatch::is_confirmed),
            "expected geometric RANSAC confirmation on 70%x60% crop: {:?}",
            v_crop.geom
        );

        // 2. Two unrelated drawings sharing 75% solid dark background (same aspect ratio so color
        // mean <= 0.14, SSCD = 0.56) must NOT leak into `Variant` — `grad_cos ~ 0` and RANSAC
        // finds ~0 inliers -> classifies cleanly as `Similar`.
        let make_dark_subject = |is_circle: bool| -> RgbaImage {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    let inside = if is_circle {
                        let dx = x as i32 - 90;
                        let dy = y as i32 - 90;
                        dx * dx + dy * dy < 45 * 45
                    } else {
                        let dx = (x as i32 - 170).abs();
                        let dy = (y as i32 - 160).abs();
                        dx + dy < 55
                    };
                    if inside {
                        let v = if is_circle {
                            ((x.wrapping_mul(17) ^ y.wrapping_mul(29)) % 200 + 30) as u8
                        } else {
                            ((x.wrapping_mul(41).wrapping_add(y.wrapping_mul(13))) % 190 + 40) as u8
                        };
                        buf[i] = v;
                        buf[i + 1] = v.wrapping_add(40);
                        buf[i + 2] = 220u8.saturating_sub(v / 2);
                    } else {
                        buf[i] = 12;
                        buf[i + 1] = 12;
                        buf[i + 2] = 16;
                    }
                    buf[i + 3] = 255;
                }
            }
            RgbaImage {
                width: w,
                height: h,
                rgba: buf,
            }
        };
        let d1 = make_dark_subject(true);
        let d2 = make_dark_subject(false);
        let fd1 = features_from(&d1, GreenAttrs::default());
        let fd2 = features_from(&d2, GreenAttrs::default());
        let td1 = [d1];
        let td2 = [d2];
        let v_unrel = verify_pair(
            &PairInput {
                hash_a: [3; 32],
                hash_b: [4; 32],
                rep_a: Arc::from(Path::new(r"F:\char_a.jpg")),
                rep_b: Arc::from(Path::new(r"F:\char_b.jpg")),
                feat_a: &fd1,
                feat_b: &fd2,
                thumbs_a: Some(&td1),
                thumbs_b: Some(&td2),
                sscd_cosine: Some(0.56),
                sscd_csls: Some(0.52),
                native_same_pixels: false,
            },
            &VerifyOptions::default(),
        );
        assert_eq!(v_unrel.certainty, Certainty::Yellow);
        assert_eq!(v_unrel.class, PairClass::Similar);
    }
}
