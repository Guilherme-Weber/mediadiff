//! UI-agnostic image comparer engine (v2 plan, step 12):
//! - Byte-bounded LRU cache for on-demand thumbnail/preview loading (works with any UI toolkit).
//! - High-contrast Oklab visual difference heatmap (dark indigo `#1E1B4B` -> electric cyan ->
//!   bright amber/magenta; avoids green-to-red palettes) highlighting subtle pixel edits.
//! - Synchronized zoom & pan viewport slicing (`ZoomState`) and crop bounding-box overlay.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;

use crate::decode::{self, RgbaImage};
use crate::format;
use crate::paths::path_key;
use crate::verify::{self, CropMatch};

/// Default byte budget for the comparer's in-memory LRU image cache (128 MiB).
pub const DEFAULT_LRU_BYTES: usize = 128 * 1024 * 1024;

/// Hard upper bound on a single file read for interactive UI preview (128 MiB).
pub const MAX_PREVIEW_FILE_BYTES: u64 = 128 * 1024 * 1024;

/// Active display mode in the image comparer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CompareMode {
    #[default]
    SideBySide,
    BlinkA,
    BlinkB,
    DiffMap,
}

/// Synchronized zoom and pan state shared by left and right panes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoomState {
    /// Zoom multiplier (`1.0` = fit whole image, up to `8.0`).
    pub zoom: f32,
    /// Normalized viewport center X (`0.0..=1.0`, default `0.5`).
    pub center_x: f32,
    /// Normalized viewport center Y (`0.0..=1.0`, default `0.5`).
    pub center_y: f32,
}

impl Default for ZoomState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            center_x: 0.5,
            center_y: 0.5,
        }
    }
}

impl ZoomState {
    pub fn zoom_in(&mut self) {
        self.zoom = (self.zoom * 1.5).clamp(1.0, 8.0);
        self.clamp_center();
    }

    pub fn zoom_out(&mut self) {
        self.zoom = (self.zoom / 1.5).clamp(1.0, 8.0);
        if self.zoom <= 1.02 {
            self.reset();
        } else {
            self.clamp_center();
        }
    }

    pub fn pan(&mut self, dx_frac: f32, dy_frac: f32) {
        if self.zoom <= 1.0 {
            return;
        }
        self.center_x += dx_frac / self.zoom;
        self.center_y += dy_frac / self.zoom;
        self.clamp_center();
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Returns `(scale, left_frac, top_frac)` for GPU-native quad zoom/pan inside an
    /// `overflow_hidden` viewport container without CPU pixel slicing or texture re-upload.
    #[must_use]
    pub fn gpu_quad_transform(&self) -> (f32, f32, f32) {
        if self.zoom <= 1.01 {
            return (1.0, 0.0, 0.0);
        }
        let z = self.zoom;
        (z, 0.5 - self.center_x * z, 0.5 - self.center_y * z)
    }

    fn clamp_center(&mut self) {
        let half = (0.5 / self.zoom).min(0.5);
        self.center_x = self.center_x.clamp(half, 1.0 - half);
        self.center_y = self.center_y.clamp(half, 1.0 - half);
    }

    /// Extracts the zoomed sub-rectangle from `img` (returns a clone when `zoom <= 1.01` or the
    /// buffer is smaller than `width * height * 4`).
    #[must_use]
    pub fn slice_viewport(&self, img: &RgbaImage) -> RgbaImage {
        let w = img.width as usize;
        let h = img.height as usize;
        let expected = w.saturating_mul(h).saturating_mul(4);
        if self.zoom <= 1.01 || w < 4 || h < 4 || img.rgba.len() < expected {
            return img.clone();
        }
        let vw = ((w as f32 / self.zoom).round() as usize).clamp(2, w);
        let vh = ((h as f32 / self.zoom).round() as usize).clamp(2, h);
        let cx = (self.center_x * w as f32).round() as usize;
        let cy = (self.center_y * h as f32).round() as usize;
        let x0 = cx.saturating_sub(vw / 2).min(w - vw);
        let y0 = cy.saturating_sub(vh / 2).min(h - vh);

        let mut out = Vec::with_capacity(vw * vh * 4);
        let stride = w * 4;
        for row in y0..(y0 + vh) {
            let start = row * stride + x0 * 4;
            out.extend_from_slice(&img.rgba[start..start + vw * 4]);
        }
        RgbaImage {
            width: vw as u32,
            height: vh as u32,
            rgba: out,
        }
    }
}

/// Byte-bounded LRU cache of decoded preview thumbnails (`<= 512 px` longest side).
#[derive(Debug)]
pub struct ImageLru {
    limit_bytes: usize,
    used_bytes: usize,
    map: HashMap<String, (Arc<RgbaImage>, usize)>,
    order: VecDeque<String>,
}

impl Default for ImageLru {
    fn default() -> Self {
        Self::new(DEFAULT_LRU_BYTES)
    }
}

impl ImageLru {
    #[must_use]
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            limit_bytes: limit_bytes.max(1024 * 1024),
            used_bytes: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Returns true if `path` is currently cached without updating recency order.
    #[must_use]
    pub fn contains(&self, path: &Path) -> bool {
        self.map.contains_key(&path_key(path))
    }

    /// Removes `path` from the LRU cache if present (e.g. after moving or recycling the file).
    pub fn remove(&mut self, path: &Path) {
        let key = path_key(path);
        if let Some((_, old_sz)) = self.map.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_sz);
            self.order.retain(|k| k != &key);
        }
    }

    /// Inserts an already-decoded image into the LRU cache (primarily for tests or preloads).
    pub fn insert(&mut self, path: &Path, img: Arc<RgbaImage>) {
        let key = path_key(path);
        let size = img.rgba.len().max(1);
        if let Some((_, old_sz)) = self.map.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_sz);
            self.order.retain(|k| k != &key);
        }
        while self.used_bytes.saturating_add(size) > self.limit_bytes
            && let Some(oldest) = self.order.pop_front()
        {
            if let Some((_, old_sz)) = self.map.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(old_sz);
            }
        }
        if size <= self.limit_bytes {
            self.map.insert(key.clone(), (img, size));
            self.order.push_back(key);
            self.used_bytes = self.used_bytes.saturating_add(size);
        }
    }

    /// Returns a cached preview image for `path` without touching disk (O(1) memory hit).
    pub fn get_cached(&mut self, path: &Path) -> Option<Arc<RgbaImage>> {
        let key = path_key(path);
        if let Some((img, _)) = self.map.get(&key) {
            let arc = Arc::clone(img);
            self.order.retain(|k| k != &key);
            self.order.push_back(key);
            return Some(arc);
        }
        None
    }

    /// Returns a cached preview image for `path`, or decodes it on demand from disk using the
    /// project's lightweight preview decoder.
    pub fn get_or_load(&mut self, path: &Path) -> Option<Arc<RgbaImage>> {
        if let Some(arc) = self.get_cached(path) {
            return Some(arc);
        }
        let arc = load_preview_from_disk(path)?;
        self.insert(path, Arc::clone(&arc));
        Some(arc)
    }
}

/// Reads and decodes a lightweight preview thumbnail (`<= 512 px`) from disk without touching an
/// [`ImageLru`] lock, safe to call on background worker threads.
#[must_use]
pub fn load_preview_from_disk(path: &Path) -> Option<Arc<RgbaImage>> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_PREVIEW_FILE_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    let kind = format::sniff(&bytes[..bytes.len().min(format::SNIFF_LEN)], path);
    let thumb = decode::decode_preview(kind, &bytes).ok()?;
    Some(Arc::new(thumb))
}

/// Generates a high-contrast visual difference heatmap between `a` and `b` (oriented by `orient`).
///
/// Uses a perceptually clear dark-indigo -> cyan -> amber -> bright-magenta ramp (avoiding
/// green-to-red) with amplified sensitivity so even subtle edits (text line, watermark, color
/// shift) are immediately visible.
#[must_use]
pub fn diff_heatmap(a: &RgbaImage, b: &RgbaImage, orient: u8) -> RgbaImage {
    let b_rot = verify::orient_rgba(b, orient);
    let w = a.width.min(b_rot.width).max(1);
    let h = a.height.min(b_rot.height).max(1);
    let ra = verify::box_resize_rgba(a, w, h, true);
    let rb = verify::box_resize_rgba(&b_rot, w, h, true);

    let n = (w as usize).saturating_mul(h as usize);
    let mut out = vec![0u8; n * 4];
    for (dst, (pa, pb)) in out.as_chunks_mut::<4>().0.iter_mut().zip(
        ra.rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rb.rgba.as_chunks::<4>().0),
    ) {
        // Premultiply on mid-gray so alpha changes also light up clearly.
        let aa = f32::from(pa[3]) / 255.0;
        let ab = f32::from(pb[3]) / 255.0;
        let dr = (f32::from(pa[0]) * aa + 128.0 * (1.0 - aa))
            - (f32::from(pb[0]) * ab + 128.0 * (1.0 - ab));
        let dg = (f32::from(pa[1]) * aa + 128.0 * (1.0 - aa))
            - (f32::from(pb[1]) * ab + 128.0 * (1.0 - ab));
        let db = (f32::from(pa[2]) * aa + 128.0 * (1.0 - aa))
            - (f32::from(pb[2]) * ab + 128.0 * (1.0 - ab));
        let da = (f32::from(pa[3]) - f32::from(pb[3])).abs();
        let dist = ((dr * dr + dg * dg + db * db) / 3.0).sqrt().max(da);
        // Amplify subtle differences: 0 -> 0.0, 64/255 -> 1.0 (gamma-boosted for clarity).
        let t = (dist / 64.0).clamp(0.0, 1.0).powf(0.65);
        let [r, g, bl] = high_contrast_ramp(t);
        *dst = [r, g, bl, 255];
    }
    RgbaImage {
        width: w,
        height: h,
        rgba: out,
    }
}

/// High-contrast non-green-to-red ramp: `#1E1B4B` (identical) -> `#38BDF8` (mild) -> `#F59E0B`
/// (moderate) -> `#F43F5E` / `#FDF4FF` (strong edit).
fn high_contrast_ramp(t: f32) -> [u8; 3] {
    const STOPS: [(f32, [f32; 3]); 4] = [
        (0.00, [30.0, 27.0, 75.0]),   // #1E1B4B dark indigo
        (0.30, [56.0, 189.0, 248.0]), // #38BDF8 sky cyan
        (0.68, [245.0, 158.0, 11.0]), // #F59E0B vivid amber
        (1.00, [244.0, 63.0, 200.0]), // bright magenta-pink
    ];
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            return [
                (c0[0] + (c1[0] - c0[0]) * f).round() as u8,
                (c0[1] + (c1[1] - c0[1]) * f).round() as u8,
                (c0[2] + (c1[2] - c0[2]) * f).round() as u8,
            ];
        }
    }
    [244, 63, 200]
}

/// Draws a 2-pixel bright cyan border around `crop.bbox` on a copy of `img` so the user can
/// immediately see which region of the larger image matched a cropped alert.
#[must_use]
pub fn draw_crop_box(img: &RgbaImage, crop: &CropMatch) -> RgbaImage {
    let mut out = img.clone();
    let (w, h) = (out.width, out.height);
    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if w < 4 || h < 4 || out.rgba.len() < expected {
        return out;
    }
    let x0 = crop.bbox.0.min(w - 1);
    let y0 = crop.bbox.1.min(h - 1);
    let x1 = crop.bbox.2.min(w);
    let y1 = crop.bbox.3.min(h);
    if x1 <= x0 || y1 <= y0 {
        return out;
    }
    let color = [56u8, 189, 248, 255]; // #38BDF8
    let stride = w as usize * 4;
    let mut put = |x: u32, y: u32| {
        if x < w && y < h {
            let off = y as usize * stride + x as usize * 4;
            out.rgba[off..off + 4].copy_from_slice(&color);
        }
    };
    for x in x0..x1 {
        put(x, y0);
        put(x, y0.saturating_add(1));
        put(x, y1.saturating_sub(1));
        put(x, y1.saturating_sub(2));
    }
    for y in y0..y1 {
        put(x0, y);
        put(x0.saturating_add(1), y);
        put(x1.saturating_sub(1), y);
        put(x1.saturating_sub(2), y);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, px: [u8; 4]) -> RgbaImage {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            rgba.extend_from_slice(&px);
        }
        RgbaImage {
            width: w,
            height: h,
            rgba,
        }
    }

    #[test]
    fn diff_heatmap_stays_dark_indigo_for_identical_and_lights_up_edits() {
        let a = solid(32, 32, [100, 100, 100, 255]);
        let mut b = a.clone();
        b.rgba[0] = 220;
        b.rgba[1] = 20;
        b.rgba[2] = 20;

        let map = diff_heatmap(&a, &b, 0);
        assert_eq!((map.width, map.height), (32, 32));
        // Edited pixel (0, 0) must be much brighter than untouched pixel (10, 10).
        let edited_r = map.rgba[0];
        let same_px = &map.rgba[(10 * 32 + 10) * 4..(10 * 32 + 10) * 4 + 4];
        assert_eq!(same_px, &[30, 27, 75, 255], "identical pixels -> #1E1B4B");
        assert!(edited_r > 200, "edited pixel must light up, got {edited_r}");
    }

    #[test]
    fn zoom_state_slices_viewport_and_lru_evicts_oldest() {
        let img = solid(100, 80, [50, 60, 70, 255]);
        let mut z = ZoomState::default();
        assert_eq!(z.slice_viewport(&img).width, 100);
        z.zoom_in();
        z.zoom_in();
        let (scale, lx, ty) = z.gpu_quad_transform();
        assert!((scale - z.zoom).abs() < 1e-5);
        assert!((lx - (0.5 - 0.5 * scale)).abs() < 1e-5);
        assert!((ty - (0.5 - 0.5 * scale)).abs() < 1e-5);
        let view = z.slice_viewport(&img);
        assert!(view.width < 100 && view.height < 80);
        z.reset();
        assert_eq!(z.zoom, 1.0);

        let mut lru = ImageLru::new(1024 * 1024);
        // Each 256x256 RGBA image is 256 KiB -> 4 fit, 5th evicts the 1st.
        for i in 0..5u32 {
            lru.insert(
                Path::new(&format!(r"F:\img_{i}.png")),
                Arc::new(solid(256, 256, [i as u8, 0, 0, 255])),
            );
        }
        assert_eq!(lru.len(), 4);
        assert!(lru.used_bytes() <= 1024 * 1024);
    }
}
