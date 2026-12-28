//! Pure-Rust local keypoint extraction and deterministic 2D similarity RANSAC for geometric
//! variant/crop verification.
//!
//! Proves whether two images share aligned artwork geometry (crops, zooms, borders, speech
//! bubbles, signatures, watermarks, outfit or background swaps) without relying on brittle
//! global color or SSCD thresholds.

use crate::decode::RgbaImage;
use crate::simd;

/// Maximum longer side used for multi-scale keypoint extraction.
const KP_MAX_SIDE: u32 = 384;
/// Minimum RANSAC inlier count required for a confirmed geometric match.
pub const MIN_GEOM_INLIERS: u32 = 16;
/// Inliers from which a match alone rules out `Unrelated`, and proves a crop when the two images
/// have different aspect ratios.
pub const STRONG_GEOM_INLIERS: u32 = 40;
/// Minimum 2D spatial span (`max(min_span_a, min_span_b)`) rejecting 1D corner logos/watermarks.
const MIN_GEOM_SPAN_2D: f32 = 0.18;
/// Minimum diagonal spread in both images (`min(diag_a, diag_b)`).
const MIN_GEOM_DIAG: f32 = 0.20;

/// One local multi-scale corner keypoint with a 64-D normalized gradient-grid descriptor.
#[derive(Debug, Clone)]
pub struct Keypoint {
    /// Isotropic coordinates normalized by `max(width, height)` (`0.0..=1.0`).
    pub x: f32,
    pub y: f32,
    /// Clamped, L2-normalized 4x4 cell x 4-orientation (`+x, -x, +y, -y`) gradient descriptor.
    pub desc: [f32; 64],
}

/// Multi-scale local keypoints extracted once per image thumbnail.
#[derive(Debug, Clone, Default)]
pub struct KeypointSet {
    pub points: Vec<Keypoint>,
}

/// Geometric correspondence found by deterministic 2D scale+translation RANSAC.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeomMatch {
    /// Mutual nearest-neighbor keypoints consistent with the winning 2D similarity model.
    pub inliers: u32,
    /// Larger of the two images' `min(x_span, y_span)` over inliers (blocks thin 1D corner logos).
    pub min_span: f32,
    /// Smaller of the two images' diagonal inlier bounding-box span.
    pub diag_span: f32,
    /// Estimated isotropic scale ratio `scale_b / scale_a`.
    pub scale: f32,
    /// Translation of the model: `b = scale * a + (dx, dy)` in normalized coordinates.
    pub dx: f32,
    pub dy: f32,
    /// Share of the common area that shows the same picture ([`overlap_same`]), measured only for
    /// weak matches.
    pub same: Option<f32>,
}

impl GeomMatch {
    /// True when the geometric match has enough spatially distributed inliers to prove that
    /// image A and image B share the same underlying artwork/crop.
    #[must_use]
    pub fn is_confirmed(self) -> bool {
        self.inliers >= MIN_GEOM_INLIERS
            && self.min_span >= MIN_GEOM_SPAN_2D
            && self.diag_span >= MIN_GEOM_DIAG
    }

    /// The points match but the area around them shows two different pictures.
    #[must_use]
    pub fn differs(self) -> bool {
        self.same.is_some_and(|s| s < MIN_OVERLAP_SAME)
    }
}

/// Converts an RGBA thumbnail to bilinear-resized `[0.0, 1.0]` luma with max side `KP_MAX_SIDE`.
#[inline(always)]
fn rgba_to_luma(img: &RgbaImage) -> Option<(Vec<f32>, usize, usize)> {
    let w0 = img.width as usize;
    let h0 = img.height as usize;
    let need = w0.checked_mul(h0)?.checked_mul(4)?;
    if w0 < 16 || h0 < 16 || img.rgba.len() < need {
        return None;
    }
    let long = w0.max(h0);
    let (w, h) = if long > KP_MAX_SIDE as usize {
        let s = f64::from(KP_MAX_SIDE) / long as f64;
        (
            ((w0 as f64 * s).round() as usize).max(16),
            ((h0 as f64 * s).round() as usize).max(16),
        )
    } else {
        (w0, h0)
    };
    let mut out = vec![0.0f32; w * h];
    let sx = w0 as f32 / w as f32;
    let sy = h0 as f32 / h as f32;
    for y in 0..h {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h0 - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h0 - 1);
        let wy = fy - y0 as f32;
        let row0 = y0 * w0;
        let row1 = y1 * w0;
        for x in 0..w {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w0 - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w0 - 1);
            let wx = fx - x0 as f32;
            let luma = |idx: usize| -> f32 {
                let p = idx * 4;
                // Composite premultiplied/straight alpha over mid-gray so transparent borders stay neutral.
                let a = f32::from(img.rgba[p + 3]) * (1.0 / 255.0);
                let l = (0.299 * f32::from(img.rgba[p])
                    + 0.587 * f32::from(img.rgba[p + 1])
                    + 0.114 * f32::from(img.rgba[p + 2]))
                    * (1.0 / 255.0);
                l * a + 0.5 * (1.0 - a)
            };
            let v00 = luma(row0 + x0);
            let v10 = luma(row0 + x1);
            let v01 = luma(row1 + x0);
            let v11 = luma(row1 + x1);
            let top = v00 + (v10 - v00) * wx;
            let bot = v01 + (v11 - v01) * wx;
            out[y * w + x] = top + (bot - top) * wy;
        }
    }
    Some((out, w, h))
}

#[inline(always)]
fn resize_luma(src: &[f32], w0: usize, h0: usize, w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let sx = w0 as f32 / w as f32;
    let sy = h0 as f32 / h as f32;
    for y in 0..h {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h0 - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h0 - 1);
        let wy = fy - y0 as f32;
        let row0 = y0 * w0;
        let row1 = y1 * w0;
        for x in 0..w {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w0 - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w0 - 1);
            let wx = fx - x0 as f32;
            let v00 = src[row0 + x0];
            let v10 = src[row0 + x1];
            let v01 = src[row1 + x0];
            let v11 = src[row1 + x1];
            let top = v00 + (v10 - v00) * wx;
            let bot = v01 + (v11 - v01) * wx;
            out[y * w + x] = top + (bot - top) * wy;
        }
    }
    out
}

#[inline(always)]
fn box_blur_3x3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = y.saturating_sub(1) * w;
        let yc = y * w;
        let yp = (y + 1).min(h - 1) * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let s = src[ym + xm]
                + src[ym + x]
                + src[ym + xp]
                + src[yc + xm]
                + src[yc + x]
                + src[yc + xp]
                + src[yp + xm]
                + src[yp + x]
                + src[yp + xp];
            out[yc + x] = s * (1.0 / 9.0);
        }
    }
    out
}

/// Extracts up to ~485 multi-scale Harris corner keypoints with 64-D gradient-grid descriptors.
#[must_use]
pub fn extract_keypoints(img: &RgbaImage) -> KeypointSet {
    simd::dispatch(|| extract_keypoints_impl(img))
}

#[inline(always)]
fn extract_keypoints_impl(img: &RgbaImage) -> KeypointSet {
    let Some((base, w0, h0)) = rgba_to_luma(img) else {
        return KeypointSet::default();
    };
    let max_side = w0.max(h0) as f32;
    let scales: [(f32, usize); 3] = [(1.0, 220), (0.707_106_77, 155), (0.5, 110)];
    let mut points = Vec::with_capacity(485);

    for (sc, max_k) in scales {
        let sw = ((w0 as f32 * sc).round() as usize).max(1);
        let sh = ((h0 as f32 * sc).round() as usize).max(1);
        if sw < 32 || sh < 32 {
            continue;
        }
        let owned;
        let plane: &[f32] = if (sc - 1.0).abs() < f32::EPSILON {
            &base
        } else {
            owned = resize_luma(&base, w0, h0, sw, sh);
            &owned
        };

        let n = sw * sh;
        let mut gx = vec![0.0f32; n];
        let mut gy = vec![0.0f32; n];
        let mut gxx = vec![0.0f32; n];
        let mut gyy = vec![0.0f32; n];
        let mut gxy = vec![0.0f32; n];
        for y in 1..(sh - 1) {
            let r = y * sw;
            let rm = (y - 1) * sw;
            let rp = (y + 1) * sw;
            for x in 1..(sw - 1) {
                let dx = plane[r + x + 1] - plane[r + x - 1];
                let dy = plane[rp + x] - plane[rm + x];
                let i = r + x;
                gx[i] = dx;
                gy[i] = dy;
                gxx[i] = dx * dx;
                gyy[i] = dy * dy;
                gxy[i] = dx * dy;
            }
        }

        let ixx = box_blur_3x3(&gxx, sw, sh);
        let iyy = box_blur_3x3(&gyy, sw, sh);
        let ixy = box_blur_3x3(&gxy, sw, sh);

        let mut resp = vec![0.0f32; n];
        for i in 0..n {
            let det = ixx[i] * iyy[i] - ixy[i] * ixy[i];
            let tr = ixx[i] + iyy[i] + 1e-8;
            resp[i] = det / tr;
        }

        // 5x5 non-maximum suppression with 9 px border margin for the 16x16 descriptor patch.
        let mut peaks: Vec<(f32, usize, usize)> = Vec::new();
        for y in 9..(sh - 9) {
            let r = y * sw;
            for x in 9..(sw - 9) {
                let v = resp[r + x];
                if v <= 1e-4 {
                    continue;
                }
                let mut is_max = true;
                'nms: for dy in -2isize..=2 {
                    let nr = (y as isize + dy) as usize * sw;
                    for dx in -2isize..=2 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        if resp[nr + (x as isize + dx) as usize] > v {
                            is_max = false;
                            break 'nms;
                        }
                    }
                }
                if is_max {
                    peaks.push((v, y, x));
                }
            }
        }
        // Deterministic ordering: descending corner response, then (y, x) tie-break.
        peaks.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        peaks.truncate(max_k);

        let inv_sc_max = 1.0 / (sc * max_side);
        for (_, y, x) in peaks {
            let mut desc = [0.0f32; 64];
            let mut di = 0usize;
            for cy in 0..4 {
                let y0 = y - 8 + cy * 4;
                for cx in 0..4 {
                    let x0 = x - 8 + cx * 4;
                    let mut px = 0.0f32;
                    let mut nx = 0.0f32;
                    let mut py = 0.0f32;
                    let mut ny = 0.0f32;
                    for yy in y0..(y0 + 4) {
                        let rr = yy * sw;
                        for xx in x0..(x0 + 4) {
                            let dx = gx[rr + xx];
                            let dy = gy[rr + xx];
                            if dx > 0.0 {
                                px += dx;
                            } else {
                                nx -= dx;
                            }
                            if dy > 0.0 {
                                py += dy;
                            } else {
                                ny -= dy;
                            }
                        }
                    }
                    desc[di] = px;
                    desc[di + 1] = nx;
                    desc[di + 2] = py;
                    desc[di + 3] = ny;
                    di += 4;
                }
            }
            let norm_sq: f32 = desc.iter().map(|v| v * v).sum();
            if norm_sq <= 1e-10 {
                continue;
            }
            let inv_n = norm_sq.sqrt().recip();
            let mut clamp_sq = 0.0f32;
            for v in &mut desc {
                let c = (*v * inv_n).min(0.25);
                *v = c;
                clamp_sq += c * c;
            }
            let inv_c = clamp_sq.sqrt().max(1e-8).recip();
            for v in &mut desc {
                *v *= inv_c;
            }
            points.push(Keypoint {
                x: x as f32 * inv_sc_max,
                y: y as f32 * inv_sc_max,
                desc,
            });
        }
    }

    KeypointSet { points }
}

/// Descriptors compared at once by [`descriptor_scores`].
const LANES: usize = 32;

/// Dot products of one descriptor with a block of [`LANES`] others (`block[k][lane]`).
///
/// Each lane adds its 64 products in order, so every score has the exact bits of the plain scalar
/// loop; only different scores run side by side.
#[inline(always)]
fn descriptor_scores(a: &[f32; 64], block: &[[f32; LANES]; 64]) -> [f32; LANES] {
    let mut acc = [0.0f32; LANES];
    for (&ak, row) in a.iter().zip(block) {
        for (s, &bk) in acc.iter_mut().zip(row) {
            *s += ak * bk;
        }
    }
    acc
}

/// `(index, score, second best score)` of the best partner of each point of A.
type RowBest = Vec<(usize, f32, f32)>;
/// `(index, score)` of the best partner of each point of B.
type ColBest = Vec<(usize, f32)>;

/// Best partners between two sets of points; ties keep the lowest index.
#[inline(always)]
fn nearest(a: &[Keypoint], b: &[Keypoint]) -> (RowBest, ColBest) {
    let blocks: Vec<[[f32; LANES]; 64]> = b
        .chunks(LANES)
        .map(|c| {
            let mut block = [[0.0f32; LANES]; 64];
            for (lane, p) in c.iter().enumerate() {
                for (row, &v) in block.iter_mut().zip(&p.desc) {
                    row[lane] = v;
                }
            }
            block
        })
        .collect();
    let mut row_best = vec![(0usize, -2.0f32, -2.0f32); a.len()];
    let mut col_best = vec![(0usize, -2.0f32); b.len()];
    for (i, (pa, best)) in a.iter().zip(&mut row_best).enumerate() {
        let (mut bj, mut s1, mut s2) = *best;
        for (c, (block, cols)) in blocks.iter().zip(col_best.chunks_mut(LANES)).enumerate() {
            let scores = descriptor_scores(&pa.desc, block);
            for (lane, (col, &s)) in cols.iter_mut().zip(&scores).enumerate() {
                if s > s1 {
                    s2 = s1;
                    s1 = s;
                    bj = c * LANES + lane;
                } else if s > s2 {
                    s2 = s;
                }
                if s > col.1 {
                    *col = (i, s);
                }
            }
        }
        *best = (bj, s1, s2);
    }
    (row_best, col_best)
}

/// Deterministic PRNG (splitmix64) for reproducible RANSAC sampling.
#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Matches two [`KeypointSet`]s via mutual nearest neighbors + Lowe ratio test, then verifies
/// geometric alignment with deterministic 2-point upright scale+translation RANSAC.
#[must_use]
pub fn match_keypoints(a: &KeypointSet, b: &KeypointSet) -> Option<GeomMatch> {
    let na = a.points.len();
    let nb = b.points.len();
    if na < 8 || nb < 8 {
        return None;
    }

    let (row_best, col_best) = simd::dispatch(|| nearest(&a.points, &b.points));

    let mut ma: Vec<(f32, f32)> = Vec::new();
    let mut mb: Vec<(f32, f32)> = Vec::new();
    for (i, &(j, s1, s2)) in row_best.iter().enumerate() {
        if col_best[j].0 == i && s1 > 0.72 {
            let d1 = (2.0 - 2.0 * s1).max(0.0).sqrt();
            let d2 = (2.0 - 2.0 * s2).max(1e-8).sqrt();
            if d1 / d2 < 0.85 {
                ma.push((a.points[i].x, a.points[i].y));
                mb.push((b.points[j].x, b.points[j].y));
            }
        }
    }

    let nm = ma.len();
    if nm < 8 {
        return None;
    }

    let tol_sq = 0.025f32 * 0.025f32;
    let mut best_inl = 0u32;
    let mut best_model: Option<(f32, f32, f32)> = None;

    let mut eval_pair = |i1: usize, i2: usize| {
        let dax = ma[i2].0 - ma[i1].0;
        let day = ma[i2].1 - ma[i1].1;
        let dbx = mb[i2].0 - mb[i1].0;
        let dby = mb[i2].1 - mb[i1].1;
        let la = dax.hypot(day);
        let lb = dbx.hypot(dby);
        if la < 0.03 || lb < 0.03 {
            return;
        }
        let s = lb / la;
        if !(0.20..=5.0).contains(&s) {
            return;
        }
        // Upright direction consistency (rejects random non-aligned reflections/rotations).
        let dir_cos = (dax * dbx + day * dby) / (la * lb);
        if dir_cos < 0.96 {
            return;
        }
        let tx = mb[i1].0 - s * ma[i1].0;
        let ty = mb[i1].1 - s * ma[i1].1;
        let mut cnt = 0u32;
        for k in 0..nm {
            let ex = s * ma[k].0 + tx - mb[k].0;
            let ey = s * ma[k].1 + ty - mb[k].1;
            if ex * ex + ey * ey < tol_sq {
                cnt += 1;
            }
        }
        if cnt > best_inl {
            best_inl = cnt;
            best_model = Some((s, tx, ty));
        }
    };

    if nm <= 28 {
        for i1 in 0..nm {
            for i2 in (i1 + 1)..nm {
                eval_pair(i1, i2);
            }
        }
    } else {
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        for _ in 0..400 {
            let i1 = (next_u64(&mut rng) as usize) % nm;
            let mut i2 = (next_u64(&mut rng) as usize) % (nm - 1);
            if i2 >= i1 {
                i2 += 1;
            }
            eval_pair(i1, i2);
        }
    }

    let (s, tx, ty) = best_model?;
    if best_inl < 4 {
        return Some(GeomMatch {
            inliers: best_inl,
            min_span: 0.0,
            diag_span: 0.0,
            scale: s,
            dx: tx,
            dy: ty,
            same: None,
        });
    }

    // Least-squares refit on the inliers: a two-point model is only good to the tolerance.
    let inl: Vec<usize> = (0..nm)
        .filter(|&k| {
            (s * ma[k].0 + tx - mb[k].0).powi(2) + (s * ma[k].1 + ty - mb[k].1).powi(2) < tol_sq
        })
        .collect();
    let n = inl.len() as f32;
    let mean = |v: &[(f32, f32)]| {
        let (x, y) = inl
            .iter()
            .fold((0.0, 0.0), |c, &k| (c.0 + v[k].0, c.1 + v[k].1));
        (x / n, y / n)
    };
    let (ca, cb) = (mean(&ma), mean(&mb));
    let (mut num, mut den) = (0.0f32, 1e-9f32);
    for &k in &inl {
        let (ax, ay) = (ma[k].0 - ca.0, ma[k].1 - ca.1);
        num += ax * (mb[k].0 - cb.0) + ay * (mb[k].1 - cb.1);
        den += ax * ax + ay * ay;
    }
    let fit = if num > 0.0 { num / den } else { s };
    let (fdx, fdy) = (cb.0 - fit * ca.0, cb.1 - fit * ca.1);

    let mut min_xa = f32::INFINITY;
    let mut max_xa = f32::NEG_INFINITY;
    let mut min_ya = f32::INFINITY;
    let mut max_ya = f32::NEG_INFINITY;
    let mut min_xb = f32::INFINITY;
    let mut max_xb = f32::NEG_INFINITY;
    let mut min_yb = f32::INFINITY;
    let mut max_yb = f32::NEG_INFINITY;

    for k in 0..nm {
        let ex = s * ma[k].0 + tx - mb[k].0;
        let ey = s * ma[k].1 + ty - mb[k].1;
        if ex * ex + ey * ey < tol_sq {
            min_xa = min_xa.min(ma[k].0);
            max_xa = max_xa.max(ma[k].0);
            min_ya = min_ya.min(ma[k].1);
            max_ya = max_ya.max(ma[k].1);
            min_xb = min_xb.min(mb[k].0);
            max_xb = max_xb.max(mb[k].0);
            min_yb = min_yb.min(mb[k].1);
            max_yb = max_yb.max(mb[k].1);
        }
    }

    let sx_a = (max_xa - min_xa).max(0.0);
    let sy_a = (max_ya - min_ya).max(0.0);
    let sx_b = (max_xb - min_xb).max(0.0);
    let sy_b = (max_yb - min_yb).max(0.0);
    let min_span = sx_a.min(sy_a).max(sx_b.min(sy_b));
    let diag_span = sx_a.hypot(sy_a).min(sx_b.hypot(sy_b));

    Some(GeomMatch {
        inliers: best_inl,
        min_span,
        diag_span,
        scale: fit,
        dx: fdx,
        dy: fdy,
        same: None,
    })
}

/// Below this share the area two images have in common mostly shows different pictures (ADR 0006).
pub const MIN_OVERLAP_SAME: f32 = 0.35;

/// Registers `a` onto `b` with the model of `m` and correlates the area they share cell by cell.
/// Returns the share of textured cells that show the same thing, the lower of the whole area and
/// its central half, so a common frame around two pictures scores low. `None` without texture.
#[must_use]
pub fn overlap_same(a: &RgbaImage, b: &RgbaImage, m: &GeomMatch) -> Option<f32> {
    const CELLS: usize = 12;
    const PX: usize = 14;
    const SIDE: usize = CELLS * PX;
    const SHIFT: i32 = 3;
    const LANES7: usize = 2 * SHIFT as usize + 1;
    let (la, wa, ha) = rgba_to_luma(a)?;
    let (lb, wb, hb) = rgba_to_luma(b)?;
    let (sa, sb) = (wa.max(ha) as f32, wb.max(hb) as f32);
    let (x0, y0) = (m.dx.max(0.0), m.dy.max(0.0));
    let x1 = (m.scale * wa as f32 / sa + m.dx).min(wb as f32 / sb);
    let y1 = (m.scale * ha as f32 / sa + m.dy).min(hb as f32 / sb);
    if x1 - x0 < 0.05 || y1 - y0 < 0.05 {
        return None;
    }
    let sample = |l: &[f32], w: usize, h: usize, x: f32, y: f32| {
        let x = (x - 0.5).clamp(0.0, (w - 1) as f32);
        let y = (y - 0.5).clamp(0.0, (h - 1) as f32);
        let (ix, iy) = (x as usize, y as usize);
        let (jx, jy) = ((ix + 1).min(w - 1), (iy + 1).min(h - 1));
        let (fx, fy) = (x - ix as f32, y - iy as f32);
        let top = l[iy * w + ix] * (1.0 - fx) + l[iy * w + jx] * fx;
        let bot = l[jy * w + ix] * (1.0 - fx) + l[jy * w + jx] * fx;
        top * (1.0 - fy) + bot * fy
    };
    let (mut ga, mut gb) = (vec![0.0f32; SIDE * SIDE], vec![0.0f32; SIDE * SIDE]);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let bx = x0 + (x as f32 + 0.5) * (x1 - x0) / SIDE as f32;
            let by = y0 + (y as f32 + 0.5) * (y1 - y0) / SIDE as f32;
            let (ax, ay) = ((bx - m.dx) / m.scale, (by - m.dy) / m.scale);
            gb[y * SIDE + x] = sample(&lb, wb, hb, bx * sb, by * sb);
            ga[y * SIDE + x] = sample(&la, wa, ha, ax * sa, ay * sa);
        }
    }
    // `gb` with a border of `SHIFT` zeros, and 1 inside / 0 on the border: a pixel shifted out of
    // the area adds zeros, so that the horizontal shifts of a cell run side by side.
    const WIDE: usize = SIDE + 2 * SHIFT as usize;
    let (mut padded, mut inside) = (vec![0.0f32; WIDE * WIDE], vec![0.0f32; WIDE * WIDE]);
    for (y, row) in gb.as_chunks::<SIDE>().0.iter().enumerate() {
        let at = (y + SHIFT as usize) * WIDE + SHIFT as usize;
        padded[at..at + SIDE].copy_from_slice(row);
        inside[at..at + SIDE].fill(1.0);
    }
    // Per cell: does it have texture, and its best correlation within a small shift.
    let cell = |cx: usize, cy: usize| {
        let (mut best, mut textured) = (-1.0f32, false);
        for dy in -SHIFT..=SHIFT {
            // [n, a, b, aa, bb, ab] of every horizontal shift; the 8th lane is not used.
            let mut sums = [[0.0f32; 8]; 6];
            simd::dispatch(|| {
                for y in cy * PX..(cy + 1) * PX {
                    let row = (y as i32 + dy + SHIFT) as usize * WIDE;
                    for x in cx * PX..(cx + 1) * PX {
                        let p = ga[y * SIDE + x];
                        let (mut q, mut i) = ([0.0f32; 8], [0.0f32; 8]);
                        q[..LANES7].copy_from_slice(&padded[row + x..row + x + LANES7]);
                        i[..LANES7].copy_from_slice(&inside[row + x..row + x + LANES7]);
                        for l in 0..8 {
                            sums[0][l] += i[l];
                            sums[1][l] += p * i[l];
                            sums[2][l] += q[l];
                            sums[3][l] += p * p * i[l];
                            sums[4][l] += q[l] * q[l];
                            sums[5][l] += p * q[l];
                        }
                    }
                }
            });
            for dx in -SHIFT..=SHIFT {
                let [n, ma, mb, aa, bb, ab] = sums.map(|s| s[(dx + SHIFT) as usize]);
                let va = (aa / n - (ma / n).powi(2)).max(0.0);
                let vb = (bb / n - (mb / n).powi(2)).max(0.0);
                if dx == 0 && dy == 0 {
                    textured = va.max(vb) > 0.0009;
                }
                if va.min(vb) > 1e-5 {
                    best = best.max((ab / n - ma * mb / (n * n)) / (va * vb).sqrt());
                }
            }
        }
        textured.then_some(best >= 0.6)
    };
    let cells: Vec<Option<bool>> = (0..CELLS * CELLS)
        .map(|i| cell(i % CELLS, i / CELLS))
        .collect();
    let share = |r: std::ops::Range<usize>| {
        let v: Vec<bool> = r
            .clone()
            .flat_map(|cy| cells[cy * CELLS..][r.clone()].iter().flatten().copied())
            .collect();
        (!v.is_empty()).then(|| v.iter().filter(|&&c| c).count() as f32 / v.len() as f32)
    };
    let all = share(0..CELLS)?;
    Some(share(CELLS / 4..CELLS - CELLS / 4).map_or(all, |mid| mid.min(all)))
}

/// Convenience helper extracting keypoints for both thumbnails and matching them directly.
#[must_use]
pub fn verify_geometry(a: &RgbaImage, b: &RgbaImage) -> Option<GeomMatch> {
    let ka = extract_keypoints(a);
    let kb = extract_keypoints(b);
    match_keypoints(&ka, &kb)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 240x240: a detailed frame drawn from `frame`, around a blocky picture drawn from `inside`.
    fn framed(frame: u64, inside: u64) -> RgbaImage {
        let noise = [frame, inside].map(|mut s| {
            (0..900)
                .map(|_| (next_u64(&mut s) % 200) as u8 + 28)
                .collect::<Vec<u8>>()
        });
        let edge = |v: usize| !(48..192).contains(&v);
        let rgba = (0..240 * 240)
            .flat_map(|i| {
                let (x, y) = (i % 240, i / 240);
                let v = noise[usize::from(!edge(x) && !edge(y))][y / 8 * 30 + x / 8];
                [v, v, v, 255]
            })
            .collect();
        RgbaImage {
            width: 240,
            height: 240,
            rgba,
        }
    }

    #[test]
    fn overlap_same_tells_a_shared_frame_from_the_same_picture() {
        let here = GeomMatch {
            inliers: 30,
            min_span: 0.9,
            diag_span: 1.2,
            scale: 1.0,
            dx: 0.0,
            dy: 0.0,
            same: None,
        };
        let a = framed(1, 2);
        let measure = |b: &RgbaImage, g: GeomMatch| GeomMatch {
            same: overlap_same(&a, b, &g),
            ..g
        };
        let edited = measure(&framed(3, 2), here);
        assert!(!edited.differs(), "same picture, other frame: {edited:?}");
        let template = measure(&framed(1, 5), here);
        assert!(
            template.differs(),
            "same frame, other picture: {template:?}"
        );

        // A crop from (40, 40) with half the side, registered by its model.
        let mut crop = Vec::new();
        for y in 40..160 {
            crop.extend_from_slice(&a.rgba[(y * 240 + 40) * 4..(y * 240 + 160) * 4]);
        }
        let crop = RgbaImage {
            width: 120,
            height: 120,
            rgba: crop,
        };
        let model = GeomMatch {
            scale: 2.0,
            dx: -1.0 / 3.0,
            dy: -1.0 / 3.0,
            ..here
        };
        assert!(measure(&crop, model).same.is_some_and(|s| s > 0.9));

        // No texture to compare: the points decide alone.
        let flat = RgbaImage {
            width: 240,
            height: 240,
            rgba: vec![90; 240 * 240 * 4],
        };
        assert_eq!(overlap_same(&flat, &flat, &here), None);
    }

    #[test]
    fn nearest_has_the_bits_of_the_scalar_loop() {
        let mut state = 7u64;
        let mut points = |n: usize| -> Vec<Keypoint> {
            (0..n)
                .map(|_| Keypoint {
                    x: 0.0,
                    y: 0.0,
                    // Few distinct values, so that ties happen.
                    desc: std::array::from_fn(|_| (next_u64(&mut state) % 3) as f32 * 0.1),
                })
                .collect()
        };
        for (na, nb) in [(1, 1), (9, 31), (40, 32), (33, 70), (110, 97)] {
            let (mut a, b) = (points(na), points(nb));
            a[na / 2] = b[nb / 3].clone();
            let mut rows = vec![(0usize, -2.0f32, -2.0f32); na];
            let mut cols = vec![(0usize, -2.0f32); nb];
            for (i, pa) in a.iter().enumerate() {
                for (j, pb) in b.iter().enumerate() {
                    let mut s = 0.0f32;
                    for k in 0..64 {
                        s += pa.desc[k] * pb.desc[k];
                    }
                    if s > rows[i].1 {
                        rows[i] = (j, s, rows[i].1);
                    } else if s > rows[i].2 {
                        rows[i].2 = s;
                    }
                    if s > cols[j].1 {
                        cols[j] = (i, s);
                    }
                }
            }
            assert_eq!(
                simd::dispatch(|| nearest(&a, &b)),
                (rows, cols),
                "{na}x{nb}"
            );
        }
    }
}
