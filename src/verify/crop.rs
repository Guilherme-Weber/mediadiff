//! Pure-Rust 2D radix-2 FFT & normalized cross-correlation (NCC) crop registration.

use crate::decode::RgbaImage;
use crate::phash;

use super::{CROP_SEARCH_MAX_SIDE, CropMatch, compare_frame};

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
    let mut eval_scale =
        |f: f64, best: &mut (f64, (usize, usize, usize, usize)), best_f: &mut f64| {
            let tw = (wmax * f).round() as usize;
            let th = ((tw as f64 * sh as f64) / sw as f64).round() as usize;
            if th > bh || tw > bw || th < 8 || tw < 8 {
                return;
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
                return;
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
                        *best = (ncc, (x, y, tw, th));
                        *best_f = f;
                    }
                }
            }
        };

    // Coarse pass: 18 geometrically spaced scales from 0.25 to 1.0 (handles close-up crops/zooms).
    let mut best_f = 1.0f64;
    let ratio = (1.0f64 / 0.25f64).powf(1.0 / 17.0);
    let mut scale = 0.25f64;
    for step in 0..18 {
        let f = if step == 17 { 1.0 } else { scale };
        scale *= ratio;
        eval_scale(f, &mut best, &mut best_f);
    }

    // Fine pass: refine scale around the winning coarse peak (±6%) to eliminate 2-3 px drift.
    if best.0 > 0.5 {
        let center = best_f;
        for mult in [0.94, 0.97, 1.03, 1.06] {
            let f = (center * mult).clamp(0.25, 1.0);
            if (f - center).abs() > 1e-4 {
                eval_scale(f, &mut best, &mut best_f);
            }
        }
    }
    best
}

/// Checks whether one image is a (possibly rescaled) crop of the other via bidirectional
/// multi-scale FFT NCC at 160 px (scales `0.25..=1.0` + fine refinement) followed by Oklab
/// `compare_frame` on the matched region.
///
/// Tries `a_is_larger` first (from native pixel counts); if that direction does not confirm a
/// strong crop match, tries the reverse direction as well so higher-resolution upscaled crops are
/// still located inside a lower-resolution full image.
#[must_use]
pub fn register_crop(
    a: &RgbaImage,
    b: &RgbaImage,
    alpha: bool,
    a_is_larger: bool,
) -> Option<CropMatch> {
    let first = register_crop_one_dir(a, b, alpha, a_is_larger)?;
    let confirmed = |c: &CropMatch| {
        c.ncc >= super::DEFAULT_CROP_NCC_MIN
            && c.cell_err <= super::DEFAULT_CROP_CELL_ERR_MAX
            && c.cover < 0.96
    };
    if confirmed(&first) {
        return Some(first);
    }
    if let Some(second) = register_crop_one_dir(a, b, alpha, !a_is_larger)
        && (confirmed(&second) || second.ncc > first.ncc)
    {
        return Some(second);
    }
    Some(first)
}

fn register_crop_one_dir(
    a: &RgbaImage,
    b: &RgbaImage,
    alpha: bool,
    a_is_larger: bool,
) -> Option<CropMatch> {
    let (big_img, small_img) = if a_is_larger { (a, b) } else { (b, a) };
    if big_img.width < 8 || big_img.height < 8 || small_img.width < 4 || small_img.height < 4 {
        return None;
    }
    let big_need = (big_img.width as usize)
        .checked_mul(big_img.height as usize)
        .and_then(|px| px.checked_mul(4))?;
    let small_need = (small_img.width as usize)
        .checked_mul(small_img.height as usize)
        .and_then(|px| px.checked_mul(4))?;
    if big_img.rgba.len() < big_need || small_img.rgba.len() < small_need {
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
    let cap = (rw as usize)
        .checked_mul(rh as usize)
        .and_then(|px| px.checked_mul(4))?;
    let mut reg_rgba = Vec::with_capacity(cap);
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
