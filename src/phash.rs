//! 256-bit perceptual hashes (pHash and dHash) in all 8 dihedral orientations (v2 plan, step 8;
//! spike d).
//!
//! Matches `scripts/corpus-eval.py`:
//! - Composite RGBA onto mid-gray (`128.0`) and convert to luma (`0.299 R + 0.587 G + 0.114 B`).
//! - Orientations `0..8`: rotations by 0°, 90° CCW, 180°, 270° CCW (`0..4`), then the same
//!   four after a horizontal mirror (`4..8`). Even indices preserve `(w, h)`; odd indices swap
//!   them.
//! - pHash 256: box-resize luma to `64x64`, 2D DCT-II, low-frequency `16x16` block compared
//!   strictly greater than its median.
//! - dHash 256: box-resize each orientation to `17x16`, bit `(y, x)` is `px[y, x + 1] > px[y, x]`.
//!
//! Each 256-bit hash is stored as `[u64; 4]` (MSB-first within each word, matching `np.packbits`
//! bit order) so Hamming distance is four `XOR` + `count_ones` instructions.

use std::sync::OnceLock;

/// One 256-bit hash (`[u64; 4]`, MSB-first).
pub type Hash256 = [u64; 4];

/// 256-bit hashes across all 8 dihedral orientations (indices `0..8`).
pub type Hash8 = [Hash256; 8];

/// Hamming distance between two 256-bit hashes (`0..=256`).
#[must_use]
#[inline(always)]
pub const fn hamming(a: &Hash256, b: &Hash256) -> u32 {
    (a[0] ^ b[0]).count_ones()
        + (a[1] ^ b[1]).count_ones()
        + (a[2] ^ b[2]).count_ones()
        + (a[3] ^ b[3]).count_ones()
}

/// Minimum Hamming distance between `a[0]` and `b[o]` across all 8 orientations.
#[must_use]
#[inline(always)]
pub fn best_hamming8(a: &Hash8, b: &Hash8) -> u32 {
    best_hamming8_with_orient(a, b).0
}

/// Minimum Hamming distance and matching orientation index (`0..8`) between `a[0]` and `b[o]`.
#[must_use]
#[inline(always)]
pub fn best_hamming8_with_orient(a: &Hash8, b: &Hash8) -> (u32, u8) {
    let mut best = u32::MAX;
    let mut best_o = 0u8;
    for (o, bo) in b.iter().enumerate() {
        let d = hamming(&a[0], bo);
        if d < best {
            best = d;
            best_o = o as u8;
        }
    }
    (best, best_o)
}

/// Composites RGBA8 onto mid-gray (`128.0`) and returns `w * h` luma floats (`0.0..=255.0`).
#[must_use]
pub fn rgba_to_luma_on_mid_gray(rgba: &[u8], w: u32, h: u32) -> Vec<f32> {
    let n = (w as usize).saturating_mul(h as usize);
    let mut out = Vec::with_capacity(n);
    for px in rgba.as_chunks::<4>().0.iter().take(n) {
        let (r, g, b, a) = (
            f32::from(px[0]),
            f32::from(px[1]),
            f32::from(px[2]),
            f32::from(px[3]),
        );
        let luma = if px[3] == 255 {
            0.299 * r + 0.587 * g + 0.114 * b
        } else {
            let alpha = a / 255.0;
            let bg = 128.0 * (1.0 - alpha);
            let cr = r * alpha + bg;
            let cg = g * alpha + bg;
            let cb = b * alpha + bg;
            0.299 * cr + 0.587 * cg + 0.114 * cb
        };
        out.push(luma);
    }
    out
}

/// Computes `(phash8, dhash8)` from an RGBA8 thumbnail (`w x h`).
#[must_use]
pub fn compute_hashes(rgba: &[u8], w: u32, h: u32) -> (Hash8, Hash8) {
    if w == 0 || h == 0 || rgba.len() < (w as usize) * (h as usize) * 4 {
        return ([[0; 4]; 8], [[0; 4]; 8]);
    }
    let luma = rgba_to_luma_on_mid_gray(rgba, w, h);
    let ph8 = phash8(&luma, w as usize, h as usize);
    let dh8 = dhash8(&luma, w as usize, h as usize);
    (ph8, dh8)
}

// ---- separable box filter (matches Pillow `Image.BOX`) -------------------------------------

/// Separable box-filter resize of a grayscale `f32` image (`sw x sh` -> `dw x dh`).
#[must_use]
pub fn box_resize(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Vec::new();
    }
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let horiz = box_weights(sw, dw);
    let vert = box_weights(sh, dh);
    let mut tmp = vec![0.0f32; sh * dw];
    for y in 0..sh {
        let srow = &src[y * sw..(y + 1) * sw];
        let drow = &mut tmp[y * dw..(y + 1) * dw];
        for (dx, w) in horiz.iter().enumerate() {
            let mut acc = 0.0f32;
            for (k, &wt) in w.weights.iter().enumerate() {
                acc += srow[w.start + k] * wt;
            }
            drow[dx] = acc;
        }
    }
    let mut out = vec![0.0f32; dh * dw];
    for (dy, w) in vert.iter().enumerate() {
        let drow = &mut out[dy * dw..(dy + 1) * dw];
        for (k, &wt) in w.weights.iter().enumerate() {
            let srow = &tmp[(w.start + k) * dw..(w.start + k + 1) * dw];
            for (d, &s) in drow.iter_mut().zip(srow) {
                *d += s * wt;
            }
        }
    }
    out
}

struct TapWeights {
    start: usize,
    weights: Vec<f32>,
}

/// Pillow-compatible box filter weights for 1D resampling `src_len -> dst_len`.
fn box_weights(src_len: usize, dst_len: usize) -> Vec<TapWeights> {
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
        out.push(TapWeights { start, weights });
    }
    out
}

// ---- pHash 256 (8 orientations via 2D DCT-II dihedral symmetry) ----------------------------

/// First 16 rows of the 64x64 orthonormal DCT-II matrix (`16 * 64`).
fn dct16x64() -> &'static [[f32; 64]; 16] {
    static TABLE: OnceLock<[[f32; 64]; 16]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut c = [[0.0f32; 64]; 16];
        let scale = (2.0f64 / 64.0).sqrt();
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for (k, row) in c.iter_mut().enumerate() {
            let factor = if k == 0 { scale * inv_sqrt2 } else { scale };
            for (i, slot) in row.iter_mut().enumerate() {
                let angle = std::f64::consts::PI * (2 * i + 1) as f64 * k as f64 / (2.0 * 64.0);
                *slot = (factor * angle.cos()) as f32;
            }
        }
        c
    })
}

/// Computes 256-bit pHash across all 8 orientations.
///
/// Runs one `16x64` separable DCT-II on the `64x64` box-resized luma and derives all 8 dihedral
/// orientations using the exact DCT-II flip/transpose identities:
/// - horizontal flip multiplies column `v` by `(-1)^v`,
/// - vertical flip multiplies row `u` by `(-1)^u`,
/// - transpose swaps `(u, v) <-> (v, u)`.
#[must_use]
pub fn phash8(luma: &[f32], w: usize, h: usize) -> Hash8 {
    let g64 = box_resize(luma, w, h, 64, 64);
    let c = dct16x64();

    // T[u, x] = sum_y C[u, y] * g64[y, x]  (16 x 64)
    let mut t = [[0.0f32; 64]; 16];
    for u in 0..16 {
        let cu = &c[u];
        for y in 0..64 {
            let cy = cu[y];
            let grow = &g64[y * 64..(y + 1) * 64];
            for x in 0..64 {
                t[u][x] += cy * grow[x];
            }
        }
    }

    // D[u, v] = sum_x T[u, x] * C[v, x]  (16 x 16)
    let mut d = [[0.0f32; 16]; 16];
    for u in 0..16 {
        let tu = &t[u];
        for v in 0..16 {
            let cv = &c[v];
            let mut sum = 0.0f32;
            for x in 0..64 {
                sum += tu[x] * cv[x];
            }
            d[u][v] = sum;
        }
    }

    let mut out = [[0u64; 4]; 8];
    let mut buf = [0.0f32; 256];
    for (o, slot) in out.iter_mut().enumerate() {
        for u in 0..16 {
            for v in 0..16 {
                let (su, sv) = if o % 2 == 1 { (v, u) } else { (u, v) };
                let flip_u = matches!(o, 1 | 2 | 6 | 7) && (u & 1 == 1);
                let flip_v = matches!(o, 2 | 3 | 4 | 7) && (v & 1 == 1);
                let val = d[su][sv];
                buf[u * 16 + v] = if flip_u ^ flip_v { -val } else { val };
            }
        }
        *slot = pack_above_median(&buf);
    }
    out
}

fn pack_above_median(vals: &[f32; 256]) -> Hash256 {
    let mut sorted = *vals;
    sorted.sort_unstable_by(f32::total_cmp);
    let median = 0.5 * (sorted[127] + sorted[128]);
    let mut out = [0u64; 4];
    for (i, &v) in vals.iter().enumerate() {
        if v > median {
            out[i / 64] |= 1u64 << (63 - (i % 64));
        }
    }
    out
}

// ---- dHash 256 (8 orientations via 2 box resizes) ------------------------------------------

/// Computes 256-bit dHash across all 8 orientations.
///
/// Even orientations (`0, 2, 4, 6`) preserve `(w, h)` and share one `17x16` box resize; odd
/// orientations (`1, 3, 5, 7`) swap `(w, h)` and share one `16x17` box resize.
#[must_use]
pub fn dhash8(luma: &[f32], w: usize, h: usize) -> Hash8 {
    let even = box_resize(luma, w, h, 17, 16);
    let odd = box_resize(luma, w, h, 16, 17);
    let mut out = [[0u64; 4]; 8];
    for (o, slot) in out.iter_mut().enumerate() {
        let mut h256 = [0u64; 4];
        for r in 0..16 {
            for c in 0..16 {
                let (a, b) = match o {
                    // 0: identity on 17x16
                    0 => (even[r * 17 + c], even[r * 17 + c + 1]),
                    // 1: rot90 CCW on 16x17 -> out[r, c] = odd[c, 15 - r]
                    1 => (odd[c * 16 + (15 - r)], odd[(c + 1) * 16 + (15 - r)]),
                    // 2: rot180 on 17x16 -> out[r, c] = even[15 - r, 16 - c]
                    2 => (
                        even[(15 - r) * 17 + (16 - c)],
                        even[(15 - r) * 17 + (15 - c)],
                    ),
                    // 3: rot90 CW on 16x17 -> out[r, c] = odd[16 - c, r]
                    3 => (odd[(16 - c) * 16 + r], odd[(15 - c) * 16 + r]),
                    // 4: flipH on 17x16 -> out[r, c] = even[r, 16 - c]
                    4 => (even[r * 17 + (16 - c)], even[r * 17 + (15 - c)]),
                    // 5: transpose on 16x17 -> out[r, c] = odd[c, r]
                    5 => (odd[c * 16 + r], odd[(c + 1) * 16 + r]),
                    // 6: flipV on 17x16 -> out[r, c] = even[15 - r, c]
                    6 => (even[(15 - r) * 17 + c], even[(15 - r) * 17 + c + 1]),
                    // 7: transverse on 16x17 -> out[r, c] = odd[16 - c, 15 - r]
                    _ => (odd[(16 - c) * 16 + (15 - r)], odd[(15 - c) * 16 + (15 - r)]),
                };
                if b > a {
                    let bit = r * 16 + c;
                    h256[bit / 64] |= 1u64 << (63 - (bit % 64));
                }
            }
        }
        *slot = h256;
    }
    out
}

/// Converts a 256-bit hash to its 32-byte big-endian representation (identical to `np.packbits`).
#[must_use]
pub fn to_bytes(h: &Hash256) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in h.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_be_bytes());
    }
    out
}

/// Reconstructs a 256-bit hash from its 32-byte big-endian representation.
#[must_use]
pub fn from_bytes(b: &[u8; 32]) -> Hash256 {
    let mut out = [0u64; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u64::from_be_bytes(b[i * 8..(i + 1) * 8].try_into().unwrap_or([0; 8]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn orient_luma(src: &[f32], w: usize, h: usize, o: usize) -> (Vec<f32>, usize, usize) {
        let (ow, oh) = if o % 2 == 1 { (h, w) } else { (w, h) };
        let mut out = vec![0.0f32; ow * oh];
        for r in 0..oh {
            for c in 0..ow {
                let (sr, sc) = match o {
                    0 => (r, c),
                    1 => (c, w - 1 - r),
                    2 => (h - 1 - r, w - 1 - c),
                    3 => (h - 1 - c, r),
                    4 => (r, w - 1 - c),
                    5 => (c, r),
                    6 => (h - 1 - r, c),
                    _ => (h - 1 - c, w - 1 - r),
                };
                out[r * ow + c] = src[sr * w + sc];
            }
        }
        (out, ow, oh)
    }

    fn naive_phash_one(g64: &[f32]) -> Hash256 {
        let c = dct16x64();
        let mut d = [0.0f32; 256];
        for u in 0..16 {
            for v in 0..16 {
                let mut sum = 0.0f32;
                for y in 0..64 {
                    for x in 0..64 {
                        sum += c[u][y] * g64[y * 64 + x] * c[v][x];
                    }
                }
                d[u * 16 + v] = sum;
            }
        }
        pack_above_median(&d)
    }

    fn synthetic_luma(w: usize, h: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                // Asymmetric non-periodic pattern so all 8 orientations are distinct.
                let v = ((x * 7 + y * 13) % 251) as f32 * 0.5
                    + (x as f32 * 0.13).sin() * 40.0
                    + (y as f32 * 0.09).cos() * 30.0
                    + if x < w / 3 && y < h / 4 { 60.0 } else { 0.0 };
                out.push(v.clamp(0.0, 255.0));
            }
        }
        out
    }

    #[test]
    fn fast_phash8_matches_naive_dct_for_all_8_orientations() {
        let (w, h) = (97, 63);
        let luma = synthetic_luma(w, h);
        let fast = phash8(&luma, w, h);
        let g64 = box_resize(&luma, w, h, 64, 64);
        for (o, got) in fast.iter().enumerate() {
            let (og, _, _) = orient_luma(&g64, 64, 64, o);
            let expected = naive_phash_one(&og);
            assert_eq!(*got, expected, "pHash mismatch at orientation {o}");
        }
    }

    #[test]
    fn fast_dhash8_matches_naive_box_resize_for_all_8_orientations() {
        let (w, h) = (97, 63);
        let luma = synthetic_luma(w, h);
        let fast = dhash8(&luma, w, h);
        for (o, got) in fast.iter().enumerate() {
            let (ol, ow, oh) = orient_luma(&luma, w, h, o);
            let s = box_resize(&ol, ow, oh, 17, 16);
            let mut expected = [0u64; 4];
            for r in 0..16 {
                for c in 0..16 {
                    if s[r * 17 + c + 1] > s[r * 17 + c] {
                        let bit = r * 16 + c;
                        expected[bit / 64] |= 1u64 << (63 - (bit % 64));
                    }
                }
            }
            assert_eq!(*got, expected, "dHash mismatch at orientation {o}");
        }
    }

    #[test]
    fn rotated_picture_matches_with_zero_distance_in_corresponding_orientation() {
        let (w, h) = (80, 50);
        let luma = synthetic_luma(w, h);
        let a_ph = phash8(&luma, w, h);
        let a_dh = dhash8(&luma, w, h);

        for o in 0..8 {
            let (rot, rw, rh) = orient_luma(&luma, w, h, o);
            let b_ph = phash8(&rot, rw, rh);
            let b_dh = dhash8(&rot, rw, rh);
            // Rotating `a` by `o` gives `b[0]`, so `a[o]` == `b[0]` (and `best_hamming8` == 0).
            assert_eq!(hamming(&a_ph[o], &b_ph[0]), 0, "pHash orient {o}");
            assert_eq!(hamming(&a_dh[o], &b_dh[0]), 0, "dHash orient {o}");
            assert_eq!(best_hamming8(&b_ph, &a_ph), 0);
            assert_eq!(best_hamming8(&b_dh, &a_dh), 0);
        }
    }

    #[test]
    fn bytes_round_trip() {
        let h = [
            0x0123_4567_89AB_CDEF,
            0xFEDC_BA98_7654_3210,
            0xAAAA_5555_0000_FFFF,
            0x1111_2222_3333_4444,
        ];
        assert_eq!(from_bytes(&to_bytes(&h)), h);
    }
}
