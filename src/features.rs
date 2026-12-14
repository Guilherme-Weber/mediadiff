//! Stage 2 image features, green-blocking attributes, native premultiplied-RGBA pixel hasher,
//! compact binary cache encoding, and deterministic same-pixels grouping (v2 plan, steps 5, 6, 8).

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::header::ColorProfile;
use crate::paths::path_key;
use crate::phash::{self, Hash8};

/// Pipeline version stored in the SQLite `features` table for Stage 2 image features.
/// Bump this whenever decoding, normalization, attribute extraction, or hash math changes.
pub const STAGE2_PIPELINE: u32 = 1;

/// Model key stored in the SQLite `features` table for Stage 2 image features.
pub const STAGE2_MODEL: &str = "image-v1";

/// Binary encoding format version inside the `features.data` blob.
const BLOB_VERSION: u8 = 1;
const TAG_OK: u8 = 1;
const TAG_SKIPPED: u8 = 2;

/// Attributes that prevent a pair from ever being classified as green (v2 plan, step 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GreenAttrs {
    /// Number of frames (1 for still images; >1 for animated GIF/APNG/WebP or multi-page TIFF).
    pub frames: u32,
    /// True if any decoded pixel has `alpha < 255` (including PNG `tRNS` color keys).
    pub alpha_used: bool,
    /// True if any channel has more than 8 bits of precision (16-bit PNG/TIFF, 10/12-bit HEIF/AVIF).
    pub high_bit_depth: bool,
    /// True if HDR transfer (PQ/HLG) or a gain map is present.
    pub hdr: bool,
    /// Color profile classification (sRGB vs non-sRGB hash).
    pub color_profile: ColorProfile,
}

impl Default for GreenAttrs {
    fn default() -> Self {
        Self {
            frames: 1,
            alpha_used: false,
            high_bit_depth: false,
            hdr: false,
            color_profile: ColorProfile::Srgb,
        }
    }
}

/// Specific attribute differences that forbid a green verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GreenBlock {
    Frames,
    Alpha,
    BitDepth,
    Hdr,
    ColorProfile,
}

impl GreenBlock {
    /// Short lowercase label for reports and UI explanations.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Frames => "frames",
            Self::Alpha => "alpha",
            Self::BitDepth => "bits",
            Self::Hdr => "hdr",
            Self::ColorProfile => "profile",
        }
    }
}

impl GreenAttrs {
    /// Canonical key for grouping images whose attributes are green-compatible.
    #[must_use]
    pub const fn compat_key(&self) -> (u32, bool, bool, bool, [u8; 9]) {
        let prof = match self.color_profile {
            ColorProfile::Srgb => [0u8; 9],
            ColorProfile::NonSrgb(h) => [1, h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]],
        };
        let norm_frames = if self.frames <= 1 { 1 } else { self.frames };
        (
            norm_frames,
            self.alpha_used,
            self.high_bit_depth,
            self.hdr,
            prof,
        )
    }

    /// Lists every attribute difference that prevents two images from being green.
    #[must_use]
    pub fn blocking_diffs(&self, other: &Self) -> Vec<GreenBlock> {
        let mut out = Vec::new();
        let a_anim = self.frames > 1;
        let b_anim = other.frames > 1;
        if a_anim != b_anim || (a_anim && self.frames != other.frames) {
            out.push(GreenBlock::Frames);
        }
        if self.alpha_used != other.alpha_used {
            out.push(GreenBlock::Alpha);
        }
        if self.high_bit_depth != other.high_bit_depth {
            out.push(GreenBlock::BitDepth);
        }
        if self.hdr != other.hdr {
            out.push(GreenBlock::Hdr);
        }
        if self.color_profile != other.color_profile {
            out.push(GreenBlock::ColorProfile);
        }
        out
    }

    /// Returns `true` when no attribute blocks a green match.
    #[must_use]
    pub fn can_be_green(&self, other: &Self) -> bool {
        self.compat_key() == other.compat_key()
    }
}

/// Extracted Stage 2 features of one distinct image content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageFeatures {
    /// Width after EXIF orientation.
    pub width: u32,
    /// Height after EXIF orientation.
    pub height: u32,
    /// Attributes that block green matches.
    pub attrs: GreenAttrs,
    /// BLAKE3 hash of premultiplied native RGBA pixels after EXIF orientation (all frames).
    /// `None` when decoded scaled (e.g. DCT-scaled large JPEG, scaled WIC, or oversized animation);
    /// Stage 4 computes it lazily on demand only for matching candidates.
    pub pixel_hash: Option<[u8; 32]>,
    /// 256-bit pHash in all 8 dihedral orientations.
    pub phash8: Hash8,
    /// 256-bit dHash in all 8 dihedral orientations.
    pub dhash8: Hash8,
}

/// Category of why an image was skipped during Stage 2 decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SkipKind {
    TooLarge = 1,
    ZeroDimensions = 2,
    UnsupportedFormat = 3,
    Corrupt = 4,
    CodecUnavailable = 5,
    ExceedsReadBudget = 6,
}

impl SkipKind {
    #[must_use]
    pub const fn from_code(c: u8) -> Option<Self> {
        match c {
            1 => Some(Self::TooLarge),
            2 => Some(Self::ZeroDimensions),
            3 => Some(Self::UnsupportedFormat),
            4 => Some(Self::Corrupt),
            5 => Some(Self::CodecUnavailable),
            6 => Some(Self::ExceedsReadBudget),
            _ => None,
        }
    }

    /// Whether this skip should be persisted in the cache across scans.
    /// Missing system codecs (e.g. Windows HEIF/AV1 extensions) are not cached permanently so
    /// installing the extension lets the next scan decode those files automatically.
    #[must_use]
    pub const fn cacheable(self) -> bool {
        !matches!(self, Self::CodecUnavailable)
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TooLarge => "too large",
            Self::ZeroDimensions => "zero dimensions",
            Self::UnsupportedFormat => "unsupported format",
            Self::Corrupt => "corrupt or unreadable image",
            Self::CodecUnavailable => "codec unavailable",
            Self::ExceedsReadBudget => "exceeds read memory budget",
        }
    }
}

/// What Stage 2 stores in the cache for one content hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage2Result {
    Ok(Box<ImageFeatures>),
    Skipped { kind: SkipKind, reason: String },
}

impl Stage2Result {
    /// Encodes into a compact deterministic binary blob for `Cache::put_features`.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Self::Ok(f) => {
                let mut out = Vec::with_capacity(576);
                out.push(BLOB_VERSION);
                out.push(TAG_OK);
                out.extend_from_slice(&f.width.to_le_bytes());
                out.extend_from_slice(&f.height.to_le_bytes());
                out.extend_from_slice(&f.attrs.frames.to_le_bytes());
                let mut flags = 0u8;
                if f.attrs.alpha_used {
                    flags |= 1 << 0;
                }
                if f.attrs.high_bit_depth {
                    flags |= 1 << 1;
                }
                if f.attrs.hdr {
                    flags |= 1 << 2;
                }
                if f.pixel_hash.is_some() {
                    flags |= 1 << 3;
                }
                if matches!(f.attrs.color_profile, ColorProfile::NonSrgb(_)) {
                    flags |= 1 << 4;
                }
                out.push(flags);
                if let ColorProfile::NonSrgb(h) = f.attrs.color_profile {
                    out.extend_from_slice(&h);
                }
                if let Some(ph) = &f.pixel_hash {
                    out.extend_from_slice(ph);
                }
                for h in &f.phash8 {
                    out.extend_from_slice(&phash::to_bytes(h));
                }
                for h in &f.dhash8 {
                    out.extend_from_slice(&phash::to_bytes(h));
                }
                out
            }
            Self::Skipped { kind, reason } => {
                let reason_bytes = reason.as_bytes();
                let len = reason_bytes.len().min(u16::MAX as usize);
                let mut out = Vec::with_capacity(5 + len);
                out.push(BLOB_VERSION);
                out.push(TAG_SKIPPED);
                out.push(*kind as u8);
                out.extend_from_slice(&u16::try_from(len).unwrap_or(u16::MAX).to_le_bytes());
                out.extend_from_slice(&reason_bytes[..len]);
                out
            }
        }
    }

    /// Decodes a blob produced by [`Self::encode`]. Returns `None` if malformed or unknown version.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (&ver, &tag) = (bytes.first()?, bytes.get(1)?);
        if ver != BLOB_VERSION {
            return None;
        }
        match tag {
            TAG_OK => {
                let mut pos = 2usize;
                let width = u32::from_le_bytes(bytes.get(pos..pos + 4)?.try_into().ok()?);
                pos += 4;
                let height = u32::from_le_bytes(bytes.get(pos..pos + 4)?.try_into().ok()?);
                pos += 4;
                let frames = u32::from_le_bytes(bytes.get(pos..pos + 4)?.try_into().ok()?);
                pos += 4;
                let flags = *bytes.get(pos)?;
                pos += 1;
                let color_profile = if flags & (1 << 4) != 0 {
                    let h: [u8; 8] = bytes.get(pos..pos + 8)?.try_into().ok()?;
                    pos += 8;
                    ColorProfile::NonSrgb(h)
                } else {
                    ColorProfile::Srgb
                };
                let pixel_hash = if flags & (1 << 3) != 0 {
                    let h: [u8; 32] = bytes.get(pos..pos + 32)?.try_into().ok()?;
                    pos += 32;
                    Some(h)
                } else {
                    None
                };
                let mut phash8 = [[0u64; 4]; 8];
                for slot in &mut phash8 {
                    let chunk: [u8; 32] = bytes.get(pos..pos + 32)?.try_into().ok()?;
                    pos += 32;
                    *slot = phash::from_bytes(&chunk);
                }
                let mut dhash8 = [[0u64; 4]; 8];
                for slot in &mut dhash8 {
                    let chunk: [u8; 32] = bytes.get(pos..pos + 32)?.try_into().ok()?;
                    pos += 32;
                    *slot = phash::from_bytes(&chunk);
                }
                if pos != bytes.len() {
                    return None;
                }
                Some(Self::Ok(Box::new(ImageFeatures {
                    width,
                    height,
                    attrs: GreenAttrs {
                        frames: frames.max(1),
                        alpha_used: flags & (1 << 0) != 0,
                        high_bit_depth: flags & (1 << 1) != 0,
                        hdr: flags & (1 << 2) != 0,
                        color_profile,
                    },
                    pixel_hash,
                    phash8,
                    dhash8,
                })))
            }
            TAG_SKIPPED => {
                let kind = SkipKind::from_code(*bytes.get(2)?)?;
                let len = u16::from_le_bytes(bytes.get(3..5)?.try_into().ok()?) as usize;
                let end = 5usize.checked_add(len)?;
                if end != bytes.len() {
                    return None;
                }
                let reason = String::from_utf8_lossy(&bytes[5..end]).into_owned();
                Some(Self::Skipped { kind, reason })
            }
            _ => None,
        }
    }
}

// ---- Premultiplied RGBA native pixel hasher ------------------------------------------------

/// Streaming BLAKE3 hasher over premultiplied RGBA8 pixels at native resolution.
///
/// Premultiplying RGB by alpha (`(c * a + 127) / 255`) ensures that arbitrary RGB values under
/// fully transparent pixels (`a == 0`) do not break "same pixels" matching across encoders.
/// Opaque RGB images are expanded to `(r, g, b, 255)` so an opaque 24-bit PNG/BMP/JPEG hashes
/// identically to the equivalent 32-bit RGBA PNG.
pub struct PixelHasher {
    hasher: blake3::Hasher,
    scratch: Vec<u8>,
}

impl Default for PixelHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl PixelHasher {
    #[must_use]
    pub fn new() -> Self {
        Self {
            hasher: blake3::Hasher::new(),
            scratch: Vec::new(),
        }
    }

    /// Starts a frame of dimensions `(width, height)`.
    pub fn begin_frame(&mut self, width: u32, height: u32) {
        self.hasher.update(&width.to_le_bytes());
        self.hasher.update(&height.to_le_bytes());
    }

    /// Feeds tightly packed RGBA8 pixels (any multiple of 4 bytes), premultiplying RGB by alpha.
    pub fn update_rgba(&mut self, rgba: &[u8]) {
        // Fast path: if every pixel in the slice is fully opaque, premultiplication is identity.
        if rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255) {
            self.hasher.update(rgba);
            return;
        }
        const CHUNK_PIXELS: usize = 4096;
        self.scratch.clear();
        self.scratch.reserve(CHUNK_PIXELS * 4);
        for chunk in rgba.chunks(CHUNK_PIXELS * 4) {
            self.scratch.clear();
            for px in chunk.as_chunks::<4>().0 {
                let a = u16::from(px[3]);
                if a == 255 {
                    self.scratch.extend_from_slice(px);
                } else if a == 0 {
                    self.scratch.extend_from_slice(&[0, 0, 0, 0]);
                } else {
                    let r = ((u16::from(px[0]) * a + 127) / 255) as u8;
                    let g = ((u16::from(px[1]) * a + 127) / 255) as u8;
                    let b = ((u16::from(px[2]) * a + 127) / 255) as u8;
                    self.scratch.extend_from_slice(&[r, g, b, px[3]]);
                }
            }
            self.hasher.update(&self.scratch);
        }
    }

    /// Feeds tightly packed opaque RGB8 pixels (expanded to `(r, g, b, 255)`).
    pub fn update_rgb(&mut self, rgb: &[u8]) {
        const CHUNK_PIXELS: usize = 4096;
        self.scratch.clear();
        self.scratch.reserve(CHUNK_PIXELS * 4);
        for chunk in rgb.chunks(CHUNK_PIXELS * 3) {
            self.scratch.clear();
            for px in chunk.as_chunks::<3>().0 {
                self.scratch.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            self.hasher.update(&self.scratch);
        }
    }

    /// Returns the 32-byte BLAKE3 pixel hash.
    #[must_use]
    pub fn finalize(self) -> [u8; 32] {
        *self.hasher.finalize().as_bytes()
    }
}

// ---- Deterministic same-pixels grouping ----------------------------------------------------

/// One distinct content hash belonging to a same-pixels group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamePixelsMember {
    pub content_hash: [u8; 32],
    /// Representative path of this content (lowest path key).
    pub representative: PathBuf,
}

/// Distinct image files (different byte hashes, e.g. PNG vs BMP or metadata-stripped JPEG) that
/// decode to identical native pixels and share green-compatible attributes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamePixelsGroup {
    pub pixel_hash: [u8; 32],
    pub width: u32,
    pub height: u32,
    pub members: Vec<SamePixelsMember>,
}

/// Groups distinct content representatives that have identical native `pixel_hash` and
/// green-compatible [`GreenAttrs`]. Deterministic regardless of input order.
#[must_use]
pub fn group_same_pixels(items: &[(PathBuf, [u8; 32], &ImageFeatures)]) -> Vec<SamePixelsGroup> {
    type Key = ([u8; 32], (u32, bool, bool, bool, [u8; 9]));
    type Bucket = (u32, u32, BTreeMap<[u8; 32], PathBuf>);
    let mut buckets: BTreeMap<Key, Bucket> = BTreeMap::new();
    for (path, content_hash, feat) in items {
        let Some(ph) = feat.pixel_hash else { continue };
        let key = (ph, feat.attrs.compat_key());
        let entry = buckets
            .entry(key)
            .or_insert_with(|| (feat.width, feat.height, BTreeMap::new()));
        entry
            .2
            .entry(*content_hash)
            .and_modify(|existing| {
                if path_key(path) < path_key(existing) {
                    existing.clone_from(path);
                }
            })
            .or_insert_with(|| path.clone());
    }
    let mut groups = Vec::new();
    for ((pixel_hash, _), (width, height, members_map)) in buckets {
        if members_map.len() < 2 {
            continue;
        }
        let mut members: Vec<SamePixelsMember> = members_map
            .into_iter()
            .map(|(content_hash, representative)| SamePixelsMember {
                content_hash,
                representative,
            })
            .collect();
        members.sort_by(|a, b| {
            path_key(&a.representative)
                .cmp(&path_key(&b.representative))
                .then_with(|| a.content_hash.cmp(&b.content_hash))
        });
        groups.push(SamePixelsGroup {
            pixel_hash,
            width,
            height,
            members,
        });
    }
    groups.sort_by(|a, b| {
        b.members
            .len()
            .cmp(&a.members.len())
            .then_with(|| a.pixel_hash.cmp(&b.pixel_hash))
    });
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn pixel_hasher_premultiplies_and_matches_rgb_with_opaque_rgba() {
        let rgb = [10u8, 20, 30, 200, 150, 100];
        let rgba_opaque = [10u8, 20, 30, 255, 200, 150, 100, 255];
        let mut h1 = PixelHasher::new();
        h1.begin_frame(2, 1);
        h1.update_rgb(&rgb);
        let mut h2 = PixelHasher::new();
        h2.begin_frame(2, 1);
        h2.update_rgba(&rgba_opaque);
        assert_eq!(h1.finalize(), h2.finalize());

        // Different hidden RGB under fully transparent pixel (a = 0) must hash identically.
        let t1 = [10u8, 20, 30, 0, 100, 200, 50, 128];
        let t2 = [255u8, 0, 123, 0, 100, 200, 50, 128];
        let mut ht1 = PixelHasher::new();
        ht1.begin_frame(2, 1);
        ht1.update_rgba(&t1);
        let mut ht2 = PixelHasher::new();
        ht2.begin_frame(2, 1);
        ht2.update_rgba(&t2);
        assert_eq!(ht1.finalize(), ht2.finalize());
    }

    #[test]
    fn blocking_attrs_prevent_same_pixels_grouping() {
        let f_8bit = ImageFeatures {
            width: 10,
            height: 10,
            attrs: GreenAttrs::default(),
            pixel_hash: Some([7; 32]),
            phash8: [[0; 4]; 8],
            dhash8: [[0; 4]; 8],
        };
        let f_16bit = ImageFeatures {
            attrs: GreenAttrs {
                high_bit_depth: true,
                ..GreenAttrs::default()
            },
            ..f_8bit
        };
        let f_8bit_copy = f_8bit.clone();
        let items = [
            (PathBuf::from(r"F:\a.png"), [1; 32], &f_8bit),
            (PathBuf::from(r"F:\b.bmp"), [2; 32], &f_8bit_copy),
            (PathBuf::from(r"F:\c_16.png"), [3; 32], &f_16bit),
        ];
        let groups = group_same_pixels(&items);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].members.len(), 2);
        assert_eq!(
            f_8bit.attrs.blocking_diffs(&f_16bit.attrs),
            [GreenBlock::BitDepth]
        );
    }

    #[test]
    fn stage2_result_round_trips_both_variants() {
        let ok = Stage2Result::Ok(Box::new(ImageFeatures {
            width: 1920,
            height: 1080,
            attrs: GreenAttrs {
                frames: 3,
                alpha_used: true,
                high_bit_depth: true,
                hdr: true,
                color_profile: ColorProfile::NonSrgb([1, 2, 3, 4, 5, 6, 7, 8]),
            },
            pixel_hash: Some([0xAB; 32]),
            phash8: [[0x11; 4]; 8],
            dhash8: [[0x22; 4]; 8],
        }));
        assert_eq!(Stage2Result::decode(&ok.encode()), Some(ok));

        let ok_no_px = Stage2Result::Ok(Box::new(ImageFeatures {
            width: 4000,
            height: 3000,
            attrs: GreenAttrs::default(),
            pixel_hash: None,
            phash8: [[0x33; 4]; 8],
            dhash8: [[0x44; 4]; 8],
        }));
        assert_eq!(Stage2Result::decode(&ok_no_px.encode()), Some(ok_no_px));

        let skip = Stage2Result::Skipped {
            kind: SkipKind::TooLarge,
            reason: "50000x50000 exceeds 300 MP limit".into(),
        };
        assert_eq!(Stage2Result::decode(&skip.encode()), Some(skip));
    }

    proptest! {
        #[test]
        fn blob_decoder_never_panics(data in proptest::collection::vec(any::<u8>(), 0..700)) {
            let _ = Stage2Result::decode(&data);
        }
    }
}
