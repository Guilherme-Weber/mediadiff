//! Bounds-checked image header and attribute parser (v2 plan, steps 5 and 7).
//!
//! Reads dimensions, EXIF orientation, frame count, bit depth, HDR/gain-map markers and color
//! profile from untrusted file bytes **before** any decoder allocates memory. No indexing without
//! bounds checks, no allocation sized by an untrusted field (ICC profiles are capped at
//! [`MAX_ICC_BYTES`]), and malformed inputs return partial or default info rather than panicking.

use std::io::Read as _;
use std::path::Path;

use crate::format::{self, Kind};

/// Maximum header prefix read when inspecting copy metadata on disk (256 KiB).
const MAX_METADATA_READ_BYTES: u64 = 256 * 1024;

/// Maximum ICC profile size extracted from headers (4 MiB). Larger payloads are ignored.
pub const MAX_ICC_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of chunks / markers / boxes / IFD entries walked in one file.
const MAX_ITEMS: usize = 4096;

/// EXIF orientation tag (`0x0112`, values 1..=8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Orientation {
    #[default]
    Normal = 1,
    FlipH = 2,
    Rot180 = 3,
    FlipV = 4,
    Transpose = 5,
    Rot90 = 6,
    Transverse = 7,
    Rot270 = 8,
}

impl Orientation {
    /// Converts a raw EXIF orientation tag (1..=8); invalid values fall back to [`Self::Normal`].
    #[must_use]
    pub const fn from_exif(v: u16) -> Self {
        match v {
            2 => Self::FlipH,
            3 => Self::Rot180,
            4 => Self::FlipV,
            5 => Self::Transpose,
            6 => Self::Rot90,
            7 => Self::Transverse,
            8 => Self::Rot270,
            _ => Self::Normal,
        }
    }

    /// Whether this orientation swaps width and height.
    #[must_use]
    pub const fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rot90 | Self::Transverse | Self::Rot270
        )
    }

    /// Dimensions after applying this orientation.
    #[must_use]
    pub const fn apply_dims(self, w: u32, h: u32) -> (u32, u32) {
        if self.swaps_axes() { (h, w) } else { (w, h) }
    }
}

/// Coding-Independent Code Points (ITU-T H.273 / PNG `cICP` / ISO-BMFF `nclx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cicp {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub full_range: bool,
}

impl Cicp {
    /// PQ (SMPTE ST 2084, 16) or HLG (ARIB STD-B67, 18) transfer characteristics.
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        matches!(self.transfer, 16 | 18)
    }

    /// Standard sRGB / BT.709 primaries (1) with sRGB (13) or BT.709 (1) transfer.
    #[must_use]
    pub const fn is_srgb(self) -> bool {
        self.primaries == 1 && matches!(self.transfer, 1 | 13)
    }
}

/// Color profile classification used as a green-blocking attribute.
///
/// Untagged images and images carrying a standard sRGB profile both map to [`Self::Srgb`], so an
/// sRGB PNG with an embedded `sRGB IEC61966-2.1` profile can still match its untagged JPEG copy.
/// Wide-gamut (Display P3, Adobe RGB, BT.2020), linear, CMYK or custom profiles map to
/// [`Self::NonSrgb`] keyed by an 8-byte hash so two copies sharing the same profile still match,
/// while differing profiles block green.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ColorProfile {
    #[default]
    Srgb,
    NonSrgb([u8; 8]),
}

impl ColorProfile {
    /// Classifies an ICC profile blob.
    #[must_use]
    pub fn from_icc(icc: &[u8]) -> Self {
        if is_standard_srgb_icc(icc) {
            Self::Srgb
        } else {
            Self::NonSrgb(hash8(b"icc:", icc))
        }
    }

    /// Classifies a CICP tuple.
    #[must_use]
    pub fn from_cicp(c: Cicp) -> Self {
        if c.is_srgb() {
            Self::Srgb
        } else {
            Self::NonSrgb(hash8(
                b"cicp:",
                &[c.primaries, c.transfer, c.matrix, u8::from(c.full_range)],
            ))
        }
    }

    /// Profile tag for CMYK images that carry no embedded ICC profile.
    #[must_use]
    pub fn untagged_cmyk() -> Self {
        Self::NonSrgb(hash8(b"cmyk:", &[]))
    }
}

fn hash8(prefix: &[u8], data: &[u8]) -> [u8; 8] {
    let mut h = blake3::Hasher::new();
    h.update(prefix);
    h.update(data);
    let out = h.finalize();
    let b = out.as_bytes();
    [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]
}

/// Header facts parsed from raw file bytes without running a full image decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHeader {
    pub kind: Kind,
    /// Raw coded width (before EXIF orientation); `0` if not found in the header.
    pub width: u32,
    /// Raw coded height (before EXIF orientation); `0` if not found in the header.
    pub height: u32,
    /// EXIF orientation (`Normal` if absent or invalid).
    pub orientation: Orientation,
    /// Number of frames (1 for still images; >1 for animated GIF/APNG/WebP or multi-page TIFF).
    pub frames: u32,
    /// More than 8 bits per channel (e.g. 16-bit PNG/TIFF, 10/12-bit HEIF/AVIF/JPEG).
    /// Palette bit-packing (1/2/4-bit PNG) is *not* high bit depth.
    pub high_bit_depth: bool,
    /// HDR transfer (PQ/HLG) or gain map detected.
    pub hdr: bool,
    /// Green-blocking color profile classification.
    pub color_profile: ColorProfile,
    /// Whether the coded pixel data is CMYK/YCCK.
    pub cmyk: bool,
    /// Embedded ICC profile bytes (when extracted from the container, capped at [`MAX_ICC_BYTES`]).
    pub icc_profile: Option<Vec<u8>>,
    /// Coding-independent code points when present (`cICP` or `nclx`).
    pub cicp: Option<Cicp>,
    /// True if PNG has an `iCCP` chunk whose decompressed bytes are read by the PNG decoder.
    pub has_compressed_icc: bool,
    /// True if an ISO-BMFF container (AVIF/HEIF) declares an auxiliary alpha plane (`auxC`).
    /// Windows WIC's AVIF codec drops auxiliary alpha, so this preserves the green-blocking flag.
    pub has_alpha_aux: bool,
    /// EXIF original capture date (`DateTimeOriginal` tag `0x9003`, fallback `DateTime` `0x0132`),
    /// normalized to `"YYYY-MM-DD"`.
    pub exif_date_original: Option<String>,
    /// True when the container carries an EXIF block.
    pub has_exif: bool,
    /// True when the container carries an XMP packet.
    pub has_xmp: bool,
}

impl ParsedHeader {
    fn empty(kind: Kind) -> Self {
        Self {
            kind,
            width: 0,
            height: 0,
            orientation: Orientation::Normal,
            frames: 1,
            high_bit_depth: false,
            hdr: false,
            color_profile: ColorProfile::Srgb,
            cmyk: false,
            icc_profile: None,
            cicp: None,
            has_compressed_icc: false,
            has_alpha_aux: false,
            exif_date_original: None,
            has_exif: false,
            has_xmp: false,
        }
    }

    /// True when the container embeds an ICC color profile (raw or PNG `iCCP`).
    #[must_use]
    pub fn has_icc(&self) -> bool {
        self.icc_profile.is_some() || self.has_compressed_icc
    }

    /// Raw coded pixel count (`width * height`), using `u64` to avoid overflow.
    #[must_use]
    pub fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// Dimensions after applying [`Self::orientation`].
    #[must_use]
    pub const fn oriented_dims(&self) -> (u32, u32) {
        self.orientation.apply_dims(self.width, self.height)
    }
}

/// Lightweight per-copy metadata displayed in the comparer to aid tie-breaking between duplicate
/// copies (format, oriented pixel dimensions, EXIF capture date, plus EXIF / ICC / XMP presence).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CopyMetadata {
    /// Short format label (e.g. `"png"`, `"jpeg"`).
    pub format_label: Option<&'static str>,
    /// Oriented image width in pixels (`0` if unknown).
    pub width: u32,
    /// Oriented image height in pixels (`0` if unknown).
    pub height: u32,
    /// EXIF `DateTimeOriginal` (`0x9003`, fallback `DateTime` `0x0132`) formatted as `"YYYY-MM-DD"`.
    pub exif_date: Option<String>,
    pub has_exif: bool,
    pub has_icc: bool,
    pub has_xmp: bool,
}

impl CopyMetadata {
    /// Builds a compact presence summary such as `"EXIF · ICC"` (empty if no metadata markers).
    #[must_use]
    pub fn tags_label(&self) -> String {
        let mut parts = Vec::with_capacity(3);
        if self.has_exif {
            parts.push("EXIF");
        }
        if self.has_icc {
            parts.push("ICC");
        }
        if self.has_xmp {
            parts.push("XMP");
        }
        parts.join("·")
    }
}

/// Reads at most 256 KiB from `path` and parses lightweight metadata flags and EXIF capture date.
/// Never panics and returns `None` if the file cannot be read.
#[must_use]
pub fn inspect_file_metadata(path: &Path) -> Option<CopyMetadata> {
    let f = std::fs::File::open(path).ok()?;
    let mut buf = Vec::new();
    f.take(MAX_METADATA_READ_BYTES).read_to_end(&mut buf).ok()?;
    if buf.is_empty() {
        return None;
    }
    let kind = format::sniff(&buf[..buf.len().min(format::SNIFF_LEN)], path);
    let h = parse(kind, &buf);
    let (width, height) = h.oriented_dims();
    Some(CopyMetadata {
        format_label: kind.is_image().then_some(kind.label()),
        width,
        height,
        exif_date: h.exif_date_original.clone(),
        has_exif: h.has_exif,
        has_icc: h.has_icc(),
        has_xmp: h.has_xmp,
    })
}

/// Parses header metadata for `data` of format `kind`. Never panics on any input.
#[must_use]
pub fn parse(kind: Kind, data: &[u8]) -> ParsedHeader {
    let mut h = ParsedHeader::empty(kind);
    match kind {
        Kind::Jpeg => parse_jpeg(data, &mut h),
        Kind::Png => parse_png(data, &mut h),
        Kind::Gif => parse_gif(data, &mut h),
        Kind::WebP => parse_webp(data, &mut h),
        Kind::Bmp => parse_bmp(data, &mut h),
        Kind::Tiff => parse_tiff(data, &mut h),
        Kind::Ico => parse_ico(data, &mut h),
        Kind::Heif | Kind::Avif => parse_isobmff(data, &mut h),
        _ => {}
    }
    // Derive color_profile from CICP / ICC / CMYK if not already finalized.
    if let Some(c) = h.cicp {
        if c.is_hdr() {
            h.hdr = true;
        }
        if !c.is_srgb() {
            h.color_profile = ColorProfile::from_cicp(c);
        }
    }
    if let Some(icc) = &h.icc_profile {
        if let Some(c) = icc_cicp_tag(icc)
            && c.is_hdr()
        {
            h.hdr = true;
        }
        if icc.get(16..20) == Some(b"CMYK") {
            h.cmyk = true;
        }
        let prof = ColorProfile::from_icc(icc);
        if prof != ColorProfile::Srgb {
            h.color_profile = prof;
        }
    } else if h.cmyk && h.color_profile == ColorProfile::Srgb {
        h.color_profile = ColorProfile::untagged_cmyk();
    }
    h
}

// ---- byte reading helpers ------------------------------------------------------------------

fn u16_be(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn u16_le(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn u32_be(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn u32_le(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn i32_le(b: &[u8], at: usize) -> Option<i32> {
    Some(i32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn u64_be(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}

fn has_hdr_gainmap_text(buf: &[u8]) -> bool {
    contains_bytes(buf, b"hdrgm")
        || contains_bytes(buf, b"GainMap")
        || contains_bytes(buf, b"urn:com:photo:aux:hdrgainmap")
        || contains_bytes(buf, b"urn:iso:std:iso:ts:21496:-1")
}

// ---- ICC profile classification ------------------------------------------------------------

/// Returns whether an ICC profile describes standard sRGB (not linear, not wide gamut, not CMYK).
#[must_use]
pub fn is_standard_srgb_icc(icc: &[u8]) -> bool {
    if icc.len() < 132 {
        return false;
    }
    let cs = &icc[16..20];
    if cs != b"RGB " && cs != b"GRAY" {
        return false;
    }
    if let Some(c) = icc_cicp_tag(icc) {
        return c.is_srgb();
    }
    let Some(desc) = icc_description(icc) else {
        return false;
    };
    let lower = desc.to_ascii_lowercase();
    let looks_srgb = lower.contains("srgb")
        || lower.contains("iec61966-2.1")
        || lower.contains("iec 61966-2.1")
        || lower.contains("iec61966 2.1");
    if !looks_srgb {
        return false;
    }
    // Exclude wide-gamut, linear, HDR, or non-standard profiles whose description mentions "sRGB".
    let disqualifiers = [
        "linear",
        "scrgb",
        "display p3",
        "p3",
        "2020",
        "pq",
        "hlg",
        "hdr",
        "adobe",
        "prophoto",
        "wide",
        "romm",
        "aces",
    ];
    !disqualifiers.iter().any(|d| lower.contains(d))
}

fn icc_find_tag<'a>(icc: &'a [u8], want: &[u8; 4]) -> Option<&'a [u8]> {
    let count = u32_be(icc, 128)? as usize;
    for i in 0..count.min(256) {
        let entry = 132usize.checked_add(i.checked_mul(12)?)?;
        let sig = icc.get(entry..entry + 4)?;
        if sig == want {
            let off = u32_be(icc, entry + 4)? as usize;
            let len = u32_be(icc, entry + 8)? as usize;
            let end = off.checked_add(len)?;
            return icc.get(off..end);
        }
    }
    None
}

pub(crate) fn icc_cicp_tag(icc: &[u8]) -> Option<Cicp> {
    let tag = icc_find_tag(icc, b"cicp")?;
    if tag.get(0..4) != Some(b"cicp") || tag.len() < 12 {
        return None;
    }
    Some(Cicp {
        primaries: tag[8],
        transfer: tag[9],
        matrix: tag[10],
        full_range: tag[11] != 0,
    })
}

fn icc_description(icc: &[u8]) -> Option<String> {
    let tag = icc_find_tag(icc, b"desc")?;
    let ty = tag.get(0..4)?;
    if ty == b"desc" {
        let len = (u32_be(tag, 8)? as usize).min(256);
        let raw = tag.get(12..12 + len)?;
        let raw = raw.split(|&b| b == 0).next().unwrap_or(raw);
        return Some(String::from_utf8_lossy(raw).into_owned());
    }
    if ty == b"mluc" {
        let count = u32_be(tag, 8)? as usize;
        if count == 0 {
            return None;
        }
        // First record: offset 16 + 12 bytes (lang 2, country 2, len 4, offset 4).
        let str_len = (u32_be(tag, 20)? as usize).min(512);
        let str_off = u32_be(tag, 24)? as usize;
        let end = str_off.checked_add(str_len)?;
        let raw = tag.get(str_off..end)?;
        let u16s: Vec<u16> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes(*c))
            .collect();
        return Some(String::from_utf16_lossy(&u16s));
    }
    None
}

// ---- EXIF / TIFF IFD0 orientation & capture date helper ------------------------------------

/// Validates an EXIF ASCII date (`"YYYY:MM:DD..."` or `"YYYY-MM-DD..."`) and normalizes it to
/// `"YYYY-MM-DD"`.
fn parse_exif_date_ascii(raw: &[u8]) -> Option<String> {
    if raw.len() < 10 {
        return None;
    }
    let y = &raw[0..4];
    let sep1 = raw[4];
    let m = &raw[5..7];
    let sep2 = raw[7];
    let d = &raw[8..10];
    if !matches!(sep1, b':' | b'-') || sep1 != sep2 {
        return None;
    }
    if !(y.iter().all(u8::is_ascii_digit)
        && m.iter().all(u8::is_ascii_digit)
        && d.iter().all(u8::is_ascii_digit))
    {
        return None;
    }
    let year: u16 = std::str::from_utf8(y).ok()?.parse().ok()?;
    let month: u8 = std::str::from_utf8(m).ok()?.parse().ok()?;
    let day: u8 = std::str::from_utf8(d).ok()?.parse().ok()?;
    if !(1900..=2200).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some(format!("{year:04}-{month:02}-{day:02}"))
}

/// Reads an EXIF ASCII date tag entry at offset `e` in `tiff`.
fn read_tiff_date_entry(tiff: &[u8], e: usize, le: bool) -> Option<String> {
    let ty = tiff_u16(tiff, e + 2, le)?;
    let count = tiff_u32(tiff, e + 4, le)? as usize;
    if ty != 2 || !(10..=64).contains(&count) {
        return None;
    }
    let off = tiff_u32(tiff, e + 8, le)? as usize;
    let end = off.checked_add(count)?;
    parse_exif_date_ascii(tiff.get(off..end)?)
}

/// Walks an Exif sub-IFD (pointed to by IFD0 tag `0x8769`) looking for `DateTimeOriginal` (`0x9003`)
/// or `DateTimeDigitized` (`0x9004`).
fn parse_exif_subifd_date(tiff: &[u8], exif_ifd: usize, le: bool) -> Option<String> {
    let n = tiff_u16(tiff, exif_ifd, le)? as usize;
    let mut digitized: Option<String> = None;
    for i in 0..n.min(512) {
        let e = exif_ifd.checked_add(2)?.checked_add(i.checked_mul(12)?)?;
        match tiff_u16(tiff, e, le)? {
            0x9003 => {
                if let Some(d) = read_tiff_date_entry(tiff, e, le) {
                    return Some(d);
                }
            }
            0x9004 if digitized.is_none() => {
                digitized = read_tiff_date_entry(tiff, e, le);
            }
            _ => {}
        }
    }
    digitized
}

/// Reads EXIF orientation (`0x0112`) and original capture date (`0x9003` / `0x0132`) from a raw
/// TIFF block (starting with `II` or `MM`).
fn parse_exif_block(tiff: &[u8], h: &mut ParsedHeader) {
    h.has_exif = true;
    let Some(le) = tiff.get(0..2).and_then(|sig| match sig {
        b"II" => Some(true),
        b"MM" => Some(false),
        _ => None,
    }) else {
        return;
    };
    if tiff_u16(tiff, 2, le) != Some(42) {
        return;
    }
    let Some(ifd) = tiff_u32(tiff, 4, le).map(|v| v as usize) else {
        return;
    };
    let Some(n) = tiff_u16(tiff, ifd, le).map(usize::from) else {
        return;
    };
    let mut fallback_datetime: Option<String> = None;
    let mut exif_subifd: Option<usize> = None;
    for i in 0..n.min(512) {
        let Some(e) = ifd
            .checked_add(2)
            .and_then(|o| o.checked_add(i.checked_mul(12)?))
        else {
            break;
        };
        let Some(tag) = tiff_u16(tiff, e, le) else {
            break;
        };
        match tag {
            0x0112 => {
                if let Some(val) = tiff_u16(tiff, e + 8, le) {
                    h.orientation = Orientation::from_exif(val);
                }
            }
            0x0132 if fallback_datetime.is_none() => {
                fallback_datetime = read_tiff_date_entry(tiff, e, le);
            }
            0x8769 => {
                if let Some(off) = tiff_u32(tiff, e + 8, le) {
                    exif_subifd = Some(off as usize);
                }
            }
            _ => {}
        }
    }
    if h.exif_date_original.is_none() {
        let sub_date = exif_subifd.and_then(|off| parse_exif_subifd_date(tiff, off, le));
        h.exif_date_original = sub_date.or(fallback_datetime);
    }
}

fn tiff_u16(b: &[u8], at: usize, le: bool) -> Option<u16> {
    if le { u16_le(b, at) } else { u16_be(b, at) }
}

fn tiff_u32(b: &[u8], at: usize, le: bool) -> Option<u32> {
    if le { u32_le(b, at) } else { u32_be(b, at) }
}

// ---- JPEG ----------------------------------------------------------------------------------

fn parse_jpeg(data: &[u8], h: &mut ParsedHeader) {
    if data.get(0..2) != Some(&[0xFF, 0xD8]) {
        return;
    }
    let mut pos = 2usize;
    let mut icc_chunks: Vec<(u8, &[u8])> = Vec::new();
    let mut icc_total_chunks: u8 = 0;
    let mut components: u8 = 0;
    let mut adobe_transform: Option<u8> = None;

    for _ in 0..MAX_ITEMS {
        // Every JPEG marker segment begins with 0xFF (followed by optional 0xFF fill bytes).
        if data.get(pos) != Some(&0xFF) {
            break;
        }
        while data.get(pos) == Some(&0xFF) {
            pos += 1;
        }
        let Some(&marker) = data.get(pos) else { break };
        pos += 1;
        if marker == 0xD9 || marker == 0xDA {
            // EOI or SOS (scan data follows).
            break;
        }
        // Standalone markers without length (RST0..RST7, SOI, TEM).
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        let Some(seg_len) = u16_be(data, pos).map(usize::from) else {
            break;
        };
        if seg_len < 2 {
            break;
        }
        let payload_start = pos + 2;
        let Some(next) = pos.checked_add(seg_len) else {
            break;
        };
        let Some(payload) = data.get(payload_start..next) else {
            break;
        };
        pos = next;

        match marker {
            // SOF markers (excluding DHT 0xC4, JPG 0xC8, DAC 0xCC).
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                if h.width == 0
                    && let (Some(&prec), Some(height), Some(width), Some(&comp)) = (
                        payload.first(),
                        u16_be(payload, 1),
                        u16_be(payload, 3),
                        payload.get(5),
                    )
                {
                    h.width = u32::from(width);
                    h.height = u32::from(height);
                    if prec > 8 {
                        h.high_bit_depth = true;
                    }
                    components = comp;
                }
            }
            0xE1 => {
                // APP1: EXIF or XMP.
                if let Some(tiff) = payload.strip_prefix(b"Exif\0\0") {
                    parse_exif_block(tiff, h);
                } else if payload.starts_with(b"http://ns.adobe.com/xap/1.0/\0") {
                    h.has_xmp = true;
                    if has_hdr_gainmap_text(payload) {
                        h.hdr = true;
                    }
                }
            }
            0xE2 => {
                // APP2: ICC_PROFILE or ISO 21496-1 gain map or MPF.
                if let Some(rest) = payload.strip_prefix(b"ICC_PROFILE\0") {
                    if let (Some(&seq), Some(&total), Some(chunk)) =
                        (rest.first(), rest.get(1), rest.get(2..))
                        && seq >= 1
                        && seq <= total
                        && total <= 64
                        && (icc_total_chunks == 0 || icc_total_chunks == total)
                    {
                        icc_total_chunks = total;
                        if !icc_chunks.iter().any(|(s, _)| *s == seq) {
                            icc_chunks.push((seq, chunk));
                        }
                    }
                } else if payload.starts_with(b"urn:iso:std:iso:ts:21496:-1\0") {
                    h.hdr = true;
                }
            }
            0xEE => {
                // APP14: Adobe color transform.
                if payload.starts_with(b"Adobe")
                    && let Some(&tf) = payload.get(11)
                {
                    adobe_transform = Some(tf);
                }
            }
            _ => {}
        }
    }

    if components == 4 && matches!(adobe_transform, None | Some(0 | 2)) {
        h.cmyk = true;
    }

    if icc_total_chunks > 0 && icc_chunks.len() == usize::from(icc_total_chunks) {
        icc_chunks.sort_by_key(|(s, _)| *s);
        let total_len: usize = icc_chunks
            .iter()
            .fold(0usize, |acc, (_, c)| acc.saturating_add(c.len()));
        if total_len > 0 && total_len <= MAX_ICC_BYTES {
            let mut icc = Vec::with_capacity(total_len);
            for (_, c) in icc_chunks {
                icc.extend_from_slice(c);
            }
            h.icc_profile = Some(icc);
        }
    }
}

// ---- PNG -----------------------------------------------------------------------------------

fn parse_png(data: &[u8], h: &mut ParsedHeader) {
    if !data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return;
    }
    let mut pos = 8usize;
    let mut has_srgb_chunk = false;
    for _ in 0..MAX_ITEMS {
        let (Some(len), Some(ty)) = (u32_be(data, pos), data.get(pos + 4..pos + 8)) else {
            break;
        };
        let len = len as usize;
        let payload_start = pos + 8;
        let Some(payload_end) = payload_start.checked_add(len) else {
            break;
        };
        let Some(next) = payload_end.checked_add(4) else {
            break;
        };
        let Some(payload) = data.get(payload_start..payload_end) else {
            break;
        };
        pos = next;

        match ty {
            b"IHDR" if payload.len() >= 13 => {
                h.width = u32_be(payload, 0).unwrap_or(0);
                h.height = u32_be(payload, 4).unwrap_or(0);
                let bit_depth = payload[8];
                if bit_depth > 8 {
                    h.high_bit_depth = true;
                }
            }
            b"acTL" if payload.len() >= 4 => {
                let n = u32_be(payload, 0).unwrap_or(1);
                if n > 1 {
                    h.frames = n;
                }
            }
            b"sRGB" => {
                has_srgb_chunk = true;
            }
            b"cICP" if payload.len() >= 4 => {
                h.cicp = Some(Cicp {
                    primaries: payload[0],
                    transfer: payload[1],
                    matrix: payload[2],
                    full_range: payload[3] != 0,
                });
            }
            b"iCCP" => {
                h.has_compressed_icc = true;
                // Quick profile-name check (full ICC bytes are also checked after zlib decode).
                if let Some(nul) = payload.iter().position(|&b| b == 0) {
                    let name = String::from_utf8_lossy(&payload[..nul.min(80)]);
                    let lower = name.to_ascii_lowercase();
                    if !lower.contains("srgb") && !has_srgb_chunk {
                        // Provisional non-sRGB hash until decompressed ICC is inspected.
                        h.color_profile = ColorProfile::NonSrgb(hash8(b"iccp-raw:", payload));
                    }
                }
            }
            b"eXIf" => {
                parse_exif_block(payload, h);
            }
            b"iTXt" | b"tEXt" => {
                if payload.starts_with(b"XML:com.adobe.xmp")
                    || contains_bytes(payload, b"<x:xmpmeta")
                {
                    h.has_xmp = true;
                }
                if has_hdr_gainmap_text(payload) {
                    h.hdr = true;
                }
            }
            b"IEND" => break,
            _ => {}
        }
    }
    if has_srgb_chunk && h.cicp.is_none() {
        h.color_profile = ColorProfile::Srgb;
    }
}

// ---- GIF -----------------------------------------------------------------------------------

fn parse_gif(data: &[u8], h: &mut ParsedHeader) {
    if !(data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a")) {
        return;
    }
    h.width = u16_le(data, 6).map_or(0, u32::from);
    h.height = u16_le(data, 8).map_or(0, u32::from);
    if let Ok(n) = format::gif_frame_count(data) {
        h.frames = u32::try_from(n.max(1)).unwrap_or(u32::MAX);
    }
}

// ---- WebP ----------------------------------------------------------------------------------

fn parse_webp(data: &[u8], h: &mut ParsedHeader) {
    if data.get(0..4) != Some(b"RIFF") || data.get(8..12) != Some(b"WEBP") {
        return;
    }
    let mut pos = 12usize;
    let mut anmf_count = 0u32;
    let mut vp8x_anim = false;
    for _ in 0..MAX_ITEMS {
        let (Some(fourcc), Some(len)) = (data.get(pos..pos + 4), u32_le(data, pos + 4)) else {
            break;
        };
        let len = len as usize;
        let payload_start = pos + 8;
        let Some(payload_end) = payload_start.checked_add(len) else {
            break;
        };
        let Some(payload) = data.get(payload_start..payload_end) else {
            break;
        };
        // RIFF chunks are padded to even byte length.
        let padded = len.saturating_add(len & 1);
        let Some(next) = payload_start.checked_add(padded) else {
            break;
        };
        pos = next;

        match fourcc {
            b"VP8X" if payload.len() >= 10 => {
                vp8x_anim = payload[0] & 0x02 != 0;
                let w = u32::from(payload[4])
                    | (u32::from(payload[5]) << 8)
                    | (u32::from(payload[6]) << 16);
                let ht = u32::from(payload[7])
                    | (u32::from(payload[8]) << 8)
                    | (u32::from(payload[9]) << 16);
                h.width = w.saturating_add(1);
                h.height = ht.saturating_add(1);
            }
            b"VP8 " if h.width == 0 && payload.len() >= 10 => {
                if payload.get(3..6) == Some(&[0x9D, 0x01, 0x2A]) {
                    h.width = u32::from(u16_le(payload, 6).unwrap_or(0) & 0x3FFF);
                    h.height = u32::from(u16_le(payload, 8).unwrap_or(0) & 0x3FFF);
                }
            }
            b"VP8L" if h.width == 0 && payload.len() >= 5 => {
                if payload[0] == 0x2F
                    && let Some(bits) = u32_le(payload, 1)
                {
                    h.width = (bits & 0x3FFF) + 1;
                    h.height = ((bits >> 14) & 0x3FFF) + 1;
                }
            }
            b"ANMF" => {
                anmf_count = anmf_count.saturating_add(1);
            }
            b"EXIF" => {
                let tiff = payload.strip_prefix(b"Exif\0\0").unwrap_or(payload);
                parse_exif_block(tiff, h);
            }
            b"ICCP" => {
                if !payload.is_empty() && payload.len() <= MAX_ICC_BYTES {
                    h.icc_profile = Some(payload.to_vec());
                }
            }
            b"XMP " => {
                h.has_xmp = true;
                if has_hdr_gainmap_text(payload) {
                    h.hdr = true;
                }
            }
            _ => {}
        }
    }
    if anmf_count > 1 {
        h.frames = anmf_count;
    } else if vp8x_anim {
        h.frames = h.frames.max(2);
    }
}

// ---- BMP -----------------------------------------------------------------------------------

fn parse_bmp(data: &[u8], h: &mut ParsedHeader) {
    if data.get(0..2) != Some(b"BM") {
        return;
    }
    let Some(dib_size) = u32_le(data, 14) else {
        return;
    };
    if dib_size == 12 {
        // BITMAPCOREHEADER: unsigned 16-bit width & height.
        h.width = u16_le(data, 18).map_or(0, u32::from);
        h.height = u16_le(data, 20).map_or(0, u32::from);
        return;
    }
    if dib_size >= 40 {
        // BITMAPINFOHEADER and later: signed 32-bit width & height (negative height = top-down).
        let (Some(w), Some(ht)) = (i32_le(data, 18), i32_le(data, 22)) else {
            return;
        };
        if w > 0 && ht != 0 && ht != i32::MIN {
            h.width = w as u32;
            h.height = ht.unsigned_abs();
        }
        // BITMAPV5HEADER (124+ bytes) may embed an ICC profile (`bV5CSType == "MBED"`).
        if dib_size >= 124
            && u32_le(data, 70) == Some(0x4D42_4544)
            && let (Some(off), Some(size)) = (u32_le(data, 126), u32_le(data, 130))
        {
            let start = 14usize.saturating_add(off as usize);
            let len = size as usize;
            if len > 0
                && len <= MAX_ICC_BYTES
                && let Some(end) = start.checked_add(len)
                && let Some(icc) = data.get(start..end)
            {
                h.icc_profile = Some(icc.to_vec());
            }
        }
    }
}

// ---- TIFF ----------------------------------------------------------------------------------

fn parse_tiff(data: &[u8], h: &mut ParsedHeader) {
    let le = match data.get(0..4) {
        Some(b"II*\0") => true,
        Some(b"MM\0*") => false,
        _ => return,
    };
    let Some(mut ifd) = tiff_u32(data, 4, le).map(|v| v as usize) else {
        return;
    };
    let mut visited = Vec::new();
    let mut pages = 0u32;
    for page in 0..1024usize {
        if ifd == 0 || visited.contains(&ifd) {
            break;
        }
        visited.push(ifd);
        let Some(n) = tiff_u16(data, ifd, le).map(usize::from) else {
            break;
        };
        pages += 1;
        if page == 0 {
            parse_tiff_ifd0(data, ifd, n, le, h);
        }
        let Some(next_off) = ifd
            .checked_add(2)
            .and_then(|o| o.checked_add(n.checked_mul(12)?))
        else {
            break;
        };
        let Some(next) = tiff_u32(data, next_off, le).map(|v| v as usize) else {
            break;
        };
        ifd = next;
    }
    if pages > 1 {
        h.frames = pages;
    }
}

fn parse_tiff_ifd0(data: &[u8], ifd: usize, n: usize, le: bool, h: &mut ParsedHeader) {
    for i in 0..n.min(512) {
        let Some(e) = ifd
            .checked_add(2)
            .and_then(|o| o.checked_add(i.checked_mul(12)?))
        else {
            break;
        };
        let (Some(tag), Some(ty), Some(count)) = (
            tiff_u16(data, e, le),
            tiff_u16(data, e + 2, le),
            tiff_u32(data, e + 4, le),
        ) else {
            break;
        };
        let scalar = || match ty {
            3 => tiff_u16(data, e + 8, le).map(u32::from),
            4 | 13 => tiff_u32(data, e + 8, le),
            _ => None,
        };
        match tag {
            0x0100 => {
                if let Some(w) = scalar() {
                    h.width = w;
                }
            }
            0x0101 => {
                if let Some(ht) = scalar() {
                    h.height = ht;
                }
            }
            0x0102 => {
                // BitsPerSample: either inline (<= 2 shorts) or at an offset.
                if ty == 3 && count >= 1 {
                    if count <= 2 {
                        if tiff_u16(data, e + 8, le).is_some_and(|b| b > 8)
                            || (count == 2 && tiff_u16(data, e + 10, le).is_some_and(|b| b > 8))
                        {
                            h.high_bit_depth = true;
                        }
                    } else if let Some(off) = tiff_u32(data, e + 8, le).map(|v| v as usize) {
                        for k in 0..(count as usize).min(16) {
                            if let Some(pos) = off.checked_add(k * 2)
                                && tiff_u16(data, pos, le).is_some_and(|b| b > 8)
                            {
                                h.high_bit_depth = true;
                            }
                        }
                    }
                }
            }
            0x0106 => {
                // PhotometricInterpretation: 5 = Separated (CMYK).
                if scalar() == Some(5) {
                    h.cmyk = true;
                }
            }
            0x0112 => {
                if let Some(v) = scalar().and_then(|v| u16::try_from(v).ok()) {
                    h.orientation = Orientation::from_exif(v);
                }
            }
            0x0132 => {
                h.has_exif = true;
                if h.exif_date_original.is_none() {
                    h.exif_date_original = read_tiff_date_entry(data, e, le);
                }
            }
            0x02BC => {
                // Tag 700: XMP packet.
                h.has_xmp = true;
            }
            0x8769 => {
                // ExifIFD pointer.
                h.has_exif = true;
                if let Some(off) = scalar().map(|v| v as usize)
                    && let Some(d) = parse_exif_subifd_date(data, off, le)
                {
                    h.exif_date_original = Some(d);
                }
            }
            0x8773 => {
                // InterColorProfile (ICC).
                let len = count as usize;
                if len > 0
                    && len <= MAX_ICC_BYTES
                    && let Some(off) = tiff_u32(data, e + 8, le).map(|v| v as usize)
                    && let Some(end) = off.checked_add(len)
                    && let Some(icc) = data.get(off..end)
                {
                    h.icc_profile = Some(icc.to_vec());
                }
            }
            _ => {}
        }
    }
}

// ---- ICO -----------------------------------------------------------------------------------

fn parse_ico(data: &[u8], h: &mut ParsedHeader) {
    if data.get(0..4) != Some(&[0, 0, 1, 0]) {
        return;
    }
    let Some(count) = u16_le(data, 4).map(usize::from) else {
        return;
    };
    let mut best_area = 0u64;
    for i in 0..count.min(256) {
        let Some(e) = i.checked_mul(16).and_then(|o| 6usize.checked_add(o)) else {
            break;
        };
        let (Some(&wb), Some(&hb)) = (data.get(e), data.get(e + 1)) else {
            break;
        };
        let w = if wb == 0 { 256 } else { u32::from(wb) };
        let ht = if hb == 0 { 256 } else { u32::from(hb) };
        let area = u64::from(w) * u64::from(ht);
        if area > best_area {
            best_area = area;
            h.width = w;
            h.height = ht;
        }
    }
}

// ---- HEIF / AVIF (ISO-BMFF) ----------------------------------------------------------------

/// Reads one ISO-BMFF box header at `pos` inside `buf`. Returns `(type, payload, next_pos)`.
fn next_box(buf: &[u8], pos: usize) -> Option<([u8; 4], &[u8], usize)> {
    let size32 = u32_be(buf, pos)?;
    let ty: [u8; 4] = buf.get(pos + 4..pos + 8)?.try_into().ok()?;
    let (hdr_len, total_len) = match size32 {
        0 => (8usize, buf.len().checked_sub(pos)?),
        1 => {
            let size64 = u64_be(buf, pos + 8)?;
            let total = usize::try_from(size64).ok()?;
            if total < 16 {
                return None;
            }
            (16usize, total)
        }
        s if s >= 8 => (8usize, s as usize),
        _ => return None,
    };
    let end = pos.checked_add(total_len)?;
    if end > buf.len() {
        return None;
    }
    let payload = buf.get(pos + hdr_len..end)?;
    Some((ty, payload, end))
}

#[derive(Debug, Clone)]
enum IsoProp {
    Ispe(u32, u32),
    Pixi(bool),
    ColrCicp(Cicp),
    ColrIcc(Vec<u8>),
    AuxHdr,
    AuxAlpha,
    Other,
}

fn parse_isobmff(data: &[u8], h: &mut ParsedHeader) {
    if format::header_says_animated(h.kind, data) == Some(true) {
        h.frames = 2;
    }
    let mut pos = 0usize;
    for _ in 0..256 {
        let Some((ty, payload, next)) = next_box(data, pos) else {
            break;
        };
        pos = next;
        if &ty == b"meta" && payload.len() >= 4 {
            parse_isobmff_meta(&payload[4..], h);
        }
    }
    let prefix = data.get(..data.len().min(256 * 1024)).unwrap_or(data);
    if has_hdr_gainmap_text(prefix) {
        h.hdr = true;
    }
    if contains_bytes(prefix, b"Exif\0\0") {
        h.has_exif = true;
    }
    if contains_bytes(prefix, b"http://ns.adobe.com/xap/1.0/")
        || contains_bytes(prefix, b"<x:xmpmeta")
    {
        h.has_xmp = true;
    }
}

fn parse_isobmff_meta(meta: &[u8], h: &mut ParsedHeader) {
    let mut primary_id: Option<u32> = None;
    let mut props: Vec<IsoProp> = Vec::new();
    let mut primary_props: Vec<usize> = Vec::new();
    let mut pos = 0usize;
    for _ in 0..256 {
        let Some((ty, payload, next)) = next_box(meta, pos) else {
            break;
        };
        pos = next;
        match &ty {
            b"pitm" if payload.len() >= 6 => {
                let ver = payload[0];
                primary_id = if ver == 0 {
                    u16_be(payload, 4).map(u32::from)
                } else {
                    u32_be(payload, 4)
                };
            }
            b"iinf" => {
                // Check for ISO 21496-1 `tmap` (tone-map / gain-map) item.
                if contains_bytes(payload, b"tmap") {
                    h.hdr = true;
                }
            }
            b"iprp" => {
                parse_isobmff_iprp(payload, primary_id, &mut props, &mut primary_props);
            }
            _ => {}
        }
    }

    // Apply properties associated with the primary item (if `ipma` found them), else scan all.
    let mut found_primary_ispe = false;
    for &idx in &primary_props {
        if let Some(p) = props.get(idx) {
            apply_isobmff_prop(p, h, &mut found_primary_ispe);
        }
    }
    if !found_primary_ispe {
        // Fallback: largest `ispe` and any HDR/bit-depth/profile properties.
        for p in &props {
            match p {
                IsoProp::Ispe(w, ht) => {
                    if u64::from(*w) * u64::from(*ht) > h.pixels() {
                        h.width = *w;
                        h.height = *ht;
                    }
                }
                _ => apply_isobmff_prop(p, h, &mut found_primary_ispe),
            }
        }
    }
    // Any auxiliary HDR gain map or auxiliary alpha plane anywhere in `ipco` sets its flag.
    for p in &props {
        match p {
            IsoProp::AuxHdr => h.hdr = true,
            IsoProp::AuxAlpha => h.has_alpha_aux = true,
            _ => {}
        }
    }
}

fn apply_isobmff_prop(p: &IsoProp, h: &mut ParsedHeader, found_ispe: &mut bool) {
    match p {
        IsoProp::Ispe(w, ht) => {
            h.width = *w;
            h.height = *ht;
            *found_ispe = true;
        }
        IsoProp::Pixi(high) => {
            if *high {
                h.high_bit_depth = true;
            }
        }
        IsoProp::ColrCicp(c) => {
            h.cicp = Some(*c);
        }
        IsoProp::ColrIcc(icc) => {
            if h.icc_profile.is_none() {
                h.icc_profile = Some(icc.clone());
            }
        }
        IsoProp::AuxHdr => {
            h.hdr = true;
        }
        IsoProp::AuxAlpha => {
            h.has_alpha_aux = true;
        }
        IsoProp::Other => {}
    }
}

fn parse_isobmff_iprp(
    iprp: &[u8],
    primary_id: Option<u32>,
    props: &mut Vec<IsoProp>,
    primary_props: &mut Vec<usize>,
) {
    let mut pos = 0usize;
    for _ in 0..64 {
        let Some((ty, payload, next)) = next_box(iprp, pos) else {
            break;
        };
        pos = next;
        match &ty {
            b"ipco" => parse_isobmff_ipco(payload, props),
            b"ipma" => {
                if let Some(pid) = primary_id {
                    parse_isobmff_ipma(payload, pid, primary_props);
                }
            }
            _ => {}
        }
    }
}

fn parse_isobmff_ipco(ipco: &[u8], props: &mut Vec<IsoProp>) {
    let mut pos = 0usize;
    for _ in 0..512 {
        let Some((ty, payload, next)) = next_box(ipco, pos) else {
            break;
        };
        pos = next;
        let prop = match &ty {
            b"ispe" if payload.len() >= 12 => {
                let w = u32_be(payload, 4).unwrap_or(0);
                let ht = u32_be(payload, 8).unwrap_or(0);
                IsoProp::Ispe(w, ht)
            }
            b"pixi" if payload.len() >= 5 => {
                let n = usize::from(payload[4]);
                let high = payload
                    .get(5..5 + n)
                    .is_some_and(|bits| bits.iter().any(|&b| b > 8));
                IsoProp::Pixi(high)
            }
            b"colr" if payload.len() >= 4 => match &payload[0..4] {
                b"nclx" if payload.len() >= 11 => {
                    let primaries = u16_be(payload, 4).unwrap_or(0) as u8;
                    let transfer = u16_be(payload, 6).unwrap_or(0) as u8;
                    let matrix = u16_be(payload, 8).unwrap_or(0) as u8;
                    let full_range = payload[10] & 0x80 != 0;
                    IsoProp::ColrCicp(Cicp {
                        primaries,
                        transfer,
                        matrix,
                        full_range,
                    })
                }
                b"prof" | b"rICC" => {
                    let icc = &payload[4..];
                    if !icc.is_empty() && icc.len() <= MAX_ICC_BYTES {
                        IsoProp::ColrIcc(icc.to_vec())
                    } else {
                        IsoProp::Other
                    }
                }
                _ => IsoProp::Other,
            },
            b"auxC" => {
                if has_hdr_gainmap_text(payload) {
                    IsoProp::AuxHdr
                } else if contains_bytes(payload, b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha")
                    || contains_bytes(payload, b"urn:mpeg:hevc:2015:auxid:1")
                {
                    IsoProp::AuxAlpha
                } else {
                    IsoProp::Other
                }
            }
            _ => IsoProp::Other,
        };
        props.push(prop);
    }
}

fn parse_isobmff_ipma(ipma: &[u8], primary_id: u32, out: &mut Vec<usize>) {
    if ipma.len() < 8 {
        return;
    }
    let ver = ipma[0];
    let flags = ipma[3];
    let large_prop_idx = flags & 1 != 0;
    let entry_count = u32_be(ipma, 4).unwrap_or(0) as usize;
    let mut pos = 8usize;
    for _ in 0..entry_count.min(1024) {
        let item_id = if ver < 1 {
            let Some(v) = u16_be(ipma, pos) else { break };
            pos += 2;
            u32::from(v)
        } else {
            let Some(v) = u32_be(ipma, pos) else { break };
            pos += 4;
            v
        };
        let Some(&assoc_count) = ipma.get(pos) else {
            break;
        };
        pos += 1;
        for _ in 0..usize::from(assoc_count) {
            let prop_idx = if large_prop_idx {
                let Some(v) = u16_be(ipma, pos) else { return };
                pos += 2;
                usize::from(v & 0x7FFF)
            } else {
                let Some(&v) = ipma.get(pos) else { return };
                pos += 1;
                usize::from(v & 0x7F)
            };
            if item_id == primary_id && prop_idx > 0 {
                out.push(prop_idx - 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn make_png_chunk(out: &mut Vec<u8>, ty: &[u8; 4], payload: &[u8]) {
        out.extend(u32::try_from(payload.len()).unwrap().to_be_bytes());
        out.extend(ty);
        out.extend(payload);
        out.extend([0u8; 4]); // CRC not checked by header parser
    }

    #[test]
    fn parses_bmp_signed_negative_height() {
        let mut bmp = vec![0u8; 54];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&32i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&(-16i32).to_le_bytes());
        let h = parse(Kind::Bmp, &bmp);
        assert_eq!((h.width, h.height), (32, 16));

        // i32::MIN must not panic or overflow.
        bmp[22..26].copy_from_slice(&i32::MIN.to_le_bytes());
        let bad = parse(Kind::Bmp, &bmp);
        assert_eq!((bad.width, bad.height), (0, 0));
    }

    #[test]
    fn parses_png_ihdr_actl_cicp_and_16bit() {
        let mut d = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend(1920u32.to_be_bytes());
        ihdr.extend(1080u32.to_be_bytes());
        ihdr.extend([16, 6, 0, 0, 0]);
        make_png_chunk(&mut d, b"IHDR", &ihdr);
        let mut actl = Vec::new();
        actl.extend(12u32.to_be_bytes());
        actl.extend(0u32.to_be_bytes());
        make_png_chunk(&mut d, b"acTL", &actl);
        // BT.2020 + PQ (HDR)
        make_png_chunk(&mut d, b"cICP", &[9, 16, 0, 1]);
        make_png_chunk(&mut d, b"IEND", &[]);

        let h = parse(Kind::Png, &d);
        assert_eq!((h.width, h.height), (1920, 1080));
        assert_eq!(h.frames, 12);
        assert!(h.high_bit_depth);
        assert!(h.hdr);
        assert_ne!(h.color_profile, ColorProfile::Srgb);
    }

    #[test]
    fn palette_png_is_not_high_bit_depth() {
        let mut d = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend(64u32.to_be_bytes());
        ihdr.extend(64u32.to_be_bytes());
        ihdr.extend([4, 3, 0, 0, 0]); // 4-bit indexed palette
        make_png_chunk(&mut d, b"IHDR", &ihdr);
        make_png_chunk(&mut d, b"IEND", &[]);
        let h = parse(Kind::Png, &d);
        assert!(!h.high_bit_depth);
    }

    #[test]
    fn parses_jpeg_sof_exif_orientation_and_gainmap() {
        let mut j = vec![0xFF, 0xD8];
        // APP1 EXIF with Orientation = 6 (Rot90).
        let mut tiff = b"Exif\0\0II*\0\x08\0\0\0".to_vec();
        tiff.extend(1u16.to_le_bytes()); // 1 IFD entry
        tiff.extend(0x0112u16.to_le_bytes()); // Orientation
        tiff.extend(3u16.to_le_bytes()); // SHORT
        tiff.extend(1u32.to_le_bytes()); // count
        tiff.extend(6u16.to_le_bytes()); // value = 6
        tiff.extend([0, 0]);
        j.extend([0xFF, 0xE1]);
        j.extend(u16::try_from(tiff.len() + 2).unwrap().to_be_bytes());
        j.extend(&tiff);

        // APP1 XMP with hdrgm.
        let xmp = b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta hdrgm:Version=\"1.0\"/>";
        j.extend([0xFF, 0xE1]);
        j.extend(u16::try_from(xmp.len() + 2).unwrap().to_be_bytes());
        j.extend(xmp);

        // SOF0 4000x3000 8-bit 3 components.
        j.extend([0xFF, 0xC0, 0, 17, 8]);
        j.extend(3000u16.to_be_bytes());
        j.extend(4000u16.to_be_bytes());
        j.push(3);
        j.extend([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
        j.extend([0xFF, 0xD9]);

        let h = parse(Kind::Jpeg, &j);
        assert_eq!((h.width, h.height), (4000, 3000));
        assert_eq!(h.orientation, Orientation::Rot90);
        assert_eq!(h.oriented_dims(), (3000, 4000));
        assert!(h.hdr);
        assert!(!h.high_bit_depth);
    }

    #[test]
    fn icc_classification_distinguishes_srgb_from_p3_and_adobe() {
        fn fake_icc(cs: &[u8; 4], desc: &str) -> Vec<u8> {
            let mut icc = vec![0u8; 132 + 12];
            icc[16..20].copy_from_slice(cs);
            icc[128..132].copy_from_slice(&1u32.to_be_bytes());
            let off = u32::try_from(icc.len()).unwrap();
            let mut tag = b"desc\0\0\0\0".to_vec();
            tag.extend(u32::try_from(desc.len() + 1).unwrap().to_be_bytes());
            tag.extend(desc.as_bytes());
            tag.push(0);
            icc[132..136].copy_from_slice(b"desc");
            icc[136..140].copy_from_slice(&off.to_be_bytes());
            icc[140..144].copy_from_slice(&u32::try_from(tag.len()).unwrap().to_be_bytes());
            icc.extend(tag);
            icc
        }

        assert_eq!(
            ColorProfile::from_icc(&fake_icc(b"RGB ", "sRGB IEC61966-2.1")),
            ColorProfile::Srgb
        );
        assert_ne!(
            ColorProfile::from_icc(&fake_icc(b"RGB ", "Display P3")),
            ColorProfile::Srgb
        );
        assert_ne!(
            ColorProfile::from_icc(&fake_icc(b"RGB ", "Adobe RGB (1998)")),
            ColorProfile::Srgb
        );
        assert_ne!(
            ColorProfile::from_icc(&fake_icc(b"RGB ", "Linear sRGB")),
            ColorProfile::Srgb
        );
        assert_ne!(
            ColorProfile::from_icc(&fake_icc(b"CMYK", "sRGB fake")),
            ColorProfile::Srgb
        );
    }

    #[test]
    fn parses_exif_datetime_original_and_metadata_flags() {
        // Build a minimal JPEG with APP1 EXIF (LE TIFF with Orientation=6, ExifIFD->DateTimeOriginal)
        // and APP1 XMP packet.
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
        // IFD0: 2 entries -> offset 8..38 (2 + 24 + 4 = 30 -> ends at 38)
        let exif_ifd_off = 38u32;
        tiff.extend_from_slice(&2u16.to_le_bytes());
        // Entry 1: Orientation (0x0112) = 6
        tiff.extend_from_slice(&0x0112u16.to_le_bytes());
        tiff.extend_from_slice(&3u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&6u16.to_le_bytes());
        tiff.extend_from_slice(&0u16.to_le_bytes());
        // Entry 2: ExifIFDPointer (0x8769) = exif_ifd_off
        tiff.extend_from_slice(&0x8769u16.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&exif_ifd_off.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        assert_eq!(tiff.len(), exif_ifd_off as usize);

        // ExifIFD: 1 entry -> 2 + 12 + 4 = 18 bytes -> date string at offset 56
        let date_off = (tiff.len() + 18) as u32;
        let date_bytes = b"2024:08:13 14:30:00\0";
        tiff.extend_from_slice(&1u16.to_le_bytes());
        tiff.extend_from_slice(&0x9003u16.to_le_bytes()); // DateTimeOriginal
        tiff.extend_from_slice(&2u16.to_le_bytes()); // ASCII
        tiff.extend_from_slice(&(date_bytes.len() as u32).to_le_bytes());
        tiff.extend_from_slice(&date_off.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(tiff.len(), date_off as usize);
        tiff.extend_from_slice(date_bytes);

        let mut jpg = vec![0xFF, 0xD8];
        // APP1 EXIF
        let mut app1_exif = b"Exif\0\0".to_vec();
        app1_exif.extend_from_slice(&tiff);
        jpg.extend_from_slice(&[0xFF, 0xE1]);
        jpg.extend_from_slice(&((app1_exif.len() + 2) as u16).to_be_bytes());
        jpg.extend_from_slice(&app1_exif);
        // APP1 XMP
        let app1_xmp = b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta/>";
        jpg.extend_from_slice(&[0xFF, 0xE1]);
        jpg.extend_from_slice(&((app1_xmp.len() + 2) as u16).to_be_bytes());
        jpg.extend_from_slice(app1_xmp);
        jpg.extend_from_slice(&[0xFF, 0xD9]);

        let h = parse(Kind::Jpeg, &jpg);
        assert!(h.has_exif);
        assert!(h.has_xmp);
        assert!(!h.has_icc());
        assert_eq!(h.orientation, Orientation::Rot90);
        assert_eq!(h.exif_date_original.as_deref(), Some("2024-08-13"));
        assert_eq!(parse_exif_date_ascii(b"bad"), None);
    }

    proptest! {
        #[test]
        fn header_parsers_never_panic(
            data in proptest::collection::vec(any::<u8>(), 0..512),
            kind_idx in 0usize..12,
        ) {
            let kinds = [
                Kind::Jpeg, Kind::Png, Kind::Gif, Kind::WebP,
                Kind::Bmp, Kind::Tiff, Kind::Heif, Kind::Avif,
                Kind::Ico, Kind::JpegXl, Kind::Psd, Kind::Unknown,
            ];
            let k = kinds[kind_idx];
            let _ = parse(k, &data);
        }
    }
}
