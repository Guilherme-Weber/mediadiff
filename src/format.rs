//! The real format of a file, from its first bytes (the extension can lie), and the header
//! facts that never let a pair be green (animation; v2 plan, step 5).
//!
//! Everything here reads untrusted bytes: no indexing without a bounds check, no allocation
//! sized by a field of the file, and a truncated header is "unknown", never a panic.

use std::path::Path;

/// What a file is, by its signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Jpeg,
    Png,
    Gif,
    WebP,
    Bmp,
    Tiff,
    Heif,
    Avif,
    JpegXl,
    Jpeg2000,
    Ico,
    Psd,
    /// A camera raw file (CR2, CR3, NEF, ARW, DNG, ORF, RW2, RAF, PEF, SRW...).
    Raw,
    Video,
    Audio,
    Document,
    Archive,
    Unknown,
}

impl Kind {
    /// A still or animated picture mediadiff can compare (raw files are listed apart: they need
    /// their own decoder and are not in v1).
    #[must_use]
    pub const fn is_image(self) -> bool {
        matches!(
            self,
            Self::Jpeg
                | Self::Png
                | Self::Gif
                | Self::WebP
                | Self::Bmp
                | Self::Tiff
                | Self::Heif
                | Self::Avif
                | Self::JpegXl
                | Self::Jpeg2000
                | Self::Ico
                | Self::Psd
        )
    }

    /// Every kind, in code order.
    pub const ALL: [Self; 18] = [
        Self::Jpeg,
        Self::Png,
        Self::Gif,
        Self::WebP,
        Self::Bmp,
        Self::Tiff,
        Self::Heif,
        Self::Avif,
        Self::JpegXl,
        Self::Jpeg2000,
        Self::Ico,
        Self::Psd,
        Self::Raw,
        Self::Video,
        Self::Audio,
        Self::Document,
        Self::Archive,
        Self::Unknown,
    ];

    /// Stable number of the kind, stored in the cache. Never renumber: append new kinds.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Jpeg => 1,
            Self::Png => 2,
            Self::Gif => 3,
            Self::WebP => 4,
            Self::Bmp => 5,
            Self::Tiff => 6,
            Self::Heif => 7,
            Self::Avif => 8,
            Self::JpegXl => 9,
            Self::Jpeg2000 => 10,
            Self::Ico => 11,
            Self::Psd => 12,
            Self::Raw => 13,
            Self::Video => 14,
            Self::Audio => 15,
            Self::Document => 16,
            Self::Archive => 17,
            Self::Unknown => 18,
        }
    }

    /// The kind of a [`Kind::code`]; `None` for a code this version does not know.
    #[must_use]
    pub fn from_code(code: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.code() == code)
    }

    /// Short lowercase label for reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Jpeg => "jpeg",
            Self::Png => "png",
            Self::Gif => "gif",
            Self::WebP => "webp",
            Self::Bmp => "bmp",
            Self::Tiff => "tiff",
            Self::Heif => "heif",
            Self::Avif => "avif",
            Self::JpegXl => "jxl",
            Self::Jpeg2000 => "jp2",
            Self::Ico => "ico",
            Self::Psd => "psd",
            Self::Raw => "raw",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Document => "document",
            Self::Archive => "archive",
            Self::Unknown => "unknown",
        }
    }
}

/// How many leading bytes [`sniff`] looks at at most.
pub const SNIFF_LEN: usize = 64;

/// Extensions of TIFF-based raw formats (their header is a plain TIFF one).
const TIFF_RAW_EXTENSIONS: &[&str] = &[
    "nef", "nrw", "arw", "srf", "sr2", "dng", "pef", "srw", "3fr", "erf", "kdc", "dcr", "mef",
    "mos", "iiq", "rwl", "cr2",
];

/// The real format of a file from its first bytes. `path` is only used to split plain TIFF from
/// TIFF-based raw formats, which share a signature.
#[must_use]
pub fn sniff(head: &[u8], path: &Path) -> Kind {
    let h = head;
    let at = |off: usize, sig: &[u8]| h.get(off..off + sig.len()) == Some(sig);
    if at(0, &[0xFF, 0xD8, 0xFF]) {
        return Kind::Jpeg;
    }
    if at(0, b"\x89PNG\r\n\x1a\n") {
        return Kind::Png;
    }
    if at(0, b"GIF87a") || at(0, b"GIF89a") {
        return Kind::Gif;
    }
    if at(0, b"RIFF") {
        return match h.get(8..12) {
            Some(b"WEBP") => Kind::WebP,
            Some(b"AVI ") => Kind::Video,
            Some(b"WAVE") => Kind::Audio,
            _ => Kind::Unknown,
        };
    }
    if at(0, b"BM") && h.len() >= 26 {
        return Kind::Bmp;
    }
    if at(0, b"II*\0") || at(0, b"MM\0*") || at(0, b"II+\0") || at(0, b"MM\0+") {
        if at(8, b"CR") {
            return Kind::Raw;
        }
        let ext = path
            .extension()
            .map_or_default(|e| e.to_string_lossy().to_ascii_lowercase());
        return if TIFF_RAW_EXTENSIONS.contains(&ext.as_str()) {
            Kind::Raw
        } else {
            Kind::Tiff
        };
    }
    if at(0, b"IIRO") || at(0, b"IIRS") || at(0, b"MMOR") || at(0, b"IIU\0") {
        return Kind::Raw; // Olympus ORF, Panasonic RW2
    }
    if at(0, b"FUJIFILMCCD-RAW") {
        return Kind::Raw;
    }
    if at(4, b"ftyp") {
        return iso_bmff_kind(h);
    }
    if at(4, b"moov") || at(4, b"mdat") || at(4, b"wide") || at(4, b"free") {
        return Kind::Video; // old QuickTime without ftyp
    }
    if at(0, &[0xFF, 0x0A]) || at(0, b"\0\0\0\x0cJXL \r\n\x87\n") {
        return Kind::JpegXl;
    }
    if at(0, b"\0\0\0\x0cjP  \r\n\x87\n") || at(0, &[0xFF, 0x4F, 0xFF, 0x51]) {
        return Kind::Jpeg2000;
    }
    if at(0, &[0, 0, 1, 0]) && h.get(4).is_some_and(|&n| n > 0) {
        return Kind::Ico;
    }
    if at(0, b"8BPS") {
        return Kind::Psd;
    }
    if at(0, &[0x1A, 0x45, 0xDF, 0xA3])
        || at(0, b"FLV")
        || at(0, &[0, 0, 1, 0xBA])
        || at(0, &[0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11])
        || (at(0, &[0x47]) && h.len() > 188 && h[188] == 0x47)
    {
        return Kind::Video;
    }
    if at(0, b"ID3") || at(0, b"fLaC") || at(0, b"OggS") || at(0, &[0xFF, 0xFB]) {
        return Kind::Audio;
    }
    if at(0, b"%PDF") || at(0, &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]) {
        return Kind::Document;
    }
    if at(0, b"PK\x03\x04")
        || at(0, b"Rar!\x1a\x07")
        || at(0, b"7z\xbc\xaf\x27\x1c")
        || at(0, &[0x1F, 0x8B])
    {
        return Kind::Archive;
    }
    Kind::Unknown
}

/// The brands of an ISO-BMFF `ftyp` box (major first), as far as `h` holds them.
fn ftyp_brands(h: &[u8]) -> impl Iterator<Item = &[u8]> {
    let size = h
        .get(0..4)
        .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let end = size.min(h.len());
    let major = h.get(8..12).into_iter();
    let compatible = h.get(16..end).unwrap_or_default().as_chunks::<4>().0;
    major.chain(compatible.iter().map(<[u8; 4]>::as_slice))
}

fn iso_bmff_kind(h: &[u8]) -> Kind {
    let brands: Vec<&[u8]> = ftyp_brands(h).collect();
    let has = |b: &[u8]| brands.contains(&b);
    if has(b"avif") || has(b"avis") {
        Kind::Avif
    } else if has(b"crx ") {
        Kind::Raw // Canon CR3
    } else if has(b"heic")
        || has(b"heix")
        || has(b"hevc")
        || has(b"hevx")
        || has(b"heim")
        || has(b"heis")
        || has(b"mif1")
        || has(b"msf1")
    {
        Kind::Heif
    } else if has(b"M4A ") || has(b"M4B ") {
        Kind::Audio
    } else {
        Kind::Video
    }
}

/// Whether the picture holds more than one frame, as far as its header tells. `None` when the
/// header does not say (or the format has no animation). GIF needs the whole file: see
/// [`gif_frame_count`].
#[must_use]
pub fn header_says_animated(kind: Kind, head: &[u8]) -> Option<bool> {
    match kind {
        Kind::Png => png_has_actl(head),
        Kind::WebP => webp_vp8x_flags(head).map(|f| f & 0x02 != 0),
        Kind::Avif | Kind::Heif => {
            let brands: Vec<&[u8]> = ftyp_brands(head).collect();
            Some(
                brands
                    .iter()
                    .any(|b| matches!(*b, b"avis" | b"msf1" | b"hevs")),
            )
        }
        _ => None,
    }
}

/// APNG: an `acTL` chunk before the first `IDAT`. `None` when `head` ends before either.
fn png_has_actl(head: &[u8]) -> Option<bool> {
    let mut pos = 8;
    loop {
        let len = head.get(pos..pos + 4)?;
        let len = u32::from_be_bytes([len[0], len[1], len[2], len[3]]) as usize;
        let ty = head.get(pos + 4..pos + 8)?;
        match ty {
            b"acTL" => return Some(true),
            b"IDAT" | b"IEND" => return Some(false),
            _ => {}
        }
        pos = pos.checked_add(12)?.checked_add(len)?;
    }
}

/// The flags byte of a WebP `VP8X` chunk; `Some(0)` for a simple (lossy or lossless) WebP.
fn webp_vp8x_flags(head: &[u8]) -> Option<u8> {
    match head.get(12..16)? {
        b"VP8X" => head.get(20).copied(),
        b"VP8 " | b"VP8L" => Some(0),
        _ => None,
    }
}

/// Error of [`gif_frame_count`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GifError {
    NotGif,
    /// The data ends before the trailer: a cut file.
    Truncated,
    /// A block that is not one of the GIF block types.
    BadBlock(u8),
}

/// The number of frames of a GIF (image descriptors), walking its blocks. Needs the whole file.
///
/// # Errors
/// When `data` is not a GIF, is cut before the trailer or holds an unknown block.
pub fn gif_frame_count(data: &[u8]) -> Result<usize, GifError> {
    if !(data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a")) {
        return Err(GifError::NotGif);
    }
    let flags = *data.get(10).ok_or(GifError::Truncated)?;
    let mut pos = 13;
    if flags & 0x80 != 0 {
        pos += 3 * (1 << ((flags & 0x07) + 1));
    }
    let skip_sub_blocks = |mut pos: usize| -> Result<usize, GifError> {
        loop {
            let n = *data.get(pos).ok_or(GifError::Truncated)? as usize;
            pos += 1 + n;
            if n == 0 {
                return Ok(pos);
            }
        }
    };
    let mut frames = 0;
    loop {
        match *data.get(pos).ok_or(GifError::Truncated)? {
            0x3B => return Ok(frames),
            0x21 => pos = skip_sub_blocks(pos + 2)?,
            0x2C => {
                frames += 1;
                let local = *data.get(pos + 9).ok_or(GifError::Truncated)?;
                pos += 10;
                if local & 0x80 != 0 {
                    pos += 3 * (1 << ((local & 0x07) + 1));
                }
                pos = skip_sub_blocks(pos + 1)?; // LZW minimum code size, then the data
            }
            other => return Err(GifError::BadBlock(other)),
        }
    }
}

/// Whether the end of a file looks like the end of its format (JPEG `FFD9`, PNG `IEND`, GIF
/// `;`): a cheap sign of a cut file. `tail` is the last bytes of the file (32 are enough).
/// `None` for formats without a fixed ending. Some cameras append data after the JPEG end, so
/// the marker is searched in the whole tail, not just at the very end; a GIF may be padded
/// with zeros after its trailer.
#[must_use]
pub fn tail_looks_complete(kind: Kind, tail: &[u8]) -> Option<bool> {
    match kind {
        Kind::Jpeg => Some(tail.windows(2).any(|w| w == [0xFF, 0xD9])),
        Kind::Png => Some(tail.windows(8).any(|w| w == b"IEND\xAE\x42\x60\x82")),
        Kind::Gif => Some(tail.iter().rev().find(|&&b| b != 0) == Some(&0x3B)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn kind(head: &[u8]) -> Kind {
        sniff(head, Path::new("x.bin"))
    }

    fn ftyp(major: &[u8; 4], compat: &[&[u8; 4]]) -> Vec<u8> {
        let size = 16 + 4 * compat.len();
        let mut v = u32::try_from(size).unwrap().to_be_bytes().to_vec();
        v.extend(b"ftyp");
        v.extend(major);
        v.extend([0, 0, 0, 0]);
        for c in compat {
            v.extend(*c);
        }
        v
    }

    #[test]
    fn sniffs_common_signatures() {
        assert_eq!(kind(&[0xFF, 0xD8, 0xFF, 0xE1]), Kind::Jpeg);
        assert_eq!(kind(b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR"), Kind::Png);
        assert_eq!(kind(b"GIF89a.."), Kind::Gif);
        assert_eq!(kind(b"RIFF\0\0\0\0WEBPVP8 "), Kind::WebP);
        assert_eq!(kind(b"RIFF\0\0\0\0AVI LIST"), Kind::Video);
        assert_eq!(kind(&b"BM".repeat(13)), Kind::Bmp);
        assert_eq!(kind(b"BM"), Kind::Unknown, "two bytes are not a BMP header");
        assert_eq!(kind(b"II*\0\x08\0\0\0"), Kind::Tiff);
        assert_eq!(kind(b"II*\0\x10\0\0\0CR\x02\0"), Kind::Raw);
        assert_eq!(sniff(b"II*\0\x08\0\0\0", Path::new("a.NEF")), Kind::Raw);
        assert_eq!(kind(b"FUJIFILMCCD-RAW 0201"), Kind::Raw);
        assert_eq!(kind(&ftyp(b"heic", &[b"mif1", b"heic"])), Kind::Heif);
        assert_eq!(kind(&ftyp(b"mif1", &[b"avif", b"miaf"])), Kind::Avif);
        assert_eq!(kind(&ftyp(b"crx ", &[b"crx "])), Kind::Raw);
        assert_eq!(kind(&ftyp(b"isom", &[b"mp41"])), Kind::Video);
        assert_eq!(kind(&ftyp(b"M4A ", &[])), Kind::Audio);
        assert_eq!(kind(&[0xFF, 0x0A, 0x00]), Kind::JpegXl);
        assert_eq!(kind(b"8BPS\0\x01"), Kind::Psd);
        assert_eq!(kind(&[0, 0, 1, 0, 1, 0]), Kind::Ico);
        assert_eq!(kind(b"%PDF-1.7"), Kind::Document);
        assert_eq!(kind(b"PK\x03\x04"), Kind::Archive);
        assert_eq!(kind(b""), Kind::Unknown);
        assert!(Kind::Jpeg.is_image() && !Kind::Raw.is_image() && !Kind::Video.is_image());
    }

    #[test]
    fn animation_from_headers() {
        let mut apng = b"\x89PNG\r\n\x1a\n".to_vec();
        apng.extend(b"\0\0\0\x0dIHDR");
        apng.extend([0; 13 + 4]);
        apng.extend(b"\0\0\0\x08acTL");
        assert_eq!(header_says_animated(Kind::Png, &apng), Some(true));
        let mut png = apng[..33].to_vec();
        png.extend(b"\0\0\0\0IDAT");
        assert_eq!(header_says_animated(Kind::Png, &png), Some(false));
        assert_eq!(header_says_animated(Kind::Png, &apng[..20]), None);

        let mut webp = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0".to_vec();
        webp.push(0x02);
        assert_eq!(header_says_animated(Kind::WebP, &webp), Some(true));
        webp[20] = 0x10; // alpha only
        assert_eq!(header_says_animated(Kind::WebP, &webp), Some(false));

        let avis = ftyp(b"avis", &[b"avif", b"msf1"]);
        assert_eq!(header_says_animated(Kind::Avif, &avis), Some(true));
        let avif = ftyp(b"avif", &[b"mif1"]);
        assert_eq!(header_says_animated(Kind::Avif, &avif), Some(false));
    }

    fn gif(frames: usize, with_trailer: bool) -> Vec<u8> {
        let mut g = b"GIF89a".to_vec();
        g.extend([1, 0, 1, 0, 0x80, 0, 0]); // 1x1, global table of 2 colors
        g.extend([0; 6]);
        for _ in 0..frames {
            g.extend([0x21, 0xF9, 0x04, 0, 0, 0, 0, 0]); // graphic control extension
            g.extend([0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0]); // image descriptor
            g.extend([0x02, 0x02, 0x44, 0x01, 0x00]); // LZW data
        }
        if with_trailer {
            g.push(0x3B);
        }
        g
    }

    #[test]
    fn gif_frames() {
        assert_eq!(gif_frame_count(&gif(1, true)), Ok(1));
        assert_eq!(gif_frame_count(&gif(3, true)), Ok(3));
        assert_eq!(gif_frame_count(&gif(2, false)), Err(GifError::Truncated));
        assert_eq!(gif_frame_count(b"PNG"), Err(GifError::NotGif));
        let mut bad = gif(1, false);
        bad.push(0x99);
        assert_eq!(gif_frame_count(&bad), Err(GifError::BadBlock(0x99)));
    }

    #[test]
    fn tails() {
        assert_eq!(
            tail_looks_complete(Kind::Jpeg, &[1, 2, 0xFF, 0xD9]),
            Some(true)
        );
        assert_eq!(tail_looks_complete(Kind::Jpeg, &[1, 2, 3]), Some(false));
        assert_eq!(
            tail_looks_complete(Kind::Png, b"\0\0\0\0IEND\xAE\x42\x60\x82"),
            Some(true)
        );
        assert_eq!(tail_looks_complete(Kind::WebP, b""), None);
    }

    #[test]
    fn kind_codes_are_unique_and_round_trip() {
        let mut codes: Vec<u8> = Kind::ALL.iter().map(|k| k.code()).collect();
        for k in Kind::ALL {
            assert_eq!(Kind::from_code(k.code()), Some(k));
        }
        codes.dedup();
        assert_eq!(codes.len(), Kind::ALL.len());
        assert_eq!(Kind::from_code(0), None);
        assert_eq!(Kind::from_code(200), None);
    }

    proptest! {
        // Untrusted bytes never panic.
        #[test]
        fn parsers_never_panic(data in proptest::collection::vec(any::<u8>(), 0..300),
                               prefix in 0usize..6) {
            let prefixes: [&[u8]; 6] = [b"", b"GIF89a", b"\x89PNG\r\n\x1a\n", b"RIFF\0\0\0\0WEBPVP8X",
                b"\0\0\0\x18ftypavif", b"II*\0"];
            let mut d = prefixes[prefix].to_vec();
            d.extend(&data);
            let k = sniff(&d, Path::new("a.jpg"));
            let _ = header_says_animated(k, &d);
            let _ = header_says_animated(Kind::Png, &d);
            let _ = gif_frame_count(&d);
            let _ = tail_looks_complete(k, &d);
        }
    }
}
