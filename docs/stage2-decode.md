# Stage 2: bounded decoding, green-blocking attributes, native pixel hash, and 8-orientation hashes

Date: 2026-12-14. Implemented across `src/header.rs`, `src/wic.rs`, `src/decode.rs`, `src/phash.rs`,
`src/features.rs`, and integrated into `src/cache.rs`, `src/engine.rs`, `src/report.rs`, and
`src/main.rs`.

## Design & limits

- **Header parsing first (`src/header.rs`)**: parses dimensions, EXIF orientation, frame count,
  bit depth (>8-bit vs 1/2/4-bit palette packing), HDR/gain-map hints (`cICP`/`nclx` PQ/HLG,
  XMP `hdrgm`/`GainMap`, ISO 21496-1 `tmap`/APP2, ICC `cicp` tag), ICC/CICP color profiles, and
  ISO-BMFF `auxC` alpha declarations **before** any decoder allocates memory. BMP heights are
  parsed as signed `i32` (`unsigned_abs()`) to handle top-down BMPs safely.
- **Pixel limits & per-file skips (`src/decode.rs`)**:
  - `MAX_PIXELS = 300_000_000` (300 MP hard ceiling; largest real library image is 228 MP).
  - `MAX_FULL_DECODE_PIXELS = 64_000_000` (64 MP full-frame RAM cap).
  - `MAX_ANIM_TOTAL_PIXELS = 256_000_000` and `MAX_ANIM_FRAMES = 4096` for animated GIF/APNG/WebP.
  - Every decoder call runs inside `catch_unwind`; bombs, corrupt bitstreams, unsupported formats
    (JXL, JP2, PSD), and missing system codecs become per-file `SkippedImage` entries with a clear
    reason without stopping the scan.
- **Per-format paths**:
  - **JPEG**: `mozjpeg` (libjpeg-turbo) with DCT scaling (`1/8`, `1/4`, `1/2`, or `8/8`) targeting
    the 512 px longest-side thumbnail; CMYK/YCCK JPEGs convert via `moxcms` (ICC) or Adobe fallback.
    Unscaled JPEGs get `pixel_hash` immediately; scaled JPEGs defer it to on-demand
    `decode::native_pixel_hash` in Stage 4.
  - **PNG**: `png` crate (`EXPAND | STRIP_16`, preserving `tRNS` alpha and flagging 16-bit before
    stripping); non-interlaced still PNGs between 64 MP and 300 MP stream row-by-row with
    on-the-fly premultiplied box downscaling and streaming `pixel_hash` (~2 MiB peak instead of
    ~900 MiB for a 228 MP PNG).
  - **GIF / APNG / WebP / BMP / TIFF / ICO**: `image` crate with explicit `Limits`; animated
    formats decode frames within budget, hash all frames into `pixel_hash`, and sample
    `[first, mid, last]` thumbnails. Multi-page TIFF and multi-frame WIC leave `pixel_hash = None`
    so page 0 alone never creates false same-pixels matches.
  - **HEIF / AVIF**: Windows WIC (`src/wic.rs`, isolated `unsafe` module), converting to 32bpp
    RGBA/BGRA before optional scaling.
- **Thumbnails & color management**: longest side capped at 512 px (`fast_image_resize` Lanczos3,
  with single alpha premultiplication/un-premultiplication when `alpha_used` is true), and non-sRGB
  ICC/CICP profiles converted to sRGB via `moxcms`.
- **Perceptual hashes (`src/phash.rs`)**: 256-bit pHash (16x64 separable DCT-II + dihedral
  sign/transpose symmetry for all 8 orientations) and 256-bit dHash (two separable Pillow-compatible
  box resizes: 17x16 and 16x17).
- **Cache & streaming pipeline (`src/cache.rs`, `src/engine.rs`)**: `features` table stores compact
  versioned binary blobs (`pipeline = 1`, `model = "image-v1"`, ~565 bytes/image) written in batches
  from a bounded parallel decoder worker pool fed by `read_files` (`keep_bytes = true`), once per
  distinct content hash. Upgrading a Stage 1 cache reads only one physical representative per
  missing content hash.

## Real-data measurements

| Dataset | Files (size) | Cold scan (release) | Warm scan | Decoded | Skipped | Same-pixels groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `D:\mediadiff-test\decode` | 834 (711.8 MiB) | 21.0 s | — | 826 | 2 (HEIF) | 0 |
| `D:\mediadiff-test\corpus` | 8,719 (7,122.5 MiB) | 29.2 s (~300 img/s) | 0.6 s (0 reads) | 8,520 | 0 | 422 (plus 181 exact) |

### Parity against Spike d Python (`scripts/corpus-eval.py`, 8,716 common images)

- **Dimensions (after EXIF orientation):** 0 mismatches (100%).
- **Frame count (still vs animated & count):** 0 mismatches (100%).
- **16-bit depth (`high_bit_depth`):** 0 mismatches (100%).
- **Alpha used (`alpha_used`, incl. PNG `tRNS` & AVIF `auxC`):** 0 mismatches (100%).
- **`same_pixels` pairs:** 0 true false positives across all 9,356 labeled pairs; caught all 12
  `tRNS` alpha-loss pairs and 3 non-sRGB ICC profile-loss pairs (`Dot Gain 20%` grayscale) that
  correctly block green.
- **pHash0 / dHash0 vs Python:** median Hamming distance 2 / 3 bits (p90: 10 / 22 bits; outliers
  are flat/2-color sprites near DCT zero-median and transparent AVIFs under WIC).

## Known Windows WIC quirks found during validation

1. **WIC AVIF codec drops auxiliary alpha:** all 96 transparent AVIF files in the corpus returned
   opaque alpha (`255`) from Windows WIC. Mitigated by reading ISO-BMFF `auxC` alpha declarations
   in `src/header.rs` and ORing into `alpha_used`, so transparent AVIFs can never falsely match
   opaque copies as green.
2. **Two grid-tiled Android/Xiaomi HEIF files (`E_INVALIDARG`, `0x80070057`):**
   `0079_IMG_20250606_152436.HEIF` and `0089_IMG_20250628_124748.HEIF` (trailing `meta` after
   `mdat`) fail inside the Windows HEIF Image Extension even without `IWICBitmapScaler`. They are
   recorded cleanly as `SkippedImage` with their exact WIC error and do not interrupt the scan.
