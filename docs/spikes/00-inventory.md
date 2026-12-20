# Spike 0: inventory of the reference library (read-only)

Date: 2026-12-14. Example: `examples/inventory.rs` (feature `spikes`). Raw output:
`bench/inventory/` (out of git: `inventory.csv` with one row per file, 221 MB;
`inventory-summary.md`; `analyze.py` for the per-folder breakdown).

## Method

- `mediadiff::scan` lists the reference library root (reparse points never followed, `.stfolder` Syncthing
  folders skipped as dot names).
- Every file is opened **read-only**; the first 64 KiB and the last 32 bytes are read (GIFs:
  the whole file, to count frames). Real format by signature (`format::sniff`), dimensions
  (`imagesize` 0.15), animation, alpha, bit depth, HDR gain-map hints, EXIF orientation, end
  marker, hard links and NTFS file id.
- A fixed random sample of 4000 decodable images (JPEG, PNG, GIF, WebP, BMP, TIFF) is fully
  decoded with the `image` crate.
- 16 reader threads (a probe on one folder: 1 thread 25–60 files/s, 8 threads 144, 16 threads
  205, 32 threads 169).

## Library

| | |
| --- | --- |
| Files | 1,324,337 in 57,562 folders, 551.0 GiB |
| Empty files | 981 |
| Enumeration | 178 s cold (7,400 files/s), 6.5 s warm |
| Header pass | 4,574 s = 76 min (290 files/s, 16 threads) |
| Hard links (more than one link) | **0** |
| Cloud placeholders | 0 |

By real format:

| Kind | Files | GiB | Ext. mismatch | Animated | Alpha | > 8 bit | EXIF rotation | No end marker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PNG | 913,318 | 149.4 | 17 | 138 (APNG) | 631,488 | 119 (16-bit) | | 237 |
| JPEG | 184,582 | 48.5 | 92 | | | | 67 | 6 |
| GIF | 64,497 | 4.5 | 2 | 47,923 | | | | 6 |
| WebP | 3,189 | 0.5 | 3 | 6 | 2,497 | | | |
| BMP | 202 | 0.1 | | | | | | |
| ICO | 118 | 0.03 | 22 | | | | | |
| AVIF | 58 | 0.01 | | 0 | 30 | | | |
| HEIC/HEIF | 47 | 0.07 | | 0 | | | | |
| TIFF | 11 | 0.4 | | | | | | |
| Video | 140,186 | 84.0 | | | | | | |
| Audio | 12,404 | 173.6 | | | | | | |
| Document / archive | 3,430 | 60.7 | | | | | | |
| Unknown | 2,295 | 29.1 | | | | | | |

**Images: 1,166,022.** No camera raw files at all (no CR2/CR3/NEF/ARW/DNG/ORF/RW2/RAF).
HDR gain-map hints: 2 files. JPEG XL, JPEG 2000, PSD: none.

Where they are (images; those with a shorter side under 64 px):

| Folder | Images | < 64 px | Main kinds |
| --- | ---: | ---: | --- |
| `Collection A` | 557,987 | 58,980 | PNG 510k, JPEG 46k |
| `Game Assets` | 488,440 | 277,962 | PNG 397k, JPEG 91k |
| `Animations` | 70,028 | 52,361 | GIF 63k (animated), JPEG 7k |
| `Wallpapers` | 16,195 | 147 | JPEG 14k |
| `Camera Photos` | 12,539 | 154 | JPEG 10k, WebP 2k, HEIC 46 |
| `Album Art` | 12,245 | 8 | JPEG (covers) |
| everything else | ~8,600 | ~1,000 | |

Sizes of the images:

| Shorter side | Images | | Megapixels | Images |
| --- | ---: | --- | --- | ---: |
| < 64 px | 390,593 | | < 0.004 | 363,715 |
| 64–256 | 257,307 | | 0.004–0.1 | 343,794 |
| 256–720 | 210,888 | | 0.1–0.5 | 126,395 |
| 720–1080 | 95,181 | | 0.5–2 | 128,768 |
| 1080–2000 | 145,522 | | 2–8 | 168,408 |
| 2000–4000 | 60,192 | | 8–16 | 24,017 |
| >= 4000 | 6,234 | | 16–50 | 10,350 |
| | | | 50–100 | 443 |
| | | | >= 100 | 27 (largest real: PNG 228 MP, JPEG 178 MP) |

File size: 709,759 images under 16 KiB, 4,771 over 4 MiB, 4 over 64 MiB.
Aspect ratio (long/short): 583,014 under 1.05 (square), 48,298 at 3:1 or more, 23,279 at 5:1
or more.

## Damaged and odd files

- Full decode of 4,000 random images: **0 failures**.
- Missing end marker: 249 files (237 PNG, 6 JPEG, 6 GIF): about 0.02%.
- 360 files named `.png` without a PNG signature: headless chunk streams starting at `cHRM` or
  `iCCP` (game assets), Paint.NET documents (`PDN3`), 69 files that start with zeros.
- 3 BMPs in `Game Assets` with height `4294967280`: top-down BMPs (negative height, -16) read as
  unsigned by `imagesize`. Real headers in the wild that a naive size check turns into a
  68,719 MP "picture".
- 105 images without dimensions from the first 64 KiB: 34 of the 47 HEIC (metadata after the
  first 64 KiB), 68 JPEG, 2 TIFF, 1 GIF.

## Conclusions

1. **The library is mostly tiny PNGs, not photos.** 913k of 1.17M images are PNG, 391k have a
   shorter side under 64 px and 364k are under 0.004 MP (64x64): game sprites, icons and
   extracted assets (`Game Assets`, `Collection A`). The plan's separate branch for images under 64 px is not
   an edge case: it is a third of the library. Neural embeddings (SSCD at 288 px, DINOv2 at
   224 px) say little about a 16x16 sprite; exact and same-pixel checks plus an Oklab error on
   the native pixels decide those.
2. **Alpha is the norm, not the exception**: 631k PNG with alpha. "Alpha differs" can never be
   green, and the analysis thumbnail must composite on a fixed background *and* keep a hash of
   the alpha channel; two sprites with the same RGB and different masks are different images.
3. **Animated GIFs: 48k** (mostly `Animations`). Animated vs still never green; GIF-to-GIF
   comparison needs at least frame count and a few sampled frames.
4. **No raw files and no hard links**: raw decoding stays out of v1 at no cost; hard-link
   grouping stays in the design (cheap, via the file id) but finds nothing here.
5. **HEIC/AVIF are 105 files**: WIC is enough (spike b).
6. **Pixel limit:** 470 images are over 50 MP and the largest real ones are 228 MP (PNG) and
   178 MP (JPEG). A flat 64 MP limit would skip them. Stage 2: JPEG decodes scaled (DCT), so
   its output stays small; PNG over 64 MP decodes row by row with on-the-fly downscaling;
   anything over 300 MP (or with an impossible header such as the negative-height BMPs, which
   our own header parser must read as signed) is "skipped, with reason".
7. **Throughput budget:** a first full read of the images is about 1.17M files at the rate of
   spike a; this pass alone took 76 min reading 64 KiB per file with 16 threads, so the first
   scan of the reference library is an hour-plus job and the content cache (plan step 3) is what makes the
   next ones fast.
8. **Files named with the wrong extension: 136** (plus the 360 fake `.png`); the real format
   always comes from the signature.
