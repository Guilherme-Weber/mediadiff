# Spike b: decoding throughput and decompression bombs

Date: 2026-12-14. Example: `examples/decode.rs` (feature `spikes-native`). Raw output:
`bench/decode/results.md` (out of git).

## Setup

- Windows 11 x64 workstation: Ryzen 7 5700X3D (8 cores, 16 threads), 32 GB RAM, Rust 1.100.1, release build.
- Sample: 834 files **copied** from the reference library to `<work-dir>\decode` (SSD):
  200 camera JPEGs (`Camera Photos`), 200 JPEGs from `Wallpapers`, 150 PNGs (`Screenshots`,
  `Other`), 100 WebPs, 50 GIFs, 18 BMPs and every HEIC/HEIF, AVIF and TIFF of the library
  (47 + 58 + 11). Selection: `bench/copy-decode-sample.sh` (fixed-seed `shuf`).
- Every file is loaded into memory first: the numbers are CPU only (the HDD is spike a).
- Target: the analysis thumbnail, shorter side 256 px (bilinear, `fast_image_resize` 6.2).
- The inventory of spike 0 was running on the HDD at the same time (I/O bound, little CPU).

## Results

JPEG: 400 files, 1184 MP (3.0 MP average).

| JPEG path | images/s, 1 thread | images/s, 16 threads | MP/s, 16 threads |
| --- | ---: | ---: | ---: |
| zune-jpeg 0.5.15 full decode | 33 | 223 | 660 |
| zune-jpeg full + resize | 30 | 209 | 618 |
| `image` 0.25 (zune inside) + resize | 32 | 188 | 557 |
| libjpeg-turbo full decode | 32 | 252 | 746 |
| libjpeg-turbo full + resize | 35 | 246 | 729 |
| libjpeg-turbo DCT-scaled (1/2, 1/4 or 1/8) | 45 | 318 | 943 |
| **libjpeg-turbo DCT-scaled + resize** | **43** | **308** | **912** |
| WIC (decoder + `IWICBitmapScaler`) | 17 | 133 | 394 |

Other formats (`image` crate + resize unless noted; 16 threads):

| Format | files (MP) | `image` crate images/s | WIC images/s | note |
| --- | --- | ---: | ---: | --- |
| PNG | 150 (91) | 2471 | 1988 | |
| GIF (first frame) | 50 (3) | 8722 | 3182 | |
| WebP | 100 (26) | 1232 | 1354 | |
| BMP | 18 (9) | 3494 | 5544 | |
| TIFF | 11 (190) | 6 | 2 | 17 MP average, scans |
| HEIC/HEIF | 47 (164) | (no decoder) | 9 (6 on 1 thread) | **2 of 47 failed: `E_INVALIDARG` (0x80070057)** |
| AVIF | 58 (64) | (not enabled) | 177 (59 on 1 thread) | |

## Decompression bombs

Every decoder path reads the size from the header first and refuses anything above
`MAX_PIXELS` (64 MP in the spike) **before** allocating. Peak Rust heap during each case
(counting allocator) was 0.0–0.1 MiB.

| Case | zune-jpeg | libjpeg-turbo | `image` | WIC |
| --- | --- | --- | --- | --- |
| JPEG baseline header 65500x65500 | refused | refused | refused | refused |
| JPEG progressive header 65500x65500 | refused | refused | refused | refused |
| PNG IHDR 100000x100000, empty IDAT | | | refused (its own limit) | refused |
| Real PNG 12000x12000 of zeros (144 MP, tiny file) | | | refused | refused |
| GIF logical screen 65535x65535, 1x1 frame | | | refused | decoded 1x1 (WIC reports the frame, not the screen) |
| WebP VP8X canvas 16384x16384, no image | | | refused (format error) | refused |

The size check is ours, not the decoders': libjpeg-turbo keeps whole-image coefficient
buffers for progressive JPEGs and WIC has no allocation limit, and their C allocations are
invisible to a Rust allocator limit.

## Conclusions

1. **JPEG: libjpeg-turbo with DCT scaling** is the analysis path: 308 images/s on 16 threads,
   1.47x zune-jpeg + resize (209) and 2.3x WIC. The gain is smaller than the 4–8x the plan
   hoped for: on 3 MP photos the Huffman decoding, which DCT scaling does not skip, dominates.
2. **Decoding is not the bottleneck**: about 300 JPEGs/s on the CPU against the HDD of spike a.
   No GPU JPEG decoding (nvJPEG) is needed: **not adopted**, as the plan expected.
3. **"Same pixels" at native resolution** (plan v2, step 6) needs a full decode: do it only for
   images whose dimensions and thumbnail hash already match another one, not for all of them.
4. **Build:** `turbojpeg-sys` 1.2.0 does not build here (CMake 4.4 + Visual Studio 2026 + NASM:
   `MSVC_RUNTIME_LIBRARY value 'MultiThreaded' not known for this ASM_NASM compiler`, with both
   the Visual Studio and the Ninja generators; a CMake toolchain workaround did not help).
   The numbers above use **`mozjpeg-sys` 2.2.3** (a libjpeg-turbo fork with the same decoder,
   built with `cc` and NASM, no CMake). License IJG + BSD-3 + zlib. Stage 2 uses `mozjpeg-sys`
   (or a fixed `turbojpeg-sys`); libjpeg errors unwind and must be caught per file.
5. **HEIC/HEIF and AVIF through WIC** are enough: the library has only 47 HEIC/HEIF and 58 AVIF
   files (by extension; spike 0 confirms by signature), so 6–9 HEIC/s costs seconds.
   `libheif` + `libde265` (LGPL-3) was **not measured and is not adopted**: the license and
   shipping cost are not worth it for this volume. WIC depends on Store extensions (HEIF Image
   Extensions + HEVC Video Extensions, AV1 Video Extension); without them those files become
   "skipped, with reason". The 2 `E_INVALIDARG` HEIF files are a Stage 2 item (likely a
   variant WIC does not handle; the user's photos app may still open them).
6. **Limits:** read the size from the header, refuse above a pixel limit before decoding,
   decode inside `catch_unwind`. The limit value comes from the inventory (spike 0: largest
   pictures in the library).
