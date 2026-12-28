# Stage 4: layered verification, classes, and deterministic non-chaining groups

Date: 2026-12-15. Implemented across `src/verify.rs` and `src/groups.rs`, and integrated into
`src/lib.rs`, `src/engine.rs`, `src/report.rs`, and `src/main.rs`.

## Design & decisions

- **Layered pair verification (`src/verify.rs`)**:
  - Turns Stage 3 candidate pairs (`SSCD >= 0.5 || best_hamming8(pHash) <= 48`) into precision-first
    verdicts (`Green`, `Yellow`, or `Different`) with fine-grained classes (`Exact`, `SamePixels`,
    `Reencoded`, `Edited`, `Similar`, `Different`):
    1. **Green-blocking attributes**: animation/frame count mismatch, `alpha_used`, `high_bit_depth`
       (>8-bit), `hdr`, or non-sRGB `color_profile` differences forbid `Green` unconditionally.
    2. **Native `same_pixels` + lazy on-demand `decode::native_pixel_hash`**: when dimensions,
       attributes, and orientation (`0`) match and at least one side deferred `pixel_hash` (e.g.
       DCT-scaled large JPEG), `verify_candidates` computes `native_pixel_hash` from the same read
       buffer once per hash and caches it across batches.
    3. **8-orientation selection (`choose_orientation`)**: picks the best dihedral orientation
       (`0..8`) on `pHash + dHash` among aspect-compatible orientations (`|ln(ar)| <= 0.03`, tie
       margin `8` bits favoring identity). Any pixel rotation or mirror caps the verdict at
       `Yellow / Edited`.
    4. **Same-frame Oklab check (`compare_frame`)**: for aspect-compatible pairs
       (`|ln(ar)| <= 0.02`), premultiplied Pillow-compatible box resampling to common size (one
       octave lower when sizes differ and `min >= 128`), `+-1 px` micro-alignment, sRGB -> Oklab
       over both black and white when `alpha_used` is true, and full-coverage 2D `f64` integral-image
       worst-cell mean error (`<= 0.0206`) and worst-cell signed bias (`<= 0.0028`) covering all
       borders.
    5. **Tiny native branch (`< 64 px`)**: direct Oklab comparison without octave halving
       (`max <= 0.0032` and `mean <= 0.0428`); integer sprite upscales box-reduce cleanly back to
       native pixels.
    6. **Pure-Rust 2D FFT NCC crop registration (`register_crop`)**: 16 geometric scales at 160 px
       with `f64` prefix-sum variance and Oklab confirmation (`ncc >= 0.90`, `cell_err <= 0.06`),
       controlled by `--crop-mode off|auto|always`. Crop registration only explains `Yellow / Edited`
       alerts and never promotes a pair to `Green`.
  - **Batched disk-friendly verification driver (`verify_candidates`)**: pre-screens candidates by
    header/hash, partitions thumbnail-requiring pairs into memory-bounded batches (`--thumb-cache-mib`,
    default 512 MiB, 2 GiB since [ADR 0009](adr/0009-verification-order-and-allocator.md)), reads files in listing order via `FsView + Opener`, decodes thumbnails on a
    bounded worker pool, and verifies pairs in parallel with Rayon.
- **Deterministic non-chaining grouping (`src/groups.rs`)**:
  - **Equivalence classes**: `Exact` bytes and `SamePixels` (Stage 2 + Stage 4 lazy) merge via
    Union-Find.
  - **Total-order quality ranking (`QualityKey`)**: pixel area -> HDR -> >8-bit -> alpha -> format
    fidelity tier (PNG/BMP/TIFF > WebP/AVIF/HEIF > JPEG/GIF) -> largest physical copy size ->
    lowest canonical path key -> lowest content hash. The highest-quality member always anchors
    `members[0]` as `GreenRelation::Reference`.
  - **No transitive chaining**: visiting equivalence classes in descending quality order, each
    unassigned class anchors a `GreenGroup` and pulls in only unassigned neighbors with a **direct**
    verified `Reencoded` edge (`A ~ B, B ~ C` without `A ~ C` never chains `C` into `A`'s group).
  - **Zero silent loss**: direct `Reencoded` edges intentionally not merged across two green groups
    are emitted as separate `YellowAlert` entries with `from_unmerged_green = true`.
  - **Strict separation**: `YellowAlert` entries (`Edited` / `Similar`) never enter any `GreenGroup`
    and never participate in Stage 5 bulk green actions.
- **Pipeline, CLI & report integration (`src/engine.rs`, `src/report.rs`, `src/main.rs`)**:
  - Adds `Phase::Verifying`, `Stage4Options`, `--no-verify`, `--crop-mode off|auto|always`,
    `--thumb-cache-mib`, Stage 4 progress/summary lines, and `green_groups` / `yellow_alerts`
    sections in the JSON report.

## Real-data validation (`<work-dir>\corpus`, 9,315 labeled pairs)

End-to-end release binary (`<work-dir>\stage4-val\mediadiff.exe`, warm Stage 1–3 SQLite
cache, CUDA kNN):

| Run | Crop mode | Thumb budget | Total time | `verify` | Thumbs decoded | `native_hash` | Green groups | Yellow alerts | Confirmed crops |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Initial (DCT 1/2) | `off` | 512 MiB | 271.0 s | 267.3 s | 63,641 (7.5x) | 1,242 | 545 (2,173 extra, 1,744.2 MiB) | 64,737 | 0 |
| 1-batch (DCT 1/2) | `off` | 4,096 MiB | 142.9 s | 141.4 s | 6,854 (1.0x) | 1,242 | 545 (2,173 extra, 1,744.2 MiB) | 64,737 | 0 |
| 1-batch (DCT 1/2) | `auto` | 4,096 MiB | 309.4 s | 308.0 s | 6,867 (1.0x) | 1,242 | 545 (2,173 extra, 1,744.2 MiB) | 64,737 | 2,189 (`cover < 0.95`) |
| **Post-audit (8/8 + component clustering)** | **`off`** | **512 MiB** | **148.4 s** | **146.8 s** | **6,919 (1.0x)** | 1,242 | **536 (2,265 extra, 1,930.4 MiB)** | **61,628** | 0 |

- **Default crop mode decision**: `--crop-mode auto` added +166.6 s (~2.2x slower) while leaving all
  green groups and total yellow count identical (upgrading 900 `similar` alerts to `edited` and
  attaching 2,189 crop bounding boxes). Following Spike d conclusion 8, `CropMode::Off` is the
  default for batch CLI scans; `--crop-mode auto|always` remain available and Stage 5 UI can invoke
  `verify::register_crop` lazily on demand.
- **Root-cause fix for JPEG DCT scaling (`decode::decode_for_verify`)**: decoding candidate JPEGs at
  full `8/8` scale (up to 64 MP) eliminated the ~0.001 Oklab filter bias against PNG/BMP/WebP,
  lifting green recall to match Spike d Python (**48.65%** all / **47.05%** test; `exif_orientation_6`
  61.5% -> **83.3%**, `jpeg_q95` 57.6% -> **64.4%**, `telegram` 38.6% -> **45.0%**, `down_75` 32.0%
  -> **42.6%**) and reclaiming **1,930.4 MiB** across **2,265** extra copies.
- **Component-clustered 512 MiB batching (`cluster_pairs_by_component`, replaced by the link order of
  [ADR 0009](adr/0009-verification-order-and-allocator.md))**: reduced redundant
  thumbnail decodes at the default 512 MiB budget by **9.2x** (`63,641` -> **6,919**), cutting
  default Stage 4 verification wall time from **267.3 s** to **146.8 s**.
- **Breakdown (post-audit, `--crop-mode off`, 67,306 candidates)**: 3,764 green (133 `same_pixels`
  via lazy native hash + 3,631 `reencoded`), 63,537 yellow (47,656 `edited`, 15,881 `similar`),
  5 different; **0** duplicate green-group memberships, **0** intra-green-group yellow alerts.

### Confusion matrix vs Spike d ground truth (`bench/corpus-scored.csv` + `corpus-noop.csv`)

Evaluated end-to-end on the post-audit `green_groups` and `yellow_alerts` output (including Stage 3
candidate filtering, full `8/8` JPEG candidate decoding, and non-chaining star grouping, using the
exact Spike d labels and `s0066` exclusion):

- **Test split (`n = 4,541` pairs)**:
  - **Green recall**: **1,062 / 2,257 (47.05%)** (matches Spike d Python's 47.4%).
  - **False green**: **1 / 2,231 (0.045%)** — **0 / 160** on `different`.
  - **Noise (`different -> yellow`, test)**: `11 / 160` (**6.9%**, 4.5x cleaner than Spike d's
    pairwise-only 31.3% because Stage 3 candidate generation drops unrelated pairs).
- **All pairs (`n = 9,315` pairs)**:
  - **Green recall**: **2,133 / 4,384 (48.65%)** (matches Spike d Python's 48.6%).
  - **False green**: **2 / 4,740 (0.042%)** at the 4-decimal rounded `0.0028` cut (`src/s0227.png`
    vs `img/s0227/color.png` invisible edge-AA edit, plus train-split near-grayscale `src/s0072.jpg`
    vs `img/s0072/hue_20.jpg` at `bias = 0.002783`), **0 / 599** on `different`. Tightening
    `DEFAULT_GREEN_CELL_BIAS` to the unrounded train fit `0.00276` eliminates the `s0072/hue_20`
    rounding slip while leaving zero crops, rotations, watermarks, text changes, alpha losses,
    16-bit downgrades, or unrelated images as green.
- **Green recall by kind (all pairs, post-audit `8/8` JPEG decode)**: `copy` **100.0%** (80/80),
  `png_resave` **100.0%** (249/249), `upscale2_nearest` **100.0%** (79/79), `upscale4_nearest`
  **100.0%** (79/79), `webp_lossless` **98.6%** (342/347; 5 blocked by non-sRGB ICC profile loss),
  `bmp` **97.2%** (172/177), `meta_strip` **94.8%** (91/96), `exif_orientation_6` **83.3%**
  (80/96), `jpeg_q95` **64.4%** (114/177), `telegram` **45.0%** (63/140), `down_75` **42.6%**
  (116/272), `down_50` **34.2%** (100/292), `jpeg_q75` **33.0%** (70/212), `webp_q80` **30.0%**
  (82/273), `down_25` **21.3%** (57/268), `whatsapp` **17.9%** (25/140), `jpeg_q50` **6.8%**
  (12/177), `avif_q60` **1.8%** (5/273).

### Post-review audit fixes

- **Unrounded Oklab bias threshold (`0.00276`)**: matches Spike d's unrounded train fit strictly
  below `s0072/hue_20` (`0.002783`), fixing the 4-decimal rounding slip from `0.0028`.
- **Full `8/8` JPEG verification decode (`decode::decode_for_verify`)**: decodes candidate JPEGs up
  to 64 MP without DCT downscaling (skipping redundant pHash/dHash work and optionally computing
  `native_pixel_hash` in the same pass), removing the filter mismatch vs PNG/BMP/WebP at its root.
- **Default `CropMode::Off`**: matches Spike d conclusion 8 and cuts default Stage 4 wall time by
  ~2.2x (`142.9 s` vs `309.4 s` at 4 GiB), while keeping `--crop-mode auto|always` and lazy
  `verify::register_crop` for Stage 5 UI.
- **Strict crop coverage bound & `is_same_px` guard (`src/verify.rs`)**: `crop_confirmed` requires
  `cover < 0.96` so full-frame re-encodes/edits are not labeled as crops, and `is_same_px` ensures
  attribute-blocked same-pixel pairs always land in `Yellow / Edited`.
- **Connected-component batch clustering (`cluster_pairs_by_component`, since replaced)**: orders thumbnail-requiring
  candidates by connected component `(Reverse(comp_size), root, hash_a, hash_b)` so duplicate
  clusters stay inside a single 512 MiB thumbnail batch (`63,641` -> `6,919` decodes).
- **Buffer bounds hardening (`src/verify.rs`)**: `orient_rgba`, `box_resize_rgba`, and `lab_layers`
  check buffer lengths explicitly to guarantee zero panics on malformed/truncated buffers.
- **Yellow alert hygiene & zero-clone features (`src/groups.rs`, `src/engine.rs`)**: suppressed
  intra-green-group yellow alerts (verified `0` ground-truth non-green alerts lost), deduplicated
  alerts per equivalence-class pair with total-order `better_yellow_alert` / `better_green_edge`,
  passed `&ImageFeatures` by reference into `collect_content_meta`, and removed the dead
  `_path_check` stub.

## Verification

- `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`,
  `cargo clippy --all-targets --locked --features spikes -- -D warnings`, and `cargo audit` (188
  crate dependencies) all pass with zero warnings.
- `cargo test --locked`: **101** unit and `proptest` tests pass (10 Stage 4 tests covering Oklab
  worst-cell/bias, alpha black/white backgrounds, tiny `< 64 px` branch, pixel rotation cap,
  pure-Rust 2D FFT NCC crop registration, blocking attributes, non-chaining star grouping,
  intra-green yellow suppression, `proptest` order-independence/disjointness/no-intra-group-yellow
  invariants, and full Stage 4 engine integration).
