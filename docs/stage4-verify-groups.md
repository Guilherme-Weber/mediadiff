# Stage 4: layered verification, certainty classes, and deterministic non-chaining groups

Date: 2026-12-15. Implemented across `src/verify.rs` and `src/groups.rs`, and integrated into
`src/lib.rs`, `src/engine.rs`, `src/report.rs`, and `src/main.rs`.

## Design & decisions

- **Layered pair verification (`src/verify.rs`)**:
  - Evaluates Stage 3 candidates (`SSCD >= 0.5 || best_hamming8(pHash) <= 48`) through the exact
    layers validated in Spike d (`docs/spikes/04-corpus.md`):
    1. **Green-blocking attributes**: frame count mismatch / animated vs still, `alpha_used`,
       `high_bit_depth` (>8-bit), `hdr`, or differing non-sRGB `color_profile` forbid `Green`.
    2. **Native `same_pixels` + lazy `native_pixel_hash`**: pairs with identical dimensions,
       green-compatible attributes, and identity orientation whose `pixel_hash` was deferred in
       Stage 2 (e.g. DCT-scaled large JPEGs) compute `decode::native_pixel_hash` on demand from the
       same batched read buffer.
    3. **8-orientation selection**: selects `orient` (`0..8`) minimizing `pHash + dHash` among
       aspect-compatible orientations (`|ln(ra / rb)| <= 0.03` or `|ln(ra * rb)| <= 0.03`),
       preferring identity unless another orientation improves by > 8 bits. Any pixel turn/mirror
       (`orient != 0`) caps the pair at `Yellow / Edited`.
    4. **Same-frame Oklab check (`|ln(ar_a / ar_b)| <= 0.02`)**: Pillow-compatible premultiplied
       box resampling to the smaller thumbnail size (one octave lower when sizes differ and
       `min >= 128` to cancel resampler ringing), `+-1 px` micro-alignment, sRGB -> Oklab over
       black and white backgrounds when alpha is used, and 2D `f64` integral-image worst-cell
       mean error (`<= 0.0206`) and worst-cell signed bias (`<= 0.0028`) covering all borders.
    5. **Tiny native branch (`min side < 64 px`)**: direct Oklab comparison without octave
       halving (`max <= 0.0032` and `mean <= 0.0428`), matching integer nearest-neighbor sprite
       upscales cleanly via box reduction while rejecting 1-pixel edits.
    6. **Pure-Rust 2D radix-2 FFT NCC crop registration** (`CropMode::Off | Auto | Always`):
       16 geometric scales at 160 px longest side with `f64` prefix sums for variance, validated in
       Oklab (`ncc >= 0.90`, `cell_err <= 0.06`). Only explains `Yellow / Edited`; never promotes
       to `Green`.
  - **Batched disk-friendly reads**: candidates requiring thumbnails are grouped into memory-bounded
    batches (`--thumb-cache-mib`, default `512 MiB`) and read in listing order through `FsView + Opener`
    (works identically on `RealFs` and `MemFs`).
- **Deterministic non-chaining grouping (`src/groups.rs`)**:
  - **Equivalence classes**: exact byte copies and `same_pixels` (Stage 2 + lazy Stage 4
    `SamePixels`) merge via Union-Find.
  - **Quality ranking (`QualityKey`)**: total deterministic order choosing the kept reference
    (`members[0]`): higher pixel area -> HDR -> >8-bit -> alpha -> lossless format tier -> larger
    file size -> lowest path key -> lowest content hash.
  - **Non-chaining green stars**: equivalence classes are visited in descending quality order;
    each unassigned class anchors a `GreenGroup` and attaches only unassigned classes with a
    *direct* verified `Green` (`Reencoded`) edge to that anchor.
  - **Zero silent loss on non-chained edges**: any direct `Reencoded` edge whose endpoints landed
    in different green groups is emitted as a `YellowAlert` (`from_unmerged_green = true`).
  - **Strict separation**: `YellowAlert` (`Edited` / `Similar`) entries never enter any
    `GreenGroup`, guaranteeing Stage 5 bulk green actions can never touch an alert.
- **Pipeline, CLI & JSON (`src/engine.rs`, `src/report.rs`, `src/main.rs`)**:
  - Added `Phase::Verifying`, `Stage4Options`, CLI flags `--no-verify`, `--crop-mode <off|auto|always>`,
    and `--thumb-cache-mib <n>`, and JSON `green_groups` / `yellow_alerts` sections with summary
    counters.

## Corpus regression (`D:\mediadiff-test\corpus`, 9,315 labeled pairs)

Measured on the warm Stage 3 cache (`D:\mediadiff-test\stage4-val\corpus.sqlite`, 8,719 images,
67,306 Stage 3 candidates, release binary with CUDA kNN, `--crop-mode off`, 512 MiB thumbnail
budget):

- **Wall time**: `271.0 s` (`listing 0.2 s`, `cache 0.6 s`, `search 2.8 s`, `verify 267.3 s`).
- **Verification throughput & output**: `67,306` verified (`2,689` green: `133` lazy `same_pixels`
  + `2,556` `reencoded`; `64,612` yellow: `48,748` edited + `15,864` similar; `5` different;
  `1,242` on-demand `native_pixel_hash` computations) -> **545 green groups** (`2,173` extra
  copies, `1,744.2 MiB`), **64,737 yellow alerts** (`125` `from_unmerged_green`), **0** duplicate
  memberships across green groups.

### Confusion matrix vs Spike d labels (`bench/corpus-scored.csv` + `corpus-noop.csv`)

**Test split (`n = 4,541`):**

| expected \ predicted | green | yellow | different | total |
| --- | ---: | ---: | ---: | ---: |
| green | 1,024 | 1,177 | 56 | 2,257 |
| yellow | **1** | 1,930 | 140 | 2,071 |
| different | **0** | 11 | 149 | 160 |
| near | 2 | 36 | 15 | 53 |

- **Green recall (test)**: `1,024 / 2,257` (**45.37%**; Spike d Python was 47.4% without
  non-chaining grouping and without ICC profile blocking).
- **False green (test)**: **`1 / 2,231` (0.045%)** — the exact same single invisible edge edit
  (`src/s0227.png` vs `img/s0227/color.png`) observed in Spike d Python (`1 / 2,231 = 0.04%`).
- **Different -> yellow (test)**: `11 / 160` (**6.9%**, down from `50 / 160 = 31.3%` in Spike d
  thanks to Stage 3 candidate pruning).

**All pairs (`n = 9,315`):**

| expected \ predicted | green | yellow | different | total |
| --- | ---: | ---: | ---: | ---: |
| green | 2,040 | 2,216 | 128 | 4,384 |
| yellow | **1** | 3,835 | 305 | 4,141 |
| different | **0** | 40 | 559 | 599 |
| near | 5 | 134 | 52 | 191 |

- **False green (all)**: **`1 / 4,740` (0.021%)** vs Czkawka 12.0.2's **24–56%** (user preset
  **32.1%**) on the same corpus.
- **Green recall by kind**: `copy` **100.0%** (80/80), `png_resave` **100.0%** (249/249),
  `upscale2_nearest` **100.0%** (79/79), `upscale4_nearest` **100.0%** (79/79), `webp_lossless`
  **98.6%** (342/347), `bmp` **97.2%** (172/177), `meta_strip` **94.8%** (91/96; the 5 held in
  yellow are non-sRGB ICC profile losses such as `Dot Gain 20%` that Rust correctly blocks),
  `exif_orientation_6` **61.5%**, `jpeg_q95` **57.6%**, `jpeg_q75` **39.2%**, `telegram` **38.6%**,
  `down_75` **32.0%**, `down_50` **31.5%**, `webp_q80` **30.0%**, `down_25` **19.8%**, `whatsapp`
  **12.1%**, `jpeg_q50` **6.2%**, `avif_q60` **1.8%**.

## Known optimization opportunity for Stage 5 / scale

- With the default 512 MiB thumbnail RAM budget and `(hash_a, hash_b)` batch ordering, verifying
  67,306 candidates across 8,520 unique images decoded **63,641 thumbnails** (~7.5x redundant
  re-decodes across ~16 batches -> 267.3 s). Introducing a compact persistent SSD thumbnail cache
  (already planned in v2 step 3 for both verification and the Slint UI) or graph-partitioned
  batching will reduce Stage 4 verification time by ~6–10x on large libraries.

## Verification

- `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`,
  `cargo clippy --all-targets --locked --features spikes -- -D warnings`, and `cargo audit`
  (188 dependencies) all pass with zero warnings.
- `cargo test --locked`: **100** unit and `proptest` tests pass (`verify.rs` Oklab worst-cell/bias,
  alpha over black & white, tiny sprite upscales, orientation cap, FFT/NCC crop registration,
  blocking attributes; `groups.rs` non-chaining stars, quality ranking, `proptest` invariants;
  `engine.rs` end-to-end Stage 4 pipeline).
- `cargo llvm-cov --locked --no-report && cargo llvm-cov report --summary-only`: **76.52%** line
  coverage (`9,656` lines; `verify.rs` **82.87%**, `groups.rs` **84.26%**, `knn.rs` **81.27%**).
