# Stage 6: hardening, fuzz targets, expanded proptests, and corpus regression

Date: 2026-12-15. Implemented across `tests/stage6_hardening.rs`, `fuzz/` (6 `cargo-fuzz` targets),
and buffer/parser hardening in `src/actions.rs` and `src/comparer.rs`.

## Hardening & code fixes

- **Manifest parser extraction (`src/actions.rs`)**: split `parse_manifest_bytes(&[u8])` out of
  `read_manifest(&Path)` so untrusted JSON manifest bytes are fuzzed and property-tested directly
  in memory without touching disk.
- **Comparer buffer-bounds hardening (`src/comparer.rs`)**: `ZoomState::slice_viewport`,
  `diff_heatmap`, and `draw_crop_box` now validate `rgba.len() >= width * height * 4` before
  indexing, eliminating potential panics on malformed or truncated `RgbaImage` buffers caught while
  writing the Stage 6 `proptest` suite.

## Integration tests & expanded `proptest` (`tests/stage6_hardening.rs`)

7 new integration and property-based tests (total test suite: **122 tests** = 115 lib + 7
integration + doctests):

1. `real_disk_scan_session_folder_preview_move_collision_and_undo`: full real-disk pipeline
   (`engine::run` -> `ReviewSession::save_scan` -> close/reopen SQLite -> `to_green_group` ->
   `folder_pair_summaries` / `preview_folder_rule` -> `auto_select` -> `plan_actions` +
   `execute_plan` with pre-existing collision file -> `read_manifest` -> `undo_manifest`),
   confirming zero overwrites, byte-for-byte restoration, and yellow-alert isolation.
2. `real_ntfs_hard_link_survival_and_action_safety`: creates a real NTFS hard link
   (`std::fs::hard_link`), verifies hard-link collapsing (`physical_copies() == 2`), confirms that
   marking one hard link of copy A plus copy B is refused with `ActionError::NoSurvivor`, moves
   copy B safely while keeping both links of copy A intact, and restores B via `undo_manifest`.
3. `manifest_bytes_parser_never_panics`: random 0..2,048-byte fuzz inputs through
   `actions::parse_manifest_bytes`.
4. `multi_group_hard_link_survivor_invariant`: randomized multi-group batches (1..=4 groups,
   2..=5 physical copies each, 1..=3 hard-link paths per physical copy) verifying that either
   `plan_actions` rejects the entire batch with `NoSurvivor` before touching any file, or execution
   leaves at least one intact physical copy in every group.
5. `groups_with_same_pixels_equivalence_classes_preserve_invariants`: verifies order independence,
   disjoint green groups, zero transitive chaining across `same_pixels` equivalence classes, and
   zero intra-green-group yellow alerts.
6. `comparer_and_verify_primitives_never_panic_on_weird_buffers`: randomized dimensions, truncated
   buffers, orientations, zoom, and pan across `orient_rgba`, `box_resize_rgba`, `slice_viewport`,
   `diff_heatmap`, and `draw_crop_box`.
7. `decode_image_never_panics_on_untrusted_bytes`: random untrusted byte payloads across `Jpeg`,
   `Png`, `Gif`, `WebP`, `Bmp`, `Tiff`, and `Ico`.

## Fuzz targets (`fuzz/`)

Standalone `cargo-fuzz` crate (`fuzz/Cargo.toml`, `fuzz/.gitignore` keeping `target/`, `corpus/`,
`artifacts/`, `coverage/` out of git) with 6 targets checked cleanly via
`cargo check --manifest-path fuzz/Cargo.toml`:

- `format_sniff`: `format::sniff`, `header_says_animated`, `tail_looks_complete`, `gif_frame_count`.
- `header_parse`: `header::parse` across all `Kind::ALL` + `ColorProfile::from_icc`.
- `decode_image`: `decode::decode_image` + `decode::decode_for_verify` (capped at 64 KiB inputs).
- `cache_blobs`: `Stage2Result::decode`, `embed::decode_embedding`, `phash::from_bytes`, and
  Windows `win::parse_extd_dir_info`.
- `manifest_json`: `actions::parse_manifest_bytes`.
- `verify_compare`: `verify::orient_rgba`, `box_resize_rgba`, `compare_frame`,
  `ZoomState::slice_viewport`, and `comparer::diff_heatmap`.

## Real-data validation (`D:\mediadiff-test`)

### 1. CLI end-to-end smoke test (`D:\mediadiff-test\stage6-e2e`)

Release binary (`target\release\mediadiff.exe`, 45.7 MB, built with Slint 1.19.1 + `ort` + LTO) on
copies of `s0089` (`bmp`, `png`, `jpeg_q95`) and `s0072` (`orig`, `hue_20`):

- `mediadiff scan --session --json`: emitted **1 green group** (`s0089`, 3 copies, 0.5 MiB extra)
  and **1 yellow alert** (`s0072/hue_20`), confirming `s0072` is excluded from green by the
  `0.00276` bias cut and exact parity between JSON and `session.sqlite`.
- `mediadiff undo <manifest.json> --session <session.sqlite>`: restored `s0089_q95 (1).jpg` back
  to its original path byte-for-byte without touching the pre-existing collision file
  `moved\B\s0089_q95.jpg`, marked `batches.undone = 1` in SQLite, and verified idempotent re-run
  (`0 restored, 1 skipped, 0 failed`).

### 2. Full corpus regression (`D:\mediadiff-test\corpus`, 9,315 labeled pairs, `bias <= 0.00276`)

Release binary run with `--cache corpus.sqlite --session corpus-s6.sqlite --knn-ep cuda --json corpus-s6.json`
at default `--crop-mode off` and `--thumb-cache-mib 512`:

- **Output**: **537 green groups** (`2,257` extra copies, **1,925.4 MiB** reclaimable), **61,668
  yellow alerts** (`196` `from_unmerged_green`), `6,919` unique thumbnails decoded (1.01x),
  `1,242` lazy `native_pixel_hash` computations.
- **SQLite session parity & invariants**: exact match between `corpus-s6.sqlite` and
  `corpus-s6.json` (`537` green groups, `61,668` yellow alerts), **0** duplicate memberships
  (`dup_membership = 0`), **0** intra-green-group yellow alerts (`intra_green_yellow = 0`).

**Test split (`n = 4,541` pairs):**

| expected \ predicted | green | yellow | different | total |
| --- | ---: | ---: | ---: | ---: |
| green | 1,060 | 1,141 | 56 | 2,257 |
| yellow | **1** | 1,930 | 140 | 2,071 |
| different | **0** | 11 | 149 | 160 |
| near | 2 | 36 | 15 | 53 |

- **Green recall (test)**: `1,060 / 2,257` (**46.96%**)
- **False green (test)**: **1 / 2,231 (0.045%)** — **0 / 160** on `different`.

**All pairs (`n = 9,315` pairs):**

| expected \ predicted | green | yellow | different | total |
| --- | ---: | ---: | ---: | ---: |
| green | 2,124 | 2,132 | 128 | 4,384 |
| yellow | **1** | 3,835 | 305 | 4,141 |
| different | **0** | 40 | 559 | 599 |
| near | 5 | 134 | 52 | 191 |

- **Green recall (all)**: `2,124 / 4,384` (**48.45%**; matches Spike d Python's 48.6%).
- **False green (all)**: **1 / 4,740 (0.021%)** — exact match with Spike d Python (`1 / 4,740 = 0.02%`).
  The sole false green is the invisible edge-AA pair `src/s0227.png` vs `img/s0227/color.png`;
  `src/s0072.jpg` vs `img/s0072/hue_20.jpg` is eliminated by `DEFAULT_GREEN_CELL_BIAS = 0.00276`.

## Verification

- `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`,
  `cargo clippy --all-targets --locked --features spikes -- -D warnings`, and `cargo audit` (622
  dependencies) all pass with zero warnings.
- `cargo test --locked`: **122** tests pass (115 lib + 7 integration/proptest + doctests).
- `cargo check --manifest-path fuzz/Cargo.toml`: all 6 fuzz targets check cleanly.
- `cargo build --release --locked`: clean release binary (`45,702,144` bytes).
