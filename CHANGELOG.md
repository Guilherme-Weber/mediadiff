# Changelog

All notable changes to `mediadiff` are documented in this file.
The format follows Keep a Changelog 1.1.0 and Semantic Versioning.

## [1.5.2] - 2026-12-30

### Fixed

- **Much lower memory peak at the end of a large scan (`src/groups.rs`).** Grouping copied every alert before dropping the ones no review needs. On 8.1M alerts it now takes 0.9 GiB instead of 8.1, with the same result.

## [1.5.1] - 2026-12-30

### Fixed

- **Lower memory peaks while scanning folders with very large images (`src/decode.rs`).** Up to 16 images were opened at the same time without a limit on their total size. They now share 2 GiB. On 1,275 images of 12 megapixels or more, the peak goes from 11.3 to 5.9 GiB, with the same result.
- **Review sessions from before 1.4.2 could still send a different image to the Recycle Bin in a bulk action (`src/session.rs`).** Those versions could put different images in a “Re-encoded” group, and a saved session keeps its groups. The app now warns when a session may be that old, and **Auto: keep best** and **Folder A × Folder B** skip its “Re-encoded” groups. Marking files one at a time still works, and a new scan fixes the groups.
- **The neighbor search now uses CUDA in the installed app (`src/ai.rs`, `src/win.rs`).** The CUDA libraries that come with the local AI (CUDA version of `llama-server`) were not found, so the search ran on DirectML. On 200,000 images it goes from 201 s to 7 s. Without those libraries, nothing changes.

## [1.5.0] - 2026-12-29

### Added

- `mediadiff scan --all-alerts` keeps every Yellow pair, as earlier versions did.

### Changed

- **Far fewer groups to review in large sets of near-equal images ([ADR 0008](docs/adr/0008-yellow-review-sets.md)).** The scan keeps the review groups and the closest match of every image, and only counts the pairs that link two images already on review. On a library of 1.17M images, the queues go from 3.7M groups to 284k, and no image leaves the review. It applies to new scans.
- **Visual verification is about twice as fast ([ADR 0009](docs/adr/0009-verification-order-and-allocator.md)).** Linked images are compared together, so each file is read and decoded fewer times, and the threads no longer wait for each other. A full scan of 1.17M images goes from 5 h 38 min to 3 h 24 min. The default memory for thumbnails (`--thumb-cache-mib`) goes from 512 MiB to 2 GiB, and the peak of that scan from 13.4 to 17.4 GiB; `--thumb-cache-mib 512` brings back the old limit.

### Fixed

- **A review session with millions of pairs could take hours to open (`src/sets.rs`, `src/workspace.rs`).** Grouping is now fast and runs in the background, and marking a file no longer searches every group.
- **Saved marks in Near-identical, Variant, and Similar could be lost or counted in the wrong queue when the groups changed, for example after an AI review.** They now follow the file.

## [1.4.2] - 2026-12-27

### Changed

- **Fewer different pictures in Variant because of a shared frame, logo, or menu ([ADR 0006](docs/adr/0006-weak-geometry-needs-matching-pixels.md)).** A match with few points now also compares the area the two images share, and goes to Similar when most of it differs. On 80 new labeled pairs of this kind, the right ones went from 24 to 44 without AI review and from 47 to 52 with it, with no variant lost. It applies to new scans; saved sessions do not change.

### Fixed

- **Two versions of a picture with a small difference could be in the same Identical group ([ADR 0007](docs/adr/0007-green-checks-the-worst-pixel.md)).** A re-encoded copy was accepted by the average of each area, where another mouth, eyebrow, or small mark faded out, and the outer 2 pixels were not compared at all. The worst pixel now counts too, border included, and such a pair goes to Variant. In 32 labeled pairs of this kind from a real library, none stays in Identical; on a new test corpus 8 of 1,894 true copies move to Variant. **Scan again before using bulk actions on Re-encoded groups:** saved sessions keep the old groups.
- **The AI review summary could count more unrelated pairs than the "Ignored by AI" tab shows (`src/gpui_ui/mod.rs`, `src/workspace.rs`).** It counted the model's answers, also when the app keeps the pair in Similar. It now counts the tab where each pair ended up, and the progress line no longer replaces the summary when the review ends.

## [1.4.1] - 2026-12-23

### Fixed

- **The local VLM server could keep running, with the model in GPU memory, after the app was gone (`src/ai.rs`, `src/win.rs`).** It happened when the window was closed while the model was still loading, or when the app crashed or was ended from Task Manager. Windows now ends the server together with the app in every case.

## [1.4.0] - 2026-12-23

### Changed

- **Qwen3.5-9B is the recommended local VLM ([ADR 0004](docs/adr/0004-default-vlm-model.md)).** On pairs never used to write the prompts it puts `81.3%` in the right review queue, against `64.7%` for MiniCPM-V 4.5 Q6_K, with the same GPU memory. Run **Download & install VLM** in Settings to get it (~7.8 GiB). It is now the only model offered there: MiniCPM-V 4.5 is gone from Quick Setup, but an installed copy or any other GGUF in `vlm\models\` keeps working.
- **One sidebar tab per review queue (`src/gpui_ui/`).** The Green and Yellow tabs, with filters inside, are now **Identical**, **Near-identical**, **Variant**, **Similar**, and **Ignored by AI**, each with its count. The last one shows up once an AI review puts something there. **Send to Recycle Bin**, **Move to folder**, and the pending count now cover only the open queue; before, they also took files marked in other Yellow categories.
- **AI review also covers part of the Variant pairs matched only by geometry ([ADR 0005](docs/adr/0005-vlm-reviews-geometry-only-variants.md)).** A shared frame or logo could lock two different images in Variant. When both images have the same aspect ratio, the VLM can now move such a pair to Similar, never to Unrelated. With different ratios the pair stays locked, because it is nearly always a crop. In 53 labeled pairs, correct ones went from 41 to 46. A full review covers 12% more pairs in a real scan; these come last.
- **Scans use about half the CPU time with the same results (`src/verify/`, `src/simd.rs`, `src/decode.rs`).** On an 8,564-pair corpus the verification stage went from `136 s` to `60 s` and the whole scan from `157 s` to `81 s`, with the same candidates, Green groups, Yellow alerts, and classes. Hot loops now run on AVX2 + POPCNT where the CPU has them; reported cell errors may differ in the 7th decimal place because the cube root is now correctly rounded.
- **Faster pHash candidate search (`src/knn.rs`).** Replaced the Multi-Index Hashing of `1.2.0`, which was slower than the scan it had replaced, with a tiled scan: `3.9 s` to `0.47 s` on 26,785 hashes and `259 s` to `25 s` on 214,280, with identical pairs. The neighbor search also stops copying every embedding (2 KiB per image).
- **Keep and Discard sit at the end of every copy row (`src/gpui_ui/comparer.rs`).** They line up in the same place in all rows, and are larger.

### Added

- **Held-out accuracy check (`scripts/corpus-holdout.py`, `scripts/corpus-score.py`).** Builds a labeled corpus from images never used in development and scores a scan report with confidence intervals. Result: `0.10%` false green (`5 / 5,053`) and `0 / 1,479` on unrelated pairs ([docs/review-2026-12.md](docs/review-2026-12.md)).
- **Local VLM benchmark (`examples/pair_eval.rs`, `scripts/vlm-run.py`, `scripts/vlm-score.py`).** Runs the app's own prompts over labeled pairs. On 252 new pairs the previous preset (MiniCPM-V 4.5) puts `64.7%` in the right queue and Qwen3.5-9B `81.3%` with the same memory.

### Fixed

- **A copy with no visible difference could land in Variant (`src/verify/mod.rs`).** When two images are equal almost everywhere, a tiny difference in one spot looked like a local edit. Such pairs are now Near-identical, also in saved sessions. It moves 28 of 39,502 Yellow alerts in a real scan.
- **The last copy of a Yellow group could be disposed of in a rare sequence (`src/workspace.rs`).** Moving a file that was in two groups and undoing it left a hidden Discard mark in the second group. After the other copy in the first group was disposed of, an action could take the restored file too. Marks are now cleared in every group, and an action is refused when it would take the last live copy of any group.
- **The comparer toolbar could cut off the Reviewed button (`src/gpui_ui/comparer.rs`).** It now wraps to a second line when the window is narrow.
- **Quick Setup ignored the model it had just installed when another was in the folder (`src/gpui_ui/mod.rs`).** The app always started the largest file in `vlm\models\`. The installed model is now saved.
- **A tiny malformed GIF could exhaust memory (`src/decode.rs`).** A frame much larger than the canvas made the decoder allocate gigabytes (7 GB for a 144-byte file). Such files are now skipped as corrupt.
- **Weekly fuzz and Miri workflows never ran.** Both pinned `Swatinem/rust-cache` to a truncated commit SHA, so GitHub rejected them before the first step. The Miri build and the MSVC instrumentation flags of `scripts/fuzz.ps1` are fixed too.
- **Corrected documentation claims:** network use (updates, VLM download, and the configured VLM server do connect, only on request), the VLM benchmark (not blind: prompts were tuned on the same pairs), and AVX2/FMA use in the CPU search.

## [1.3.1] - 2026-12-20

### Fixed

- **Fixed horizontal button clipping in Settings cards (`src/gpui_ui/settings.rs`).** Added `.min_w_0()` on `.flex_1()` text columns and `.flex_shrink_0()` on action button containers across all Settings cards, and placed the VLM Quick Setup action buttons (**Download & install VLM** / **Cancel** + **Open `vlm/` folder**) on their own wrapping bottom row so buttons never clip at any window width.
- **Handled dangling Windows directory junctions in VLM Quick Setup (`src/ai_setup.rs`).** Automatically clears a broken/dangling `%LOCALAPPDATA%\mediadiff\vlm` junction before creating `llama-server\` and `models\` so `create_dir_all` no longer fails with `os error 183`.

## [1.3.0] - 2026-12-20

### Added

- **One-click Local VLM Quick Setup in Settings (`src/ai_setup.rs`, `src/gpui_ui/settings.rs`).** Added a built-in Quick Setup panel inside **Settings → Local AI / VLM review** with zero new Cargo dependencies: auto-detects NVIDIA CUDA (`nvcuda.dll`) vs. Vulkan (`AMD / Intel / NVIDIA`), offers `MiniCPM-V 4.5 Q6_K` (`16 GB+ VRAM`, ~7.3 GiB) and `MiniCPM-V 4.5 Q4_K_M` (`8–12 GB VRAM`, ~5.7 GiB) presets, downloads official `ggml-org/llama.cpp` Windows x64 archives and `openbmb/MiniCPM-V-4_5-gguf` weights into `%LOCALAPPDATA%\mediadiff\vlm\` via resumable `curl.exe -C -` with live progress bar and clean cancellation, verifies every downloaded archive and GGUF file against official SHA-256 digests in pure Rust, and includes an **Open `vlm/` folder** shortcut.

## [1.2.0] - 2026-12-20

### Added

- **Verified GitHub Releases self-update in Settings and CLI (`src/update.rs`).** Added zero-dependency HTTPS update checking and installation (`mediadiff update [--check]` and **Settings → Updates → Check for updates / Download & install**) using Windows' built-in `System32\curl.exe` (strict HTTPS + GitHub host allowlist, Schannel native TLS) and `System32\tar.exe`, pure-Rust FIPS 180-4 SHA-256 verification against `SHA256SUMS.txt`, symlink/reparse-point staging guards, writable portable-install validation, and detached in-place replacement preserving `models/`, `vlm/`, review sessions, and SQLite caches.
- **Side-by-side CLI regression harness (`scripts/regression.ps1`).** Compares any baseline release tag or binary against a candidate build on a read-only copy corpus, diffing Green groups, Yellow alerts, and wall time with optional `-FailOnGreenDiff`.
- **High-DPI UI screenshots (`docs/images/`).** Added synthetic-artwork screenshots of **Duplicates (Green)** Side-by-Side and **Alerts (Yellow)** Diff Map in `README.md` and `README.pt-BR.md`.

### Changed

- **Exact Multi-Index Hashing (MIH) for large `phash_candidates` collections (`src/knn.rs`).** Replaced the `O(N^2)` 256-bit Hamming scan for large collections (`>= 2,048` unique hashes, `max_dist <= 49`) with exact 25-slice pigeonhole CSR bucket indexing across all 8 dihedral orientations, verified bit-for-bit identical against linear scan.
- **GPU-native zoom and pan in the GPUI comparer (`src/gpui_ui/comparer.rs`, `src/comparer.rs`).** Replaced per-frame CPU `ZoomState::slice_viewport` re-slicing and D3D11 texture re-uploads on zoom/pan with GPU quad scale/offset transforms (`ZoomState::gpu_quad_transform`) inside clipped viewport wells.
- **Updated dependencies.** Bumped `rusqlite` `0.43.0` -> `0.44.0` (bundled SQLite) and `serde` `1.0.228` -> `1.0.230` across the workspace and `fuzz/`.

## [1.1.0] - 2026-12-19

### Changed

- **Upgraded local VLM pipeline to `768 px` preview decoding, Hybrid Prompt v3 (`SimilarSemantic` + `BorderlineVariant`), and `--reasoning off` (`ADR 0003`).** Benchmarked 7 VLM families (11 configurations) on a blind 45-pair ground-truth corpus (33 VLM-frontier pairs) on RTX 5070 Ti 16 GB: switching to `768 px` Lanczos previews + split `SimilarSemantic`/`BorderlineVariant` prompts lifted **`MiniCPM-V-4.5 Q6_K`** to **`31 / 33` (`93.9%` UI accuracy)** with **`0` refusals**, **`0` false `Unrelated`**, **`5 / 5` `Unrelated`**, **`10 / 10` `Variant`** (crops, low-inlier edits, and full-body outfit changes), **`9 / 9` pose/IRL**, and **`6 / 7` templates/borders** (`12.0 GiB` peak VRAM, `1.58 s/pair`), up from `21 / 33` (`63.6%`) in `v1.0.0`.
- **Extended Option 2A borderline `Variant` refinement to border-only high-error frames.** Alerts with `geom_inliers.is_none()`, `cell_err >= 0.35`, and `0.35 <= frame_grad_cos < 0.50` (such as matching comic-panel borders with different characters vs. outfit-swap variants) now pass through `AiPairMode::BorderlineVariant` alongside `16 <= geom_inliers < 40`, while pixel-aligned edits (`cell_err <= 0.20`), `grad >= 0.50`, confirmed crops, and `geom >= 40` remain strictly locked.

## [1.0.0] - 2026-12-19

### Added

- **Optional local VLM review for Yellow alerts (`ADR 0003`).** Added a pure-stdlib OpenAI-compatible HTTP/1.1 local VLM client and managed `llama-server.exe` supervisor in `src/ai.rs` (zero new crates in `Cargo.toml`, local/RFC1918 privacy boundary, `--alias` model normalization, clean `Drop` reaping). Reclassifies non-aligned `Similar` alerts and borderline low-inlier (`geom < 40`, non-pixel-aligned) `Variant` alerts into `SameCharacterDiffPose` / `SameSeriesTemplate` (`Similar` with `[AI XX%]` reason in EN or PT-BR), `SameArtworkVariant` (`Variant`), or `YellowCategory::Unrelated` (hidden from `All` behind an explicit `Unrelated (AI)` filter pill) while strictly preserving pixel/RANSAC authority over `Green`, `Near-identical`, pixel-aligned `Variant`, and strong geometric crops (`geom >= 40`). Persists verdicts in SQLite (`ai_verdicts` table in `cache.sqlite` + `alerts` columns in the review session) for 0 ms cache hits and resumable cancellation, with Settings controls for `llama-server`, Ollama, and LM Studio.

### Fixed

- **Eliminated duplicate Yellow alerts across members of the same `GreenGroup`.** Deduplicated Yellow alert emission in `src/groups.rs` by `(GreenGroup | EqClass)` instead of exact/pixel class only, preferring the Green group's highest-quality anchor copy so two `Reencoded` duplicates inside one Green group never spawn duplicate Yellow alerts against the same third image.
- **Respected `CARGO_TARGET_DIR` in `scripts/package-release.ps1`.** Allows staging release builds from custom target directories without hardcoding `target\release`.

## [0.2.0] - 2026-12-17

### Changed

- **Migrated the desktop UI from Slint 1.19.1 to GPUI Kit 1.0.0 (`ADR 0002`).** Replaced `src/gui.rs`, `ui/app.slint`, and `build.rs` with a Direct3D 11 native GPUI front end (`src/gpui_ui/`) directly over `ReviewWorkspace`. On the 61,668-alert corpus session, live Working Set dropped from `174.2 MiB` to `133.2 MiB` (`-23.5%`) and Private Bytes from `263.6 MiB` to `200.8 MiB` (`-23.8%`), reading lists directly via `uniform_list` without cloning rows (full release binary with ONNX Runtime is `48.12 MiB` vs `44.42 MiB` in `v0.1.1`; portable ZIP `85.43 MiB`).
- **Permissive MIT/Apache-2.0 dependency stack and leaner security audit.** Removed `slint` (`GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0`) and `slint-build`, reducing non-security `unmaintained` ignores in `.cargo/audit.toml` from 7 to 5 (`RUSTSEC-2024-0436` for `paste`, `RUSTSEC-2026-0192` for `ttf-parser`, and Linux-only `RUSTSEC-2026-0370`/`0371`/`0372` for `zvariant`/`zbus_names`; 0 CVEs, 0 unsoundness). Gated GPUI behind default feature `ui` so `fuzz/Cargo.lock` and Miri build the headless core with 0 GPUI advisories.
- **Native GPUI keybindings, virtualized lists with scrollbars, and async actions.** Wired `actions!` keybindings (`Up`/`Down` with `scroll_to_item`, `B`, `D`, `+`/`-`/`0`, `R`, focus-loss recovery), scrollbars on all list and detail panes, mouse-wheel zoom and synchronized drag pan, off-thread execution for batch actions/undo/cache clear/2D FFT/NCC **Check crop**, virtualized Green and Yellow group copy rows, and `#[gpui_kit::test]` headless coverage over `WorkspaceView`.
- **Windows 11 Dark Fluent palette and clearer Keep/Discard/A-B visual indicators.** Applied the `#202020` / `#2B2B2B` / `#1C1C1C` / `#60CDFF` / `#6CCB5F` / `#FCE100` / `#FF99A4` dark Fluent theme in `src/gpui_ui/theme.rs`, removed the redundant top-bar language toggle button (language switching remains in Settings), fixed vertical 3rd-line list clipping and duplicated diff-map reason text, and added `[A]` / `[B]` viewport/member tags plus color-coded Keep/Discard stripes, pills, and filled action buttons.

### Fixed

- **Core verification, KNN, safe-action TOCTOU, and Windows COM hardening.** Blocked multi-frame animations from `Certainty::Green` (`Reencoded`) unless every frame is verified; guarded `compare_frame`, `register_crop`, and `embed_batch_owned` against malformed/overflowing dimensions; made `phash_candidates` scan symmetrically so dense hubs cannot starve later rows; accepted TIFF type `13` (`IFD`) pointers in `src/header.rs`; hardened `actions` against symlink/reparse-point and hard-link survivor swaps, empty `roots` or `RecycleBin`+`Moved` undo bypasses, `..` destination paths, and unmarked sibling hard-link moves; pre-allocated batch manifests before mutating disk; moved `IFileOperation` onto an STA helper thread when invoked from MTA and respected `Policies\Explorer\NoRecycleFiles`; scoped WIC COM lifetime instead of TLS drop; bundled `THIRD_PARTY_NOTICES.txt` and failed packaging on missing runtime DLLs.

### Added

- **Yellow multi-image grouping, geometric RANSAC verification, cross-group sync, and free `[A]`/`[B]` comparison.** Added `PairClass::NearIdentical` (uniform compression, resolution, clamped per-channel Oklab affine tone-fit for contrast/optimizer curves, dark-background uniform contrast, or ICC-profile copies just outside Green's `0.02%` false-green threshold) and `PairClass::Variant` proven structurally via aligned Oklab gradient cosine (`grad_cos >= 0.35`) and pure-Rust multi-scale Harris + 64-D gradient-grid keypoint matching with deterministic 2D similarity RANSAC (`src/verify/geom.rs`, handling crops, zooms, borders, speech bubbles, signatures, and outfit/background edits while rejecting dark-background false positives). Added 3-category Yellow filter pills (`All`, `Near-identical`, `Variant`, `Similar`), non-chaining multi-image star groups (`YellowGroup`), cross-group `Discard` decision sync with cross-group survivor guards, free left-click `[B]` / right-click `[A]` member comparison on Green and Yellow groups, format + resolution (`WxH`) display, bidirectional `0.25..=1.0` refined FFT/NCC **Check crop**, category-scoped `Auto: keep best` + `Clear selection`, and explicit Recycle Bin / Move actions isolated from Green bulk rules (`Folder A x Folder B`).
- **Comparer metadata helpers (Wave 1 backlog).** Added bounds-checked EXIF `DateTimeOriginal` (`0x9003`, fallback `0x0132`) capture date extraction and `EXIF` / `ICC` / `XMP` presence indicators in `src/header.rs` (loaded off-thread per active group in `ReviewWorkspace`), plus a `native-only diff` indicator when a `Reencoded` copy has `cell_err == 0.0000` at 512 px while native pixels differ.

## [0.1.1] - 2026-12-15

### Fixed

- **Desktop UI `RefCell already mutably borrowed` crash on session load, scan completion, arrow navigation, and reviewed toggle.** Raw `RefCell::borrow_mut()` guards inside `match` and `if let`-chain expressions in `src/gui.rs` stayed alive across `refresh_*` calls. All UI adapter state access now goes through scoped `with_state` / `with_state_mut` helpers (enforced crate-wide in `clippy.toml`) and is covered by headless Slint callback tests.

### Added

- **WinUI 3 dark sidebar layout, Settings page, and SQLite cache clearing.** Rebuilt the Slint interface with a collapsible Windows 11 Fluent dark left `NavigationView` separating main review views (**Duplicates**, **Alerts**, **Folder A x Folder B**) from footer views (**History / Undo**, **Settings**). Added a **Settings** page with language selection, SQLite scan cache stats and **Clear cache** (`DELETE` + `VACUUM` + WAL truncate), a **Check for updates** placeholder for the next release, and program info with GitHub links.

### Changed

- **English default language and unified bottom progress bar.** Changed the default UI language to English (the language button now displays the active language: `EN` or `PT-BR`) and merged the scan/session progress bar into the bottom status footer to eliminate duplicated progress text.
- **Dependencies updated within the 7-day supply-chain cooldown.** Updated `windows-sys` (`0.61.2` to `0.101.0`, matching `windows 0.101.0`), `moxcms` (`0.8.1` to `0.9.2`), `serde` (`1.0.228` to `1.0.230`), and transitive crates (`getrandom 0.4.4`, `r-efi 7.2.0`, `schannel 0.1.31`, `unicode-segmentation 1.14.0`).
- **CI and release pipeline hardened.** Upgraded `actions/attest-build-provenance` to `v4.2.2`, upgraded `cargo-llvm-cov` in CI to `0.9.4` (SHA-256 verified), and scoped CI push triggers to `main` so pull requests do not trigger duplicate runs.

## [0.1.0] - 2026-12-15

### Added

- **Read-only Windows scan engine and SQLite WAL cache.** Enumerates directories with NTFS `FileId` via `GetFileInformationByHandleEx`, skips reparse points and cloud placeholders, collapses hard links, hashes files with 8 streaming readers (`BLAKE3`) under a bounded memory budget, and resumes interrupted scans from `%LOCALAPPDATA%\mediadiff\cache.sqlite` (`ADR 0001`).
- **Bounded image decoding and perceptual hashing.** Parses headers before allocating memory (300 MP ceiling, streaming PNG above 64 MP), decodes JPEG (`mozjpeg`), PNG, GIF, WebP, BMP, TIFF, ICO, and Windows WIC HEIF/AVIF (with `auxC` alpha fallback), converts non-sRGB profiles with `moxcms`, checks green-blocking attributes, and computes native premultiplied RGBA `pixel_hash` plus 8-orientation 256-bit `pHash`/`dHash`.
- **GPU candidate search.** Generates `288x288` letterbox SSCD embeddings (`DirectML`, `CUDA` fp32, or `CPU`) and runs exact `f16` top-k neighbor search (`CUDA`, 2-stage blocked `DirectML`, or `CPU` `f32`) with exact `f32` re-scoring, CSLS de-hubbing, `same_pixels` pre-collapse, and `pHash8` union.
- **Layered Oklab verification and non-chaining groups.** Decodes candidate JPEGs at full `8/8` scale (up to 64 MP), checks `+-1 px` micro-alignment over black and white alpha layers (`cell_err <= 0.0206`, `cell_bias <= 0.00276`), runs a dedicated `< 64 px` branch, supports on-demand 2D FFT/NCC crop registration, and builds deterministic star groups ordered `Exact`, `SamePixels`, `Reencoded` (`0.021%` false green on the 9,315-pair corpus) with yellow alerts strictly separated.
- **Safe reversible actions and Undo.** Plans actions only on green groups, enforces *"at least one physical copy survives"* per group, re-hashes both survivor and target with BLAKE3 before acting (TOCTOU guard), checks per-volume Recycle Bin quota (`FOFX_RECYCLEONDELETE`), moves without overwriting (`MoveFileW` plus verified cross-volume `create_new` copy), writes durable JSON manifests per batch, and validates manifest paths on `mediadiff undo`.
- **Desktop review UI (Slint 1.19.1, pt-BR default and English).** Launches directly when double-clicked (detaching an Explorer-owned console), loads SQLite WAL review sessions and previews asynchronously on background threads with progress bars, provides side-by-side (50/50 split), click-to-swap Blink A/B, and high-contrast diff-map modes with mouse wheel zoom and synchronized drag pan, highlights the oldest file and exact byte sizes on ties, and previews Folder A x Folder B rules with separate confirmation for quality downgrades.
- **Hardening suite and portable Windows x64 packaging.** Includes 129 unit, real-disk integration, and `proptest` tests (NTFS hard links, collision move/undo, multi-group survivor invariants, headless `ReviewWorkspace` state-machine tests, and `ScanJob` path-isolation tests), 6 standalone `cargo-fuzz` targets under `fuzz/`, weekly fuzz and Miri workflows, `scripts/package-release.ps1` with app-local DirectML/CUDA/CRT DLLs, and `.github/workflows/release.yml`.

### Known limitations

- Windows x64 only. Reparse points, offline cloud placeholders, and images above 300 MP are skipped and recorded in reports.
- Two trailing-`meta` Android HEIF test files fail inside Windows WIC with `E_INVALIDARG` and are recorded as skipped images.

### Deliberate omissions

- Permanent file deletion is omitted by design. Files only leave scanned folders via the Windows Recycle Bin or a verified move with a manifest.
- RAW camera formats and video deduplication are out of scope for `0.1.0`.
- Thumbnail previews are cached in memory (128 MiB LRU) rather than persisted on disk in `0.1.0`.
