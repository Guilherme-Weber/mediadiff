# Changelog

All notable changes to `mediadiff` are documented in this file.
The format follows Keep a Changelog 1.1.0 and Semantic Versioning.

## [Unreleased]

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
