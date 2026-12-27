# Architecture

`mediadiff` separates read-only scanning, visual verification, review state management, reversible file actions, and desktop rendering into distinct layers. Every module except the three isolated Win32 FFI adapters (`src/win.rs`, `src/wic.rs`, `src/recycle.rs`) and the CPU-feature dispatcher (`src/simd.rs`) compiles under `#![deny(unsafe_code)]`.

## Pipeline overview

```text
Folders (read-only)
  │
  ▼  Stage 1: scan.rs + win.rs + read.rs + cache.rs + exact.rs
     NTFS FileId listing (no reparse points, no cloud placeholders)
     8 streaming readers (bounded memory) -> BLAKE3 -> SQLite WAL cache ("mdif")
     Hard links collapsed by (volume_prefix, FileKey) -> exact groups
  │
  ▼  Stage 2: format.rs + header.rs + features.rs + decode.rs + phash.rs + wic.rs
     Bounds-checked headers -> 300 MP ceiling -> mozjpeg / png / image / WIC
     Green-blocking attributes + native RGBA pixel_hash + 8-orientation pHash/dHash
  │
  ▼  Stage 3: embed.rs + knn.rs
     SSCD 288x288 letterbox (DirectML / CUDA-fp32 / CPU)
     Pure-Rust ONNX f16 GPU top-k + exact f32 CPU re-score + CSLS + pHash8 union
  │
  ▼  Stage 4: verify/{mod.rs, crop.rs, driver.rs} + groups.rs + sets.rs
     Full 8/8 JPEG decode (<= 64 MP), +-1 px micro-aligned Oklab cell_err/cell_bias
     Dual black/white alpha check, < 64 px native branch, optional 2D FFT/NCC crop
     Non-chaining star GreenGroups (Exact -> SamePixels -> Reencoded) + YellowAlerts
  │
  ▼  Stage 5: session.rs + workspace.rs + actions.rs + recycle.rs + comparer.rs
     SQLite WAL ReviewSession ("mdss") + UI-agnostic ReviewWorkspace
     Green-only ActionPlan -> survivor guard -> TOCTOU BLAKE3 -> Recycle Bin / Move + Undo
  │
  ▼  Thin GPUI Kit 1.0.0 adapter: src/gpui_ui/{mod.rs, theme.rs, lists.rs, comparer.rs, settings.rs} (ADR 0002)
```

## Key seams

- **`ScanJob` (`src/engine.rs`):** `validate_scan_job` and `run_scan_job` form the single entry point shared by CLI (`src/main.rs`) and desktop UI (`src/gpui_ui/`). Both enforce the whole-drive guard (`is_drive_root`), keep caches/sessions/reports outside scanned roots, discover `sscd_disc_mixup.onnx`, checkpoint the SQLite cache, and surface GPU/CPU fallback warnings.
- **`ReviewWorkspace` (`src/workspace.rs`):** Owns all interactive review state, `disposed_keys` hydration from non-undone manifests, live survivor checks, Folder A x Folder B `QualityDowngrade` confirmation, action execution/undo generic over `ActionBackend`, and cached file `mtime` / `CopyMetadata` (`EXIF`/`ICC`/`XMP`) for comparer display. This lets tests exercise the full multi-batch lifecycle headlessly without launching a window.
- **`FsView` + `Opener` (`src/scan.rs`, `src/read.rs`) and `ActionBackend` (`src/actions.rs`):** Platform filesystem and Recycle Bin calls sit behind traits with in-memory fakes (`MemFs`, `MemActionBackend`) so `proptest` and unit tests run deterministically in milliseconds.

## SQLite stores

| Store | Module | `application_id` | Default path | Purpose |
| --- | --- | --- | --- | --- |
| Scan Cache | `src/cache.rs` | `0x6D646966` (`"mdif"`) | `%LOCALAPPDATA%\mediadiff\cache.sqlite` | File metadata, `FileKey`, `BLAKE3`, Stage 2 features, Stage 3 embeddings (`ADR 0001`). |
| Review Session | `src/session.rs` | `0x6D647373` (`"mdss"`) | `%LOCALAPPDATA%\mediadiff\session.sqlite` | Lossless `GreenGroup` and `YellowAlert` snapshots, `Keep`/`Discard` decisions, reviewed flags, crop matches, and batch history. |

Both stores check `PRAGMA application_id` and `sqlite_master` read-only before writing (refusing unrelated files untouched), run in WAL mode with `synchronous = NORMAL`, `foreign_keys = ON`, `busy_timeout = 5 s`, and run `PRAGMA optimize` on clean completion.

## Compiler-enforced safety rules

Rules in [clippy.toml](../clippy.toml) and [Cargo.toml](../Cargo.toml) reject violations at compile time:

- `#![deny(unsafe_code)]` crate-wide; `unsafe` is permitted only in `src/win.rs`, `src/wic.rs`, `src/recycle.rs`, and `src/simd.rs` with `#[expect(unsafe_code, reason = "...")]` and `// SAFETY:` proofs per block.
- `std::fs::remove_file`, `remove_dir`, `remove_dir_all`, and `rename` are disallowed; only `src/actions.rs` carries audited `#[expect]` sites (post-verification source removal on cross-volume move and empty-folder tidy-up during undo).
- `std::fs::File::create` and `std::fs::write` are disallowed to prevent accidental truncation; outputs use `OpenOptions::new().write(true).create_new(true)`.
- `Path::exists` and `std::process::exit` are disallowed; code uses `Path::try_exists` and returns `ExitCode`.

Stage-by-stage design notes and benchmarks live in `docs/stage1-scan.md` through `docs/stage6-hardening.md`, and architectural decisions live in `docs/adr/` (`ADR 0001` SQLite WAL cache, `ADR 0002` GPUI Kit migration).
