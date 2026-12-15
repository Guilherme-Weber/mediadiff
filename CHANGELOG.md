# Changelog

All notable changes to `mediadiff` are documented in this file.

## [0.1.0] - 2026-12-15

Initial release covering Stages 0 through 6:

- **Stage 1 — Scan engine & cache (`scan`, `read`, `cache`, `exact`, `win`)**:
  - Windows directory listing with NTFS `FileId`, reparse-point safety (never follows junctions/symlinks), cloud placeholder skipping, hard-link collapsing, streaming 8-reader BLAKE3 hashing with bounded memory permits, and resumable SQLite WAL cache (`ADR 0001`).
- **Stage 2 — Bounded decoding & perceptual hashes (`format`, `header`, `features`, `decode`, `phash`, `wic`)**:
  - Bounds-checked header parser, decompression bomb limits (300 MP hard ceiling, streaming PNG > 64 MP), `mozjpeg` DCT + CMYK, Windows WIC HEIF/AVIF with `auxC` alpha preservation, `moxcms` sRGB conversion, green-blocking attributes, native premultiplied RGBA `pixel_hash`, and 8-orientation 256-bit `pHash`/`dHash`.
- **Stage 3 — GPU embeddings & exact f16 neighbor search (`embed`, `knn`)**:
  - SSCD `disc_mixup` (`288x288` letterbox, DirectML/CUDA-fp32/CPU), pure-Rust in-memory ONNX graph builder for exact `f16` top-k (CUDA plain + DirectML 2-stage blocked TopK + exact CPU `f32`), exact `f32` multi-chunk re-scoring, CSLS, `same_pixels` pre-collapse, and `pHash8` candidate union.
- **Stage 4 — Layered verification & deterministic groups (`verify`, `groups`)**:
  - Full `8/8` JPEG candidate decode (`decode_for_verify`), `±1 px` micro-aligned Oklab worst-cell error (`<= 0.0206`) & bias (`<= 0.00276`) over black/white alpha layers, native `< 64 px` branch, lazy `native_pixel_hash`, pure-Rust 2D FFT/NCC crop registration, connected-component 512 MiB batching, non-chaining quality-ranked green groups (`Exact` -> `SamePixels` -> `Reencoded`), and separate yellow alerts (`0.021%` false green on the 9,315-pair corpus).
- **Stage 5 — Safe actions, saved sessions & Slint desktop UI (`recycle`, `actions`, `session`, `i18n`, `comparer`, `gui`, `ui/app.slint`)**:
  - Green-only action planner enforcing *"at least one physical copy survives"*, pre-flight BLAKE3 TOCTOU verification, per-volume Recycle Bin quota check with `FOFX_RECYCLEONDELETE`, atomic `MoveFileW` + verified cross-volume copy, durable JSON manifests + `mediadiff undo`, SQLite WAL review sessions, Folder A x Folder B preview with `QualityDowngrade` confirmation, pt-BR (default) / English UI, click-to-swap Blink A/B comparer, mouse wheel zoom, synchronized drag pan, 50/50 split divider, oldest-date & exact-byte display, and keyboard navigation with list auto-scroll.
- **Stage 6 — Hardening (`tests/stage6_hardening.rs`, `fuzz/`)**:
  - 122 unit, integration, and `proptest` tests (real-disk NTFS hard links, collision move/undo, multi-group survivor invariants), 6 standalone `cargo-fuzz` targets, and end-to-end corpus regression verification.
