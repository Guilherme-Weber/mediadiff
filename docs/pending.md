# Pending items

Updated: 2026-12-20 (`v1.1.0` published as `Latest`; `feat/auto-update` adds GitHub Releases self-update for `v1.2.0`).

## Shipped through `v1.1.0`

- [x] **GPUI Kit 1.0.0 desktop migration (`ADR 0002`, `v0.2.0`).** Replaced Slint with Direct3D 11 native GPUI (`src/gpui_ui/`), Windows 11 Dark Fluent theme, virtualized lists, keyboard shortcuts, mouse-wheel zoom/pan, EXIF/ICC/XMP metadata helpers, Yellow multi-image star groups, Oklab affine tone-fit, and Harris+RANSAC geometric verification.
- [x] **Optional local VLM review (`ADR 0003`, `v1.0.0` & `v1.1.0`).** Zero-crate OpenAI-compatible HTTP client (`src/ai.rs`), managed `llama-server.exe` lifecycle, SQLite `ai_verdicts` cache, `YellowCategory::Unrelated`, Green–Yellow deduplication, `768 px` Lanczos preview input, and Hybrid Prompt v3 validated on the 7-model RTX 5070 Ti benchmark (`MiniCPM-V-4.5 Q6_K`: `31 / 33 = 93.9%` UI accuracy, `0` refusals).
- [x] **Automatic GitHub Releases updates (`feat/auto-update`, for `v1.2.0`).** Pure-Rust SHA-256 verification against `SHA256SUMS.txt`, strict HTTPS GitHub host allowlist, live **Check for updates** and **Download & install** in **Settings**, plus `mediadiff update [--check]` CLI command preserving `models/`, `vlm/`, sessions, and SQLite caches.

## Remaining optional backlog

- [ ] **Add 2x DPI UI screenshots.** Capture synthetic-image screenshots of the GPUI desktop interface under `docs/images/` and embed them in `README.md` and `README.pt-BR.md`.
- [ ] **Add `scripts/regression.ps1`.** Create a baseline regression script comparing CLI scan outputs side by side across releases.
- [ ] **Dependency bumps (Dependabot).** Evaluate `rusqlite` `0.43.0` -> `0.44.0` (root and `fuzz/`) and `serde` `1.0.228` -> `1.0.230`.
- [ ] **GPU-native UV zoom/pan refinement (optional).** Replace CPU `ZoomState::slice_viewport` texture re-upload on pan/zoom frames with a GPU UV transform if higher-resolution previews need 120 FPS panning.
- [ ] **Multi-index hashing (MIH) for `phash_candidates` (optional).** Replace the `O(N^2)` 256-bit scan in `src/knn.rs` when single-scan collections exceed ~200k unique hashes.
