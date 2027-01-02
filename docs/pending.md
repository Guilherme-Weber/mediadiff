# Pending items

Updated: 2026-12-30 (review of `v1.3.1`, [review-2026-12.md](review-2026-12.md)).

## Shipped through `v1.2.0`

- [x] **GPUI Kit 1.0.0 desktop migration (`ADR 0002`, `v0.2.0`).** Replaced Slint with Direct3D 11 native GPUI (`src/gpui_ui/`), Windows 11 Dark Fluent theme, virtualized lists, keyboard shortcuts, mouse-wheel zoom/pan, EXIF/ICC/XMP metadata helpers, Yellow multi-image star groups, Oklab affine tone-fit, and Harris+RANSAC geometric verification.
- [x] **Optional local VLM review (`ADR 0003`, `v1.0.0` & `v1.1.0`).** Zero-crate OpenAI-compatible HTTP client (`src/ai.rs`), managed `llama-server.exe` lifecycle, SQLite `ai_verdicts` cache, `YellowCategory::Unrelated`, Green–Yellow deduplication, `768 px` Lanczos preview input, and Hybrid Prompt v3 validated on the 7-model RTX 5070 Ti benchmark (`MiniCPM-V-4.5 Q6_K`: `31 / 33 = 93.9%` UI accuracy, `0` refusals).
- [x] **Automatic GitHub Releases updates (`v1.2.0`).** Pure-Rust SHA-256 verification against `SHA256SUMS.txt`, strict HTTPS GitHub host allowlist, live **Check for updates** and **Download & install** in **Settings**, plus `mediadiff update [--check]` CLI command preserving `models/`, `vlm/`, sessions, and SQLite caches.
- [x] **2x DPI UI screenshots (`docs/images/`, `v1.2.0`).** Captured synthetic-artwork screenshots of **Duplicates (Green)** Side-by-Side and **Alerts (Yellow)** Diff Map and embedded them in `README.md` and `README.pt-BR.md`.
- [x] **CLI regression script (`scripts/regression.ps1`, `v1.2.0`).** Side-by-side baseline vs candidate scan comparison with `-FailOnGreenDiff`.
- [x] **Dependency bumps (`v1.2.0`).** Updated `rusqlite` `0.43.0` -> `0.44.0` and `serde` `1.0.228` -> `1.0.230` across workspace and `fuzz/`.
- [x] **GPU-native zoom/pan (`v1.2.0`).** Replaced per-frame CPU `slice_viewport` texture re-upload in `src/gpui_ui/comparer.rs` with GPU quad scale/translate transforms (`ZoomState::gpu_quad_transform`).
- [x] **Exact Multi-Index Hashing (`v1.2.0`).** Replaced `O(N^2)` 256-bit scan in `src/knn.rs` for large collections (`>= 2,048` unique hashes, `max_dist <= 49`) with exact 25-slice CSR MIH verified bit-for-bit against linear scan. **Reverted after `v1.3.1`:** it was slower than the scan it replaced.

## Open backlog

- [x] Qwen3.5-9B is the default VLM preset ([ADR 0004](adr/0004-default-vlm-model.md)).
- [x] The VLM reviews Variant pairs matched only by geometry when the aspect ratio is the same ([ADR 0005](adr/0005-vlm-reviews-geometry-only-variants.md)).
- [x] That measurement repeated on 90 new pairs: the rule is confirmed ([ADR 0005](adr/0005-vlm-reviews-geometry-only-variants.md)).
- [x] Pairs with 16 to 39 matching points must also agree in the pixels of the area they share ([ADR 0006](adr/0006-weak-geometry-needs-matching-pixels.md)).
- [ ] At the next nightly bump in `fuzz/rust-toolchain.toml`, try the fuzz targets again without `-asan-stack=0` and `-sanitizer-coverage-level=3` (`scripts/fuzz.ps1`). On MSVC, coverage level 4 and ASan's stack marks each end exception cleanup in an illegal instruction, so a corrupt JPEG that `catch_unwind` handles looks like a crash in `decode_image`. Until then fuzzing does not check stack variables; heap and global checks stay on. Retested on 2026-12-27 with `nightly-2026-12-26` (LLVM 23.1.8): `decode_image` still stops on the same input without both options and with either one alone, so both stay. Try again when the nightly moves to a newer LLVM.
- [x] Stages 2 to 4 on the full 1.17M-image library: 5 h 38 min, 13.4 GiB of memory at most ([full-library-scan.md](full-library-scan.md)).
- [x] Green accepted pictures with a small local difference; it now checks the worst pixel, border included ([ADR 0007](adr/0007-green-checks-the-worst-pixel.md)).
- [x] That scan gave 8.08M yellow alerts, shown as 3.73M groups; the scan now keeps review sets: 1.13M alerts, 284k groups ([ADR 0008](adr/0008-yellow-review-sets.md)).
- [ ] 286k groups are still too many to go through one by one: order or fold them by folder.
- [x] Verification peaked at 17.4 GiB on the full library, in short spikes: 16 threads each opened a large image (about 0.5 GB for a 64 MP PNG), and only the bytes of the files were bounded. All open images now share 2 GiB ([full-library-scan.md](full-library-scan.md#where-the-memory-peak-came-from)). On the full library, verification now peaks at 13.6 GiB.
- [x] That scan still peaked at 20.0 GiB for about 10 s: grouping copied all 8.4M alerts before dropping most of them. It now copies only the ones it reports: 0.9 GiB instead of 8.1 ([full-library-scan.md](full-library-scan.md#again-with-151)). The full library was not scanned again with this change.
- [x] Verification was 75% of that scan: each thumbnail was decoded about 8 times and threads waited for each other. It is now 1.5 to 2.5 times as fast with the same verdicts ([ADR 0009](adr/0009-verification-order-and-allocator.md)). The full library went from 5 h 38 min to 3 h 24 min ([full-library-scan.md](full-library-scan.md#again-with-150)).
- [x] A session saved before 1.4.2 keeps its wrong Green groups: the app warns, and bulk commands skip its re-encoded groups.
- [x] The installed app did not find the CUDA libraries of the local AI. With them, the search over the 652,835 embeddings of the full library takes 42 s; DirectML takes 201 s for 200,000.
- [ ] Remove the `RUSTSEC-2026-0724` exception (`zbus`, Linux-only, not in the Windows build) from `.cargo/audit.toml` once no `zbus` older than 6.9.0 is in `Cargo.lock`. Version 5 comes from `atspi` through `gpui-kit` and has no fix yet.
- [ ] From 2027-01-08, update `zbus` to 5.19.3 and 6.12.0, `zvariant` to 5.15.3 and `zgvariant` to 2.1.0, and remove the `RUSTSEC-2026-0740`, `0741`, `0751` and `0752` exceptions.
