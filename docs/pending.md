# Pending items

Updated: 2026-12-16 (branch `spike/ui-gpui`, commit `726c9ee` + uncommitted Phases B/C/D working tree; `v0.1.1` is published as `latest` on GitHub).

## Published in `v0.1.1`

- [x] **Fix minor documentation drift in `README.md` and `README.pt-BR.md`.** Updated the automated test count and license notice.
- [x] **Discard the unpublished `v0.1.0` draft and ship `v0.1.1`.** Deleted the unpublished `v0.1.0` draft (keeping tag `v0.1.0` immutable), merged PR #6 (`43cd787`), verified `SHA256SUMS.txt` (`3b934e5a...6bf2bd7`) and `gh attestation verify`, and published `v0.1.1` as `latest`.
- [x] **Audit `fuzz/Cargo.lock` in CI.** Removed `Cargo.lock` from `fuzz/.gitignore`, committed `fuzz/Cargo.lock`, and added `cargo audit -f fuzz/Cargo.lock` to `.github/workflows/ci.yml`.

## Completed locally on `spike/ui-gpui` (for `v0.2.0`)

- [x] **GPUI migration spike and `ADR 0002` (`docs/adr/0002-ui-gpui.md`).** Installed `longbridge/gpui-kit@gpui-kit` and `longbridge/gpui-kit@gpui-kit-design-guides`, validated `gpui-kit 1.0.0` + `ort 2.0.0-rc.15` under `/MD`, measured `-51.1%` binary size (`21.72 MiB` vs `44.42 MiB`) and `-29.5%` peak Working Set (`122.8 MiB` vs `174.2 MiB`) on the 61,668-alert corpus session.
- [x] **GPUI Phases A–D implementation (uncommitted on `spike/ui-gpui`).** Replaced Slint (`src/gui.rs`, `ui/app.slint`, `build.rs`, `examples/gpui_spike.rs`) with `src/gpui_ui/` (`mod.rs`, `theme.rs`, `lists.rs`, `comparer.rs`, `settings.rs`), native `actions!` keybindings, `scroll_to_item`, mouse-wheel zoom and drag pan, **Check crop**, virtualized member list, `#[gpui_kit::test]` headless test (**134/134 tests** passing, Clippy default + `spikes` clean, `fuzz/Cargo.toml` check clean, 9/9 English docs at `Slop index 0.0`).
- [x] **Wave 1 comparer metadata backlog.** Added EXIF `DateTimeOriginal` capture dates, `EXIF`/`ICC`/`XMP` presence tags in `src/header.rs` / `src/workspace.rs`, and the `native-only diff` indicator when `cell_err == 0.0000` on `Reencoded` pairs.

## Immediate blockers before committing `spike/ui-gpui`

- [x] **Fix `.cargo/audit.toml` ignores for `gpui-kit 1.0.0` and gate `ui` feature.** Restored the 4 non-security `unmaintained` ignores (`5` total in root `Cargo.lock`, `0` CVEs, `0` unsoundness), gated `gpui-kit`/`rfd` behind `default = ["ui"]`, updated `fuzz/Cargo.toml` (`default-features = false`, `0` GPUI advisories in `fuzz/Cargo.lock`), and reconciled `CHANGELOG.md`, `CHANGELOG.pt-BR.md`, and `docs/adr/0002-ui-gpui.md`.
- [x] **Fix full-audit findings (core verification, KNN, safe actions/TOCTOU, COM, GPUI UI/workspace, CI/packaging, retired Slint skill, `CLAUDE.md`).** Addressed every Critical/High/Medium finding from the 2026-12-16 audit with regression tests and expanded fuzz targets.
- [x] **Commit the `v0.2.0` GPUI migration + audit hardening locally on `spike/ui-gpui`.**

## Pending before shipping `v0.2.0`

- [x] **Build local `v0.2.0` package and run live UI smoke test.** Packaged `D:\mediadiff-test\release-0.2.0\mediadiff-0.2.0-x86_64-pc-windows-msvc.zip` (`85.43 MiB`, `mediadiff.exe` `48.12 MiB`, full LTO `8m 12s`, all DLLs + `THIRD_PARTY_NOTICES.txt` verified) and ran live smoke test on `D:\mediadiff-test\gpui-bench-61k.sqlite` (`133.2 MiB` WS, `200.8 MiB` Private Bytes, title `'mediadiff: Duplicate Image Review'`, clean close, `stderr_len=0`, `orphans=0`).
- [ ] **User visual review of the local `v0.2.0` GPUI executable.** Open `D:\mediadiff-test\release-0.2.0\mediadiff-0.2.0-x86_64-pc-windows-msvc\mediadiff.exe` and verify the GPUI Kit dark `Sidebar`, scrollbars, keyboard shortcuts (`Up`/`Down`, `B`, `D`, `+`/`-`/`0`, `R`), mouse-wheel zoom and drag pan, **Check crop**, EXIF/ICC/XMP metadata tags, error banner, and **Settings** (**Clear cache**, language switch, GitHub links).
- [ ] **Open PR for `spike/ui-gpui` and publish `v0.2.0` (after user approval).** Push branch, verify green CI on `windows-2025`, merge into `main` via merge commit, dry-run `release.yml`, tag and push `v0.2.0`, verify `SHA256SUMS.txt` + `gh attestation verify`, and publish `v0.2.0` as `latest`.

## Post-`v0.2.0` backlog

- [ ] **Add 2x DPI UI screenshots.** Capture screenshots of the GPUI desktop interface under `docs/images/` and embed them in `README.md` and `README.pt-BR.md`.
- [ ] **Add `scripts/regression.ps1`.** Create a baseline regression script (`-Baseline v0.1.1`) comparing CLI scan outputs side by side across releases.
- [ ] **Implement automatic GitHub updates.** Wire **Check for updates** on the **Settings** page to query GitHub Releases, verify the release zip SHA-256 digest, and update in place without touching user sessions or caches.
- [ ] **GPU-native UV zoom/pan refinement (optional).** Replace CPU `ZoomState::slice_viewport` texture re-upload on pan/zoom frames with a GPU UV transform if higher-resolution previews need 120 FPS panning.
