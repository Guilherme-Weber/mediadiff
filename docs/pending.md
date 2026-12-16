# Pending items

Updated: 2026-12-16 (branch `chore/release-0.1.1`, PR #6 green on commit `ea2315f`, local `0.1.1` build verified by live UI smoke test).

## Before publishing `v0.1.1`

- [ ] **User visual review of the local `0.1.1` executable.** Open `D:\mediadiff-test\release-0.1.1\mediadiff-0.1.1-x86_64-pc-windows-msvc\mediadiff.exe` and verify the WinUI 3 dark sidebar layout, English default with active language button (`EN` / `PT-BR`), unified bottom status and progress bar, and the **Settings** tab (**Clear cache**, **Check for updates**, and GitHub links).
- [ ] **Fix minor documentation drift in `README.md` and `README.pt-BR.md`.** Update the automated test count from `129` to `132` (line 49) and update the license notice version from `0.1.0` to `0.1.1` (line 142).
- [ ] **Discard the unpublished `v0.1.0` draft and ship `v0.1.1`.** Delete only the unpublished `v0.1.0` GitHub release `Draft` (keeping the `v0.1.0` Git tag immutable because commit `3430d56` predates the `RefCell` fix). Merge PR #6 into `main` with a merge commit, run `gh workflow run release.yml` as a dry-run, tag and push `v0.1.1`, verify `SHA256SUMS.txt` and `gh attestation verify`, and publish `v0.1.1` as `latest`.
- [ ] **Refresh `CLAUDE.local.md` and Obsidian vault after `v0.1.1` ships.** Record the published `v0.1.1` release URL, final SHA-256 digest, and verified attestation status.

## Minor Methodology v3 alignment and post-`0.1.1` backlog

- [ ] **Audit `fuzz/Cargo.lock` in CI.** Unignore and commit `fuzz/Cargo.lock` (currently listed in `fuzz/.gitignore`) and add `cargo audit -f fuzz/Cargo.lock` to `.github/workflows/ci.yml`.
- [ ] **Add 2x DPI UI screenshots.** Capture screenshots of the desktop interface under `docs/images/` and embed them in `README.md` and `README.pt-BR.md` (either on `0.1.1` or after the GPUI migration).
- [ ] **Add `scripts/regression.ps1`.** Create a baseline regression script (`-Baseline v0.1.1`) once `v0.1.1` is published so future releases compare outputs side by side.
- [ ] **Implement automatic GitHub updates.** Wire the **Check for updates** button on the **Settings** page to check GitHub Releases, verify the release zip SHA-256 digest, and update in place without touching user sessions or caches.
- [ ] **Start the GPUI migration spike (`docs/gpui-migration-plan.md`).** Decide whether to start the entry spike now on `gpui-kit 0.13.0` (`2026-12-07`, outside the 7-day cooldown) or wait until `2026-12-21` when `gpui-kit 1.0.0` (`2026-12-14`) clears the 7-day cooldown. Install `longbridge/gpui-kit@gpui-kit` and `longbridge/gpui-kit@gpui-kit-design-guides` when starting this phase.
- [ ] **Wave 1 comparer metadata backlog (GPUI Phase C).** Surface EXIF `DateTimeOriginal` capture dates alongside filesystem `mtime`, display per-copy metadata presence indicators (EXIF, ICC, XMP), and flag pairs whose 512 px thumbnail `cell_err == 0.0000` while native pixels differ.
