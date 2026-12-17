# GPUI Migration Plan (Completed in v0.2.0)

Status: completed on 2026-12-16 (recorded in [ADR 0002](adr/0002-ui-gpui.md)). All domain logic
remained untouched in UI-agnostic Rust modules (`workspace`, `engine`, `verify`, `groups`,
`actions`, `recycle`, `session`, `comparer`, `header`, `i18n`), while Slint (`src/gui.rs`,
`ui/app.slint`, `build.rs`, `slint`, `slint-build`) was replaced by `src/gpui_ui/` on
`gpui-kit 1.0.0`.

## 1. Go / No-Go Spike (Entry Gate)

Before removing Slint, validate on an isolated feature flag (`--features ui-gpui`):

1. **Crate versions and 7-day cooldown**: confirm `gpui` and `gpui-kit` resolve cleanly under
   `global-min-publish-age = "7 days"` in `.cargo/config.toml`.
2. **MSVC `/MD` and toolchain compatibility**: verify `gpui` + `gpui-kit` + `ort 2.0.0-rc.15` link
   cleanly on Windows x64 under `/MD` with Rust `1.100.1` (or document an explicit MSRV bump in
   `rust-toolchain.toml` and `Cargo.toml`).
3. **Supply-chain audit (`cargo audit`)**: verify zero CVEs and check whether transitive
   `unmaintained` warnings drop below the 7 Slint advisories currently ignored in
   `.cargo/audit.toml`.
4. **Measured ADR (`docs/adr/0002-ui-gpui.md`)**: record clean release build time, idle RAM/VRAM
   on the 61,668-alert corpus session, frame time during zoom/pan, and binary size.
5. **Agent skills**: install `longbridge/gpui-kit@gpui-kit` and
   `longbridge/gpui-kit@gpui-kit-design-guides` when opening this phase.

## 2. Architecture Mapping

| Current (`v0.1.0` Slint) | Target (`v0.2.0` GPUI) | Reuse |
| --- | --- | --- |
| `src/workspace.rs` (`ReviewWorkspace`, `load_session_snapshot`, `spawn_preview_worker`, `flatten_group_copies`) | Held directly inside `Entity<WorkspaceView>` | 100% reused |
| `src/engine.rs` (`ScanJobConfig`, `validate_scan_job`, `run_scan_job`) | Invoked from GPUI background task | 100% reused |
| `src/comparer.rs`, `src/i18n.rs`, `src/actions.rs`, `src/session.rs`, `src/recycle.rs` | Unchanged | 100% reused |
| `src/gui.rs` + `ui/app.slint` + `build.rs` | `src/gpui_ui/` (`mod.rs`, `theme.rs`, `lists.rs`, `comparer.rs`, `settings.rs`) | Replaced |
| `VecModel<GroupRow>` / `VecModel<AlertRow>` clones | `uniform_list` reading directly from `ws.green_groups` and `ws.yellow_alerts` | Lower RAM, instant session open |
| CPU `ZoomState::slice_viewport` + `SharedPixelBuffer` per pan frame | GPUI `RenderImage` (re-sliced via `ZoomState::slice_viewport`; GPU UV transform deferred post-`v0.2.0`) | GPU texture presentation, lower RAM |
| `upgrade_in_event_loop` + `on_poll_async_results` | `cx.spawn` + async channel calling `cx.notify()` | Zero polling bridge |

## 3. Execution Phases

### Phase A: Dual-backend scaffold

- Gate `src/gui.rs` behind `feature = "ui-slint"` (default) and add `src/gpui_ui/` behind
  `feature = "ui-gpui"`, both delegating to `ReviewWorkspace`.
- Define the dark palette (`#0F1020`, `#14152B`, `#1E1B4B`, `#38BDF8`, `#F59E0B`) in
  `src/gpui_ui/theme.rs` using `gpui-kit` theme tokens.

### Phase B: Virtualized lists, keyboard navigation, and progress bars

- Implement the top toolbar, file/session progress bar, tabs (Green Duplicates, Yellow Alerts,
  Folder A x Folder B, History / Undo), and `uniform_list` views with native `scroll_to_item` and
  GPUI keybindings (`Up`/`Down`, `B`, `D`, `+`/`-`/`0`, `R`).
- Preserve default double-click UI launch and `detach_owned_console()` (`src/win.rs`).

### Phase C: GPU comparer and Wave 1 user-feedback backlog

- Render `RenderImage` panes with strict 50/50 split in side-by-side mode, click-to-swap A/B in
  Blink mode, cursor-centered mouse wheel zoom, synchronized drag pan, and background diff heatmap.
- Deliver the deferred Wave 1 metadata improvements in `src/header.rs` / `src/workspace.rs`:
  - EXIF original capture date (`DateTimeOriginal`) alongside filesystem `mtime`.
  - Metadata presence indicators (EXIF, ICC, XMP) per copy to aid tie-breaking.
  - Native-resolution-only difference indicator when 512 px thumbnail `cell_err == 0.0000` while
    native pixels differ.

### Phase D: Verification, Slint removal, and v0.2.0 release

- Add GPUI headless UI tests exercising navigation, survivor guards, downgrade confirmation, and
  batch undo.
- Remove `slint`, `slint-build`, `build.rs`, `ui/app.slint`, and Slint's 7 transitive entries in
  `.cargo/audit.toml` (replaced by GPUI's 5 non-security `unmaintained` ignores in root `Cargo.lock`
  and 0 in `fuzz/Cargo.lock` via default `ui` feature gate).
- Update `README.md` (pure permissive MIT/Apache-2.0 stack without Slint's GPL-3.0 / Royalty-free
  dual license), `CHANGELOG.md`, and `scripts/package-release.ps1` for `v0.2.0`.
