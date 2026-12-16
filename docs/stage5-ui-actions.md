# Stage 5: safe action executor, saved review sessions, and Slint desktop UI

Date: 2026-12-15. Implemented across `src/recycle.rs`, `src/actions.rs`, `src/session.rs`,
`src/i18n.rs`, `src/comparer.rs`, `src/gui.rs`, `ui/app.slint`, `build.rs`, and integrated into
`src/lib.rs`, `src/main.rs`, `Cargo.toml`, and `.cargo/audit.toml`.

## Architecture & decoupling

All domain, safety, persistence, image comparison, and localization logic lives in UI-agnostic Rust
modules so the Slint 1.19.1 front end (`ui/app.slint` + `src/gui.rs`) remains a thin proof-of-concept
adapter that can later be migrated to another desktop toolkit (e.g. GPUI) without touching core logic:

- **Windows Recycle Bin & atomic move (`src/recycle.rs`)**:
  - Isolated `unsafe` FFI module (`GetDriveTypeW`, `SHQueryRecycleBinW`,
    `GetVolumeNameForVolumeMountPointW`, `RegGetValueW`, `GetDiskFreeSpaceExW`, COM `IFileOperation`
    with `FOFX_RECYCLEONDELETE`, and `MoveFileW`).
  - Refuses Recycle Bin on network shares, non-fixed drives, or volumes with `NukeOnDelete` enabled.
  - Uses `FOFX_RECYCLEONDELETE` so Windows never silently falls back to permanent deletion.
  - `move_no_overwrite` wraps `MoveFileW` and explicitly distinguishes `Moved`, `AlreadyExists`, and
    `CrossDevice`.
- **Safe action executor (`src/actions.rs`)**:
  - **Green-only by type**: `plan_actions` accepts only `&[GreenGroup]`; yellow alerts can never
    enter bulk action batches.
  - **One physical copy survives**: `plan_actions` refuses any selection that leaves zero surviving
    physical copies in any group (`ActionError::NoSurvivor`) and refuses move destinations inside
    scanned roots (`ActionError::DestInsideRoot`).
  - **Pre-flight Recycle Bin quota check**: sums total batch bytes per volume (accounting each
    hard-link path) against the volume's available Recycle Bin quota before touching disk.
  - **Pre-flight TOCTOU re-hash**: right before acting on each file, re-reads and checks BLAKE3 of
    both at least one surviving physical copy in the group AND the target file; aborts if either
    changed or vanished.
  - **Move without overwrite + Undo**: preserves relative subtree under the scanned root, resolves
    collisions with ` (N)` suffixes, moves atomically on the same volume, and across volumes copies
    into `create_new` -> `sync_all` -> BLAKE3 re-read verification before removing the source.
  - **Durable per-batch JSON manifest**: unique monotonic `batch_id` (`batch-<unix>-<pid>-<seq>`),
    written via `create_new`, enabling `undo_manifest` (`mediadiff undo <manifest.json>`) to restore
    moved files back to their original paths without ever overwriting newly created files.
- **Saved review sessions & Folder A x Folder B (`src/session.rs`)**:
  - SQLite WAL database (`PRAGMA application_id = "mdss"`, schema v1) persisting `green_groups`,
    `yellow_alerts`, per-file `Decision` (`Keep` / `Discard` / `Undecided`), `reviewed` flags,
    on-demand crop matches, and applied/undone batch history across multi-day review sessions.
  - `auto_select` (`KeepBestQuality` / `PreferFolder`), `folder_pair_summaries`, and
    `preview_folder_rule` with explicit `QualityDowngrade` detection (`lower_resolution`,
    `lossy_vs_lossless`, `lost_alpha`, `lost_high_bit_depth`, `lost_hdr`, `lost_frames`,
    `smaller_file`).
- **UI-agnostic comparer & i18n (`src/comparer.rs`, `src/i18n.rs`)**:
  - `ImageLru`: byte-bounded preview LRU cache (128 MiB default, 128 MiB single-file read cap).
  - `diff_heatmap`: high-contrast non-green-to-red ramp (`#1E1B4B` -> `#38BDF8` -> `#F59E0B` ->
    magenta) highlighting subtle RGB and alpha edits.
  - `ZoomState` (synchronized `1x–8x` viewport slicing) and `draw_crop_box`.
  - Complete runtime-switchable **pt-BR** (default) and **English** label catalog.
- **Slint 1.19.1 UI & CLI (`ui/app.slint`, `src/gui.rs`, `src/main.rs`)**:
  - Virtualized `ListView` tabs for Green Duplicates, Yellow Alerts (with explicit isolation banner),
    Folder A x Folder B (requiring separate confirmation when any `QualityDowngrade` is present),
    and History / Undo.
  - Side-by-side, blink (A/B), and diff-map modes, synchronized zoom, lazy on-demand FFT/NCC crop
    check, keyboard shortcuts (`↑/↓`, `B`, `D`, `+/−/0`, `R`), and background scan thread with
    cancellation.
  - CLI subcommands: `mediadiff scan <folder>... --session <file>`, `mediadiff ui [--session <file>]
    [--lang pt-BR|en]`, and `mediadiff undo <manifest.json> [--session <file>]`.

## Supply-chain & audit notes

- Added `slint = "1.19.1"` (`backend-winit`, `renderer-femtovg`, `renderer-software`, `compat-1-2`),
  `slint-build = "1.19.1"`, and `rfd = "0.18.0"` (all resolved cleanly with `global-min-publish-age = 7d`).
- `cargo audit` (622 dependencies) reported **0 security vulnerabilities** and 7 transitive
  `unmaintained` warnings from `slint 1.19.1` (no upstream fix available yet), documented under
  `[advisories] ignore` in `.cargo/audit.toml`.

## Post-review technical audit fixes

Before finalizing Stage 5, a full code review caught and fixed 7 root-cause issues:
1. Added explicit `select-tab(int)` callback in `ui/app.slint` + `src/gui.rs` so switching between
   Green/Yellow/Folders/History always refreshes the comparer and clears stale crop/zoom state.
2. Tracked `disposed_keys` (hydrated from non-undone manifests and updated on apply/undo) and passed
   `live_green_groups()` to `plan_actions` so already-disposed files are never counted as survivors
   in subsequent batches and reappear cleanly after Undo.
3. Added monotonic `BATCH_SEQ` to `batch_id` and accounted hard-link multiplicity in
   `check_recycle_bin_quotas` (`src/actions.rs`).
4. Replaced the racy `ui.get_scanning()` reload poll with an explicit `Arc<Mutex<Option<Result<...>>>>`
   completion slot so cancelled or failed scans never reload an older session from disk.
5. Cleared `left_image` / `right_image` / `diff_image` whenever preview loading fails (never leaving
   stale images from a previous group on screen) and capped single-file preview reads at 128 MiB
   (`MAX_PREVIEW_FILE_BYTES`).
6. Cleared stale `decisions` inside `ReviewSession::save_scan` so shifted group IDs cannot leave
   orphaned discard rows.
7. Localized dynamic UI status/summary/progress strings in `src/gui.rs` for both `pt-BR` and `en`.

## Post-Stage 6 UI & safety updates (`0.1.0`)

- **Default UI launch & console detach (`src/main.rs`, `src/win.rs`)**: running `mediadiff.exe`
  with no arguments launches the desktop UI directly and detaches an Explorer-owned console via
  `GetConsoleProcessList` + `FreeConsole`.
- **Non-blocking background preview worker (`src/decode.rs`, `src/comparer.rs`, `src/gui.rs`)**:
  added lightweight `decode::decode_preview` (skips hashes, decodes frame 0 only), persistent
  background worker with generation cancellation (`req_id`) and neighbor prefetch, background
  `diff_heatmap` + `mtime` resolution, and file/session/preview progress bars (`ui/app.slint`).
- **Comparer & manifest hardening (`src/actions.rs`, `src/groups.rs`, `ui/app.slint`)**: click to
  swap A/B in Blink mode, mouse wheel zoom, synchronized drag pan, fixed 50/50 split divider,
  arrow-key list auto-scroll (`content-y`), `Exact -> SamePixels -> Reencoded` sorting, oldest-date
  marker & exact byte display on ties, and `undo_manifest` path-traversal/bounds validation.

## Verification

- `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`,
  `cargo clippy --all-targets --locked --features spikes -- -D warnings`, and `cargo audit` (622
  dependencies) all pass with zero warnings.
- `cargo test --locked`: **115** unit and `proptest` tests + doctests pass (including `proptest`
  verifying the "one physical copy survives" invariant across random discard masks, TOCTOU survivor
  corruption abort, Recycle Bin quota/UNC rejection, collision suffixing + Undo non-overwrite,
  Folder A x B quality downgrade detection, LRU eviction, diff heatmap, and i18n).
