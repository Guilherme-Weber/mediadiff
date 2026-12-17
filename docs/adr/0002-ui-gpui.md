# ADR 0002: migrate the desktop UI from Slint to GPUI Kit

Date: 2026-12-16. Status: accepted.

## Context

`mediadiff` `v0.1.1` ships a Windows 10/11 desktop interface built on Slint `1.19.1` (`ui/app.slint`
and `src/gui.rs`) over a UI-agnostic Rust domain core (`ReviewWorkspace`, `ScanJob`, `comparer`,
`session`, `actions`, `i18n`). Four structural limits of the Slint front end motivate evaluating a
GPU-native Rust UI built on `gpui-kit 1.0.0` (`gpui 0.3.0`, Direct3D 11 renderer):

1. **Row cloning on large review sessions.** Slint models (`VecModel<GroupRow>`, `VecModel<AlertRow>`)
   copy every row out of `ReviewWorkspace` into UI structs when a session opens, inflating memory
   and UI-thread work on sessions with tens of thousands of yellow alerts.
2. **CPU viewport slicing during zoom and pan.** Each pan or zoom frame slices a sub-image on the
   CPU (`ZoomState::slice_viewport`) and copies pixels into a new `SharedPixelBuffer`.
3. **Dual licensing and supply-chain noise.** Slint `1.19.1` carries `GPL-3.0-only OR
   LicenseRef-Slint-Royalty-free-2.0` and pulls 7 non-security `unmaintained` transitive advisories
   that must be ignored in `.cargo/audit.toml`.
4. **Re-entrancy footguns.** Bridging Slint callbacks to shared Rust state requires `Rc<RefCell<_>>`
   and an event-loop polling bridge (`upgrade_in_event_loop`), whereas GPUI owns view state inside
   typed `Entity<T>` handles with native `cx.spawn` and `cx.notify()`.

Candidate: `gpui-kit 1.0.0` (Apache-2.0, `default-features = false`, features
`["gpui-pre", "component", "assets"]`), providing `gpui 0.3.0`, `gpui-component 1.0.0`,
`gpui_renderer_d3d11 0.3.0`, `gpui_platform_windows 0.3.0`, and `gpui-kit-assets 1.0.0`.
The 7-day cooldown in `.cargo/config.toml` was explicitly waived by the user for `gpui-kit 1.0.0`
(published `2026-12-14`) on the spike branch.

## Measurement

`examples/gpui_spike.rs` (feature `ui-gpui`) and the released Slint `v0.1.1` binary were each
measured 3 times on an idle Windows 11 x64 machine (Ryzen 7 5700X3D, RTX 5070 Ti, 32 GB RAM, SSD
`D:`) opening the same two real SQLite sessions: the full 9,315-pair corpus session
(`537` green groups, `61,668` yellow alerts, `41.66 MiB`) and a smaller session (`169` green
groups, `2,186` yellow alerts). Both builds use `--release` (`lto = true`, `codegen-units = 1`,
dynamic MSVC CRT `/MD`) alongside `ort 2.0.0-rc.15`.

| Metric | Slint `1.19.1` (`v0.1.1`) | GPUI Kit `1.0.0` (`gpui_spike`) | Change |
| --- | ---: | ---: | ---: |
| Release binary size | `44.42 MiB` | `21.72 MiB` | `-51.1%` |
| Peak Working Set (`61,668` alerts, median of 3) | `174.2 MiB` (`174.1–174.9`) | `122.8 MiB` (`122.6–122.8`) | `-29.5%` |
| Peak Private Bytes (`61,668` alerts, median of 3) | `263.6 MiB` (`262.9–265.5`) | `188.6 MiB` (`188.4–188.9`) | `-28.5%` |
| Peak Working Set (`2,186` alerts, median of 3) | `187.2 MiB` | `76.1 MiB` (`76.1–87.2`) | `-59.3%` |
| Peak Private Bytes (`2,186` alerts, median of 3) | `270.2 MiB` | `141.5 MiB` (`141.4–146.7`) | `-47.6%` |
| Window open latency (median of 3) | — | `405 ms` (`399–418 ms`) | — |
| Full `61,668`-alert SQLite load (median of 3) | — | `158 ms` (`156–160 ms`) | Zero row cloning (`uniform_list`) |
| `cargo audit` advisories (CVEs / `unmaintained`) | `0` CVEs / `7` `unmaintained` | `0` CVEs / `1` `unmaintained` (`paste`) | `-6` ignored warnings after Slint removal |
| UI crate license | `GPL-3.0-only` / `Royalty-free-2.0` | `Apache-2.0` | Permissive MIT/Apache-2.0 stack |

Link compatibility under Rust `1.100.1` and MSVC `/MD` with `ort 2.0.0-rc.15` succeeded cleanly
(`305.6 s` release LTO while both front ends coexist in the spike; expected to drop once Slint is
gated off).

## Decision

**Adopt `gpui-kit 1.0.0` as the next desktop UI backend**, migrating incrementally behind Cargo
feature flags (`ui-slint` default during Phases A–C; `ui-gpui` optional, then default in Phase D
when Slint is removed for `v0.2.0`):

- Keep all domain logic, safety invariants, SQLite session persistence, and Oklab verification
  untouched inside UI-agnostic modules (`workspace`, `engine`, `verify`, `groups`, `actions`,
  `recycle`, `session`, `comparer`, `i18n`).
- Follow the `gpui-kit` Coding Guides and Design Guides: single `gpui-kit` dependency, `Root` via
  `gpui_kit::open_window`, semantic `cx.theme()` tokens (no hardcoded hex literals in UI widgets),
  domain-derived `ElementId` values, and `uniform_list` reading directly from `ReviewWorkspace`.
- Preserve the Windows 11 desktop layout shipped in `v0.1.1`: collapsible left `Sidebar` (main
  review views on top; History / Undo and Settings in the footer), English default with active
  language button (`EN` / `PT-BR`), unified bottom status and progress footer, and SQLite cache
  clearing in Settings.

## Consequences

- `Cargo.toml` splits UI backends into `ui-slint` (default until Phase D) and `ui-gpui`, gating
  `slint`, `slint-build`, `build.rs`, and `src/gui.rs` behind `ui-slint` so pure GPUI builds
  (`--no-default-features --features ui-gpui`) compile without Slint.
- `.cargo/audit.toml` temporarily adds `RUSTSEC-2024-0436` (`paste 1.0.15`, compile-time proc-macro
  used by `gpui-component 1.0.0`, zero CVEs or unsoundness). Once Slint is removed in Phase D, the
  7 Slint ignores drop out, reducing total `.cargo/audit.toml` ignores from 7 to 1.
- The `gpui_spike` example stays available on the spike branch until Phase A–B replaces it with
  `src/gpui_ui/`.

## Reopen when

- `gpui-kit` or `gpui` breaks Windows Direct3D 11 rendering or MSVC `/MD` linking on a future
  toolchain upgrade without a timely upstream fix, or
- an unmitigated security vulnerability (`RUSTSEC` CVE or unsoundness) appears in the `gpui-kit`
  dependency tree.

## Erratum (2026-12-16)

- **Full binary size measurement (`v0.2.0` vs `gpui_spike`):** The `21.72 MiB` figure in the table above measured `examples/gpui_spike.rs` (UI + session only, without linking the full `ort` inference stack). The full `v0.2.0` release binary (`mediadiff.exe`, `--release`, full LTO, `8m 12s`) is **`48.12 MiB`** (vs `44.42 MiB` in `v0.1.1`, portable ZIP `85.43 MiB`). Live memory on the `61,668`-alert corpus session remains substantially lower than Slint: `133.2 MiB` Working Set (`-23.5%` vs `174.2 MiB`) and `200.8 MiB` Private Bytes (`-23.8%` vs `263.6 MiB`).
- **Audit ignore count after Slint removal:** Removing Slint eliminated 7 Slint ignores, while `gpui-kit 1.0.0` retains **5** non-security `unmaintained` advisories in root `Cargo.lock` (`RUSTSEC-2024-0436` `paste 1.0.15`, `RUSTSEC-2026-0192` `ttf-parser 0.25.1`, and Linux-only `RUSTSEC-2026-0370`/`0371`/`0372` `zvariant`/`zbus_names`/`zvariant_derive`; `0` CVEs, `0` unsoundness). Gating GPUI behind `default = ["ui"]` drops all 5 from `fuzz/Cargo.lock` and keeps Miri independent of GPUI.
- **Zoom/pan path in `v0.2.0`:** Zoom and pan currently re-slice the cached 512 px preview via `ZoomState::slice_viewport` before uploading a GPUI `RenderImage`; GPU-native UV crop remains an optional post-`v0.2.0` refinement if higher-resolution previews need it.
