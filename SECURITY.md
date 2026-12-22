# Security policy

`mediadiff` scans local image libraries on Windows and performs reversible file actions (sending to the Windows Recycle Bin or moving to another folder). Flaws that cause permanent data loss, overwrite existing files, bypass the survivor invariant, traverse paths outside manifest bounds, or trigger memory corruption in untrusted image parsers are handled first.

## Supported versions

Only the latest release receives security and correctness fixes.

## Reporting a vulnerability

Do not open a public issue. Use GitHub private vulnerability reporting in the repository's **Security** tab (**Report a vulnerability**). Include the `mediadiff --version` output, Windows version, steps to reproduce, and observed impact.

Receipt is confirmed within 7 days. Fixes ship in a new release version once validated.

## Trust model and scope

- **In scope:** `mediadiff.exe`, all parsers and verification modules under `src/` (`format`, `header`, `decode`, `verify`, `win`, `wic`, `actions`, `cache`, `session`, `workspace`, `gpui_ui`), the action executor and manifest undo checks (`src/actions.rs`, `src/recycle.rs`), and the scripts in `scripts/`.
- **Data-loss invariants:**
  - `std::fs::remove_file`, `remove_dir`, `remove_dir_all`, `rename`, `File::create`, and `fs::write` are disallowed by `clippy.toml` except inside audited, `#[expect]`-annotated sites in `src/actions.rs`.
  - Bulk actions accept only `GreenGroup` items; `YellowAlert` items never enter bulk batches.
  - Every group retains at least one surviving physical copy, verified by `BLAKE3` re-hash immediately before acting (TOCTOU guard).
  - Recycle Bin actions verify per-volume quota and `NukeOnDelete`, and use `FOFX_RECYCLEONDELETE` so Windows never falls back silently to permanent deletion.
  - `mediadiff undo` refuses relative paths, `..` traversal components, `dst` outside `dest_root`, and `src` outside `manifest.roots`, and never overwrites an existing destination file.
- **Network:** `mediadiff` makes no network connection while scanning, reviewing, or acting on files, and sends no telemetry. It connects only on request: the update check and install (GitHub), the VLM Quick Setup download (GitHub and Hugging Face), and the VLM server you configure (local network only unless you allow remote hosts).
- **Out of scope:** internal bugs inside Windows WIC codecs or ONNX Runtime GPU drivers beyond `mediadiff`'s bounds checks and `catch_unwind` isolation.
