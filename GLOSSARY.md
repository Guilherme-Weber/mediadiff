# Glossary

Domain terms used across `mediadiff` code, tests, ADRs, and documentation.

- **Exact copy (`Exact`)**: Two files with identical bytes (same `BLAKE3` content hash) after collapsing NTFS hard links.
- **Same pixels (`SamePixels`)**: Two files with different bytes whose decoded native RGBA pixels match bit for bit (same premultiplied `pixel_hash` after EXIF orientation) and whose green-blocking attributes match.
- **Re-encoded copy (`Reencoded`)**: Two files whose native pixels differ slightly due to lossy compression or resizing, yet pass layered Oklab verification (`cell_err <= 0.0206` and `cell_bias <= 0.00276`) with matching green-blocking attributes.
- **Green-blocking attribute**: An image property that forbids automatic `Green` grouping when two images disagree: animation frame count, `alpha_used`, bit depth above 8-bit, HDR or gain map, or non-sRGB color profile.
- **Green Group (`GreenGroup`)**: A deterministic, non-chaining star of confirmed duplicates anchored by its highest-quality member (`Reference`). Only Green Groups may enter bulk actions.
- **Yellow Alert (`YellowAlert`)**: A pair flagged for human inspection (`Edited`, `Similar`, rotated/mirrored, cropped, attribute-blocked, or non-chained green edge). Yellow Alerts never enter bulk actions on Green Groups.
- **Physical Copy (`Copy`)**: One underlying file on disk identified by `(volume_prefix, FileKey)`. Multiple NTFS hard links to the same inode count as one Physical Copy.
- **Survivor**: An untouched Physical Copy retained inside a Green Group. Every action plan and pre-flight TOCTOU check enforces that at least one Survivor remains intact per group.
- **Scan Cache (`Cache`)**: The resumable SQLite WAL database (`application_id = "mdif"`, default `%LOCALAPPDATA%\mediadiff\cache.sqlite`) storing file metadata, `BLAKE3` hashes, Stage 2 features, and Stage 3 embeddings (`ADR 0001`).
- **Review Session (`ReviewSession`)**: The SQLite WAL database (`application_id = "mdss"`) storing a completed scan's Green Groups, Yellow Alerts, per-file review decisions (`Keep` / `Discard` / `Undecided`), reviewed flags, and executed batch history.
- **Batch Manifest (`BatchManifest`)**: A durable JSON file written via `create_new` under `manifests/` recording every file moved or recycled in one action batch, validated and used by `mediadiff undo`.
- **Review Workspace (`ReviewWorkspace`)**: The UI-agnostic Rust state machine coordinating a Review Session, live survivor tracking, Folder A x Folder B previews, safe actions, and background preview loading behind thin UI adapters (Slint now, GPUI later).
- **Scan Job (`ScanJobConfig`)**: The single validated entry point shared by CLI and UI to check scan roots and output paths, run `engine::run`, checkpoint the Scan Cache, and optionally save a Review Session.
