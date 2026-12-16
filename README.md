# mediadiff

Precision-first duplicate image finder for Windows with GPU acceleration, layered Oklab pixel verification, saved review sessions, and reversible file actions.

**Status:** `v0.1.0` initial release (active development, Windows x64). License: [MIT](LICENSE) (desktop UI uses Slint 1.19.1 under `GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0`).

## Why mediadiff

Perceptual hash finders often group unrelated screenshots, cropped images, watermarked variants, or burst photos as duplicates. `mediadiff` separates confirmed duplicates (**Green**) from visual alerts (**Yellow**) and keeps yellow alerts out of bulk actions.

On a 9,315-pair labeled corpus (8,719 images, 7.12 GiB, Ryzen 7 5700X3D + RTX 5070 Ti):

| Metric | mediadiff 0.1.0 | Czkawka 12.0.2 (reference) |
| --- | ---: | ---: |
| False green (all pairs) | **0.021%** (`1 / 4,740`) | 24% to 56% |
| False green (`different` pairs) | **0.00%** (`0 / 599`) | 24% to 56% |
| Green recall (all / test) | **48.45%** / **46.96%** | N/A |
| Cold Stage 1 to 3 scan (8,719 images) | **25.8 s** (DirectML + CUDA kNN) | N/A |
| Warm Stage 1 to 3 scan (SQLite cache) | **1.2 s** (0 disk reads) | N/A |
| Stage 4 verification (67,306 candidates, 512 MiB) | **148.4 s** (1.01x thumb decode) | N/A |

On a 1.17M-image local HDD library (1.32M total files), Stage 1 hashed everything in 118 min and re-ran from cache in 126 s.

## Quick start

Double-click `mediadiff.exe` to open the desktop review UI, or run a read-only CLI scan first and save a review session:

```powershell
mediadiff scan "D:\Photos" --session "D:\mediadiff-work\session.sqlite"
```

Example CLI output:

```text
Files: 17448 in 411 folders (0 skipped folders, 0 empty, 0 links, 0 cloud placeholders)
Stage 3: embed=dml (0 new, 7258 from cache), knn=cuda (64085 SSCD + 47208 pHash8 -> 67306 candidates)
Stage 4: 67306 verified (3711 green [133 same-px, 3578 reenc], 63590 yellow [47709 edited, 15881 similar], 5 diff; 6919 thumbs, 1242 native-hash) -> 537 green groups (2257 extra, 1925.4 MiB), 61668 yellow alerts
Review session: D:\mediadiff-work\session.sqlite
```

Open that session in the desktop UI (pt-BR by default, or English with `--lang en`):

```powershell
mediadiff ui --session "D:\mediadiff-work\session.sqlite" --lang en
```

Restore any moved batch from its JSON manifest:

```powershell
mediadiff undo "D:\mediadiff-work\manifests\batch-....json" --session "D:\mediadiff-work\session.sqlite"
```

Export JSON or CSV reports without overwriting existing files:

```powershell
mediadiff scan "D:\Photos" --json "D:\mediadiff-work\report.json" --csv "D:\mediadiff-work\exact.csv"
mediadiff scan "D:\Photos" --exact-only
```

## How verification and safety work

1. **Exact bytes (`BLAKE3`)** collapse NTFS hard links by `(volume_serial, file_id)`.
2. **Same native pixels** hash premultiplied RGBA after EXIF orientation, gated by green-blocking attributes (animation frame count, alpha usage, bit depth above 8-bit, HDR or gain map, non-sRGB ICC or CICP profile).
3. **GPU candidate search** combines SSCD `disc_mixup` (`288x288` letterbox on DirectML, CUDA, or CPU), exact `f16` GPU top-k with `f32` CPU re-scoring and CSLS, and 8-orientation 256-bit `pHash`/`dHash`.
4. **Layered Oklab verification** decodes candidate JPEGs at full `8/8` scale (up to 64 MP), checks `+-1 px` micro-alignment over black and white alpha layers (`cell_err <= 0.0206`, `cell_bias <= 0.00276`), runs a dedicated native `< 64 px` branch, and supports on-demand 2D FFT/NCC crop registration.
5. **Non-chaining groups** order green groups as `Exact`, then `SamePixels`, then `Reencoded`, attaching re-encoded copies only directly to the highest-quality anchor.
6. **Reversible actions** never permanently delete files. Every batch enforces *"at least one physical copy survives"* per group, re-hashes both survivor and target with BLAKE3 right before acting, checks per-volume Recycle Bin quota (`FOFX_RECYCLEONDELETE`), moves without overwriting (`MoveFileW` and verified cross-volume `create_new` copy), and writes a durable JSON manifest validated on `mediadiff undo`.

## Comparer controls

- `Up` / `Down`: step through groups or alerts with list auto-scroll.
- **Click image** (in Blink mode) or `B`: swap A and B.
- **Mouse wheel** or `+` / `-` / `0`: synchronized zoom from 100% to 800%.
- **Click and drag**: synchronized pan across panes while zoomed.
- `D`: toggle high-contrast difference map.
- `R`: mark active group or alert as reviewed.

## SSCD ONNX model setup

`mediadiff` searches for `sscd_disc_mixup.onnx` in `--model`, `MEDIADIFF_SSCD_MODEL`, `<exe_dir>\models\sscd_disc_mixup.onnx`, `<exe_dir>\sscd_disc_mixup.onnx`, and `%LOCALAPPDATA%\mediadiff\models\sscd_disc_mixup.onnx`. Without a model file, `mediadiff` still finds exact bytes, same native pixels, and 8-orientation `pHash`/`dHash` candidates.

To export `sscd_disc_mixup.onnx` from Meta's official weights, run `scripts/export-models.py`.

## Building and packaging from source

Requires Rust `1.100.1` (pinned in `rust-toolchain.toml`) on Windows x64:

```powershell
cargo test --locked
cargo build --release --locked
.\scripts\package-release.ps1 -OutDir .\dist
```

Architecture notes and stage measurements live in `docs/`.

## License

MIT. See [LICENSE](LICENSE). Notice: `mediadiff` 0.1.0 ships with Slint 1.19.1 (`GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0`) for its desktop UI.
