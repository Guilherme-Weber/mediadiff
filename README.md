# mediadiff

Precision-first duplicate image finder for Windows with GPU acceleration, layered Oklab pixel verification, deterministic non-chaining groups, saved review sessions, and safe reversible actions.

## Why mediadiff

Hash-only duplicate finders collapse unrelated screenshots, text edits, crops, watermarks, or burst shots into false duplicate groups. `mediadiff` separates confirmed duplicates (**Green**) from visual alerts (**Yellow**) using a multi-stage verification pipeline:

1. **Exact bytes** (`BLAKE3`) after collapsing NTFS hard links by `(volume_serial, file_id)`.
2. **Same native pixels** (premultiplied RGBA `BLAKE3` after EXIF orientation) gated by green-blocking attributes (animation/frame count, alpha usage, >8-bit depth, HDR/gain map, non-sRGB color profile).
3. **GPU candidate search**: SSCD `disc_mixup` (`288x288` letterbox, DirectML/CUDA/CPU) + exact `f16` GPU top-k (CUDA / 2-stage blocked DirectML / Rayon CPU `f32`) with exact `f32` CPU re-scoring, CSLS de-hubbing, and 8-orientation 256-bit `pHash`/`dHash`.
4. **Layered Oklab verification**: full-resolution `8/8` JPEG decode (up to 64 MP), `±1 px` micro-alignment, dual black/white alpha compositing, worst-cell error (`<= 0.0206`) & signed bias (`<= 0.00276`), dedicated native `< 64 px` pixel branch, and optional pure-Rust 2D FFT/NCC crop registration.
5. **Deterministic non-chaining groups**: exact and same-pixel copies form equivalence classes; re-encoded links attach only directly to the highest-quality anchor (`Exact -> SamePixels -> Reencoded`), never chaining transitively. Yellow alerts stay strictly isolated from bulk green actions.
6. **Safe actions & Undo**: never permanently deletes files. Every action enforces *"at least one physical copy survives"* per group, re-hashes both survivor and target with BLAKE3 right before acting (TOCTOU guard), checks per-volume Recycle Bin quota (`FOFX_RECYCLEONDELETE`), moves without overwriting (`MoveFileW` + verified cross-volume copy), and writes a durable JSON manifest per batch for `mediadiff undo`.

## Measured accuracy & performance

Evaluated on a 9,315-pair labeled corpus (8,719 images, 7.12 GiB; Ryzen 7 5700X3D, RTX 5070 Ti):

| Metric | mediadiff 0.1.0 | Czkawka 12.0.2 (reference) |
| --- | ---: | ---: |
| False green (all pairs) | **0.021%** (`1 / 4,740`) | 24% – 56% |
| False green (`different` pairs) | **0.00%** (`0 / 599`) | 24% – 56% |
| Green recall (all / test) | **48.45%** / **46.96%** | — |
| Cold Stage 1–3 scan (8,719 images) | **25.8 s** (DirectML + CUDA kNN) | — |
| Warm Stage 1–3 scan (SQLite cache) | **1.2 s** (0 disk reads) | — |
| Stage 4 verification (67,306 candidates, 512 MiB) | **148.4 s** (1.01x thumb decode) | — |

On a 1.17M-image local HDD library (1.32M total files), Stage 1 enumerated and hashed everything in 118 min (warm cache rerun in 126 s).

## Usage

### CLI scan (read-only)

```powershell
# Full scan saving a SQLite review session for the desktop UI
mediadiff scan "D:\Photos" --session "D:\mediadiff-work\session.sqlite"

# Export JSON and CSV reports (never overwrites existing files)
mediadiff scan "D:\Photos" --json "D:\mediadiff-work\report.json" --csv "D:\mediadiff-work\exact.csv"

# Exact duplicates only (Stage 1)
mediadiff scan "D:\Photos" --exact-only
```

### Desktop review UI (pt-BR default + English)

```powershell
# Double-click mediadiff.exe (or run with no arguments) to launch the UI directly,
# or open an existing review session:
mediadiff
mediadiff ui --session "D:\mediadiff-work\session.sqlite"
mediadiff ui --session "D:\mediadiff-work\session.sqlite" --lang en
```

**Keyboard & mouse shortcuts in the comparer:**
- `↑` / `↓`: step through groups or alerts (auto-scrolls list)
- **Click image** (in Blink mode) or `B`: swap A ⇄ B
- **Mouse wheel** or `+` / `-` / `0`: synchronized zoom (`100%`–`800%`)
- **Click & drag**: synchronized pan across panes when zoomed
- `D`: toggle high-contrast difference map
- `R`: mark active group or alert as reviewed

### Undo a moved batch

```powershell
mediadiff undo "D:\mediadiff-work\manifests\batch-....json" --session "D:\mediadiff-work\session.sqlite"
```

## SSCD ONNX model setup

`mediadiff` auto-discovers `sscd_disc_mixup.onnx` from `--model`, `MEDIADIFF_SSCD_MODEL`, `<exe_dir>\models\sscd_disc_mixup.onnx`, `<exe_dir>\sscd_disc_mixup.onnx`, or `%LOCALAPPDATA%\mediadiff\models\sscd_disc_mixup.onnx`. Without a model file, `mediadiff` still runs using exact bytes, same native pixels, and 8-orientation 256-bit `pHash`/`dHash`.

To export `sscd_disc_mixup.onnx` from Meta's official weights, see `scripts/export-models.py`.

## Building & packaging from source

Requires Rust `1.100.1` (pinned in `rust-toolchain.toml`) on Windows x64:

```powershell
cargo test --locked
cargo build --release --locked
.\scripts\package-release.ps1 -OutDir .\dist
```

## License

MIT — see [LICENSE](LICENSE). Notice: `mediadiff` 0.1.0 uses Slint 1.19.1 (`GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0`) for its initial desktop UI.
