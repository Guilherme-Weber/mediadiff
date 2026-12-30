# User guide

This guide covers the desktop interface, CLI commands, safe file actions, and optional GPU model setup for `mediadiff` on Windows 10 and 11 x64.

## Launching mediadiff

- **Desktop UI:** double-click `mediadiff.exe`, or run `mediadiff` with no arguments. Running from Windows Explorer detaches the console window automatically.
- **Open a saved session:** `mediadiff ui [--session "D:\work\session.sqlite"] [--cache <file>] [--model <file>] [--lang en|pt-BR]`.
- **Switch language:** open the **Settings** tab in the left sidebar footer to switch between English (`EN`) and Brazilian Portuguese (`PT-BR`).
- **Clear cache, updates, and program info:** open **Settings** in the bottom-left navigation pane to inspect cache size and row counts, clear and vacuum the SQLite scan cache (`Clear cache`), check for and install verified GitHub Release updates (`Check for updates` / `Download & install`), configure optional local VLM review, or open the GitHub repository and Releases page.

## The review queues

Each sidebar tab is one queue, with its count. The command line and the reports call **Identical** *Green* and the other queues *Yellow*.

- **Identical:** confirmed duplicates eligible for bulk actions, sorted by certainty first (`Exact`, then `Same pixels`, then `Re-encoded`) and then by reclaimable space:
  - **Exact:** byte-for-byte identical files (`BLAKE3` match) in different paths.
  - **Same pixels:** different file bytes, identical decoded native RGBA pixels after EXIF orientation, and matching green-blocking attributes (for example, PNG vs BMP or metadata-stripped JPEG).
  - **Re-encoded:** visually identical images that pass Oklab micro-aligned verification (`cell_err <= 0.0206`, `cell_bias <= 0.00276`, worst pixel below `0.16`) with matching attributes. A small strong change, such as another expression on the same drawing, sends the pair to **Variant**.
- **Near-identical:** no visible difference or almost none, but not proven enough for **Identical**, or blocked by an attribute (different frame count, alpha, bit depth above 8-bit, HDR, or non-sRGB color profile).
- **Variant:** the same picture edited: cropped, rotated, mirrored, recolored, watermarked, or with a local change.
- **Similar:** related images, such as a burst, another pose, or the same scene.
- **Ignored by AI:** pairs the optional AI review found unrelated. The tab shows up only when there are any. Nothing in it was deleted; open it to check the AI.

In **Near-identical**, **Variant**, and **Similar**, a group is one image and the images paired with it directly, so the same image can be in more than one group. In a large set of near-equal images, such as animation frames, the scan keeps the groups and the closest match of every image, and only counts the other pairs ([ADR 0008](adr/0008-yellow-review-sets.md)).

Files marked in one queue are disposed of only from a queue that shows them as marked. Nothing outside **Identical** enters its bulk actions.

## Reviewing and comparing images

In every queue:

- **Navigate:** click a row or press `Up` / `Down` (the list scrolls automatically). Previews decode asynchronously on a background thread with a slim progress bar so the window never freezes.
- **Side by side:** strict 50/50 split comparing the group reference (left) against the selected copy (right).
- **Blink (A/B):** click directly on the image (or press `B`) to alternate between `[A]` and `[B]`.
- **Diff map:** press `D` to view a high-contrast difference map (`#1E1B4B` dark indigo = identical, cyan -> amber -> magenta = stronger local difference).
- **Zoom and pan:** use the mouse wheel or `+` / `-` / `0` (`100%` to `800%`). Click and drag to pan both panes together while zoomed.
- **Decision helpers:** each copy displays format, dimensions, size (plus exact byte count when rounded sizes tie), filesystem modification date (`★ oldest` on the earliest file), EXIF `DateTimeOriginal` capture date when present, metadata presence indicators (`[EXIF·ICC·XMP]`), and a `native-only diff` note when a `Re-encoded` copy has `cell_err == 0.0000` at 512 px while native pixels differ.
- **Crop check (every queue but Identical):** click **Check crop** to run 2D FFT/NCC crop registration on demand and draw a cyan bounding box around the matched region on the larger image.
- **Mark reviewed:** press `R` or click **Reviewed** to track progress across multi-day review sessions.

## Bulk selection and Folder A x Folder B

- **Auto: keep best:** keeps the highest-quality live copy in every group of the open queue and marks the remaining live copies for disposal.
- **Folder A x Folder B tab:** lists folder pairs that share identical images. Pick a direction (**Keep Folder A, discard B** or **Keep Folder B, discard A**) to preview affected groups and reclaimable bytes. If any group would keep a lower-quality copy (lower resolution, lossy over lossless, lost alpha, lost high bit depth, lost HDR, fewer frames, or smaller file in the same format), **Apply selection** stays locked until you click **Confirm downgrade**.

## Safe execution and Undo

- **Send to Recycle Bin:** checks per-volume Recycle Bin support, `NukeOnDelete`, and free quota before touching disk, then uses `IFileOperation` with `FOFX_RECYCLEONDELETE` (refusing permanent deletion fallback). Network shares and full Recycle Bins are blocked before any file moves.
- **Move to folder:** moves discarded files into a folder outside the scanned roots while preserving relative subfolders, appending ` (1)`, ` (2)` on name collision (never overwriting), and verifying `BLAKE3` after cross-volume copies.
- **Survivor invariant:** `mediadiff` refuses to discard the last surviving physical copy of any group, both in the UI and in `actions::plan_actions`, and re-hashes a surviving copy and the target right before acting.
- **History / Undo:** every applied batch writes a JSON manifest under `manifests\batch-*.json` next to the session file. Restore a moved batch from the **History / Undo** tab or via CLI:

```powershell
mediadiff undo "D:\work\manifests\batch-....json" --session "D:\work\session.sqlite"
```

## CLI reference

```powershell
mediadiff scan <folder>... [options]
mediadiff update [--check]
```

| Option | Default | Effect |
| --- | --- | --- |
| `--exclude <folder>` | none | Skip a subfolder (repeatable). |
| `--cache <file>` | `%LOCALAPPDATA%\mediadiff\cache.sqlite` | Scan cache path (must lie outside scanned folders). |
| `--session <file>` | none | Save Green Groups and Yellow Alerts to a SQLite review session. |
| `--json <file>` | none | Write full JSON report (never overwrites an existing file). |
| `--csv <file>` | none | Write CSV of exact groups (never overwrites an existing file). |
| `--threads <n>` | `8` | Parallel file readers (`>= 1`). |
| `--decode-threads <n>` | auto (up to 16) | Parallel image decoders. |
| `--exact-only` | off | Run Stage 1 exact-byte grouping only. |
| `--no-embed` | off | Stop after Stage 2 decoding and perceptual hashes. |
| `--no-verify` | off | Stop after Stage 3 candidate search. |
| `--crop-mode <off\|auto\|always>` | `off` | Batch FFT/NCC crop registration during Stage 4. |
| `--thumb-cache-mib <n>` | `2048` | RAM budget for Stage 4 thumbnails and what is computed from them (`>= 1`). |
| `--all-alerts` | off | Keep every Yellow pair, also those that only link two images already on review. On a large library this can be millions. |
| `--model <file>` | auto-discover | Explicit path to `sscd_disc_mixup.onnx`. |
| `--ep <auto\|dml\|cuda\|cpu>` | `auto` | Execution provider for SSCD embeddings. |
| `--knn-ep <auto\|cuda\|dml\|cpu>` | `auto` | Execution provider for exact `f16` neighbor search. CUDA uses the libraries installed with the local AI (CUDA version) or those in `PATH`. |
| `--embed-min-side <n>` | `64` | Minimum shorter side in px for SSCD (`0` embeds all). |
| `--top-k <n>` | `32` | Neighbor candidates per image (`>= 1`). |
| `--min-cosine <f>` | `0.5` | Minimum SSCD cosine similarity (`0.0` to `1.0`). |
| `--max-phash <n>` | `48` | Maximum 8-orientation pHash Hamming distance (`0` to `256`). |
| `--memory-mib <n>` | `1024` | Max file bytes in transit (`>= 1`). |
| `--allow-drive-root` | off | Allow scanning a whole drive root (e.g. `D:\`). |

Press `Ctrl+C` during a scan to stop cleanly: already hashed, decoded, and embedded files stay in the SQLite cache and the next scan resumes automatically.

## Optional SSCD model setup

`mediadiff` searches for `sscd_disc_mixup.onnx` in this order:
1. `--model <path>`
2. Environment variable `MEDIADIFF_SSCD_MODEL`
3. `<exe_dir>\models\sscd_disc_mixup.onnx`
4. `<exe_dir>\sscd_disc_mixup.onnx`
5. `%LOCALAPPDATA%\mediadiff\models\sscd_disc_mixup.onnx`

To export `sscd_disc_mixup.onnx` from Meta's official weights, see `scripts/export-models.py`.
