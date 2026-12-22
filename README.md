<div align="center">
  <h1>mediadiff</h1>
  <p><strong>Precision-first duplicate image finder for Windows: GPU candidate search, layered Oklab pixel verification, non-chaining groups, and reversible actions that never delete a file permanently.</strong></p>

  <p>
    <a href="https://github.com/Guilherme-Weber/mediadiff/releases"><img src="https://img.shields.io/github/v/release/Guilherme-Weber/mediadiff?style=flat-square" alt="Latest release" /></a>
    <a href="https://github.com/Guilherme-Weber/mediadiff/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Guilherme-Weber/mediadiff/ci.yml?branch=main&style=flat-square&label=CI" alt="CI status" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/github/license/Guilherme-Weber/mediadiff?style=flat-square" alt="MIT license" /></a>
    <img src="https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D4?style=flat-square" alt="Windows 10/11 x64" />
    <img src="https://img.shields.io/badge/rust-1.100-orange?style=flat-square" alt="Rust 1.100" />
  </p>

  <p>
    <strong>English</strong> · <a href="README.pt-BR.md">Português (Brasil)</a>
  </p>
</div>

`mediadiff` is a Windows desktop and CLI tool in Rust for finding duplicate images across large libraries without merging edited, cropped, or visually similar photos into bulk deletion groups. It combines exact byte hashing (`BLAKE3`), native pixel hashing, GPU embeddings (`SSCD` on DirectML or CUDA), 8-orientation perceptual hashes, and layered Oklab verification into two strictly separated queues: confirmed duplicates (**Green**) and visual alerts (**Yellow**).

**Status:** `v1.3.1` (Windows 10 and 11 x64). The desktop interface uses GPUI Kit (`gpui-kit 1.0.0`, Direct3D 11), defaults to English, and switches to Brazilian Portuguese at runtime (`--lang pt-BR` or the **Settings** tab).

<p align="center">
  <img src="docs/images/ui-green-sbs.png" alt="mediadiff Duplicates (Green) Side-by-Side review" width="49%" />
  <img src="docs/images/ui-yellow-diff.png" alt="mediadiff Alerts (Yellow) Diff Map review" width="49%" />
</p>

## Why mediadiff

Hash-only duplicate finders collapse screenshots with different text, cropped images, watermarked copies, or burst shots into the same duplicate group. `mediadiff` treats a false duplicate as a data-loss bug and verifies every candidate pair before allowing bulk actions:

| Capability | `mediadiff` | Hash-only finders (e.g. Czkawka) |
| --- | --- | --- |
| False green rate, labeled corpora | `0.10%` on held-out images (`5 / 5,053`), `0.021%` on the development corpus (`1 / 4,740`); `0 / 2,078` on unrelated pairs | `24%` to `56%` |
| Separates confirmed duplicates from visual alerts | Yes (`Green` groups vs isolated `Yellow` alerts) | Single similarity list |
| Non-chaining groups (no transitive drift) | Yes (star groups anchored on highest quality) | Transitive clusters |
| Green-blocking attribute checks | Yes (animation, alpha, >8-bit, HDR, non-sRGB ICC/CICP) | Partial or none |
| NTFS hard-link collapsing | Yes (`(volume_serial, file_id)` before grouping) | Often counts links as duplicates |
| Reversible actions and survivor guard | Yes (Recycle Bin quota check or verified move + `undo`) | Direct delete or basic trash |
| Resumable SQLite cache and saved review sessions | Yes (WAL mode, survives `Ctrl+C` and multi-day review) | Cache only |

### When to use something else

- **[Czkawka](https://github.com/qarmin/czkawka):** you want cross-platform Linux or macOS support, or want to deduplicate videos, music, or empty files. `mediadiff` targets still and animated images on Windows x64.
- **Simple exact-byte cleanup tools:** you only need byte-identical checks with no GPU dependencies or visual verification. (`mediadiff scan --exact-only` also covers this mode.)

## Measured results and safety

Measurements below come from a 9,315-pair labeled corpus (8,719 images, 7.12 GiB) and a 1.17M-image local HDD library on Windows 11 x64 (Ryzen 7 5700X3D, RTX 5070 Ti, 32 GB RAM). Full confusion matrices, spike measurements, and reproduction commands live in [docs/stage4-verify-groups.md](docs/stage4-verify-groups.md) and [docs/stage6-hardening.md](docs/stage6-hardening.md).

- **Accuracy on held-out images (8,564 pairs from 372 sources never used in development):** `0.10%` false green (`5 / 5,053`, 95% CI `0.04–0.23%`, edits with no visible effect left out), `0 / 1,479` on unrelated pairs, `57.13%` green recall, and `98.29%` of true duplicates found as Green or Yellow. See [docs/review-2026-12.md](docs/review-2026-12.md).
- **Accuracy on the 9,315-pair development corpus:** `0.021%` false green across all non-green pairs (`1 / 4,740`), `0.045%` on the held-out test split (`1 / 2,231`), and `0.00%` on unrelated `different` pairs (`0 / 599`). Green recall is `48.45%` overall (`2,124 / 4,384`) and `46.96%` on the test split (`1,060 / 2,257`), finding 537 green groups (`1,925.4 MiB` reclaimable) with 0 duplicate memberships and 0 intra-group yellow alerts.
- **Scan speed:** cold Stage 1 to 3 scan of 8,719 images finishes in `25.8 s` (DirectML embeddings + CUDA `f16` kNN); warm rerun from the SQLite cache finishes in `1.2 s` with 0 disk reads. On the held-out corpus (60,583 candidates), a full cold scan finishes in `81 s`, `60 s` of it in Stage 4 Oklab verification. On 1.32M files (1.17M images) on seek-bound HDDs, Stage 1 completed in 118 min cold and 126 s warm.
- **No permanent deletion:** `std::fs::remove_file`, `remove_dir`, `remove_dir_all`, `rename`, `File::create`, and `fs::write` are disallowed across the crate by [clippy.toml](clippy.toml). Files leave scanned folders only through the Windows Recycle Bin (`IFileOperation` with `FOFX_RECYCLEONDELETE` after checking per-volume quota and `NukeOnDelete`) or a non-overwriting move (`MoveFileW` on the same volume; `create_new` copy + `sync_all` + `BLAKE3` verify across volumes).
- **One physical copy always survives:** `actions::plan_actions` rejects any batch that leaves zero surviving physical copies in any group, and `execute_plan` re-hashes both a surviving copy and the target file with `BLAKE3` right before acting (TOCTOU guard). Every batch writes a durable JSON manifest validated on `mediadiff undo`.
- **Verified builds:** 164 unit, real-disk integration, headless GPUI UI, mock local VLM, SHA-256 self-update, VLM Quick Setup, and `proptest` tests (plus 2 opt-in live GitHub tests), 6 standalone `cargo-fuzz` targets under `fuzz/`, Clippy with `-D warnings`, and strict `cargo audit` (main + `fuzz/Cargo.lock`) on every push and daily schedule.

## Installation

1. Download `mediadiff-<version>-x86_64-pc-windows-msvc.zip` from [GitHub Releases](https://github.com/Guilherme-Weber/mediadiff/releases) and extract it to a local folder.
2. Double-click `mediadiff.exe` to open the desktop review UI, or run it from PowerShell for CLI scans.
3. Optional GPU embedding model: place `sscd_disc_mixup.onnx` inside `models\` next to `mediadiff.exe` (or in `%LOCALAPPDATA%\mediadiff\models\`). Without the model, `mediadiff` still finds exact bytes, same native pixels, and 8-orientation `pHash`/`dHash` candidates.
4. Optional local VLM review (`ADR 0003`): open **Settings → Local AI / VLM review** and click **Download & install VLM** (1-click Quick Setup for official `ggml-org/llama.cpp` CUDA/Vulkan + `openbmb/MiniCPM-V-4_5-gguf` with SHA-256 verification and resumable downloads), or point it at an existing local OpenAI-compatible server (`llama-server`, Ollama, or LM Studio).

> [!NOTE]
> `mediadiff.exe` is not Authenticode-signed, so Windows SmartScreen may show an unknown publisher warning on first launch. Verify the download before running:

<details>
<summary><strong>Verify SHA-256 hash and GitHub build attestation</strong></summary>

```powershell
# Compare the local archive hash against SHA256SUMS.txt on the release page
(Get-FileHash mediadiff-<version>-x86_64-pc-windows-msvc.zip -Algorithm SHA256).Hash

# Verify GitHub Actions build provenance (requires GitHub CLI)
gh attestation verify mediadiff-<version>-x86_64-pc-windows-msvc.zip --repo Guilherme-Weber/mediadiff
```

</details>

## Requirements and supported formats

| Component | Requirement | Notes |
| --- | --- | --- |
| OS | Windows 10 or 11 (64-bit) | Native Win32 + GPUI (Direct3D 11) desktop app; no admin rights required. |
| GPU (optional) | DirectX 12 GPU (DirectML) or NVIDIA GPU (CUDA) | Bundled `DirectML.dll` works out of the box; CPU fallback runs without a GPU. |
| Formats | `jpg`/`jpeg`, `png` (incl. APNG), `gif` (still and animated), `webp` (still and animated), `bmp`, `tif`/`tiff`, `ico`, `heic`/`heif`, `avif` | HEIF and AVIF decode via Windows WIC with pixel limits and `auxC` alpha fallback. |

## Quick start and CLI

Double-click `mediadiff.exe` to pick a folder or open a saved review session. From PowerShell:

```powershell
# Read-only scan saving a SQLite review session for the desktop UI
mediadiff scan "D:\Photos" --session "D:\mediadiff-work\session.sqlite"
```

Example CLI summary:

```text
Files: 17448 in 411 folders (0 skipped folders, 0 empty, 0 links, 0 cloud placeholders)
Stage 3: embed=dml (0 new, 7258 from cache), knn=cuda (64085 SSCD + 47208 pHash8 -> 67306 candidates)
Stage 4: 67306 verified (3711 green [133 same-px, 3578 reenc], 63590 yellow [47709 edited, 15881 similar], 5 diff; 6919 thumbs, 1242 native-hash) -> 537 green groups (2257 extra, 1925.4 MiB), 61668 yellow alerts
Review session: D:\mediadiff-work\session.sqlite
```

Other commands:

```powershell
mediadiff                                                                  # open desktop UI
mediadiff ui --session "D:\mediadiff-work\session.sqlite" --lang en        # open saved session in English
mediadiff update --check                                                   # check GitHub Releases for updates
mediadiff undo "D:\mediadiff-work\manifests\batch-....json" --session "D:\mediadiff-work\session.sqlite"
mediadiff scan "D:\Photos" --json "D:\mediadiff-work\report.json" --csv "D:\mediadiff-work\exact.csv"
mediadiff scan "D:\Photos" --exact-only                                    # Stage 1 exact bytes only
```

Comparer shortcuts: `Up`/`Down` step through groups or alerts (with auto-scroll), click image in Blink mode or press `B` to swap A and B, mouse wheel or `+`/`-`/`0` for synchronized zoom (`100%` to `800%`), click and drag for synchronized pan, `D` for difference map, and `R` to mark reviewed. See [docs/user-guide.md](docs/user-guide.md) for every CLI flag and UI workflow.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/user-guide.md](docs/user-guide.md) | Desktop UI controls, CLI flags, Folder A x Folder B rules, Undo, and SSCD model setup ([em português](docs/pt-BR/user-guide.md)) |
| [docs/architecture.md](docs/architecture.md) | 4-stage pipeline, `ReviewWorkspace`, `ScanJob`, SQLite WAL stores, and compiler-enforced safety rules |
| [docs/adr/](docs/adr/README.md) | Architecture Decision Records documenting measured trade-offs and reopen triggers |
| [docs/spikes/](docs/spikes/) | Stage 0 feasibility spikes (HDD reads, decoding, GPU kNN, 9,315-pair corpus) |
| [docs/gpui-migration-plan.md](docs/gpui-migration-plan.md) | Completed migration from Slint to GPUI Kit over `ReviewWorkspace` (`ADR 0002`) |
| [docs/review-2026-12.md](docs/review-2026-12.md) | Review of v1.3.1: held-out accuracy, decisions revisited, and CPU time before and after |
| [GLOSSARY.md](GLOSSARY.md) | Domain terms used in the code and docs, with their Rust identifiers |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, pre-commit checks, architecture rules, and pull request workflow |
| [SECURITY.md](SECURITY.md) | Supported versions, trust boundaries, safety invariants, and private reporting |
| [CHANGELOG.md](CHANGELOG.md) | Release history ([em português](CHANGELOG.pt-BR.md)) |

## Data and network

Scan caches (`cache.sqlite`) and default review sessions (`session.sqlite`) live in `%LOCALAPPDATA%\mediadiff`. Action manifests live in `manifests\` next to the session file. `mediadiff` makes no network connection while scanning, reviewing, or acting on files, and sends no telemetry. It connects only on request: the update check and install (GitHub), the VLM Quick Setup download (GitHub and Hugging Face), and the VLM server you configure (local network only unless you allow remote hosts). See [SECURITY.md](SECURITY.md) for the full trust model.

## Building from source

Requires Windows 10 or 11 x64, Rust `1.100.1` (pinned in [rust-toolchain.toml](rust-toolchain.toml)), Visual Studio C++ build tools, and PowerShell 7 (`pwsh`). See [CONTRIBUTING.md](CONTRIBUTING.md) for full details.

```powershell
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
pwsh -File scripts/package-release.ps1 -OutDir dist
```

## License

`mediadiff` is distributed under the [MIT License](LICENSE). Its desktop interface uses GPUI Kit (`Apache-2.0`), forming a permissive MIT/Apache-2.0 Rust stack, and portable releases bundle ONNX Runtime provider DLLs under their upstream licenses.
