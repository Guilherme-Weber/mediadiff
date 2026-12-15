# Stage 3: GPU embeddings (SSCD letterbox) and exact f16 neighbor search

Date: 2026-12-15. Implemented across `src/embed.rs`, `src/knn.rs`, and integrated into
`src/lib.rs`, `src/phash.rs`, `src/engine.rs`, `src/report.rs`, `src/main.rs`, `Cargo.toml`, and
`.cargo/config.toml`.

## Design & decisions

- **ONNX Runtime linkage (`.cargo/config.toml`, `Cargo.toml`)**:
  - `ort = "=2.0.0-rc.15"` (ONNX Runtime 1.31) and `half = "2.7.1"` (already locked in
    `Cargo.lock`) are promoted to default dependencies with `directml` and `cuda` execution
    providers enabled.
  - Switched MSVC from `+crt-static` to the default dynamic C runtime (`/MD`), because the
    prebuilt Windows `ort.pyke.io` archive ships a static `onnxruntime.lib` compiled with `/MD`
    alongside `DirectML.dll`, `onnxruntime_providers_cuda.dll`, and
    `onnxruntime_providers_shared.dll` (no standalone `onnxruntime.dll` is packaged for
    `load-dynamic`). Release packages ship app-local VC++ runtime DLLs alongside the binary.
- **SSCD embedding inference (`src/embed.rs`)**:
  - Model: `sscd_disc_mixup.onnx` (ResNet-50, `288x288`, 512-d L2-normalized), auto-discovered via
    `--model`, `MEDIADIFF_SSCD_MODEL`, `<exe_dir>/models/`, `<exe_dir>/`, or
    `%LOCALAPPDATA%\mediadiff\models\`. When absent, Stage 3 falls back gracefully to 8-orientation
    pHash candidates only.
  - **Letterbox preprocessing**: alpha composited onto mid-gray (`128`), bilinear resize keeping
    aspect ratio inside `288x288`, padded with the exact ImageNet mean (`0.0` after normalization),
    CHW `f32` — matching Spike d (`scripts/corpus-eval.py`).
  - **Execution providers**: `auto` selects DirectML first (exact fp32 parity, ~600–950 images/s,
    no CUDA DLL dependency) with automatic CPU fallback; `--ep cuda` forces CUDA with
    `with_tf32(false)` for fp32 parity.
  - **Cache isolation**: embeddings are stored as 2,049-byte versioned blobs (`pipeline = 1`,
    1 version byte + 512 little-endian `f32`, non-finite floats rejected on decode) in the SQLite
    `features` table with the backend recorded in `model` (`sscd-disc-mixup-lb288-dml`,
    `sscd-disc-mixup-lb288-cuda-fp32`, or `sscd-disc-mixup-lb288-cpu`).
  - Images with shorter side under `EMBED_MIN_SIDE` (default `64` px, overridable via
    `--embed-min-side`) skip SSCD and are handled by `same_pixels` + 8-orientation pHash (and
    Stage 4's native pixel branch).
- **Exact f16 GPU neighbor search & candidate union (`src/knn.rs`)**:
  - **Pure-Rust in-memory ONNX graph builder** (IR 9, opset 17, zero Python dependency, no temp
    files): transposes base chunks of up to 250,000 vectors to `f16` (`[512, chunk]`, ~256 MiB
    VRAM) and runs `Cast(f16) -> MatMul -> Cast(f32) -> TopK`.
  - **2-stage blocked TopK for DirectML**: chunks `>= 2,048` columns on DirectML reshape scores to
    `[batch, blocks, 512]`, mask padded tail columns with `-1e4`, take per-block top-k, then merge
    in a second `TopK` + `GatherElements` — mathematically exact while avoiding DirectML's slow
    single-row TopK over wide chunks.
  - **Backend priority**: `--knn-ep auto` runs exact CPU `f32` below 512 vectors; above that, tries
    **CUDA** (primary on RTX 5070 Ti), falls back to **DirectML**, then exact Rayon **CPU**.
  - **Exact CPU `f32` re-scoring + CSLS**: every GPU top-k neighbor is re-scored with a 4-way
    unrolled exact `f32` dot product on CPU (auto-vectorized AVX2/FMA on Zen 3), excluding self,
    and computing `CSLS = 2 * cos(a, b) - r_10(a) - r_10(b)` to de-hub generic screenshots.
  - **Candidate union**: deterministic union of `SSCD cosine >= 0.5` (top-32 per image) OR
    `best_hamming8(pHash) <= 48` (parallel upper-triangle scan across all 8 dihedral orientations),
    excluding pairs already grouped by Stage 2 `same_pixels`.
- **Pipeline & CLI integration (`src/engine.rs`, `src/report.rs`, `src/main.rs`)**:
  - Single dedicated inference thread consumes preprocessed letterbox tensors from the Stage 2
    decoder pool in batches of 64, commits embeddings to SQLite in batches of 5,000 (resumable on
    Ctrl+C / crash), and upgrades Stage 1/2 caches by reading only one physical representative per
    hash missing embeddings.
  - CLI options: `--no-embed`, `--model`, `--ep`, `--knn-ep`, `--embed-min-side`, `--top-k`,
    `--min-cosine`, `--max-phash`. JSON report adds `candidates` and Stage 3 summary counters.

## Real-data measurements (`D:\mediadiff-test\corpus`)

Dataset: 17,448 files (8,719 images, 8,520 unique image contents, 7,258 unique images with shorter
side `>= 64` px; 7,488.2 MiB read). Hardware: Ryzen 7 5700X3D, RTX 5070 Ti 16 GB, SSD `D:`,
release binary copied to `D:\mediadiff-test\stage3-val`.

| Run | Embed EP | kNN EP | Total time | Reading + Decode + Embed | Search (SSCD + pHash8) | Candidates (SSCD / pHash8 / Union) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Cold scan | DirectML | CUDA | **25.8 s** | 23.6 s | **0.8 s** | 78,659 / 61,557 / **82,144** |
| Warm scan | cached (`dml`) | CUDA | **2.0 s** | 0.0 s | **0.6 s** | 78,659 / 61,557 / **82,144** |
| Warm scan | cached (`dml`) | DirectML (blocked) | **3.1 s** | 0.0 s | **1.5 s** | 78,650 / 61,557 / **82,135** |
| Warm scan | cached (`dml`) | CPU (`f32`) | **2.1 s** | 0.0 s | **0.7 s** | 78,663 / 61,557 / **82,148** |

DirectML SSCD embedding ran completely overlapped with decoding (25.8 s cold total vs 29.2 s in
Stage 2), and warm reruns read 0 bytes from disk.

### Parity & candidate recall vs Spike d Python (`emb_sscd_letterbox.npy`, `pairs.csv`)

- **Embedding parity** (`n = 7,158` non-AVIF images, excluding 3 JPEGs where Spike d's Python
  extractor failed and emitted dummy black thumbnails while Rust decoded them cleanly):
  - Cosine similarity vs Python: **median 0.999853**, p05 **0.993425**, p01 **0.970490** (remaining
    diffs are transparent PNGs resized with proper single premultiplication in Stage 2 vs Pillow).
- **Candidate recall** (exact + `same_pixels` + Stage 3 union, identical on CUDA and
  DirectML-blocked):
  - **Green**: `4,174 / 4,322` (**96.58%** overall; **99.86%** excluding the 96 transparent AVIFs
    whose alpha Windows WIC drops and 46 `< 64 px` sprites intentionally routed to Stage 4's native
    pixel branch). **0 green pairs** were missed due to `top_k = 32`.
  - **Yellow**: `3,945 / 4,232` (**93.22%**).
  - **Different proposed**: `42 / 611` (**6.87%**).
- **CUDA vs DirectML-blocked agreement**: `82,083 / 82,196` candidate pairs identical (99.86%
  overlap; the 0.14% boundary delta sits right at the `0.5` f16 tie cutoff and caused 0 change in
  green or yellow recall).
- **Test suite & quality gates**: 89 unit and `proptest` tests pass, `cargo fmt --check`,
  `cargo clippy --all-targets --locked -- -D warnings` (default + `spikes`), and `cargo audit`
  (188 dependencies) all clean; `cargo llvm-cov` **75.99%** line coverage (`knn.rs` 83.81%,
  `embed.rs` 52.92%, `engine.rs` 75.31%, `phash.rs` 98.62%).

## Verification

- `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`,
  `cargo clippy --all-targets --locked --features spikes -- -D warnings`, and `cargo audit` (188
  crate dependencies) all pass with zero warnings.
- `cargo test --locked`: 89 unit and `proptest` tests pass (including letterbox preprocessing,
  mid-gray alpha compositing, embedding blob round-trip & fuzzing, in-memory plain + 2-stage
  blocked ONNX TopK graphs, candidate union, and Stage 3 engine integration).
- `cargo llvm-cov --locked --summary-only`: **75.99%** line coverage (`knn.rs` 83.81%, `embed.rs`
  52.92%, `engine.rs` 75.31%).
