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
| Cold scan (initial) | DirectML | CUDA | **25.8 s** | 23.6 s | **0.8 s** | 78,659 / 61,557 / 82,144 |
| Warm scan (post-review) | cached (`dml`, lazy) | CUDA | **1.2 s** | 0.0 s | **0.6 s** | 64,085 / 47,208 / **67,306** |
| Warm scan (post-review) | cached (`dml`, lazy) | DirectML (blocked) | **1.7 s** | 0.0 s | **1.0 s** | 64,077 / 47,208 / **67,298** |
| Warm scan (post-review) | cached (`dml`, lazy) | CPU (`f32`) | **1.1 s** | 0.0 s | **0.4 s** | 64,091 / 47,208 / **67,312** |

DirectML SSCD embedding ran completely overlapped with decoding (25.8 s cold total vs 29.2 s in
Stage 2), and warm reruns read 0 bytes from disk and skip loading the 98 MB SSCD ONNX session.

### Parity & candidate recall vs Spike d Python (`emb_sscd_letterbox.npy`, `pairs.csv`)

- **Embedding parity** (`n = 7,158` non-AVIF images, excluding 3 JPEGs where Spike d's Python
  extractor failed and emitted dummy black thumbnails while Rust decoded them cleanly):
  - Cosine similarity vs Python: **median 0.999853**, p05 **0.993425**, p01 **0.970490** (remaining
    diffs are transparent PNGs resized with proper single premultiplication in Stage 2 vs Pillow).
- **Candidate recall** (exact + `same_pixels` + Stage 3 union over canonical `same_pixels`
  representatives, identical across CUDA, DirectML-blocked, and CPU `f32`):
  - **Green**: `4,174 / 4,322` (**96.58%** overall; **99.86%** excluding the 96 transparent AVIFs
    whose alpha Windows WIC drops and 46 `< 64 px` sprites intentionally routed to Stage 4's native
    pixel branch). **0 green pairs** were missed due to `top_k = 32` or `phash_top_k = 64`.
  - **Yellow**: `3,945 / 4,232` (**93.22%**).
  - **Different proposed**: `42 / 611` (**6.87%**).
- **Backend agreement & invariants**:
  - CUDA vs CPU `f32`: `67,285 / 67,333` (**99.93%** overlap); DirectML-blocked vs CPU `f32`:
    `67,236 / 67,374` (**99.80%** overlap), with 0 change in green or yellow recall.
  - **0** `from_phash` pairs with `phash_best8 > 48`, **0** out-of-order `(rep_a, rep_b)` pairs,
    and **0** non-finite scores.

## Post-review fixes

- Collapsed Stage 2 `same_pixels` groups to their canonical representative before kNN so identical-pixel
  copies in different formats cannot crowd out `top_k` slots (candidates cut from 82,144 to 67,306
  on the corpus with identical green/yellow recall).
- Ordered `find_candidates` inputs canonically by `(path_key, hash)` before scanning pHash8 so
  asymmetric border pairs never flip above `--max-phash`, and capped pHash8 retention at 64
  closest neighbors per item (`DEFAULT_PHASH_TOP_K`) with contiguous `Hash8` storage.
- Eliminated extra copies in `SearchItem` (`&Path`, `Option<&Embedding>`), switched `CandidatePair`
  paths to `Arc<Path>`, and streamed transposed `f16` tensors directly into the ONNX `GraphProto`
  buffer without intermediate 256 MiB allocations.
- Added exact `f32` dot-product re-scoring inside multi-chunk `topk_gpu` merges, guarded
  `k_query >= CSLS_NEIGHBORS + 1`, validated ONNX output lengths, and rejected non-finite
  (`NaN`/`Inf`) embeddings in `SscdEmbedder` and `l2_normalize`.
- Deferred `SscdEmbedder::load` until disk work exists (warm CUDA scan 2.0 s -> **1.2 s**),
  pre-populated `queued_embed` for cached skipped/tiny images, flushed pending SQLite batches on
  `embed_error`, surfaced `Auto` backend fallback warnings to `stderr`, validated `--max-phash <= 256`,
  and rejected directories or missing `MEDIADIFF_SSCD_MODEL` paths in `discover_model`.

## Verification

- `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`,
  `cargo clippy --all-targets --locked --features spikes -- -D warnings`, and `cargo audit` (188
  crate dependencies) all pass with zero warnings.
- `cargo test --locked`: **91** unit and `proptest` tests pass (including letterbox preprocessing,
  mid-gray alpha compositing, `Inf` normalization & directory rejection, embedding blob round-trip
  & fuzzing, in-memory plain + 2-stage blocked ONNX TopK graphs, permutation invariance, pHash8
  cluster capping, CSLS with small `top_k`, and Stage 3 engine integration with `same_pixels`
  collapse).
