# Spike c: embedding inference on the RTX 5070 Ti

Date: 2026-12-14. Status: **done**: SSCD, DINOv2, neighbor search, the real pipeline, Windows
ML, letterbox vs squash and CUDA (neighbor search, DINOv2, TF32) measured. Export: `scripts/export-models.py`. Example: `examples/infer.rs` (feature
`spikes-native`). Raw output: `bench/infer-sscd.md` (out of git).

## Setup

- RTX 5070 Ti 16 GB (driver 621.01), Ryzen 7 5700X3D, Windows 11.
- `ort` 2.0.0-rc.15 = ONNX Runtime 1.31. Its Windows prebuilt is one package with CUDA 13,
  TensorRT, TensorRT-RTX and DirectML (`ort.pyke.io` cache, 475 MB). CUDA 13 runtime and
  cuDNN 9 DLLs from NVIDIA's pip wheels in `<work-dir>\venv` (1.6 GB:
  `nvidia-cublas` 13.11, `nvidia-cuda-runtime` 13.5, `nvidia-cudnn-cu13` 9.29, cuFFT, cuRAND,
  NVRTC), put on `PATH` only for the run.
- Export environment: Python 3.14.8 venv, torch 2.15.0+cpu, onnx 1.23.2, onnxruntime 1.32.0.
- Official weights, SHA-256:
  - `sscd_disc_mixup.torchscript.pt` (98.8 MB)
    `9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56`
  - `dinov2_vits14_pretrain.pth` (88.3 MB)
    `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`
  - `dinov2_vitb14_pretrain.pth` (346.4 MB)
    `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`

## SSCD `disc_mixup` (ResNet-50, 288x288, 512-d)

Export parity (PyTorch vs ONNX Runtime CPU, opset 17, dynamic batch): cosine 1.0000000 and
max abs difference 3.9e-7 on a random batch and on 4 real images (2 JPEG, PNG, WebP).
ONNX file 98.2 MB.

| EP | session s | parity cos min | max abs diff | batch 1 img/s | batch 16 | batch 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU (16 threads) | 0.3 | 1.000000 | 3.9e-7 | 31 | 35 | 35 |
| DirectML | 0.5 | 1.000000 | 4.4e-7 | 364 | 298 | 592 |
| CUDA 13 + cuDNN 9 | 0.5 | 0.999953 | 1.3e-3 | 240 | 724 | 631 |

Throughput includes building the input tensor and copying it to the GPU on every run. The
CUDA difference comes from TF32 math (default on this GPU); it is far below what separates
two images.

## DINOv2 ViT-S/14 and ViT-B/14 (224x224, CLS token, 384-d / 768-d)

Architecture from the official repository through `torch.hub` (`facebookresearch/dinov2`,
branch `main` on 2026-12-14, run with the user's approval), weights from the local official
files above. Export parity (opset 17, dynamic batch, the 4 real images): cosine 1.0000000, max
abs difference 7.1e-5 (S) and 3.0e-5 (B). ONNX files 88.4 MB (S) and 346.5 MB (B). Raw output:
`bench/infer-dino.md`.

| Model | EP | parity cos min | max abs diff | batch 1 img/s | batch 16 | batch 64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DINOv2 ViT-S/14 | CPU | 1.000000 | 7.1e-5 | 35 | 49 | 38 |
| DINOv2 ViT-S/14 | DirectML | 1.000000 | 8.7e-5 | 169 | 270 | 536 |
| DINOv2 ViT-B/14 | CPU | 1.000000 | 3.0e-5 | 9 | 9 | 9 |
| DINOv2 ViT-B/14 | DirectML | 1.000000 | 2.3e-5 | 127 | 200 | 274 |
| SSCD (same run) | DirectML | 1.000000 | 4.4e-7 | 382 | 367 | 652 |

## Findings so far

1. **DirectML is the default** (plan v2 candidate confirmed): ~600 images/s, exact parity,
   about 20 MB of DLLs (`DirectML.dll`), any DX12 GPU. That is twice the CPU decoding rate of
   spike b, so the GPU is not the bottleneck.
2. **CUDA for the embeddings: no gain worth a backend** (see "CUDA, second look" below for the
   decision on the neighbor search). The first look measured SSCD only (at most 1.2x
   DirectML); package size is no longer a reason to refuse it (the user accepts 1.6 GB).
3. **CPU fallback is viable but slow:** 35 images/s, about 8 hours for 1 million images. It
   stays as the path for machines without a DX12 GPU.
4. **Build: the prebuilt ONNX Runtime links the dynamic C runtime** (`/MD`), which conflicts
   with the project's `crt-static`. Options for Stage 3: `ort` with `load-dynamic` (the exe
   stays `crt-static`, `onnxruntime.dll` ships next to it with the VC++ runtime DLLs
   app-local), or drop `crt-static` for the whole app. The spike builds with
   `RUSTFLAGS=-C target-feature=-crt-static` in `target/dyncrt`.

## Neighbor search over 1 million 512-d vectors

Examples: `examples/knn.rs` (CPU: exact blocked SGEMM through `matrixmultiply`, and `usearch`
2.26.6 HNSW) and `examples/knn_gpu.rs` (exact on the GPU: ONNX graphs from
`scripts/build-knn-graph.py`, one f16 chunk of 250,000 base vectors per graph as an
initializer, `MatMul` + `TopK`, DirectML). Raw output: `bench/knn/` (out of git).

Data: 1,000,000 synthetic unit vectors, clumpy like a photo library: groups of 20 around random
centers (bursts, same scene) and every 10th vector a near-copy of the previous one (a
re-encode, cosine about 0.9998). 2,000 queries (half of them near-copies). "Near-copy recall"
counts the true top-10 neighbors with cosine >= 0.9: the pairs a duplicate finder must not
miss. Plain recall@10 is pessimistic here, because the 18 other members of a group sit at
almost the same distance and any 9 of them are an equally good answer.

| Method | Build | Self-join of 1M | recall@10 | Near-copy recall | Memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact, CPU (16 threads, f32) | | 98 min (extrap.) | 1 | 1 | 2 GB |
| Exact, GPU DirectML (f16 MatMul, batch 512) | 2 s | 13 min (extrap., 1,300 queries/s) | 0.9885 | (ties in f16) | 1 GB VRAM |
| HNSW M=16, ef_add 128, f16, ef 64 | 144 s | 73 s | 0.760 | 0.864 | 1.3 GB |
| HNSW M=16, ef 256 | | 261 s | 0.890 | 0.975 | |
| HNSW M=32, ef_add 200, f16, ef 64 | 335 s | 127 s | 0.950 | 0.985 | 1.5 GB |
| HNSW M=32, ef 128 | | 255 s | 0.962 | 0.992 | |
| HNSW M=32, ef 256 | | 505 s | 0.971 | 0.993 | |
| HNSW M=16, f32, ef 256 | 204 s | 412 s | 0.875 | 0.973 | 2.3 GB |

GPU batches: 64 to 512 queries give 1,240–1,300 queries/s; **1,024 collapses to 26/s** (the
1,024 x 250,000 score matrix plus TopK workspace overflow into shared memory). The GPU rate is
about 1.3 TFLOPS of useful work: `TopK` over 250,000 columns, not the MatMul, is the cost.

Findings:

5. **HNSW misses near-copies**: even M=32/ef 256 loses 0.7% of them on this data, and the
   build alone takes 5.5 min. f32 storage is not better than f16 (same misses, 1.8x memory).
   For a tool whose promise is "no false positives, few misses", an approximate index is the
   wrong default at this size.
6. **Exact search on the GPU is affordable**: 13 minutes for the full 1M x 1M top-10 with
   DirectML, no index to build, and the cost of an incremental scan is only the new images
   against the base (10,000 new images: about 8 s). **Decision for Stage 3: exact top-k on the
   GPU in f16 (batch 256–512, base in chunks), with the candidates re-scored in f32 on the
   CPU**; the f16 ties only reorder neighbors at almost equal distance, and the green/yellow
   decision never rests on the embedding alone. HNSW: measured, not adopted (kept as a
   fallback idea for libraries over ~5M images or machines without a GPU, where exact CPU
   search takes hours).
7. A custom TopK (partial top-k per block on the GPU, or a fused MatMul + threshold that
   returns only pairs above a cosine cut) should cut the 13 minutes several-fold; worth trying
   in Stage 3 only if the full self-join shows up as a bottleneck next to the 70–85 minute
   read of the library.

## The real pipeline on 100,000 library images

Example: `examples/embed.rs`. Whole folders picked at random (fixed seed) from the inventory
until 100,000 images with a shorter side of at least 64 px: 100,244 images, 6,508 folders,
26.6 GiB. 8 readers in listing order (one whole-file read each) -> 12 decoding threads (JPEG
scaled in the DCT through libjpeg-turbo, others through `image`; alpha over mid-gray; 288x288
squash; ImageNet normalization) -> SSCD on DirectML, batch 64. Read-only on the reference library.

| | |
| --- | --- |
| Wall time | 622 s: **161 images/s end to end**, 43.8 MiB/s read |
| Readers (8) | busy 99.8% of the wall time: **the HDD is the bottleneck** |
| Decoding (12 threads) | 14.6 ms per image, busy 20% of the time |
| Inference (DirectML) | 944 images/s while busy (11% of the time) |
| Failures | 10 of 100,244 (decode errors) |

Projected first scan of the 775,000 library images of 64 px or more: about 80 minutes,
matching spike a. GPU and decoding have 5x headroom.

Exact top-1 neighbor (cosine, NumPy on the CPU, 21 s for 100k x 100k) of each image:

| Top-1 cosine | Images | What the samples show |
| --- | ---: | --- |
| >= 0.9999 | 11,633 | byte copies and identical sprites under other names |
| 0.99–0.9999 | 5,765 | |
| 0.95–0.99 | 10,487 | **variants**: the same artwork with one layer changed, texture variants |
| 0.90–0.95 | 9,687 | mirrored game parts (left/right), low-res copies of a texture, UI toggles |
| 0.85–0.90 | 7,773 | |
| 0.80–0.85 | 5,526 | sibling UI icons, neighbor map slices, **and a PNG and its JPEG conversion** |
| 0.70–0.80 | 7,720 | same character sheet, other pose |
| < 0.70 | 41,643 | |

HNSW on these real vectors, recall by score (a returned key counts when its exact cosine
reaches the true K-th score, since exact copies tie), 2,000 random queries:

| HNSW | Build | recall@10 | Near-copy recall (>= 0.9) | Queries missing one |
| --- | ---: | ---: | ---: | ---: |
| M=16, f16, ef 256 | 2 s | 0.924 | 0.951 | 136 (6.8%) |
| M=32, f16, ef 64 | 4 s | 0.933 | 0.964 | 114 |
| M=32, f16, ef 256 | 4 s | 0.957 | 0.970 | 93 (4.7%) |
| M=16, f32, ef 256 | 3 s | 0.920 | 0.946 | 160 |

Findings:

8. **The cosine of SSCD alone cannot draw the green line.** On real images, edited variants
   (one layer of an illustration changed) score 0.98, while a PNG with transparency and its
   flattened JPEG score 0.84. A threshold low enough to catch the conversion is far above
   most variants. This is the measured reason for plan v2's layered verification: the
   embedding only proposes candidates (top-k with a loose cut, about 0.8), and green comes
   from pixel-level checks (same pixels after decoding, aligned Oklab error, alpha handled
   explicitly).
9. **Alpha decides real cases**: compositing transparent images on mid-gray moves them away
   from their flattened copies (white or black background). Stage 2 must compare alpha
   images both ways (composite on the other file's apparent background) or compare the
   opaque region only; the corpus of spike d needs these pairs.
10. **HNSW is worse on real data than on synthetic data** (large groups of identical vectors
    hurt graph navigation): 3–5% of near-copies missed at the best setting. Confirms
    finding 6: exact search on the GPU.
11. **Pipeline sizing for Stage 1/3:** 8 readers, a decoding pool of about 4 threads is enough
    for the HDD's rate (12 is overkill), one inference thread with batch 64.

12. **DINOv2 fits the budget on DirectML**: ViT-S 536 images/s, ViT-B 274, both above the
    HDD's 161; SSCD + ViT-S together about 290 images/s. On the CPU, ViT-B (9 images/s) is
    not usable for a full library. Whether DINOv2 earns its place (the yellow "similar" class:
    bursts, same scene) is decided by spike d on labeled pairs; if it does, ViT-S is the
    default and ViT-B only if it is clearly better there.

## Windows ML (TensorRT-RTX) vs DirectML

Script: `scripts/winml-bench.py` (separate venv in `<work-dir>\winml`:
`onnxruntime-windowsml` 1.30.1 = ONNX Runtime 1.30.1, `wasdk` Windows ML 2.3.0 projection; the
`[all]` extra pins an ORT build with no Python 3.14 wheel, so it was installed without it). Windows
ML's `ExecutionProviderCatalog` offered two certified EPs on this machine and downloaded them from
Microsoft as app packages: **NVIDIA TensorRT-RTX** (`Microsoft.WinML.NVIDIA.TRT-RTX.EP.Framework.2`
2.50.53, 280 MB under `WindowsApps`) and **WebGPU** (0.6.0). DirectML ships inside the runtime.
Raw: `bench/winml/results.md`, `bench/winml/knn.txt`. Idle machine; Python feeding the inputs.

| Model | EP | session s | parity cos min | max abs diff | batch 1 img/s | batch 16 | batch 64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SSCD | DirectML | 0.4 | 1.000000 | 4.4e-7 | 351 | 394 | 782 |
| SSCD | TensorRT-RTX | 1.1 | 0.999976 | 1.1e-3 | 719 | 1766 | **1780** |
| SSCD | WebGPU | 0.3 | 1.000000 | 5.1e-7 | 165 | 442 | 395 |
| DINOv2 ViT-S | DirectML | 0.5 | 1.000000 | 8.7e-5 | 163 | 294 | 599 |
| DINOv2 ViT-S | TensorRT-RTX | 3.3 | 0.999997 | 1.8e-2 | 710 | 1776 | **1609** |
| DINOv2 ViT-S | WebGPU | 0.4 | 1.000000 | 1.4e-4 | 110 | 448 | 518 |
| DINOv2 ViT-B | DirectML | 0.8 | 1.000000 | 2.3e-5 | 114 | 194 | 280 |
| DINOv2 ViT-B | TensorRT-RTX | 4.1 | 0.999998 | 1.3e-2 | 392 | 598 | **584** |
| DINOv2 ViT-B | WebGPU | 0.7 | 1.000000 | 2.6e-5 | 97 | 177 | 156 |
| top-k graph (250k chunk) | DirectML | 0.8 | | | | | 5,441 queries/s (1M self-join ~735 s) |
| top-k graph (250k chunk) | TensorRT-RTX | | | | | | **fails**: Myelin has no kernel for the fused Cast + TopK over 250,000 columns |

Findings:

13. **TensorRT-RTX is 2.1-2.7x DirectML on the models**, with no CUDA DLLs to ship (Windows
    downloads and updates the EP), but it is not bit-exact (TF32/FP16 math: cosine 0.99998), it
    needs the Windows App SDK runtime and a Store download on first use, and **it cannot run the
    exact top-k graph**. Inference is not the bottleneck (DirectML already does 600-950 SSCD/s
    against the HDD's 161), so **Windows ML: measured, not adopted for v1**. Worth a second look
    if a heavier model enters (none does: spike d leaves DINOv2 out).
14. WebGPU: slower than DirectML everywhere; not adopted.

## Letterbox vs squash

Measured in spike d on the labeled corpus (`docs/spikes/04-corpus.md`), where the embedding
works: proposing candidates. SSCD >= 0.8 finds 100% of the extreme aspect ratio greens with
letterbox (padded with the ImageNet mean) against 91.3% with squash; the green AUC on those pairs
goes from 0.79 to 0.87 (SSCD) and 0.76 to 0.85 (DINOv2 ViT-B); yellow vs different is unchanged
(AUC 0.961 vs 0.960). **Decision: letterbox.** It costs nothing at inference.

## CUDA, second look: neighbor search, DINOv2, TF32

The first look measured CUDA on SSCD only. Same examples (`examples/infer.rs` now takes
`--ep cuda` with ONNX Runtime's default TF32 math and `--ep cuda-fp32` with TF32 off;
`examples/knn_gpu.rs` unchanged), same CUDA 13 + cuDNN 9 DLLs from `<work-dir>\venv`,
idle machine. Raw: `bench/cuda/infer.md`, `bench/cuda/run-final.log`.

| Model (batch 64) | DirectML | CUDA, TF32 on | CUDA, TF32 off | parity TF32 on (cos min / max diff) | TF32 off |
| --- | ---: | ---: | ---: | --- | --- |
| SSCD | 634 | 706 | 540 | 0.999953 / 1.3e-3 | 1.000000 / 5.2e-7 |
| DINOv2 ViT-S | 556 | **1,166** | 882 | 0.999998 / 1.5e-2 | 1.000000 / 9.0e-5 |
| DINOv2 ViT-B | 266 | **428** | 348 | 0.999999 / 6.5e-3 | 1.000000 / 3.2e-5 |

| Exact top-10, 1M x 1M, f16 | DirectML | CUDA |
| --- | ---: | ---: |
| batch 256 | (1,240-1,300 queries/s) | **19,773 queries/s: full self-join ~51 s** |
| batch 512 | 1,308 queries/s: full self-join **~764 s** | 17,232 queries/s: ~58 s |
| incremental: 8,192 new vs the 1M base | 6.3 s | **0.4 s** |
| agreement with exact f32 top-10 | 0.9885 | 0.9935 |

TF32 does not touch the top-k graphs (their MatMul is f16).

Findings:

15. **CUDA wins the neighbor search by 15x** (51 s against 764 s for the full self-join; 0.4 s
    against 6.3 s for 8,192 new images): DirectML's `TopK` over 250,000 columns is the cost, and
    CUDA's kernel does not have that problem.
16. **On the models CUDA gains only where the model is heavy**: ViT-B 1.6x and ViT-S 2.1x with
    TF32 on (bit-inexact), 1.3x and 1.6x with TF32 off; SSCD with TF32 off is slower than
    DirectML. The models that v1 runs (SSCD only, spike d) gain nothing that matters: the HDD
    (161 images/s) is the bottleneck by 4x.
17. **Decision, by total scan time** (size and distribution are no longer reasons to refuse).
    First scan of the reference library: about 80 minutes of HDD reading, plus the self-join: 12.7 minutes on
    DirectML against under 1 minute on CUDA, so **CUDA saves about 12 minutes of a ~93 minute
    first scan (13%)**. Incremental scans: the read of the new files dominates; the top-k is
    seconds either way. Against that, costs that stay:
    - versions pinned to each other (ONNX Runtime <-> CUDA <-> cuDNN <-> driver), with an audit
      at every update;
    - NVIDIA only: two backends to maintain and test;
    - TF32 is not bit-identical: if CUDA ever runs the embeddings, the cache must record which
      backend made each vector (and TF32 stays off for them, fp32 parity).
    **Proposal: CUDA as an optional backend for the neighbor search only, used automatically when
    an NVIDIA GPU and the pinned CUDA runtime are present, with DirectML as the fallback** (and
    the reference: the f16 top-k results are re-scored in f32 on the CPU either way, so both
    backends give the same candidate cosines). Embeddings stay on DirectML. Before Stage 3 builds
    it, try the cheaper alternative of finding 7 (a custom partial top-k or a fused MatMul +
    threshold on DirectML): if that brings DirectML near CUDA, the second backend is not needed.
