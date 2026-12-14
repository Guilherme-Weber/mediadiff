# Spike c: embedding inference on the RTX 5070 Ti (partial)

Date: 2026-12-14. Status: **SSCD measured; DINOv2, Windows ML and neighbor search pending**
(next session). Export: `scripts/export-models.py`. Example: `examples/infer.rs` (feature
`spikes-native`). Raw output: `bench/infer-sscd.md` (out of git).

## Setup

- RTX 5070 Ti 16 GB (driver 621.01), Ryzen 7 5700X3D, Windows 11.
- `ort` 2.0.0-rc.15 = ONNX Runtime 1.31. Its Windows prebuilt is one package with CUDA 13,
  TensorRT, TensorRT-RTX and DirectML (`ort.pyke.io` cache, 475 MB). CUDA 13 runtime and
  cuDNN 9 DLLs from NVIDIA's pip wheels in `D:\mediadiff-test\venv` (1.6 GB:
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

## Findings so far

1. **DirectML is the default** (plan v2 candidate confirmed): ~600 images/s, exact parity,
   about 20 MB of DLLs (`DirectML.dll`), any DX12 GPU. That is twice the CPU decoding rate of
   spike b, so the GPU is not the bottleneck.
2. **CUDA: measured, not adopted.** At most 1.2x DirectML here, for 1.6 GB of CUDA/cuDNN DLLs
   that must match the ONNX Runtime build (CUDA 13 for ORT 1.31). Reopen only if a heavier model
   (DINOv2 ViT-B) leaves DirectML below the decoding rate.
3. **CPU fallback is viable but slow:** 35 images/s, about 8 hours for 1 million images. It
   stays as the path for machines without a DX12 GPU.
4. **Build: the prebuilt ONNX Runtime links the dynamic C runtime** (`/MD`), which conflicts
   with the project's `crt-static`. Options for Stage 3: `ort` with `load-dynamic` (the exe
   stays `crt-static`, `onnxruntime.dll` ships next to it with the VC++ runtime DLLs
   app-local), or drop `crt-static` for the whole app. The spike builds with
   `RUSTFLAGS=-C target-feature=-crt-static` in `target/dyncrt`.

## Pending (next session)

- **DINOv2 ViT-S/14 and ViT-B/14:** loading the official architecture through `torch.hub`
  downloads and runs the code of `github.com/facebookresearch/dinov2`; the session's permission
  check blocked running it without the trust prompt. Needs the user's decision (see
  `CLAUDE.local.md`).
- Windows ML (Windows App SDK; TensorRT-RTX EP for NVIDIA) vs plain DirectML.
- Letterbox vs squash on extreme aspect ratios (9:20 phone captures, panoramas).
- Neighbor search: `usearch` HNSW vs blocked brute force (GPU through an ONNX MatMul + TopK
  graph, or CPU), recall and time for 1 million 512-d vectors.
