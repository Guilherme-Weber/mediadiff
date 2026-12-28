# Stages 1 to 4 on the full library

Date: 2026-12-27. `mediadiff scan` 1.4.1 with an empty cache and default options, read-only, over the
1.32M-file library of [stage1-scan](stage1-scan.md) (Storage Space of 5 HDDs). Ryzen 7 5700X3D,
RTX 5070 Ti, 32 GB RAM. Memory was sampled every 10 s.

## Time and memory

| Step | Time | Peak working set |
| --- | ---: | ---: |
| Listing 1,324,713 files in 57,562 folders | 148 s | |
| Reading 191.8 GiB, decoding 896,146 images, embedding 652,811 | 3,753 s | 8.4 GiB |
| Neighbor search (CUDA) and pHash candidates | 1,047 s | 5.8 GiB |
| Verifying 8,543,328 candidates | **15,142 s** | **13.4 GiB** |
| **Total** | **20,268 s (5 h 38 min)** | 13.4 GiB |

No read failed; 65 images were skipped. System-wide GPU memory peaked at 8.0 GiB, of which 4.3 GiB
was in use before the scan. The cache takes 4.1 GiB on disk and the review session 8.4 GiB.

## Result

- 158,897 green groups, 335,988 extra copies, 35.3 GiB.
- **8,083,347 yellow alerts.** Nobody can review that many.

## What it shows

- **The scan completes and memory stays bounded**, on a library 15 times larger than any used for
  stages 2 to 4 before.
- **Verification is three quarters of the time.** It decoded 6.9M thumbnails for 0.9M images, about 8
  times each, because the candidates do not fit the 512 MiB thumbnail budget. It used about 10 of
  the 16 threads for most of the run, then 2 to 4 in the last 20 minutes, which verified under 1%
  of the pairs. Each image is decoded far fewer times since then ([ADR 0009](adr/0009-verification-order-and-allocator.md)).
- **The alerts come from sets of near-equal frames.** 57% of the alert entries point into one folder
  of game frames and 18% into one of game textures, and 94% of the pairs are inside one folder tree.
  A median image has 14 alerts and the worst 801: each frame of an animation is reported against
  many of the others. The scan has kept review sets instead of pairs since then ([ADR 0008](adr/0008-yellow-review-sets.md)).
