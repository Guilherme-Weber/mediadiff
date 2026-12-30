# Stages 1 to 4 on the full library

Date: 2026-12-27, repeated with 1.5.0 on 2026-12-29 ([below](#again-with-150)) and with 1.5.1 on 2026-12-30 ([below](#again-with-151)). `mediadiff scan` 1.4.1 with an empty cache and default options, read-only, over the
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

## Again with 1.5.0

Date: 2026-12-29. Same machine, library (34 more files), options and empty cache, with the release build of 1.5.0.

| Step | 1.4.1 | 1.5.0 | Peak working set, 1.5.0 |
| --- | ---: | ---: | ---: |
| Listing (the folder metadata was already in memory the second time) | 148 s | 11 s | |
| Reading, decoding, embedding | 3,753 s | 3,553 s | 10.1 GiB |
| Neighbor search and pHash candidates | 1,047 s | 1,008 s | 7.4 GiB |
| Verifying 8.54M candidates | 15,142 s | **7,616 s** | **17.4 GiB** |
| **Total** | 20,268 s (5 h 38 min) | **12,253 s (3 h 24 min)** | 17.4 GiB |

| Result | 1.4.1 | 1.5.0 |
| --- | ---: | ---: |
| Thumbnails decoded in verification | 6,895,417 | 1,585,128 |
| Green groups | 158,897 | 158,182 |
| Extra copies | 335,988 (35.3 GiB) | 334,323 (35.0 GiB) |
| Yellow alerts | 8,083,347 | 1,146,929 (6,989,260 more only counted) |
| Yellow groups in the app | 3,731,315 | 285,640 (158,723 of two images) |
| Review session on disk | 8.4 GiB | 1.5 GiB |

- **Verification takes half the time** ([ADR 0009](adr/0009-verification-order-and-allocator.md)), with the decodes that the simulation gave.
- **Memory peaks 4 GiB higher.** In 498 of the 740 samples of verification it is under 11 GiB, and in 3 over 15 GiB.
- **The Green changes come from the worst-pixel check** ([ADR 0007](adr/0007-green-checks-the-worst-pixel.md)): 2,933 fewer re-encoded
  links. 77 members are now grouped with an image they were not grouped with before. In all but one case, a new
  file, 1.4.1 had already linked the two sides with an alert: when a wrong link leaves a group, its other members
  can join a better one.

### Where the memory peak came from

Memory rose by 2 to 6 GiB for about 10 s dozens of times during verification, each time a batch was read. The 17.4 GiB
were the largest of these rises. Up to 16 threads each opened an image, and a 64 MP PNG takes about 0.5 GB (the raw
bytes and an RGBA copy). Only the bytes of the files had a bound.

All images open at the same time now share 2 GiB (`decode::DECODE_BUDGET`), estimated from the header, in the first
reading too. An RGBA PNG is no longer copied. Verification of saved pairs from this library:

| Set | Peak before | Peak after | Time before | Time after |
| --- | ---: | ---: | ---: | ---: |
| 1,275 images of 12 MP or more | 11.3 and 9.9 GiB | **5.2 and 5.9 GiB** | 62.0 and 59.1 s | 61.8 and 63.1 s |
| 202 images of 32 MP or more | 10.5 and 10.8 GiB | **4.3 and 5.0 GiB** | 20.7 and 21.0 s | 21.3 and 21.0 s |

The verdicts are equal. Whole scans of two ordinary folders (3,547 and 3,947 images, 4 to 5 MP on average) take the same time
as with 1.5.0 and find the same pairs and groups.

## Again with 1.5.1

Date: 2026-12-30. Same machine, library (5 more files), options and empty cache, with the installed 1.5.1.

| Step | 1.5.0 | 1.5.1 | Peak working set, 1.5.0 | Peak working set, 1.5.1 |
| --- | ---: | ---: | ---: | ---: |
| Reading, decoding, embedding | 3,553 s | 3,570 s | 10.1 GiB | **7.2 GiB** |
| Neighbor search and pHash candidates | 1,008 s | 1,006 s | 7.4 GiB | 7.6 GiB |
| Verifying 8.54M candidates | 7,616 s | 7,510 s | 17.4 GiB | **13.6 GiB** |
| Grouping (its time is part of the verification) | | about 20 s | 16.1 GiB | **20.0 GiB** |
| **Total** | 12,253 s | **12,164 s (3 h 23 min)** | 17.4 GiB | 20.0 GiB |

- **The result is the same.** The 158,182 green groups are equal member by member. 1,146,783 of the 1.15M yellow alerts
  are the same pairs; 146 left and 152 came, most likely from the new files and the last digit of the cosine, which
  changes between runs and decides ties.
- **The 2 GiB limit works**: reading and verification peak 3 to 4 GiB lower, in the same time.
- **The peak of the scan was somewhere else.** For about 10 s after the last pair, grouping copied all 8.4M alerts, and only
  then dropped the 7.0M that no review set needs. 1.5.0 did the same: a sample every 10 s can miss the top, so
  its 16.1 GiB is a lower bound.

Grouping now works on references and copies only the alerts it reports. On the 8.08M alerts of the 1.4.1 scan, alone in a
process, with an equal result (also with `--all-alerts`):

| | Before | After |
| --- | ---: | ---: |
| Memory added by grouping | 8.1 GiB | **0.9 GiB** |
| Time | 21.0 s | 16.0 s |

The verdicts are also sorted in place, without a buffer of half their size (about 1.2 GiB). The full library was not
scanned again with these two changes.
