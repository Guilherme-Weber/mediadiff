# Spike a: whole-file reads from the HDD library

Date: 2026-12-14. Example: `examples/hdd_read.rs` (feature `spikes-native`). Raw output:
`bench/hdd_read/results.md` and `results-round2.md` (out of git).

## Setup

- `F:` = Storage Space "5XHDD 3,07TB": simple layout, 3 columns, 256 KiB interleave, five old
  HDDs (2.5" and 3.5", 500 GB–1 TB). Read only.
- Input: the inventory CSV of spike 0 (images only). Folders shuffled with a fixed seed and
  dealt round-robin, so **every variant reads different files** (no variant reuses another's
  cache) with a similar but not identical mix: mean file size per variant varies from 40 to
  334 KiB, which is the main noise source.
- `FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN`, sector-aligned 1 MiB buffer: the
  Windows cache is bypassed for the data. The MFT records were warm (the inventory had just
  opened every file), so opening a file costs less here than on a cold first scan.
- Orders: listing (folder by folder, sorted names), NTFS file id, first logical cluster (LCN,
  `FSCTL_GET_RETRIEVAL_POINTERS`, its lookup time is "prep"), random.
- Readers pull the next file of the shared order (`threads` requests in flight).

## Results

| Order | Threads | Files | Mean KiB | MiB/s | files/s | prep s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 1 | 3015 | 204 | 10.4 | 52 | |
| Listing | 1 | 3000 | 161 | 13.4 | 85 | |
| FileId | 1 | 3061 | 133 | 13.0 | 100 | |
| LCN | 1 | 13533 | 178 | 23.8 | 137 | 24.1 |
| Listing | 2 | 3112 | 40 | 4.9 | 126 | |
| Random | 4 | 3242 | 141 | 19.0 | 138 | |
| Listing | 4 | 3098 | 92 | 16.3 | 181 | |
| FileId | 4 | 3021 | 101 | 20.1 | 203 | |
| LCN | 4 | 3010 | 172 | 34.8 | 208 | 7.6 |
| Listing | 8 | 3556 | 88 | 23.1 | 268 | |
| Listing | 8 | 4023 | 127 | 28.5 | 229 | |
| FileId | 8 | 4539 | 282 | 47.4 | 172 | |
| LCN | 8 | 4008 | 159 | 46.3 | 298 | 10.3 |
| Listing | 16 | 4009 | 202 | 44.3 | 225 | |
| FileId | 16 | 4000 | 334 | 53.0 | 162 | |
| LCN | 16 | 4931 | 210 | 53.3 | 260 | 9.1 |
| Listing | 32 | 4001 | 132 | 39.6 | 307 | |

(The LCN 1-thread variant took a 13.5k-file folder whole; its rate is still comparable.)

## Conclusions

1. **The disks are seek-bound**: 5–55 MiB/s, far from the sequential rate of the drives. A
   file costs roughly one seek; the library's images average about 180 KiB.
2. **Parallel reads pay the most**: 1 reader 85–137 files/s, 8–32 readers 230–300 files/s
   (2.5–3x). With five spindles behind three columns, queue depth lets the drives reorder
   requests (NCQ) and work at the same time. 16 and 32 readers are not clearly better than 8.
3. **Order matters with one reader** (random 52 < listing 85 < file id 100 < LCN 137 files/s)
   and much less with 8+ readers, where the drives reorder anyway.
4. **LCN order: measured, not adopted.** Best single-reader rate, but the cluster lookup
   costs about 2.5 ms per file even with warm metadata (prep column), which eats the gain.
   **File id order: not adopted either**: no clear gain over the listing at 4+ readers.
5. **Decision for Stage 1:** read in listing order (folder by folder, which also keeps a
   folder's files together for the UI) with **8 readers** (configurable), one whole-file read
   per image, hashing (BLAKE3) and decoding from the same buffer (plan v2, step 2).
6. **First-scan estimate for the reference library:** 1.17M images, about 203 GiB, at 230–300 files/s and
   40–50 MiB/s: **about 70–85 minutes** of reading. Decoding (300+ thumbnails/s on the CPU, far
   more for the tiny PNGs) and inference (about 600/s on the GPU) keep up, so the HDD sets the
   pace; the content cache makes later scans read only what changed.
