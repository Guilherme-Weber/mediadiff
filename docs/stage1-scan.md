# Stage 1: scan of the main library with the engine

Date: 2026-12-14. Binary: release build of `0b0ba06` (`mediadiff scan`), 8 readers, 1 GiB budget,
cache on the SSD (`D:`), library `F:\USER` read-only (Storage Space of 5 HDDs, spike a). Raw
output: `bench/stage1/` (out of git: `first-scan.log`, `second-scan.log`, `threads-ab.md`,
`spot-check.txt`).

```text
mediadiff scan F:\USER --cache D:\mediadiff-test\stage1\user-v1.sqlite --json ... --csv ...
```

## First scan (empty cache)

| | |
| --- | --- |
| Files | 1,324,348 in 57,562 folders (5 skipped folders, 981 empty files, 0 links, 0 cloud placeholders) |
| Read | 1,324,348 files, 206.1 GiB (images whole, other files their first 64 KiB), 0 failures |
| Time | **7,101 s = 118 min**: listing 148 s, cache lookup 7 s, reading 6,931 s, saving 9 s |
| Read rate | 191 files/s and 30 MiB/s over the whole run (cumulative: 331 files/s at 390k files, 222 at 794k, 194 at 927k) |
| Images | 1,166,033 (PNG 913,322; JPEG 184,585; GIF 64,497; WebP 3,193; BMP 202; ICO 118; AVIF 58; HEIF 47; TIFF 11) |
| Other files | video 140,186; audio 12,404; document 2,929; archive 501; unknown 2,295 |
| Exact groups | **138,247 groups, 269,997 extra copies, 30.0 GiB** (97,930 groups of two; the largest has 4,972 copies, a game texture) |
| Hard links | 0 (as in the inventory) |
| Cache file | 655 MiB (1.32M rows, with the index by file id and by hash) |

The counts match the inventory of spike 0 (1,324,337 files and 1,166,022 images, a few files
added since). The rate falls as the scan reaches the folders of large images (`WTGQ`, `Jogos`):
the disks are seek-bound for small files and bandwidth-bound for large ones.

About 170k files had been read by earlier runs of this session (a cancelled first attempt, the
`Music` test and the reader A/B below) and could be in the Windows file cache; that is about 13%
of the files and less of the bytes, so the real cold first scan is a few minutes longer.

**Against the estimate of Stage 0 (70–85 min):** 118 min. The spike measured reads with warm
NTFS metadata (the inventory had just opened every file), and this pass also opens the 158k
video, audio and other files to read their signature (the format comes from the signature, never
the extension). The cache makes it a one-time cost.

## Second scan (warm cache)

| | |
| --- | --- |
| Time | **126 s**: listing 119 s, cache lookup 2 s, reading 0.1 s, saving 0.9 s |
| Cache | 1,324,348 hits, 4 files read (4 JPEGs added to the library between the two scans) |
| Groups | the same 138,247 groups as the first scan (JSON reports compared) |

The listing dominates: after two hours of reads the folder metadata was no longer in memory
(the inventory measured 178 s cold and 6.5 s warm for the same listing).

## Correctness checks

- `F:\USER\Pictures\Music` (12,252 files): 291 groups and 495 extra copies, the same as an
  independent SHA-256 pass in Python over every image.
- `F:\USER`: 300 random groups (902 files) re-hashed with SHA-256 in Python: 0 groups with
  different bytes.
- Crash safety (copy corpus on `D:`): a scan killed with `Stop-Process -Force` mid-run left a
  cache that passes `PRAGMA integrity_check` with its committed batch; the next scan read only
  the rest and found the same groups. A console break (the Ctrl+C handler) exits with code 130
  after committing every file read so far (8,825 rows), integrity `ok`.

## Readers: 8, 16 or 32 (measured, not changed)

90 s per cold folder of `WTGQ\Games` (mean file size 80–120 KiB; one folder per run, so the
folders differ):

| Folder | Readers | files/s | MiB/s |
| --- | ---: | ---: | ---: |
| Punishing Gray Raven | 8 | 220 | 16.1 |
| Wuthering Waves | 8 | 267 | 17.9 |
| Price For Freedom | 16 | 252 | 22.1 |
| Project Sekai | 32 | 256 | 27.4 |
| ILLUSION Games | 32 | 318 | 26.4 |

(A sixth folder of tiny files ran at 981 files/s with 16 readers and is left out.) The spread
between folders is as large as between reader counts; 16–32 readers move more MiB/s but not
clearly more files. The default stays at 8 (`--threads` changes it); a cleaner A/B on one folder
read twice cold would need a reboot between runs.

## Cache (ADR 0001)

SQLite in WAL mode, measured against redb with the real path keys:
[adr/0001-scan-cache-sqlite.md](adr/0001-scan-cache-sqlite.md).
