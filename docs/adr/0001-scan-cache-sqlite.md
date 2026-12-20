# ADR 0001: the scan cache is SQLite in WAL mode

Date: 2026-12-14. Status: accepted.

## Context

The first scan of the reference library reads about 1.17 million images from seek-bound HDDs (spike a: about
80 minutes). Every later scan must reuse that work: a file whose path, size and time did not
change is not read again, a file moved or renamed on its volume is found by its file id, and
later stages store their features per content hash, pipeline version and model id (v2 plan,
step 3). The scan writes as it goes, so an interrupted scan resumes, and Ctrl+C or a crash must
never leave a broken cache.

Candidates: SQLite in WAL mode (`rusqlite` 0.43 with the bundled SQLite) and `redb` 5.0.1 (pure
Rust, copy-on-write B-trees). Both are ACID.

## Measurement

`examples/cache_bench.rs` (feature `bench-cache`) runs the same schema and work on both stores
with the **real path keys** of the library (the 1,324,337 rows of the spike 0 inventory): one
row of 73 bytes per path plus a secondary index by `(volume, file id)`. Durability: SQLite
`synchronous = NORMAL` (WAL), redb `Durability::Immediate`. SSD `D:`, release build. Raw output:
`bench/cache/run{1,2,3}.md` (out of git).

| Step | redb, batch 5k | SQLite, batch 5k | redb, batch 20k | SQLite, batch 20k |
| --- | ---: | ---: | ---: | ---: |
| Insert 1.32M rows (one commit per batch) | 27.8–29.2 s | 44.6–47.0 s | 19.9 s | 32.7 s |
| Reopen | 0.01 s | 0.00 s | 0.01 s | 0.00 s |
| Look up all 1.32M keys in listing order | 0.94 s | 1.17 s | 0.92 s | 1.17 s |
| 10,000 lookups by file id | 0.07 s | 0.11 s | 0.07 s | 0.11 s |
| Update 1% (13,244 rows) | 0.6–0.8 s | 0.74 s | 0.40 s | 0.87 s |
| Prune 10% of the largest folder (56,870 rows) | 1.6–2.7 s | 3.1–4.1 s | 2.1 s | 2.8 s |
| File size | 1,040 MiB (408 after a 12 s compaction) | 454 MiB | 1,055 MiB (408) | 454 MiB |

## Decision

**SQLite in WAL mode.** redb is faster in every step, but by seconds against a first scan of
about 80 minutes and a second scan dominated by the listing: speed does not decide. What does:

- **A stable file format.** The cache lives for months; SQLite reads its files across every
  version, while redb changed its file format between major versions (a format change means a
  full 80-minute rescan, or a migration to write).
- **Half the disk without maintenance**: 454 MiB against about 1 GiB for redb until a
  compaction, which needs exclusive access and 12 s.
- **Queries and tooling**: the features table (Stage 2 on) and the saved review session
  (Stage 5) are easier to query, inspect and repair with SQL and the `sqlite3` tool.
- WAL with `synchronous = NORMAL` keeps the file consistent after a crash or Ctrl+C (a power
  loss can drop the last commits, which only means reading those files again).

redb: **measured, not adopted**.

Settings: batches of 5,000 rows (one transaction each); `busy_timeout` 5 s;
`PRAGMA application_id` = `0x6D646966` ("mdif"), checked read-only before anything is written
(an existing file without it, such as another program's database, is refused untouched); a
`meta` table with the layout version (another version is refused, never migrated in place); a
checkpoint (`wal_checkpoint(TRUNCATE)`) at the end of each scan so the cache is one file at rest.
The cache may not be inside a scanned folder.

## Consequences

- The build compiles the bundled SQLite (C, through `cc`). Note (2026-12-15, Stage 3): the crate
  later switched from `crt-static` to the dynamic MSVC CRT (`/MD`) to match prebuilt ONNX Runtime
  binaries (`docs/stage3-embed-knn.md`); bundled SQLite compiles cleanly under `/MD` as well.
- One cache file per user (default `%LOCALAPPDATA%\mediadiff\cache.sqlite`, `--cache` to choose).
- `PRAGMA foreign_keys = ON` is enabled per connection and `PRAGMA optimize` runs before
  `wal_checkpoint(TRUNCATE)`.

## Reopen when

- a later stage needs much higher write rates than one batch per few seconds (for example
  features of every image rewritten on each scan), or
- SQLite becomes the bottleneck of a scan in a measurement.
