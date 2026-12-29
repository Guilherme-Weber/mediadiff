# ADR 0009: Verification follows the links between images, and the app uses mimalloc

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Verification took 4 h 12 min of the 5 h 38 min of the [full scan](../full-library-scan.md). Three causes
were measured on real candidate pairs saved from that scan:

- **Repeated decoding.** Pairs were sorted by connected set and then by content hash. Sets larger than
  the thumbnail budget were cut at random places, and nothing was kept from one batch to the next: 6.9M
  decodes for 0.9M images.
- **Threads waiting for each other.** The Windows heap serializes blocks of 16 KiB and up, and every
  comparison allocates several. In the smaller sets 6 to 10 of the 16 threads did useful work.
- **Repeated conversion.** Image B was converted to Oklab again for every pair.

## Decision

1. Images are numbered by walking the links between them (breadth first, neighbors in path order), and
   pairs follow their later image. The images of a pair are then close together also inside a large set.
2. Thumbnails, keypoints and Oklab layers of the images that the next batch needs stay in memory. They
   all count in the budget, whose default goes from 512 MiB to 2 GiB (`--thumb-cache-mib`).
3. `mimalloc` is the global allocator of the app (MIT, statically linked, C code built by `cc`).

Verdicts must not change. Every measurement below compares them bit for bit.

## Result

Verification of saved pairs, default budget of each version:

| Set | Before | After | Decodes before | Decodes after |
| --- | ---: | ---: | ---: | ---: |
| 39,468 images, 355,688 pairs | 1,460 s | **586 s** | 303,007 | 114,916 |

With 2 GiB for both versions, so that every image is decoded once:

| Set | Before | After |
| --- | ---: | ---: |
| 5,733 images, 70,814 pairs | 33.0 s | 15.3 s |
| 3,860 images, 18,995 pairs | 48.1 to 53.2 s | 32.7 s |

`mediadiff scan` of one folder (7,680 images, 71,226 candidates), empty cache, two runs of each version:

| | Before | After |
| --- | ---: | ---: |
| Verification | 30.0 and 31.1 s | 15.5 and 15.4 s |
| Whole scan | 42.3 and 43.0 s | 29.0 and 26.6 s |
| Peak memory | 1.2 GiB | 1.9 GiB |

The JSON reports of the four runs are equal in every field.

The [full library](../full-library-scan.md) scanned again with the 1.5.0 build (empty cache, 8.54M candidates):

| | 1.4.1 | 1.5.0 |
| --- | ---: | ---: |
| Verification | 4 h 12 min | **2 h 07 min** |
| Whole scan | 5 h 38 min | **3 h 24 min** |
| Decodes in verification | 6.9M | 1.59M |
| Peak working set | 13.4 GiB | 17.4 GiB |

The larger budget and the allocator cost memory: the peak is 4 GiB higher. That fits the 32 GB machine it ran on; a 16 GB one was not tried.

## Rejected

- **Path order alone:** 1.97M simulated decodes. Linked images can be far apart in the listing.
- **A larger budget alone:** it does not help the threads, and the old order still cuts large sets at random.

## When to reopen

- A machine with little memory: `--thumb-cache-mib 512` brings back the old limit, with the same result.
- The Windows heap stops serializing these blocks, or `mimalloc` has a security advisory without a fix.
