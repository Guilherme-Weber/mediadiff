# ADR 0008: The scan keeps review sets, not every Yellow pair

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

The [full scan](../full-library-scan.md) of 1.17M images gave 8.08M Yellow alerts. The app shows them as
groups, one image with the images paired with it directly (a star, never a chain), and turned every
pair between two of those groups into a group of its own: 3.73M groups, of which only 159k were stars.
Building them also went through the whole alert list once per group, which would take hours at that size (estimated, not run).

Almost all of the excess links images of one set (animation frames, textures, icons) that are both
on review already. Three ways to cut it were tried on the saved alerts of that scan:

- **Join connected pairs into one set:** a single set of 341k images. Rejected.
- **At most K alerts per image:** K = 1 leaves 0.42M alerts and K = 5 1.6M, but it breaks a set of 60 frames into many
  small groups. Rejected.
- **Keep the stars whole, and of the other pairs only what adds something.** Adopted.

## Decision

1. For Variant and for Similar, the scan keeps the pairs that make up the stars (best-connected image
   first, one star per image) and the strongest pair of every image.
2. Always kept: Near-identical alerts, unmerged green links, and pairs whose pixels are as close as a
   Green pair (`cell_err <= 0.0206`). The last ones are mostly rotated copies: their cosine is low,
   so by strength alone 56 of these pairs were lost in the corpus below.
3. The other pairs are counted ("more only link images already on review", `yellow_omitted` in the
   JSON report). `--all-alerts` keeps them.
4. The app puts the pairs between two stars into more stars instead of one group each. An image can be
   in several groups, as before. Groups are found by file through an index.

## Result

The rule was applied to the saved alerts of the full scan. A later scan with 1.5.0 gave 1,146,929 alerts in 285,640 groups.

| Full library, alerts of the 1.4.1 scan | Before | After |
| --- | ---: | ---: |
| Yellow alerts | 8,083,347 | 1,134,410 |
| Groups to review | 3,731,315 | **284,009** (half of them are two images) |
| Session file | 8.4 GiB | 1.4 GiB |
| Opening the session | hours, estimated | 15 s, in the background |

New held-out corpus, 8,434 labeled pairs, scanned with and without `--all-alerts`:

| | All alerts | Review sets |
| --- | ---: | ---: |
| Yellow alerts | 42,113 | 18,497 |
| True copies shown together (Green or one review group) | 3,276 | 3,266 |
| Edited or similar pairs shown together | 3,381 | 3,364 |
| Images with no alert at all | same | same |

- Green groups are identical in both runs.
- 36 omitted pairs of the library that no group shows together were looked at, half of them with a cosine of 0.9 or more: none is a copy.
- Verification still takes the same time: the pairs are dropped after it.
- Sessions saved before this keep all their pairs.

## When to reopen

- A user misses a real copy because it was only counted. `--all-alerts` tells whether this rule hid it.
- 284k groups are still too many to go through one by one. The next step is to order or fold them by folder.
