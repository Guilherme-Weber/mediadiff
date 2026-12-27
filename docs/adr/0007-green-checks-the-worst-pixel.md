# ADR 0007: Green also checks the worst pixel, border included

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

A re-encoded pair is Green when its worst cell differs by at most 0.0206 on average, with a bias of at
most 0.00276 (Oklab, up to 512 px). A cell is 1/16 of the shorter side, so a change of a few pixels
fades in its mean. The [full scan](../full-library-scan.md) showed the result: two sprites of one character,
one serious and one smiling, in the same Green group. Green groups enter bulk actions, so this can cost the user a
different picture. The labeled corpora never showed it, because their edits are larger.

A second hole had the same effect. The comparison leaves out a border of 2 pixels to allow for a shift
of one pixel, and nothing else looked at it. Two icon sheets with their icons on the first rows, one
in color and one in white, had an error of exactly zero.

Pairs were drawn from the 11,235 re-encoded ones of that scan, by band of worst-pixel error, and
labeled by looking at them with no measurement shown. The second sample was drawn after the cut was
chosen, between 0.10 and 0.30.

| Rule, on top of the current one | Different pairs refused (of 32) | True copies refused (of 79) |
| --- | ---: | ---: |
| Local-change test that Near-identical already uses | 28 | 16 |
| Worst pixel below 0.20 | 27 | 14 |
| **Worst pixel below 0.16** | **31** | 24 |
| Worst pixel below 0.12 | 31 | 38 |

The 32nd is the icon sheet, which only the border check catches. The samples hold many more pairs near the cut than a library does, so the last column overstates the cost.

## Decision

1. Green also needs a worst pixel below **0.16** (`DEFAULT_GREEN_PIXEL_MAX`). The tiny-image rule, for a shorter
   side under 64 px, already had a stricter one.
2. The worst pixel now covers the border, at the shift the comparison chose. The other metrics do not change.
3. A pair that only this rule refuses is never Near-identical, because that queue has automatic
   selection too. It goes to Variant, or to Similar when nothing else ties the two images.

## Result

| Measured on | Before | After |
| --- | ---: | ---: |
| Different pairs in Green, first sample (32) | 32 | **0** |
| Different pairs in Green, second sample (6) | 6 | **1** |
| True copies in Green, second sample (38 that the old rule accepts when measured alone) | 38 | 28 |
| Green recall, new held-out corpus (3,334 pairs) | 56.81% | 56.57% |
| False green, same corpus (4,992 pairs) | 0.10% | 0.10% |
| Re-encoded links, six real folders (33,463 files) | 266 | 169 |
| Yellow alerts, same folders | 151,532 | 154,148 |

- No exact or same-pixels group was split, and every separated pair stays reachable through an alert.
- Verification time does not change (19 s on three folders).
- The pair left in Green is a game gauge whose edge has another shade of gray (0.13).
- True copies between lossless files with a few retouched pixels go to Variant. They need a look
  anyway: something in them was edited.

## When to reopen

- A false green with a worst pixel under 0.16 that a user would mind losing.
- Copies refused often in ordinary photo folders: only 38 of the 4,406 pairs with a lossy file in the full scan reach 0.16.
