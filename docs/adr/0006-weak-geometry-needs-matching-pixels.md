# ADR 0006: A weak geometric match must also match in pixels

- **Status:** Accepted
- **Date:** 2026-12-27
- **Supersedes:** point 4 of the decision in [ADR 0005](0005-vlm-reviews-geometry-only-variants.md) for the pairs this check refuses. The rest stands.

## Context

From 16 matching points on, a pair without pixel alignment goes to Variant. With 16 to 39 points most
such pairs are not variants: the points sit on a shared frame, logo, icon outline or game menu. The
VLM fixes some of them and leaves many, and no prompt wording helped
([review](../review-2026-12.md)). Without the VLM, all of them stay in Variant.

The points also say how one image lies over the other. The area both share can then be compared
directly: 12 x 12 cells, each correlated within a shift of 3 of its 14 px. The signal is the share of textured cells
that agree (correlation of 0.6 or more), the lower of the whole area and its central half, so
that a frame around two different pictures scores low.

It was measured on 74 earlier labeled pairs and 68 new ones with 16 to 39 points, leaving out pairs
where both answers are acceptable. The new ones come from the [full scan](../full-library-scan.md) and
were labeled before any measurement or model answer was seen. Chance that a variant scores above a
non-variant:

| Signal | Earlier pairs | New pairs |
| --- | ---: | ---: |
| Number of matching points | 0.61 | 0.68 |
| Extent of the image the points cover | 0.62 | 0.69 |
| **Share of the common area that agrees** | **0.85** | **0.83** |

## Decision

1. A match with 16 to 39 points, no pixel alignment and no rotation counts as geometric proof only when
   at least **0.35** of the common area agrees. Otherwise the pair goes to Similar, unless its
   SSCD cosine is 0.90 or more.
2. The VLM can move a refused pair to Unrelated but not back to Variant. Asked about 65 of them, it
   answered Variant 14 times; 8 were wrong and the other 6 were pairs where Similar is right too.
3. The cut was chosen on the earlier pairs, as the one with most right answers that loses at most one
   more variant, and then applied to the new ones.

| Pairs with 16 to 39 points in the right queue | Before | After | Variants lost |
| --- | ---: | ---: | ---: |
| Earlier pairs, no VLM | 30 / 82 | **57 / 82** | 0 -> 2 |
| Earlier pairs, reviewed by Qwen3.5-9B | 57 / 82 | **63 / 82** | 1 -> 2 |
| New pairs, no VLM | 24 / 80 | **44 / 80** | 0 -> 0 |
| New pairs, reviewed by Qwen3.5-9B | 47 / 80 | **52 / 80** | 0 -> 0 |

## Consequences

- The gain is largest without the VLM. With it, 25 of the 80 new pairs still end in Variant by mistake.
- A lost variant is still listed, in Similar. Green groups cannot change: the check only runs on pairs
  already refused as duplicates.
- Sessions saved before this version keep their verdicts, because they do not hold the measure.

## Rejected alternatives

- **A higher cut.** 0.60 gets 61 of the new pairs right with the VLM but loses 4 of their 12 variants.
- **The same check from 40 points on.** With the VLM it changes 57 of 70 new pairs to 58 and loses one
  more variant. ADR 0005 already covers them.
- **Letting the VLM promote a refused pair.** See point 2.
