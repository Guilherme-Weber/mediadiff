# ADR 0005: The VLM may review every Variant matched only by geometry

- **Status:** Accepted
- **Date:** 2026-12-22
- **Supersedes:** the 40-inlier lock in the authority boundary of [ADR 0003](0003-local-vlm-review.md) (decision 2). The rest of that boundary stands.

## Context

ADR 0003 let the VLM move a geometry-only Variant when it had 16 to 39 matching points, and locked it
from 40 on. Matching points count what two images share, and a frame, logo or card template gives
more than 100. In a labeled sample of 37 locked pairs without pixel alignment, 12 were not
variants, with 42 to 159 points ([review](../review-2026-12.md)).

| 37 geometry-only pairs with 40 or more points | In the right queue | Variants lost |
| --- | ---: | ---: |
| Locked (before) | 25 | 0 |
| Reviewed by Qwen3.5-9B | 31 | 0 |

## Decision

1. A Variant without pixel alignment (`cell_err > 0.20` and `grad_cos < 0.50`, or not measured) can be
   refined at any inlier count. Green, Near-identical, pixel-aligned Variants and confirmed crops stay
   locked.
2. From 40 points on, the VLM can move the pair to Similar but never to Unrelated, the only queue left
   out of the active review.
3. These pairs are reviewed last, so stopping a run early keeps the more useful part.

## Consequences

- More work for the VLM: in a real scan of 78,117 images, 42,440 more pairs on top of 71,927 (59%).
  At 1.2 s per pair that is about 14 more hours if the whole queue is reviewed.
- The sample is small and is the one that revealed the problem. A larger, new one is pending.

## Rejected alternatives

- **A higher cut instead of none.** Errors go up to 159 points, and 37 pairs are too few to fit a cut.
- **Deterministic rules for frames and logos.** Each earlier adjustment of this kind caused new errors
  elsewhere, which is why the VLM review exists.
