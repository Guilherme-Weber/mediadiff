# ADR 0005: The VLM may review Variants matched only by geometry, except crops

- **Status:** Accepted, confirmed on a new sample on 2026-12-27; point 4 is narrowed by [ADR 0006](0006-weak-geometry-needs-matching-pixels.md)
- **Date:** 2026-12-22
- **Supersedes:** the 40-inlier lock in the authority boundary of [ADR 0003](0003-local-vlm-review.md) (decision 2). The rest of that boundary stands.

## Context

ADR 0003 let the VLM move a geometry-only Variant when it had 16 to 39 matching points, and locked it
from 40 on. Matching points count what two images share, and a frame, logo or card template gives
more than 100: some locked pairs were not variants, with up to 159 points
([review](../review-2026-12.md)).

Unlocking all of them fixed those pairs but broke real crops. Two labeled samples (37 pairs labeled
by the author of the review, 16 labeled blind by the maintainer) show that the aspect ratio tells the
two cases apart. With different ratios a strong match is nearly always a crop or zoom of one artwork.
With the same ratio, a match whose pixels do not line up is often a shared template.

| Pairs with 40 or more points, no pixel alignment | Pairs | Locked | All reviewed by Qwen3.5-9B |
| --- | ---: | ---: | ---: |
| Different aspect ratio | 38 | **35 right** | 32 right, 3 variants lost |
| Same aspect ratio | 15 | 6 right | **11 right**, 1 variant lost |

## Decision

1. A geometry-only Variant with 40 or more points can be refined only when the two images have the
   same aspect ratio (`cell_err` was measured) and the pixels do not align (`cell_err > 0.20` and
   `grad_cos < 0.50`). With different ratios it stays locked. Both parts together: 46 of 53 right,
   against 41 with everything locked and 43 with everything unlocked.
2. The VLM can move such a pair to Similar but never to Unrelated, the only queue left out of the
   active review.
3. These pairs are reviewed last, so stopping a run early keeps the more useful part.
4. From 16 to 39 points nothing changes: the VLM reviews the pair. Green, Near-identical,
   pixel-aligned Variants and confirmed crops stay locked.

## Consequences

- In a real scan of 78,117 images the VLM gets 8,597 more pairs on top of 71,927 (12%), about 3 hours
  at 1.2 s per pair.
- The split by aspect ratio was found in the same pairs that measure it, and one group has only 15.
  It needed a new sample, below.

## New sample (2026-12-27)

90 pairs drawn from the [full-library scan](../full-library-scan.md), at most one per pair of
folders, labeled by the author of the review before seeing any model answer. A pair where Variant and Similar are both
acceptable counts as right either way.

| Pairs with 40 or more points, no pixel alignment | Pairs | Locked | Reviewed by Qwen3.5-9B |
| --- | ---: | ---: | ---: |
| Different aspect ratio | 20 | 16 right | 17 right, no variant lost |
| Same aspect ratio | 70 | 41 right | **57 right**, 1 of 21 variants lost |

The rule stays. With the same ratio the review is a clear gain. With different ratios one pair of
difference is no reason to send them all to the VLM.

## Rejected alternatives

- **Unlock every geometry-only pair.** Loses 4 variants in the maintainer's 16 pairs and costs five
  times as many VLM calls.
- **A higher inlier cut.** Errors go up to 159 points and correct crops start at 42.
- **Send 16 to 39 points straight to Similar, without the VLM.** Right on 6 of 7 such pairs of one
  sample, but 6 of 11 are variants in the maintainer's two other labeled sets.
- **A new prompt.** See the [review](../review-2026-12.md): no wording gave a net gain on these pairs.
