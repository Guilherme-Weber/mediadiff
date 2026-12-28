# Architecture Decision Records

Each record captures a measured technical choice, rejected alternatives, and the trigger that justifies reopening it. Accepted records are never edited to reverse a decision; a new record supersedes the old one.

| ADR | Title | Status | Date |
| --- | --- | --- | --- |
| [0001](0001-scan-cache-sqlite.md) | The scan cache is SQLite in WAL mode | Accepted | 2026-12-14 |
| [0002](0002-ui-gpui.md) | Migrate the desktop UI from Slint to GPUI Kit | Accepted | 2026-12-16 |
| [0003](0003-local-vlm-review.md) | Optional local VLM review for Yellow alerts via OpenAI-compatible HTTP | Accepted; model choice superseded by 0004, 40-inlier lock by 0005 | 2026-12-18 |
| [0004](0004-default-vlm-model.md) | Qwen3.5-9B is the default local VLM | Accepted | 2026-12-22 |
| [0005](0005-vlm-reviews-geometry-only-variants.md) | The VLM may review Variants matched only by geometry, except crops | Accepted; narrowed by 0006 | 2026-12-22 |
| [0006](0006-weak-geometry-needs-matching-pixels.md) | A weak geometric match must also match in pixels | Accepted | 2026-12-27 |
| [0007](0007-green-checks-the-worst-pixel.md) | Green also checks the worst pixel, border included | Accepted | 2026-12-27 |
| [0008](0008-yellow-review-sets.md) | The scan keeps review sets, not every Yellow pair | Accepted | 2026-12-27 |
| [0009](0009-verification-order-and-allocator.md) | Verification follows the links between images, and the app uses mimalloc | Accepted | 2026-12-28 |
