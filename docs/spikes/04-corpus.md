# Spike d: labeled corpus, confusion matrices and Czkawka

Date: 2026-12-14. Scripts: `scripts/corpus-sources.py` (pick and copy sources),
`scripts/corpus-build.py` (variants and labels), `scripts/corpus-eval.py` (features, embeddings,
pair signals, layered verification), `scripts/corpus-noop.py` (label check),
`scripts/corpus-report.py` (thresholds and matrices). Raw output (out of git):
`bench/corpus-report.md`, `bench/corpus-scored.csv`, `bench/corpus-*.log`. Corpus:
`D:\mediadiff-test\corpus` (7 GB, copies only; `F:\USER` was only read).

## Corpus

**Sources: 1,077 files copied from the library**, picked from the spike 0 inventory in the
library's own proportions (most of it is PNG, alpha and sprites, not photos), plus 55 synthetic
pictures (documents, flat backgrounds). One folder of explicit content was excluded from sampling.

| Source category | Files | What |
| --- | ---: | --- |
| PNG with alpha (64 px or more) | 80 | game assets, artist packs |
| sprites under 64 px | 80 | PNG, mostly alpha |
| camera photos | 60 + 6 | JPEG from the phone folders; 6 with an EXIF orientation |
| other JPEG | 40 | wallpapers, covers, Steam |
| screenshots | 40 | PNG, game and desktop captures |
| opaque PNG | 30 | textures, UI |
| animated GIF | 25 | `Loops` |
| extreme aspect ratio (5:1 or more) | 20 | banners, strips |
| 16-bit PNG | 15 | |
| WebP | 10 | phone |
| real pairs (both sides copied) | 671 | see below |

**Images: 8,719** (4,594 PNG, 2,857 JPEG, 751 WebP, 277 AVIF, 181 BMP, 59 GIF). **Pairs: 9,315**
after dropping 8 with a decode error and the pairs of one source that is a single flat color
(every crop, turn and mirror of it is the same picture). Split by source path hash into train
(4,369) and test (4,541): **every threshold below is fitted on train and reported on test**. The
405 pairs whose two images fall in different splits (unrelated sources paired before the builder
learned not to) are left out of both, so no test source is seen in training.

| Expected | Class | Pairs | Made from |
| --- | --- | ---: | --- |
| green | exact | 80 | byte copy |
| green | same pixels | 1,041 | PNG/BMP/lossless WebP re-save, JPEG with metadata segments removed (coded data untouched), EXIF orientation the viewer undoes, real pixel-equal pairs of the library |
| green | re-encoded | 3,152 | JPEG q50/75/95, WebP q80/q90, AVIF q60, downscale to 75/50/25%, nearest-neighbor 2x/4x of sprites, WhatsApp-like (1600 px, q70, 4:2:0) and Telegram-like (1280 px, q87), pairs of two re-encodes, rotated pixels + EXIF 6 |
| green | edit with no visible effect | 111 | see "Labels" |
| yellow | edited | 4,088 | crop 5/10/20%, rotation 90/180 and mirror in the pixels, saturation + brightness, hue 20/60, watermark, pasted patch (8% and 20% of the side), one line of text replaced, alpha changed or flattened on white/black, 16 to 8 bits, animated to first frame |
| yellow | similar | 53 | camera bursts (consecutive captures, same scene), near-flat pictures of close colors |
| different | | 599 | other sources of the same category (same size first), screenshots of the same game, document pages with other text, flat pictures of other colors |
| near | | 191 | real SSCD nearest neighbors (cosine bands 0.8 to 1) and neighbor sprites that are not pixel-equal: not labeled by construction, reported apart, every green verdict on them reviewed by eye |

Bursts: the library's camera JPEGs carry no EXIF time (they are exports), so consecutive
captures come from the names (timestamp `IMG_20230312_183654048`, at most 3 s apart, or a camera
counter 1 apart) and are kept when their 32 px thumbnails correlate (same scene). Selecting by
similarity makes this set harder, not easier.

### Labels: what construction got wrong

A label by construction is not always the truth; four corrections, all documented in the scripts:

1. **Alpha by color key.** RGB PNGs with a `tRNS` color key have alpha; the builder treated them
   as opaque and labeled their JPEG/BMP conversions green. The scorer relabels any "green" pair
   whose alpha usage differs as yellow (`+alpha_lost`, 35 pairs); the builder now checks `tRNS`.
2. **Edits that did nothing.** A hue shift on a gray picture, a pixel edit inside a transparent
   area, a patch copied over a flat area, a mirror of a symmetric sprite, an orientation tag the
   decoder ignores: identical decoded pixels are the same picture, green by definition (81
   pairs). Edits whose effect is under one JND (fewer than 0.05% of the pixels moved by more than
   0.02 in Oklab, measured against the source passed through the same encoder) are relabeled
   green too (30 pairs: hue 21, patch 5, color 4).
3. **Real duplicates hiding in "different" pairs.** Two "random" photo pairs and two "bursts"
   are the same picture saved twice in the library (checked on a contact sheet).
4. **Real neighbors.** 7 "near" pairs are called green by the layered check; on a contact sheet
   all 7 are the same picture (sprite sheets, normal maps, flat fills).

## Single signals

AUC (all pairs) and **false green on test when the cut is set on train to keep 95% / 80% of the
greens**, without and with the attribute check first (animation, alpha, 16 bits never green):

| Signal | AUC green vs rest | AUC yellow vs different | AUC green, extreme aspect | FG @95% | FG @80% | FG @95% + attributes | FG @80% + attributes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pHash 256, as is | 0.952 | 0.801 | 0.878 | 24.2% | 7.4% | 22.3% | 5.7% |
| dHash 256, as is | 0.870 | 0.806 | 0.746 | 42.4% | 27.7% | 39.0% | 25.7% |
| pHash 256, best of 8 orientations | 0.822 | 0.953 | 0.665 | 50.9% | 31.0% | 48.9% | 29.3% |
| dHash 256, best of 8 orientations | 0.699 | 0.927 | 0.550 | 68.2% | 54.6% | 64.7% | 52.1% |
| SSCD, squash | 0.870 | **0.961** | 0.791 | 75.8% | 24.2% | 72.8% | 22.8% |
| SSCD, letterbox | 0.887 | 0.960 | 0.871 | 67.3% | 18.6% | 64.9% | 17.2% |
| DINOv2 ViT-S, squash | 0.876 | 0.942 | 0.778 | 68.0% | 24.9% | 63.7% | 23.4% |
| DINOv2 ViT-S, letterbox | 0.888 | 0.936 | 0.854 | 64.1% | 19.9% | 60.1% | 18.5% |
| DINOv2 ViT-B, squash | 0.866 | 0.948 | 0.759 | 66.6% | 27.6% | 62.7% | 26.0% |
| DINOv2 ViT-B, letterbox | 0.879 | 0.943 | 0.851 | 64.1% | 22.6% | 60.2% | 21.1% |

AUC with mid-ranks for ties. Even at 80% green recall every signal lets 6 to 55% of the edited,
similar and different pairs through as green: some edits and attribute changes (mirror of a
near-symmetric sprite, 16 to 8 bits, first frame, a flattened alpha that was almost opaque) are
as close as the closest re-encodes.
**No single threshold on any hash or embedding can draw the green line**, at any useful recall;
the 8-orientation hashes are worse for green (a mirror becomes a match) and better for "related"
(yellow vs different).

## Layered verification

What `scripts/corpus-eval.py` implements (`pair_signals`) and the report fits:

1. Exact bytes; then **attributes that block green**: animated vs still or another frame count,
   alpha used on one side only, 16 bits vs 8 (palette bit packing of 1/2/4 bits is not precision).
2. **Same pixels**: SHA-256 of the premultiplied RGBA at native resolution after the EXIF
   orientation, all frames (premultiplied, so the color under fully transparent pixels does not
   count: encoders change it freely).
3. **Orientation** from the 8-orientation pHash + dHash, only among orientations the aspect ratios
   allow; a turn or mirror in the pixels caps the pair at yellow.
4. **Same frame** (aspect ratios within 2%): both 512 px thumbnails resampled to the smaller size
   (one octave below when the sizes differ, so resampling filters stop mattering), micro-aligned
   by +-1 px, Oklab error over black and over white when there is alpha; **worst cell** (a 16x16
   grid on the shorter side, the last row and column flush with the edges) of the mean error and
   of the mean signed difference (bias), the worse of the two backgrounds.
5. **Branch under 64 px**: native pixels (integer upscales reduced by box), per-pixel maximum and
   mean error, no thumbnail.
6. **Crop registration**: normalized cross-correlation through FFT over 16 scales at 160 px, then
   the Oklab check on the matched region. It only explains a yellow (crop); it never makes green.
7. Yellow vs different: the embedding cosine (or the hash distance) above a cut fitted on train.

Green rule fitted on train (largest green recall with zero train false green; 8 candidate metric
pairs tried for the regular branch, 3 for the tiny one):

- regular: **worst-cell mean error <= 0.021 and worst-cell bias <= 0.0028** (Oklab);
- under 64 px: **per-pixel maximum <= 0.0032** (the fitted mean cut is inactive), that is, same
  pixels in practice.

**Layered verification, yellow/different by SSCD (letterbox), test split:**

| expected \ predicted | green | yellow | different | total |
| --- | ---: | ---: | ---: | ---: |
| green | 1,070 | 1,186 | 1 | 2,257 |
| yellow | **1** | 2,057 | 13 | 2,071 |
| different | **0** | 50 | 110 | 160 |
| near | 2 (same picture by eye) | 51 | 0 | 53 |

**False green 1 of 2,231 (0.04%) on test, 1 of 4,740 (0.02%) on all pairs**, green recall 47.4%
(48.6% on all pairs). The false green is a saturation + brightness edit of a white symbol on a
transparent background: only anti-aliased edge pixels move (max 0.085), invisible. No visible
edit, crop, turn, watermark, text change, alpha change, bit-depth change or first frame became
green.

Green recall by kind (all pairs): same pixels, exact, metadata strip, lossless re-saves and
pixel-equal real pairs **100%**; EXIF rotation + q95 89%; JPEG q95 67%; integer sprite upscales
92%; downscale 75/50/25% 42/35/16%; JPEG q75 34%; Telegram-like 43%, WhatsApp-like 17%; WebP q80
31%; JPEG q50 5%; AVIF q60 4%. Everything else lands in yellow ("review"); one sprite downscaled
to 25% is the only green called different.

Yellow vs different, test split. "Fitted" uses cuts fitted on train (the matrix above);
"best cut" is the fewest errors any cut on test reaches (yellow and different pairs, letterbox),
an upper bound that takes the fitting noise out:

| Similarity for yellow vs different | yellow → different (fitted) | different → yellow (fitted) | errors, best cut (of 2,245) |
| --- | ---: | ---: | ---: |
| pHash, 8 orientations | 35 | 107 | |
| SSCD, squash | 12 | 48 | 48 |
| SSCD, letterbox | 13 | 50 | 46 |
| SSCD + DINOv2 ViT-S, letterbox | 2 | 27 | 22 |
| SSCD + DINOv2 ViT-B, letterbox | 3 | 23 | 24 |
| DINOv2 ViT-S alone, squash | 4 | 25 | |

Candidate generation (would the pair be proposed at all?), all pairs; exact bytes and same pixels
count as proposed (their hashes find them):

| Proposal rule | green | yellow | labeled "different" proposed | green, extreme aspect | yellow, extreme aspect |
| --- | ---: | ---: | ---: | ---: | ---: |
| SSCD squash >= 0.8 | 94.6% | 76.2% | 5.8% | 91.3% | 73.3% |
| SSCD letterbox >= 0.8 | 95.8% | 75.8% | 5.3% | 100.0% | 72.2% |
| SSCD letterbox >= 0.7 or pHash8 <= 48 | 99.9% | 94.6% | 6.3% | 100.0% | 91.7% |
| SSCD squash >= 0.5 or pHash8 <= 48 | 99.9% | 97.5% | 9.0% | 100.0% | 94.9% |
| SSCD letterbox >= 0.5 or pHash8 <= 48 | 99.9% | 97.4% | 9.2% | 100.0% | 93.9% |

Cost per pair (Python/NumPy, one thread; scoring ran on 14 processes): exact and attributes
0.00 ms, 8-orientation hashes 0.15 ms, same-frame check 164 ms (p95 384), registration 172 ms
(p95 419). Per image: decode 198 ms (p95 1.3 s, 12 MP photos and AVIF), 512 px thumbnail 34 ms,
hashes 14 ms.

## Czkawka CLI 12.0.2 on the same corpus

Official `windows_czkawka_cli.exe` (GitHub `qarmin/czkawka`, release 2026-09-09, 48.7 MB,
SHA-256 `eb7c2009d2dd49cf5202acbd65370caece0a3f819b9515e727cedb1ec088ed1a`), run only on the
copies, cache and config redirected to `D:\mediadiff-test\tools\czkawka-home`, `-m 1` so sprites
are included (the default skips files under 16 KiB). It does not read AVIF or animated GIF here
(8,383 of 8,719 files). One level: a pair in the same group counts as green.

| Settings | groups | largest | green recall | false green | edited/similar → green | different → green | near → green |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| the user's Krokiet preset: Mean, hash 16, Lanczos3, similarity 10 | 852 | 60 | 66.4% | **32.1%** (1,521) | 1,489 | 32 | 96 |
| CLI default: Gradient, hash 16, Nearest, 5 | 639 | 37 | 34.8% | **23.8%** (1,127) | 1,127 | 0 | 38 |
| default + mirror/flip/rotate invariance | 542 | 283 | 45.4% | **56.3%** (2,670) | 2,654 | 16 | 59 |
| Gradient, hash 8, 5 | 951 | 32 | 50.8% | **34.1%** (1,618) | 1,616 | 2 | 103 |

Its false greens are the edits the plan expected: watermark, pasted patch, color and hue, alpha
changed or flattened, text replaced, crop 5%, 16 to 8 bits, first frame, flat pictures of other
colors, other document pages; with invariance on, every mirror and turn too. Groups also chain
unrelated sources (25 to 122 groups per run). **The layered check turns 24-56% false green into
0.02%**; Czkawka's higher green recall with the user's preset is the same threshold that lets a
third of the edits through.

## Conclusions

1. **Green is a pixel decision.** Hashes and embeddings only propose candidates and split yellow
   from different. Stage 4 implements steps 1-6 above; the green rule is "exact, or same pixels,
   or same frame with worst-cell Oklab error <= 0.021 and worst-cell bias <= 0.0028, with no
   blocking attribute and no turn"; under 64 px only same pixels (and integer upscales) are green.
   These cuts are the starting values for Stage 4, to be re-fitted on this corpus when the Rust
   implementation exists (`corpus-report.py` already fits them).
2. **Precision costs recall, as the user asked.** About half of the lossy re-encodes (JPEG q50-75,
   AVIF, WebP, chat apps, big downscales) end in yellow, because a hue or color edit on a
   low-saturation picture moves the pixels less than JPEG q50 does. They still show up, as
   "review", with the reason. Stage 4 can raise green recall only with a signal that tells codec
   noise from a coherent edit better than the cell bias and the global bias did here (tried:
   no gain); this corpus is the test for any such idea.
3. **The worst cell must cover the whole picture.** A grid that dropped the last partial row of
   cells hid a text edit at the bottom of a screenshot (found and fixed during the spike).
4. **Attribute checks are not optional:** alpha by `tRNS`, 16 bits, animation and EXIF orientation
   produced the closest non-green pairs of the corpus.
5. **DINOv2: not adopted for v1.** It never changes green. For yellow vs different it halves the
   errors (best cut on test: 46 of 2,245 with SSCD alone, 22 with ViT-S, 24 with ViT-B), that is
   from 2.0% to 1.0% of the pairs, at the cost of a second model and its GPU time (ViT-S 536-599
   images/s on DirectML). The gain is real but small next to the yellow pile the user reviews
   anyway, and most of it is unrelated pairs shown as "review". ViT-B gains nothing over ViT-S.
   Revisit with ViT-S (letterbox) if users report missed "similar" alerts or noisy yellows.
6. **Letterbox, not squash**, for the embedding: where the embedding works (proposing candidates),
   SSCD >= 0.8 finds 100% of the extreme aspect ratio greens with letterbox against 91.3% with
   squash, and the green AUC on those pairs rises from 0.79 to 0.87; yellow vs different is
   unchanged (AUC 0.961 vs 0.960, best-cut errors 48 vs 46). Pad with the ImageNet mean.
7. **Candidates: SSCD >= 0.5 or best-of-8 pHash <= 48** keeps 99.9% of the greens and 97.4% of
   the yellows; the exact neighbor search of spike c returns them.
8. **Cost**: the pixel check is the expensive step (two 512 px Oklab images and 9 shifts per pair
   in NumPy). Stage 4 caches 256-512 px Oklab thumbnails per image, runs the cheap steps first
   (exact, attributes, same pixels, orientation), and runs registration only to explain a yellow
   (lazily, for the UI).
