"""Pairs a person calls "obviously the same picture" and a pixel rule may not: a slight zoom, a
contrast change, compression, and all of them together.

Usage: python scripts/corpus-obvious.py <image-list.txt> <out-dir> [--seed N]
Writes copies and edits to `<out>/img` and `<out>/pairs.jsonl` for `examples/pair_eval.rs`
(`label` is always `same_artwork_variant`). Sources are only read.
"""

import argparse
import json
import pathlib
import random

from PIL import Image, ImageEnhance, ImageOps


def zoom(im: Image.Image, f: float, rng: random.Random) -> Image.Image:
    w, h = im.size
    cw, ch = round(w * (1 - f)), round(h * (1 - f))
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    return im.crop((x, y, x + cw, y + ch)).resize((w, h), Image.LANCZOS)


def contrast(im: Image.Image, c: float, b: float = 1.0) -> Image.Image:
    return ImageEnhance.Brightness(ImageEnhance.Contrast(im).enhance(c)).enhance(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    d = a.out / "img"
    d.mkdir(parents=True)
    n = 0
    with (a.out / "pairs.jsonl").open("x", encoding="utf-8", newline="\n") as o:
        for i, p in enumerate(pathlib.Path(a.images).read_text(encoding="utf-8").splitlines()):
            rng = random.Random(f"{a.seed}-{i}")
            try:
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            except Exception as e:
                print(f"skip {i}: {e}")
                continue
            im.thumbnail((1600, 1600), Image.LANCZOS)
            src = d / f"{i:04d}.png"
            im.save(src)
            small = im.resize((max(1, im.width * 6 // 10), max(1, im.height * 6 // 10)), Image.LANCZOS)
            for kind, v, q in (
                ("zoom_3", zoom(im, 0.03, rng), 90),
                ("zoom_8", zoom(im, 0.08, rng), 90),
                ("contrast", contrast(im, rng.choice((0.88, 1.12))), 90),
                ("bright_contrast", contrast(im, 1.15, 0.93), 85),
                ("jpeg_30", im, 30),
                ("small_jpeg_60", small, 60),
                ("zoom_3_contrast_jpeg", contrast(zoom(im, 0.03, rng), rng.choice((0.9, 1.1))), 60),
                ("zoom_8_contrast_small_jpeg", contrast(zoom(small, 0.08, rng), rng.choice((0.9, 1.1))), 60),
            ):
                f = d / f"{i:04d}_{kind}.jpg"
                v.save(f, quality=q)
                o.write(json.dumps({"id": f"o{i:04d}_{kind}", "label": "same_artwork_variant", "kind": kind, "mode": "similar",
                                    "a": str(src.resolve()), "b": str(f.resolve())}) + "\n")
                n += 1
    print(f"{n} pairs")


if __name__ == "__main__":
    main()
