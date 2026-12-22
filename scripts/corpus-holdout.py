"""Held-out corpus: fresh random sources that no threshold of the app was ever fitted on.

The Spike d corpus gave the green cuts, and later releases were checked on the same pictures. This
script draws new sources with another seed straight from a library (read-only: files are listed,
opened for reading and copied), builds the same variants with `corpus-build.py`, and labels edits
that changed nothing visible with the same rule as `corpus-noop.py` (kept in its own column, so
results can be reported with and without that relabeling).

Usage: python scripts/corpus-holdout.py <library> <out-dir> [--seed N] [--scale F] [--jobs N]
Writes `<out>/src`, `<out>/img` and `<out>/pairs.csv`. Score a scan with `corpus-score.py`.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import os
import pathlib
import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
HERE = pathlib.Path(__file__).parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


build, sources, evalpy = load("corpus-build"), load("corpus-sources"), load("corpus-eval")
EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
CAMERA = re.compile(r"(^|[\\_ ])(img|dsc|pxl|p)?_?\d{8}_\d{6}|\\(dcim|camera)\\", re.I)
# Same categories and counts as Spike d.
QUOTA = {"photo": 60, "photo_exif_rot": 6, "jpeg_web": 40, "webp": 10, "screenshot": 40, "png_alpha": 80,
         "png_opaque": 30, "tiny": 80, "gif_anim": 25, "png16": 15, "extreme_ar": 20}


def walk(root: str):
    stack = [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    if e.name.startswith("."):
                        continue
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif os.path.splitext(e.name)[1].lower() in EXTS:
                        yield e.path
        except OSError as err:
            print(f"skip folder: {err}")


def header(path: str) -> dict | None:
    try:
        with Image.open(path) as im:
            w, h = im.size
            bits = 16 if im.mode.startswith("I;16") or evalpy.png_bit_depth(open(path, "rb").read(32)) == 16 else 8
            return {"path": path, "fmt": im.format, "w": w, "h": h, "min": min(w, h), "ar": max(w, h) / max(1, min(w, h)), "bits": bits,
                    "alpha": im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info,
                    "animated": getattr(im, "n_frames", 1) > 1 if im.format in ("GIF", "WEBP") else False,
                    "orient": im.getexif().get(0x0112, 1) if im.format == "JPEG" else 1}
    except Exception:
        return None


def category(r: dict) -> str | None:
    name = r["path"].rsplit("\\", 1)[1]
    f, m = r["fmt"], r["min"]
    if max(r["w"], r["h"]) > 12000 or m < 8:
        return None
    if f == "GIF":
        return "gif_anim" if r["animated"] and m >= 32 else None
    if f == "PNG" and r["bits"] == 16:
        return "png16"
    if f == "JPEG" and r["orient"] not in (0, 1):
        return "photo_exif_rot"
    if f in ("PNG", "JPEG") and r["ar"] >= 5 and m >= 16:
        return "extreme_ar"
    if f == "PNG" and m < 64 and r["ar"] <= 4:
        return "tiny"
    if f == "WEBP":
        return "webp" if m >= 200 and not r["animated"] else None
    if f == "JPEG":
        if CAMERA.search(r["path"]) and m >= 1000:
            return "photo"
        return "jpeg_web" if m >= 300 else None
    if f == "PNG" and 64 <= m:
        if not r["alpha"] and m >= 400 and sources.SCREENSHOT_RE.search(name):
            return "screenshot"
        return ("png_alpha" if r["alpha"] else "png_opaque") if m <= 2000 else None
    return None


def rgba(p: pathlib.Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGBA"))


def noop(a: pathlib.Path, b: pathlib.Path, kind: str) -> bool:
    """The `corpus-noop.py` rule: under 0.05% of the pixels moved by more than 0.02 in Oklab."""
    if any(x in kind for x in ("crop", "rot", "first_frame", "8bit", "flatten", "orientation")):
        return False
    x, y = rgba(a), rgba(b)
    if x.shape != y.shape:
        return False
    if a.suffix == b.suffix == ".jpg":
        buf = io.BytesIO()
        Image.fromarray(x[..., :3]).save(buf, "JPEG", quality=90)
        x = np.asarray(Image.open(buf).convert("RGBA"))
    alpha = bool(x[..., 3].min() < 255 or y[..., 3].min() < 255)
    err = np.maximum.reduce([np.sqrt(((p - q) ** 2).sum(-1)) for p, q in zip(evalpy.lab_layers(x, alpha), evalpy.lab_layers(y, alpha))])
    return float((err > 0.02).mean()) < 0.0005


def make(job) -> list[dict]:
    out, sid, file, cat, i, seed = job
    src, d = out / "src" / file, out / "img" / sid
    d.mkdir(parents=True)
    rows = []
    try:
        vs = build.variants(cat, src, random.Random(f"{seed}-{sid}"), i)
    except Exception as e:
        print(f"skip {sid} {cat}: {e}")
        return rows
    for name, writer, (expected, klass) in vs:
        try:
            p = d / f"{name}.{writer(d / name)}"
            same_alpha = build.has_alpha(ImageOps.exif_transpose(Image.open(src))) == build.has_alpha(Image.open(p))
            if expected == "green" and not same_alpha:
                expected, klass = "yellow", "alpha_lost"
            rows.append({"a": f"src/{file}", "b": f"img/{sid}/{p.name}", "expected": expected, "class": klass, "kind": name, "category": cat,
                         "noop": int(expected == "yellow" and klass == "edited" and noop(src, p, name))})
        except Exception as e:
            print(f"fail {sid} {name}: {e}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("library")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    (a.out / "src").mkdir(parents=True, exist_ok=False)

    paths = sorted(walk(a.library))
    print(f"{len(paths)} files with an image extension", flush=True)
    rng.shuffle(paths)
    # Rare categories first in the queue, then the uniform random order.
    rare = [p for p in paths if CAMERA.search(p) or sources.SCREENSHOT_RE.search(p.rsplit("\\", 1)[1]) or p.lower().endswith((".webp", ".gif"))]
    first = set(rare[:4000])
    queue = rare[:4000] + [p for p in paths[:60000] if p not in first]
    want = {k: max(2, round(v * a.scale)) for k, v in QUOTA.items()}
    got: dict[str, list[dict]] = {k: [] for k in want}
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(queue), 1000):
            for r in ex.map(header, queue[i : i + 1000]):
                c = category(r) if r else None
                if c and len(got[c]) < want[c]:
                    got[c].append(r)
            if all(len(got[c]) >= want[c] for c in want) or i >= 24000:
                break
    print({c: len(v) for c, v in got.items()}, flush=True)

    jobs, by_cat = [], {}
    for cat, rs in got.items():
        for r in rs:
            sid = f"h{len(jobs):04d}"
            ext = {"JPEG": "jpg"}.get(r["fmt"], r["fmt"].lower())
            shutil.copyfile(r["path"], a.out / "src" / f"{sid}.{ext}")
            jobs.append((a.out, sid, f"{sid}.{ext}", cat, len(jobs) + 1, a.seed))
            by_cat.setdefault(cat, []).append((f"src/{sid}.{ext}", r))
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for rs in ex.map(make, jobs) for r in rs]

    # Unrelated sources of the same category, closest sizes first (hardest negatives) + random.
    for cat, ss in by_cat.items():
        pairs = [(x, y) for i, x in enumerate(ss) for y in ss[i + 1 :]]
        pairs.sort(key=lambda p: abs(p[0][1]["w"] - p[1][1]["w"]) + abs(p[0][1]["h"] - p[1][1]["h"]))
        n = 2 * len(ss)
        for x, y in pairs[:n] + rng.sample(pairs[n:], min(n, max(0, len(pairs) - n))):
            same = sources.pixels_equal(a.out / x[0], a.out / y[0])
            rows.append({"a": x[0], "b": y[0], "expected": "green" if same else "different", "class": "same_pixels" if same else "different",
                         "kind": "other_source", "category": cat, "noop": 0})
    with (a.out / "pairs.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(jobs)} sources, {len(rows)} pairs, {sum(r['noop'] for r in rows)} edits with no visible effect")


if __name__ == "__main__":
    main()
