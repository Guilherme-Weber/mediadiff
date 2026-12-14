"""Spike d, step 1: pick corpus sources from the library inventory and copy them.

Reads `bench/inventory/inventory.csv` (spike 0) and the 100k SSCD vectors of spike c
(`D:\\mediadiff-test\\embed`), picks sources per category in the proportions the library
really has (mostly PNG, alpha, sprites under 64 px, animated GIFs, few photos), plus real
pairs (camera bursts, screenshots of the same game, neighbor sprites, SSCD nearest neighbors),
and **copies** them to `<out>/src`. The library is only read: files are opened read-only and
never touched otherwise.

Usage: python scripts/corpus-sources.py <inventory.csv> <embed-dir> <out-dir>
Writes `<out>/sources.csv` and `<out>/real_pairs.csv`.
"""

from __future__ import annotations

import csv
import hashlib
import pathlib
import random
import re
import shutil
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

SEED = 20261214
# Folders never sampled: explicit content the spike author would have to look at.
EXCLUDED = ("\\hentai\\",)
CAMERA_DIRS = ("\\pictures\\celular\\", "\\pictures\\eu e amigos\\")
SCREENSHOT_RE = re.compile(r"(screenshot|captura de tela|^\d+_\d{14}_\d+\.png$)", re.I)


def load_inventory(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kind"] not in ("jpeg", "png", "gif", "webp", "bmp") or r["error"]:
                continue
            low = r["path"].lower()
            if not low.startswith("f:\\user\\") or any(e in low for e in EXCLUDED):
                continue
            w, h = int(r["width"] or 0), int(r["height"] or 0)
            if w == 0 or h == 0 or w > 20000 or h > 20000:
                continue
            r["w"], r["h"] = w, h
            r["low"] = low
            r["min"] = min(w, h)
            r["ar"] = max(w, h) / min(w, h)
            rows.append(r)
    return rows


STAMP_RE = re.compile(r"(\d{8})_(\d{6})(\d{0,3})")
COUNTER_RE = re.compile(r"^(.*?)(\d+)(\.jpe?g)$", re.I)


def capture_key(name: str) -> tuple[str, float] | None:
    m = STAMP_RE.search(name)
    if m:
        d, t, ms = m.groups()
        secs = int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:6]) + (int(ms) / 1000 if ms else 0)
        return ("t:" + d, secs)
    m = COUNTER_RE.match(name)
    if m:
        return ("n:" + m.group(1).lower(), float(m.group(2)))
    return None


def thumb(path: str) -> np.ndarray | None:
    try:
        with Image.open(path) as im:
            im.draft("L", (64, 64))
            g = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
            g -= g.mean()
            n = np.linalg.norm(g)
            return g / n if n > 0 else None
    except Exception:
        return None


def find_bursts(rows: list[dict], rng: random.Random, want: int = 40) -> list[tuple[dict, dict]]:
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] != "jpeg" or r["min"] < 600 or not any(c in r["low"] for c in CAMERA_DIRS):
            continue
        k = capture_key(r["low"].rsplit("\\", 1)[1])
        if k:
            groups[(r["low"].rsplit("\\", 1)[0], k[0], r["w"], r["h"])].append((k[1], r))
    cand = []
    for (_, kind, _, _), g in groups.items():
        g.sort(key=lambda x: x[0])
        gap = 3.0 if kind.startswith("t:") else 1.0
        cand += [(a, b) for (ka, a), (kb, b) in zip(g, g[1:]) if 0 < kb - ka <= gap and a["size"] != b["size"]]
    rng.shuffle(cand)
    out = []
    for a, b in cand[:1500]:
        ta, tb = thumb(a["path"]), thumb(b["path"])
        if ta is None or tb is None or float(ta @ tb) < 0.85:
            continue
        if pixels_equal(pathlib.Path(a["path"]), pathlib.Path(b["path"])):
            continue
        out.append((a, b))
        if len(out) >= want:
            break
    print(f"bursts: {len(out)} of {len(cand)} consecutive captures")
    return out


def pixels_equal(a: pathlib.Path, b: pathlib.Path) -> bool:
    try:
        with Image.open(a) as ia, Image.open(b) as ib:
            if ia.size != ib.size:
                return False
            return np.array_equal(np.asarray(ia.convert("RGBA")), np.asarray(ib.convert("RGBA")))
    except Exception:
        return False


def main() -> None:
    inv, embed_dir, out = (pathlib.Path(a) for a in sys.argv[1:4])
    rng = random.Random(SEED)
    rows = load_inventory(inv)
    by_path = {r["path"]: r for r in rows}
    print(f"{len(rows)} candidate images")

    def pick(pred, n):
        pool = [r for r in rows if pred(r)]
        rng.shuffle(pool)
        return pool[:n]

    def folder(r):
        return r["low"].rsplit("\\", 1)[0]

    singles: list[tuple[str, dict]] = []
    cam = lambda r: any(c in r["low"] for c in CAMERA_DIRS)  # noqa: E731
    singles += [("photo", r) for r in pick(lambda r: r["kind"] == "jpeg" and cam(r) and r["min"] >= 1000 and r["orientation"] in ("", "1"), 60)]
    singles += [("photo_exif_rot", r) for r in pick(lambda r: r["kind"] == "jpeg" and r["orientation"] not in ("", "1"), 6)]
    singles += [("jpeg_web", r) for r in pick(lambda r: r["kind"] == "jpeg" and not cam(r) and r["min"] >= 300, 40)]
    singles += [("webp", r) for r in pick(lambda r: r["kind"] == "webp" and r["min"] >= 200 and r["animated"] != "1", 10)]
    singles += [("screenshot", r) for r in pick(lambda r: r["kind"] == "png" and r["alpha"] == "0" and r["min"] >= 400 and SCREENSHOT_RE.search(r["low"].rsplit("\\", 1)[1]), 40)]
    singles += [("png_alpha", r) for r in pick(lambda r: r["kind"] == "png" and r["alpha"] == "1" and 64 <= r["min"] <= 2000, 80)]
    singles += [("png_opaque", r) for r in pick(lambda r: r["kind"] == "png" and r["alpha"] == "0" and 64 <= r["min"] <= 2000 and not SCREENSHOT_RE.search(r["low"]), 30)]
    singles += [("tiny", r) for r in pick(lambda r: r["kind"] == "png" and 8 <= r["min"] < 64 and r["ar"] <= 4, 80)]
    singles += [("gif_anim", r) for r in pick(lambda r: r["kind"] == "gif" and r["animated"] == "1" and r["min"] >= 32, 25)]
    singles += [("png16", r) for r in pick(lambda r: r["kind"] == "png" and r["bits"] == "16", 15)]
    singles += [("extreme_ar", r) for r in pick(lambda r: r["ar"] >= 5 and r["min"] >= 16 and r["kind"] in ("png", "jpeg"), 20)]

    pairs: list[tuple[str, dict, dict]] = []

    # Camera bursts: distinct shutter releases of the same scene. The library's camera JPEGs
    # carry no EXIF time (exported), so consecutive captures come from the names: a timestamp
    # (IMG_20230312_183654048, at most 3 s apart) or a camera counter (ISO06571, _4679399,
    # "NOVOZYMES 2019-322", numbers 1 apart). Kept when their 32x32 gray thumbnails correlate
    # (same scene); byte- or pixel-equal pairs are dropped. Selection by similarity makes this
    # set harder, never easier.
    pairs += [("burst", a, b) for a, b in find_bursts(rows, rng)]
    # Screenshots of the same game, same size, adjacent names: different pictures.
    shots = [r for r in rows if r["kind"] == "png" and r["min"] >= 400 and SCREENSHOT_RE.search(r["low"].rsplit("\\", 1)[1])]
    byf = defaultdict(list)
    for r in shots:
        byf[(folder(r), r["w"], r["h"])].append(r)
    cand = []
    for group in byf.values():
        group.sort(key=lambda r: r["low"])
        cand += list(zip(group, group[1:]))
    rng.shuffle(cand)
    pairs += [("screenshot_pair", a, b) for a, b in cand[:30]]

    # Neighbor sprites: same folder, same size, adjacent names (animation frames, icon sets).
    tiny = [r for r in rows if r["kind"] == "png" and 8 <= r["min"] < 64]
    byf = defaultdict(list)
    for r in tiny:
        byf[(folder(r), r["w"], r["h"])].append(r)
    cand = []
    for group in byf.values():
        group.sort(key=lambda r: r["low"])
        cand += list(zip(group, group[1:]))
    rng.shuffle(cand)
    pairs += [("tiny_neighbor", a, b) for a, b in cand[:60]]

    # Different pictures of the same size and kind (random, not neighbors).
    for cat, pred, n in (
        ("random_photo", lambda r: r["kind"] == "jpeg" and cam(r) and r["min"] >= 1000, 15),
        ("random_alpha", lambda r: r["kind"] == "png" and r["alpha"] == "1" and r["min"] >= 64, 15),
        ("random_tiny", lambda r: r["kind"] == "png" and r["min"] < 64, 20),
    ):
        pool = pick(pred, 4000)
        bysize = defaultdict(list)
        for r in pool:
            bysize[(r["w"], r["h"])].append(r)
        got = 0
        for g in bysize.values():
            if len(g) >= 2 and folder(g[0]) != folder(g[1]):
                pairs.append((cat, g[0], g[1]))
                got += 1
                if got >= n:
                    break

    # SSCD nearest neighbors of spike c (real near pictures), lossless files only.
    paths = (embed_dir / "paths.txt").read_text(encoding="utf-8").splitlines()
    vec = np.fromfile(embed_dir / "vectors.f32", dtype=np.float32).reshape(len(paths), -1)
    idx = [i for i, p in enumerate(paths) if p in by_path and by_path[p]["kind"] in ("png", "gif", "bmp") and not any(e in p.lower() for e in EXCLUDED)]
    sub = vec[idx]
    best = np.full(len(idx), -1.0, dtype=np.float32)
    arg = np.zeros(len(idx), dtype=np.int64)
    for s in range(0, len(idx), 2048):
        sim = sub[s : s + 2048] @ sub.T
        for k in range(sim.shape[0]):
            sim[k, s + k] = -2
        arg[s : s + 2048] = sim.argmax(1)
        best[s : s + 2048] = sim.max(1)
    bands = [(0.80, 0.90, 30), (0.90, 0.95, 30), (0.95, 0.99, 40), (0.99, 0.9999, 30), (0.9999, 2.0, 30)]
    seen = set()
    for lo, hi, n in bands:
        cand = [k for k in range(len(idx)) if lo <= best[k] < hi]
        rng.shuffle(cand)
        got = 0
        for k in cand:
            a, b = paths[idx[k]], paths[idx[arg[k]]]
            key = tuple(sorted((a, b)))
            ra, rb = by_path[a], by_path[b]
            if key in seen or ra["size"] == rb["size"] and folder(ra) == folder(rb) and ra["low"] == rb["low"]:
                continue
            seen.add(key)
            pairs.append((f"sscd_nn_{lo:g}", ra, rb))
            got += 1
            if got >= n:
                break

    # Copy everything (read-only on the library).
    src_dir = out / "src"
    src_dir.mkdir(parents=True, exist_ok=False)
    ids: dict[str, str] = {}
    meta = []

    def copy(r, cat, role):
        if r["path"] in ids:
            return ids[r["path"]]
        sid = f"s{len(ids):04d}"
        ext = {"jpeg": "jpg"}.get(r["kind"], r["kind"])
        dst = src_dir / f"{sid}.{ext}"
        shutil.copyfile(r["path"], dst)
        ids[r["path"]] = sid
        split = "train" if int(hashlib.sha1(r["path"].encode()).hexdigest(), 16) % 2 == 0 else "test"
        meta.append({"id": sid, "file": dst.name, "category": cat, "role": role, "split": split, "w": r["w"], "h": r["h"], "alpha": r["alpha"], "bits": r["bits"], "animated": r["animated"], "orientation": r["orientation"], "orig": r["path"]})
        return sid

    for cat, r in singles:
        copy(r, cat, "source")
    real = []
    for kind, a, b in pairs:
        ia, ib = copy(a, kind, "pair"), copy(b, kind, "pair")
        if ia == ib:
            continue
        same = pixels_equal(src_dir / next(m["file"] for m in meta if m["id"] == ia), src_dir / next(m["file"] for m in meta if m["id"] == ib))
        real.append({"a": ia, "b": ib, "kind": kind, "pixels_equal": int(same)})

    with (out / "sources.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0].keys()))
        w.writeheader()
        w.writerows(meta)
    with (out / "real_pairs.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(real[0].keys()))
        w.writeheader()
        w.writerows(real)
    cats = defaultdict(int)
    for m in meta:
        cats[m["category"]] += 1
    print(f"copied {len(meta)} files; real pairs {len(real)}")
    for k, v in sorted(cats.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
