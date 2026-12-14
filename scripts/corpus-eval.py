"""Spike d, step 3: score every labeled pair with each signal and with the layered verification.

Subcommands (run in this order):

  features <corpus>            decode each image once: attributes, pixel hash, 512 px thumbnail,
                               pHash/dHash 256 in 8 orientations -> <corpus>/feat/*.npz
  embed <corpus> <onnx-dir>    SSCD, DINOv2 ViT-S and ViT-B, squash and letterbox, ONNX Runtime
                               CPU -> <corpus>/emb_<model>_<mode>.npy
  score <corpus> <out.csv>     every signal and the layered verdict per pair, with timings
  report <corpus> <scored.csv> <out.md> [czkawka json...]
                               thresholds fitted on the train split, confusion matrices on test

The library is never read here: only the copies in the corpus.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageOps, ImageSequence

THUMB = 512
GRAY = 128

# ---------------------------------------------------------------------------------------------
# Per-image features
# ---------------------------------------------------------------------------------------------


def png_bit_depth(data: bytes) -> int:
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 26 and data[12:16] == b"IHDR":
        return data[24]
    return 8


def premultiplied(rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.uint16)
    rgb = (rgba[..., :3].astype(np.uint16) * a + 127) // 255
    return np.concatenate([rgb.astype(np.uint8), rgba[..., 3:4]], axis=-1)


def thumb(img: Image.Image) -> np.ndarray:
    w, h = img.size
    f = THUMB / max(w, h)
    if f < 1:
        img = img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS, reducing_gap=3.0)
    return np.asarray(img.convert("RGBA"))


def gray_on_mid(rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255
    rgb = rgba[..., :3].astype(np.float32) * a + GRAY * (1 - a)
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


def dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.sqrt(2 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    c[0] /= np.sqrt(2)
    return c.astype(np.float32)


DCT64 = dct_matrix(64)


def orientations(a: np.ndarray) -> list[np.ndarray]:
    """The 8 orientations of a 2-D array: rotations by 0/90/180/270, then the same mirrored."""
    out = [np.rot90(a, k) for k in range(4)]
    m = np.fliplr(a)
    out += [np.rot90(m, k) for k in range(4)]
    return out


def resize_gray(g: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.asarray(Image.fromarray(g.astype(np.float32), "F").resize((w, h), Image.BOX), dtype=np.float32)


def phash256(g64: np.ndarray) -> np.ndarray:
    d = DCT64 @ g64 @ DCT64.T
    low = d[:16, :16]
    return np.packbits((low > np.median(low)).ravel())


def dhash256(g: np.ndarray) -> np.ndarray:
    s = resize_gray(g, 17, 16)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())


def image_features(args: tuple[str, str]) -> str:
    corpus, rel = args
    path = pathlib.Path(corpus) / rel
    out = pathlib.Path(corpus) / "feat" / (hashlib.sha1(rel.encode()).hexdigest() + ".npz")
    if out.exists():
        return rel
    data = path.read_bytes()
    t0 = time.perf_counter()
    try:
        with Image.open(path) as im:
            fmt = im.format
            n_frames = getattr(im, "n_frames", 1)
            frames = []
            ph = hashlib.sha256()
            sample = sorted({0, n_frames // 2, n_frames - 1}) if n_frames > 1 else [0]
            for i, fr in enumerate(ImageSequence.Iterator(im)):
                rgba = np.asarray(ImageOps.exif_transpose(fr.copy()).convert("RGBA")) if n_frames == 1 else np.asarray(fr.convert("RGBA"))
                pm = premultiplied(rgba)
                ph.update(struct.pack("<II", pm.shape[1], pm.shape[0]))
                ph.update(pm.tobytes())
                if i in sample:
                    frames.append(rgba)
    except Exception as e:
        np.savez_compressed(out, error=str(e))
        return rel
    t_decode = time.perf_counter() - t0
    first = frames[0]
    h, w = first.shape[:2]
    alpha_used = bool(first[..., 3].min() < 255)
    t1 = time.perf_counter()
    th = [thumb(Image.fromarray(f, "RGBA")) for f in frames]
    t_thumb = time.perf_counter() - t1
    t2 = time.perf_counter()
    g = gray_on_mid(th[0])
    g64 = resize_gray(g, 64, 64)
    ph8 = np.stack([phash256(o) for o in orientations(g64)])
    dh8 = np.stack([dhash256(o) for o in orientations(g)])
    t_hash = time.perf_counter() - t2
    meta = {
        "rel": rel,
        "format": fmt,
        "w": w,
        "h": h,
        "frames": n_frames,
        "alpha": alpha_used,
        "bits": png_bit_depth(data),
        "file_sha": hashlib.sha256(data).hexdigest(),
        "pixel_sha": ph.hexdigest(),
        "t_decode": t_decode,
        "t_thumb": t_thumb,
        "t_hash": t_hash,
        "bytes": len(data),
    }
    np.savez_compressed(out, meta=json.dumps(meta), ph8=ph8, dh8=dh8, **{f"thumb{i}": t for i, t in enumerate(th)})
    return rel


def cmd_features(corpus: str) -> None:
    rels = [r["path"] for r in csv.DictReader(open(pathlib.Path(corpus) / "images.csv", encoding="utf-8"))]
    (pathlib.Path(corpus) / "feat").mkdir(exist_ok=True)
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=14) as ex:
        for i, _ in enumerate(ex.map(image_features, [(corpus, r) for r in rels], chunksize=4)):
            if i % 500 == 0:
                print(f"{i}/{len(rels)} {time.perf_counter() - t:.0f}s", flush=True)
    print(f"features: {len(rels)} images in {time.perf_counter() - t:.0f}s")


def load_feat(corpus: pathlib.Path, rel: str) -> dict:
    z = np.load(corpus / "feat" / (hashlib.sha1(rel.encode()).hexdigest() + ".npz"))
    if "error" in z:
        return {"error": str(z["error"])}
    d = json.loads(str(z["meta"]))
    d["ph8"], d["dh8"] = z["ph8"], z["dh8"]
    d["thumbs"] = [z[k] for k in sorted(k for k in z.files if k.startswith("thumb"))]
    return d


# ---------------------------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------------------------

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
MODELS = {"sscd": ("sscd_disc_mixup.onnx", 288), "dinos": ("dinov2_vits14.onnx", 224), "dinob": ("dinov2_vitb14.onnx", 224)}


def model_input(rgba: np.ndarray, size: int, mode: str) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255
    rgb = (rgba[..., :3].astype(np.float32) * a + GRAY * (1 - a)).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, "RGB")
    if mode == "squash":
        img = img.resize((size, size), Image.BILINEAR)
    else:  # letterbox: keep the aspect ratio, pad with the ImageNet mean (0 after normalizing)
        w, h = img.size
        f = size / max(w, h)
        nw, nh = max(1, round(w * f)), max(1, round(h * f))
        canvas = Image.new("RGB", (size, size), tuple(int(round(m * 255)) for m in MEAN))
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), ((size - nw) // 2, (size - nh) // 2))
        img = canvas
    x = (np.asarray(img, np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)


def cmd_embed(corpus: str, onnx_dir: str, only: str | None = None) -> None:
    import onnxruntime as ort

    c = pathlib.Path(corpus)
    rels = [r["path"] for r in csv.DictReader(open(c / "images.csv", encoding="utf-8"))]
    thumbs = []
    for r in rels:
        f = load_feat(c, r)
        thumbs.append(f["thumbs"][0] if "thumbs" in f else np.zeros((8, 8, 4), np.uint8))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 16
    for name, (file, size) in MODELS.items():
        if only and name != only:
            continue
        # DirectML when the runtime has it (spike c: exact parity with the CPU), else the CPU.
        eps = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        sess = ort.InferenceSession(str(pathlib.Path(onnx_dir) / file), so, providers=eps)
        inp = sess.get_inputs()[0].name
        for mode in ("squash", "letterbox"):
            out = c / f"emb_{name}_{mode}.npy"
            if out.exists():
                continue
            t = time.perf_counter()
            vecs = []
            for s in range(0, len(thumbs), 32):
                x = np.stack([model_input(th, size, mode) for th in thumbs[s : s + 32]])
                y = sess.run(None, {inp: x})[0].astype(np.float32)
                y /= np.linalg.norm(y, axis=1, keepdims=True)
                vecs.append(y)
            np.save(out, np.concatenate(vecs))
            print(f"{name} {mode}: {len(thumbs)} images in {time.perf_counter() - t:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------
# Pixel-level comparison (the layered verification)
# ---------------------------------------------------------------------------------------------


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
    lms = np.cbrt(lin @ m1.T)
    return lms @ m2.T


def composite(rgba: np.ndarray, bg: float) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255
    return rgba[..., :3].astype(np.float32) * a + bg * (1 - a)


def resize_rgba(rgba: np.ndarray, w: int, h: int, method=Image.BOX) -> np.ndarray:
    if rgba.shape[1] == w and rgba.shape[0] == h:
        return rgba
    # Pillow resizes RGBA premultiplied (RGBa) internally: transparent pixels do not bleed.
    return np.asarray(Image.fromarray(rgba, "RGBA").resize((w, h), method))


def orient(a: np.ndarray, o: int) -> np.ndarray:
    return orientations(a)[o] if o else a


def lab_layers(rgba: np.ndarray, alpha: bool) -> list[np.ndarray]:
    if not alpha:
        return [srgb_to_oklab(rgba[..., :3])]
    return [srgb_to_oklab(composite(rgba, 0.0)), srgb_to_oklab(composite(rgba, 255.0))]


def _starts(n: int, cell: int) -> np.ndarray:
    """Cell origins that cover 0..n, the last cell flush with the edge (never drop a border)."""
    st = list(range(0, n - cell + 1, cell))
    if st[-1] != n - cell:
        st.append(n - cell)
    return np.array(st)


def _cell_means(x: np.ndarray, ys: np.ndarray, xs: np.ndarray, cy: int, cx: int) -> np.ndarray:
    s = np.pad(x, ((1, 0), (1, 0)) + ((0, 0),) * (x.ndim - 2)).cumsum(0).cumsum(1)
    y0, x0 = ys[:, None], xs[None, :]
    tot = s[y0 + cy, x0 + cx] - s[y0, x0 + cx] - s[y0 + cy, x0] + s[y0, x0]
    return tot / (cy * cx)


def cell_stats(diff: np.ndarray, err: np.ndarray, cell: int) -> tuple[float, float]:
    """Worst cell of the mean error and of the mean signed difference (bias)."""
    h, w = err.shape
    cy, cx = min(cell, h), min(cell, w)
    ys, xs = _starts(h, cy), _starts(w, cx)
    e = _cell_means(err.astype(np.float64), ys, xs, cy, cx)
    d = _cell_means(diff.astype(np.float64), ys, xs, cy, cx)
    return float(e.max()), float(np.linalg.norm(d, axis=-1).max())


def compare_frame(a: np.ndarray, b: np.ndarray, alpha: bool, tiny: bool) -> dict:
    """Resample both to a common size, micro-align by +-1 px, Oklab error per cell."""
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    w, h = min(wa, wb), min(ha, hb)
    if not tiny and (wa, ha) != (wb, hb) and min(w, h) >= 128:
        # Different sizes: resizers differ (Lanczos ringing vs box), so compare one octave
        # below the smaller picture, where filter differences fade and edits still show.
        w, h = w // 2, h // 2
    ra, rb = resize_rgba(a, w, h), resize_rgba(b, w, h)
    la, lb = lab_layers(ra, alpha), lab_layers(rb, alpha)
    cell = 4 if tiny else max(4, min(w, h) // 16)
    thin = tiny or min(w, h) <= 8
    shifts = [(0, 0)] if thin else [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    best = None
    m = 0 if thin else 2
    for dx, dy in shifts:
        errs, diffs = [], []
        for x, y in zip(la, lb):
            xa = x[m : h - m, m : w - m]
            yb = y[m + dy : h - m + dy, m + dx : w - m + dx]
            d = yb - xa
            diffs.append(d)
            errs.append(np.sqrt((d * d).sum(-1)))
        err = np.maximum.reduce(errs)
        mean = float(err.mean())
        if best is None or mean < best["mean"]:
            # Per background (alpha over black and over white): an edit may show on one only.
            stats = [cell_stats(d, e, cell) for d, e in zip(diffs, errs)]
            ce, cb = max(x[0] for x in stats), max(x[1] for x in stats)
            # Global bias: a coherent color shift (an edit) moves the mean of the whole picture,
            # compression noise averages out.
            gb = max(float(np.linalg.norm(d.reshape(-1, 3).mean(0))) for d in diffs)
            best = {"mean": mean, "p99": float(np.percentile(err, 99)), "max": float(err.max()), "cell_err": ce, "cell_bias": cb, "glob_bias": gb, "shift": (dx, dy)}
    return best


def ncc_search(big: np.ndarray, small: np.ndarray) -> tuple[float, tuple[int, int, int, int]]:
    """Find `small` inside `big` (gray) over scales: normalized cross-correlation through FFT."""
    H, W = big.shape
    best = (-1.0, (0, 0, W, H))
    big = big.astype(np.float64)  # float32 running sums cancel catastrophically
    F = np.fft.rfft2(big)
    s1 = np.pad(big, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s2 = np.pad(big * big, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    hs, ws = small.shape
    wmax = min(W, H * ws / hs)  # widest template of this aspect that fits inside `big`
    for f in np.geomspace(0.45, 1.0, 16):
        tw = round(wmax * f)
        th = round(tw * hs / ws)
        if th > H or th < 8 or tw < 8:
            continue
        t = resize_gray(small, tw, th)
        t = t - t.mean()
        tn = float(np.linalg.norm(t))
        if tn < 1e-3:
            continue
        pad = np.zeros_like(big)
        pad[:th, :tw] = t
        corr = np.fft.irfft2(F * np.conj(np.fft.rfft2(pad)), s=big.shape)[: H - th + 1, : W - tw + 1]
        n = th * tw
        win = s1[th:, tw:] - s1[:-th, tw:] - s1[th:, :-tw] + s1[:-th, :-tw]
        win2 = s2[th:, tw:] - s2[:-th, tw:] - s2[th:, :-tw] + s2[:-th, :-tw]
        var = np.maximum(win2 - win * win / n, 1e-6)
        ncc = corr / (np.sqrt(var) * tn)
        k = int(np.argmax(ncc))
        y, x = divmod(k, ncc.shape[1])
        if ncc[y, x] > best[0]:
            best = (float(ncc[y, x]), (x, y, tw, th))
    return best


def register_crop(a: np.ndarray, b: np.ndarray, alpha: bool, a_is_big: bool) -> dict:
    """Is one picture a crop (possibly rescaled) of the other? Search at 160 px, check in Oklab.

    `a_is_big` comes from the native sizes: thumbnails are capped at 512 px on the longer side,
    so a squarer crop can have a larger thumbnail than its source."""
    if not a_is_big:
        a, b = b, a
    ga = gray_on_mid(a)
    f = 160 / max(ga.shape)
    big = resize_gray(ga, max(8, round(ga.shape[1] * f)), max(8, round(ga.shape[0] * f)))
    score, (x, y, tw, th) = ncc_search(big, gray_on_mid(b))
    sx, sy = a.shape[1] / big.shape[1], a.shape[0] / big.shape[0]
    box = (round(x * sx), round(y * sy), round((x + tw) * sx), round((y + th) * sy))
    cov = (box[2] - box[0]) * (box[3] - box[1]) / (a.shape[0] * a.shape[1])
    region = a[box[1] : box[3], box[0] : box[2]]
    if region.shape[0] < 4 or region.shape[1] < 4:
        return {"ncc": score, "cover": cov, "cell_err": 9.0}
    m = compare_frame(region, b, alpha, False)
    return {"ncc": score, "cover": cov, "cell_err": m["cell_err"], "cell_bias": m["cell_bias"]}


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


def pair_signals(fa: dict, fb: dict) -> dict:
    """Everything that does not depend on thresholds, with the cost of each step."""
    s = {}
    t = time.perf_counter()
    s["exact"] = fa["file_sha"] == fb["file_sha"]
    s["same_pixels"] = fa["pixel_sha"] == fb["pixel_sha"]
    s["t_exact"] = time.perf_counter() - t
    blocks = []
    if (fa["frames"] > 1) != (fb["frames"] > 1) or (fa["frames"] > 1 and fa["frames"] != fb["frames"]):
        blocks.append("frames")
    if fa["alpha"] != fb["alpha"]:
        blocks.append("alpha")
    if (fa["bits"] == 16) != (fb["bits"] == 16):  # 1/2/4-bit PNG is palette packing, not precision
        blocks.append("bits")
    s["blocks"] = "+".join(blocks)

    t = time.perf_counter()
    ph = [hamming(fa["ph8"][0], fb["ph8"][o]) for o in range(8)]
    dh = [hamming(fa["dh8"][0], fb["dh8"][o]) for o in range(8)]
    s["t_hash"] = time.perf_counter() - t
    s["phash_id"], s["dhash_id"] = ph[0], dh[0]
    s["phash8"], s["dhash8"] = min(ph), min(dh)
    # Only orientations the aspect ratios allow: 90/270 turns swap width and height.
    ra, rb = fa["w"] / fa["h"], fb["w"] / fb["h"]
    same, swapped = abs(math.log(ra / rb)) <= 0.03, abs(math.log(ra * rb)) <= 0.03
    allowed = [k for k in range(8) if (k % 2 == 0 and same) or (k % 2 == 1 and swapped)] or [0]
    o = min(allowed, key=lambda k: ph[k] + dh[k])
    if ph[o] + dh[o] >= ph[0] + dh[0] - 8 and same:  # prefer no transform unless clearly better
        o = 0
    s["orient"] = o

    ta, tb = fa["thumbs"][0], orient(fb["thumbs"][0], o)
    alpha = fa["alpha"] or fb["alpha"]
    ar_a, ar_b = ta.shape[1] / ta.shape[0], tb.shape[1] / tb.shape[0]
    s["ar_log"] = abs(math.log(ar_a / ar_b))
    tiny = min(fa["w"], fa["h"], fb["w"], fb["h"]) < 64
    s["tiny"] = tiny
    t = time.perf_counter()
    if s["ar_log"] <= 0.02:
        m = compare_frame(ta, tb, alpha, tiny)
        if fa["frames"] > 1 and fb["frames"] > 1 and len(fa["thumbs"]) == len(fb["thumbs"]):
            for xa, xb in zip(fa["thumbs"][1:], fb["thumbs"][1:]):
                m2 = compare_frame(xa, orient(xb, o), alpha, tiny)
                for k in ("mean", "p99", "max", "cell_err", "cell_bias", "glob_bias"):
                    m[k] = max(m[k], m2[k])
        s.update({f"px_{k}": v for k, v in m.items() if k != "shift"})
        if not tiny:
            # Coarse scale (shorter side 48 px): resampling filters no longer matter there.
            f = 48 / min(ta.shape[0], ta.shape[1], tb.shape[0], tb.shape[1])
            if f < 1:
                ca = resize_rgba(ta, max(4, round(ta.shape[1] * f)), max(4, round(ta.shape[0] * f)))
                cb = resize_rgba(tb, max(4, round(tb.shape[1] * f)), max(4, round(tb.shape[0] * f)))
                mc = compare_frame(ca, cb, alpha, True)
            else:
                mc = m
            s.update({f"pxc_{k}": v for k, v in mc.items() if k != "shift"})
    s["t_frame"] = time.perf_counter() - t
    t = time.perf_counter()
    if not tiny:
        r = register_crop(ta, tb, alpha, fa["w"] * fa["h"] >= fb["w"] * fb["h"])
        s.update({f"reg_{k}": v for k, v in r.items()})
    s["t_reg"] = time.perf_counter() - t
    return s


_CACHE: dict = {}


def score_chunk(args: tuple[str, list[dict]]) -> list[dict]:
    corpus, pairs = args
    c = pathlib.Path(corpus)
    out = []
    for p in pairs:
        if len(_CACHE) > 400:
            _CACHE.clear()
        for r in (p["a"], p["b"]):
            if r not in _CACHE:
                _CACHE[r] = load_feat(c, r)
        fa, fb = _CACHE[p["a"]], _CACHE[p["b"]]
        row = dict(p)
        if "error" in fa or "error" in fb:
            row["error"] = fa.get("error") or fb.get("error")
        else:
            # Construction truth the builder missed: a tRNS color key is alpha, and a variant
            # without it lost the alpha. Never green by the plan's rules.
            if p["expected"] == "green" and fa["alpha"] != fb["alpha"]:
                row.update(expected="yellow", **{"class": "edited"}, kind=p["kind"] + "+alpha_lost")
            # An edit that left the decoded pixels identical (gray picture, symmetric sprite,
            # orientation tag the decoder ignores) made the same picture: green by definition.
            if p["expected"] == "yellow" and fa["pixel_sha"] == fb["pixel_sha"] and (fa["bits"] == 16) == (fb["bits"] == 16) and fa["frames"] == fb["frames"]:
                row.update(expected="green", **{"class": "noop_edit"})
            row.update(pair_signals(fa, fb))
        out.append(row)
    return out


def cmd_score(corpus: str, out_csv: str) -> None:
    c = pathlib.Path(corpus)
    pairs = list(csv.DictReader(open(c / "pairs.csv", encoding="utf-8")))
    rels = [r["path"] for r in csv.DictReader(open(c / "images.csv", encoding="utf-8"))]
    index = {r: i for i, r in enumerate(rels)}
    embs = {p.stem[4:]: np.load(p) for p in sorted(c.glob("emb_*.npy"))}
    t0 = time.perf_counter()
    pairs.sort(key=lambda p: p["a"])  # pairs of one source together: fewer feature loads
    chunks = [(corpus, pairs[i : i + 100]) for i in range(0, len(pairs), 100)]
    rows = []
    with ProcessPoolExecutor(max_workers=14) as ex:
        for part in ex.map(score_chunk, chunks):
            rows += part
    for row in rows:
        if not row.get("error"):
            ia, ib = index[row["a"]], index[row["b"]]
            for name, e in embs.items():
                row[f"cos_{name}"] = float(e[ia] @ e[ib])
    keys = []
    for r in rows:
        for key in r:
            if key not in keys:
                keys.append(key)
    with open(out_csv, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"scored {len(rows)} pairs in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "features":
        cmd_features(sys.argv[2])
    elif cmd == "embed":
        cmd_embed(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif cmd == "score":
        cmd_score(sys.argv[2], sys.argv[3])
    elif cmd == "report":
        import importlib.util

        spec = importlib.util.spec_from_file_location("corpus_report", pathlib.Path(__file__).with_name("corpus-report.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main(sys.argv[2:])
    else:
        raise SystemExit(f"unknown command {cmd}")
