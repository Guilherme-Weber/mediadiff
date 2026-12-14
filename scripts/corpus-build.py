"""Spike d, step 2: build the labeled pairs of the corpus from the copied sources.

Every variant is made from a copy in `<corpus>/src` (never from the library) and written to
`<corpus>/img/<source id>/`. Each pair gets the expected level of the plan's class table:

- green: exact bytes, same pixels (lossless re-save, metadata stripped, EXIF rotation that the
  viewer undoes), re-encoded (JPEG q50-95, WebP, AVIF, chat-app recompression), downscaled;
- yellow: edited (crop, rotation or mirror in the pixels, color, watermark, pasted patch, text
  changed, alpha changed or flattened, 16 -> 8 bits, animated -> first frame) or similar
  (camera bursts, near-flat pictures);
- different: unrelated pictures of the same kind and size, document pages with other text;
- near: real SSCD neighbors or neighbor sprites that are not pixel-equal (not labeled by
  construction: reported apart, and every green verdict on them is reviewed by eye).

Usage: python scripts/corpus-build.py <corpus-dir>            (variants, pairs.csv, images.csv)
       python scripts/corpus-build.py <corpus-dir> --different (appends unrelated pairs)
"""

from __future__ import annotations

import csv
import io
import pathlib
import random
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps, ImageSequence

SEED = 20261214
FONT = "C:/Windows/Fonts/arial.ttf"
WORDS = (
    "the of and to in is was for on that with as by at from his her which this are have be not "
    "had were their one all but they been has who more when will would there some about into "
    "than its two time only over new other after also first most could made such these many "
    "under where years while state world against through between during under great house "
    "report system market river season central million street school known village council"
).split()


# --- helpers ---------------------------------------------------------------------------------


def save(img: Image.Image, path: pathlib.Path, fmt: str, **kw) -> None:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    with path.open("xb") as f:
        f.write(buf.getvalue())


def opaque(img: Image.Image, bg=(255, 255, 255)) -> Image.Image:
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        out = Image.new("RGB", rgba.size, bg)
        out.paste(rgba, mask=rgba.getchannel("A"))
        return out
    return img.convert("RGB")


def has_alpha(img: Image.Image) -> bool:
    # RGB and L PNGs can carry a tRNS color key: that is alpha too.
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        return img.convert("RGBA").getchannel("A").getextrema()[0] < 255
    return False


def scaled(img: Image.Image, f: float, method=Image.LANCZOS) -> Image.Image:
    w, h = img.size
    return img.resize((max(1, round(w * f)), max(1, round(h * f))), method)


def fit_long(img: Image.Image, side: int) -> Image.Image:
    w, h = img.size
    f = side / max(w, h)
    return scaled(img, f) if f < 1 else img


def crop(img: Image.Image, p: float, rng: random.Random) -> Image.Image:
    w, h = img.size
    a = rng.uniform(0.3, 0.7)
    dx, dy = w * p / 2, h * p / 2
    box = (round(dx * a * 2), round(dy * (1 - a) * 2), w - round(dx * (1 - a) * 2), h - round(dy * a * 2))
    return img.crop(box)


def hue_shift(img: Image.Image, deg: float) -> Image.Image:
    rgba = np.asarray(img.convert("RGBA")).astype(np.float32) / 255
    hsv = np.asarray(img.convert("RGB").convert("HSV")).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + deg / 360 * 255) % 255
    rgb = np.asarray(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB"))
    out = np.dstack([rgb, (rgba[..., 3] * 255).astype(np.uint8)])
    return Image.fromarray(out, "RGBA") if has_alpha(img) else Image.fromarray(rgb, "RGB")


def watermark(img: Image.Image) -> Image.Image:
    base = img.convert("RGBA")
    w, h = base.size
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    size = max(8, h // 22)
    font = ImageFont.truetype(FONT, size)
    text = "(c) mediadiff 2026"
    tw = d.textlength(text, font=font)
    x, y = max(0, w - tw - size), max(0, h - 2 * size)
    d.text((x, y), text, font=font, fill=(255, 255, 255, 150), stroke_width=max(1, size // 12), stroke_fill=(0, 0, 0, 120))
    out = Image.alpha_composite(base, layer)
    return out if has_alpha(img) else out.convert("RGB")


def patch(img: Image.Image, rng: random.Random, frac: float = 0.2) -> Image.Image:
    """Clone-stamp a block of frac x frac of the picture elsewhere (one layer changed)."""
    out = img.copy()
    w, h = out.size
    bw, bh = max(2, round(w * frac)), max(2, round(h * frac))
    sx, sy = rng.randrange(0, w - bw + 1), rng.randrange(0, h - bh + 1)
    for _ in range(20):
        tx, ty = rng.randrange(0, w - bw + 1), rng.randrange(0, h - bh + 1)
        if abs(tx - sx) >= bw or abs(ty - sy) >= bh:
            break
    out.paste(img.crop((sx, sy, sx + bw, sy + bh)), (tx, ty))
    return out


def text_edit(img: Image.Image, rng: random.Random) -> Image.Image:
    """Replace one line of text: a band with its mean color and other words on it."""
    out = img.convert("RGB").copy()
    w, h = out.size
    lh = max(10, h // 40)
    bw = round(w * rng.uniform(0.25, 0.45))
    x, y = rng.randrange(0, w - bw), rng.randrange(0, h - lh)
    band = np.asarray(out.crop((x, y, x + bw, y + lh))).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(band, 0))
    fg = (0, 0, 0) if sum(bg) > 384 else (255, 255, 255)
    d = ImageDraw.Draw(out)
    d.rectangle((x, y, x + bw, y + lh), fill=bg)
    font = ImageFont.truetype(FONT, max(8, lh - 3))
    d.text((x + 2, y + 1), " ".join(rng.choice(WORDS) for _ in range(8)), font=font, fill=fg)
    return out


def alpha_edit(img: Image.Image, rng: random.Random) -> Image.Image:
    """Same RGB, other mask: a quarter of the alpha channel cleared or made opaque."""
    rgba = np.array(img.convert("RGBA"))
    h, w = rgba.shape[:2]
    y0, x0 = rng.randrange(0, h // 2 + 1), rng.randrange(0, w // 2 + 1)
    a = rgba[y0 : y0 + max(1, h // 2), x0 : x0 + max(1, w // 2), 3]
    a[...] = np.where(a > 0, 0, 255)
    return Image.fromarray(rgba, "RGBA")


def pixel_edit(img: Image.Image, rng: random.Random) -> Image.Image:
    """Recolor a small blob (about 5% of the pixels) of a sprite."""
    rgba = np.array(img.convert("RGBA"))
    h, w = rgba.shape[:2]
    r = max(1, round((0.05 * w * h / np.pi) ** 0.5))
    cy, cx = rng.randrange(h), rng.randrange(w)
    yy, xx = np.ogrid[:h, :w]
    m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    rgba[m, :3] = 255 - rgba[m, :3]
    return Image.fromarray(rgba, "RGBA")


def strip_jpeg_metadata(data: bytes) -> bytes:
    """Drop APP1..APP15 and COM segments; the coded image is kept byte for byte."""
    out = bytearray(data[:2])
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xDA:  # start of scan: the rest is coded data
            out += data[i:]
            return bytes(out)
        (length,) = struct.unpack(">H", data[i + 2 : i + 4])
        seg = data[i : i + 2 + length]
        if not (0xE1 <= marker <= 0xEF or marker == 0xFE):
            out += seg
        i += 2 + length
    raise ValueError("no SOS marker")


# --- variants per category -------------------------------------------------------------------

# (name, expected, class)
G_EXACT, G_SAME, G_REENC = ("green", "exact"), ("green", "same_pixels"), ("green", "reencoded")
Y_EDIT, Y_SIM = ("yellow", "edited"), ("yellow", "similar")
DIFF = ("different", "different")


def variants(cat: str, src: pathlib.Path, rng: random.Random, every: int):
    """Yields (name, writer(path_without_ext) -> ext, label)."""
    with Image.open(src) as im:
        im.load()
        raw = src.read_bytes()
        fmt = im.format
        upright = ImageOps.exif_transpose(im.copy())
        frames = [f.convert("RGBA") for f in ImageSequence.Iterator(im)] if cat == "gif_anim" else None
        durations = []
        if frames:
            for f in ImageSequence.Iterator(im):
                durations.append(f.info.get("duration", 100))

    alpha = has_alpha(upright)
    base = upright.convert("RGBA") if alpha else upright.convert("RGB")
    out = []

    def add(name, label, fn):
        out.append((name, fn, label))

    def img_writer(img, fmt_, ext, **kw):
        def w(p):
            save(img, p.with_suffix("." + ext), fmt_, **kw)
            return ext

        return w

    def bytes_writer(data, ext):
        def w(p):
            with p.with_suffix("." + ext).open("xb") as f:
                f.write(data)
            return ext

        return w

    ext0 = src.suffix[1:]
    if every % 5 == 0:
        add("copy", G_EXACT, bytes_writer(raw, ext0))

    if cat == "gif_anim":
        add("webp_anim_lossless", G_SAME, lambda p: (frames[0].save(p.with_suffix(".webp"), "WEBP", save_all=True, append_images=frames[1:], lossless=True, duration=durations, loop=0), "webp")[1])
        add("first_frame_png", Y_EDIT, img_writer(frames[0], "PNG", "png"))
        add("first_frame_gif", Y_EDIT, img_writer(frames[0].convert("RGB").quantize(256) if not has_alpha(frames[0]) else frames[0], "GIF", "gif"))
        return out

    if cat == "png16":
        add("png_8bit", Y_EDIT, img_writer(base, "PNG", "png"))
        add("jpeg_q90_8bit", Y_EDIT, img_writer(opaque(base), "JPEG", "jpg", quality=90))
        return out

    if cat == "photo_exif_rot":
        add("upright_png", G_SAME, img_writer(base, "PNG", "png"))
        add("upright_jpeg_q90", G_REENC, img_writer(base, "JPEG", "jpg", quality=90))
        add("meta_strip_orientation_lost", Y_EDIT, bytes_writer(strip_jpeg_metadata(raw), "jpg"))
        return out

    if cat == "tiny":
        add("png_resave", G_SAME, img_writer(base, "PNG", "png", optimize=True))
        add("webp_lossless", G_SAME, img_writer(base, "WEBP", "webp", lossless=True, exact=True))
        add("webp_q90", G_REENC, img_writer(base, "WEBP", "webp", quality=90))
        add("upscale2_nearest", G_REENC, img_writer(scaled(base, 2, Image.NEAREST), "PNG", "png"))
        add("upscale4_nearest", G_REENC, img_writer(scaled(base, 4, Image.NEAREST), "PNG", "png"))
        add("pixel_edit", Y_EDIT, img_writer(pixel_edit(base, rng), "PNG", "png"))
        add("mirror", Y_EDIT, img_writer(ImageOps.mirror(base), "PNG", "png"))
        add("hue_60", Y_EDIT, img_writer(hue_shift(base, 60), "PNG", "png"))
        if alpha:
            add("alpha_edit", Y_EDIT, img_writer(alpha_edit(base, rng), "PNG", "png"))
        else:
            add("crop_10", Y_EDIT, img_writer(crop(base, 0.10, rng), "PNG", "png"))
        return out

    lossless_fmt = ("PNG", "png") if fmt in ("PNG", "GIF", "BMP") or alpha else ("JPEG", "jpg")
    lossy_kw = {"quality": 90} if lossless_fmt[0] == "JPEG" else {}

    def native(img, name, label):
        add(name, label, img_writer(img, lossless_fmt[0], lossless_fmt[1], **lossy_kw))

    # Green: same pixels.
    if fmt != "PNG":
        add("png", G_SAME, img_writer(base, "PNG", "png"))
    else:
        add("png_resave", G_SAME, img_writer(base, "PNG", "png", optimize=True))
    add("webp_lossless", G_SAME, img_writer(base, "WEBP", "webp", lossless=True, exact=True))
    if not alpha:
        add("bmp", G_SAME, img_writer(base, "BMP", "bmp"))
    if fmt == "JPEG":
        add("meta_strip", G_SAME, bytes_writer(strip_jpeg_metadata(raw), "jpg"))
        # Pixels stored rotated, EXIF orientation 6 makes a viewer show them upright again.
        ex = Image.Exif()
        ex[0x0112] = 6
        add("exif_orientation_6", G_REENC, img_writer(base.transpose(Image.Transpose.ROTATE_90), "JPEG", "jpg", quality=95, exif=ex.tobytes()))

    # Green: re-encoded and downscaled.
    if alpha:
        add("webp_q80", G_REENC, img_writer(base, "WEBP", "webp", quality=80))
        add("avif_q60", G_REENC, img_writer(base, "AVIF", "avif", quality=60))
        for f in (0.75, 0.5, 0.25):
            if min(base.size) * f >= 16:
                native(scaled(base, f), f"down_{round(f * 100)}", G_REENC)
        add("flatten_white_jpeg", Y_EDIT, img_writer(opaque(base, (255, 255, 255)), "JPEG", "jpg", quality=90))
        add("flatten_black_png", Y_EDIT, img_writer(opaque(base, (0, 0, 0)), "PNG", "png"))
        add("alpha_edit", Y_EDIT, img_writer(alpha_edit(base, rng), "PNG", "png"))
    else:
        for q in (95, 75, 50):
            add(f"jpeg_q{q}", G_REENC, img_writer(base, "JPEG", "jpg", quality=q))
        add("webp_q80", G_REENC, img_writer(base, "WEBP", "webp", quality=80))
        add("avif_q60", G_REENC, img_writer(base, "AVIF", "avif", quality=60))
        for f in (0.75, 0.5, 0.25):
            if min(base.size) * f >= 16:
                native(scaled(base, f), f"down_{round(f * 100)}", G_REENC)
        if cat in ("photo", "jpeg_web", "webp", "screenshot"):
            add("whatsapp", G_REENC, img_writer(fit_long(base, 1600), "JPEG", "jpg", quality=70, subsampling=2))
            add("telegram", G_REENC, img_writer(fit_long(base, 1280), "JPEG", "jpg", quality=87))

    # Yellow: edited.
    for p in (0.05, 0.10, 0.20):
        native(crop(base, p, rng), f"crop_{round(p * 100)}", Y_EDIT)
    native(base.transpose(Image.Transpose.ROTATE_90), "rot90_pixels", Y_EDIT)
    native(base.transpose(Image.Transpose.ROTATE_180), "rot180_pixels", Y_EDIT)
    native(ImageOps.mirror(base), "mirror", Y_EDIT)
    native(ImageEnhance.Brightness(ImageEnhance.Color(base).enhance(1.35)).enhance(1.08), "color", Y_EDIT)
    native(hue_shift(base, 20), "hue_20", Y_EDIT)
    native(watermark(base), "watermark", Y_EDIT)
    native(patch(base, rng, 0.2), "patch_20", Y_EDIT)
    native(patch(base, rng, 0.08), "patch_8", Y_EDIT)
    if cat in ("screenshot", "png_opaque", "jpeg_web"):
        native(text_edit(base, rng), "text_edit", Y_EDIT)
    return out


# --- synthetic sources: documents and flat pictures --------------------------------------------


def page(rng: random.Random, layout: random.Random) -> Image.Image:
    img = Image.new("RGB", (1240, 1754), (255, 255, 255))
    d = ImageDraw.Draw(img)
    title = ImageFont.truetype(FONT, 40)
    body = ImageFont.truetype(FONT, 22)
    d.text((110, 110), " ".join(rng.choice(WORDS).capitalize() for _ in range(4)), font=title, fill=(0, 0, 0))
    y = 200
    while y < 1600:
        n = layout.randint(4, 9)
        for i in range(n):
            width = 1020 if i < n - 1 else layout.randint(300, 900)
            line, x = [], 0
            while True:
                w = rng.choice(WORDS)
                x += (len(w) + 1) * 11
                if x > width:
                    break
                line.append(w)
            d.text((110, y), " ".join(line), font=body, fill=(20, 20, 20))
            y += 32
        y += 24
    return img


def flat(color, size=(1920, 1080), dot=None) -> Image.Image:
    h = size[1]
    ramp = np.linspace(-6, 6, h, dtype=np.float32)[:, None, None]
    arr = np.clip(np.array(color, np.float32)[None, None, :] + ramp, 0, 255)
    arr = np.broadcast_to(arr, (h, size[0], 3)).astype(np.uint8)
    img = Image.fromarray(arr.copy(), "RGB")
    if dot:
        d = ImageDraw.Draw(img)
        x, y = dot
        d.ellipse((x, y, x + 60, y + 60), fill=tuple(255 - c for c in color))
    return img


# --- main -----------------------------------------------------------------------------------------


def add_different(corpus: pathlib.Path, n: int = 500) -> None:
    """Unrelated originals of the same category, same size first (the hardest negatives)."""
    rng = random.Random(SEED + 1)
    with (corpus / "sources.csv").open(newline="", encoding="utf-8") as f:
        src = [s for s in csv.DictReader(f) if s["role"] == "source"]
    by_cat = {}
    for s in src:
        by_cat.setdefault(s["category"], []).append(s)
    rows = []
    for cat, ss in by_cat.items():
        want = max(10, round(n * len(ss) / len(src)))
        cand = [(a, b) for i, a in enumerate(ss) for b in ss[i + 1 :] if a["split"] == b["split"]]  # no source in both splits
        cand.sort(key=lambda ab: (abs(int(ab[0]["w"]) - int(ab[1]["w"])) + abs(int(ab[0]["h"]) - int(ab[1]["h"])), rng.random()))
        for a, b in cand[: want // 2] + rng.sample(cand[want // 2 :], min(len(cand) - want // 2, want - want // 2)):
            rows.append({"a": f"src/{a['file']}", "b": f"src/{b['file']}", "expected": "different", "class": "different", "kind": "other_source", "category": cat, "split": a["split"]})
    with (corpus / "pairs.csv").open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=list(rows[0].keys())).writerows(rows)
    print(f"appended {len(rows)} different pairs")


def main() -> None:
    corpus = pathlib.Path(sys.argv[1])
    if sys.argv[2:] == ["--different"]:
        add_different(corpus)
        return
    rng = random.Random(SEED)
    with (corpus / "sources.csv").open(newline="", encoding="utf-8") as f:
        sources = list(csv.DictReader(f))
    with (corpus / "real_pairs.csv").open(newline="", encoding="utf-8") as f:
        real = list(csv.DictReader(f))
    img_dir = corpus / "img"
    img_dir.mkdir(exist_ok=False)
    images = {}  # rel path -> (source id, category, split)
    pairs = []

    for s in sources:
        images[f"src/{s['file']}"] = (s["id"], s["category"], s["split"])

    every = 0
    for s in sources:
        if s["role"] != "source":
            continue
        every += 1
        src = corpus / "src" / s["file"]
        d = img_dir / s["id"]
        d.mkdir()
        try:
            vs = variants(s["category"], src, rng, every)
        except Exception as e:  # a source PIL cannot open is reported, not fatal
            print(f"skip {s['id']} {s['category']}: {e}")
            continue
        for name, writer, (expected, klass) in vs:
            try:
                ext = writer(d / name)
            except Exception as e:
                print(f"fail {s['id']} {name}: {e}")
                continue
            rel = f"img/{s['id']}/{name}.{ext}"
            images[rel] = (s["id"], s["category"], s["split"])
            pairs.append({"a": f"src/{s['file']}", "b": rel, "expected": expected, "class": klass, "kind": name, "category": s["category"], "split": s["split"]})

    # Pairs between variants of the same source: two re-encodes are still green.
    by_src = {}
    for p in pairs:
        by_src.setdefault(p["a"], []).append(p)
    for src, ps in by_src.items():
        g = {p["kind"]: p["b"] for p in ps}
        for x, y, expected, klass in (("jpeg_q50", "down_25", "green", "reencoded"), ("whatsapp", "telegram", "green", "reencoded"), ("webp_q80", "avif_q60", "green", "reencoded"), ("mirror", "rot180_pixels", "yellow", "edited")):
            if x in g and y in g:
                pairs.append({"a": g[x], "b": g[y], "expected": expected, "class": klass, "kind": f"{x}~{y}", "category": ps[0]["category"], "split": ps[0]["split"]})

    # Real pairs.
    files = {s["id"]: f"src/{s['file']}" for s in sources}
    split = {s["id"]: s["split"] for s in sources}
    for r in real:
        if split[r["a"]] != split[r["b"]]:
            continue  # a pair across splits would put a test source in train
        a, b, kind = files[r["a"]], files[r["b"]], r["kind"]
        if r["pixels_equal"] == "1":
            label = G_SAME
        elif kind == "burst":
            label = Y_SIM
        elif kind.startswith("random") or kind == "screenshot_pair":
            label = DIFF
        else:
            label = ("near", "near")
        pairs.append({"a": a, "b": b, "expected": label[0], "class": label[1], "kind": kind, "category": kind, "split": split[r["a"]]})

    # Synthetic documents and flat pictures.
    syn = img_dir / "synthetic"
    syn.mkdir()

    def put(img, name, fmt, ext, cat, sp, **kw):
        p = syn / f"{name}.{ext}"
        save(img, p, fmt, **kw)
        rel = f"img/synthetic/{name}.{ext}"
        images[rel] = (name.split("_")[0], cat, sp)
        return rel

    for i in range(20):
        sp = "train" if i % 2 == 0 else "test"
        layout_seed = rng.random()
        a = page(random.Random(rng.random()), random.Random(layout_seed))
        b = page(random.Random(rng.random()), random.Random(layout_seed))
        ra = put(a, f"doc{i:02d}_a", "PNG", "png", "document", sp)
        rb = put(b, f"doc{i:02d}_b", "PNG", "png", "document", sp)
        rq = put(a, f"doc{i:02d}_a_jpeg_q75", "JPEG", "jpg", "document", sp, quality=75)
        rd = put(scaled(a, 0.5), f"doc{i:02d}_a_down_50", "PNG", "png", "document", sp)
        rt = put(text_edit(a, rng), f"doc{i:02d}_a_text_edit", "PNG", "png", "document", sp)
        pairs += [
            {"a": ra, "b": rb, "expected": "different", "class": "different", "kind": "doc_other_text", "category": "document", "split": sp},
            {"a": ra, "b": rq, "expected": "green", "class": "reencoded", "kind": "jpeg_q75", "category": "document", "split": sp},
            {"a": ra, "b": rd, "expected": "green", "class": "reencoded", "kind": "down_50", "category": "document", "split": sp},
            {"a": ra, "b": rt, "expected": "yellow", "class": "edited", "kind": "text_edit", "category": "document", "split": sp},
            {"a": rq, "b": rt, "expected": "yellow", "class": "edited", "kind": "jpeg_q75~text_edit", "category": "document", "split": sp},
        ]

    flats = []
    for i in range(15):
        sp = "train" if i % 2 == 0 else "test"
        c = [rng.randrange(30, 225) for _ in range(3)]
        c2 = [min(255, max(0, v + rng.choice((-1, 1)) * rng.randint(4, 8))) for v in c]
        ra = put(flat(c), f"flat{i:02d}_a", "PNG", "png", "flat", sp)
        rb = put(flat(c2), f"flat{i:02d}_b", "PNG", "png", "flat", sp)
        rq = put(flat(c), f"flat{i:02d}_a_jpeg_q75", "JPEG", "jpg", "flat", sp, quality=75)
        rd = put(flat(c, dot=(rng.randrange(100, 1700), rng.randrange(100, 900))), f"flat{i:02d}_a_dot", "PNG", "png", "flat", sp)
        flats.append(ra)
        pairs += [
            {"a": ra, "b": rb, "expected": "yellow", "class": "similar", "kind": "flat_near_color", "category": "flat", "split": sp},
            {"a": ra, "b": rq, "expected": "green", "class": "reencoded", "kind": "jpeg_q75", "category": "flat", "split": sp},
            {"a": ra, "b": rd, "expected": "yellow", "class": "edited", "kind": "flat_dot", "category": "flat", "split": sp},
        ]
    for i in range(len(flats) - 2):  # flats alternate splits: pair i with i + 2, same split
        pairs.append({"a": flats[i], "b": flats[i + 2], "expected": "different", "class": "different", "kind": "flat_other_color", "category": "flat", "split": "train" if i % 2 == 0 else "test"})

    with (corpus / "pairs.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
        w.writeheader()
        w.writerows(pairs)
    with (corpus / "images.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "source", "category", "split"])
        for k, v in images.items():
            w.writerow([k, *v])
    cnt = {}
    for p in pairs:
        cnt[(p["expected"], p["class"])] = cnt.get((p["expected"], p["class"]), 0) + 1
    print(f"images {len(images)}, pairs {len(pairs)}")
    for k, v in sorted(cnt.items()):
        print(f"  {k[0]:9} {k[1]:12} {v}")


if __name__ == "__main__":
    main()
