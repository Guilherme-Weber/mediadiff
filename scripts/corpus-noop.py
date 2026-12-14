"""Spike d, label check: did an edit change anything visible?

Edits are labeled yellow by construction, but some do nothing a person can see (a hue shift on a
gray picture, a pixel edit inside a fully transparent area, a patch copied over a flat area).
For every yellow 'edited' pair whose coarse error is small, this compares the edited image with
the source passed through the same encoder the builder used for that variant (JPEG q90 for JPEG
sources, lossless otherwise), so only the edit itself is measured, at native resolution (edits
keep the size; crops and turns are never no-ops), in Oklab over black and white when there is
alpha. Pairs whose edit changed under 0.05% of the pixels by more than 0.02 (about one JND)
are written as no-ops: the pair is then a plain re-encode (or the same pixels).

Usage: python scripts/corpus-noop.py <corpus> <scored.csv> <out.csv>
"""

import csv
import importlib.util
import io
import pathlib
import sys

import numpy as np
from PIL import Image, ImageOps

spec = importlib.util.spec_from_file_location("ce", pathlib.Path(__file__).with_name("corpus-eval.py"))
ce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ce)


def load(p: pathlib.Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGBA"))


def main() -> None:
    corpus, scored, out = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    rows = [r for r in csv.DictReader(open(scored, encoding="utf-8")) if not r.get("error")]
    res = []
    for r in rows:
        if r["expected"] != "yellow" or r["class"] != "edited" or r["blocks"]:
            continue
        k = r["kind"]
        if any(x in k for x in ("crop", "rot", "mirror", "first_frame", "8bit", "flatten", "alpha", "orientation")):
            continue
        if float(r.get("pxc_cell_err") or r.get("px_cell_err") or 9) > 0.03:
            continue
        a, b = load(corpus / r["a"]), load(corpus / r["b"])
        if r["b"].endswith(".jpg") and r["a"].endswith(".jpg"):
            buf = io.BytesIO()
            Image.fromarray(a[..., :3]).save(buf, "JPEG", quality=90)
            a = load(buf)
        if a.shape != b.shape:
            continue
        alpha = bool(a[..., 3].min() < 255 or b[..., 3].min() < 255)
        errs = [np.sqrt(((x - y) ** 2).sum(-1)) for x, y in zip(ce.lab_layers(a, alpha), ce.lab_layers(b, alpha))]
        err = np.maximum.reduce(errs)
        changed = float((err > 0.02).mean())
        res.append({"a": r["a"], "b": r["b"], "kind": k, "changed": changed, "max": float(err.max()), "noop": int(changed < 0.0005)})
    with open(out, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    print(f"checked {len(res)} same-size edits, no-ops {sum(x['noop'] for x in res)}")


if __name__ == "__main__":
    main()
