"""Spike d, step 4: thresholds on the train split, confusion matrices on the test split.

Called through `corpus-eval.py report <corpus> <scored.csv> <out.md> [name=czkawka.json ...]`.
"""

from __future__ import annotations

import csv
import json
import pathlib
from collections import Counter, defaultdict

import numpy as np

LEVELS = ["green", "yellow", "different"]
COLS = ["green", "yellow", "different"]


def f(r, k, default=np.nan):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else default


def truthy(v) -> bool:
    return str(v) in ("True", "1", "true")


def matrix(rows, pred, title) -> list[str]:
    m = defaultdict(Counter)
    for r in rows:
        m[r["expected"]][pred(r)] += 1
    out = [f"**{title}**", "", "| expected \\ predicted | green | yellow | different | total |", "| --- | ---: | ---: | ---: | ---: |"]
    for lv in LEVELS + ["near"]:
        if not m[lv]:
            continue
        tot = sum(m[lv].values())
        cells = []
        for c in COLS:
            n = m[lv][c]
            bad = (lv != "green" and c == "green") or (lv == "green" and c != "green")
            cells.append(f"**{n}**" if bad and n else str(n))
        out.append(f"| {lv} | {' | '.join(cells)} | {tot} |")
    g = sum(m["green"].values()) or 1
    ng = sum(sum(m[lv].values()) for lv in ("yellow", "different")) or 1
    fg = m["yellow"]["green"] + m["different"]["green"]
    out += ["", f"green recall {m['green']['green'] / g:.1%}; false green {fg} of {ng} ({fg / ng:.2%}); near pairs called green {m['near']['green']}", ""]
    return out


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    # Mid-ranks: hashes and cosines of 1.0 tie a lot, and ties count one half.
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main(argv: list[str]) -> None:
    corpus, scored, out = pathlib.Path(argv[0]), argv[1], pathlib.Path(argv[2])
    czk = [a.split("=", 1) for a in argv[3:] if not a.startswith("noop=")]
    noop_file = next((a[5:] for a in argv[3:] if a.startswith("noop=")), None)
    # s0066 is one flat color: every crop, turn and mirror of it is the same picture, so its
    # construction labels are meaningless. Left out of every count.
    DEGENERATE = ("s0066",)
    rows = [r for r in csv.DictReader(open(scored, encoding="utf-8")) if not r.get("error") and not any(d in r["a"] or d in r["b"] for d in DEGENERATE)]
    # Real pairs reviewed by eye (contact sheets): labeled by construction as different or
    # burst, they are the same picture saved twice in the library.
    REVIEWED_GREEN = {frozenset(x) for x in (("src/s0658.jpg", "src/s0659.jpg"), ("src/s0677.jpg", "src/s0678.jpg"), ("src/s0437.jpg", "src/s0438.jpg"), ("src/s0416.jpg", "src/s0417.jpg"))}
    for r in rows:
        if frozenset((r["a"], r["b"])) in REVIEWED_GREEN:
            r["expected"], r["class"], r["kind"] = "green", "reencoded", r["kind"] + "+reviewed_duplicate"
    # Edits that changed nothing visible (scripts/corpus-noop.py) are the same picture: green.
    relabeled = Counter()
    if noop_file:
        noop = {(r["a"], r["b"]) for r in csv.DictReader(open(noop_file, encoding="utf-8")) if r["noop"] == "1"}
        for r in rows:
            if (r["a"], r["b"]) in noop:
                r["expected"], r["class"] = "green", "noop_edit"
                relabeled[r["kind"]] += 1
    errors = [r for r in csv.DictReader(open(scored, encoding="utf-8")) if r.get("error")]
    # The split of a pair is the split of its two images; a pair across splits (the builder
    # made some before it learned not to) would leak a test source into training.
    isplit = {r["path"]: r["split"] for r in csv.DictReader(open(corpus / "images.csv", encoding="utf-8"))}
    for r in rows:
        sa, sb = isplit.get(r["a"], r["split"]), isplit.get(r["b"], r["split"])
        r["split"] = sa if sa == sb else "cross"
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    cross = len(rows) - len(train) - len(test)
    md = ["# Spike d raw report", "", f"pairs scored {len(rows)} (train {len(train)}, test {len(test)}, across splits and left out of fitting and test {cross}), decode errors {len(errors)}", ""]
    if relabeled:
        md += [f"Edits with no visible effect relabeled green: {sum(relabeled.values())} (" + ", ".join(f"{k} {n}" for k, n in relabeled.most_common()) + ")", ""]

    cnt = Counter((r["expected"], r["class"]) for r in rows)
    md += ["## Corpus", "", "| expected | class | pairs |", "| --- | --- | ---: |"]
    md += [f"| {a} | {b} | {n} |" for (a, b), n in sorted(cnt.items())]
    md += ["", "| category | pairs |", "| --- | ---: |"]
    md += [f"| {a} | {n} |" for a, n in sorted(Counter(r["category"] for r in rows).items())]
    md.append("")

    # --- single signals -----------------------------------------------------------------------
    cos_keys = sorted(k for k in rows[0] if k.startswith("cos_"))
    signals = [("phash_id", -1), ("dhash_id", -1), ("phash8", -1), ("dhash8", -1)] + [(k, 1) for k in cos_keys]
    md += ["## Single signals", "", "AUC green vs not green, and yellow vs different (all splits); false green on test when the cut is set on train to keep 95% / 80% of the greens; the same with the attribute check first (animation, alpha, 16 bits never green):", "", "| signal | AUC green | AUC yellow/diff | AUC green, extreme_ar | FG @95% | FG @80% | FG @95% + attributes | FG @80% + attributes |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, sign in signals:
        g = [sign * f(r, key) for r in rows if r["expected"] == "green"]
        n = [sign * f(r, key) for r in rows if r["expected"] in ("yellow", "different")]
        y = [sign * f(r, key) for r in rows if r["expected"] == "yellow"]
        d = [sign * f(r, key) for r in rows if r["expected"] == "different"]
        ge = [sign * f(r, key) for r in rows if r["expected"] == "green" and r["category"] == "extreme_ar"]
        ne = [sign * f(r, key) for r in rows if r["expected"] != "green" and r["category"] == "extreme_ar"]
        fgs = []
        for gate in (False, True):
            for q in (0.05, 0.20):
                tr = sorted(sign * f(r, key) for r in train if r["expected"] == "green" and not np.isnan(f(r, key)))
                cut = tr[int(q * len(tr))]
                nong = [r for r in test if r["expected"] in ("yellow", "different")]
                bad = sum(sign * f(r, key) >= cut and not (gate and r["blocks"]) for r in nong)
                fgs.append(f"{bad / len(nong):.1%}")
        md.append(f"| {key} | {auc(g, n):.4f} | {auc(y, d):.4f} | {auc(ge, ne):.4f} | {' | '.join(fgs)} |")
    md.append("")

    # --- layered verification -------------------------------------------------------------------
    def eligible(r):
        return not truthy(r["exact"]) and not truthy(r["same_pixels"]) and not r["blocks"] and r["orient"] == "0" and not np.isnan(f(r, "px_cell_err"))

    def fit_green(tiny: bool, ks):
        el = [r for r in train if eligible(r) and truthy(r["tiny"]) == tiny]
        ng = [(f(r, ks[0], 9), f(r, ks[1], 9)) for r in el if r["expected"] in ("yellow", "different")]
        gr = [(f(r, ks[0], 9), f(r, ks[1], 9)) for r in el if r["expected"] == "green"]
        best = (0, -np.inf, -np.inf)  # no feasible cut: nothing is green
        c0 = sorted({a for a, _ in gr})
        c1 = sorted({b for _, b in gr})
        step0, step1 = max(1, len(c0) // 150), max(1, len(c1) // 150)
        ng_arr = np.array(ng) if ng else np.zeros((0, 2))
        gr_arr = np.array(gr) if gr else np.zeros((0, 2))
        for t0 in c0[::step0] + c0[-1:]:
            blocked = ng_arr[ng_arr[:, 0] <= t0][:, 1]
            lim = blocked.min() if len(blocked) else np.inf
            ok1 = [t for t in c1[::step1] + c1[-1:] if t < lim]
            if not ok1:
                continue
            t1 = max(ok1)
            rec = int(((gr_arr[:, 0] <= t0) & (gr_arr[:, 1] <= t1)).sum())
            if rec > best[0]:
                best = (rec, t0, t1)
        return ks, best[1], best[2], best[0], len(gr), len(ng)

    KEYS = {
        False: [("px_cell_err", "px_cell_bias"), ("pxc_cell_err", "pxc_cell_bias"), ("pxc_cell_err", "px_cell_err"), ("pxc_max", "px_cell_err"), ("pxc_cell_err", "px_p99"), ("pxc_cell_err", "pxc_glob_bias"), ("px_cell_err", "pxc_glob_bias"), ("pxc_cell_bias", "pxc_glob_bias")],
        True: [("px_max", "px_mean"), ("px_cell_err", "px_max"), ("px_p99", "px_mean")],
    }
    md += ["## Layered verification", "", "Green rule candidates fitted on train (largest green recall with zero train false green):", ""]
    gfit = {}
    for tiny in (False, True):
        fits = [fit_green(tiny, ks) for ks in KEYS[tiny]]
        for ks, t0, t1, rec, ng_, nn_ in fits:
            md.append(f"- {'tiny (< 64 px)' if tiny else 'regular'}: {ks[0]} <= {t0:.4f} and {ks[1]} <= {t1:.4f} -> {rec}/{ng_} train greens, 0/{nn_} train non-greens")
        gfit[tiny] = max(fits, key=lambda x: x[3])
    md += ["", "Chosen: " + "; ".join(f"{'tiny' if t else 'regular'} {v[0][0]} <= {v[1]:.4f} and {v[0][1]} <= {v[2]:.4f}" for t, v in gfit.items()), ""]
    def green_ok(r):
        if truthy(r["exact"]):
            return True
        if r["blocks"]:
            return False
        if truthy(r["same_pixels"]):
            return True
        if not eligible(r):
            return False
        ks, t0, t1, *_ = gfit[truthy(r["tiny"])]
        return f(r, ks[0]) <= t0 and f(r, ks[1]) <= t1

    def crop_ok(r, ncc=0.9, err=0.06):
        return f(r, "reg_ncc", 0) >= ncc and f(r, "reg_cell_err", 9) <= err

    def fit_yellow(keys):
        cand = {k: sorted({f(r, k) for r in train if not np.isnan(f(r, k))}) for k in keys}
        yd = [r for r in train if r["expected"] in ("yellow", "different") and not green_ok(r)]
        best = (-1, None)
        grids = [cand[k][:: max(1, len(cand[k]) // 60)] for k in keys]
        import itertools

        for ts in itertools.product(*grids):
            acc = sum((any(f(r, k) >= t for k, t in zip(keys, ts)) or crop_ok(r) or (r["orient"] != "0" and f(r, "px_cell_err", 9) <= 0.08)) == (r["expected"] == "yellow") for r in yd)
            if acc > best[0]:
                best = (acc, ts)
        return dict(zip(keys, best[1]))

    variants = {
        "hash only (pHash8)": ["phash8_neg"],
        "SSCD": ["cos_sscd_squash"],
        "SSCD + DINOv2 ViT-S": ["cos_sscd_squash", "cos_dinos_squash"],
        "SSCD + DINOv2 ViT-B": ["cos_sscd_squash", "cos_dinob_squash"],
        "SSCD letterbox": ["cos_sscd_letterbox"],
        "SSCD letterbox + DINOv2 ViT-S letterbox": ["cos_sscd_letterbox", "cos_dinos_letterbox"],
        "SSCD letterbox + DINOv2 ViT-B letterbox": ["cos_sscd_letterbox", "cos_dinob_letterbox"],
        "DINOv2 ViT-S": ["cos_dinos_squash"],
    }
    for r in rows:
        r["phash8_neg"] = str(-f(r, "phash8"))
    layered = {}
    for name, keys in variants.items():
        if any(k not in rows[0] for k in keys):
            continue
        ty = fit_yellow(keys)

        def pred(r, ty=ty):
            if green_ok(r):
                return "green"
            if crop_ok(r) or (r["orient"] != "0" and f(r, "px_cell_err", 9) <= 0.08):
                return "yellow"
            if any(f(r, k) >= t for k, t in ty.items()):
                return "yellow"
            return "different"

        layered[name] = pred
        md += [f"Yellow cuts for '{name}': " + ", ".join(f"{k} >= {t:.4f}" for k, t in ty.items()), ""]
        md += matrix(test, pred, f"Layered verification, similarity by {name} (test split)")
    main_pred = layered.get("SSCD letterbox") or next(iter(layered.values()))
    md += matrix(rows, main_pred, "Layered verification with SSCD letterbox, all pairs (train + test)")

    # Per class and per kind detail for the main variant.
    md += ["## Detail per kind (layered, SSCD letterbox, all pairs)", "", "| expected | kind | n | green | yellow | different |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    det = defaultdict(Counter)
    for r in rows:
        det[(r["expected"], r["kind"])][main_pred(r)] += 1
    for (e, k), c in sorted(det.items()):
        md.append(f"| {e} | {k} | {sum(c.values())} | {c['green']} | {c['yellow']} | {c['different']} |")
    md.append("")

    # Errors listed for review.
    md += ["## False greens and unlabeled pairs called green (layered, SSCD letterbox), all pairs", ""]
    for r in rows:
        p = main_pred(r)
        if (r["expected"] in ("yellow", "different") and p == "green") or (r["expected"] == "near" and p == "green"):
            md.append(f"- {r['expected']}/{r['kind']} -> {p}: {r['a']} | {r['b']} (cell_err {f(r, 'px_cell_err'):.4f}, bias {f(r, 'px_cell_bias'):.4f}, max {f(r, 'px_max'):.4f}, blocks {r['blocks'] or '-'}, sscd {f(r, 'cos_sscd_letterbox'):.4f})")
    md.append("")

    # Candidate recall: would the pair be proposed at all?
    # Exact bytes and same pixels are found by their hashes (Stage 1-2), not by the search.
    md += ["## Candidate generation recall (pair proposed by exact bytes, same pixels, the embedding or the 8-orientation hash)", "", "| rule | " + " | ".join(LEVELS) + " | green, extreme_ar | yellow, extreme_ar |", "| --- |" + " ---: |" * (len(LEVELS) + 2)]
    for mode in ("squash", "letterbox"):
        for c, h in ((0.8, None), (0.7, None), (0.6, None), (0.8, 40), (0.7, 48), (0.5, 48)):
            def prop(r, c=c, h=h, mode=mode):
                return truthy(r["exact"]) or truthy(r["same_pixels"]) or f(r, f"cos_sscd_{mode}", 0) >= c or (h is not None and f(r, "phash8", 999) <= h)

            vals = []
            for lv in LEVELS:
                sub = [r for r in rows if r["expected"] == lv]
                vals.append(f"{sum(prop(r) for r in sub) / max(1, len(sub)):.1%}")
            for lv in ("green", "yellow"):
                sub = [r for r in rows if r["expected"] == lv and r["category"] == "extreme_ar"]
                vals.append(f"{sum(prop(r) for r in sub) / max(1, len(sub)):.1%}")
            rule = f"SSCD {mode} >= {c}" + (f" or pHash8 <= {h}" if h is not None else "")
            md.append(f"| {rule} | {' | '.join(vals)} |")
    md.append("")

    # Costs.
    md += ["## Cost per pair (Python/NumPy, one thread; Rust will be faster)", "", "| step | mean ms | p95 ms | pairs |", "| --- | ---: | ---: | ---: |"]
    for k in ("t_exact", "t_hash", "t_frame", "t_reg"):
        v = np.array([f(r, k) * 1000 for r in rows if not np.isnan(f(r, k)) and f(r, k) > 0])
        if len(v):
            md.append(f"| {k[2:]} | {v.mean():.2f} | {np.percentile(v, 95):.2f} | {len(v)} |")
    metas = []
    for p in (corpus / "feat").glob("*.npz"):
        z = np.load(p)
        if "meta" in z.files:
            metas.append(json.loads(str(z["meta"])))
    for k in ("t_decode", "t_thumb", "t_hash"):
        v = np.array([m[k] * 1000 for m in metas])
        md.append(f"| per image: {k[2:]} | {v.mean():.2f} | {np.percentile(v, 95):.2f} | {len(v)} |")
    md.append("")

    # Czkawka.
    if czk:
        img = {r["path"]: (r["source"], r["category"]) for r in csv.DictReader(open(corpus / "images.csv", encoding="utf-8"))}
        related = set()
        for r in csv.DictReader(open(corpus / "pairs.csv", encoding="utf-8")):
            if r["expected"] == "different":
                continue
            related.add(frozenset((img[r["a"]][0], img[r["b"]][0])))
        md += ["## Czkawka CLI 12.0.2 on the same corpus", ""]
        for name, path in czk:
            groups = json.load(open(path, encoding="utf-8"))
            gid = {}
            sizes = []
            mixed = 0
            for i, g in enumerate(groups):
                members = []
                for e in g:
                    p = pathlib.Path(e["path"]).resolve()
                    rel = p.relative_to(corpus.resolve()).as_posix()
                    gid[rel] = i
                    members.append(rel)
                sizes.append(len(members))
                srcs = {img[m][0] for m in members if m in img}
                if any(frozenset((x, y)) not in related for x in srcs for y in srcs if x < y):
                    mixed += 1

            def pred(r, gid=gid):
                return "green" if r["a"] in gid and gid.get(r["a"]) == gid.get(r["b"]) else "different"

            md += [f"### {name}", "", f"{len(groups)} groups, largest {max(sizes) if sizes else 0} files, {mixed} groups join sources that no labeled pair relates", ""]
            md += matrix(rows, pred, f"Czkawka {name}, all pairs (one level: grouped = green)")
            det = defaultdict(Counter)
            for r in rows:
                if r["expected"] != "green" and pred(r) == "green":
                    det[r["expected"]][r["kind"]] += 1
            md.append("False greens by kind: " + "; ".join(f"{e}: " + ", ".join(f"{k} {n}" for k, n in c.most_common()) for e, c in det.items()))
            md.append("")

    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out}")
