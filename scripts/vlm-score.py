"""Table of vision models over the same labeled pairs (outputs of `examples/pair_eval.rs vlm`).

Usage: python scripts/vlm-score.py <baseline.jsonl> [<other.jsonl> ...] [--min-confidence 0.70]

Each input line needs `label` (one of the four classes), `mode`, `pred`, `confidence`, `ms`. An
optional `alt` holds a second acceptable label for a pair two people could read differently.
- class: exact class (or `alt`), errors count as wrong; 95% Wilson interval.
- queue: the review queue the app ends up showing (Variant, Similar, Unrelated), with the app's
  confidence cut; below it the deterministic category stays.
- hidden: related pairs sent to Unrelated, the only mistake that takes a pair out of the review.
- p: exact McNemar test on `class` against the first file.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
from collections import Counter

QUEUE = {"same_artwork_variant": "variant", "same_character_diff_pose": "similar",
         "same_series_template": "similar", "unrelated": "unrelated"}


def wilson(k: int, n: int) -> str:
    if n == 0:
        return "-"
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * p:.1f}% ({100 * (c - h):.0f}-{100 * (c + h):.0f})"


def mcnemar(a: list[bool], b: list[bool]) -> float:
    x, y = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b))
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2**n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--min-confidence", type=float, default=0.70)
    a = ap.parse_args()
    base = None
    print("| model | class | queue | hidden | errors | median s | p |\n| --- | --- | --- | --- | ---: | ---: | ---: |")
    detail = []
    for f in a.files:
        rows = sorted((json.loads(x) for x in open(f, encoding="utf-8")), key=lambda r: r["id"])
        ok, queue, hidden, related = [], [], 0, 0
        for r in rows:
            labels = {r["label"], r.get("alt") or r["label"]}
            ok.append(r.get("pred") in labels)
            q = "similar" if r["mode"] == "similar" else "variant"
            if r.get("confidence", 0) >= a.min_confidence:
                q = QUEUE.get(r.get("pred"), q)
            queue.append(q in {QUEUE[x] for x in labels})
            if "unrelated" not in labels:
                related += 1
                hidden += q == "unrelated"
        ids = [r["id"] for r in rows]
        if base is None:
            base = (ids, ok)
        assert ids == base[0], f"{f}: not the same pairs"
        n = len(rows)
        name = pathlib.Path(f).stem
        print(f"| {name} | {wilson(sum(ok), n)} | {wilson(sum(queue), n)} | {hidden}/{related} "
              f"| {sum('error' in r for r in rows)} | {statistics.median(r['ms'] for r in rows) / 1000:.1f} "
              f"| {mcnemar(base[1], ok):.3f} |")
        detail.append((name, Counter((r["label"], r.get("pred", "error")) for r in rows),
                       Counter(r["label"] for r in rows)))
    for name, conf, tot in detail:
        print(f"\n{name}: label -> prediction")
        for lab in QUEUE:
            print(f"  {lab} ({tot[lab]}): " + ", ".join(f"{p} {c}" for (l, p), c in conf.most_common() if l == lab))


if __name__ == "__main__":
    main()
