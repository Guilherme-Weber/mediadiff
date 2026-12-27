"""End-to-end score of a `mediadiff scan --json` report against a labeled corpus (`pairs.csv`).

Green = both files are in the same green group, which is what a bulk action acts on. Yellow = an
alert links the two files or their green groups. Every false green is listed, and every rate is
printed with its 95% Wilson interval: zero or one event in a few thousand pairs is not "zero".
With a `noop` column (corpus-holdout.py) edits with no visible effect are reported both ways.

Scan the corpus with `--all-alerts`: without it the report leaves out pairs between images that are
already on review, and they would count as missed.

Usage: python scripts/corpus-score.py <corpus-dir> <report.json> [--csv <per-pair output>]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import pathlib


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "-"
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return f"{100 * p:.2f}% ({k}/{n}, 95% CI {100 * max(0, mid - half) / d:.2f}-{100 * (mid + half) / d:.2f}%)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=pathlib.Path)
    ap.add_argument("report", type=pathlib.Path)
    ap.add_argument("--csv", type=pathlib.Path)
    a = ap.parse_args()
    root = a.corpus.resolve()
    r = json.loads(a.report.read_text(encoding="utf-8"))

    def key(p: str) -> str:
        return os.path.normcase(os.path.normpath(p.removeprefix("\\\\?\\")))

    # Unit of a file: its green group, else its content hash.
    unit: dict[str, str] = {}
    hash_unit: dict[str, str] = {}
    for g in r["groups"]:
        for c in g["copies"]:
            for p in c:
                unit[key(p)] = g["hash"]
    for y in r["yellow_alerts"]:
        unit.setdefault(key(y["rep_a"]), y["hash_a"])
        unit.setdefault(key(y["rep_b"]), y["hash_b"])
    for g in r["green_groups"]:
        for m in g["members"]:
            hash_unit[m["content_hash"]] = f"g{g['id']}"
            for c in m["copies"]:
                for p in c:
                    unit[key(p)] = f"g{g['id']}"
    alert = {}
    for y in r["yellow_alerts"]:
        ua, ub = (hash_unit.get(y[h], y[h]) for h in ("hash_a", "hash_b"))
        alert[frozenset((ua, ub))] = y["class"]
    skipped = {key(s["path"]) for s in r["skipped_images"]}

    with (a.corpus / "pairs.csv").open(newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    for p in pairs:
        ka, kb = key(str(root / p["a"])), key(str(root / p["b"]))
        ua, ub = unit.get(ka, ka), unit.get(kb, kb)
        p["got"] = "green" if ua == ub else "yellow" if frozenset((ua, ub)) in alert else "none"
        p["skipped"] = int(ka in skipped or kb in skipped)

    print(f"mediadiff {r['version']}: {len(pairs)} pairs, {sum(p['skipped'] for p in pairs)} with a skipped image")
    m = collections.Counter((p["expected"], p["got"]) for p in pairs)
    print("\nexpected    green  yellow    none")
    for e in ("green", "yellow", "different"):
        print(f"{e:<10}" + "".join(f"{m[e, g]:>7} " for g in ("green", "yellow", "none")))

    def false_green(ps: list[dict]) -> str:
        return wilson(sum(p["got"] == "green" for p in ps), len(ps))

    neg = [p for p in pairs if p["expected"] != "green"]
    print(f"\nfalse green, labels as built:          {false_green(neg)}")
    print(f"false green, without invisible edits:  {false_green([p for p in neg if p.get('noop', '0') != '1'])}")
    print(f"different -> green:                    {false_green([p for p in neg if p['expected'] == 'different'])}")
    pos = [p for p in pairs if p["expected"] == "green"]
    print(f"green recall:                          {wilson(sum(p['got'] == 'green' for p in pos), len(pos))}")
    print(f"green or yellow (nothing missed):      {wilson(sum(p['got'] != 'none' for p in pos), len(pos))}")
    yel = [p for p in pairs if p["expected"] == "yellow"]
    print(f"yellow found (green or yellow):        {wilson(sum(p['got'] != 'none' for p in yel), len(yel))}")

    print("\nfalse greens:")
    for p in neg:
        if p["got"] == "green":
            print(f"  {p['category']:<14} {p['kind']:<18} noop={p.get('noop', '?')}  {p['a']}  {p['b']}")
    print("\nmissed (no link at all) by kind:")
    miss = collections.Counter((p["expected"], p["kind"]) for p in pairs if p["got"] == "none" and p["expected"] != "different")
    for (e, k), n in miss.most_common(20):
        print(f"  {n:>5}  {e:<7} {k}")
    if a.csv:
        with a.csv.open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pairs[0]))
            w.writeheader()
            w.writerows(pairs)


if __name__ == "__main__":
    main()
