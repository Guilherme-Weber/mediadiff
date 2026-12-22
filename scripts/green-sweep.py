"""What each cut of the green rule would do, from the outputs of `examples/pair_eval.rs metrics`.

Usage: python scripts/green-sweep.py <metrics.jsonl> [--cell 0.0206 ...] [--bias 0.00276 0.004 ...]

Input rows carry the columns of `pairs.csv` (corpus-holdout.py). Edits with no visible effect
(`noop`) are left out. Choose a cut on one corpus and confirm it on another: the best row of the
corpus it was chosen on proves nothing.
"""

import argparse
import collections
import json
import math


def upper(k: int, n: int) -> float:
    """Upper end of the 95% Wilson interval."""
    z, p = 1.96, k / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics")
    ap.add_argument("--cell", type=float, nargs="+", default=[0.0206, 0.03])
    ap.add_argument("--bias", type=float, nargs="+", default=[0.00276, 0.0035, 0.004, 0.0045, 0.005, 0.006, 0.008])
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.metrics, encoding="utf-8")]
    rows = [r for r in rows if "error" not in r and r.get("noop") != "1"]
    pos = [r for r in rows if r["expected"] == "green"]
    neg = [r for r in rows if r["expected"] != "green"]

    def green(r: dict, ce: float, cb: float) -> bool:
        if r["got"] in ("Exact", "SamePixels") or r["tiny"]:
            return r["certainty"] == "Green"
        f = r.get("frame")
        return bool(f) and not r["blocks"] and r["orient"] == 0 and r["ar_log"] <= 0.0201 and f["cell_err"] <= ce and f["cell_bias"] <= cb

    print(f"{len(pos)} duplicates, {len(neg)} others")
    for ce in a.cell:
        for cb in a.bias:
            fg = [r for r in neg if green(r, ce, cb)]
            k = sum(green(r, ce, cb) for r in pos)
            kinds = dict(collections.Counter(r["kind"] for r in fg))
            print(f"cell {ce:.4f} bias {cb:.5f}: recall {100 * k / len(pos):5.1f}%  false green {len(fg):3} "
                  f"({100 * len(fg) / len(neg):.2f}%, up to {100 * upper(len(fg), len(neg)):.2f}%)  {kinds}")


if __name__ == "__main__":
    main()
