"""Paired statistics for a project 1 run: bootstrap 95% intervals and McNemar tests on EM.

usage: python p1_okf_vs_rag/stats.py results/p1/<run>
"""
import json
import math
import sys

import numpy as np

METHODS = ["closed", "bm25", "dense", "okf-plain", "okf-llm", "okf-llm+src"]


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired 0/1 outcomes."""
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    if n == 0:
        return 1.0, b01, b10
    k = min(b01, b10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p), b01, b10


def main(run):
    rows = {m: [json.loads(x) for x in open(f"{run}/{m}.jsonl")] for m in METHODS}
    ids = [r["id"] for r in rows["closed"]]
    for m in METHODS:
        assert [r["id"] for r in rows[m]] == ids, m
    em = {m: np.array([r["em"] for r in rows[m]]) for m in METHODS}
    f1 = {m: np.array([r["f1"] for r in rows[m]]) for m in METHODS}
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(ids), size=(10000, len(ids)))
    out = {"n": len(ids), "methods": {}, "pairs": {}}
    for m in METHODS:
        bs = em[m][B].mean(1)
        out["methods"][m] = {"em": em[m].mean(), "em_ci": [np.percentile(bs, 2.5), np.percentile(bs, 97.5)],
                             "f1": f1[m].mean()}
        print(f"{m:12s} EM {em[m].mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]  F1 {f1[m].mean():.3f}")
    for a, b in [("dense", "okf-llm+src"), ("bm25", "okf-llm+src"), ("dense", "bm25"),
                 ("okf-plain", "okf-llm"), ("okf-llm", "okf-llm+src"), ("okf-plain", "okf-llm+src")]:
        d = (em[b] - em[a])[B].mean(1)
        p, b01, b10 = mcnemar(em[a], em[b])
        out["pairs"][f"{b} - {a}"] = {"diff": float(em[b].mean() - em[a].mean()),
                                     "ci": [np.percentile(d, 2.5), np.percentile(d, 97.5)],
                                     "mcnemar_p": p, "only_b_right": b01, "only_a_right": b10}
        print(f"{b} - {a}: {em[b].mean() - em[a].mean():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
              f"  McNemar p={p:.3g}  ({b01} only {b}, {b10} only {a})")
    by = {}
    for m in METHODS:
        for t in ("bridge", "comparison"):
            sel = np.array([r["qtype"] == t for r in rows[m]])
            by.setdefault(m, {})[t] = {"n": int(sel.sum()), "em": float(em[m][sel].mean())}
    out["by_type"] = by
    print("by type:", {m: {t: round(v["em"], 3) for t, v in by[m].items()} for m in METHODS})
    json.dump(out, open(f"{run}/stats.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1])
