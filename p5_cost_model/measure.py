"""Project 5: a cost model for retrieval, checked against measurements.

Part A, search time. Brute-force dense search does N*d multiply-adds per query;
BM25 touches the posting lists of the query words, which grow with N. Fit
time = a + b*N on N <= 16k pages, predict N = 66,581, then measure it.

Part B, agent tokens. The agent resends the whole conversation on each call,
so with s calls, a first prompt of P tokens and m tokens added per step,
    tokens_in = s*P + m * s*(s-1)/2.
Fit P and m on the plain-wiki run, predict the two llm-wiki runs, compare.

usage: python p5_cost_model/measure.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from okflab.retrieve import BM25  # noqa: E402

SIZES = [1000, 2000, 4000, 8000, 16000]
FULL = 66581
NQ = 200


def timeit(fn, qs, reps=3):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        for q in qs:
            fn(q)
        best = min(best, (time.perf_counter() - t0) / len(qs))
    return best


def part_a():
    z = np.load("data/p2/dev.npz", allow_pickle=True)
    E = z["E"].astype(np.float32)
    Q = z["Q"][:NQ].astype(np.float32)
    questions = list(z["questions"][:NQ])
    import pyarrow.parquet as pq
    text = {}
    for r in pq.read_table("data/hotpot_dev_distractor.parquet").to_pylist():
        for t, s in zip(r["context"]["title"], r["context"]["sentences"]):
            text.setdefault(t, "".join(s))
    docs = [f"{t} {text[t]}" for t in z["titles"]]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(docs))
    rows = []
    for n in SIZES + [FULL]:
        idx = order[:n]
        En = E[idx]
        dense = timeit(lambda q: np.argpartition(-(En @ q), 10)[:10], Q)
        bm = BM25([docs[i] for i in idx])
        lex = timeit(lambda q: bm.search(q, k=10), questions)
        rows.append({"N": n, "dense_ms": dense * 1e3, "bm25_ms": lex * 1e3,
                     "dense_mb": En.nbytes / 2**20})
        print(rows[-1], flush=True)
    out = {"rows": rows}
    for key in ("dense_ms", "bm25_ms"):
        x = np.array([r["N"] for r in rows[:-1]], float)
        y = np.array([r[key] for r in rows[:-1]])
        b, a = np.polyfit(x, y, 1)
        pred = a + b * FULL
        meas = rows[-1][key]
        out[key] = {"a": a, "b_per_1k": b * 1000, "pred_full": pred, "meas_full": meas,
                    "err_pct": 100 * (pred - meas) / meas}
        print(key, out[key], flush=True)
    return out


def part_b(run="results/p1/n20_s0_qwen3.5_4b"):
    def load(m):
        return [json.loads(x) for x in open(f"{run}/{m}.jsonl")]
    fit = load("okf-plain")
    s = np.array([r["calls"] for r in fit], float)
    y = np.array([r["in"] for r in fit], float)
    X = np.stack([s, s * (s - 1) / 2], 1)
    (P, m), *_ = np.linalg.lstsq(X, y, rcond=None)
    out = {"fit_on": "okf-plain", "P": P, "m": m}
    for meth in ("okf-plain", "okf-llm", "okf-llm+src"):
        rows = load(meth)
        s = np.array([r["calls"] for r in rows], float)
        y = np.array([r["in"] for r in rows], float)
        pred = s * P + m * s * (s - 1) / 2
        out[meth] = {"mean_meas": y.mean(), "mean_pred": pred.mean(),
                     "err_pct_of_mean": 100 * (pred.mean() - y.mean()) / y.mean(),
                     "median_abs_err_pct": float(np.median(np.abs(pred - y) / y) * 100)}
        print(meth, out[meth], flush=True)
    return out


def main():
    os.makedirs("results/p5", exist_ok=True)
    res = {"A": part_a(), "B": part_b()}
    json.dump(res, open("results/p5/cost.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
