"""Project 1: answer HotpotQA questions with RAG baselines and with an agent walking an OKF wiki.

usage: python p1_okf_vs_rag/run.py --n 20 --methods bm25,okf-plain,okf-llm
Writes results/p1/<tag>/<method>.jsonl and prints one summary line per method.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from okflab import compile as okc  # noqa: E402
from okflab import okf  # noqa: E402
from okflab.answer import Walker, rag  # noqa: E402
from okflab.data import load_hotpot  # noqa: E402
from okflab.llm import LLM  # noqa: E402
from okflab.metrics import em, f1  # noqa: E402
from okflab.retrieve import BM25, Dense  # noqa: E402


def summary(rows):
    n = len(rows)
    rec = sum(len(set(r["gold"]) & set(r["seen"])) / len(r["gold"]) for r in rows) / n
    both = sum(set(r["gold"]) <= set(r["seen"]) for r in rows) / n
    return {"n": n, "em": sum(r["em"] for r in rows) / n, "f1": sum(r["f1"] for r in rows) / n,
            "gold_recall": rec, "both_gold": both, "in_tok": sum(r["in"] for r in rows) / n,
            "out_tok": sum(r["out"] for r in rows) / n, "calls": sum(r["calls"] for r in rows) / n,
            "sec": sum(r["sec"] for r in rows) / n, "overflow": sum(bool(r.get("overflow")) for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="closed,bm25,dense,okf-plain,okf-llm,okf-llm+src")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    llm = LLM()
    tag = a.tag or f"n{a.n}_s{a.seed}_{llm.model.replace('/', '_').replace(':', '_')}"
    out = f"results/p1/{tag}"
    os.makedirs(out, exist_ok=True)
    qs, corpus, lead = load_hotpot(a.n, a.seed)
    titles = list(corpus)
    print(f"{len(qs)} questions, {len(corpus)} documents, model {llm.model}", flush=True)
    for method in a.methods.split(","):
        t0 = time.time()
        if method == "closed":
            ret = None
        elif method == "bm25":
            ret = BM25([f"{t} {corpus[t]}" for t in titles])
        elif method == "dense":
            ret = Dense([f"{t}: {corpus[t]}" for t in titles])
        else:
            mode = method[len("okf-"):]
            bdir = f"bundles/{tag}/{mode}"
            stats, _ = okc.build(corpus, bdir, mode=mode, llm=llm, lead=lead, workers=a.workers)
            errs = okf.check(bdir)
            assert not errs, errs[:5]
            json.dump(stats, open(f"{out}/compile_{mode}.json", "w"), indent=1)
            print(f"  compiled {mode}: {stats}", flush=True)
            bundle = okf.Bundle(bdir)
            _, root = okf.parse(open(f"{bdir}/index.md").read())
            walker = Walker(bundle, root.strip())
        def one(q):
            if method in ("closed", "bm25", "dense"):
                r = rag(llm, ret, titles, corpus, q["question"], k=a.k)
            else:
                r = walker.run(llm, q["question"], steps=a.steps)
            r.update(id=q["id"], q=q["question"], gold_answer=q["answer"], gold=q["gold"], qtype=q["type"],
                     em=em(r["pred"], q["answer"]), f1=f1(r["pred"], q["answer"]))
            return r

        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, qs))
        with open(f"{out}/{method}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        s = summary(rows)
        s["wall"] = round(time.time() - t0, 1)
        json.dump(s, open(f"{out}/{method}.summary.json", "w"), indent=1)
        print(method, " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()), flush=True)


if __name__ == "__main__":
    main()
