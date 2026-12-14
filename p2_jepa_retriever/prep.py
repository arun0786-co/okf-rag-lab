"""Project 2 data: HotpotQA bridge questions as (question, hop-1 page, hop-2 page) triples, embedded.

Hop order: in a bridge question the second page holds the answer. A pair is
kept only when exactly one of its two gold paragraphs contains the answer
string; that one is hop 2. Writes data/p2/{train,dev}.npz and data/p2/dev_corpus.npz.
"""
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
QP = "Represent this sentence for searching relevant passages: "
OUT = "data/p2"


def triples(paths):
    keep, skipped, corpus = [], 0, {}
    for p in paths:
        for r in pq.read_table(p).to_pylist():
            paras = {t: "".join(s).strip() for t, s in zip(r["context"]["title"], r["context"]["sentences"])}
            for t, x in paras.items():
                corpus.setdefault(t, x)
            if r["type"] != "bridge":
                continue
            gold = sorted(set(r["supporting_facts"]["title"]))
            if len(gold) != 2 or any(g not in paras for g in gold):
                skipped += 1
                continue
            has = [r["answer"].lower() in paras[g].lower() for g in gold]
            if sum(has) != 1:
                skipped += 1
                continue
            h2 = gold[has.index(True)]
            h1 = gold[1 - has.index(True)]
            keep.append((r["id"], r["question"], h1, h2))
    return keep, skipped, corpus


def text(t, corpus):
    return f"{t}: {corpus[t]}"


def main():
    os.makedirs(OUT, exist_ok=True)
    m = SentenceTransformer(MODEL, device="mps")
    enc = lambda xs: m.encode(xs, normalize_embeddings=True, batch_size=128, show_progress_bar=False).astype(np.float16)
    for split, paths in [("dev", ["data/hotpot_dev_distractor.parquet"]),
                         ("train", ["data/hotpot_train_distractor.parquet", "data/hotpot_train_distractor_2.parquet"])]:
        tr, skipped, corpus = triples(paths)
        print(split, "kept", len(tr), "skipped", skipped, "corpus", len(corpus), flush=True)
        titles = sorted({t for x in tr for t in x[2:]}) if split == "train" else sorted(corpus)
        idx = {t: i for i, t in enumerate(titles)}
        E = enc([text(t, corpus) for t in titles])
        Q = enc([QP + x[1] for x in tr])
        # training-free baseline: re-encode question + hop-1 text as one query
        R = enc([QP + x[1] + " " + corpus[x[2]] for x in tr])
        np.savez(f"{OUT}/{split}.npz", Q=Q, R=R, h1=np.array([idx[x[2]] for x in tr]),
                 h2=np.array([idx[x[3]] for x in tr]), E=E, titles=np.array(titles, dtype=object),
                 ids=np.array([x[0] for x in tr], dtype=object), questions=np.array([x[1] for x in tr], dtype=object))
        print(split, "saved", E.shape, Q.shape, flush=True)


if __name__ == "__main__":
    sys.exit(main())
