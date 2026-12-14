"""Retrievers over a list of documents: BM25 (lexical) and dense (embeddings)."""
import math
import re
from collections import Counter

import numpy as np

TOK = re.compile(r"[a-z0-9]+")
STOP = set("a an the of in on at to for and or is was are were be by with as from that this it its who what which when where how did does do".split())


def tokens(s):
    return [t for t in TOK.findall(s.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf], dtype=float)
        self.avg = self.len.mean() if len(docs) else 0.0
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.post = {}
        for i, t in enumerate(self.tf):
            for w, c in t.items():
                self.post.setdefault(w, []).append((i, c))

    def search(self, query, k=5):
        s = np.zeros(len(self.tf))
        for w in set(tokens(query)):
            for i, c in self.post.get(w, ()):
                s[i] += self.idf[w] * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        top = np.argsort(-s)[:k]
        return [int(i) for i in top if s[i] > 0]


class Dense:
    """Cosine search with a sentence-transformers model (default bge-small-en-v1.5)."""

    def __init__(self, docs, model="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model)
        self.E = self.m.encode(docs, normalize_embeddings=True, batch_size=64, show_progress_bar=False)

    def search(self, query, k=5):
        q = self.m.encode(["Represent this sentence for searching relevant passages: " + query],
                          normalize_embeddings=True)[0]
        return [int(i) for i in np.argsort(-(self.E @ q))[:k]]
