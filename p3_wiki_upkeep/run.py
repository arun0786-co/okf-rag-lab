"""Project 3: when a new page arrives, which existing pages should link to it?

Ground truth from HotpotQA bridge questions: the hop-1 paragraph mentions the
hop-2 entity, so hop-1 -> hop-2 is a link. Treat hop 2 as the new page and
rank the 66,581 validation pages; the hop-1 page is the one to find.

Methods
  title      pages whose text contains the new page's title verbatim, then the rest
  title-     same, with a trailing "(...)" removed from the title ("Kiss and Tell (1945 film)" -> "Kiss and Tell")
  cosine     embedding similarity to the new page
  reg / nce  a predictor e_new -> e_linker, trained on train-split pairs with
             latent regression (JEPA-style) or InfoNCE
  title-+nce title- matches first (ordered by the nce score), then the rest by nce score
Within each group, ties are broken by the method's score; the title methods use cosine.

usage: python p3_wiki_upkeep/run.py
"""
import json
import os
import re

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

KS = (1, 5, 10, 50)


class Head(nn.Module):
    def __init__(self, d=384, hidden=1024):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x):
        return F.normalize(x + self.mlp(x), dim=-1)


def train(loss, seed, E, src, dst, epochs=10, bs=512, lr=1e-3, tau=0.05):
    torch.manual_seed(seed)
    X, Y = E[src], E[dst]
    m = Head()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    n = len(X)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((n + bs - 1) // bs))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(n, generator=g).split(bs):
            p = m(X[b])
            if loss == "reg":
                ls = (1 - (p * Y[b]).sum(-1)).mean()
            else:
                ls = F.cross_entropy(p @ Y[b].T / tau, torch.arange(len(b)))
            opt.zero_grad()
            ls.backward()
            opt.step()
            sched.step()
    return m.eval()


def recall(scores, new, target):
    s = scores.clone()
    s[torch.arange(len(new)), new] = -1e9          # a page does not link to itself
    t = s[torch.arange(len(target)), target].unsqueeze(1)
    rank = (s > t).sum(1)
    return {f"r@{k}": float((rank < k).float().mean()) for k in KS}


def mention_mask(titles, texts, new, strip):
    """(n, N) bool: does page j's text contain the title of new page i (case-insensitive)?"""
    low = [x.lower() for x in texts]          # lower() can change length ("İ"), so offsets use the lowered text
    big = "\x00".join(low)
    starts = np.cumsum([0] + [len(x) + 1 for x in low[:-1]])
    M = torch.zeros(len(new), len(titles), dtype=torch.bool)
    for i, j in enumerate(new.tolist()):
        t = titles[j]
        if strip:
            t = re.sub(r"\s*\([^)]*\)$", "", t)
        t = t.lower()
        if len(t) < 3:
            continue
        pos = big.find(t)
        while pos >= 0:
            k = int(np.searchsorted(starts, pos, side="right") - 1)
            M[i, k] = True
            pos = big.find(t, int(starts[k + 1]) if k + 1 < len(starts) else len(big))
    return M


def main():
    os.makedirs("results/p3", exist_ok=True)
    dv = np.load("data/p2/dev.npz", allow_pickle=True)
    tr = np.load("data/p2/train.npz", allow_pickle=True)
    titles = list(dv["titles"])
    text = {}
    for r in pq.read_table("data/hotpot_dev_distractor.parquet").to_pylist():
        for t, s in zip(r["context"]["title"], r["context"]["sentences"]):
            text.setdefault(t, "".join(s))
    texts = [text[t] for t in titles]
    E = torch.tensor(dv["E"], dtype=torch.float32)
    new, linker = torch.tensor(dv["h2"]), torch.tensor(dv["h1"])
    cos = E[new] @ E.T
    res = {"n": len(new), "N": len(titles), "cosine": recall(cos, new, linker)}
    for strip in (False, True):
        name = "title-" if strip else "title"
        M = mention_mask(titles, texts, new, strip)
        res[name] = recall(cos + 10.0 * M.float(), new, linker)
        res[name + "_found"] = float(M[torch.arange(len(new)), linker].float().mean())
        res[name + "_set_size_median"] = float(M.sum(1).float().median())
        if strip:
            Mstrip = M
        print(name, res[name], "in set:", res[name + "_found"], flush=True)
    Et = torch.tensor(tr["E"], dtype=torch.float32)
    src, dst = torch.tensor(tr["h2"]), torch.tensor(tr["h1"])
    for loss in ("reg", "nce"):
        runs = []
        for seed in range(3):
            m = train(loss, seed, Et, src, dst)
            with torch.no_grad():
                sc = m(E[new]) @ E.T
            runs.append(recall(sc, new, linker))
            if loss == "nce" and seed == 0:
                res["title-+nce"] = recall(sc + 10.0 * Mstrip.float(), new, linker)
        res[loss] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        res[loss + "_std"] = {k: float(np.std([r[k] for r in runs])) for k in runs[0]}
        print(loss, res[loss], flush=True)
    print("title-+nce", res["title-+nce"])
    json.dump(res, open("results/p3/links.json", "w"), indent=1)


if __name__ == "__main__":
    main()
