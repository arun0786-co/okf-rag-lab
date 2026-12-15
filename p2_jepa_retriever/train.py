"""Project 2: predict the embedding of the next page to read (hop 2) from the question and hop-1 page.

Same predictor, two losses:
  reg  latent regression, 1 - cos(prediction, target). The JEPA idea: predict
       the target's embedding, no negatives. Encoders are frozen here, so the
       target cannot collapse.
  nce  contrastive InfoNCE with in-batch negatives (what MDR-style multi-hop
       retrievers use), temperature 0.05.
Training-free baselines: question only, question + hop-1 text re-encoded
("requery"), and the normalised sum of the two embeddings.

usage: python p2_jepa_retriever/train.py --loss reg --seed 0
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = 384
KS = (1, 5, 10, 20, 50)


class Predictor(nn.Module):
    def __init__(self, hidden=1024):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3 * D, hidden), nn.GELU(), nn.Linear(hidden, D))

    def forward(self, q, p):
        return F.normalize(q + p + self.mlp(torch.cat([q, p, q * p], -1)), dim=-1)


CENTER = False


def load(split):
    """With CENTER, subtract the split's mean page vector from every vector and
    re-normalise (a standard fix for hubs); all methods then use that space."""
    z = np.load(f"data/p2/{split}.npz", allow_pickle=True)
    d = {k: z[k] for k in z.files}
    if CENTER:
        mu = d["E"].astype(np.float32).mean(0)
        for k in ("E", "Q", "R"):
            x = d[k].astype(np.float32) - mu
            d[k] = x / np.linalg.norm(x, axis=1, keepdims=True)
    return d


def recall(scores, h1, h2):
    """scores: (n, N). Hop-1 page is excluded from the ranking. Returns recall@k of hop 2."""
    s = scores.clone()
    s[torch.arange(len(h1)), h1] = -1e9
    target = s[torch.arange(len(h2)), h2].unsqueeze(1)
    rank = (s > target).sum(1)
    return {f"r@{k}": float((rank < k).float().mean()) for k in KS}


def hubness(scores, k=10):
    """How concentrated the top-k lists are: share of all top-k slots taken by
    the 10 most frequent documents, and the number of distinct documents seen."""
    top = scores.topk(k, dim=1).indices.flatten()
    counts = torch.bincount(top, minlength=scores.shape[1])
    return {"top10_docs_share": float(counts.topk(10).values.sum() / len(top)),
            "distinct": int((counts > 0).sum()), "slots": len(top)}


def evaluate(dev, model=None):
    E = torch.tensor(dev["E"], dtype=torch.float32)
    Q = torch.tensor(dev["Q"], dtype=torch.float32)
    R = torch.tensor(dev["R"], dtype=torch.float32)
    h1, h2 = torch.tensor(dev["h1"]), torch.tensor(dev["h2"])
    P1 = E[h1]
    out = {}
    if model is None:
        out["question"] = recall(Q @ E.T, h1, h2)
        out["requery"] = recall(R @ E.T, h1, h2)
        out["sum"] = recall(F.normalize(Q + P1, dim=-1) @ E.T, h1, h2)
    else:
        with torch.no_grad():
            Z = model(Q, P1)
            out["predictor"] = recall(Z @ E.T, h1, h2)
            out["cos_to_target"] = float((Z * E[h2]).sum(1).mean())
            out["hubs"] = hubness(Z @ E.T)
    if model is None:
        out["cos_to_target"] = {"question": float((Q * E[h2]).sum(1).mean()),
                                "sum": float((F.normalize(Q + P1, dim=-1) * E[h2]).sum(1).mean())}
        out["hubs"] = {"question": hubness(Q @ E.T), "requery": hubness(R @ E.T),
                       "sum": hubness(F.normalize(Q + P1, dim=-1) @ E.T)}
    # hop-1 accuracy of the question alone, so end-to-end numbers can be read
    top1 = (Q @ E.T).argmax(1)
    out["hop1_top1"] = float((top1 == h1).float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=["reg", "nce", "none"], default="reg")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--center", action="store_true")
    a = ap.parse_args()
    global CENTER
    CENTER = a.center
    tag = "_c" if a.center else ""
    os.makedirs("results/p2", exist_ok=True)
    dev = load("dev")
    if a.loss == "none":
        res = evaluate(dev)
        print(json.dumps(res, indent=1))
        json.dump(res, open(f"results/p2/baselines{tag}.json", "w"), indent=1)
        return
    torch.manual_seed(a.seed)
    tr = load("train")
    E = torch.tensor(tr["E"], dtype=torch.float32)
    Q = torch.tensor(tr["Q"], dtype=torch.float32)
    P1, P2 = E[torch.tensor(tr["h1"])], E[torch.tensor(tr["h2"])]
    model = Predictor()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    n = len(Q)
    steps = a.epochs * ((n + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(a.seed)
    log = []
    for ep in range(a.epochs):
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, a.bs):
            b = perm[i:i + a.bs]
            pred = model(Q[b], P1[b])
            if a.loss == "reg":
                loss = (1 - (pred * P2[b]).sum(-1)).mean()
            else:
                logits = pred @ P2[b].T / a.tau
                loss = F.cross_entropy(logits, torch.arange(len(b)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(b)
        log.append(tot / n)
        print(f"epoch {ep} loss {tot / n:.4f}", flush=True)
    model.eval()
    res = evaluate(dev, model)
    res.update(loss=a.loss, seed=a.seed, epochs=a.epochs, train_loss=log, n_train=n, n_dev=len(dev["Q"]))
    print(json.dumps({k: v for k, v in res.items() if k != "train_loss"}, indent=1))
    json.dump(res, open(f"results/p2/{a.loss}_s{a.seed}{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
