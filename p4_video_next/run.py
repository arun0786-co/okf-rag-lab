"""Project 4: find the next step of a cooking video with V-JEPA 2.

YouCook2 validation split (lmms-eval/YouCook2 on Hugging Face): 3179 step clips
from 414 recipe videos. For each step k, the clip of step k+1 is the target.

Per clip, stored as mean-pooled 1024-d vectors:
  head  encoder features of the first 16 frames (stride 4)
  tail  encoder features of the last 16 frames
  pred  V-JEPA 2 predictor's guess of the 16 frames after the tail
Clips are read one by one from the dataset zip with HTTP range requests and
never kept on disk.

Methods for "which clip is step k+1": cos(tail_k, head_j) and cos(pred_k, head_j),
and, as a reference that uses the annotations, cos of the step sentences
(bge-small). Two candidate sets: all other clips (3178), and the other steps of
the same video.

usage: python p4_video_next/run.py extract   then   python p4_video_next/run.py eval
"""
import json
import os
import sys
import tempfile
import zipfile

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = "datasets/lmms-eval/YouCook2"
OUT = "data/p4"


def annotations():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("lmms-eval/YouCook2", "data/val-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.read_table(p).to_pylist()
    for r in rows:
        r["start"] = float(r["segment"][0])
    rows.sort(key=lambda r: (r["youtube_id"], r["start"]))
    return rows


def extract():
    from huggingface_hub import HfFileSystem
    from vj import VJ, frames
    os.makedirs(OUT, exist_ok=True)
    rows = annotations()
    part = f"{OUT}/features_partial.npz"
    done = dict(np.load(part, allow_pickle=True))["feats"].item() if os.path.exists(part) else {}
    z = zipfile.ZipFile(HfFileSystem().open(f"{REPO}/YouCookIIVideos.zip", "rb", block_size=2**20))
    names = {n.split("/")[-1]: n for n in z.namelist()}
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    v = VJ(dev)
    missing = []
    for i, r in enumerate(rows):
        if r["id"] in done:
            continue
        fn = r["video_path"].split("/")[-1]
        if fn not in names:
            missing.append(r["id"])
            continue
        with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
            tmp.write(z.read(names[fn]))
            tmp.flush()
            try:
                head, tail = frames(tmp.name, "head"), frames(tmp.name, "tail")
            except ValueError:
                missing.append(r["id"])
                continue
        E = v.encode([head, tail])
        P = v.predict_next(E[1:2])
        done[r["id"]] = {"head": E[0].mean(0).float().cpu().numpy(), "tail": E[1].mean(0).float().cpu().numpy(),
                         "pred": P[0].mean(0).float().cpu().numpy()}
        if len(done) % 100 == 0:
            np.savez(part, feats=np.array(done, dtype=object))
            print(f"{len(done)}/{len(rows)}", flush=True)
    np.savez(part, feats=np.array(done, dtype=object))
    print("done", len(done), "missing", len(missing), missing[:5])


def recall(S, q, t, k=(1, 5, 10)):
    """Rows of S for the query clips q; the query itself is excluded from its ranking."""
    S = S[q].clone()
    S[torch.arange(len(q)), q] = -1e9
    rank = (S > S[torch.arange(len(t)), t].unsqueeze(1)).sum(1)
    return {f"r@{x}": float((rank < x).float().mean()) for x in k}


def within(S, q, t, groups):
    """Rank of the target among the other steps of the same video."""
    ok, ranks, sizes = 0, [], []
    for a, b in zip(q.tolist(), t.tolist()):
        cand = [j for j in groups[a] if j != a]
        s = S[a, cand]
        r = int((s > S[a, b]).sum())
        ranks.append(r)
        sizes.append(len(cand))
        ok += r == 0
    return {"acc@1": ok / len(q), "mean_rank": float(np.mean(ranks)) + 1,
            "chance_acc@1": float(np.mean([1 / s for s in sizes]))}


def evaluate():
    rows = annotations()
    feats = dict(np.load(f"{OUT}/features_partial.npz", allow_pickle=True))["feats"].item()
    rows = [r for r in rows if r["id"] in feats]
    idx = {r["id"]: i for i, r in enumerate(rows)}
    H = F.normalize(torch.tensor(np.stack([feats[r["id"]]["head"] for r in rows])), dim=-1)
    T = F.normalize(torch.tensor(np.stack([feats[r["id"]]["tail"] for r in rows])), dim=-1)
    P = F.normalize(torch.tensor(np.stack([feats[r["id"]]["pred"] for r in rows])), dim=-1)
    q, t = [], []
    for a, b in zip(rows, rows[1:]):
        if a["youtube_id"] == b["youtube_id"]:
            q.append(idx[a["id"]])
            t.append(idx[b["id"]])
    q, t = torch.tensor(q), torch.tensor(t)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["youtube_id"], []).append(i)
    groups = {i: groups[r["youtube_id"]] for i, r in enumerate(rows)}
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("BAAI/bge-small-en-v1.5")
    Sx = torch.tensor(st.encode([r["sentence"] for r in rows], normalize_embeddings=True))
    res = {"clips": len(rows), "pairs": len(q)}
    for name, S in [("tail->head (encoder)", T @ H.T), ("pred->head (V-JEPA 2 predictor)", P @ H.T),
                    ("head->head (same position)", H @ H.T), ("text (annotations)", Sx @ Sx.T)]:
        res[name] = {"all": recall(S, q, t), "same_video": within(S, q, t, groups)}
        print(name, res[name], flush=True)
    res["cos_pred_vs_next_head"] = float((P[q] * H[t]).sum(1).mean())
    res["cos_pred_vs_own_head"] = float((P[q] * H[q]).sum(1).mean())
    res["cos_tail_vs_next_head"] = float((T[q] * H[t]).sum(1).mean())
    print({k: v for k, v in res.items() if k.startswith("cos")})
    os.makedirs("results/p4", exist_ok=True)
    json.dump(res, open("results/p4/next_step.json", "w"), indent=1)


if __name__ == "__main__":
    {"extract": extract, "eval": evaluate}[sys.argv[1]]()
