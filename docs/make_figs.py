"""Figures for the README, from the committed result files."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK})


def p1():
    s = json.load(open("results/p1/n500_s0_qwen3-8b-q4km/stats.json"))["methods"]
    rows = [("closed book", "closed", GRAY), ("BM25 RAG", "bm25", BLUE), ("dense RAG", "dense", BLUE),
            ("OKF wiki, plain", "okf-plain", ORANGE), ("OKF wiki, model-written", "okf-llm", ORANGE),
            ("OKF wiki, model-written + source", "okf-llm+src", ORANGE)][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=200)
    for y, (name, key, c) in enumerate(rows):
        m, (lo, hi) = s[key]["em"], s[key]["em_ci"]
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(m, y, "o", ms=8, color=c, mec="white", mew=2)
        ax.text(hi + 0.012, y, f"{m:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("exact match on 500 HotpotQA questions (95% bootstrap interval)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig("docs/p1_em.png")


if __name__ == "__main__":
    p1()
