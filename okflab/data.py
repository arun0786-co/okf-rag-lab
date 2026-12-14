"""HotpotQA loader: a fixed sample of questions and the pooled corpus of their paragraphs."""
import random

import pyarrow.parquet as pq

HOTPOT = "data/hotpot_dev_distractor.parquet"


def load_hotpot(n, seed=0, path=HOTPOT):
    """Return (questions, corpus, lead).

    questions: list of {id, question, answer, type, gold: [titles]}
    corpus: {title: text}. Paragraphs of all sampled questions pooled into one
    collection, so every method searches the same ~10n documents. A title seen
    twice keeps its first text (HotpotQA titles are Wikipedia article titles).
    lead: {title: first sentence}, from HotpotQA's own sentence split.
    """
    rows = pq.read_table(path).to_pylist()
    random.Random(seed).shuffle(rows)
    qs, corpus, lead = [], {}, {}
    for r in rows[:n]:
        qs.append({"id": r["id"], "question": r["question"], "answer": r["answer"],
                   "type": r["type"], "gold": sorted(set(r["supporting_facts"]["title"]))})
        for t, sents in zip(r["context"]["title"], r["context"]["sentences"]):
            if t not in corpus:
                corpus[t], lead[t] = "".join(sents).strip(), sents[0].strip()
    return qs, corpus, lead
