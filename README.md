# okf-rag-lab

Experiments on Google's [Open Knowledge Format](https://github.com/open-knowledge-format/open-knowledge-format) (OKF), retrieval-augmented generation (RAG) and JEPA-style predictors, measured on public data.

OKF stores knowledge as a folder of Markdown pages with YAML frontmatter and links between pages. An agent reads it by following links. Since the format came out in June 2026, people have argued online about whether it replaces RAG, but nobody had published a measurement. This repo has five small projects, each ending in numbers.

| project | question | status |
|---|---|---|
| 1 `p1_okf_vs_rag` | Does an agent reading an OKF wiki answer better than RAG? | 500-question run done |
| 2 `p2_jepa_retriever` | Predicting the next page to read: JEPA-style regression or contrastive loss? | done |
| 3 `p3_wiki_upkeep` | When a page is added, which existing pages should link to it? | done |
| 4 `p4_video_next` | Can V-JEPA 2's predictor find the next step of a cooking video? | done |
| 5 `p5_cost_model` | What do search and agent tokens cost, predicted vs measured? | done |

## 1. OKF wiki vs RAG

There are 500 HotpotQA questions, and the paragraphs of all of them (4,896) are pooled into one collection. Every method uses the same model: Qwen3-8B (4-bit, llama.cpp, temperature 0) on GTX 1080 Ti GPUs.

The wiki comes in three versions, all valid OKF v0.3 bundles:

- **plain:** one page per paragraph, with links where another page's title appears.
- **model-written:** the model gives each page a type, a description and facts, and marks related pages as links.
- **model-written + source:** the same pages, with the original paragraph kept on each page.

The agent can search page titles, open pages and follow links, up to 8 actions per question.

![exact match with 95% intervals](docs/p1_em.png)

| method | EM | F1 | both gold pages seen | prompt tokens per question |
|---|---|---|---|---|
| closed book | 0.166 | 0.223 | n/a | 72 |
| BM25 RAG, top 5 | 0.404 | 0.515 | 0.522 | 655 |
| dense RAG (bge-small), top 5 | **0.472** | **0.598** | **0.742** | 719 |
| OKF plain | 0.340 | 0.465 | 0.254 | 4,366 |
| OKF model-written | 0.354 | 0.476 | 0.274 | 4,178 |
| OKF model-written + source | 0.378 | 0.486 | 0.274 | 4,363 |

- **Against dense RAG:** the best wiki agent scores 9.4 points lower (95% CI −13.8 to −5.0, McNemar p = 6e-5) and reads about 6 times as many tokens.
- **Against BM25 RAG:** −2.6 points, within noise (CI −7.2 to +2.2).
- **The model-written wiki** gains only +1.4 points over the plain one, which isn't significant.
- **Keeping the source text** adds 2.4 points (p = 0.036).

The traces show why. The agent makes about 2.7 title searches and opens about 1.2 pages per question. Only 13 to 19% of the pages it opens were reached through a link, and it answers 20% of questions without opening any page. The links that the format is built around go mostly unused by an 8B reader. Details and per-type numbers are in `results/p1/n500_s0_qwen3-8b-q4km/stats.json`.

## 2. Next-page prediction: JEPA-style vs contrastive

Take 4,683 two-step HotpotQA questions and 66,581 candidate pages. Given the question and the first page, the task is to find the second page. A small network on frozen `bge-small` embeddings is trained two ways, with 3 seeds each and a standard deviation of at most 0.002.

| method | R@10 | R@10, centred embeddings |
|---|---|---|
| question only | 0.650 | 0.654 |
| question + page 1 re-encoded as text | 0.785 | 0.781 |
| predictor, latent regression (JEPA-style) | 0.655 | 0.741 |
| predictor, InfoNCE (contrastive) | **0.815** | **0.837** |

The regression predictor's guesses land closer to the target page in cosine (0.787 vs 0.394), yet they rank it worse. The guesses drift towards the centre of the embedding cloud, which turns a few pages into hubs: the 10 most frequent pages take 2.7% of all top-10 slots, against 0.3% for the contrastive predictor. Subtracting the corpus mean halves that hub effect and closes about 40% of the gap. The rest comes from what contrastive training uses and regression ignores: the competing pages.

## 3. Keeping the wiki linked

When a new page arrives, which of the 66,581 existing pages should link to it? The ground truth is 4,683 links taken from HotpotQA bridge questions.

| method | R@1 | R@10 | R@50 |
|---|---|---|---|
| embedding similarity | 0.203 | 0.469 | 0.644 |
| predictor, JEPA-style regression | 0.127 | 0.343 | 0.538 |
| predictor, contrastive | 0.242 | 0.563 | 0.735 |
| title appears in page text | 0.367 | 0.726 | 0.831 |
| title without trailing "(...)" | 0.377 | 0.754 | 0.854 |
| title match first, then contrastive | **0.391** | **0.777** | **0.877** |

Recompiling the top 10 pages finds the page that should link 78% of the time, at 10 model calls instead of 66,581.

## 4. Next step of a cooking video with V-JEPA 2

YouCook2 validation has 3,178 step clips from 414 recipe videos, giving 2,764 (step, next step) pairs. One clip couldn't be decoded. The task: given step k, find step k+1. Two methods compete:

- **Encoder:** compare the pooled features of the last 16 frames of step k with the first 16 frames of every candidate.
- **Predictor:** compare V-JEPA 2's own predictor's guess of the following 16 frames with those same candidate features.

The encoder only ever sees the context clip.

| method | R@1, all clips | top-1 within the video |
|---|---|---|
| end of step k vs start of candidate (encoder) | **0.316** | 0.409 |
| V-JEPA 2 predictor's guess vs start of candidate | 0.305 | **0.414** |
| start vs start (no notion of order) | 0.202 | 0.295 |
| step sentences (annotations, reference) | 0.014 | 0.249 |
| chance | | 0.150 |

The predictor is no better than the encoder. Over all clips it trails by 1.1 points (p = 0.067), and within a video it is ahead by 0.5 points (p = 0.42). The predicted window covers about 2 s past the end of the step, while the next step starts a median of 4 s later.

## 5. Cost model

Search time can be predicted from smaller corpora:

- **Dense search:** at 66k pages, measured within 17% of a straight-line fit on 16k pages or fewer.
- **BM25:** within 19% on the same test.

Both stay under 11 ms, about 1% of one model call.

The agent's prompt tokens follow `s·P + m·s(s−1)/2`, because every call resends the whole conversation. Fitted on one wiki, the formula predicts the mean for the other two within 3.5% on the 500-question run. Most questions use about 5 calls, so `P` and `m` on their own aren't well determined. On tokens alone, the wiki never pays back its compile cost of about 540 tokens per page against RAG.

## Layout

```
okflab/          shared code: OKF reader/writer/checker, compiler, retrievers, agent, metrics, LLM client
p1_okf_vs_rag/   run.py (all methods), stats.py (bootstrap, McNemar)
p2_jepa_retriever/  prep.py (triples + embeddings), train.py
p3_wiki_upkeep/  run.py
p4_video_next/   vj.py (V-JEPA 2 encode/predict), run.py
p5_cost_model/   measure.py
ada/             Slurm jobs: setup (llama.cpp + model), p1 run on 4 GPUs
results/         summaries and per-question outputs
tests/           pytest
```

## Running

```
uv venv -p 3.12 && uv pip install -e '.[dense,video,dev]'
python -m pytest -q tests
python p1_okf_vs_rag/run.py --n 20 --methods closed,bm25,okf-plain     # local ollama by default
OKF_LLM_URL=http://host:8100/v1 python p1_okf_vs_rag/run.py --n 500 --workers 16
python p2_jepa_retriever/prep.py && python p2_jepa_retriever/train.py --loss nce --seed 0
python p3_wiki_upkeep/run.py
python p4_video_next/run.py extract && python p4_video_next/run.py eval
python p5_cost_model/measure.py
```

Model calls are cached in `cache/llm.sqlite`, keyed by model, messages and token limit, so reruns are free and give the same text. HotpotQA comes from `hotpotqa/hotpot_qa` on Hugging Face. YouCook2 clips are read from `lmms-eval/YouCook2` one at a time with HTTP range requests.

## Limits

- **Coverage:** one dataset per project, one generator model, and one sample of questions for project 1.
- **Agent:** an 8B model with 8 actions. A stronger agent might use the links more.
- **Project 1 cache:** the closed-book, BM25 and dense answers come from the cache of an earlier attempt with the same model. One of those attempts ran on the CPU after CUDA failed on a node.
- **Projects 2 and 3:** the encoder is frozen, so these results say nothing about JEPA as a way to train the encoder itself.
- **Project 4:** the comparison uses pooled features and a single 2-second prediction window.
